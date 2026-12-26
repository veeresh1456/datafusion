// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sort-merge fallback of [`HashJoinExec`] under memory pressure.
//!
//! A hash join materializes its whole build side in memory. When the memory
//! pool refuses that reservation the join cannot continue as a hash join, but
//! it can still finish: both inputs are sorted on the join keys with an
//! external (spilling) sort, and the join is completed by the sort-merge join
//! streams, which only keep one key group of the buffered side in memory.
//!
//! The fallback is decided per output partition at runtime, after the hash
//! join's own reservation failed, either while collecting the build batches or
//! while building the hash table over them, so joins that fit in memory never
//! pay for it.
//! It is restricted to [`PartitionMode::Partitioned`] joins: there every
//! partition owns a disjoint slice of the key space on both sides, so each
//! partition can sort and merge its own inputs independently of its siblings
//! and every join type stays correct.
//!
//! # Memory
//!
//! Until its hash table is finished, a build that can fall back reserves memory
//! as a consumer that can spill, so a pool that keeps a part for consumers that
//! cannot refuses it early enough for the sorts to run. The finished table can
//! no longer spill and moves to a reservation that says so. A build no larger
//! than what the two sorts would set aside for their merges is not sorted while
//! the pool has memory left: see
//! [`SortMergeFallbackContext::keep_small_build`].
//!
//! A partition that falls back gives its build batches to the sort one by one and
//! returns their memory as they leave, so the sort has room for the next run and
//! other operators do not take memory that is still in use. It
//! reports to the dynamic filter as soon as it has read its build input, before
//! the final merge of that input and before it reads any probe row, so the
//! partitions that did not fall back start probing without waiting for a sort.
//! It holds no hash table, so it reports only the bounds of its join keys: probe
//! rows routed to it are pruned by those bounds but never on membership grounds.
//!
//! Each sort still pre-reserves `sort_spill_reservation_bytes` for its merge,
//! and a falling-back partition runs two sorts. A budget that does not cover
//! that floor fails, inside the sort rather than in the hash join.
//!
//! # Output order
//!
//! A merge emits join-key order. A join that promises its probe side's order,
//! which the planner relies on when it moves an `ORDER BY` below the join,
//! therefore sorts the fallback's output on the promised order again, before
//! the join's limit. That order is the join's `output_ordering`, computed from
//! the probe side as it executes: all the orderings the join promises, one after
//! another. As the rows can hold all of them at once, sorting on one after
//! another gives them all.
//!
//! [`HashJoinExec`]: super::HashJoinExec
//! [`PartitionMode::Partitioned`]: crate::joins::PartitionMode::Partitioned

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use crate::SendableRecordBatchStream;
use crate::expressions::PhysicalSortExpr;
use crate::joins::hash_join::exec::{CollectLeftAccumulator, JoinLeftData};
use crate::joins::hash_join::shared_bounds::PartitionBounds;
use crate::joins::sort_merge_join::{SortMergeJoinInputs, sort_merge_join_stream};
use crate::joins::utils::JoinFilter;
use crate::limit::LimitStream;
use crate::metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, SpillMetrics};
use crate::sorts::sort::ExternalSorter;
use crate::spill::try_grow_to_make_progress;
use crate::stream::RecordBatchStreamAdapter;

use arrow::array::Array;
use arrow::compute::SortOptions;
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{DataFusionError, JoinType, NullEquality, Result, internal_err};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use futures::{StreamExt, TryStreamExt, stream};
use parking_lot::Mutex;

/// Everything the fallback needs from the join, captured once per partition
/// in `HashJoinExec::execute` and shared by the build future and the stream.
#[derive(Clone)]
pub(super) struct SortMergeFallbackContext {
    pub(super) context: Arc<TaskContext>,
    pub(super) partition: usize,
    /// The join's metrics; the sort-merge join stream registers its metrics
    /// (its output rows included) here.
    pub(super) metrics: ExecutionPlanMetricsSet,
    /// Spill metrics of the join; the fallback's sorts report their spills here.
    pub(super) spill_metrics: SpillMetrics,
    /// Incremented once when a partition falls back.
    pub(super) fallback_count: Count,
    /// Join keys of the left (build) side.
    pub(super) on_left: Vec<PhysicalExprRef>,
    /// Join keys of the right (probe) side.
    pub(super) on_right: Vec<PhysicalExprRef>,
    /// Sort options both sides are sorted with, one per join key.
    pub(super) sort_options: Vec<SortOptions>,
    pub(super) join_type: JoinType,
    pub(super) filter: Option<JoinFilter>,
    pub(super) null_equality: NullEquality,
    /// The join schema before any projection: the schema the sort-merge join
    /// streams produce.
    pub(super) join_schema: SchemaRef,
    /// The join's output schema, after `projection`.
    pub(super) output_schema: SchemaRef,
    /// The order the join promises for its output, if any.
    pub(super) output_ordering: Option<LexOrdering>,
    pub(super) projection: Option<Vec<usize>>,
    pub(super) fetch: Option<usize>,
    /// Whether a dynamic filter is pushed down to the probe side, so that a
    /// sorted build side must report its join key bounds.
    pub(super) compute_bounds: bool,
}

impl SortMergeFallbackContext {
    fn sort_ordering(&self, on: &[PhysicalExprRef]) -> Result<LexOrdering> {
        let exprs = on
            .iter()
            .zip(&self.sort_options)
            .map(|(expr, options)| PhysicalSortExpr::new(Arc::clone(expr), *options));
        LexOrdering::new(exprs)
            .ok_or_else(|| DataFusionError::Internal("join without keys".to_string()))
    }

    pub(super) fn memory_pool(&self) -> &Arc<dyn MemoryPool> {
        self.context.memory_pool()
    }

    /// Whether a build of `bytes` needs no more memory than the fallback's two
    /// sorts would set aside for their merges.
    pub(super) fn is_small_build(&self, bytes: usize) -> bool {
        let options = &self.context.session_config().options().execution;
        bytes <= options.sort_spill_reservation_bytes.saturating_mul(2)
    }

    /// Reserves `additional` bytes, refused to a build as a consumer that can
    /// spill, when the build stays small and the pool has memory left. Other
    /// operators of the query can hold all the memory open to consumers that
    /// can spill; sorting both sides of the join, however large its probe side,
    /// would then not save any.
    pub(super) fn keep_small_build(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> bool {
        self.is_small_build(reservation.size().saturating_add(additional))
            && try_grow_to_make_progress(self.memory_pool(), reservation, additional)
                .is_ok()
    }
}

/// Moves what `reservation` holds to a consumer that cannot spill, a step at a
/// time so that the bytes are not counted twice.
pub(super) fn reserve_as_unspillable(
    reservation: &mut MemoryReservation,
    pool: &Arc<dyn MemoryPool>,
) {
    const STEP: usize = 1024 * 1024;
    if !reservation.consumer().can_spill() {
        return;
    }
    let fixed = MemoryConsumer::new(reservation.consumer().name()).register(pool);
    while reservation.size() > 0 {
        let step = reservation.size().min(STEP);
        fixed.grow(step);
        reservation.shrink(step);
    }
    *reservation = fixed;
}

/// Result of collecting the build side of one partition.
pub(super) enum BuildSideOutcome {
    /// The build side fits in memory and is ready to be probed.
    InMemory(Arc<JoinLeftData>),
    /// The build side did not fit in memory and is being sorted instead; the
    /// partition finishes as a sort-merge join.
    SortMerge(SortedBuildSide),
}

/// The build side of a partition that fell back to a sort-merge join.
pub(super) struct SortedBuildSide {
    /// Holds every build row; the runs it has sorted are not merged yet. Taken
    /// by the single stream of the partition.
    sorter: Mutex<Option<ExternalSorter>>,
    /// Min/max of the join keys, reported to the dynamic filter when one is
    /// pushed down. `None` without a dynamic filter or without build rows.
    pub(super) bounds: Option<PartitionBounds>,
    /// Whether any build-side join key is NULL.
    pub(super) keys_have_null: bool,
}

impl SortedBuildSide {
    pub(super) fn take_sorter(&self) -> Result<ExternalSorter> {
        match self.sorter.lock().take() {
            Some(sorter) => Ok(sorter),
            None => internal_err!("sorted build side was already consumed"),
        }
    }
}

/// Whether `error` is an exhausted memory pool that the fallback can recover from.
pub(super) fn is_resources_exhausted(error: &DataFusionError) -> bool {
    matches!(error.find_root(), DataFusionError::ResourcesExhausted(_))
}

/// An external sort of `schema` on `ordering`.
fn new_sorter(
    ctx: &SortMergeFallbackContext,
    schema: SchemaRef,
    ordering: LexOrdering,
) -> Result<ExternalSorter> {
    let session_config = ctx.context.session_config();
    let execution_options = &session_config.options().execution;
    // The sorter's own metrics set: its baseline metrics would otherwise count
    // the sorted rows as output rows of the join. `finish_sort` copies its
    // spills to the join's spill metrics.
    let sorter_metrics = ExecutionPlanMetricsSet::new();
    let sorter = ExternalSorter::new(
        ctx.partition,
        schema,
        ordering,
        session_config.batch_size(),
        execution_options.sort_spill_reservation_bytes,
        execution_options.sort_in_place_threshold_bytes,
        session_config.spill_compression(),
        &sorter_metrics,
        ctx.context.runtime_env(),
    )?;
    // The sorts of both sides merge at once, but each seats its runs only when
    // the join first polls it. Until then the other may hold nothing in the pool,
    // so the first would take it for its own and seat every run that fits. Count
    // the other sort as one still to come, as a `SortExec` counts its partitions:
    // a merge then leaves as much memory as it takes beyond its first two runs.
    let sorts = 2;
    Ok(sorter.with_partitions_reading_input(Arc::new(AtomicUsize::new(sorts)), sorts))
}

/// The sorted output of every row `sorter` holds.
async fn finish_sort(
    ctx: &SortMergeFallbackContext,
    mut sorter: ExternalSorter,
) -> Result<SendableRecordBatchStream> {
    let sorted = sorter.sort().await?;

    let spills = sorter.spill_metrics();
    ctx.spill_metrics
        .spill_file_count
        .add(spills.spill_file_count.value());
    ctx.spill_metrics
        .spilled_bytes
        .add(spills.spilled_bytes.value());
    ctx.spill_metrics
        .spilled_rows
        .add(spills.spilled_rows.value());
    ctx.spill_metrics.add_remote_bytes(spills.remote_bytes());

    Ok(sorted)
}

/// Sorts `input` on `ordering` with an external sort.
async fn sort_batches(
    ctx: &SortMergeFallbackContext,
    ordering: LexOrdering,
    mut input: SendableRecordBatchStream,
) -> Result<SendableRecordBatchStream> {
    let mut sorter = new_sorter(ctx, input.schema(), ordering)?;
    if let Err(error) = insert_all(&mut sorter, &mut input).await {
        sorter.abort_in_progress_spill().await;
        return Err(error);
    }
    drop(input);
    finish_sort(ctx, sorter).await
}

/// Feeds every batch of `input` to `sorter`.
async fn insert_all(
    sorter: &mut ExternalSorter,
    input: &mut SendableRecordBatchStream,
) -> Result<()> {
    while let Some(batch) = input.next().await {
        sorter.insert_batch(batch?).await?;
    }
    Ok(())
}

/// What the dynamic filter needs to know of the join keys of a sorted build side.
struct BuildKeys<'a> {
    on_left: &'a [PhysicalExprRef],
    accumulators: Option<Vec<CollectLeftAccumulator>>,
    have_null: bool,
    num_rows: usize,
}

impl<'a> BuildKeys<'a> {
    fn try_new(ctx: &'a SortMergeFallbackContext, schema: &SchemaRef) -> Result<Self> {
        let accumulators = ctx
            .compute_bounds
            .then(|| {
                ctx.on_left
                    .iter()
                    .map(|expr| CollectLeftAccumulator::try_new(Arc::clone(expr), schema))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        Ok(Self {
            on_left: &ctx.on_left,
            accumulators,
            have_null: false,
            num_rows: 0,
        })
    }

    fn update(&mut self, batch: &RecordBatch) -> Result<()> {
        let Some(accumulators) = &mut self.accumulators else {
            return Ok(());
        };
        self.num_rows += batch.num_rows();
        for accumulator in accumulators {
            accumulator.update_batch(batch)?;
        }
        if !self.have_null {
            self.have_null = evaluate_expressions_to_arrays(self.on_left, batch)?
                .iter()
                .any(|array| array.logical_null_count() > 0);
        }
        Ok(())
    }

    fn into_bounds(self) -> Result<Option<PartitionBounds>> {
        match self.accumulators {
            Some(accumulators) if self.num_rows > 0 => Ok(Some(PartitionBounds::new(
                accumulators
                    .into_iter()
                    .map(CollectLeftAccumulator::evaluate)
                    .collect::<Result<Vec<_>>>()?,
            ))),
            _ => Ok(None),
        }
    }
}

/// Reads the build side of a partition into an external sort, after its
/// in-memory build ran out of memory.
///
/// `batches` are the build batches collected so far, which `reservation`
/// covers, `refused` the one the pool had no memory for, and `rest` the not yet
/// consumed remainder of the build input (empty when the input was fully
/// consumed and the hash table itself did not fit).
///
/// When a dynamic filter is pushed down, the join key bounds it needs are
/// computed over every batch on its way into the sort.
pub(super) async fn sort_build_side(
    ctx: &SortMergeFallbackContext,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    reservation: MemoryReservation,
    refused: Option<RecordBatch>,
    rest: SendableRecordBatchStream,
) -> Result<SortedBuildSide> {
    ctx.fallback_count.add(1);

    let mut keys = BuildKeys::try_new(ctx, &schema)?;
    let mut sorter = new_sorter(ctx, schema, ctx.sort_ordering(&ctx.on_left)?)?;
    let options = &ctx.context.session_config().options().execution;
    let inserted = insert_build_side(
        &mut sorter,
        &mut keys,
        options.sort_spill_reservation_bytes,
        batches,
        reservation,
        refused,
        rest,
    )
    .await;
    if let Err(error) = inserted {
        sorter.abort_in_progress_spill().await;
        return Err(
            error.context("HashJoinExec sort-merge fallback: sorting the build side")
        );
    }

    Ok(SortedBuildSide {
        sorter: Mutex::new(Some(sorter)),
        keys_have_null: keys.have_null,
        bounds: keys.into_bounds()?,
    })
}

async fn insert_build_side(
    sorter: &mut ExternalSorter,
    keys: &mut BuildKeys<'_>,
    workspace: usize,
    mut batches: Vec<RecordBatch>,
    reservation: MemoryReservation,
    refused: Option<RecordBatch>,
    mut rest: SendableRecordBatchStream,
) -> Result<()> {
    // Batches can share buffers, each counted with the first batch that holds
    // it, so they leave from the last to the first.
    let mut counter = RecordBatchMemoryCounter::new();
    let mut sizes: Vec<usize> = batches
        .iter()
        .map(|batch| counter.count_batch(batch))
        .collect();
    let mut held: usize = sizes.iter().sum();
    // The sorter reserves its merge workspace, and for each batch its size and
    // that of its sorted copy. The build can hold all the pool has, so it returns
    // that much ahead of the batches.
    let ahead = workspace + 2 * sizes.iter().max().copied().unwrap_or(0);
    while let (Some(batch), Some(size)) = (batches.pop(), sizes.pop()) {
        held -= size;
        reservation.resize(held.saturating_sub(ahead));
        keys.update(&batch)?;
        sorter.insert_batch(batch).await?;
    }
    drop(reservation);
    if let Some(batch) = refused {
        keys.update(&batch)?;
        sorter.insert_batch(batch).await?;
    }
    while let Some(batch) = rest.next().await {
        let batch = batch?;
        keys.update(&batch)?;
        sorter.insert_batch(batch).await?;
    }
    Ok(())
}

/// Joins the build side with the probe side as a sort-merge join, returning the
/// join's output stream (projected, ordered and limited like the hash join's own
/// output would be). Both sides are sorted on first poll.
pub(super) fn run_sort_merge_fallback(
    ctx: SortMergeFallbackContext,
    build: ExternalSorter,
    probe: SendableRecordBatchStream,
) -> SendableRecordBatchStream {
    let schema = Arc::clone(&ctx.output_schema);
    let output = stream::once(sort_probe_and_join(ctx, build, probe)).try_flatten();
    Box::pin(RecordBatchStreamAdapter::new(schema, output))
}

async fn sort_probe_and_join(
    ctx: SortMergeFallbackContext,
    build: ExternalSorter,
    probe: SendableRecordBatchStream,
) -> Result<SendableRecordBatchStream> {
    // First the build side: its last run leaves memory before the probe side
    // needs any.
    let build = finish_sort(&ctx, build).await.map_err(|e| {
        e.context("HashJoinExec sort-merge fallback: sorting the build side")
    })?;
    let ordering = ctx.sort_ordering(&ctx.on_right)?;
    let probe = sort_batches(&ctx, ordering, probe).await.map_err(|e| {
        e.context("HashJoinExec sort-merge fallback: sorting the probe side")
    })?;

    let mut output = merge_join(&ctx, build, probe)?;
    if let Some(ordering) = &ctx.output_ordering {
        output = sort_batches(&ctx, ordering.clone(), output)
            .await
            .map_err(|e| {
                e.context("HashJoinExec sort-merge fallback: ordering the output")
            })?;
    }

    // The limit's own baseline metrics would count the output a second time.
    Ok(match ctx.fetch {
        Some(_) => Box::pin(LimitStream::new(
            output,
            0,
            ctx.fetch,
            BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), ctx.partition),
        )),
        None => output,
    })
}

/// Joins both sorted sides, returning the join's projected output.
fn merge_join(
    ctx: &SortMergeFallbackContext,
    build: SendableRecordBatchStream,
    probe: SendableRecordBatchStream,
) -> Result<SendableRecordBatchStream> {
    let build_columns = build.schema().fields().len();
    let probe_columns = probe.schema().fields().len();
    let inputs = SortMergeJoinInputs {
        schema: Arc::clone(&ctx.join_schema),
        sort_options: ctx.sort_options.clone(),
        null_equality: ctx.null_equality,
        left: build,
        right: probe,
        on_left: ctx.on_left.clone(),
        on_right: ctx.on_right.clone(),
        filter: ctx.filter.clone(),
        join_type: ctx.join_type,
        partition: ctx.partition,
    };

    let (inputs, projection) = if ctx.join_type == JoinType::Inner {
        // An inner sort-merge join holds the right side's rows of a key. Those
        // must be the build side's: it is the smaller side, and often unique,
        // while any number of probe rows can share a key.
        let fields = ctx.join_schema.fields();
        let swapped = fields[build_columns..]
            .iter()
            .chain(&fields[..build_columns])
            .map(Arc::clone)
            .collect::<Vec<_>>();
        let inputs = SortMergeJoinInputs {
            schema: Arc::new(Schema::new_with_metadata(
                swapped,
                ctx.join_schema.metadata().clone(),
            )),
            left: inputs.right,
            right: inputs.left,
            on_left: inputs.on_right,
            on_right: inputs.on_left,
            filter: inputs.filter.as_ref().map(JoinFilter::swap),
            ..inputs
        };
        let to_swapped = |i: usize| {
            if i < build_columns {
                probe_columns + i
            } else {
                i - build_columns
            }
        };
        let projection: Vec<usize> = match &ctx.projection {
            Some(projection) => projection.iter().map(|&i| to_swapped(i)).collect(),
            None => (0..fields.len()).map(to_swapped).collect(),
        };
        (inputs, Some(projection))
    } else {
        (inputs, ctx.projection.clone())
    };

    let joined = sort_merge_join_stream(inputs, &ctx.metrics, &ctx.context)?;
    Ok(match projection {
        Some(projection) => Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&ctx.output_schema),
            joined.map(move |batch| Ok(batch?.project(&projection)?)),
        )),
        None => joined,
    })
}
