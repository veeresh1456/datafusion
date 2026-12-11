// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Grouped aggregate streams under a pool that refuses consumers that can
//! spill once other consumers hold the pool past a line, while it has memory
//! left (see [`SpillLinePool`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, ListArray};
use arrow::buffer::OffsetBuffer;
use arrow::compute::concat_batches;
use arrow::datatypes::Int64Type;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::test_util::batches_to_sort_string;
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryPool, UnboundedMemoryPool,
};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_functions_aggregate::array_agg::array_agg_udaf;
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use futures::channel::mpsc;
use futures::{FutureExt, StreamExt};

use super::hash_stream::FinalHashAggregateStream;
use super::{
    AggregateExec, AggregateInputMode, AggregateMode, GroupClusteringMode,
    PhysicalGroupBy,
};
use crate::ExecutionPlan;
use crate::common::collect;
use crate::stream::RecordBatchStreamAdapter;
use crate::test::{SpillLinePool, TestMemoryExec};

/// `SUM(v) GROUP BY a, b` in `mode` over four batches of 64 rows, one `a` per
/// batch, each `(a, b)` once with `v = 1`. With `sorted`, the input is
/// declared sorted by `a`, so the groups are partially clustered. Stages
/// after the first read partial states `(a, b, sum)`.
fn sum_by_a_b(mode: AggregateMode, sorted: bool) -> Result<AggregateExec> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let group_by = PhysicalGroupBy::new_single(vec![
        (col("a", &schema)?, "a".to_string()),
        (col("b", &schema)?, "b".to_string()),
    ]);
    let aggregates = vec![Arc::new(
        AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("s")
            .build()?,
    )];
    let (input_schema, group_by) = match mode.input_mode() {
        AggregateInputMode::Raw => (Arc::clone(&schema), group_by),
        AggregateInputMode::Partial => {
            let empty =
                TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?;
            let partial = AggregateExec::try_new(
                AggregateMode::Partial,
                group_by.clone(),
                aggregates.clone(),
                vec![None],
                empty,
                Arc::clone(&schema),
            )?;
            (partial.schema(), group_by.as_final())
        }
    };
    let batches = (0..4)
        .map(|a| {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(vec![a; 64])),
                Arc::new(Int64Array::from_iter_values(0..64)),
                // `v`, or the state of `SUM(v)`, which is the sum itself.
                Arc::new(Int64Array::from(vec![1; 64])),
            ];
            Ok(RecordBatch::try_new(Arc::clone(&input_schema), columns)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut input = TestMemoryExec::try_new(&[batches], Arc::clone(&input_schema), None)?;
    if sorted {
        input = input.try_with_sort_information(vec![
            LexOrdering::new([PhysicalSortExpr::new_default(col("a", &input_schema)?)])
                .unwrap(),
        ])?;
    }
    AggregateExec::try_new(
        mode,
        group_by,
        aggregates,
        vec![None],
        Arc::new(TestMemoryExec::update_cache(&Arc::new(input))),
        schema,
    )
}

fn context(pool: Arc<dyn MemoryPool>) -> Result<Arc<TaskContext>> {
    Ok(Arc::new(
        TaskContext::default()
            .with_session_config(
                SessionConfig::new()
                    .set_bool("datafusion.execution.enable_migration_aggregate", true),
            )
            .with_runtime(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(pool)
                    .build_arc()?,
            ),
    ))
}

/// A stream that can spill opens holding nothing, so its first reservation,
/// the table it has built, must not fail while other consumers hold the pool
/// past its line. Every grouped stream that can spill opens this way.
#[rstest::rstest]
#[case::partial_hash(AggregateMode::Partial, false)]
#[case::partial_reduce_hash(AggregateMode::PartialReduce, false)]
#[case::final_hash(AggregateMode::Final, false)]
#[case::single_hash(AggregateMode::Single, false)]
#[case::clustered_partial(AggregateMode::Partial, true)]
#[case::clustered_final(AggregateMode::Final, true)]
#[case::clustered_single(AggregateMode::Single, true)]
#[tokio::test]
async fn test_aggregate_stream_opens_past_a_spill_line(
    #[case] mode: AggregateMode,
    #[case] sorted: bool,
) -> Result<()> {
    let plan = sum_by_a_b(mode, sorted)?;
    let clustering = if sorted {
        GroupClusteringMode::Partial(vec![0])
    } else {
        GroupClusteringMode::None
    };
    assert_eq!(plan.group_clustering_mode(), &clustering);
    let expected =
        collect(plan.execute(0, context(Arc::new(UnboundedMemoryPool::default()))?)?)
            .await?;

    let pool = SpillLinePool::new(64 * 1024 * 1024);
    let shared: Arc<dyn MemoryPool> = Arc::clone(&pool) as _;
    // Another consumer holds the pool past the line when the stream opens,
    // then frees its memory.
    let other = MemoryConsumer::new("other").register(&shared);
    other.grow(1024);
    pool.set_line(0);
    let stream = plan.execute(0, context(shared)?)?;
    drop(other);
    pool.set_line(usize::MAX);
    let actual = collect(stream).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    Ok(())
}

/// A final aggregate that spilled replays its runs through a merge and a table
/// that cannot spill. When other consumers hold the pool past its line while it
/// has memory left, the replay must still get memory and return every group.
#[tokio::test]
async fn test_aggregate_spill_replay_past_a_spill_line() -> Result<()> {
    let plan = sum_by_a_b(AggregateMode::Final, false)?;
    let input_schema = plan.input().schema();
    let pool = SpillLinePool::new(64 * 1024 * 1024);
    let shared: Arc<dyn MemoryPool> = Arc::clone(&pool) as _;
    let task = context(Arc::clone(&shared))?;
    let (sender, receiver) = mpsc::unbounded();
    let input = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&input_schema),
        receiver,
    ));
    let mut stream =
        FinalHashAggregateStream::new_with_input(&plan, &task, 0, input)?.into_stream();
    let other = MemoryConsumer::new("other").register(&shared);
    // Batch `k` holds the states of `(k % 4, 0..64)`, so every group is in two
    // batches and replay must add them up.
    for k in 0..8_i64 {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![k % 4; 64])),
            Arc::new(Int64Array::from_iter_values(0..64)),
            Arc::new(Int64Array::from(vec![1; 64])),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&input_schema), columns)?;
        sender.unbounded_send(Ok(batch)).unwrap();
        // A channel input returns Pending once drained, so each poll
        // aggregates exactly the batch just sent.
        assert!(stream.next().now_or_never().is_none());
        if k == 0 {
            // From the second batch on, another consumer holds the pool past
            // the line: every batch spills, and replay merges eight runs.
            other.grow(1024);
            pool.set_line(0);
        }
    }
    sender.close_channel();
    let output = collect(stream).await?;
    let mut groups = BTreeMap::new();
    for batch in &output {
        let a = batch.column(0).as_primitive::<Int64Type>();
        let b = batch.column(1).as_primitive::<Int64Type>();
        let s = batch.column(2).as_primitive::<Int64Type>();
        for row in 0..batch.num_rows() {
            let group = (a.value(row), b.value(row));
            assert!(
                groups.insert(group, s.value(row)).is_none(),
                "{group:?} twice"
            );
        }
    }
    let expected = (0..4)
        .flat_map(|a| (0..64).map(move |b| ((a, b), 2)))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(groups, expected);
    Ok(())
}

/// A final aggregate over input sorted by its whole group key cannot spill,
/// and one group's `ARRAY_AGG` state grows with every batch. When other
/// consumers hold the pool past its line while it has memory left, it must be
/// granted that memory as a consumer that cannot spill, and return the group.
#[tokio::test]
async fn test_fully_clustered_final_aggregate_grows_past_a_spill_line() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let group_by = PhysicalGroupBy::new_single(vec![(col("a", &schema)?, "a".into())]);
    let aggregates = vec![Arc::new(
        AggregateExprBuilder::new(array_agg_udaf(), vec![col("v", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("values")
            .build()?,
    )];
    let empty = TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?;
    let input_schema = AggregateExec::try_new(
        AggregateMode::Partial,
        group_by.clone(),
        aggregates.clone(),
        vec![None],
        empty,
        Arc::clone(&schema),
    )?
    .schema();
    let DataType::List(field) = input_schema.field(1).data_type() else {
        unreachable!("ARRAY_AGG state must be a list")
    };
    // Eight batches of 512 single-value states of the one group `a = 0`.
    let batches = (0..8_i64)
        .map(|batch| {
            let values = Int64Array::from_iter_values(batch * 512..(batch + 1) * 512);
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(vec![0; 512])),
                Arc::new(ListArray::new(
                    Arc::clone(field),
                    OffsetBuffer::from_lengths(std::iter::repeat_n(1, 512)),
                    Arc::new(values),
                    None,
                )),
            ];
            Ok(RecordBatch::try_new(Arc::clone(&input_schema), columns)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let input = TestMemoryExec::try_new(&[batches], Arc::clone(&input_schema), None)?
        .try_with_sort_information(vec![
            LexOrdering::new([PhysicalSortExpr::new_default(col("a", &input_schema)?)])
                .unwrap(),
        ])?;
    let plan = AggregateExec::try_new(
        AggregateMode::Final,
        group_by.as_final(),
        aggregates,
        vec![None],
        Arc::new(TestMemoryExec::update_cache(&Arc::new(input))),
        schema,
    )?;
    assert_eq!(plan.group_clustering_mode(), &GroupClusteringMode::Full);

    let pool = SpillLinePool::new(64 * 1024 * 1024);
    let shared: Arc<dyn MemoryPool> = Arc::clone(&pool) as _;
    let stream = plan.execute(0, context(Arc::clone(&shared))?)?;
    // Once the stream is open, another consumer holds the pool past the line.
    let other = MemoryConsumer::new("other").register(&shared);
    other.grow(1024);
    pool.set_line(0);
    let output = collect(stream).await?;
    let output = concat_batches(&output[0].schema(), &output)?;
    assert_eq!(output.num_rows(), 1);
    assert_eq!(output.column(0).as_primitive::<Int64Type>().value(0), 0);
    let values = output.column(1).as_list::<i32>().value(0);
    let mut values = values.as_primitive::<Int64Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(values, (0..8 * 512).collect::<Vec<i64>>());
    Ok(())
}
