// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Grouped aggregate streams under a pool that refuses consumers that can
//! spill once other consumers hold the pool past a line, while it has memory
//! left (see [`SpillLinePool`]).

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array};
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
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::LexOrdering;

use super::{
    AggregateExec, AggregateInputMode, AggregateMode, GroupClusteringMode,
    PhysicalGroupBy,
};
use crate::ExecutionPlan;
use crate::common::collect;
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
