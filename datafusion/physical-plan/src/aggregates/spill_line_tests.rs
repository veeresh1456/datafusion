// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Grouped aggregate streams under a pool that refuses consumers that can
//! spill once other consumers hold the pool past a line, while it has memory
//! left (see [`SpillLinePool`]).

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, ListArray};
use arrow::buffer::OffsetBuffer;
use arrow::compute::concat_batches;
use arrow::datatypes::Int64Type;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_functions_aggregate::array_agg::array_agg_udaf;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::LexOrdering;

use super::{AggregateExec, AggregateMode, GroupClusteringMode, PhysicalGroupBy};
use crate::ExecutionPlan;
use crate::common::collect;
use crate::test::{SpillLinePool, TestMemoryExec};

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
