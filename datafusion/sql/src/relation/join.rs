// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::expr::reject_window_functions;
use crate::planner::{ContextProvider, PlannerContext, SqlToRel};
use datafusion_common::metadata::written_name;
use datafusion_common::{
    Column, DFSchema, HashMap, Result, TableReference, not_impl_err, plan_datafusion_err,
    plan_err,
};
use datafusion_expr::expr::Alias;
use datafusion_expr::{Expr, JoinType, LogicalPlan, LogicalPlanBuilder, Projection};
use sqlparser::ast::{
    Join, JoinConstraint, JoinOperator, ObjectName, TableFactor, TableWithJoins,
};
use std::collections::HashSet;
use std::sync::Arc;

const JOIN_ON_HELP: &str =
    "Compute the window function in a subquery and join on its result";

impl<S: ContextProvider> SqlToRel<'_, S> {
    pub(crate) fn plan_table_with_joins(
        &self,
        t: TableWithJoins,
        planner_context: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let mut left = if is_lateral(&t.relation) {
            self.create_relation_subquery(t.relation, planner_context)?
        } else {
            self.create_relation(t.relation, planner_context)?
        };
        let old_outer_from_schema = planner_context.outer_from_schema();
        for join in t.joins {
            planner_context.extend_outer_from_schema(left.schema())?;
            left = self.parse_relation_join(left, join, planner_context)?;
        }
        planner_context.set_outer_from_schema(old_outer_from_schema);
        Ok(left)
    }

    pub(crate) fn parse_relation_join(
        &self,
        left: LogicalPlan,
        join: Join,
        planner_context: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let right = if is_lateral_join(&join)? {
            self.create_relation_subquery(join.relation, planner_context)?
        } else {
            self.create_relation(join.relation, planner_context)?
        };
        let (left, right) = name_shared_columns(left, right)?;
        match join.join_operator {
            JoinOperator::LeftOuter(constraint) | JoinOperator::Left(constraint) => {
                self.parse_join(left, right, constraint, JoinType::Left, planner_context)
            }
            JoinOperator::RightOuter(constraint) | JoinOperator::Right(constraint) => {
                self.parse_join(left, right, constraint, JoinType::Right, planner_context)
            }
            JoinOperator::Inner(constraint) | JoinOperator::Join(constraint) => {
                self.parse_join(left, right, constraint, JoinType::Inner, planner_context)
            }
            JoinOperator::LeftSemi(constraint) => self.parse_join(
                left,
                right,
                constraint,
                JoinType::LeftSemi,
                planner_context,
            ),
            JoinOperator::RightSemi(constraint) => self.parse_join(
                left,
                right,
                constraint,
                JoinType::RightSemi,
                planner_context,
            ),
            JoinOperator::LeftAnti(constraint) => self.parse_join(
                left,
                right,
                constraint,
                JoinType::LeftAnti,
                planner_context,
            ),
            JoinOperator::RightAnti(constraint) => self.parse_join(
                left,
                right,
                constraint,
                JoinType::RightAnti,
                planner_context,
            ),
            JoinOperator::FullOuter(constraint) => {
                self.parse_join(left, right, constraint, JoinType::Full, planner_context)
            }
            JoinOperator::CrossJoin(JoinConstraint::None) => {
                self.parse_cross_join(left, right)
            }
            JoinOperator::AsOf {
                match_condition,
                constraint,
            } => self.parse_asof_join(
                left,
                right,
                match_condition,
                constraint,
                planner_context,
            ),
            other => not_impl_err!("Unsupported JOIN operator {other:?}"),
        }
    }

    fn parse_asof_join(
        &self,
        left: LogicalPlan,
        right: LogicalPlan,
        sql_match_condition: sqlparser::ast::Expr,
        constraint: JoinConstraint,
        planner_context: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let join_schema = left.schema().join(right.schema())?;
        let match_condition =
            self.sql_to_expr(sql_match_condition, &join_schema, planner_context)?;

        match constraint {
            JoinConstraint::On(sql_on) => {
                let window_span = self.window_function_span(&sql_on, &HashMap::new());
                let on = self.sql_to_expr(sql_on, &join_schema, planner_context)?;
                reject_window_functions(&on, "JOIN ON", JOIN_ON_HELP, window_span)?;
                LogicalPlanBuilder::from(left)
                    .asof_join_on(right, Some(on), match_condition)?
                    .build()
            }
            JoinConstraint::Using(object_names) => {
                let keys = object_names
                    .into_iter()
                    .map(|object_name| {
                        let ObjectName(mut object_names) = object_name;
                        if object_names.len() != 1 {
                            return not_impl_err!(
                                "Invalid identifier in ASOF USING clause. Expected single identifier, got {}",
                                ObjectName(object_names)
                            );
                        }
                        let id = object_names.swap_remove(0);
                        id.as_ident()
                            .ok_or_else(|| {
                                plan_datafusion_err!(
                                    "Expected identifier in ASOF USING clause"
                                )
                            })
                            .map(|ident| {
                                Column::from_name(
                                    self.ident_normalizer.normalize(ident.clone()),
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                check_keys_written_once(&left, &right, &keys)?;
                LogicalPlanBuilder::from(left)
                    .asof_join_using(right, keys, match_condition)?
                    .build()
            }
            JoinConstraint::None => LogicalPlanBuilder::from(left)
                .asof_join_on(right, None, match_condition)?
                .build(),
            JoinConstraint::Natural => plan_err!("NATURAL ASOF JOIN is not supported"),
        }
    }

    fn parse_cross_join(
        &self,
        left: LogicalPlan,
        right: LogicalPlan,
    ) -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(left).cross_join(right)?.build()
    }

    fn parse_join(
        &self,
        left: LogicalPlan,
        right: LogicalPlan,
        constraint: JoinConstraint,
        join_type: JoinType,
        planner_context: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        match constraint {
            JoinConstraint::On(sql_expr) => {
                let join_schema = left.schema().join(right.schema())?;
                // parse ON expression
                self.warn_on_null_equality_predicate(&sql_expr);
                let window_span = self.window_function_span(&sql_expr, &HashMap::new());
                let expr = self.sql_to_expr(sql_expr, &join_schema, planner_context)?;
                // A join condition is evaluated before window functions are
                // computed, so they may not appear in it
                reject_window_functions(&expr, "JOIN ON", JOIN_ON_HELP, window_span)?;
                LogicalPlanBuilder::from(left)
                    .join_on(right, join_type, Some(expr))?
                    .build()
            }
            JoinConstraint::Using(object_names) => {
                let keys = object_names
                    .into_iter()
                    .map(|object_name| {
                        let ObjectName(mut object_names) = object_name;
                        if object_names.len() != 1 {
                            not_impl_err!(
                                "Invalid identifier in USING clause. Expected single identifier, got {}", ObjectName(object_names)
                            )
                        } else {
                            let id = object_names.swap_remove(0);
                            id.as_ident()
                                .ok_or_else(|| {
                                    plan_datafusion_err!(
                                        "Expected identifier in USING clause"
                                    )
                                })
                                .map(|ident| Column::from_name(self.ident_normalizer.normalize(ident.clone())))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;

                check_keys_written_once(&left, &right, &keys)?;
                LogicalPlanBuilder::from(left)
                    .join_using(right, join_type, keys)?
                    .build()
            }
            JoinConstraint::Natural => {
                let right_cols: HashSet<&str> = right
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| written_name(f))
                    .collect();
                // In the left side's order, which `*` has them in
                let keys: Vec<Column> = left
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| written_name(f))
                    .filter(|f| right_cols.contains(f))
                    .map(Column::from_name)
                    .collect();
                check_keys_written_once(&left, &right, &keys)?;
                if keys.is_empty() {
                    self.parse_cross_join(left, right)
                } else {
                    LogicalPlanBuilder::from(left)
                        .join_using(right, join_type, keys)?
                        .build()
                }
            }
            JoinConstraint::None => LogicalPlanBuilder::from(left)
                .join_on(right, join_type, [])?
                .build(),
        }
    }
}

/// The two sides of a join, where a column without a table, of a subquery or VALUES
/// without an alias, gets one if the other side has a column of its name too. A schema
/// can't hold both otherwise. A side that refers to an outer query, as a LATERAL does,
/// stays as it is.
pub(crate) fn name_shared_columns(
    left: LogicalPlan,
    right: LogicalPlan,
) -> Result<(LogicalPlan, LogicalPlan)> {
    let is_shared = has_shared_column(left.schema(), right.schema())
        || has_shared_column(right.schema(), left.schema());
    if !is_shared
        || !left.all_out_ref_exprs().is_empty()
        || !right.all_out_ref_exprs().is_empty()
    {
        return Ok((left, right));
    }
    let right = name_columns_shared_with(left.schema(), right)?;
    let left = name_columns_shared_with(right.schema(), left)?;
    Ok((left, right))
}

/// Whether `schema` has a column without a table whose name `other` has too.
fn has_shared_column(schema: &DFSchema, other: &DFSchema) -> bool {
    schema.iter().any(|(table, field)| {
        table.is_none() && other.has_column_with_unqualified_name(field.name())
    })
}

fn name_columns_shared_with(other: &DFSchema, plan: LogicalPlan) -> Result<LogicalPlan> {
    let schema = plan.schema();
    // A projection would lose the keys that an earlier join has merged
    if !has_shared_column(schema, other) || !schema.merged_keys().is_empty() {
        return Ok(plan);
    }
    let is_taken = |name: &TableReference| {
        let mut tables = schema.iter().chain(other.iter());
        tables.any(|(table, _)| table == Some(name))
    };
    let mut name = TableReference::bare("unnamed_subquery");
    let mut count = 0;
    while is_taken(&name) {
        count += 1;
        name = TableReference::bare(format!("unnamed_subquery_{count}"));
    }
    let exprs = schema
        .iter()
        .map(|(table, field)| {
            let column = Expr::Column(Column::from((table, field)));
            if table.is_none() && other.has_column_with_unqualified_name(field.name()) {
                Expr::Alias(Alias::new(column, Some(name.clone()), field.name()))
            } else {
                column
            }
        })
        .collect();
    Projection::try_new(exprs, Arc::new(plan)).map(LogicalPlan::Projection)
}

/// Errors if a `USING` or `NATURAL` join's key is the name of two columns of one side.
fn check_keys_written_once(
    left: &LogicalPlan,
    right: &LogicalPlan,
    keys: &[Column],
) -> Result<()> {
    keys.iter().try_for_each(|key| {
        left.schema().check_written_once(None, &key.name)?;
        right.schema().check_written_once(None, &key.name)
    })
}

/// Returns `true` if the given [`TableFactor`] is lateral.
pub(crate) fn is_lateral(factor: &TableFactor) -> bool {
    match factor {
        TableFactor::Derived { lateral, .. } => *lateral,
        TableFactor::Function { lateral, .. } => *lateral,
        TableFactor::UNNEST { .. } => true,
        _ => false,
    }
}

/// Returns `true` if the given [`Join`] is lateral.
pub(crate) fn is_lateral_join(join: &Join) -> Result<bool> {
    let is_lateral_syntax = is_lateral(&join.relation);
    let is_apply_syntax = match join.join_operator {
        JoinOperator::FullOuter(..)
        | JoinOperator::Right(..)
        | JoinOperator::RightOuter(..)
        | JoinOperator::RightAnti(..)
        | JoinOperator::RightSemi(..)
            if is_lateral_syntax =>
        {
            return not_impl_err!(
                "LATERAL syntax is not supported for \
                 FULL OUTER and RIGHT [OUTER | ANTI | SEMI] joins"
            );
        }
        JoinOperator::CrossApply | JoinOperator::OuterApply => true,
        _ => false,
    };
    Ok(is_lateral_syntax || is_apply_syntax)
}
