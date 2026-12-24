// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fetching the first columns of a file's next row groups together with those
//! of the row group the decoder asks for, so that a remote store is waited for
//! once and not once a row group.

use std::collections::{HashSet, VecDeque};
use std::iter::Peekable;
use std::ops::Range;

use object_store::OBJECT_STORE_COALESCE_DEFAULT;
use parquet::arrow::push_decoder::{ParquetPushDecoder, PlannedRange, ScanPlan};

use crate::push_decoder::RgPlanEntry;

/// The ranges to fetch together with `requested`, which `decoder` has just
/// asked for, so that one fetch holds at most `max_bytes`.
///
/// Only the columns that a row group needs first are fetched ahead: those of
/// its first filter, or its output's if it has no filter. They are read in any
/// case, while all others depend on what the filter finds. So the store reads
/// the same bytes as without this, at the same time instead of in turn.
///
/// `filter_installed` says whether the decoder now runs the row filter, and is
/// `None` if the scan has none. The stream rebuilds the decoder where that
/// changes, which drops the bytes only the old one reads, so nothing is
/// fetched from there on.
pub(crate) fn next_row_groups(
    decoder: &ParquetPushDecoder,
    requested: &[Range<u64>],
    rg_plan: &VecDeque<RgPlanEntry>,
    filter_installed: Option<bool>,
    max_bytes: u64,
) -> Vec<Range<u64>> {
    let mut ahead = vec![];
    // Bytes fetched before are used up first.
    if rg_plan.len() < 2 || decoder.buffered_bytes() > 0 {
        return ahead;
    }
    let mut requested = requested.to_vec();
    requested.sort_unstable_by_key(|range| range.start);
    let mut held = requested.iter().fold(Held::default(), Held::with);
    if held.bytes >= max_bytes {
        return ahead;
    }

    // The row group being read comes first, its first columns first.
    let mut plan = decoder.scan_plan().peekable();
    let Some(current) = plan
        .peek()
        .filter(|page| covers(&requested, &page.range))
        .map(|page| page.row_group)
    else {
        return ahead;
    };
    let mut columns = HashSet::new();
    let planned = row_group_ranges(&mut plan, current, |page| {
        let wanted = covers(&requested, &page.range);
        if wanted {
            columns.insert(page.column);
        }
        wanted
    });
    // The decoder asks for a column chunk whole. If its pages do not fill it,
    // they would be read a second time with it.
    if !requested.iter().all(|range| covers(&planned, range)) {
        return ahead;
    }

    // `rg_plan` may still start with row groups that the decoder finished
    // without a reader.
    let mut alike = rg_plan
        .iter()
        .skip_while(|entry| entry.rg_index != current)
        .skip(1)
        .take_while(|entry| filter_installed.is_none_or(|on| on != entry.fully_matched));
    while let Some(row_group) = plan.peek().map(|page| page.row_group)
        && alike.any(|entry| entry.rg_index == row_group)
    {
        let ranges =
            row_group_ranges(&mut plan, row_group, |page| columns.contains(&page.column));
        // A store would read ranges of two row groups near each other in one
        // request, with the gap, and a cache would keep them as one.
        let near = ranges
            .first()
            .is_some_and(|range| range.start <= held.end + OBJECT_STORE_COALESCE_DEFAULT);
        held = ranges.iter().fold(held, Held::with);
        if near || held.bytes > max_bytes {
            break;
        }
        ahead.extend(ranges);
    }
    ahead
}

/// The ranges that `plan`, which has come to `row_group`, reads of its `wanted`
/// pages, in file order. Adjoining pages of a column are one range, as the
/// decoder may ask for them as one and takes it only from a buffer that holds
/// all of it.
fn row_group_ranges(
    plan: &mut Peekable<ScanPlan>,
    row_group: usize,
    mut wanted: impl FnMut(&PlannedRange) -> bool,
) -> Vec<Range<u64>> {
    let mut pages = vec![];
    while let Some(page) = plan.next_if(|page| page.row_group == row_group) {
        if !page.is_empty() && wanted(&page) {
            pages.push(page);
        }
    }
    pages.sort_unstable_by_key(|page| page.range.start);
    pages
        .chunk_by(|a, b| a.column == b.column && a.range.end == b.range.start)
        .map(|run| run[0].range.start..run[run.len() - 1].range.end)
        .collect()
}

/// Whether one of `ranges`, sorted and apart, holds all of `range`.
fn covers(ranges: &[Range<u64>], range: &Range<u64>) -> bool {
    let next = ranges.partition_point(|r| r.start <= range.start);
    next > 0 && range.end <= ranges[next - 1].end
}

/// The bytes held for ranges added in file order. A store that reads ranges
/// near each other in one request holds the gaps between them too.
#[derive(Clone, Copy, Default)]
struct Held {
    bytes: u64,
    end: u64,
}

impl Held {
    fn with(self, range: &Range<u64>) -> Self {
        let gap = range.start.saturating_sub(self.end);
        let near = self.bytes > 0 && gap <= OBJECT_STORE_COALESCE_DEFAULT;
        Self {
            bytes: self.bytes + (range.end - range.start) + if near { gap } else { 0 },
            end: range.end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use arrow::array::{AsArray, Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use bytes::Bytes;
    use datafusion_common::Result;
    use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_datasource::{PartitionedFile, TableSchema};
    use datafusion_execution::TaskContext;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::{Expr, col, lit};
    use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
    use datafusion_physical_expr::planner::logical2physical;
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::common::collect;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use futures::FutureExt;
    use futures::future::{BoxFuture, ready};
    use object_store::coalesce_ranges;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::{
        ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelector,
    };
    use parquet::arrow::async_reader::AsyncFileReader;
    use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
    use parquet::file::properties::WriterProperties;

    use crate::source::ParquetSource;
    use crate::{ParquetFileReaderFactory, ParquetRowSelection};

    const A: usize = 0;
    const C: usize = 1;
    const B: usize = 2;
    const PAD: usize = 3;
    const ROWS: usize = 1000;
    const KIB: u64 = 1024;

    /// Four row groups of `ROWS` rows in pages of 100. `a` counts the rows. `b`
    /// has every even number below 2000 in each row group, but 501 in row 2500.
    /// A row group is about 10 KiB of each, with 100 KiB of `c` between them, and
    /// `pad`, by default over 1 MiB, before the next.
    #[derive(Debug, Clone)]
    struct File {
        bytes: Bytes,
        metadata: Arc<ParquetMetaData>,
        fetches: Arc<Mutex<Vec<Vec<Range<u64>>>>>,
        /// The bytes read by a store that merges ranges near each other.
        read: Arc<AtomicU64>,
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("c", DataType::Utf8, false),
            Field::new("b", DataType::Int64, false),
            Field::new("pad", DataType::Utf8, false),
        ]))
    }

    impl File {
        fn new(pad: usize) -> Self {
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(ROWS))
                .set_data_page_row_count_limit(100)
                .set_write_batch_size(100)
                .build();
            let mut bytes = vec![];
            let mut writer =
                ArrowWriter::try_new(&mut bytes, schema(), Some(props)).unwrap();
            let rows = 0..4 * ROWS as i64;
            let b = |row: i64| match row {
                2500 => 501,
                row => row * 7919 % 1000 * 2,
            };
            let batch = RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.clone())),
                    Arc::new(StringArray::from_iter_values(
                        rows.clone().map(|row| format!("{row:0100}")),
                    )),
                    Arc::new(Int64Array::from_iter_values(rows.clone().map(b))),
                    Arc::new(StringArray::from_iter_values(
                        rows.map(|row| format!("{row:0pad$}")),
                    )),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            let bytes = Bytes::from(bytes);
            let options = ArrowReaderOptions::new()
                .with_page_index_policy(PageIndexPolicy::Required);
            let metadata = ArrowReaderMetadata::load(&bytes, options).unwrap();
            Self {
                bytes,
                metadata: Arc::clone(metadata.metadata()),
                fetches: Arc::default(),
                read: Arc::default(),
            }
        }

        /// The row group and column that a fetched range starts in.
        fn chunk(&self, range: &Range<u64>) -> Chunk {
            let row_groups = self.metadata.row_groups().iter().enumerate();
            row_groups
                .flat_map(|(rg, meta)| {
                    let columns = meta.columns().iter().enumerate();
                    columns.map(move |(column, chunk)| (rg, column, chunk.byte_range()))
                })
                .find(|(_, _, (start, len))| (*start..start + len).contains(&range.start))
                .map(|(rg, column, _)| (rg, column))
                .unwrap()
        }
    }

    impl ParquetFileReaderFactory for File {
        fn create_reader(
            &self,
            _partition_index: usize,
            _file: PartitionedFile,
            _metadata_size_hint: Option<usize>,
            _metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            Ok(Box::new(self.clone()))
        }
    }

    impl AsyncFileReader for File {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            async move { Ok(self.get_byte_ranges(vec![range]).await?.remove(0)) }.boxed()
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            self.fetches.lock().unwrap().push(ranges.clone());
            async move {
                let fetch = |range: Range<u64>| {
                    self.read
                        .fetch_add(range.end - range.start, Ordering::Relaxed);
                    let bytes =
                        self.bytes.slice(range.start as usize..range.end as usize);
                    ready(Ok(bytes))
                };
                coalesce_ranges(&ranges, fetch, OBJECT_STORE_COALESCE_DEFAULT).await
            }
            .boxed()
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            let metadata = Arc::clone(&self.metadata);
            async move { Ok(metadata) }.boxed()
        }
    }

    #[derive(Default)]
    struct Scan {
        columns: Vec<usize>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
        selection: Option<RowSelection>,
        limit: Option<usize>,
        /// Whether `pad` is a few bytes a row, so that row groups are small.
        small: bool,
    }

    /// A row group and a column.
    type Chunk = (usize, usize);

    /// The first output column, and what each fetch reads.
    type Read = (Vec<i64>, Vec<Vec<Chunk>>);

    impl Scan {
        fn of(columns: &[usize]) -> Self {
            Self {
                columns: columns.to_vec(),
                ..Self::default()
            }
        }

        fn filter(mut self, predicate: &Expr) -> Self {
            self.predicate = Some(logical2physical(predicate, &schema()));
            self
        }

        async fn run(&self, max_bytes: Option<u64>) -> (Read, u64) {
            let file = File::new(if self.small { 0 } else { 1200 });
            let mut source = ParquetSource::new(TableSchema::from(schema()))
                .with_parquet_file_reader_factory(Arc::new(file.clone()))
                .with_pushdown_filters(true)
                .with_read_ahead_bytes(max_bytes);
            if let Some(predicate) = &self.predicate {
                source = source.with_predicate(Arc::clone(predicate));
            }
            let mut part = PartitionedFile::new("file", file.bytes.len() as u64);
            if let Some(selection) = &self.selection {
                part = part.with_extension(ParquetRowSelection::new(selection.clone()));
            }
            let url = ObjectStoreUrl::local_filesystem();
            let config = FileScanConfigBuilder::new(url, Arc::new(source))
                .with_file(part)
                .with_projection_indices(Some(self.columns.clone()))
                .unwrap()
                .with_limit(self.limit)
                .build();
            let scan = DataSourceExec::from_data_source(config);
            let stream = scan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let rows = collect(stream)
                .await
                .unwrap()
                .iter()
                .flat_map(|batch| batch.column(0).as_primitive::<Int64Type>().values())
                .copied()
                .collect();
            let fetches = file.fetches.lock().unwrap();
            let chunks = fetches.iter().map(|ranges| {
                let mut chunks: Vec<_> = ranges.iter().map(|r| file.chunk(r)).collect();
                chunks.sort_unstable();
                chunks.dedup();
                chunks
            });
            ((rows, chunks.collect()), file.read.load(Ordering::Relaxed))
        }

        /// The scan's fetches when it may hold `max_bytes`, having checked that
        /// it returns the rows and reads the bytes it does without reading ahead.
        async fn ahead(&self, max_bytes: u64) -> Read {
            let ((rows, fetches), bytes) = self.run(Some(max_bytes)).await;
            let ((expected, _), needed) = self.run(None).await;
            assert_eq!(rows, expected);
            assert_eq!(bytes, needed, "bytes read");
            (rows, fetches)
        }
    }

    #[tokio::test]
    async fn output_columns_of_all_row_groups_in_one_fetch() {
        let scan = Scan::of(&[A]);
        let (rows, fetches) = scan.ahead(8 * KIB * KIB).await;
        assert_eq!(rows, (0..4000).collect::<Vec<_>>());
        assert_eq!(fetches, [[(0, A), (1, A), (2, A), (3, A)]]);

        let ((_, fetches), _) = scan.run(None).await;
        assert_eq!(fetches, [[(0, A)], [(1, A)], [(2, A)], [(3, A)]]);
    }

    /// Row groups 1 and 2 match in full by their statistics, so their filter is
    /// taken off: what was fetched for it would be dropped and `b` read instead.
    #[tokio::test]
    async fn stops_where_the_filter_comes_off_or_on() {
        let range = col("a").gt_eq(lit(500i64)).and(col("a").lt(lit(3500i64)));
        let (rows, fetches) = Scan::of(&[B]).filter(&range).ahead(8 * KIB * KIB).await;
        assert_eq!(rows.len(), 3000);
        let expected: [&[Chunk]; 5] = [
            &[(0, A)],
            &[(0, B)],
            &[(1, B), (2, B)],
            &[(3, A)],
            &[(3, B)],
        ];
        assert_eq!(fetches, expected);
    }

    /// The decoder passes over row groups 0, 1 and 3 without a word. Their
    /// output columns are not read, nor those of row group 2 before its filter
    /// has found the row.
    #[tokio::test]
    async fn output_columns_only_where_the_filter_finds_rows() {
        let one = col("b").eq(lit(501i64));
        let (rows, fetches) = Scan::of(&[A]).filter(&one).ahead(8 * KIB * KIB).await;
        assert_eq!(rows, [2500]);
        let expected: [&[Chunk]; 2] = [&[(0, B), (1, B), (2, B), (3, B)], &[(2, A)]];
        assert_eq!(fetches, expected);

        // With room for two row groups, the second fetch starts at row group 2,
        // while the plan's front is still row group 0.
        let (rows, fetches) = Scan::of(&[A]).filter(&one).ahead(25 * KIB).await;
        assert_eq!(rows, [2500]);
        let expected: [&[Chunk]; 3] = [&[(0, B), (1, B)], &[(2, B), (3, B)], &[(2, A)]];
        assert_eq!(fetches, expected);
    }

    #[tokio::test]
    async fn only_pages_with_selected_rows() {
        let selection = RowSelection::from(vec![
            RowSelector::select(500),
            RowSelector::skip(1600),
            RowSelector::select(100),
            RowSelector::skip(300),
            RowSelector::select(1500),
        ]);
        let scan = Scan {
            selection: Some(selection),
            ..Scan::of(&[A])
        };
        let (rows, fetches) = scan.ahead(8 * KIB * KIB).await;
        let expected = (0..500).chain(2100..2200).chain(2500..4000);
        assert_eq!(rows, expected.collect::<Vec<_>>());
        assert_eq!(fetches, [[(0, A), (2, A), (3, A)]]);
    }

    /// A scan that may end inside the file fetches nothing it may not read.
    #[tokio::test]
    async fn off_with_a_limit_or_a_filter_that_can_change() {
        let one = col("b").eq(lit(500i64));
        let scan = Scan {
            limit: Some(1),
            ..Scan::of(&[A]).filter(&one)
        };
        let (rows, fetches) = scan.ahead(8 * KIB * KIB).await;
        assert_eq!(rows, [750]);
        assert_eq!(fetches, [[(0, B)], [(0, A)]]);

        let open = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("b", B))],
            logical2physical(&one, &schema()),
        ));
        let scan = Scan {
            predicate: Some(Arc::clone(&open) as Arc<dyn PhysicalExpr>),
            ..Scan::of(&[A])
        };
        let (_, fetches) = scan.ahead(8 * KIB * KIB).await;
        assert_eq!(fetches.len(), 8);
        open.mark_complete();
        let (_, fetches) = scan.ahead(8 * KIB * KIB).await;
        assert_eq!(fetches.len(), 5);
        assert_eq!(fetches[0], [(0, B), (1, B), (2, B), (3, B)]);
    }

    /// `c` is not read, but a store that merges near ranges holds it: `a` and `b`
    /// of two row groups are about 250 KiB with it, of four 80 without.
    #[tokio::test]
    async fn gaps_count_and_a_large_row_group_is_read_alone() {
        let (_, fetches) = Scan::of(&[A, B]).ahead(300 * KIB).await;
        let pair = |rg: usize| vec![(rg, A), (rg, B), (rg + 1, A), (rg + 1, B)];
        assert_eq!(fetches, [pair(0), pair(2)]);

        let (_, fetches) = Scan::of(&[A, C]).ahead(100 * KIB).await;
        assert_eq!(fetches.len(), 4);
    }

    /// Ranges of two row groups near each other, or adjoining, would become one
    /// request: with the gap between them, and under another cache key.
    #[tokio::test]
    async fn small_row_groups_are_read_as_before() {
        let scan = |columns: &[usize]| Scan {
            small: true,
            ..Scan::of(columns)
        };
        let (_, fetches) = scan(&[A]).ahead(8 * KIB * KIB).await;
        assert_eq!(fetches.len(), 4);
        let (_, fetches) = scan(&[A, C, B, PAD]).ahead(8 * KIB * KIB).await;
        assert_eq!(fetches.len(), 4);
    }
}
