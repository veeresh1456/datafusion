// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::VecDeque;

use crate::spill::{VIEW_SIZE_BYTES, gc_columns, spilled_row_sizes::column_bytes};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, RecordBatch, UInt32Array};
use arrow::buffer::Buffer;
use arrow::compute::{BatchCoalescer, filter_record_batch, prep_null_mask_filter};
use arrow::datatypes::{DataType, SchemaRef};
use arrow_select::take::take_record_batch;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{Result, assert_or_internal_err};

/// An output batch ends before its rows pass this many bytes, however few they
/// are. Batches without long values (text, binary, structs and lists) are not
/// measured: the target number of rows bounds them.
pub(crate) const MAX_BATCH_BYTES: usize = 10 * 1024 * 1024;

/// Concatenate multiple [`RecordBatch`]es and apply a limit
///
/// An output batch ends at the target number of rows, or before its rows pass
/// 10 MiB. Only what is about to be copied is cut to that size, which is the
/// rows a filter keeps: a pushed batch that is larger by itself already exists,
/// and may share its buffers with other batches (as a join's output does with
/// its build side), so cutting it would free nothing.
///
/// See [`BatchCoalescer`] for more details on how this works.
#[derive(Debug)]
pub struct LimitedBatchCoalescer {
    /// The arrow structure that builds the output batches
    inner: BatchCoalescer,
    /// What the rows buffered in `inner` hold
    buffered: BufferedBytes,
    /// Rows to filter that are too many bytes to copy at once. They are cut and
    /// copied piece by piece, as output batches are asked for.
    waiting: VecDeque<(RecordBatch, BooleanArray)>,
    /// Total number of rows returned so far
    total_rows: usize,
    /// Limit: maximum number of rows to fetch, `None` means fetch all rows
    fetch: Option<usize>,
    /// Indicates if the coalescer is finished
    finished: bool,
}

/// Status returned by [`LimitedBatchCoalescer::push_batch`]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushBatchStatus {
    /// The limit has **not** been reached, and more batches can be pushed
    Continue,
    /// The limit **has** been reached after processing this batch
    /// The caller should call [`LimitedBatchCoalescer::finish`]
    /// to flush any buffered rows and stop pushing more batches.
    LimitReached,
}

/// The bytes of the rows buffered for the next output batch.
#[derive(Debug, Default)]
struct BufferedBytes {
    /// All of them
    bytes: usize,
    /// The buffers of the views that were not looked at. No row is until these
    /// come to half of [`MAX_BATCH_BYTES`], so short values never are.
    unmeasured: usize,
    /// The buffers that the rows share. The rows keep them alive, so no other
    /// buffer can take the address of one.
    shared: RecordBatchMemoryCounter,
}

impl LimitedBatchCoalescer {
    /// Create a new `BatchCoalescer`
    ///
    /// # Arguments
    /// - `schema` - the schema of the output batches
    /// - `target_batch_size` - the minimum number of rows for each
    ///   output batch (until limit reached)
    /// - `fetch` - the maximum number of rows to fetch, `None` means fetch all rows
    pub fn new(
        schema: SchemaRef,
        target_batch_size: usize,
        fetch: Option<usize>,
    ) -> Self {
        Self {
            inner: BatchCoalescer::new(schema, target_batch_size)
                .with_biggest_coalesce_batch_size(Some(target_batch_size / 2)),
            buffered: BufferedBytes::default(),
            waiting: VecDeque::new(),
            total_rows: 0,
            fetch,
            finished: false,
        }
    }

    /// Return the schema of the output batches
    pub fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    /// Pushes the next [`RecordBatch`] into the coalescer and returns its status.
    ///
    /// # Arguments
    /// * `batch` - The [`RecordBatch`] to append.
    ///
    /// # Returns
    /// * [`PushBatchStatus::Continue`] - More batches can still be pushed.
    /// * [`PushBatchStatus::LimitReached`] - The row limit was reached after processing
    ///   this batch. The caller should call [`Self::finish`] before retrieving the
    ///   remaining buffered batches.
    ///
    /// # Errors
    /// Returns an error if called after [`Self::finish`] or if the internal push
    /// operation fails.
    pub fn push_batch(&mut self, batch: RecordBatch) -> Result<PushBatchStatus> {
        assert_or_internal_err!(
            !self.finished,
            "LimitedBatchCoalescer: cannot push batch after finish"
        );
        self.gather_waiting()?;

        // if we are at the limit, return LimitReached
        if let Some(fetch) = self.fetch {
            // limit previously reached
            if self.total_rows >= fetch {
                return Ok(PushBatchStatus::LimitReached);
            }

            // limit now reached
            if self.total_rows + batch.num_rows() >= fetch {
                // Limit is reached
                let remaining_rows = fetch - self.total_rows;
                debug_assert!(remaining_rows > 0);

                let batch_head = batch.slice(0, remaining_rows);
                self.total_rows += batch_head.num_rows();
                self.gather(batch_head)?;
                return Ok(PushBatchStatus::LimitReached);
            }
        }

        // Limit not reached, push the entire batch
        self.total_rows += batch.num_rows();
        self.gather(batch)?;

        Ok(PushBatchStatus::Continue)
    }

    /// Pushes the next [`RecordBatch`] into the coalescer after applying `filter`,
    /// avoiding a separate materialization pass compared to calling
    /// [`filter_record_batch`] followed by [`Self::push_batch`].
    ///
    /// Batches with `Utf8View` or `BinaryView` columns that reference data
    /// buffers are filtered first and then pushed with [`Self::push_batch`]:
    /// arrow's fused path keeps the whole input data buffers alive for the few
    /// selected strings, while [`Self::push_batch`] copies them into compact
    /// buffers.
    pub fn push_batch_with_filter(
        &mut self,
        batch: RecordBatch,
        filter: &BooleanArray,
    ) -> Result<PushBatchStatus> {
        assert_or_internal_err!(
            !self.finished,
            "LimitedBatchCoalescer: cannot push batch after finish"
        );

        let Some(fetch) = self.fetch else {
            self.gather_kept(batch, filter)?;
            return Ok(PushBatchStatus::Continue);
        };

        if self.total_rows >= fetch {
            return Ok(PushBatchStatus::LimitReached);
        }

        let selected_count = filter.true_count();
        if self.total_rows + selected_count >= fetch {
            let remaining = fetch - self.total_rows;
            let mask = match filter.null_count() {
                0 => filter.clone(),
                _ => prep_null_mask_filter(filter),
            };
            let end = mask
                .values()
                .set_indices()
                .nth(remaining - 1)
                .map_or(0, |i| i + 1);
            self.total_rows += remaining;
            self.gather_kept(batch.slice(0, end), &mask.slice(0, end))?;
            return Ok(PushBatchStatus::LimitReached);
        }

        self.total_rows += selected_count;
        self.gather_kept(batch, filter)?;
        Ok(PushBatchStatus::Continue)
    }

    /// Adds the rows of `batch` that `filter` keeps, or lets them wait.
    fn gather_kept(&mut self, batch: RecordBatch, filter: &BooleanArray) -> Result<()> {
        self.gather_waiting()?;
        if !batch.columns().iter().any(has_long_values) {
            return Ok(self.inner.push_batch_with_filter(batch, filter)?);
        }
        if copied_bytes(&batch) > MAX_BATCH_BYTES {
            self.waiting.push_back((batch, filter.clone()));
            return Ok(());
        }
        let kept = filter_record_batch(&batch, filter)?;
        if kept.num_rows() == batch.num_rows() {
            return self.gather(kept);
        }
        self.gather_picked(kept)
    }

    /// Adds rows picked from a batch that is dropped then. Structs and lists of
    /// views (jsonb is one) that use under half of the buffers they hold are
    /// copied, which frees those. Arrow does so for top-level views, but
    /// concatenates nested ones, which keeps every buffer of every input batch.
    ///
    /// No more than [`MAX_BATCH_BYTES`] are copied: rows that share a long value
    /// would each get their own.
    fn gather_picked(&mut self, batch: RecordBatch) -> Result<()> {
        let mut left = MAX_BATCH_BYTES;
        let mut sparse = vec![];
        for (i, column) in batch.columns().iter().enumerate() {
            if !column.data_type().is_nested() || !has_views(column.data_type()) {
                continue;
            }
            let bytes = column_bytes(column);
            let held = RecordBatchMemoryCounter::new().count_array(column);
            if bytes <= left && held > 2 * bytes {
                left -= bytes;
                sparse.push(i);
            }
        }
        match batch.num_rows() == 0 || sparse.is_empty() {
            true => self.gather(batch),
            false => self.gather(gc_columns(&batch, &sparse)?),
        }
    }

    fn gather_waiting(&mut self) -> Result<()> {
        while !self.waiting.is_empty() {
            self.gather_piece()?;
        }
        Ok(())
    }

    /// Cuts the first of the waiting batches in two, or copies its rows if few
    /// enough. `take` gives them buffers of their own, where a filter that keeps
    /// every row would return a slice of the whole batch.
    fn gather_piece(&mut self) -> Result<()> {
        let Some((batch, mask)) = self.waiting.pop_front() else {
            return Ok(());
        };
        let (rows, half) = (batch.num_rows(), batch.num_rows() / 2);
        if half > 0 && copied_bytes(&batch) > MAX_BATCH_BYTES {
            let cut = |from, rows| (batch.slice(from, rows), mask.slice(from, rows));
            self.waiting.push_front(cut(half, rows - half));
            self.waiting.push_front(cut(0, half));
            return Ok(());
        }
        let kept = (0..rows).filter(|row| mask.is_valid(*row) && mask.value(*row));
        let rows = UInt32Array::from_iter_values(kept.map(|row| row as u32));
        self.gather_picked(take_record_batch(&batch, &rows)?)
    }

    /// Adds `batch`, ending the buffered output batch first if both together
    /// would pass [`MAX_BATCH_BYTES`].
    fn gather(&mut self, batch: RecordBatch) -> Result<()> {
        let mut buffered_rows = self.inner.get_buffered_rows();
        let passed_on = Some(batch.num_rows()) > self.inner.biggest_coalesce_batch_size();
        if (passed_on && buffered_rows == 0)
            || batch.num_rows() == 0
            || !batch.columns().iter().any(has_long_values)
        {
            return Ok(self.inner.push_batch(batch)?);
        }
        let rows = batch.num_rows();
        let (copied, shared) = self.measure(&batch);
        let mut bytes = copied + shared;
        if buffered_rows > 0 && self.buffered.bytes + bytes > MAX_BATCH_BYTES {
            self.inner.finish_buffered_batch()?;
            buffered_rows = 0;
        }
        if buffered_rows == 0 {
            self.buffered = BufferedBytes::default();
            let (copied, shared) = self.measure(&batch);
            // The next batches may share the same buffers (a join's do) and add
            // little: leave them room, or every batch would end after one push
            bytes = copied + shared.min(MAX_BATCH_BYTES / 2);
        }
        self.inner.push_batch(batch)?;
        if self.inner.get_buffered_rows() < buffered_rows + rows {
            // Completed by rows: the rest of `batch` begins the next one
            self.buffered = BufferedBytes::default();
        }
        self.buffered.bytes += bytes;
        Ok(())
    }

    /// Returns the bytes of the rows of `batch` that are copied when they are
    /// gathered, and of those that stay shared. Of the shared ones, those in
    /// buffers that the buffered rows hold already count nothing.
    fn measure(&mut self, batch: &RecordBatch) -> (usize, usize) {
        let buffered = &mut self.buffered;
        let (mut copied, mut shared) = (0, 0);
        for column in batch.columns() {
            let Some(buffers) = view_buffers(column) else {
                let bytes = column_bytes(column);
                match has_views(column.data_type()) {
                    true => shared += bytes.min(buffered.shared.count_array(column)),
                    false => copied += bytes,
                }
                continue;
            };
            let left = MAX_BATCH_BYTES / 2 - buffered.unmeasured;
            let bytes = if let Some(held) = capacity_within(buffers, left) {
                buffered.unmeasured += held;
                held
            } else {
                let bytes = column_bytes(column) - VIEW_SIZE_BYTES * column.len();
                // Arrow copies the values if they use under half of the buffers
                if capacity_within(buffers, 2 * bytes).is_none() {
                    copied += bytes;
                    continue;
                }
                bytes
            };
            let new = buffers.iter().map(|b| buffered.shared.count_buffer(b));
            shared += bytes.min(new.sum());
        }
        (copied, shared)
    }

    /// Return true if there is no data buffered
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty() && self.waiting.is_empty()
    }

    /// Complete the current buffered batch and finish the coalescer
    ///
    /// Any subsequent calls to `push_batch()` will return an Err. Filtered rows
    /// that are not copied yet still come from [`Self::next_completed_batch`].
    pub fn finish(&mut self) -> Result<()> {
        self.inner.finish_buffered_batch()?;
        self.finished = true;
        Ok(())
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    /// Return the next completed batch, if any
    pub fn next_completed_batch(&mut self) -> Result<Option<RecordBatch>> {
        while !self.inner.has_completed_batch() && !self.waiting.is_empty() {
            self.gather_piece()?;
        }
        if self.finished && self.waiting.is_empty() {
            self.inner.finish_buffered_batch()?;
        }
        Ok(self.inner.next_completed_batch())
    }
}

/// Returns the data buffers of a `Utf8View` or `BinaryView` column.
fn view_buffers(column: &ArrayRef) -> Option<&[Buffer]> {
    match column.data_type() {
        DataType::Utf8View => Some(column.as_string_view().data_buffers()),
        DataType::BinaryView => Some(column.as_binary_view().data_buffers()),
        _ => None,
    }
}

/// Returns the bytes that `buffers` hold, if they are at most `max`.
fn capacity_within(buffers: &[Buffer], max: usize) -> Option<usize> {
    let mut buffers = buffers.iter();
    buffers.try_fold(0, |n, b| Some(n + b.capacity()).filter(|n| *n <= max))
}

/// Returns false if the values of `column` have a fixed width, or are strings
/// short enough to be in their view (12 bytes).
fn has_long_values(column: &ArrayRef) -> bool {
    match column.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => true,
        DataType::Binary | DataType::LargeBinary => true,
        other => view_buffers(column).map_or(other.is_nested(), |b| !b.is_empty()),
    }
}

/// Returns whether arrays of `data_type` share the buffers of their values with
/// the arrays that are taken or filtered from them.
fn has_views(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::List(f) | DataType::LargeList(f) => has_views(f.data_type()),
        DataType::FixedSizeList(f, _) | DataType::Map(f, _) => has_views(f.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| has_views(f.data_type())),
        _ => false,
    }
}

/// Returns the bytes that a filter copies if it keeps every row of `batch`.
fn copied_bytes(batch: &RecordBatch) -> usize {
    let columns = batch.columns().iter().filter(|c| !has_views(c.data_type()));
    columns.map(|column| column_bytes(column)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;
    use std::sync::Arc;

    use arrow::array::{
        Int32Array, LargeStringArray, ListArray, StringViewArray, StructArray,
        UInt32Array,
    };
    use arrow::buffer::OffsetBuffer;
    use arrow::compute::concat_batches;
    use arrow::datatypes::{DataType, Field, Schema};

    #[test]
    fn test_coalesce() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // expected output is batches of exactly 21 rows (except for the final batch)
            .with_target_batch_size(21)
            .with_expected_output_sizes(vec![21, 21, 21, 17])
            .run()
    }

    #[test]
    fn test_coalesce_with_fetch_larger_than_input_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 100
            // expected to behave the same as `test_concat_batches`
            .with_target_batch_size(21)
            .with_fetch(Some(100))
            .with_expected_output_sizes(vec![21, 21, 21, 17])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_than_input_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 50
            .with_target_batch_size(21)
            .with_fetch(Some(50))
            .with_expected_output_sizes(vec![21, 21, 8])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_than_target_and_no_remaining_rows() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 48
            .with_target_batch_size(24)
            .with_fetch(Some(48))
            .with_expected_output_sizes(vec![24, 24])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_target_batch_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 10
            .with_target_batch_size(21)
            .with_fetch(Some(10))
            .with_expected_output_sizes(vec![10])
            .run();
    }

    #[test]
    fn test_coalesce_single_large_batch_over_fetch() {
        let large_batch = uint32_batch(0..100);
        Test::new()
            .with_batch(large_batch)
            .with_target_batch_size(20)
            .with_fetch(Some(7))
            .with_expected_output_sizes(vec![7])
            .run()
    }

    #[test]
    fn test_push_batch_with_filter_nulls_and_fetch() {
        let batch = uint32_batch(0..8);
        let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 100, Some(3));
        let filter = BooleanArray::from(vec![
            None,
            Some(true),
            None,
            Some(false),
            Some(true),
            Some(true),
            None,
            Some(true),
        ]);

        assert_eq!(
            coalescer.push_batch_with_filter(batch, &filter).unwrap(),
            PushBatchStatus::LimitReached,
        );
        coalescer.finish().unwrap();
        assert_next_batch_values(&mut coalescer, vec![1, 4, 5]);
    }

    #[test]
    fn test_push_batch_with_filter_fetch_boundaries() {
        let batch1 = uint32_batch(0..4);
        let batch2 = uint32_batch(4..8);
        let mut coalescer = LimitedBatchCoalescer::new(batch1.schema(), 100, Some(3));

        assert_eq!(
            coalescer
                .push_batch_with_filter(
                    batch1,
                    &BooleanArray::from(vec![true, false, true, false]),
                )
                .unwrap(),
            PushBatchStatus::Continue,
        );
        assert_eq!(
            coalescer
                .push_batch_with_filter(
                    batch2,
                    &BooleanArray::from(vec![true, true, true, true]),
                )
                .unwrap(),
            PushBatchStatus::LimitReached,
        );
        coalescer.finish().unwrap();
        assert_next_batch_values(&mut coalescer, vec![0, 2, 4]);

        let batch = uint32_batch(0..4);
        let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 100, Some(2));
        assert_eq!(
            coalescer
                .push_batch_with_filter(
                    batch,
                    &BooleanArray::from(vec![true, false, true, false]),
                )
                .unwrap(),
            PushBatchStatus::LimitReached,
        );
        assert_eq!(
            coalescer
                .push_batch_with_filter(
                    uint32_batch(4..8),
                    &BooleanArray::from(vec![true, true, true, true]),
                )
                .unwrap(),
            PushBatchStatus::LimitReached,
        );
        coalescer.finish().unwrap();
        assert_next_batch_values(&mut coalescer, vec![0, 2]);

        let batch = uint32_batch(0..4);
        let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 100, Some(0));
        assert_eq!(
            coalescer
                .push_batch_with_filter(
                    batch,
                    &BooleanArray::from(vec![true, true, true, true]),
                )
                .unwrap(),
            PushBatchStatus::LimitReached,
        );
        coalescer.finish().unwrap();
        assert!(coalescer.next_completed_batch().unwrap().is_none());
    }

    /// A selective filter over long strings must not keep the whole input
    /// data buffer alive for the few selected rows.
    #[test]
    fn test_push_batch_with_filter_compacts_string_views() {
        let strings =
            (0..1600).map(|i| format!("a string longer than twelve bytes {i:05}"));
        let array = StringViewArray::from_iter_values(strings);
        let input_bytes: usize = array.data_buffers().iter().map(|b| b.capacity()).sum();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)]).unwrap();
        // Select every 100th row: 16 of 1600 rows
        let filter = BooleanArray::from_iter((0..1600).map(|i| Some(i % 100 == 0)));

        let mut coalescer = LimitedBatchCoalescer::new(schema, 100, None);
        coalescer.push_batch_with_filter(batch, &filter).unwrap();
        coalescer.finish().unwrap();
        let output = coalescer.next_completed_batch().unwrap().unwrap();

        let output = output.column(0).as_string_view();
        assert_eq!(output.len(), 16);
        assert_eq!(output.value(1), "a string longer than twelve bytes 00100");
        let output_bytes: usize =
            output.data_buffers().iter().map(|b| b.capacity()).sum();
        assert!(
            output_bytes * 4 < input_bytes,
            "output keeps {output_bytes} of {input_bytes} input string bytes"
        );
    }

    const MIB: usize = 1024 * 1024;

    /// A batch of a row number and `values`
    fn numbered(first: i32, values: ArrayRef) -> RecordBatch {
        let numbers = Int32Array::from_iter_values(first..first + values.len() as i32);
        RecordBatch::try_from_iter([("n", Arc::new(numbers) as ArrayRef), ("v", values)])
            .unwrap()
    }

    /// `rows` different texts of a little over `bytes` bytes
    fn long_views(rows: usize, bytes: usize) -> ArrayRef {
        let values = (0..rows).map(|i| format!("{}{i}", "x".repeat(bytes)));
        Arc::new(StringViewArray::from_iter_values(values))
    }

    fn held_bytes(batch: &RecordBatch) -> usize {
        RecordBatchMemoryCounter::new().count_batch(batch)
    }

    /// Finishes `coalescer`, and returns its batches after checking that they
    /// are `expected` in order, and that `is_empty` is true only after the last.
    fn finish_and_check(
        mut coalescer: LimitedBatchCoalescer,
        expected: &RecordBatch,
    ) -> Vec<RecordBatch> {
        coalescer.finish().unwrap();
        let mut batches = vec![];
        while !coalescer.is_empty() {
            batches.push(coalescer.next_completed_batch().unwrap().unwrap());
        }
        assert!(coalescer.next_completed_batch().unwrap().is_none());
        let actual = concat_batches(&expected.schema(), &batches).unwrap();
        assert!(actual == *expected, "rows lost, doubled or out of order");
        batches
    }

    /// Kept rows are copied in pieces of at most 10 MiB, or one longer row, that
    /// own their bytes, also when a limit ends within them.
    #[test]
    fn test_filter_cuts_copied_rows() {
        let texts = (0..30).map(|i| "x".repeat(if i == 5 { 12 * MIB } else { MIB + i }));
        let batch = numbered(0, Arc::new(LargeStringArray::from_iter_values(texts)));
        let mut filter = vec![Some(true); 30];
        (filter[2], filter[8]) = (Some(false), None);
        let filter = BooleanArray::from(filter);
        let kept = filter_record_batch(&batch, &filter).unwrap();

        for fetch in [None, Some(12), Some(28)] {
            let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 8192, fetch);
            let status = coalescer.push_batch_with_filter(batch.clone(), &filter);
            assert_eq!(
                status.unwrap() == PushBatchStatus::LimitReached,
                fetch.is_some()
            );
            let expected = kept.slice(0, fetch.unwrap_or(28));
            for piece in finish_and_check(coalescer, &expected) {
                let bytes = column_bytes(piece.column(1));
                assert!(bytes <= MAX_BATCH_BYTES || piece.num_rows() == 1);
                assert!(held_bytes(&piece) < 3 * bytes);
            }
        }
    }

    /// Batches that wait to be cut come before those pushed after them.
    #[test]
    fn test_waiting_rows_keep_their_order() {
        let texts = |rows| LargeStringArray::from(vec!["x".repeat(MIB); rows]);
        let first = numbered(0, Arc::new(texts(15)));
        let second = numbered(15, Arc::new(texts(3)));
        let keep_all = |rows| BooleanArray::from(vec![true; rows]);
        let mut coalescer = LimitedBatchCoalescer::new(first.schema(), 8192, None);
        coalescer
            .push_batch_with_filter(first.clone(), &keep_all(15))
            .unwrap();
        coalescer
            .push_batch_with_filter(second.clone(), &keep_all(3))
            .unwrap();
        let expected = concat_batches(&first.schema(), &[first, second]).unwrap();
        finish_and_check(coalescer, &expected);
    }

    /// Different texts end a batch before they pass 10 MiB together.
    #[test]
    fn test_long_views_end_a_batch() {
        let batches: Vec<_> = (0..5)
            .map(|i| numbered(4 * i, long_views(4, MIB)))
            .collect();
        let expected = concat_batches(&batches[0].schema(), &batches).unwrap();
        let mut coalescer = LimitedBatchCoalescer::new(expected.schema(), 8192, None);
        for batch in batches {
            coalescer.push_batch(batch).unwrap();
        }
        let output = finish_and_check(coalescer, &expected);
        let rows: Vec<_> = output.iter().map(|batch| batch.num_rows()).collect();
        assert_eq!(rows, [8, 8, 4]);
    }

    /// Rows that share a text, as a join's do, stay in one batch and share it
    /// still, whether it is under 10 MiB or over.
    #[test]
    fn test_shared_views_are_not_cut() {
        for bytes in [4 * MIB, 20 * MIB] {
            let rows = UInt32Array::from(vec![0; 100]);
            let shared = || {
                let text = long_views(1, bytes);
                arrow::compute::take(&text, &rows, None).unwrap()
            };
            let columns = RecordBatch::try_from_iter([("a", shared()), ("b", shared())]);
            let batch = columns.unwrap();
            let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 8192, None);
            for _ in 0..50 {
                coalescer.push_batch(batch.clone()).unwrap();
            }
            coalescer.finish().unwrap();
            let output = coalescer.next_completed_batch().unwrap().unwrap();
            assert_eq!(output.num_rows(), 5000);
            assert!(held_bytes(&output) < 2 * bytes + MIB);
            assert!(coalescer.is_empty());
        }
    }

    /// Output batches that end by rows and by bytes in turn lose no row.
    #[test]
    fn test_long_views_end_by_rows_or_bytes() {
        let batches: Vec<_> = (0..6)
            .map(|i| numbered(3 * i, long_views(3, MIB)))
            .collect();
        let expected = concat_batches(&batches[0].schema(), &batches).unwrap();
        let mut coalescer = LimitedBatchCoalescer::new(expected.schema(), 8, None);
        for batch in batches {
            coalescer.push_batch(batch).unwrap();
        }
        let output = finish_and_check(coalescer, &expected);
        let rows: Vec<_> = output.iter().map(|batch| batch.num_rows()).collect();
        assert_eq!(rows, [8, 7, 3]);
    }

    /// The stream ends after rows that wait to be cut and are all left out.
    #[test]
    fn test_last_waiting_rows_left_out() {
        let texts = LargeStringArray::from(vec!["x".repeat(MIB); 24]);
        let batch = numbered(0, Arc::new(texts));
        let filter = BooleanArray::from_iter((0..24).map(|i| Some(i < 4)));
        let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 8192, None);
        coalescer
            .push_batch_with_filter(batch.clone(), &filter)
            .unwrap();
        coalescer.finish().unwrap();
        let output = coalescer.next_completed_batch().unwrap().unwrap();
        assert!(output == batch.slice(0, 4));
        assert!(coalescer.next_completed_batch().unwrap().is_none());
        assert!(coalescer.is_empty());
    }

    /// Rows that share a nested value aren't given a copy each: not by a join,
    /// nor by a filter when the copies would pass 10 MiB.
    #[test]
    fn test_shared_nested_views_are_not_copied() {
        let rows = UInt32Array::from(vec![0; 13]);
        let views = arrow::compute::take(&long_views(30, MIB), &rows, None).unwrap();
        let field = Arc::new(Field::new("v", DataType::Utf8View, true));
        let batch = numbered(0, Arc::new(StructArray::from(vec![(field, views)])));
        let filter = BooleanArray::from_iter((0..13).map(|i| Some(i > 0)));
        for filtered in [false, true] {
            let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 8192, None);
            match filtered {
                true => coalescer.push_batch_with_filter(batch.clone(), &filter),
                false => coalescer.push_batch(batch.slice(1, 12)),
            }
            .unwrap();
            let output = finish_and_check(coalescer, &batch.slice(1, 12));
            let mut held = RecordBatchMemoryCounter::new();
            held.count_batch(&batch);
            assert!(held.count_batch(&output[0]) < MIB);
        }
    }

    /// A few rows of structs or lists of views that a filter keeps don't hold
    /// the buffers of all.
    #[test]
    fn test_nested_views_are_compacted() {
        let views = long_views(100, MIB / 100);
        let field = Arc::new(Field::new("v", DataType::Utf8View, true));
        let offsets = OffsetBuffer::from_lengths([1; 100]);
        let list = ListArray::new(Arc::clone(&field), offsets, Arc::clone(&views), None);
        let structs = StructArray::from(vec![(field, views)]);
        for nested in [Arc::new(list) as ArrayRef, Arc::new(structs)] {
            let batch = numbered(0, nested);
            let mut coalescer = LimitedBatchCoalescer::new(batch.schema(), 8192, None);
            let slices: Vec<_> = (0..20).map(|i| batch.slice(5 * i, 1)).collect();
            for i in 0..20 {
                let filter = (0..100).map(|row| Some(row == 5 * i));
                let filter = BooleanArray::from_iter(filter);
                coalescer
                    .push_batch_with_filter(batch.clone(), &filter)
                    .unwrap();
            }
            let expected = concat_batches(&batch.schema(), &slices).unwrap();
            let output = finish_and_check(coalescer, &expected);
            assert_eq!(output.len(), 1);
            assert!(held_bytes(&output[0]) < MIB / 2);
        }
    }

    /// Test for [`LimitedBatchCoalescer`]
    ///
    /// Pushes the input batches to the coalescer and verifies that the resulting
    /// batches have the expected number of rows and contents.
    #[derive(Debug, Clone, Default)]
    struct Test {
        /// Batches to feed to the coalescer. Tests must have at least one
        /// schema
        input_batches: Vec<RecordBatch>,
        /// Expected output sizes of the resulting batches
        expected_output_sizes: Vec<usize>,
        /// target batch size
        target_batch_size: usize,
        /// Fetch (limit)
        fetch: Option<usize>,
    }

    impl Test {
        fn new() -> Self {
            Self::default()
        }

        /// Set the target batch size
        fn with_target_batch_size(mut self, target_batch_size: usize) -> Self {
            self.target_batch_size = target_batch_size;
            self
        }

        /// Set the fetch (limit)
        fn with_fetch(mut self, fetch: Option<usize>) -> Self {
            self.fetch = fetch;
            self
        }

        /// Extend the input batches with `batch`
        fn with_batch(mut self, batch: RecordBatch) -> Self {
            self.input_batches.push(batch);
            self
        }

        /// Extends the input batches with `batches`
        fn with_batches(
            mut self,
            batches: impl IntoIterator<Item = RecordBatch>,
        ) -> Self {
            self.input_batches.extend(batches);
            self
        }

        /// Extends `sizes` to expected output sizes
        fn with_expected_output_sizes(
            mut self,
            sizes: impl IntoIterator<Item = usize>,
        ) -> Self {
            self.expected_output_sizes.extend(sizes);
            self
        }

        /// Runs the test -- see documentation on [`Test`] for details
        fn run(self) {
            let Self {
                input_batches,
                target_batch_size,
                fetch,
                expected_output_sizes,
            } = self;

            let schema = input_batches[0].schema();

            // create a single large input batch for output comparison
            let single_input_batch = concat_batches(&schema, &input_batches).unwrap();

            let mut coalescer =
                LimitedBatchCoalescer::new(Arc::clone(&schema), target_batch_size, fetch);

            let mut output_batches = vec![];
            for batch in input_batches {
                match coalescer.push_batch(batch).unwrap() {
                    PushBatchStatus::Continue => {
                        // continue pushing batches
                    }
                    PushBatchStatus::LimitReached => {
                        break;
                    }
                }
            }
            coalescer.finish().unwrap();
            while let Some(batch) = coalescer.next_completed_batch().unwrap() {
                output_batches.push(batch);
            }

            let actual_output_sizes: Vec<usize> =
                output_batches.iter().map(|b| b.num_rows()).collect();
            assert_eq!(
                expected_output_sizes, actual_output_sizes,
                "Unexpected number of rows in output batches\n\
                Expected\n{expected_output_sizes:#?}\nActual:{actual_output_sizes:#?}"
            );

            // make sure we got the expected number of output batches and content
            let mut starting_idx = 0;
            assert_eq!(expected_output_sizes.len(), output_batches.len());
            for (i, (expected_size, batch)) in
                expected_output_sizes.iter().zip(output_batches).enumerate()
            {
                assert_eq!(
                    *expected_size,
                    batch.num_rows(),
                    "Unexpected number of rows in Batch {i}"
                );

                // compare the contents of the batch (using `==` compares the
                // underlying memory layout too)
                let expected_batch =
                    single_input_batch.slice(starting_idx, *expected_size);
                let batch_strings = batch_to_pretty_strings(&batch);
                let expected_batch_strings = batch_to_pretty_strings(&expected_batch);
                let batch_strings = batch_strings.lines().collect::<Vec<_>>();
                let expected_batch_strings =
                    expected_batch_strings.lines().collect::<Vec<_>>();
                assert_eq!(
                    expected_batch_strings, batch_strings,
                    "Unexpected content in Batch {i}:\
                    \n\nExpected:\n{expected_batch_strings:#?}\n\nActual:\n{batch_strings:#?}"
                );
                starting_idx += *expected_size;
            }
        }
    }

    /// Return a batch of  UInt32 with the specified range
    fn uint32_batch(range: Range<u32>) -> RecordBatch {
        let schema =
            Arc::new(Schema::new(vec![Field::new("c0", DataType::UInt32, false)]));

        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(UInt32Array::from_iter_values(range))],
        )
        .unwrap()
    }

    fn assert_next_batch_values(
        coalescer: &mut LimitedBatchCoalescer,
        expected: Vec<u32>,
    ) {
        let output = coalescer.next_completed_batch().unwrap().unwrap();
        let expected = UInt32Array::from(expected);
        assert_eq!(output.column(0).as_ref(), &expected as &dyn Array);
    }

    fn batch_to_pretty_strings(batch: &RecordBatch) -> String {
        arrow::util::pretty::pretty_format_batches(std::slice::from_ref(batch))
            .unwrap()
            .to_string()
    }
}
