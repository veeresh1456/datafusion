// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Read-ahead for the push decoder's stream: the decoder's next request,
//! fetched while the current row group decodes.
//!
//! The stream asks the decoder for its next request as soon as it has handed
//! out a row group's reader (see [`PushDecoderStreamState`]). [`Fetcher`]
//! fetches that request in a task of its own, and answers the decoder's request
//! with those bytes when it asks for exactly those ranges. The read-ahead is the
//! decoder's own request, so it reads nothing the decoder would not read.
//!
//! A read-ahead that fails for any reason (a memory reservation the pool
//! refuses, an I/O error) is dropped, and the decoder's request is fetched as
//! it would be without one: only that fetch can fail the scan.
//!
//! [`PushDecoderStreamState`]: crate::push_decoder::PushDecoderStreamState

use std::ops::Range;

use bytes::Bytes;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_datasource::morsel::ReadsIssued;
use parquet::arrow::async_reader::AsyncFileReader;

/// A fetch of the file's reader, which comes back with the bytes.
type Fetch = (
    Box<dyn AsyncFileReader>,
    parquet::errors::Result<Vec<Bytes>>,
);

/// A request fetched ahead.
struct Ahead {
    ranges: Vec<Range<u64>>,
    task: SpawnedTask<Fetch>,
}

/// The file's reader, lent to the read-ahead's task while it fetches.
pub(crate) struct Fetcher {
    /// `None` while the read-ahead's task holds it.
    reader: Option<Box<dyn AsyncFileReader>>,
    ahead: Option<Ahead>,
    /// `None`: the scan does not read ahead.
    reads_issued: Option<ReadsIssued>,
}

impl Fetcher {
    /// Fetches through `reader`, reading ahead when `reads_issued` is given.
    pub(crate) fn new(
        reader: Box<dyn AsyncFileReader>,
        reads_issued: Option<ReadsIssued>,
    ) -> Self {
        Self {
            reader: Some(reader),
            ahead: None,
            reads_issued,
        }
    }

    /// Whether the scan reads ahead.
    pub(crate) fn reads_ahead(&self) -> bool {
        self.reads_issued.is_some()
    }

    /// Starts fetching `ranges`, the decoder's next request, in a task of its
    /// own. Without a Tokio runtime to run it, the decoder fetches them itself.
    pub(crate) fn start(&mut self, ranges: Vec<Range<u64>>) {
        if !self.reads_ahead()
            || self.ahead.is_some()
            || tokio::runtime::Handle::try_current().is_err()
        {
            return;
        }
        let Some(mut reader) = self.reader.take() else {
            return;
        };
        let request = ranges.clone();
        let task = SpawnedTask::spawn(async move {
            let fetched = reader.get_byte_ranges(request).await;
            (reader, fetched)
        });
        self.ahead = Some(Ahead { ranges, task });
    }

    /// The decoder will request nothing more from this file.
    pub(crate) fn issued_all(&self) {
        if let Some(reads_issued) = &self.reads_issued {
            reads_issued.set();
        }
    }

    /// The bytes of `ranges`: the read-ahead's when it fetched exactly these
    /// ranges, else fetched now.
    pub(crate) async fn fetch(&mut self, ranges: Vec<Range<u64>>) -> Result<Vec<Bytes>> {
        if let Some(Ahead {
            ranges: ahead,
            task,
        }) = self.ahead.take()
        {
            let (reader, fetched) = task
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?;
            self.reader = Some(reader);
            if ahead == ranges
                && let Ok(data) = fetched
            {
                return Ok(data);
            }
        }
        let reader = self
            .reader
            .as_mut()
            .ok_or_else(|| internal_datafusion_err!("parquet file reader lost"))?;
        Ok(reader.get_byte_ranges(ranges).await?)
    }
}
