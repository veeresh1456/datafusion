// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Read-ahead for the push decoder's stream: the decoder's next request,
//! fetched while the current row group decodes.
//!
//! The stream asks the decoder for its next request as soon as it has handed
//! out a row group's reader (see [`PushDecoderStreamState`]). [`Fetcher`]
//! starts that request, and answers the decoder's request with its bytes when
//! it asks for exactly those ranges. The read-ahead is the decoder's own
//! request, so it reads nothing the decoder would not read.
//!
//! The request is a future the stream polls itself, each time it is polled,
//! before it decodes a batch: no task is spawned, so its reads are issued at
//! once (a task spawned from a worker waits in the worker's LIFO slot until the
//! scan's task yields), and dropping the stream drops them.
//!
//! A read-ahead that fails for any reason (a memory reservation the pool
//! refuses, an I/O error) is dropped, and the decoder's request is fetched as
//! it would be without one: only that fetch can fail the scan.
//!
//! [`PushDecoderStreamState`]: crate::push_decoder::PushDecoderStreamState

use std::ops::Range;
use std::task::{Context, Poll};

use bytes::Bytes;
use datafusion_common::{Result, internal_datafusion_err};
use datafusion_datasource::morsel::ReadsIssued;
use futures::FutureExt;
use futures::future::BoxFuture;
use parquet::arrow::async_reader::AsyncFileReader;

/// A fetch of the file's reader, which comes back with the bytes.
type Fetch = (
    Box<dyn AsyncFileReader>,
    parquet::errors::Result<Vec<Bytes>>,
);

/// A request fetched ahead: in flight, or fetched.
enum Ahead {
    InFlight(BoxFuture<'static, Fetch>),
    Fetched(Fetch),
}

/// The file's reader, lent to the read-ahead's future while it fetches.
pub(crate) struct Fetcher {
    /// `None` while the read-ahead's future holds it.
    reader: Option<Box<dyn AsyncFileReader>>,
    ahead: Option<(Vec<Range<u64>>, Ahead)>,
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

    /// Makes `ranges`, the decoder's next request, the read-ahead. Its reads
    /// are issued at the next [`Self::poll`].
    pub(crate) fn start(&mut self, ranges: Vec<Range<u64>>) {
        if !self.reads_ahead() || self.ahead.is_some() {
            return;
        }
        let Some(mut reader) = self.reader.take() else {
            return;
        };
        let request = ranges.clone();
        let future = async move {
            let fetched = reader.get_byte_ranges(request).await;
            (reader, fetched)
        }
        .boxed();
        self.ahead = Some((ranges, Ahead::InFlight(future)));
    }

    /// Drives the read-ahead, if one is in flight, without waiting for it.
    pub(crate) fn poll(&mut self, cx: &mut Context<'_>) {
        if let Some((_, ahead)) = self.ahead.as_mut()
            && let Ahead::InFlight(future) = ahead
            && let Poll::Ready(fetched) = future.poll_unpin(cx)
        {
            *ahead = Ahead::Fetched(fetched);
        }
    }

    /// The decoder will request nothing more from this file.
    pub(crate) fn issued_all(&self) {
        if let Some(reads_issued) = &self.reads_issued {
            reads_issued.set();
        }
    }

    /// Whether a read-ahead is in flight or fetched and not yet used.
    pub(crate) fn has_ahead(&self) -> bool {
        self.ahead.is_some()
    }

    /// The read-ahead's ranges and result, once it is done; its reader back.
    async fn take_ahead(&mut self) -> Option<(Vec<Range<u64>>, Vec<Bytes>)> {
        let (ranges, ahead) = self.ahead.take()?;
        let (reader, fetched) = match ahead {
            Ahead::InFlight(future) => future.await,
            Ahead::Fetched(fetched) => fetched,
        };
        self.reader = Some(reader);
        fetched.ok().map(|data| (ranges, data))
    }

    /// Drops the read-ahead's bytes once its reads are done, for a row group
    /// the scan no longer reads.
    pub(crate) async fn discard(&mut self) {
        let _ = self.take_ahead().await;
    }

    /// The bytes of `ranges`: the read-ahead's when it fetched exactly these
    /// ranges, else fetched now.
    pub(crate) async fn fetch(&mut self, ranges: Vec<Range<u64>>) -> Result<Vec<Bytes>> {
        if let Some((ahead, data)) = self.take_ahead().await
            && ahead == ranges
        {
            return Ok(data);
        }
        let reader = self
            .reader
            .as_mut()
            .ok_or_else(|| internal_datafusion_err!("parquet file reader lost"))?;
        Ok(reader.get_byte_ranges(ranges).await?)
    }
}
