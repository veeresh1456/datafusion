// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use async_trait::async_trait;
use bytes::Bytes;
use datafusion_common::{Result, not_impl_err};
use futures::Stream;
use std::io::Write;
use std::ops::Range;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;

/// The least bytes a reader of a [`SpillFile`] with a [`SpillFile::read_unit`] is
/// given to fetch with, when there is no memory for a whole unit.
pub const LEAST_READ_UNIT: usize = 1024 * 1024;

/// Abstraction over a spill file backend.
/// Implementations handle their own quota enforcement and blocking concerns.
#[async_trait]
pub trait SpillFile: Send + Sync {
    /// Returns the OS path if this is a local file, None otherwise.
    fn path(&self) -> Option<&Path> {
        None
    }

    /// Returns current size in bytes if cheaply available.
    fn size(&self) -> Option<u64>;

    /// Returns file contents as an async stream of byte chunks.
    fn read_stream(&self) -> Result<Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>>;

    /// Bytes that [`Self::read_stream`] fetches at once and holds beside the
    /// decoded batch, once for the batch being read and once for each batch read
    /// ahead. 0, as for a local file, if it holds nothing worth reserving.
    fn read_unit(&self) -> usize {
        0
    }

    /// As [`Self::read_stream`], for a caller that has reserved `held` bytes for
    /// what the stream fetches: it holds no more than those, and reserves none
    /// itself. `held` is at least [`LEAST_READ_UNIT`]. Only called on a file with a
    /// [`Self::read_unit`].
    fn read_stream_reserved(
        &self,
        _held: usize,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>> {
        self.read_stream()
    }

    /// Returns the bytes of `range` as an async stream of byte chunks, for a
    /// finished file that has no [`Self::path`].
    fn read_range(
        &self,
        _range: Range<u64>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>> {
        not_impl_err!("reading a range of this spill file")
    }

    /// Bytes of this file that are not on a local disk.
    fn remote_size(&self) -> u64 {
        0
    }

    /// Opens a writer for appending data to this file.
    fn open_writer(&self) -> Result<Box<dyn SpillWriter>>;

    /// Opens an asynchronous writer for appending data to this file.
    ///
    /// The default implementation adapts [`Self::open_writer`] for backwards
    /// compatibility. Backends with native asynchronous I/O should override
    /// this method to avoid blocking an async executor.
    async fn open_async_writer(&self) -> Result<Box<dyn AsyncSpillWriter>> {
        Ok(Box::new(BlockingSpillWriterAdapter {
            inner: self.open_writer()?,
        }))
    }
}

/// Writer for spill file backends.
pub trait SpillWriter: Write + Send {
    /// Intended for close/sync/commit operations.
    fn finish(&mut self) -> Result<()>;
}

/// Asynchronous writer for spill file backends.
///
/// The writer accepts owned [`Bytes`] so asynchronous backends can retain a
/// buffer across an await within [`Self::write_all`] without copying it. Calls
/// are made sequentially and buffers must be persisted in the order received.
/// After `write_all` returns, implementations must not retain the input's
/// backing allocation unless that retained memory is accounted for separately.
/// Backends that buffer a tail for a later call should copy that tail into an
/// allocation sized for the retained bytes.
///
/// DataFusion makes a best-effort attempt to abort writers dropped by query
/// cancellation. Backends should still configure lifecycle cleanup for
/// abandoned uploads because cleanup cannot run after process termination.
#[async_trait]
pub trait AsyncSpillWriter: Send {
    /// Writes all bytes in `data` to the spill file.
    async fn write_all(&mut self, data: Bytes) -> Result<()>;

    /// Flushes buffered data, if supported by the backend.
    ///
    /// This does not finish the writer or require the spill file to become
    /// visible to readers. [`Self::finish`] is the commit boundary.
    async fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    /// Finishes and commits the spill file.
    ///
    /// A successful call is terminal. If committing returns an error, the
    /// caller will invoke [`Self::abort`] before dropping the writer.
    async fn finish(&mut self) -> Result<()>;

    /// Aborts an uncommitted spill write and cleans up backend resources.
    ///
    /// Multipart backends should override this method to explicitly abort an
    /// in-progress upload. A successful call is terminal. DataFusion may retry
    /// an abort that returns an error, including during best-effort drop cleanup.
    ///
    /// Implementations should bound their own abort latency to avoid holding
    /// DataFusion's limited cleanup slots indefinitely. DataFusion does not
    /// impose a timeout because the caller's runtime may not have a time driver.
    async fn abort(&mut self) -> Result<()> {
        Ok(())
    }
}

struct BlockingSpillWriterAdapter {
    inner: Box<dyn SpillWriter>,
}

#[async_trait]
impl AsyncSpillWriter for BlockingSpillWriterAdapter {
    async fn write_all(&mut self, data: Bytes) -> Result<()> {
        self.inner.write_all(&data)?;
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        self.inner.flush()?;
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        self.inner.flush()?;
        self.inner.finish()
    }
}

/// Factory for creating spill files.
pub trait TempFileFactory: Send + Sync {
    fn create_temp_file(&self, description: &str) -> Result<Arc<dyn SpillFile>>;
}
