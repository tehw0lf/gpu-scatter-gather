//! Multi-GPU context management
//!
//! This module provides support for distributing wordlist generation across multiple GPUs.

use crate::gpu::GpuContext;
use anyhow::{Context, Result};
use cuda_driver_sys::*;
use std::collections::HashMap;
use std::sync::mpsc::{channel, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How far one batch moves a worker's share towards equal finishing times
const BALANCE_GAIN: f64 = 0.2;

/// Largest relative difference between the durations of two workers that one
/// batch acts on
///
/// Together with [`BALANCE_GAIN`] it limits what a single stall or a slow first
/// work item can do: a share changes by at most 10 % of itself per batch, before
/// the shares are normalised.
const MAX_DEVIATION: f64 = 0.5;

/// Smallest batch, in words per worker, that changes the shares
///
/// In small batches the fixed cost of a work item and timing jitter can dominate
/// the durations, which then say little about how the words should be split.
const MIN_BALANCED_WORDS_PER_WORKER: u64 = 1_000_000;

/// Floor for the share of a worker, as a fraction of an even share; the
/// normalisation that follows can leave it very slightly below
///
/// A batch in which a worker had no work is ignored, so a worker whose share
/// rounded down to 0 words would never get work again. With this floor it keeps
/// some words in every batch that changes the shares, and wins its share back
/// after a passing slowdown.
const MIN_SHARE_OF_EVEN: f64 = 0.02;

/// Shares of a batch per worker for heterogeneous GPU configurations
///
/// The aim is that all workers finish a batch at the same time. After each batch
/// the share of a worker is scaled down the more, the longer it took compared
/// with the other workers, and the shares are normalised, so that share moves
/// from slower to faster workers. No cost model is fitted, so the fixed cost of
/// a work item (device allocation, device-to-host copy, synchronisation) does
/// not have to be known, and batches of one size are the normal case.
///
/// The deviation of a worker is the average, over every other worker, of the
/// difference of the two durations divided by their sum, each clamped to
/// [`MAX_DEVIATION`]. Of two workers that took different times, the slower one
/// therefore always gets the larger deviation. Do not simplify this to a clamped
/// deviation from the mean duration: one very slow worker raises the mean so far
/// that all the others reach the clamp, are scaled alike and are no longer
/// balanced against each other.
#[derive(Debug, Clone)]
struct LoadBalancer {
    /// Share of each worker, adding up to 1
    shares: Vec<f64>,
    /// Whether a batch has changed the shares yet
    adjusted: bool,
}

impl LoadBalancer {
    /// Equal shares for `num_workers` workers
    fn new(num_workers: usize) -> Self {
        Self {
            shares: vec![1.0 / num_workers as f64; num_workers],
            adjusted: false,
        }
    }

    /// The shares, or `None` as long as no batch has changed them
    fn shares(&self) -> Option<&[f64]> {
        self.adjusted.then_some(self.shares.as_slice())
    }

    /// Move the shares according to one batch
    ///
    /// `samples` holds the duration and word count of each worker's work item, in
    /// worker order. The batch is ignored when a worker had no work, or when it
    /// is smaller than [`MIN_BALANCED_WORDS_PER_WORKER`] words per worker.
    fn record_batch(&mut self, samples: &[(Duration, u64)]) {
        let workers = self.shares.len();
        if workers < 2
            || samples.len() != workers
            || samples.iter().any(|(d, words)| d.is_zero() || *words == 0)
        {
            return;
        }
        let words: u64 = samples.iter().map(|(_, words)| words).sum();
        if words < MIN_BALANCED_WORDS_PER_WORKER * workers as u64 {
            return;
        }

        let seconds: Vec<f64> = samples.iter().map(|(d, _)| d.as_secs_f64()).collect();
        for (share, &own) in self.shares.iter_mut().zip(&seconds) {
            // The term of a worker with itself is 0
            let deviation = seconds
                .iter()
                .map(|&other| ((own - other) / (own + other)).clamp(-MAX_DEVIATION, MAX_DEVIATION))
                .sum::<f64>()
                / (workers - 1) as f64;
            *share *= 1.0 - BALANCE_GAIN * deviation;
        }
        self.normalize();
        let floor = MIN_SHARE_OF_EVEN / workers as f64;
        for share in &mut self.shares {
            *share = share.max(floor);
        }
        self.normalize();
        self.adjusted = true;
    }

    /// Scale the shares so that they add up to 1
    fn normalize(&mut self) {
        let total: f64 = self.shares.iter().sum();
        for share in &mut self.shares {
            *share /= total;
        }
    }
}

/// Send-safe wrapper for raw pointer to pinned memory, with the buffer's size
///
/// SAFETY: This is safe because:
/// 1. Each worker owns its pinned buffer exclusively
/// 2. Pointers are never shared between workers
/// 3. PORTABLE flag ensures multi-context access
struct SendPtr {
    ptr: *mut u8,
    /// Size of the buffer behind `ptr` in bytes
    capacity: usize,
}

unsafe impl Send for SendPtr {}

impl SendPtr {
    fn new(ptr: *mut u8, capacity: usize) -> Self {
        SendPtr { ptr, capacity }
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

/// Bytes one word of `word_length` characters takes in the output
fn bytes_per_word(word_length: usize, output_format: i32) -> usize {
    match output_format {
        0 => word_length + 1, // WG_FORMAT_NEWLINES
        1 => word_length + 1, // WG_FORMAT_FIXED_WIDTH
        2 => word_length,     // WG_FORMAT_PACKED
        _ => word_length + 1, // fallback
    }
}

/// Output size in bytes of `count` words, or an error when it does not fit into
/// a buffer of `capacity` bytes (also when the size overflows `usize`)
fn checked_output_size(
    count: u64,
    word_length: usize,
    output_format: i32,
    capacity: usize,
) -> Result<usize> {
    let bytes_per_word = bytes_per_word(word_length, output_format);
    usize::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(bytes_per_word))
        .filter(|&size| size <= capacity)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Batch too large: {count} words of {bytes_per_word} bytes each exceed the \
                 buffer capacity of {capacity} bytes, use a smaller batch"
            )
        })
}

/// Check the output of all partitions together, and with it each single one,
/// against `capacity`
///
/// Adaptive partitioning rounds each partition's count, so the sum can differ
/// from the requested batch size.
fn check_partitions(
    partitions: &[KeyspacePartition],
    word_length: usize,
    output_format: i32,
    capacity: usize,
) -> Result<()> {
    let total = partitions
        .iter()
        .try_fold(0u64, |total, p| total.checked_add(p.count))
        .context("Batch too large: the partition sizes overflow")?;
    checked_output_size(total, word_length, output_format, capacity)?;
    Ok(())
}

/// The end offset of `size` bytes written at `offset` into a buffer of
/// `capacity` bytes, or an error when they do not fit
fn checked_end(offset: usize, size: usize, capacity: usize) -> Result<usize> {
    offset
        .checked_add(size)
        .filter(|&end| end <= capacity)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Generated output of {size} bytes at offset {offset} exceeds the buffer \
                 capacity of {capacity} bytes"
            )
        })
}

/// Work item sent to persistent worker threads
struct WorkItem {
    /// Character sets for generation
    charsets: HashMap<usize, Vec<u8>>,
    /// Mask pattern
    mask: Vec<usize>,
    /// Keyspace partition for this worker
    partition: KeyspacePartition,
    /// Output format (0=newlines, 1=fixed-width, 2=packed)
    output_format: i32,
    /// Pinned memory pointer to write output directly (fast PCIe transfers)
    pinned_ptr: SendPtr,
    /// Channel to send result back (returns size and duration for stats)
    result_sender: Sender<Result<(usize, Duration)>>,
}

/// Shutdown signal for worker threads
enum WorkerMessage {
    Work(WorkItem),
    Shutdown,
}

/// Pinned (page-locked) memory buffer for fast PCIe transfers
///
/// Pinned memory provides ~2x faster host ↔ device transfers compared to
/// pageable memory because it bypasses the intermediate staging buffer.
///
/// Uses `CU_MEMHOSTALLOC_PORTABLE` flag to allow access from multiple CUDA contexts,
/// which is critical for multi-GPU setups where each worker thread has its own context.
struct PinnedBuffer {
    /// Raw pointer to pinned memory
    ptr: *mut u8,
    /// Size of the buffer in bytes (kept for debugging/future use)
    #[allow(dead_code)]
    size: usize,
}

impl PinnedBuffer {
    /// Allocate pinned memory with PORTABLE flag for multi-context access
    ///
    /// # Arguments
    /// * `size` - Size in bytes to allocate
    ///
    /// # Returns
    /// `Ok(PinnedBuffer)` on success, `Err` if allocation fails
    ///
    /// # Safety
    /// Allocates pinned (page-locked) host memory using CUDA Driver API.
    /// The memory is automatically freed when the PinnedBuffer is dropped.
    fn new(size: usize) -> Result<Self> {
        unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let result = cuMemHostAlloc(
                &mut ptr,
                size,
                CU_MEMHOSTALLOC_PORTABLE, // Allow access from any CUDA context
            );

            if result != CUresult::CUDA_SUCCESS {
                anyhow::bail!("Failed to allocate {size} bytes of pinned memory: {result:?}");
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
            })
        }
    }

    /// Get immutable raw pointer to the pinned memory
    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Get mutable raw pointer to the pinned memory
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Get the size of the buffer
    #[inline]
    #[allow(dead_code)]
    fn size(&self) -> usize {
        self.size
    }

    /// Get a slice view of the pinned memory
    ///
    /// # Safety
    /// Caller must ensure:
    /// - `len` does not exceed buffer size
    /// - No concurrent mutable access to the same region
    #[inline]
    #[allow(dead_code)]
    unsafe fn as_slice(&self, len: usize) -> &[u8] {
        std::slice::from_raw_parts(self.ptr, len)
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe {
            let result = cuMemFreeHost(self.ptr as *mut std::ffi::c_void);
            if result != CUresult::CUDA_SUCCESS {
                eprintln!("Warning: Failed to free pinned memory: {result:?}");
            }
        }
    }
}

// SAFETY: PinnedBuffer owns the memory and can be safely sent between threads.
// The PORTABLE flag ensures it can be accessed from any CUDA context.
unsafe impl Send for PinnedBuffer {}

// NOT Sync: Each buffer should be owned by a single worker thread at a time
// to avoid race conditions on the underlying memory.

/// Keyspace partition for a single GPU
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyspacePartition {
    /// Starting index in the keyspace
    pub start_idx: u64,
    /// Number of words to generate
    pub count: u64,
}

impl KeyspacePartition {
    /// Create a new keyspace partition
    pub fn new(start_idx: u64, count: u64) -> Self {
        Self { start_idx, count }
    }

    /// Get the end index (exclusive)
    ///
    /// Like the index of each word, it wraps beyond 2^64.
    pub fn end_idx(&self) -> u64 {
        self.start_idx.wrapping_add(self.count)
    }
}

/// Partition keyspace across multiple GPUs
///
/// Uses static partitioning: divides keyspace evenly, with any remainder
/// going to the first GPU.
///
/// # Arguments
/// * `total_keyspace` - Total number of words to generate
/// * `num_gpus` - Number of GPUs to distribute across
///
/// # Returns
/// Vector of partitions, one per GPU
///
/// # Example
/// ```
/// use gpu_scatter_gather::multigpu::partition_keyspace;
///
/// let partitions = partition_keyspace(1_000_000, 3);
/// assert_eq!(partitions.len(), 3);
/// assert_eq!(partitions[0].count, 333_334); // Gets the extra 1
/// assert_eq!(partitions[1].count, 333_333);
/// assert_eq!(partitions[2].count, 333_333);
/// ```
pub fn partition_keyspace(total_keyspace: u64, num_gpus: usize) -> Vec<KeyspacePartition> {
    if num_gpus == 0 {
        return vec![];
    }

    let chunk_size = total_keyspace / num_gpus as u64;
    let remainder = total_keyspace % num_gpus as u64;

    let mut partitions = Vec::with_capacity(num_gpus);
    let mut start_idx = 0;

    for gpu_id in 0..num_gpus {
        // Give remainder to first GPU for load balancing
        let count = if gpu_id == 0 {
            chunk_size + remainder
        } else {
            chunk_size
        };

        partitions.push(KeyspacePartition::new(start_idx, count));
        start_idx += count;
    }

    partitions
}

/// Worker managing a single GPU device
pub struct GpuWorker {
    /// Device ID (0-based)
    device_id: i32,
    /// GPU context for this device
    context: GpuContext,
    /// CUDA stream for async operations (optional)
    stream: Option<CUstream>,
}

impl GpuWorker {
    /// Create a new GPU worker for the specified device
    ///
    /// The worker's context is not left current on the calling thread: it is
    /// made current only while the worker uses it.
    pub fn new(device_id: i32) -> Result<Self> {
        let context = GpuContext::with_device(device_id)
            .with_context(|| format!("Failed to create GPU context for device {device_id}"))?;
        // Dropping `context` on an error destroys it
        context
            .pop_current()
            .with_context(|| format!("Failed to release the context of device {device_id}"))?;

        Ok(Self {
            device_id,
            context,
            stream: None,
        })
    }

    /// Create a GPU worker (async mode - streams created per-thread)
    ///
    /// Note: We don't create CUDA streams here because streams must be created
    /// in the same thread/context where they'll be used. The async implementation
    /// creates streams in worker threads instead.
    ///
    /// The worker's context is not left current on the calling thread.
    pub fn new_with_stream(device_id: i32) -> Result<Self> {
        let context = GpuContext::with_device(device_id)
            .with_context(|| format!("Failed to create GPU context for device {device_id}"))?;
        // Dropping `context` on an error destroys it
        context
            .pop_current()
            .with_context(|| format!("Failed to release the context of device {device_id}"))?;

        Ok(Self {
            device_id,
            context,
            stream: None, // Streams created in worker threads, not here
        })
    }

    /// Get the device ID
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Get a reference to the GPU context
    pub fn context(&self) -> &GpuContext {
        &self.context
    }

    /// Get a mutable reference to the GPU context
    pub fn context_mut(&mut self) -> &mut GpuContext {
        &mut self.context
    }

    /// Get the CUDA stream (if available)
    pub fn stream(&self) -> Option<CUstream> {
        self.stream
    }
}

impl Drop for GpuWorker {
    fn drop(&mut self) {
        // Cleanup CUDA stream if it was created
        if let Some(stream) = self.stream {
            unsafe {
                // Synchronize stream before destroying
                let _ = cuStreamSynchronize(stream);
                let _ = cuStreamDestroy_v2(stream);
            }
        }
    }
}

/// Multi-GPU context for parallel wordlist generation
///
/// The constructors leave the calling thread's current CUDA context as it was
/// found, and a context can be dropped on any thread whatever context is
/// current there.
pub struct MultiGpuContext {
    /// Workers for each GPU (used for single-GPU fast path)
    workers: Vec<GpuWorker>,
    /// Number of devices
    num_devices: usize,
    /// Enable async kernel launches with CUDA streams
    async_mode: bool,
    /// Persistent worker threads (for multi-GPU path)
    /// Each tuple: (work_sender, thread_handle)
    worker_threads: Option<Vec<(Sender<WorkerMessage>, JoinHandle<()>)>>,
    /// Pinned memory buffers (one per worker) for fast PCIe transfers.
    /// They belong to the last worker's context and must be freed before the
    /// workers are destroyed (see `Drop for MultiGpuContext`).
    pinned_buffers: Vec<PinnedBuffer>,
    /// Size of each pinned buffer in bytes, the limit for the output of a batch
    max_buffer_size: usize,
    /// Share of each worker in a batch
    balancer: LoadBalancer,
}

impl MultiGpuContext {
    /// Create multi-GPU context with all available devices
    pub fn new() -> Result<Self> {
        Self::new_with_options(false)
    }

    /// Create multi-GPU context with all available devices and async mode
    pub fn new_async() -> Result<Self> {
        Self::new_with_options(true)
    }

    /// Create multi-GPU context with all available devices and optional async mode
    fn new_with_options(async_mode: bool) -> Result<Self> {
        // Get device count
        let device_count = unsafe {
            cuda_driver_sys::cuInit(0);
            let mut count = 0;
            if cuda_driver_sys::cuDeviceGetCount(&mut count)
                != cuda_driver_sys::CUresult::CUDA_SUCCESS
            {
                anyhow::bail!("Failed to get device count");
            }
            count
        };

        if device_count == 0 {
            anyhow::bail!("No CUDA devices found");
        }

        Self::with_devices_and_options(&(0..device_count).collect::<Vec<_>>(), async_mode)
    }

    /// Create multi-GPU context with specific devices
    pub fn with_devices(device_ids: &[i32]) -> Result<Self> {
        Self::with_devices_and_options(device_ids, false)
    }

    /// Create multi-GPU context with specific devices and async mode
    pub fn with_devices_async(device_ids: &[i32]) -> Result<Self> {
        Self::with_devices_and_options(device_ids, true)
    }

    /// Create multi-GPU context with specific devices and optional async mode
    fn with_devices_and_options(device_ids: &[i32], async_mode: bool) -> Result<Self> {
        if device_ids.is_empty() {
            anyhow::bail!("Must specify at least one device");
        }

        // Create workers for each device
        let mut workers = Vec::with_capacity(device_ids.len());
        for &device_id in device_ids {
            let worker_result = if async_mode {
                GpuWorker::new_with_stream(device_id)
            } else {
                GpuWorker::new(device_id)
            };

            match worker_result {
                Ok(worker) => workers.push(worker),
                Err(e) => {
                    // Log warning but continue with remaining devices
                    eprintln!("Warning: Failed to initialize device {device_id}: {e}");
                    eprintln!("Continuing with remaining devices...");
                }
            }
        }

        if workers.is_empty() {
            anyhow::bail!("Failed to initialize any GPU devices");
        }

        let num_devices = workers.len();

        // For multi-GPU systems (2+), spawn persistent worker threads
        let worker_threads = if num_devices >= 2 {
            let mut threads = Vec::with_capacity(num_devices);

            // Use the ids of the workers that were created: a device that failed
            // to initialise is skipped above, so the requested ids no longer line
            // up with the workers.
            for device_id in workers.iter().map(GpuWorker::device_id) {
                let (work_sender, work_receiver) = channel::<WorkerMessage>();
                let use_async = async_mode;

                let handle = thread::spawn(move || {
                    // Create GPU context ONCE for this worker thread
                    let gpu_ctx = match GpuContext::with_device(device_id) {
                        Ok(ctx) => ctx,
                        Err(e) => {
                            eprintln!(
                                "Worker thread for GPU {device_id} failed to create context: {e}"
                            );
                            return;
                        }
                    };

                    // Create CUDA stream ONCE if async mode
                    let stream = if use_async {
                        unsafe {
                            let mut stream_ptr: CUstream = std::ptr::null_mut();
                            let result = cuStreamCreate(&mut stream_ptr, 0);
                            if result != CUresult::CUDA_SUCCESS {
                                eprintln!(
                                    "Worker thread for GPU {device_id} failed to create stream: {result:?}"
                                );
                                return;
                            }
                            stream_ptr
                        }
                    } else {
                        std::ptr::null_mut()
                    };

                    // Worker loop: process work items until shutdown
                    while let Ok(msg) = work_receiver.recv() {
                        match msg {
                            WorkerMessage::Shutdown => {
                                // Cleanup and exit
                                unsafe {
                                    if !stream.is_null() {
                                        let _ = cuStreamSynchronize(stream);
                                        let _ = cuStreamDestroy_v2(stream);
                                    }
                                }
                                break;
                            }
                            WorkerMessage::Work(work_item) => {
                                // Process work item with pinned memory pointer
                                let result = Self::process_work_item(
                                    &gpu_ctx,
                                    work_item.partition,
                                    &work_item.charsets,
                                    &work_item.mask,
                                    work_item.output_format,
                                    stream,
                                    work_item.pinned_ptr,
                                );

                                // Send result back (ignore errors if receiver dropped)
                                let _ = work_item.result_sender.send(result);
                            }
                        }
                    }
                });

                threads.push((work_sender, handle));
            }

            Some(threads)
        } else {
            None // Single GPU uses fast path
        };

        // Allocate pinned memory buffers (one per worker)
        // Default: 1 GB per buffer, covers ~111M 8-char words
        // The allocation runs inside the last worker's context, which is also the
        // one that frees the buffers (see `Drop for MultiGpuContext`). The guard
        // covers the whole `collect`, so buffers allocated before a failure are
        // freed in it too.
        let max_buffer_size = 1_000_000_000; // 1 GB per worker
        let pinned_result = match workers.last().map(|w| w.context.make_current()) {
            Some(Ok(_guard)) => (0..num_devices)
                .map(|_| PinnedBuffer::new(max_buffer_size))
                .collect::<Result<Vec<_>>>(),
            Some(Err(e)) => Err(e),
            None => unreachable!("at least one worker exists"),
        };
        let pinned_buffers: Vec<PinnedBuffer> = match pinned_result
            .with_context(|| format!("Failed to allocate pinned memory for {num_devices} workers"))
        {
            Ok(buffers) => buffers,
            Err(e) => {
                // Stop the worker threads, then destroy the worker contexts
                if let Some(mut threads) = worker_threads {
                    shutdown_worker_threads(&mut threads);
                }
                destroy_workers_in_reverse(&mut workers);
                return Err(e);
            }
        };

        // Equal shares until batches say otherwise
        let balancer = LoadBalancer::new(num_devices);

        Ok(Self {
            workers,
            num_devices,
            async_mode,
            worker_threads,
            pinned_buffers,
            max_buffer_size,
            balancer,
        })
    }

    /// Get number of active devices
    pub fn num_devices(&self) -> usize {
        self.num_devices
    }

    /// Get workers
    pub fn workers(&self) -> &[GpuWorker] {
        &self.workers
    }

    /// Get mutable workers
    pub fn workers_mut(&mut self) -> &mut [GpuWorker] {
        &mut self.workers
    }

    /// Get a specific worker by index
    pub fn worker(&self, index: usize) -> Option<&GpuWorker> {
        self.workers.get(index)
    }

    /// Get a specific worker by index (mutable)
    pub fn worker_mut(&mut self, index: usize) -> Option<&mut GpuWorker> {
        self.workers.get_mut(index)
    }

    /// Partition a keyspace for generation across GPUs
    ///
    /// # Arguments
    /// * `start_idx` - Starting index in global keyspace
    /// * `count` - Total number of words to generate
    ///
    /// # Returns
    /// Vector of partitions, one per active GPU
    pub fn partition(&self, start_idx: u64, count: u64) -> Vec<KeyspacePartition> {
        match self.balancer.shares() {
            Some(shares) if self.num_devices > 1 => {
                Self::adaptive_partition(shares, start_idx, count)
            }
            // Static partitioning until a batch has changed the shares
            _ => partition_keyspace(count, self.num_devices)
                .into_iter()
                .map(|p| KeyspacePartition::new(start_idx.wrapping_add(p.start_idx), p.count))
                .collect(),
        }
    }

    /// Adaptive keyspace partitioning according to the workers' shares
    ///
    /// # Arguments
    /// * `shares` - Share of each worker, adding up to 1
    /// * `start_idx` - Starting index in global keyspace
    /// * `total_work` - Total number of words to generate
    ///
    /// # Returns
    /// Vector of partitions, one per share, whose counts add up to `total_work`
    ///
    /// # Example
    /// Shares of 0.625 and 0.375 give GPU 0 62.5% and GPU 1 37.5% of the work.
    fn adaptive_partition(
        shares: &[f64],
        start_idx: u64,
        total_work: u64,
    ) -> Vec<KeyspacePartition> {
        let mut partitions = Vec::with_capacity(shares.len());
        let mut allocated = 0u64;
        let mut current_start = start_idx;

        for (gpu_id, share) in shares.iter().enumerate() {
            let count = if gpu_id == shares.len() - 1 {
                // Last GPU gets the remainder, so the counts add up to `total_work`
                total_work - allocated
            } else {
                // Rounding up must not hand out more than is still unallocated
                let count = (total_work as f64 * share).round() as u64;
                let count = count.min(total_work - allocated);
                allocated += count;
                count
            };

            partitions.push(KeyspacePartition::new(current_start, count));
            current_start = current_start.wrapping_add(count);
        }

        partitions
    }

    /// Process a work item on a persistent worker thread
    ///
    /// This is called by persistent worker threads to generate a batch.
    /// The GPU context and stream are owned by the worker thread.
    /// Output is written directly to pinned memory for fast PCIe transfers.
    ///
    /// Returns (output_size, duration) for performance tracking
    fn process_work_item(
        gpu_ctx: &GpuContext,
        partition: KeyspacePartition,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        output_format: i32,
        stream: CUstream,
        pinned_ptr: SendPtr,
    ) -> Result<(usize, Duration)> {
        let start_time = std::time::Instant::now();

        unsafe {
            // Calculate output size
            let output_size = checked_output_size(
                partition.count,
                mask.len(),
                output_format,
                pinned_ptr.capacity,
            )?;

            // Generate batch using device pointer API with optional stream
            let (device_ptr, size) = gpu_ctx.generate_batch_device_stream(
                charsets,
                mask,
                partition.start_idx,
                partition.count,
                stream,
                output_format,
            )?;

            // Verify size
            if size != output_size {
                eprintln!("[WARNING] Size mismatch! expected={output_size}, got={size}");
            }

            // The copy below writes `size` bytes, so that is what has to fit
            if let Err(e) = checked_end(0, size, pinned_ptr.capacity) {
                let _ = cuMemFree_v2(device_ptr);
                return Err(e);
            }

            // Copy directly to pinned memory (FAST! ~2x faster than pageable)
            let copy_result = if !stream.is_null() {
                cuMemcpyDtoHAsync_v2(
                    pinned_ptr.as_mut_ptr() as *mut std::ffi::c_void,
                    device_ptr,
                    size,
                    stream,
                )
            } else {
                cuMemcpyDtoH_v2(
                    pinned_ptr.as_mut_ptr() as *mut std::ffi::c_void,
                    device_ptr,
                    size,
                )
            };

            if copy_result != CUresult::CUDA_SUCCESS {
                let _ = cuMemFree_v2(device_ptr);
                anyhow::bail!("Failed to copy results to pinned memory: {copy_result:?}");
            }

            // Synchronize stream to ensure copy completes
            if !stream.is_null() {
                let sync_result = cuStreamSynchronize(stream);
                if sync_result != CUresult::CUDA_SUCCESS {
                    let _ = cuMemFree_v2(device_ptr);
                    anyhow::bail!("Failed to synchronize stream: {sync_result:?}");
                }
            } else {
                let _ = cuCtxSynchronize();
            }

            // Free device memory
            let _ = cuMemFree_v2(device_ptr);

            // Calculate elapsed time
            let duration = start_time.elapsed();

            // Return size written and duration for stats tracking
            Ok((size, duration))
        }
    }

    /// Generate batch with zero-copy callback API (Phase 3 optimization)
    ///
    /// This method generates data directly into pinned memory and provides
    /// a callback with a slice reference, eliminating the final copy to Vec.
    ///
    /// For single GPU: TRUE zero-copy (no pinned→Vec allocation)
    /// For multi-GPU: One fast pinned→pinned copy, then callback (no Vec allocation)
    ///
    /// # Arguments
    /// * `charsets` - Character set definitions
    /// * `mask` - Mask pattern
    /// * `start_idx` - Starting index in global keyspace
    /// * `batch_size` - Total number of words to generate
    /// * `output_format` - Output format (WG_FORMAT_*)
    /// * `f` - Callback function that processes the data in pinned memory
    ///
    /// # Returns
    /// Result from the callback function. For a `batch_size` of 0, `f` is called
    /// with an empty slice; no work is dispatched and `charsets` and `mask` are
    /// not validated.
    ///
    /// # Errors
    /// Returns an error if generation fails. The output of one batch, for all
    /// GPUs together, is limited by the pinned buffers to 1 000 000 000 bytes:
    /// a `batch_size` with a larger output is rejected before any work is
    /// dispatched, and `f` is not called.
    ///
    /// # Example
    /// ```no_run
    /// use gpu_scatter_gather::multigpu::MultiGpuContext;
    /// use std::collections::HashMap;
    /// use std::io::Write;
    ///
    /// let mut ctx = MultiGpuContext::new()?;
    /// let mut charsets = HashMap::new();
    /// charsets.insert(1, b"abc".to_vec());
    /// let mask = vec![1, 1];
    ///
    /// // Write directly to file without allocating Vec
    /// let mut file = std::fs::File::create("output.txt")?;
    /// ctx.generate_batch_with(&charsets, &mask, 0, 9, 0, |data| {
    ///     file.write_all(data)
    /// })?;
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn generate_batch_with<F, R>(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
        f: F,
    ) -> Result<R>
    where
        F: FnOnce(&[u8]) -> R,
    {
        // All output ends up in one pinned buffer, so it has to fit into one
        checked_output_size(batch_size, mask.len(), output_format, self.max_buffer_size)?;

        // The single-worker paths would ask CUDA for a 0-byte allocation, which fails
        if batch_size == 0 {
            return Ok(f(&[]));
        }

        if self.async_mode {
            self.generate_batch_with_async(charsets, mask, start_idx, batch_size, output_format, f)
        } else {
            self.generate_batch_with_sync(charsets, mask, start_idx, batch_size, output_format, f)
        }
    }

    /// Generate batch across all GPUs in parallel (optimized version)
    ///
    /// This is a convenience wrapper around `generate_batch_with` that returns `Vec<u8>`.
    /// For maximum performance (zero-copy), use `generate_batch_with` directly.
    ///
    /// # Arguments
    /// * `charsets` - Character set definitions
    /// * `mask` - Mask pattern
    /// * `start_idx` - Starting index in global keyspace
    /// * `batch_size` - Total number of words to generate
    /// * `output_format` - Output format (WG_FORMAT_*)
    ///
    /// # Returns
    /// Concatenated output from all GPUs in order, empty for a `batch_size` of 0
    ///
    /// # Errors
    /// Returns an error if generation fails, or if the output of `batch_size`
    /// words is larger than 1 000 000 000 bytes, the size of a pinned buffer.
    pub fn generate_batch(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
    ) -> Result<Vec<u8>> {
        self.generate_batch_with(
            charsets,
            mask,
            start_idx,
            batch_size,
            output_format,
            |data| data.to_vec(),
        )
    }

    /// Generate batch with callback (synchronous version)
    ///
    /// Uses pinned memory for faster PCIe transfers. Data is provided to callback
    /// directly from pinned memory, eliminating the final Vec allocation.
    ///
    /// # Arguments
    /// * `charsets` - Character set definitions
    /// * `mask` - Mask pattern
    /// * `start_idx` - Starting index in global keyspace
    /// * `batch_size` - Total number of words to generate
    /// * `output_format` - Output format (WG_FORMAT_*)
    /// * `f` - Callback to process data in pinned memory
    ///
    /// # Returns
    /// Result from callback
    fn generate_batch_with_sync<F, R>(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
        f: F,
    ) -> Result<R>
    where
        F: FnOnce(&[u8]) -> R,
    {
        // Fast path for single GPU: use pinned memory, no threading overhead
        if self.num_devices == 1 {
            unsafe {
                // Get pinned buffer pointer
                let pinned_ptr = self.pinned_buffers[0].as_mut_ptr();

                // The copy, synchronisation and free below use the current
                // context, so workers[0]'s context is made current until before
                // the callback runs
                let guard = self.workers[0].context.make_current()?;

                // Generate using device pointer API
                let (device_ptr, size) = self.workers[0].context.generate_batch_device_stream(
                    charsets,
                    mask,
                    start_idx,
                    batch_size,
                    std::ptr::null_mut(), // No stream for single GPU
                    output_format,
                )?;

                // The copy below writes `size` bytes, so that is what has to fit
                if let Err(e) = checked_end(0, size, self.max_buffer_size) {
                    let _ = cuMemFree_v2(device_ptr);
                    return Err(e);
                }

                // Copy to pinned memory
                let copy_result =
                    cuMemcpyDtoH_v2(pinned_ptr as *mut std::ffi::c_void, device_ptr, size);

                if copy_result != CUresult::CUDA_SUCCESS {
                    let _ = cuMemFree_v2(device_ptr);
                    anyhow::bail!("Failed to copy to pinned memory: {copy_result:?}");
                }

                // Synchronize
                let _ = cuCtxSynchronize();

                // Free device memory
                let _ = cuMemFree_v2(device_ptr);

                // The callback reads pinned host memory only
                drop(guard);

                // Call callback with pinned memory slice (ZERO-COPY!)
                let slice = std::slice::from_raw_parts(pinned_ptr, size);
                return Ok(f(slice));
            }
        }

        // Multi-GPU path: use persistent worker threads with pinned memory
        use std::sync::mpsc::channel;

        // Partition keyspace across GPUs
        let partitions = self.partition(start_idx, batch_size);
        check_partitions(&partitions, mask.len(), output_format, self.max_buffer_size)?;

        // Get reference to worker threads
        let worker_threads = self
            .worker_threads
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Worker threads not initialized"))?;

        // Create result channels for each worker
        let mut result_receivers = Vec::new();

        for (gpu_idx, partition) in partitions.iter().enumerate() {
            // Skip empty partitions
            if partition.count == 0 {
                let (tx, rx) = channel();
                let _ = tx.send(Ok((0, Duration::ZERO)));
                result_receivers.push((rx, gpu_idx));
                continue;
            }

            // Create result channel for this work item
            let (result_tx, result_rx) = channel();

            // Create work item with pinned buffer pointer
            let work_item = WorkItem {
                charsets: charsets.clone(),
                mask: mask.to_vec(),
                partition: *partition,
                output_format,
                pinned_ptr: SendPtr::new(
                    self.pinned_buffers[gpu_idx].as_mut_ptr(),
                    self.max_buffer_size,
                ),
                result_sender: result_tx,
            };

            // Send work to persistent worker thread
            worker_threads[gpu_idx]
                .0
                .send(WorkerMessage::Work(work_item))
                .map_err(|e| anyhow::anyhow!("Failed to send work to GPU {gpu_idx}: {e}"))?;

            result_receivers.push((result_rx, gpu_idx));
        }

        // Collect results from workers (size, duration, worker_id)
        let results: Vec<(usize, Duration, usize)> = result_receivers
            .into_iter()
            .map(|(rx, worker_id)| {
                let (size, duration) = rx
                    .recv()
                    .with_context(|| format!("Failed to receive from GPU {worker_id}"))??;
                Ok((size, duration, worker_id))
            })
            .collect::<Result<Vec<_>>>()?;

        // Move the shares towards equal finishing times; `results` is in worker order
        let samples: Vec<(Duration, u64)> = results
            .iter()
            .map(|&(size, duration, _)| {
                let words = size / bytes_per_word(mask.len(), output_format);
                (duration, words as u64)
            })
            .collect();
        self.balancer.record_batch(&samples);

        // Calculate total size
        let total_size: usize = results.iter().map(|(size, _, _)| size).sum();

        // Concatenate from worker pinned buffers into buffer[0], then callback
        unsafe {
            let output_ptr = self.pinned_buffers[0].as_mut_ptr();
            let mut offset = 0;

            for (size, _, worker_id) in results {
                if size > 0 {
                    let end = checked_end(offset, size, self.max_buffer_size)?;
                    // Copy from worker buffer to buffer[0] (fast pinned→pinned memcpy).
                    // For worker 0 the source is the destination itself, so the ranges
                    // may overlap (exactly): `copy`, not `copy_nonoverlapping`.
                    std::ptr::copy(
                        self.pinned_buffers[worker_id].as_ptr(),
                        output_ptr.add(offset),
                        size,
                    );
                    offset = end;
                }
            }

            // Call callback with concatenated data in buffer[0] (NO Vec allocation!)
            let slice = std::slice::from_raw_parts(output_ptr, total_size);
            Ok(f(slice))
        }
    }

    /// Generate batch with callback (async optimized version)
    ///
    /// This implementation uses:
    /// - Pinned memory allocation (cuMemAllocHost) for 2x faster PCIe transfers
    /// - CUDA streams for overlapped kernel execution (5-10% improvement)
    /// - Async memory copies for pipelined data transfers
    /// - Zero-copy callback API (no Vec allocation)
    ///
    /// Expected improvement: 10-15% throughput gain over sync version
    ///
    /// # Arguments
    /// * `charsets` - Character set definitions
    /// * `mask` - Mask pattern
    /// * `start_idx` - Starting index in global keyspace
    /// * `batch_size` - Total number of words to generate
    /// * `output_format` - Output format (WG_FORMAT_*)
    /// * `f` - Callback to process data in pinned memory
    ///
    /// # Returns
    /// Result from callback
    fn generate_batch_with_async<F, R>(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
        f: F,
    ) -> Result<R>
    where
        F: FnOnce(&[u8]) -> R,
    {
        // Fast path for single GPU: use pinned memory, no threading overhead
        if self.num_devices == 1 {
            unsafe {
                // Get pinned buffer pointer
                let pinned_ptr = self.pinned_buffers[0].as_mut_ptr();

                // The copy, synchronisation and free below use the current
                // context, so workers[0]'s context is made current until before
                // the callback runs
                let guard = self.workers[0].context.make_current()?;

                // Generate using device pointer API
                let (device_ptr, size) = self.workers[0].context.generate_batch_device_stream(
                    charsets,
                    mask,
                    start_idx,
                    batch_size,
                    std::ptr::null_mut(), // No stream for single GPU
                    output_format,
                )?;

                // The copy below writes `size` bytes, so that is what has to fit
                if let Err(e) = checked_end(0, size, self.max_buffer_size) {
                    let _ = cuMemFree_v2(device_ptr);
                    return Err(e);
                }

                // Copy to pinned memory
                let copy_result =
                    cuMemcpyDtoH_v2(pinned_ptr as *mut std::ffi::c_void, device_ptr, size);

                if copy_result != CUresult::CUDA_SUCCESS {
                    let _ = cuMemFree_v2(device_ptr);
                    anyhow::bail!("Failed to copy to pinned memory: {copy_result:?}");
                }

                // Synchronize
                let _ = cuCtxSynchronize();

                // Free device memory
                let _ = cuMemFree_v2(device_ptr);

                // The callback reads pinned host memory only
                drop(guard);

                // Call callback with pinned memory slice (ZERO-COPY!)
                let slice = std::slice::from_raw_parts(pinned_ptr, size);
                return Ok(f(slice));
            }
        }

        // Multi-GPU path: use persistent worker threads (async mode uses streams)
        use std::sync::mpsc::channel;

        // Partition keyspace across GPUs
        let partitions = self.partition(start_idx, batch_size);
        check_partitions(&partitions, mask.len(), output_format, self.max_buffer_size)?;

        // Get reference to worker threads
        let worker_threads = self
            .worker_threads
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Worker threads not initialized"))?;

        // Create result channels for each worker
        let mut result_receivers = Vec::new();

        for (gpu_idx, partition) in partitions.iter().enumerate() {
            // Skip empty partitions
            if partition.count == 0 {
                let (tx, rx) = channel();
                let _ = tx.send(Ok((0, Duration::ZERO)));
                result_receivers.push((rx, gpu_idx));
                continue;
            }

            // Create result channel for this work item
            let (result_tx, result_rx) = channel();

            // Create work item with pinned buffer pointer
            let work_item = WorkItem {
                charsets: charsets.clone(),
                mask: mask.to_vec(),
                partition: *partition,
                output_format,
                pinned_ptr: SendPtr::new(
                    self.pinned_buffers[gpu_idx].as_mut_ptr(),
                    self.max_buffer_size,
                ),
                result_sender: result_tx,
            };

            // Send work to persistent worker thread
            worker_threads[gpu_idx]
                .0
                .send(WorkerMessage::Work(work_item))
                .map_err(|e| anyhow::anyhow!("Failed to send work to GPU {gpu_idx}: {e}"))?;

            result_receivers.push((result_rx, gpu_idx));
        }

        // Collect results from workers (size, duration, worker_id)
        let results: Vec<(usize, Duration, usize)> = result_receivers
            .into_iter()
            .map(|(rx, worker_id)| {
                let (size, duration) = rx
                    .recv()
                    .with_context(|| format!("Failed to receive from GPU {worker_id}"))??;
                Ok((size, duration, worker_id))
            })
            .collect::<Result<Vec<_>>>()?;

        // Move the shares towards equal finishing times; `results` is in worker order
        let samples: Vec<(Duration, u64)> = results
            .iter()
            .map(|&(size, duration, _)| {
                let words = size / bytes_per_word(mask.len(), output_format);
                (duration, words as u64)
            })
            .collect();
        self.balancer.record_batch(&samples);

        // Calculate total size
        let total_size: usize = results.iter().map(|(size, _, _)| size).sum();

        // Concatenate from worker pinned buffers into buffer[0], then callback
        unsafe {
            let output_ptr = self.pinned_buffers[0].as_mut_ptr();
            let mut offset = 0;

            for (size, _, worker_id) in results {
                if size > 0 {
                    let end = checked_end(offset, size, self.max_buffer_size)?;
                    // Copy from worker buffer to buffer[0] (fast pinned→pinned memcpy).
                    // For worker 0 the source is the destination itself, so the ranges
                    // may overlap (exactly): `copy`, not `copy_nonoverlapping`.
                    std::ptr::copy(
                        self.pinned_buffers[worker_id].as_ptr(),
                        output_ptr.add(offset),
                        size,
                    );
                    offset = end;
                }
            }

            // Call callback with concatenated data in buffer[0] (NO Vec allocation!)
            let slice = std::slice::from_raw_parts(output_ptr, total_size);
            Ok(f(slice))
        }
    }
}

/// Send the shutdown signal to all worker threads and wait for them to exit
fn shutdown_worker_threads(worker_threads: &mut Vec<(Sender<WorkerMessage>, JoinHandle<()>)>) {
    // Send shutdown signal to all workers
    for (sender, _) in worker_threads.iter() {
        let _ = sender.send(WorkerMessage::Shutdown);
    }

    // Wait for all workers to exit. `JoinHandle::join` has no timeout: a worker
    // stuck in a work item blocks this function until it returns.
    while let Some((_, handle)) = worker_threads.pop() {
        let _ = handle.join();
    }
}

/// Destroy worker contexts in reverse order of creation.
///
/// A worker's context is not left on any thread's context stack (see
/// `GpuWorker::new`), so the order does not matter for the stack; it is kept
/// as the reverse of the creation for symmetry with it.
fn destroy_workers_in_reverse(workers: &mut Vec<GpuWorker>) {
    while let Some(worker) = workers.pop() {
        drop(worker);
    }
}

impl Drop for MultiGpuContext {
    fn drop(&mut self) {
        // Gracefully shutdown persistent worker threads
        if let Some(ref mut worker_threads) = self.worker_threads {
            shutdown_worker_threads(worker_threads);
        }

        // The pinned buffers were allocated while the last worker's context was
        // current, so they are freed inside that context, before it is destroyed
        {
            let _guard = self
                .workers
                .last()
                .and_then(|w| w.context.make_current().ok());
            self.pinned_buffers.clear();
        }

        // Then the worker contexts, last created first
        destroy_workers_in_reverse(&mut self.workers);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Keyspace partitioning tests
    #[test]
    fn test_partition_keyspace_even() {
        let partitions = partition_keyspace(1000, 4);
        assert_eq!(partitions.len(), 4);
        assert_eq!(partitions[0], KeyspacePartition::new(0, 250));
        assert_eq!(partitions[1], KeyspacePartition::new(250, 250));
        assert_eq!(partitions[2], KeyspacePartition::new(500, 250));
        assert_eq!(partitions[3], KeyspacePartition::new(750, 250));

        // Verify coverage
        assert_eq!(partitions[3].end_idx(), 1000);
    }

    #[test]
    fn test_partition_keyspace_uneven() {
        let partitions = partition_keyspace(1001, 4);
        assert_eq!(partitions.len(), 4);
        assert_eq!(partitions[0], KeyspacePartition::new(0, 251)); // Gets extra 1
        assert_eq!(partitions[1], KeyspacePartition::new(251, 250));
        assert_eq!(partitions[2], KeyspacePartition::new(501, 250));
        assert_eq!(partitions[3], KeyspacePartition::new(751, 250));

        // Verify total coverage
        let total: u64 = partitions.iter().map(|p| p.count).sum();
        assert_eq!(total, 1001);
        assert_eq!(partitions[3].end_idx(), 1001);
    }

    #[test]
    fn test_partition_keyspace_small() {
        // Keyspace smaller than GPU count
        let partitions = partition_keyspace(2, 4);
        assert_eq!(partitions.len(), 4);
        assert_eq!(partitions[0], KeyspacePartition::new(0, 2)); // Gets all
        assert_eq!(partitions[1], KeyspacePartition::new(2, 0)); // Empty
        assert_eq!(partitions[2], KeyspacePartition::new(2, 0)); // Empty
        assert_eq!(partitions[3], KeyspacePartition::new(2, 0)); // Empty

        let total: u64 = partitions.iter().map(|p| p.count).sum();
        assert_eq!(total, 2);
    }

    #[test]
    fn test_partition_keyspace_single_gpu() {
        let partitions = partition_keyspace(1000000, 1);
        assert_eq!(partitions.len(), 1);
        assert_eq!(partitions[0], KeyspacePartition::new(0, 1000000));
    }

    #[test]
    fn test_partition_keyspace_zero_gpus() {
        let partitions = partition_keyspace(1000, 0);
        assert_eq!(partitions.len(), 0);
    }

    #[test]
    fn test_partition_keyspace_large() {
        // Test with realistic large keyspace
        let partitions = partition_keyspace(100_000_000, 3);
        assert_eq!(partitions.len(), 3);

        // 100M / 3 = 33,333,333 with remainder 1
        assert_eq!(partitions[0].count, 33_333_334);
        assert_eq!(partitions[1].count, 33_333_333);
        assert_eq!(partitions[2].count, 33_333_333);

        // Verify no gaps or overlaps
        assert_eq!(partitions[0].end_idx(), partitions[1].start_idx);
        assert_eq!(partitions[1].end_idx(), partitions[2].start_idx);
        assert_eq!(partitions[2].end_idx(), 100_000_000);

        let total: u64 = partitions.iter().map(|p| p.count).sum();
        assert_eq!(total, 100_000_000);
    }

    #[test]
    fn test_keyspace_partition_end_idx() {
        let partition = KeyspacePartition::new(100, 50);
        assert_eq!(partition.start_idx, 100);
        assert_eq!(partition.count, 50);
        assert_eq!(partition.end_idx(), 150);
    }

    // Output size checks
    #[test]
    fn output_size_is_bounded_by_the_capacity() {
        // Newlines, fixed width, packed and the fallback, 8-character words
        for (format, size) in [(0, 900), (1, 900), (2, 800), (7, 900)] {
            assert_eq!(checked_output_size(100, 8, format, 1000).unwrap(), size);
        }
        assert_eq!(checked_output_size(125, 8, 2, 1000).unwrap(), 1000);
        let err = checked_output_size(126, 8, 2, 1000).unwrap_err();
        assert!(err.to_string().contains("capacity of 1000 bytes"), "{err}");
        // The byte count overflows `usize`, wrapped it would be small
        assert!(checked_output_size(u64::MAX / 8 + 1, 8, 2, usize::MAX).is_err());
    }

    #[test]
    fn partitions_are_bounded_together() {
        let partitions = |a, b| [KeyspacePartition::new(0, a), KeyspacePartition::new(a, b)];
        assert!(check_partitions(&partitions(63, 62), 8, 2, 1000).is_ok());
        // Each one fits, the concatenation does not
        assert!(check_partitions(&partitions(63, 63), 8, 2, 1000).is_err());
        assert!(check_partitions(&partitions(u64::MAX, 1), 8, 2, 1000).is_err());
    }

    #[test]
    fn copies_are_bounded_by_the_capacity() {
        assert_eq!(checked_end(600, 400, 1000).unwrap(), 1000);
        assert!(checked_end(600, 401, 1000).is_err());
        assert!(checked_end(1, usize::MAX, usize::MAX).is_err());
    }

    /// Generate `words` packed 8-character words and return the output length
    fn generate_packed_len(ctx: &mut MultiGpuContext, words: u64) -> Result<usize> {
        let mut charsets = HashMap::new();
        charsets.insert(1, b"abcdefghijklmnopqrstuvwxyz".to_vec());
        ctx.generate_batch_with(&charsets, &[1; 8], 0, words, 2, |data| data.len())
    }

    fn assert_batch_too_large(ctx: &mut MultiGpuContext, words: u64) {
        let err = generate_packed_len(ctx, words).expect_err("batch above the capacity");
        assert!(
            err.to_string().contains("capacity of 1000000000 bytes"),
            "{err}"
        );
    }

    /// 1.52 GB from two workers: each partition fits into its buffer, the
    /// concatenation into the first one does not
    #[test]
    fn two_workers_reject_a_batch_above_the_capacity() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        for new in [
            MultiGpuContext::with_devices,
            MultiGpuContext::with_devices_async,
        ] {
            let mut ctx = new(&[0, 0]).expect("create");
            assert_batch_too_large(&mut ctx, 190_000_000);
        }
    }

    /// 1.04 GB from one worker
    #[test]
    fn single_worker_rejects_a_batch_above_the_capacity() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        for new in [
            MultiGpuContext::with_devices,
            MultiGpuContext::with_devices_async,
        ] {
            let mut ctx = new(&[0]).expect("create");
            assert_batch_too_large(&mut ctx, 130_000_000);
        }
    }

    /// 0.96 GB, just below the capacity, is still generated
    #[test]
    fn two_workers_generate_a_batch_just_below_the_capacity() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        for new in [
            MultiGpuContext::with_devices,
            MultiGpuContext::with_devices_async,
        ] {
            let mut ctx = new(&[0, 0]).expect("create");
            let len = generate_packed_len(&mut ctx, 120_000_000).expect("generate");
            assert_eq!(len, 960_000_000);
        }
    }

    // Multi-GPU context tests
    #[test]
    fn test_multi_gpu_context_creation() {
        // Try to create multi-GPU context
        // This will fail if no GPUs are available, which is fine
        match MultiGpuContext::new() {
            Ok(ctx) => {
                assert!(ctx.num_devices() >= 1);
                println!(
                    "Created multi-GPU context with {} device(s)",
                    ctx.num_devices()
                );
            }
            Err(e) => {
                println!("No GPUs available: {e}");
            }
        }
    }

    /// Creating a multi-GPU context leaves the caller's context current, and
    /// dropping it (also with another caller context on top) leaves no worker
    /// context on the stack
    #[test]
    fn drop_with_two_workers_restores_the_callers_context() {
        use cuda_driver_sys::*;
        unsafe {
            if cuInit(0) != CUresult::CUDA_SUCCESS {
                println!("No CUDA driver, skipping");
                return;
            }
            let mut count = 0;
            if cuDeviceGetCount(&mut count) != CUresult::CUDA_SUCCESS || count < 1 {
                println!("No CUDA device, skipping");
                return;
            }
            let mut device = 0;
            assert_eq!(cuDeviceGet(&mut device, 0), CUresult::CUDA_SUCCESS);
            let mut caller: CUcontext = std::ptr::null_mut();
            assert_eq!(
                cuCtxCreate_v2(&mut caller, 0, device),
                CUresult::CUDA_SUCCESS
            );

            for devices in [&[0, 0][..], &[0][..]] {
                let ctx = MultiGpuContext::with_devices(devices).expect("create");
                assert_eq!(ctx.num_devices(), devices.len());
                let mut current: CUcontext = std::ptr::null_mut();
                assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
                assert_eq!(current, caller, "the caller's context is still current");

                // A caller context on top of the stack during the drop
                let mut top: CUcontext = std::ptr::null_mut();
                assert_eq!(cuCtxCreate_v2(&mut top, 0, device), CUresult::CUDA_SUCCESS);
                drop(ctx);
                let mut popped: CUcontext = std::ptr::null_mut();
                assert_eq!(cuCtxPopCurrent_v2(&mut popped), CUresult::CUDA_SUCCESS);
                assert_eq!(popped, top);
                assert_eq!(cuCtxDestroy_v2(top), CUresult::CUDA_SUCCESS);

                assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
                assert_eq!(current, caller, "the caller's context is current again");
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            }

            assert_eq!(cuCtxDestroy_v2(caller), CUresult::CUDA_SUCCESS);
            let mut current: CUcontext = std::ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
            assert!(current.is_null());
        }
    }

    /// With no caller context, creating and dropping leaves none current
    #[test]
    fn create_and_drop_without_a_caller_context_leaves_none_current() {
        use cuda_driver_sys::*;
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        for devices in [&[0, 0][..], &[0][..]] {
            let ctx = MultiGpuContext::with_devices(devices).expect("create");
            let mut current: CUcontext = std::ptr::null_mut();
            unsafe {
                assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
            }
            assert!(current.is_null());
            drop(ctx);
            unsafe {
                assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
            }
            assert!(current.is_null());
        }
    }

    /// The single-GPU fast paths generate with no context current and with a
    /// foreign one current
    #[test]
    fn single_gpu_generate_does_not_rely_on_a_current_worker_context() {
        use cuda_driver_sys::*;
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let mut charsets = HashMap::new();
        charsets.insert(1, b"ab".to_vec());
        for async_mode in [false, true] {
            for foreign in [false, true] {
                let mut ctx = if async_mode {
                    MultiGpuContext::with_devices_async(&[0])
                } else {
                    MultiGpuContext::with_devices(&[0])
                }
                .expect("create");
                let mut caller: CUcontext = std::ptr::null_mut();
                if foreign {
                    unsafe {
                        let mut device = 0;
                        assert_eq!(cuDeviceGet(&mut device, 0), CUresult::CUDA_SUCCESS);
                        assert_eq!(
                            cuCtxCreate_v2(&mut caller, 0, device),
                            CUresult::CUDA_SUCCESS
                        );
                    }
                }
                let out = ctx
                    .generate_batch(&charsets, &[1, 1], 0, 4, 0)
                    .expect("generate");
                assert_eq!(out, b"aa\nab\nba\nbb\n");
                let mut current: CUcontext = std::ptr::null_mut();
                unsafe {
                    assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
                }
                assert_eq!(current, caller);
                drop(ctx);
                if foreign {
                    unsafe {
                        assert_eq!(cuCtxDestroy_v2(caller), CUresult::CUDA_SUCCESS);
                    }
                }
            }
        }
    }

    /// Number of CUDA devices, or `None` (with a message) when there is no
    /// driver or device and the test has to skip.
    fn cuda_device_count_or_skip() -> Option<i32> {
        use cuda_driver_sys::*;
        unsafe {
            if cuInit(0) != CUresult::CUDA_SUCCESS {
                println!("No CUDA driver, skipping");
                return None;
            }
            let mut count = 0;
            if cuDeviceGetCount(&mut count) != CUresult::CUDA_SUCCESS || count < 1 {
                println!("No CUDA device, skipping");
                return None;
            }
            Some(count)
        }
    }

    fn assert_two_workers_generate(ctx: &mut MultiGpuContext) {
        assert_eq!(ctx.num_devices(), 2);
        assert_eq!(ctx.worker(0).unwrap().device_id(), 0);
        assert_eq!(ctx.worker(1).unwrap().device_id(), 0);

        let mut charsets = HashMap::new();
        charsets.insert(1, b"ab".to_vec());
        let out = ctx
            .generate_batch(&charsets, &[1, 1], 0, 4, 0)
            .expect("generate");
        assert_eq!(out, b"aa\nab\nba\nbb\n");
    }

    /// A device that fails to initialise in the middle of the list must not
    /// shift the worker threads onto the wrong device ids
    #[test]
    fn failed_middle_device_keeps_worker_threads_on_their_devices() {
        let Some(count) = cuda_device_count_or_skip() else {
            return;
        };
        // `count` is the first id that is out of range
        let mut ctx = MultiGpuContext::with_devices(&[0, count, 0]).expect("create");
        assert_two_workers_generate(&mut ctx);
    }

    #[test]
    fn failed_middle_device_keeps_async_worker_threads_on_their_devices() {
        let Some(count) = cuda_device_count_or_skip() else {
            return;
        };
        let mut ctx = MultiGpuContext::with_devices_async(&[0, count, 0]).expect("create");
        assert_two_workers_generate(&mut ctx);
    }

    /// Generating across two workers concatenates worker 0's buffer onto itself
    #[test]
    fn two_workers_generate_the_whole_batch() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let mut ctx = MultiGpuContext::with_devices(&[0, 0]).expect("create");
        assert_two_workers_generate(&mut ctx);
        drop(ctx);
        let mut ctx = MultiGpuContext::with_devices_async(&[0, 0]).expect("create");
        assert_two_workers_generate(&mut ctx);
    }

    #[test]
    fn test_multi_gpu_partition() {
        // Test partitioning logic with mock context
        // We can test this even without actual GPUs by creating a mock
        // For now, test the standalone partition_keyspace function
        match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => {
                // Test partitioning with offset
                let partitions = ctx.partition(1000, 100);
                assert_eq!(partitions.len(), 1);
                assert_eq!(partitions[0].start_idx, 1000);
                assert_eq!(partitions[0].count, 100);
                assert_eq!(partitions[0].end_idx(), 1100);
            }
            Err(e) => {
                println!("No GPU available for partition test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_with_single_device() {
        // Test with device 0 only
        match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => {
                assert_eq!(ctx.num_devices(), 1);
                assert_eq!(ctx.worker(0).unwrap().device_id(), 0);
            }
            Err(e) => {
                println!("Device 0 not available: {e}");
            }
        }
    }

    #[test]
    fn test_gpu_worker_creation() {
        // Test creating individual worker
        match GpuWorker::new(0) {
            Ok(worker) => {
                assert_eq!(worker.device_id(), 0);
            }
            Err(e) => {
                println!("Failed to create worker for device 0: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_generate_batch() {
        // Test parallel generation across GPUs
        match MultiGpuContext::with_devices(&[0]) {
            Ok(mut ctx) => {
                // Setup: Simple 2x2 keyspace (4 words total)
                let mut charsets = HashMap::new();
                charsets.insert(1, b"ab".to_vec());

                let mask = vec![1, 1]; // ?1?1 = aa, ab, ba, bb

                // Generate all 4 words
                match ctx.generate_batch(&charsets, &mask, 0, 4, 0) {
                    Ok(output) => {
                        // Verify we got output
                        assert!(!output.is_empty());

                        // Convert to string for verification
                        let output_str = String::from_utf8_lossy(&output);
                        let lines: Vec<&str> = output_str.trim().split('\n').collect();

                        // Should have 4 words
                        assert_eq!(lines.len(), 4);

                        // Verify words are correct
                        assert_eq!(lines[0], "aa");
                        assert_eq!(lines[1], "ab");
                        assert_eq!(lines[2], "ba");
                        assert_eq!(lines[3], "bb");

                        println!("Multi-GPU generation successful: {lines:?}");
                    }
                    Err(e) => {
                        println!("Generation failed: {e}");
                    }
                }
            }
            Err(e) => {
                println!("No GPU available for generation test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_partial_keyspace() {
        // Test generating a subset of the keyspace
        match MultiGpuContext::with_devices(&[0]) {
            Ok(mut ctx) => {
                let mut charsets = HashMap::new();
                charsets.insert(1, b"abc".to_vec());

                let mask = vec![1, 1]; // 3x3 = 9 words total

                // Generate middle 3 words (indices 3, 4, 5)
                match ctx.generate_batch(&charsets, &mask, 3, 3, 0) {
                    Ok(output) => {
                        let output_str = String::from_utf8_lossy(&output);
                        let lines: Vec<&str> = output_str.trim().split('\n').collect();

                        assert_eq!(lines.len(), 3);

                        // Words at indices 3, 4, 5 should be: ba, bb, bc
                        assert_eq!(lines[0], "ba");
                        assert_eq!(lines[1], "bb");
                        assert_eq!(lines[2], "bc");

                        println!("Partial keyspace generation successful: {lines:?}");
                    }
                    Err(e) => {
                        println!("Partial generation failed: {e}");
                    }
                }
            }
            Err(e) => {
                println!("No GPU available for partial generation test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_async_creation() {
        // Test async multi-GPU context creation
        match MultiGpuContext::new_async() {
            Ok(ctx) => {
                assert!(ctx.num_devices() >= 1);
            }
            Err(_e) => {}
        }
    }

    #[test]
    fn test_multi_gpu_async_repeated() {
        // Test async multi-GPU generation with repeated calls (like benchmark does)
        match MultiGpuContext::new_async() {
            Ok(mut ctx) => {
                let mut charsets = HashMap::new();
                charsets.insert(0, b"abcdefghijklmnopqrstuvwxyz".to_vec());
                charsets.insert(1, b"0123456789".to_vec());

                let mask = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1]; // 10 chars

                // Run 3 times like the benchmark does
                for i in 1..=3 {
                    match ctx.generate_batch(&charsets, &mask, 0, 10_000_000, 2) {
                        // 10M words, PACKED
                        Ok(output) => {
                            assert_eq!(output.len(), 100_000_000); // 10M * 10 chars
                            println!("Run {i}: Success!");
                        }
                        Err(e) => {
                            panic!("Run {i} failed: {e}");
                        }
                    }
                }
                println!("All 3 runs successful!");
            }
            Err(e) => {
                println!("No GPU available for async repeated test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_async_large() {
        // Test async multi-GPU generation with large batch (1M words)
        match MultiGpuContext::new_async() {
            Ok(mut ctx) => {
                let mut charsets = HashMap::new();
                charsets.insert(0, b"abcdefghijklmnopqrstuvwxyz".to_vec());
                charsets.insert(1, b"0123456789".to_vec());

                let mask = vec![0, 0, 0, 0, 1, 1]; // ?l?l?l?l?d?d - 6 chars

                // Generate 1M words
                match ctx.generate_batch(&charsets, &mask, 0, 1_000_000, 2) {
                    // PACKED format
                    Ok(output) => {
                        // Verify we got correct output size
                        assert_eq!(output.len(), 6_000_000); // 1M words * 6 chars each
                        println!("Async large batch (1M words) successful!");
                    }
                    Err(e) => {
                        panic!("Large batch generation failed: {e}");
                    }
                }
            }
            Err(e) => {
                println!("No GPU available for async large test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_async_medium() {
        // Test async multi-GPU generation with medium batch
        match MultiGpuContext::new_async() {
            Ok(mut ctx) => {
                let mut charsets = HashMap::new();
                charsets.insert(1, b"abcdefghij".to_vec()); // 10 chars

                let mask = vec![1, 1, 1]; // 10^3 = 1000 words

                // Generate 1000 words
                match ctx.generate_batch(&charsets, &mask, 0, 1000, 2) {
                    // PACKED format
                    Ok(output) => {
                        // Verify we got correct output size
                        assert_eq!(output.len(), 3000); // 1000 words * 3 chars each
                        println!("Async medium batch (1000 words) successful!");
                    }
                    Err(e) => {
                        panic!("Medium batch generation failed: {e}");
                    }
                }
            }
            Err(e) => {
                println!("No GPU available for async medium test: {e}");
            }
        }
    }

    #[test]
    fn test_multi_gpu_async_basic() {
        // Test async multi-GPU generation
        match MultiGpuContext::new_async() {
            Ok(mut ctx) => {
                let mut charsets = HashMap::new();
                charsets.insert(1, b"ab".to_vec());

                let mask = vec![1, 1]; // 2x2 = 4 words total

                // Generate all 4 words using async mode
                match ctx.generate_batch(&charsets, &mask, 0, 4, 0) {
                    Ok(output) => {
                        // Verify we got output
                        assert!(!output.is_empty());

                        // Convert to string for verification
                        let output_str = String::from_utf8_lossy(&output);
                        let lines: Vec<&str> = output_str.trim().split('\n').collect();

                        // Should have 4 words
                        assert_eq!(lines.len(), 4);

                        // Verify words are correct
                        assert_eq!(lines[0], "aa");
                        assert_eq!(lines[1], "ab");
                        assert_eq!(lines[2], "ba");
                        assert_eq!(lines[3], "bb");

                        println!("Async multi-GPU generation successful: {lines:?}");
                    }
                    Err(e) => {
                        panic!("Async generation failed: {e}");
                    }
                }
            }
            Err(e) => {
                println!("No GPU available for async test: {e}");
            }
        }
    }

    // LoadBalancer tests

    /// Run `batches` batches of `batch` words on modelled devices, each taking
    /// `fixed + per_word * words` seconds, plus `stall` for worker 0 in the first
    /// one, and return the share of worker 0 that results
    fn run_model(
        balancer: &mut LoadBalancer,
        per_word: [f64; 2],
        batch: u64,
        batches: usize,
        stall: f64,
    ) -> f64 {
        for round in 0..batches {
            let share = balancer.shares().map_or(0.5, |s| s[0]);
            let first = (batch as f64 * share).round() as u64;
            let samples: Vec<(Duration, u64)> = [first, batch - first]
                .iter()
                .enumerate()
                .map(|(i, &words)| {
                    let extra = if i == 0 && round == 0 { stall } else { 0.0 };
                    let seconds = 250e-6 + per_word[i] * words as f64 + extra;
                    (Duration::from_secs_f64(seconds), words)
                })
                .collect();
            balancer.record_batch(&samples);
        }
        balancer.shares().map_or(0.5, |s| s[0])
    }

    fn assert_share(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: share {actual} is not within {tolerance} of {expected}"
        );
    }

    /// Batches of one size, the usual way to drive a `MultiGpuContext`
    #[test]
    fn balancer_converges_for_batches_of_one_size() {
        for batch in [2_100_000, 3_000_000, 10_000_000, 100_000_000] {
            let per_word = [1e-9, 2e-9];
            let mut balancer = LoadBalancer::new(2);
            run_model(&mut balancer, per_word, batch, 200, 0.0);
            // Equal finishing times, the fixed cost included on both sides
            let share = run_model(&mut balancer, per_word, batch, 1, 0.0);
            assert_share(share, 2.0 / 3.0, 0.01, &format!("batch {batch}"));
        }
    }

    #[test]
    fn balancer_follows_a_change_of_speed() {
        let mut balancer = LoadBalancer::new(2);
        run_model(&mut balancer, [1e-9, 2e-9], 10_000_000, 100, 0.0);
        let share = run_model(&mut balancer, [2e-9, 1e-9], 10_000_000, 100, 0.0);
        assert_share(share, 1.0 / 3.0, 0.01, "after the change");
    }

    /// A slow first work item or a stall moves the split by a few points only,
    /// and the following batches take it back
    #[test]
    fn balancer_recovers_from_a_stall() {
        let per_word = [2e-9, 2e-9];
        let mut balancer = LoadBalancer::new(2);
        let share = run_model(&mut balancer, per_word, 10_000_000, 1, 0.2);
        assert_share(share, 0.5, 0.06, "right after the stall");
        let share = run_model(&mut balancer, per_word, 10_000_000, 100, 0.0);
        assert_share(share, 0.5, 0.005, "later");
    }

    /// One very slow worker must not keep the others from being balanced
    /// against each other
    #[test]
    fn balancer_balances_the_others_next_to_a_very_slow_worker() {
        let per_word = [1e-9, 2e-9, 2e-9];
        let batch = 30_000_000u64;
        for stuck in [0.05, 1.0, 100.0] {
            let mut balancer = LoadBalancer::new(3);
            for _ in 0..200 {
                let shares = balancer
                    .shares()
                    .map_or(vec![1.0 / 3.0; 3], <[f64]>::to_vec);
                let samples: Vec<(Duration, u64)> = shares
                    .iter()
                    .enumerate()
                    .map(|(i, share)| {
                        let words = (batch as f64 * share).round() as u64;
                        let fixed = if i == 2 { stuck } else { 250e-6 };
                        let seconds = fixed + per_word[i] * words as f64;
                        (Duration::from_secs_f64(seconds), words)
                    })
                    .collect();
                balancer.record_batch(&samples);
            }
            let shares = balancer.shares().expect("adjusted");
            let part = shares[0] / (shares[0] + shares[1]);
            assert_share(part, 2.0 / 3.0, 0.01, &format!("stuck for {stuck} s"));
        }
    }

    /// A long slowdown of one worker must not leave it without work for good
    #[test]
    fn balancer_gives_a_slowed_worker_its_share_back() {
        let mut balancer = LoadBalancer::new(2);
        for _ in 0..500 {
            let samples = [
                (Duration::from_millis(1), 1_000_000),
                (Duration::from_millis(50), 1_000_000),
            ];
            balancer.record_batch(&samples);
        }
        let slowed = balancer.shares().expect("adjusted")[1];
        let words = MultiGpuContext::adaptive_partition(&[1.0 - slowed, slowed], 0, 2_000_000)[1];
        assert!(words.count > 0, "share {slowed}");

        let share = run_model(&mut balancer, [1e-9, 1e-9], 2_100_000, 200, 0.0);
        assert_share(share, 0.5, 0.01, "after the slowdown");
    }

    #[test]
    fn balancer_ignores_small_batches_and_idle_workers() {
        let mut balancer = LoadBalancer::new(2);
        let slow = Duration::from_millis(8);
        let fast = Duration::from_micros(250);
        balancer.record_batch(&[(slow, 2), (fast, 1)]);
        balancer.record_batch(&[(slow, 999_999), (fast, 1_000_000)]);
        balancer.record_batch(&[(slow, 2_000_000), (fast, 0)]);
        balancer.record_batch(&[(Duration::ZERO, 1_000_000), (fast, 1_000_000)]);
        assert_eq!(balancer.shares(), None);

        balancer.record_batch(&[(slow, 1_000_000), (fast, 1_000_000)]);
        let shares = balancer.shares().expect("adjusted");
        assert!(shares[0] < 0.5, "{shares:?}");
        assert!(
            (shares.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "{shares:?}"
        );
    }

    fn counts(partitions: &[KeyspacePartition]) -> Vec<u64> {
        partitions.iter().map(|p| p.count).collect()
    }

    #[test]
    fn adaptive_partition_follows_the_shares() {
        let partitions = MultiGpuContext::adaptive_partition(&[0.625, 0.375], 0, 800_000_000);
        assert_eq!(counts(&partitions), [500_000_000, 300_000_000]);
        assert_eq!(partitions[1].start_idx, 500_000_000);
    }

    /// Rounded shares of 1.5, 1.5, 0.5 and 0.5 words add up to more than 4
    #[test]
    fn adaptive_partition_counts_add_up_to_the_batch() {
        let shares = [0.375, 0.375, 0.125, 0.125];
        let partitions = MultiGpuContext::adaptive_partition(&shares, 0, 4);
        assert_eq!(counts(&partitions), [2, 2, 0, 0]);
    }

    #[test]
    fn adaptive_partition_never_exceeds_the_batch() {
        let third = 1.0 / 3.0;
        let cases: [&[f64]; 3] = [
            &[0.375, 0.375, 0.125, 0.125],
            &[third, third, third],
            &[0.625, 0.375],
        ];
        for shares in cases {
            for start_idx in [0, 1_000] {
                for total_work in 0..=64 {
                    let partitions =
                        MultiGpuContext::adaptive_partition(shares, start_idx, total_work);
                    let case = format!("{shares:?}, {total_work} words from {start_idx}");
                    assert_eq!(partitions.len(), shares.len(), "{case}");
                    let total: u64 = counts(&partitions).iter().sum();
                    assert_eq!(total, total_work, "{case}");
                    let mut next = start_idx;
                    for partition in &partitions {
                        assert_eq!(partition.start_idx, next, "{case}");
                        next = partition.end_idx();
                    }
                    assert_eq!(next, start_idx + total_work, "{case}");
                }
            }
        }
    }

    /// The fixed cost of small work items must not make the worker that had the
    /// bigger partition look faster and keep it ahead
    #[test]
    fn two_workers_keep_the_static_split_after_small_batches() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let mut charsets = HashMap::new();
        charsets.insert(1, b"abcdefghij".to_vec());
        let mask = vec![1; 6];

        for async_mode in [false, true] {
            let ctx = if async_mode {
                MultiGpuContext::with_devices_async(&[0, 0])
            } else {
                MultiGpuContext::with_devices(&[0, 0])
            };
            let mut ctx = ctx.expect("create");
            let case = format!("async_mode {async_mode}");

            // Static split 2:1 each time
            for _ in 0..3 {
                ctx.generate_batch(&charsets, &mask, 0, 3, 0).expect(&case);
            }

            let counts: Vec<u64> = ctx
                .partition(0, 1_000_000)
                .iter()
                .map(|p| p.count)
                .collect();
            assert_eq!(counts, [500_000, 500_000], "{case}");
        }
    }

    /// A batch of 1 word on 2 workers leaves the second one an empty partition
    #[test]
    fn two_workers_ignore_batches_with_an_empty_partition() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let mut charsets = HashMap::new();
        charsets.insert(1, b"ab".to_vec());

        for async_mode in [false, true] {
            let ctx = if async_mode {
                MultiGpuContext::with_devices_async(&[0, 0])
            } else {
                MultiGpuContext::with_devices(&[0, 0])
            };
            let mut ctx = ctx.expect("create");
            let case = format!("async_mode {async_mode}");

            for _ in 0..3 {
                let output = ctx
                    .generate_batch(&charsets, &[1, 1], 0, 1, 0)
                    .expect(&case);
                assert_eq!(output, b"aa\n", "{case}");
            }

            assert_eq!(ctx.balancer.shares(), None, "{case}");
            let counts: Vec<u64> = ctx.partition(0, 100).iter().map(|p| p.count).collect();
            assert_eq!(counts, [50, 50], "{case}");
        }
    }

    /// Generated batches reach the balancer, and `partition` follows its shares
    #[test]
    fn two_workers_balance_generated_batches() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let mut charsets = HashMap::new();
        charsets.insert(1, b"abcdefghij".to_vec());
        let mask = vec![1; 7];

        for async_mode in [false, true] {
            let ctx = if async_mode {
                MultiGpuContext::with_devices_async(&[0, 0])
            } else {
                MultiGpuContext::with_devices(&[0, 0])
            };
            let mut ctx = ctx.expect("create");
            let case = format!("async_mode {async_mode}");

            ctx.generate_batch_with(&charsets, &mask, 0, 2_000_000, 0, |data| data.len())
                .expect(&case);
            assert!(ctx.balancer.shares().is_some(), "{case}");

            // From even shares, whatever the timing of that batch was: a clearly
            // slower first worker, so that the shares are not even
            ctx.balancer = LoadBalancer::new(2);
            ctx.balancer.record_batch(&[
                (Duration::from_secs(1), 1_000_000),
                (Duration::from_millis(1), 1_000_000),
            ]);
            let shares = ctx.balancer.shares().expect(&case).to_vec();
            assert_eq!(
                ctx.partition(0, 1_000_000),
                MultiGpuContext::adaptive_partition(&shares, 0, 1_000_000),
                "{case}"
            );
            assert_ne!(ctx.partition(0, 1_000_000)[0].count, 500_000, "{case}");
        }
    }

    #[test]
    fn single_worker_batch_of_zero_words_is_empty() {
        let mut charsets = HashMap::new();
        charsets.insert(1, b"ab".to_vec());
        let mask = vec![1, 1];
        for async_mode in [false, true] {
            let ctx = if async_mode {
                MultiGpuContext::with_devices_async(&[0])
            } else {
                MultiGpuContext::with_devices(&[0])
            };
            let mut ctx = match ctx {
                Ok(ctx) => ctx,
                Err(e) => {
                    println!("No GPU available for empty batch test: {e}");
                    return;
                }
            };
            let case = format!("async_mode {async_mode}");

            let mut called = false;
            let len = ctx
                .generate_batch_with(&charsets, &mask, 0, 0, 0, |data| {
                    called = true;
                    data.len()
                })
                .expect(&case);
            assert_eq!(len, 0, "{case}");
            assert!(called, "{case}");

            let output = ctx.generate_batch(&charsets, &mask, 0, 0, 0).expect(&case);
            assert!(output.is_empty(), "{case}");

            // The context is still usable: 4 words of 2 characters and a newline
            let output = ctx.generate_batch(&charsets, &mask, 0, 4, 0).expect(&case);
            assert_eq!(output.len(), 12, "{case}");
        }
    }

    /// The 64-bit index wraps beyond 2^64, as on a single device
    #[test]
    fn partitions_wrap_past_the_end_of_u64() {
        assert_eq!(KeyspacePartition::new(u64::MAX - 1, 5).end_idx(), 3);

        let partitions = MultiGpuContext::adaptive_partition(&[0.5, 0.5], u64::MAX - 1, 8);
        assert_eq!(partitions[0].start_idx, u64::MAX - 1);
        assert_eq!(partitions[1].start_idx, 2);
    }

    #[test]
    fn a_range_past_the_end_of_u64_matches_a_single_device() {
        if cuda_device_count_or_skip().is_none() {
            return;
        }
        let charsets = HashMap::from([(1, b"abc".to_vec())]);
        let mask = [1, 1];
        let (start, count) = (u64::MAX - 5, 100);

        let mut single = GpuContext::new().expect("create");
        let expected = single
            .generate_batch(&charsets, &mask, start, count, 0)
            .expect("single device");
        drop(single);

        let mut ctx = MultiGpuContext::with_devices(&[0, 0]).expect("create");
        let partitions = ctx.partition(start, count);
        assert_eq!(partitions[1].start_idx, 44);
        let output = ctx
            .generate_batch(&charsets, &mask, start, count, 0)
            .expect("two workers");
        assert_eq!(output, expected);
    }
}
