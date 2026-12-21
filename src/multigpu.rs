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

/// Weight every earlier sample keeps when a new one is recorded
///
/// 0.8 is the weight the former moving average (`alpha = 0.2`) gave its old
/// estimate, so a device whose speed changes is followed at the same pace.
const SAMPLE_DECAY: f64 = 0.8;

/// Smallest coefficient of variation of the sampled word counts for which the
/// fit is used
///
/// Two equally weighted sizes `a` and `2a` give 1/3. Below it the samples are
/// of (nearly) one size, the fixed cost per work item cannot be told from the
/// time per word, and the fit is not used.
const MIN_SIZE_SPREAD: f64 = 0.25;

/// Smallest share of the mean duration that the time per word must explain
/// (`k * mean_x / mean_y`)
///
/// Durations of small partitions hardly depend on the size: they are the fixed
/// cost plus timing jitter, and the slope through them can come out positive and
/// large. Such a slope must not decide the split, so a time per word counts only
/// when the words of a partition cost more than the fixed cost, that is at least
/// half of the duration.
const MIN_PER_WORD_SHARE: f64 = 0.5;

/// Smallest number of words of the latest work item from which its time per
/// word is used without a fitted fixed cost
///
/// A long duration alone does not make a work item a measure of the device: a
/// work item of a few words can take milliseconds when the GPU is shared or the
/// host stalls.
const MIN_UNFITTED_WORDS: u64 = 1_000_000;

/// Smallest duration in seconds of the latest two work items from which the time
/// per word of the latest, `duration / words`, is used without a fitted fixed
/// cost
///
/// Without samples of different sizes the fixed cost cannot be fitted. A work
/// item of at least 5 ms is long enough that a fixed cost of a fraction of a
/// millisecond biases that time per word by a few percent only. Shorter work
/// items stay at the static split until the sizes differ. Only the latest work
/// items count, not the mean: the first one on a device is far slower than the
/// rest (module loading), and a single stall of a short work item is not a
/// measure of the device either.
const MIN_UNFITTED_DURATION: f64 = 5e-3;

/// Performance statistics for a single GPU
///
/// Tracks the duration of work items to enable adaptive load balancing
/// across heterogeneous GPU configurations.
///
/// A work item takes a fixed cost `c` (device allocation, device-to-host copy,
/// synchronisation) plus a time `k` per word: `duration ~ c + k * words`. A
/// plain average of `words / duration` would grow with the partition size,
/// because the fixed cost dominates small partitions, so the model is fitted by
/// weighted least squares over the samples, each earlier sample weighted by
/// [`SAMPLE_DECAY`] less with every new one. The throughput is `1 / k`.
///
/// The fit needs samples of clearly different sizes, which a loop with a fixed
/// batch size does not give, and a split that has converged gives every worker
/// the same size again. So the fixed cost of the last usable fit is kept and
/// only `k` follows the recent samples, and a worker that never had such a fit
/// uses the time per word of its latest work item if that is long enough (see
/// [`MIN_UNFITTED_DURATION`]).
#[derive(Debug, Clone)]
struct GpuStats {
    /// Last completion time for a work item
    last_completion_time: Duration,
    /// Words of that work item
    last_words: u64,
    /// Completion time of the work item before it, in seconds
    previous_seconds: f64,
    /// Decayed sum of the sample weights
    weight: f64,
    /// Decayed sum of the word counts `x`
    sum_x: f64,
    /// Decayed sum of the durations `y` in seconds
    sum_y: f64,
    /// Decayed sum of `x * x`
    sum_xx: f64,
    /// Decayed sum of `x * y`
    sum_xy: f64,
    /// Number of samples collected
    sample_count: usize,
    /// Fixed cost `c` in seconds of the last fit over samples of different sizes
    fixed_cost: Option<f64>,
}

impl GpuStats {
    /// Create new stats tracker with no history
    fn new() -> Self {
        Self {
            last_completion_time: Duration::ZERO,
            last_words: 0,
            previous_seconds: 0.0,
            weight: 0.0,
            sum_x: 0.0,
            sum_y: 0.0,
            sum_xx: 0.0,
            sum_xy: 0.0,
            sample_count: 0,
            fixed_cost: None,
        }
    }

    /// Record a completion event and update the fit
    ///
    /// # Arguments
    /// * `duration` - Time taken to complete the work
    /// * `words` - Number of words generated
    ///
    /// Every earlier sample is weighted by [`SAMPLE_DECAY`] before the new one
    /// is added, so the fit stays responsive to performance changes.
    ///
    /// A sample with 0 words or zero duration (an empty partition) carries no
    /// information and is ignored.
    fn record_completion(&mut self, duration: Duration, words: u64) {
        if words == 0 || duration.is_zero() {
            return;
        }

        self.previous_seconds = self.last_completion_time.as_secs_f64();
        self.last_completion_time = duration;
        self.last_words = words;

        let x = words as f64;
        let y = duration.as_secs_f64();
        self.weight = SAMPLE_DECAY * self.weight + 1.0;
        self.sum_x = SAMPLE_DECAY * self.sum_x + x;
        self.sum_y = SAMPLE_DECAY * self.sum_y + y;
        self.sum_xx = SAMPLE_DECAY * self.sum_xx + x * x;
        self.sum_xy = SAMPLE_DECAY * self.sum_xy + x * y;

        self.sample_count += 1;

        if let Some((c, _)) = self.fit_over_sizes() {
            self.fixed_cost = Some(c.max(0.0));
        }
    }

    /// Fitted `(c, k)` over the samples: fixed cost per work item in seconds and
    /// time per word in seconds
    ///
    /// `None` when there is no usable fit: fewer than 2 samples, or none of
    /// - the fit over samples of different sizes ([`Self::fit_over_sizes`]), and
    ///   when the sizes differ clearly but that fit is not usable, there is none,
    /// - the kept fixed cost of an earlier such fit with the recent mean
    ///   duration, when the time per word that is left explains at least
    ///   [`MIN_PER_WORD_SHARE`] of it,
    /// - for a worker without such a fit, the time per word of the latest work
    ///   item with a fixed cost of 0, when it and the one before took at least
    ///   [`MIN_UNFITTED_DURATION`] and it had at least [`MIN_UNFITTED_WORDS`].
    ///
    /// The time per word must also be finite, positive and have a finite inverse.
    fn fit(&self) -> Option<(f64, f64)> {
        if self.sample_count < 2 {
            return None;
        }
        if let Some(fit) = self.fit_over_sizes() {
            return Some(fit);
        }
        if self.sizes_differ() {
            // The samples say the time per word is not usable, so a mean is not either
            return None;
        }
        let mean_x = self.sum_x / self.weight;
        let mean_y = self.sum_y / self.weight;
        let (c, k) = match self.fixed_cost {
            Some(c) => {
                let k = (mean_y - c) / mean_x;
                // A NaN fails the comparison and so ends in `None`
                if !(k * mean_x >= MIN_PER_WORD_SHARE * mean_y) {
                    return None;
                }
                (c, k)
            }
            None => {
                let seconds = self.last_completion_time.as_secs_f64();
                if seconds.min(self.previous_seconds) < MIN_UNFITTED_DURATION
                    || self.last_words < MIN_UNFITTED_WORDS
                {
                    return None;
                }
                (0.0, seconds / self.last_words as f64)
            }
        };
        (k.is_finite() && k > 0.0 && (1.0 / k).is_finite()).then_some((c, k))
    }

    /// Whether the sampled word counts differ clearly (see [`MIN_SIZE_SPREAD`])
    fn sizes_differ(&self) -> bool {
        let mean_x = self.sum_x / self.weight;
        let var_x = self.sum_xx / self.weight - mean_x * mean_x;
        // A NaN fails the comparison
        var_x >= (MIN_SIZE_SPREAD * mean_x).powi(2)
    }

    /// Least-squares `(c, k)` over the samples, when their sizes differ clearly
    /// (see [`MIN_SIZE_SPREAD`]) and the slope is usable: finite, with a finite
    /// inverse, and the time per word explains at least [`MIN_PER_WORD_SHARE`]
    /// of the mean duration
    fn fit_over_sizes(&self) -> Option<(f64, f64)> {
        if self.sample_count < 2 {
            return None;
        }
        let mean_x = self.sum_x / self.weight;
        let mean_y = self.sum_y / self.weight;
        let var_x = self.sum_xx / self.weight - mean_x * mean_x;
        let cov = self.sum_xy / self.weight - mean_x * mean_y;

        if !self.sizes_differ() {
            return None;
        }
        let k = cov / var_x;
        if !(k.is_finite() && (1.0 / k).is_finite() && k * mean_x >= MIN_PER_WORD_SHARE * mean_y) {
            return None;
        }
        let c = mean_y - k * mean_x;
        Some((c, k))
    }

    /// Get current throughput estimate in words per second without the fixed
    /// cost per work item, or 0.0 when there is no usable fit
    fn throughput(&self) -> f64 {
        self.fit().map_or(0.0, |(_, k)| 1.0 / k)
    }

    /// Check if we have enough samples for reliable estimates
    fn has_reliable_estimate(&self) -> bool {
        self.sample_count >= 3 && self.fit().is_some() // Need at least 3 samples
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
    pub fn end_idx(&self) -> u64 {
        self.start_idx + self.count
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
    /// Performance statistics per GPU for adaptive load balancing
    gpu_stats: Vec<GpuStats>,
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

        // Initialize GPU stats (one per device)
        let gpu_stats: Vec<GpuStats> = (0..num_devices).map(|_| GpuStats::new()).collect();

        Ok(Self {
            workers,
            num_devices,
            async_mode,
            worker_threads,
            pinned_buffers,
            max_buffer_size,
            gpu_stats,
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
        // Check if we have reliable throughput estimates for adaptive partitioning
        let all_reliable = self.gpu_stats.iter().all(|s| s.has_reliable_estimate());

        if all_reliable && self.num_devices > 1 {
            // Use adaptive partitioning based on measured throughput
            self.adaptive_partition(start_idx, count)
        } else {
            // Fall back to static partitioning
            let partitions = partition_keyspace(count, self.num_devices);

            // Adjust partitions to account for global start_idx offset
            partitions
                .into_iter()
                .map(|p| KeyspacePartition::new(start_idx + p.start_idx, p.count))
                .collect()
        }
    }

    /// Adaptive keyspace partitioning based on measured GPU throughput
    ///
    /// Distributes work proportionally to each GPU's observed performance,
    /// allowing heterogeneous GPU setups to achieve better load balancing.
    ///
    /// # Arguments
    /// * `start_idx` - Starting index in global keyspace
    /// * `total_work` - Total number of words to generate
    ///
    /// # Returns
    /// Vector of partitions sized according to GPU throughput estimates (the
    /// fitted words per second without the fixed cost per work item)
    ///
    /// # Example
    /// Given 2 GPUs with throughputs 500M/s and 300M/s:
    /// - GPU 0 gets 62.5% of work (500 / (500 + 300))
    /// - GPU 1 gets 37.5% of work (300 / (500 + 300))
    fn adaptive_partition(&self, start_idx: u64, total_work: u64) -> Vec<KeyspacePartition> {
        // Calculate total throughput across all GPUs
        let total_throughput: f64 = self.gpu_stats.iter().map(|s| s.throughput()).sum();

        if !(total_throughput.is_finite() && total_throughput > 0.0) {
            // Fallback to static partitioning if there is no usable throughput data
            return partition_keyspace(total_work, self.num_devices)
                .into_iter()
                .map(|p| KeyspacePartition::new(start_idx + p.start_idx, p.count))
                .collect();
        }

        let mut partitions = Vec::with_capacity(self.num_devices);
        let mut allocated = 0u64;
        let mut current_start = start_idx;

        for (gpu_id, stats) in self.gpu_stats.iter().enumerate() {
            let throughput_fraction = stats.throughput() / total_throughput;

            // Calculate work for this GPU (proportional to throughput)
            let count = if gpu_id == self.num_devices - 1 {
                // Last GPU gets the remainder, so the counts add up to `total_work`
                total_work - allocated
            } else {
                // Rounding up must not hand out more than is still unallocated
                let count = (total_work as f64 * throughput_fraction).round() as u64;
                let count = count.min(total_work - allocated);
                allocated += count;
                count
            };

            partitions.push(KeyspacePartition::new(current_start, count));
            current_start += count;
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

        // Record performance stats for adaptive load balancing
        for &(size, duration, worker_id) in &results {
            let words = size / bytes_per_word(mask.len(), output_format);
            self.gpu_stats[worker_id].record_completion(duration, words as u64);
        }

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

        // Record performance stats for adaptive load balancing
        for &(size, duration, worker_id) in &results {
            let words = size / bytes_per_word(mask.len(), output_format);
            self.gpu_stats[worker_id].record_completion(duration, words as u64);
        }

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

    // GpuStats tests

    /// Record an exact sample of the model `duration = fixed + per_word * words`
    fn record_model(stats: &mut GpuStats, fixed: f64, per_word: f64, words: u64) {
        let seconds = fixed + per_word * words as f64;
        stats.record_completion(Duration::from_secs_f64(seconds), words);
    }

    /// Record samples of two sizes for a device of `words_per_second` without a
    /// fixed cost: `rate` words in 1 s and `2 * rate` words in 2 s
    fn record_rate(stats: &mut GpuStats, words_per_second: u64) {
        for words in [words_per_second, 2 * words_per_second, words_per_second] {
            stats.record_completion(
                Duration::from_secs_f64(words as f64 / words_per_second as f64),
                words,
            );
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs(),
            "{what}: {actual} is not within {tolerance} of {expected}"
        );
    }

    #[test]
    fn test_gpu_stats_new() {
        let stats = GpuStats::new();
        assert_eq!(stats.throughput(), 0.0);
        assert_eq!(stats.sample_count, 0);
        assert!(!stats.has_reliable_estimate());
    }

    #[test]
    fn test_gpu_stats_single_sample() {
        let mut stats = GpuStats::new();

        stats.record_completion(Duration::from_secs(1), 1_000_000);

        // One sample cannot separate the fixed cost from the time per word
        assert_eq!(stats.throughput(), 0.0);
        assert_eq!(stats.sample_count, 1);
        assert!(!stats.has_reliable_estimate());
    }

    #[test]
    fn test_gpu_stats_multiple_samples() {
        let mut stats = GpuStats::new();

        // 1M words/s without a fixed cost, three sizes
        record_model(&mut stats, 0.0, 1e-6, 1_000_000);
        record_model(&mut stats, 0.0, 1e-6, 2_000_000);
        record_model(&mut stats, 0.0, 1e-6, 500_000);

        assert_eq!(stats.sample_count, 3);
        assert!(stats.has_reliable_estimate());
        assert_close(stats.throughput(), 1_000_000.0, 1e-6, "throughput");
    }

    #[test]
    fn gpu_stats_fit_recovers_fixed_cost_and_time_per_word() {
        let mut stats = GpuStats::new();
        let (fixed, per_word) = (200e-6, 2e-9);
        for words in [1_000, 1_000_000, 10_000_000] {
            record_model(&mut stats, fixed, per_word, words);
        }

        let (c, k) = stats.fit().expect("fit");
        assert_close(c, fixed, 1e-6, "fixed cost");
        assert_close(k, per_word, 1e-6, "time per word");
        assert_close(stats.throughput(), 1.0 / per_word, 1e-6, "throughput");
        assert!(stats.has_reliable_estimate());
    }

    #[test]
    fn gpu_stats_rejects_a_non_positive_time_per_word() {
        // Durations that fall while the size grows
        let mut falling = GpuStats::new();
        for (millis, words) in [(30, 1_000), (20, 10_000), (10, 100_000)] {
            falling.record_completion(Duration::from_millis(millis), words);
        }
        // Durations that stay equal while the size grows
        let mut equal = GpuStats::new();
        for words in [1_000, 10_000, 100_000] {
            equal.record_completion(Duration::from_millis(10), words);
        }

        for (case, stats) in [("falling", falling), ("equal", equal)] {
            assert_eq!(stats.sample_count, 3, "{case}");
            assert!(stats.fit().is_none(), "{case}");
            assert_eq!(stats.throughput(), 0.0, "{case}");
            assert!(!stats.has_reliable_estimate(), "{case}");
        }
    }

    /// Small partitions of one size are dominated by the fixed cost: the
    /// throughput they would give differs with the size
    #[test]
    fn gpu_stats_small_samples_of_one_size_stay_unreliable() {
        let (fixed, per_word) = (250e-6, 1e-9);
        let mut big = GpuStats::new();
        let mut small = GpuStats::new();
        for _ in 0..3 {
            record_model(&mut big, fixed, per_word, 2);
            record_model(&mut small, fixed, per_word, 1);
        }
        assert!(!big.has_reliable_estimate());
        assert!(!small.has_reliable_estimate());

        // One large sample gives both a size spread, and the same speed
        record_model(&mut big, fixed, per_word, 2_000_000);
        record_model(&mut small, fixed, per_word, 2_000_000);
        assert!(big.has_reliable_estimate());
        assert!(small.has_reliable_estimate());
        assert_close(
            big.throughput(),
            small.throughput(),
            0.01,
            "throughput of both workers",
        );
        assert_close(big.throughput(), 1e9, 0.01, "throughput");
    }

    #[test]
    fn gpu_stats_follows_a_change_of_speed() {
        let mut stats = GpuStats::new();
        for words in [1_000_000, 2_000_000, 1_000_000, 2_000_000] {
            record_model(&mut stats, 1e-4, 1e-6, words);
        }
        assert_close(stats.throughput(), 1e6, 1e-6, "before");

        // The device becomes twice as slow
        for words in [1_000_000, 2_000_000, 1_000_000, 2_000_000, 1_000_000] {
            record_model(&mut stats, 1e-4, 2e-6, words);
        }
        let throughput = stats.throughput();
        assert!(
            throughput < 700_000.0 && throughput > 500_000.0,
            "{throughput}"
        );
    }

    /// A split that has converged gives every batch the same size again; the fit
    /// must not get lost, and must follow the speed
    #[test]
    fn gpu_stats_keeps_the_fit_for_batches_of_one_size() {
        let (fixed, per_word) = (250e-6, 2e-9);
        let mut stats = GpuStats::new();
        for words in [1_000_000, 3_000_000, 5_000_000] {
            record_model(&mut stats, fixed, per_word, words);
        }
        assert!(stats.has_reliable_estimate());

        for batch in 0..40 {
            record_model(&mut stats, fixed, per_word, 4_000_000);
            assert!(stats.has_reliable_estimate(), "batch {batch}");
            assert_close(stats.throughput(), 1.0 / per_word, 0.01, "throughput");
        }

        // The device becomes twice as slow, still with one size
        for _ in 0..40 {
            record_model(&mut stats, fixed, 2.0 * per_word, 4_000_000);
        }
        assert_close(
            stats.throughput(),
            0.5 / per_word,
            0.01,
            "slower throughput",
        );
    }

    /// Long work items of one size need no spread: the fixed cost is a small part
    #[test]
    fn gpu_stats_uses_long_work_items_of_one_size() {
        let (fixed, per_word) = (250e-6, 2e-9);
        let mut stats = GpuStats::new();
        for _ in 0..3 {
            record_model(&mut stats, fixed, per_word, 5_000_000);
        }
        assert!(stats.has_reliable_estimate());
        assert_close(stats.throughput(), 1.0 / per_word, 0.05, "throughput");

        // Work items of a few hundred microseconds are mostly the fixed cost
        let mut short = GpuStats::new();
        for _ in 0..3 {
            record_model(&mut short, fixed, per_word, 100_000);
        }
        assert!(!short.has_reliable_estimate());

        // A stall of a work item of a few words is no measure either
        let mut stalled = GpuStats::new();
        for _ in 0..3 {
            stalled.record_completion(Duration::from_millis(8), 2);
        }
        assert!(!stalled.has_reliable_estimate());
    }

    /// Durations of small partitions are the fixed cost plus jitter, whatever
    /// the sizes: the slope through them must not become a throughput
    #[test]
    fn gpu_stats_ignores_jitter_of_small_partitions() {
        let sizes = [1u64, 3, 25, 7, 50, 12, 2, 40];
        for seed in 0..200u64 {
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut stats = GpuStats::new();
            for sample in 0..30 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let jitter = ((state >> 33) as f64 / (1u64 << 31) as f64) * 0.6 - 0.3;
                let words = sizes[sample % sizes.len()];
                stats.record_completion(Duration::from_secs_f64(250e-6 * (1.0 + jitter)), words);
                assert!(
                    !stats.has_reliable_estimate(),
                    "seed {seed}, sample {sample}"
                );
            }
        }
    }

    #[test]
    fn gpu_stats_ignores_samples_without_words_or_time() {
        let mut stats = GpuStats::new();
        record_rate(&mut stats, 1_000_000);
        let fit = stats.fit().expect("fit");

        stats.record_completion(Duration::ZERO, 0);
        stats.record_completion(Duration::from_secs(1), 0);
        stats.record_completion(Duration::ZERO, 5);

        assert_eq!(stats.fit(), Some(fit));
        assert_eq!(stats.sample_count, 3);
        assert_eq!(stats.last_completion_time, Duration::from_secs(1));
    }

    #[test]
    fn test_adaptive_partition_heterogeneous() {
        // Create a mock multi-GPU context with 2 GPUs
        // We'll manually construct gpu_stats to simulate heterogeneous GPUs
        match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => {
                let mut ctx = ctx;
                // Simulate 2-GPU setup by manually adding stats
                // GPU 0: 500M words/s
                // GPU 1: 300M words/s
                ctx.gpu_stats = vec![GpuStats::new(), GpuStats::new()];
                ctx.num_devices = 2;

                // Record samples to establish throughput
                record_rate(&mut ctx.gpu_stats[0], 500_000_000);
                record_rate(&mut ctx.gpu_stats[1], 300_000_000);

                // Test adaptive partitioning with 800M words
                let partitions = ctx.adaptive_partition(0, 800_000_000);

                assert_eq!(partitions.len(), 2);

                // GPU 0 should get ~62.5% (500 / 800 = 0.625)
                // GPU 1 should get ~37.5% (300 / 800 = 0.375)
                let gpu0_expected = 500_000_000; // 62.5% of 800M
                let gpu1_expected = 300_000_000; // 37.5% of 800M

                // Allow 1% tolerance for rounding
                let tolerance = 8_000_000; // 1% of 800M
                assert!(
                    (partitions[0].count as i64 - gpu0_expected as i64).abs() < tolerance as i64,
                    "GPU 0 got {} words, expected {} ± {}",
                    partitions[0].count,
                    gpu0_expected,
                    tolerance
                );
                assert!(
                    (partitions[1].count as i64 - gpu1_expected as i64).abs() < tolerance as i64,
                    "GPU 1 got {} words, expected {} ± {}",
                    partitions[1].count,
                    gpu1_expected,
                    tolerance
                );

                // Verify total coverage
                let total: u64 = partitions.iter().map(|p| p.count).sum();
                assert_eq!(total, 800_000_000);

                // Verify no gaps
                assert_eq!(partitions[0].start_idx, 0);
                assert_eq!(partitions[1].start_idx, partitions[0].count);
            }
            Err(e) => {
                println!("No GPU available for adaptive partition test: {e}");
            }
        }
    }

    #[test]
    fn test_adaptive_partition_balanced() {
        // Test with balanced GPUs (same throughput)
        match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => {
                let mut ctx = ctx;
                // Simulate 3-GPU setup with equal throughput
                ctx.gpu_stats = vec![GpuStats::new(), GpuStats::new(), GpuStats::new()];
                ctx.num_devices = 3;

                // All GPUs: 400M words/s
                for stats in ctx.gpu_stats.iter_mut().take(3) {
                    record_rate(stats, 400_000_000);
                }

                // Test with 1.2B words
                let partitions = ctx.adaptive_partition(0, 1_200_000_000);

                assert_eq!(partitions.len(), 3);

                // Each GPU should get ~400M words (1/3 of total)
                for (i, partition) in partitions.iter().enumerate() {
                    let tolerance = 12_000_000; // 1% tolerance
                    assert!(
                        (partition.count as i64 - 400_000_000i64).abs() < tolerance as i64,
                        "GPU {} got {} words, expected 400M ± {}",
                        i,
                        partition.count,
                        tolerance
                    );
                }

                // Verify total
                let total: u64 = partitions.iter().map(|p| p.count).sum();
                assert_eq!(total, 1_200_000_000);
            }
            Err(e) => {
                println!("No GPU available for balanced partition test: {e}");
            }
        }
    }

    #[test]
    fn test_partition_fallback_before_reliable() {
        // Test that partition() falls back to static partitioning
        // when throughput estimates aren't reliable yet
        match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => {
                let mut ctx = ctx;
                // Simulate 2-GPU setup but without enough samples
                ctx.gpu_stats = vec![GpuStats::new(), GpuStats::new()];
                ctx.num_devices = 2;

                // Only 1 sample (need 3 for reliable estimate)
                ctx.gpu_stats[0].record_completion(Duration::from_secs(1), 500_000_000);
                ctx.gpu_stats[1].record_completion(Duration::from_secs(1), 300_000_000);

                // partition() should use static partitioning (50/50 split)
                let partitions = ctx.partition(0, 1_000_000);

                assert_eq!(partitions.len(), 2);

                // Should be evenly split (static partitioning)
                assert_eq!(partitions[0].count, 500_000);
                assert_eq!(partitions[1].count, 500_000);
            }
            Err(e) => {
                println!("No GPU available for fallback test: {e}");
            }
        }
    }

    /// Context on one device with mocked, reliable per-worker throughputs, or
    /// `None` when no device is available. Only usable for partitioning: it
    /// claims more workers than it has.
    fn mocked_stats_context(words_per_second: &[u64]) -> Option<MultiGpuContext> {
        let mut ctx = match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => ctx,
            Err(e) => {
                println!("No GPU available for adaptive partition test: {e}");
                return None;
            }
        };
        ctx.num_devices = words_per_second.len();
        ctx.gpu_stats = words_per_second
            .iter()
            .map(|&words| {
                let mut stats = GpuStats::new();
                record_rate(&mut stats, words);
                stats
            })
            .collect();
        Some(ctx)
    }

    /// Rounded shares of 1.5, 1.5, 0.5 and 0.5 words add up to more than 4
    #[test]
    fn adaptive_partition_counts_add_up_to_the_batch() {
        let Some(ctx) = mocked_stats_context(&[3_000_000, 3_000_000, 1_000_000, 1_000_000]) else {
            return;
        };
        let partitions = ctx.adaptive_partition(0, 4);
        let counts: Vec<u64> = partitions.iter().map(|p| p.count).collect();
        assert_eq!(counts, [2, 2, 0, 0]);
        for pair in partitions.windows(2) {
            assert_eq!(pair[1].start_idx, pair[0].end_idx());
        }
    }

    #[test]
    fn adaptive_partition_never_exceeds_the_batch() {
        let ratios: [&[u64]; 3] = [
            &[3_000_000, 3_000_000, 1_000_000, 1_000_000],
            &[1_000_000, 1_000_000, 1_000_000],
            &[5_000_000, 3_000_000],
        ];
        for ratio in ratios {
            let Some(ctx) = mocked_stats_context(ratio) else {
                return;
            };
            for start_idx in [0, 1_000] {
                for total_work in 0..=64 {
                    let partitions = ctx.adaptive_partition(start_idx, total_work);
                    let case = format!("{ratio:?}, {total_work} words from {start_idx}");
                    assert_eq!(partitions.len(), ratio.len(), "{case}");
                    let total: u64 = partitions.iter().map(|p| p.count).sum();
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

    #[test]
    fn partition_falls_back_when_a_fit_is_not_finite() {
        let Some(mut ctx) = mocked_stats_context(&[1_000_000; 4]) else {
            return;
        };
        assert!(ctx.gpu_stats.iter().all(|s| s.has_reliable_estimate()));
        for estimate in [f64::NAN, f64::INFINITY] {
            ctx.gpu_stats[2].sum_x = estimate;
            assert_eq!(ctx.gpu_stats[2].throughput(), 0.0, "{estimate}");
            assert!(!ctx.gpu_stats[2].has_reliable_estimate(), "{estimate}");
            let partitions = ctx.partition(0, 100);
            let ranges: Vec<(u64, u64)> =
                partitions.iter().map(|p| (p.start_idx, p.count)).collect();
            assert_eq!(
                ranges,
                [(0, 25), (25, 25), (50, 25), (75, 25)],
                "{estimate}"
            );
        }
    }

    /// Context with `num` workers' worth of fresh statistics on one device, or
    /// `None` when no device is available. Only usable for partitioning.
    fn fresh_stats_context(num: usize) -> Option<MultiGpuContext> {
        let mut ctx = match MultiGpuContext::with_devices(&[0]) {
            Ok(ctx) => ctx,
            Err(e) => {
                println!("No GPU available for partition test: {e}");
                return None;
            }
        };
        ctx.num_devices = num;
        ctx.gpu_stats = (0..num).map(|_| GpuStats::new()).collect();
        Some(ctx)
    }

    /// Batches of one size, the usual way to drive a `MultiGpuContext`: two
    /// devices of different speed must get a split that becomes adaptive and
    /// stays so, with and without batches of other sizes before
    #[test]
    fn partition_becomes_adaptive_and_stays_for_batches_of_one_size() {
        let fixed = 250e-6;
        let per_word = [1e-9, 2e-9];
        let batch = 10_000_000u64;

        for warm_up in [&[][..], &[1_000_000, 3_000_000, 10_000_000][..]] {
            let Some(mut ctx) = fresh_stats_context(2) else {
                return;
            };
            for &words in warm_up.iter().chain(std::iter::repeat(&batch).take(60)) {
                let partitions = ctx.partition(0, words);
                for (i, p) in partitions.iter().enumerate() {
                    let seconds = fixed + per_word[i] * p.count as f64;
                    ctx.gpu_stats[i].record_completion(Duration::from_secs_f64(seconds), p.count);
                }
            }
            for round in 0..20 {
                let partitions = ctx.partition(0, batch);
                let share = partitions[0].count as f64 / batch as f64;
                assert!(
                    (share - 2.0 / 3.0).abs() < 0.03,
                    "warm-up {warm_up:?}, round {round}: share of the faster worker {share}"
                );
                for (i, p) in partitions.iter().enumerate() {
                    let seconds = fixed + per_word[i] * p.count as f64;
                    ctx.gpu_stats[i].record_completion(Duration::from_secs_f64(seconds), p.count);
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
    fn two_workers_keep_balancing_after_an_empty_partition() {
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

            // Three batches are what `partition` needs to go adaptive
            for _ in 0..3 {
                let output = ctx
                    .generate_batch(&charsets, &[1, 1], 0, 1, 0)
                    .expect(&case);
                assert_eq!(output, b"aa\n", "{case}");
            }

            let throughput = ctx.gpu_stats[1].throughput();
            assert!(throughput.is_finite(), "{case}: {throughput}");
            let counts: Vec<u64> = ctx.partition(0, 100).iter().map(|p| p.count).collect();
            assert_eq!(counts, [50, 50], "{case}");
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
}
