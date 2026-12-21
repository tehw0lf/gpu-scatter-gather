//! GPU acceleration module using CUDA
//!
//! This module contains the GPU context management, kernel compilation,
//! and batch generation logic.

use anyhow::{Context, Result};
#[cfg(feature = "cuda")]
use cuda_driver_sys::*;
use std::collections::HashMap;
use std::ffi::CString;
use std::marker::PhantomData;
use std::ptr;

/// Bytes of charset data the kernels cache in shared memory (`s_charset_data`)
const MAX_CHARSET_DATA: usize = 512;

/// The charsets a mask uses hold more bytes than the kernels can cache
#[derive(Debug)]
pub(crate) struct CharsetDataTooLarge(usize);

impl std::fmt::Display for CharsetDataTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Charset data too large: the charsets used by the mask have {} bytes, \
             at most {MAX_CHARSET_DATA} are supported",
            self.0
        )
    }
}

impl std::error::Error for CharsetDataTooLarge {}

/// The kernel inputs that describe the charsets of a mask
struct CharsetTables {
    data: Vec<u8>,
    offsets: Vec<i32>,
    sizes: Vec<i32>,
    mask_pattern: Vec<i32>,
}

impl CharsetTables {
    /// Number the charsets the mask uses from 0, in order of first appearance.
    ///
    /// The kernels index 32-entry tables with these numbers, so the caller's
    /// ids must not reach them. A mask of at most 32 positions fits.
    fn new(charsets: &HashMap<usize, Vec<u8>>, mask: &[usize]) -> Result<Self> {
        let mut tables = Self {
            data: Vec::new(),
            offsets: Vec::new(),
            sizes: Vec::new(),
            mask_pattern: Vec::with_capacity(mask.len()),
        };
        let mut ids = Vec::new();

        for &id in mask {
            let index = ids.iter().position(|&seen| seen == id).unwrap_or_else(|| {
                let charset = charsets.get(&id).map_or(&[][..], Vec::as_slice);
                tables.offsets.push(tables.data.len() as i32);
                tables.sizes.push(charset.len() as i32);
                tables.data.extend_from_slice(charset);
                ids.push(id);
                ids.len() - 1
            });
            tables.mask_pattern.push(index as i32);
        }

        if tables.data.len() > MAX_CHARSET_DATA {
            return Err(CharsetDataTooLarge(tables.data.len()).into());
        }
        Ok(tables)
    }
}

/// GPU context for wordlist generation
pub struct GpuContext {
    context: CUcontext,
    /// Whether `Drop` destroys `context` (false for a context borrowed from the caller)
    owns_context: bool,
    module: CUmodule,
    kernel: CUfunction,
    kernel_transposed: CUfunction,
    kernel_columnmajor: CUfunction,
    device: CUdevice,
    device_id: i32,
    compute_capability: (i32, i32),
    // Persistent GPU buffers for reuse across batches
    persistent_output_buffer: Option<CUdeviceptr>,
    persistent_output_capacity: usize,
}

impl GpuContext {
    /// Initialize GPU context and load kernel (uses device 0)
    pub fn new() -> Result<Self> {
        Self::with_device(0)
    }

    /// Initialize GPU context for specific device
    pub fn with_device(device_id: i32) -> Result<Self> {
        unsafe {
            // Initialize CUDA
            check_cuda(cuInit(0)).context("Failed to initialize CUDA")?;

            // Validate device_id
            let mut device_count = 0;
            check_cuda(cuDeviceGetCount(&mut device_count))
                .context("Failed to get device count")?;

            if device_id < 0 || device_id >= device_count {
                anyhow::bail!(
                    "Invalid device_id: {} (valid range: 0-{})",
                    device_id,
                    device_count - 1
                );
            }

            // Get device
            let mut device = 0;
            check_cuda(cuDeviceGet(&mut device, device_id))
                .with_context(|| format!("Failed to get CUDA device {device_id}"))?;

            // Create context (also makes it current on the calling thread)
            let mut context = ptr::null_mut();
            check_cuda(cuCtxCreate_v2(&mut context, 0, device))
                .context("Failed to create CUDA context")?;

            match Self::load_module(context, device, device_id, true) {
                Ok(gpu) => Ok(gpu),
                Err(e) => {
                    let _ = cuCtxDestroy_v2(context);
                    Err(e)
                }
            }
        }
    }

    /// Create a generator inside a context that the caller owns
    ///
    /// The kernel module is loaded into `context` and every allocation of this
    /// generator is made in it. The device is derived from the context. The
    /// calling thread's current context is left as it was found, and
    /// `context` is never destroyed by this generator.
    ///
    /// # Safety
    /// `context` must be a valid `CUcontext` that stays alive for as long as
    /// the returned `GpuContext`. A NULL context is rejected with an error.
    pub unsafe fn from_existing(context: CUcontext) -> Result<Self> {
        if context.is_null() {
            anyhow::bail!("CUDA context must not be NULL");
        }
        unsafe {
            check_cuda(cuInit(0)).context("Failed to initialize CUDA")?;

            let _guard = ContextGuard::push(context)?;

            let mut device: CUdevice = 0;
            check_cuda(cuCtxGetDevice(&mut device))
                .context("Failed to get the device of the CUDA context")?;

            // Find the ordinal of that device
            let mut device_count = 0;
            check_cuda(cuDeviceGetCount(&mut device_count))
                .context("Failed to get device count")?;
            let mut device_id = None;
            for ordinal in 0..device_count {
                let mut candidate: CUdevice = 0;
                check_cuda(cuDeviceGet(&mut candidate, ordinal))
                    .with_context(|| format!("Failed to get CUDA device {ordinal}"))?;
                if candidate == device {
                    device_id = Some(ordinal);
                    break;
                }
            }
            let device_id =
                device_id.ok_or_else(|| anyhow::anyhow!("Device of the CUDA context not found"))?;

            Self::load_module(context, device, device_id, false)
        }
    }

    /// Read the compute capability and load the kernels into `context`
    ///
    /// # Safety
    /// `context` must be a valid context. It is made current for the call, so
    /// the caller's current context is restored afterwards.
    unsafe fn load_module(
        context: CUcontext,
        device: CUdevice,
        device_id: i32,
        owns_context: bool,
    ) -> Result<Self> {
        unsafe {
            let _guard = ContextGuard::push(context)?;

            // Get compute capability
            let mut compute_capability_major = 0;
            let mut compute_capability_minor = 0;
            check_cuda(cuDeviceGetAttribute(
                &mut compute_capability_major,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            ))?;
            check_cuda(cuDeviceGetAttribute(
                &mut compute_capability_minor,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            ))?;

            // Load PTX module
            // Try compile-time location first (from build script), fall back to runtime search
            let kernels_dir = option_env!("CUDA_KERNELS_DIR")
                .map(|s| s.to_string())
                .or_else(|| std::env::var("OUT_DIR").ok())
                .unwrap_or_else(|| {
                    // Fallback: try to find in target directory
                    let manifest_dir = env!("CARGO_MANIFEST_DIR");
                    format!("{manifest_dir}/target/cuda_kernels")
                });

            let ptx_path = format!(
                "{kernels_dir}/wordlist_poc_sm_{compute_capability_major}{compute_capability_minor}.ptx"
            );

            let ptx_data = std::fs::read(&ptx_path)
                .with_context(|| format!("Failed to read PTX file: {ptx_path}"))?;
            let ptx_cstring = CString::new(ptx_data)?;

            let mut module = ptr::null_mut();
            check_cuda(cuModuleLoadData(
                &mut module,
                ptx_cstring.as_ptr() as *const _,
            ))
            .context("Failed to load CUDA module")?;

            // Get kernel functions
            let kernel_name = CString::new("generate_words_kernel")?;
            let mut kernel = ptr::null_mut();
            check_cuda(cuModuleGetFunction(
                &mut kernel,
                module,
                kernel_name.as_ptr(),
            ))
            .context("Failed to get kernel function")?;

            let kernel_transposed_name = CString::new("generate_words_transposed_kernel")?;
            let mut kernel_transposed = ptr::null_mut();
            check_cuda(cuModuleGetFunction(
                &mut kernel_transposed,
                module,
                kernel_transposed_name.as_ptr(),
            ))
            .context("Failed to get transposed kernel function")?;

            let kernel_columnmajor_name = CString::new("generate_words_columnmajor_kernel")?;
            let mut kernel_columnmajor = ptr::null_mut();
            check_cuda(cuModuleGetFunction(
                &mut kernel_columnmajor,
                module,
                kernel_columnmajor_name.as_ptr(),
            ))
            .context("Failed to get columnmajor kernel function")?;

            Ok(Self {
                context,
                owns_context,
                module,
                kernel,
                kernel_transposed,
                kernel_columnmajor,
                device,
                device_id,
                compute_capability: (compute_capability_major, compute_capability_minor),
                persistent_output_buffer: None,
                persistent_output_capacity: 0,
            })
        }
    }

    /// Get device name
    pub fn device_name(&self) -> Result<String> {
        unsafe {
            let mut name = vec![0u8; 256];
            check_cuda(cuDeviceGetName(
                name.as_mut_ptr() as *mut i8,
                256,
                self.device,
            ))?;
            Ok(CString::from_vec_unchecked(name)
                .into_string()
                .unwrap_or_default()
                .trim_end_matches('\0')
                .to_string())
        }
    }

    /// Get compute capability
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Get device ID
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Make this generator's context current on the calling thread
    ///
    /// Use it to copy, free or launch kernels on a device pointer returned by
    /// [`generate_batch_device`](Self::generate_batch_device) or
    /// [`generate_batch_device_stream`](Self::generate_batch_device_stream)
    /// when this context is not current, for example on the workers of a
    /// [`MultiGpuContext`](crate::multigpu::MultiGpuContext).
    ///
    /// The previous current context (or none) is restored when the returned
    /// guard is dropped. Nested guards must be dropped in reverse order of
    /// their creation: each drop pops whatever context is on top of the
    /// calling thread's context stack. The same applies to contexts you push
    /// or create yourself while a guard is alive: pop them before the guard
    /// is dropped.
    pub fn make_current(&self) -> Result<ContextGuard<'_>> {
        unsafe { ContextGuard::push(self.context) }
    }

    /// Pop this context off the calling thread's context stack
    ///
    /// For a context created by `with_device` that is not meant to stay
    /// current: `cuCtxCreate_v2` pushes it on the creating thread, and the
    /// context can only be popped there while it is on top. Afterwards the
    /// context is made current only by [`ContextGuard`]s. Fails
    /// when the top of the stack is not this context; the context that was
    /// popped is then pushed back.
    pub(crate) fn pop_current(&self) -> Result<()> {
        unsafe {
            let mut popped = ptr::null_mut();
            check_cuda(cuCtxPopCurrent_v2(&mut popped))
                .context("Failed to pop CUDA context from the calling thread")?;
            if popped != self.context {
                // Not ours: put it back so the stack is as it was found
                let _ = cuCtxPushCurrent_v2(popped);
                anyhow::bail!("The CUDA context on top of the stack is not this generator's");
            }
        }
        Ok(())
    }

    /// Ensure persistent output buffer is allocated with at least the required size.
    /// Reuses existing buffer if large enough, otherwise reallocates.
    ///
    /// Returns the device pointer to use for output.
    unsafe fn ensure_output_buffer(&mut self, required_size: usize) -> Result<CUdeviceptr> {
        // Check if existing buffer is large enough
        if let Some(ptr) = self.persistent_output_buffer {
            if self.persistent_output_capacity >= required_size {
                // Reuse existing buffer
                return Ok(ptr);
            }

            // Free old buffer if too small
            check_cuda(cuMemFree_v2(ptr))?;
        }

        // Allocate new buffer
        let mut new_buffer: CUdeviceptr = 0;
        check_cuda(cuMemAlloc_v2(&mut new_buffer, required_size))?;

        self.persistent_output_buffer = Some(new_buffer);
        self.persistent_output_capacity = required_size;

        Ok(new_buffer)
    }

    /// Generate words using GPU (original uncoalesced kernel)
    pub fn generate_batch(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
    ) -> Result<Vec<u8>> {
        self.generate_batch_internal(
            charsets,
            mask,
            start_idx,
            batch_size,
            false,
            false,
            output_format,
        )
    }

    /// Generate words using GPU with transposed writes (fully coalesced)
    pub fn generate_batch_transposed(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
    ) -> Result<Vec<u8>> {
        self.generate_batch_internal(
            charsets,
            mask,
            start_idx,
            batch_size,
            true,
            false,
            output_format,
        )
    }

    /// Generate batch on device with optional stream (async)
    ///
    /// If stream is provided (non-null), kernel launches asynchronously.
    /// Caller must synchronize stream before using device pointer.
    ///
    /// # Arguments
    /// * `charsets` - Character set definitions
    /// * `mask` - Mask pattern
    /// * `start_idx` - Starting index in keyspace
    /// * `batch_size` - Number of words to generate
    /// * `stream` - Optional CUDA stream (null for default stream)
    /// * `output_format` - Output format (0=newlines, 1=fixed-width, 2=packed)
    ///
    /// # Returns
    /// Tuple of (device_pointer, output_size)
    ///
    /// The caller is responsible for freeing the returned device pointer. The
    /// pointer belongs to this generator's context: copy and free it with that
    /// context current, for example under [`make_current`](Self::make_current).
    ///
    /// For `batch_size == 0` no CUDA call is made and `(0, 0)` is returned: a
    /// null device pointer with size 0, which must not be freed.
    ///
    /// # Safety
    /// The `stream` parameter must be a valid CUstream or null.
    pub unsafe fn generate_batch_device_stream(
        &self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        stream: CUstream,
        output_format: i32,
    ) -> Result<(CUdeviceptr, usize)> {
        // Empty batch: no allocation, no CUDA call. CUDA rejects a 0-byte allocation.
        if batch_size == 0 {
            return Ok((0, 0));
        }
        let _guard = self.make_current()?;
        unsafe {
            // Prepare charset data
            let CharsetTables {
                data: charset_data,
                offsets: charset_offsets,
                sizes: charset_sizes,
                mask_pattern,
            } = CharsetTables::new(charsets, mask)?;
            let word_length = mask.len() as i32;

            // Allocate GPU memory
            let mut d_charset_data = 0u64;
            let mut d_charset_offsets = 0u64;
            let mut d_charset_sizes = 0u64;
            let mut d_mask_pattern = 0u64;
            let mut d_output = 0u64;

            // Calculate output size based on format
            let bytes_per_word = match output_format {
                0 => word_length as usize + 1, // WG_FORMAT_NEWLINES
                1 => word_length as usize + 1, // WG_FORMAT_FIXED_WIDTH (pad with \0)
                2 => word_length as usize,     // WG_FORMAT_PACKED (no separator)
                _ => word_length as usize + 1, // fallback
            };
            let output_size = batch_size as usize * bytes_per_word;

            check_cuda(cuMemAlloc_v2(&mut d_charset_data, charset_data.len()))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_offsets,
                charset_offsets.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_sizes,
                charset_sizes.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_mask_pattern,
                mask_pattern.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(&mut d_output, output_size))?;

            // Copy data to GPU (async if stream provided)
            if !stream.is_null() {
                check_cuda(cuMemcpyHtoDAsync_v2(
                    d_charset_data,
                    charset_data.as_ptr() as *const _,
                    charset_data.len(),
                    stream,
                ))?;
                check_cuda(cuMemcpyHtoDAsync_v2(
                    d_charset_offsets,
                    charset_offsets.as_ptr() as *const _,
                    charset_offsets.len() * std::mem::size_of::<i32>(),
                    stream,
                ))?;
                check_cuda(cuMemcpyHtoDAsync_v2(
                    d_charset_sizes,
                    charset_sizes.as_ptr() as *const _,
                    charset_sizes.len() * std::mem::size_of::<i32>(),
                    stream,
                ))?;
                check_cuda(cuMemcpyHtoDAsync_v2(
                    d_mask_pattern,
                    mask_pattern.as_ptr() as *const _,
                    mask_pattern.len() * std::mem::size_of::<i32>(),
                    stream,
                ))?;
            } else {
                check_cuda(cuMemcpyHtoD_v2(
                    d_charset_data,
                    charset_data.as_ptr() as *const _,
                    charset_data.len(),
                ))?;
                check_cuda(cuMemcpyHtoD_v2(
                    d_charset_offsets,
                    charset_offsets.as_ptr() as *const _,
                    charset_offsets.len() * std::mem::size_of::<i32>(),
                ))?;
                check_cuda(cuMemcpyHtoD_v2(
                    d_charset_sizes,
                    charset_sizes.as_ptr() as *const _,
                    charset_sizes.len() * std::mem::size_of::<i32>(),
                ))?;
                check_cuda(cuMemcpyHtoD_v2(
                    d_mask_pattern,
                    mask_pattern.as_ptr() as *const _,
                    mask_pattern.len() * std::mem::size_of::<i32>(),
                ))?;
            }

            // Launch kernel
            let block_size: u32 = 256;
            let grid_size: u32 = batch_size.div_ceil(block_size as u64) as u32;

            let mut params = [
                &d_charset_data as *const _ as *mut _,
                &d_charset_offsets as *const _ as *mut _,
                &d_charset_sizes as *const _ as *mut _,
                &d_mask_pattern as *const _ as *mut _,
                &start_idx as *const _ as *mut _,
                &word_length as *const _ as *mut _,
                &d_output as *const _ as *mut _,
                &batch_size as *const _ as *mut _,
                &output_format as *const _ as *mut _,
            ];

            check_cuda(cuLaunchKernel(
                self.kernel,
                grid_size,
                1,
                1,
                block_size,
                1,
                1,
                0,
                stream, // Use provided stream (null for default)
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;

            // Only synchronize if using default stream (null)
            if stream.is_null() {
                check_cuda(cuCtxSynchronize())?;
            }

            // Cleanup temporary GPU memory (keep d_output)
            // Note: For async operation, these frees happen immediately but
            // CUDA guarantees kernel completion before memory reuse
            check_cuda(cuMemFree_v2(d_charset_data))?;
            check_cuda(cuMemFree_v2(d_charset_offsets))?;
            check_cuda(cuMemFree_v2(d_charset_sizes))?;
            check_cuda(cuMemFree_v2(d_mask_pattern))?;

            // Return device pointer (caller must free)
            Ok((d_output, output_size))
        }
    }

    /// Generate words using hybrid column-major GPU + CPU transpose (FASTEST)
    ///
    /// This method achieves the highest performance by:
    /// 1. GPU writes words in column-major format (fully coalesced writes)
    /// 2. CPU transposes to row-major format using AVX2 SIMD
    ///
    /// Expected performance: 800-1200 M words/s for 12-char passwords
    /// (2-3x faster than standard kernel due to improved memory coalescing)
    pub fn generate_batch_hybrid(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
    ) -> Result<Vec<u8>> {
        // Empty batch: nothing to generate or transpose
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        // Generate column-major output on GPU
        let column_major = self.generate_batch_internal(
            charsets,
            mask,
            start_idx,
            batch_size,
            false, // don't use transposed kernel
            true,  // use columnmajor kernel
            output_format,
        )?;

        // Transpose to row-major on CPU using SIMD
        let word_length = mask.len() + 1; // +1 for newline
        crate::transpose::transpose_to_rowmajor(&column_major, batch_size as usize, word_length)
    }

    /// Generate batch on device and return device pointer (zero-copy)
    ///
    /// This method generates words directly in GPU memory without copying to host.
    /// The caller is responsible for freeing the returned device pointer.
    /// The pointer belongs to this generator's context: copy and free it with
    /// that context current, for example under [`make_current`](Self::make_current).
    ///
    /// Returns: (device_pointer, total_bytes)
    ///
    /// For `batch_size == 0` no CUDA call is made and `(0, 0)` is returned: a
    /// null device pointer with size 0, which must not be freed.
    pub fn generate_batch_device(
        &self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        output_format: i32,
    ) -> Result<(CUdeviceptr, usize)> {
        // Empty batch: no allocation, no CUDA call. CUDA rejects a 0-byte allocation.
        if batch_size == 0 {
            return Ok((0, 0));
        }
        let _guard = self.make_current()?;
        unsafe {
            // Prepare charset data
            let CharsetTables {
                data: charset_data,
                offsets: charset_offsets,
                sizes: charset_sizes,
                mask_pattern,
            } = CharsetTables::new(charsets, mask)?;
            let word_length = mask.len() as i32;

            // Allocate GPU memory
            let mut d_charset_data = 0u64;
            let mut d_charset_offsets = 0u64;
            let mut d_charset_sizes = 0u64;
            let mut d_mask_pattern = 0u64;
            let mut d_output = 0u64;

            // Calculate output size based on format
            let bytes_per_word = match output_format {
                0 => word_length as usize + 1, // WG_FORMAT_NEWLINES
                1 => word_length as usize + 1, // WG_FORMAT_FIXED_WIDTH (pad with \0)
                2 => word_length as usize,     // WG_FORMAT_PACKED (no separator)
                _ => word_length as usize + 1, // fallback
            };
            let output_size = batch_size as usize * bytes_per_word;

            check_cuda(cuMemAlloc_v2(&mut d_charset_data, charset_data.len()))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_offsets,
                charset_offsets.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_sizes,
                charset_sizes.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_mask_pattern,
                mask_pattern.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(&mut d_output, output_size))?;

            // Copy data to GPU
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_data,
                charset_data.as_ptr() as *const _,
                charset_data.len(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_offsets,
                charset_offsets.as_ptr() as *const _,
                charset_offsets.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_sizes,
                charset_sizes.as_ptr() as *const _,
                charset_sizes.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_mask_pattern,
                mask_pattern.as_ptr() as *const _,
                mask_pattern.len() * std::mem::size_of::<i32>(),
            ))?;

            // Launch kernel (use standard kernel for now)
            let block_size: u32 = 256;
            let grid_size: u32 = batch_size.div_ceil(block_size as u64) as u32;

            let mut params = [
                &d_charset_data as *const _ as *mut _,
                &d_charset_offsets as *const _ as *mut _,
                &d_charset_sizes as *const _ as *mut _,
                &d_mask_pattern as *const _ as *mut _,
                &start_idx as *const _ as *mut _,
                &word_length as *const _ as *mut _,
                &d_output as *const _ as *mut _,
                &batch_size as *const _ as *mut _,
                &output_format as *const _ as *mut _,
            ];

            check_cuda(cuLaunchKernel(
                self.kernel,
                grid_size,
                1,
                1,
                block_size,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;

            // Wait for completion
            check_cuda(cuCtxSynchronize())?;

            // Cleanup temporary GPU memory (keep d_output)
            check_cuda(cuMemFree_v2(d_charset_data))?;
            check_cuda(cuMemFree_v2(d_charset_offsets))?;
            check_cuda(cuMemFree_v2(d_charset_sizes))?;
            check_cuda(cuMemFree_v2(d_mask_pattern))?;

            // Return device pointer (caller must free)
            Ok((d_output, output_size))
        }
    }

    /// Internal implementation for word generation
    #[allow(clippy::too_many_arguments)]
    fn generate_batch_internal(
        &mut self,
        charsets: &HashMap<usize, Vec<u8>>,
        mask: &[usize],
        start_idx: u64,
        batch_size: u64,
        use_transposed: bool,
        use_columnmajor: bool,
        output_format: i32,
    ) -> Result<Vec<u8>> {
        // A batch of 0 words is an empty result. CUDA rejects a 0-byte allocation
        // and a launch with 0 blocks, so return before any CUDA call.
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        // Not `make_current`: its guard borrows `self`, which is used mutably below
        // SAFETY: `self.context` stays valid for as long as `self`
        let _guard = unsafe { ContextGuard::push(self.context)? };
        unsafe {
            // Prepare charset data
            let CharsetTables {
                data: charset_data,
                offsets: charset_offsets,
                sizes: charset_sizes,
                mask_pattern,
            } = CharsetTables::new(charsets, mask)?;
            let word_length = mask.len() as i32;

            // Calculate output size based on format
            let bytes_per_word = match output_format {
                0 => word_length as usize + 1, // WG_FORMAT_NEWLINES
                1 => word_length as usize + 1, // WG_FORMAT_FIXED_WIDTH (pad with \0)
                2 => word_length as usize,     // WG_FORMAT_PACKED (no separator)
                _ => word_length as usize + 1, // fallback
            };
            let output_size = batch_size as usize * bytes_per_word;

            // Allocate temporary GPU memory for kernel inputs
            let mut d_charset_data = 0u64;
            let mut d_charset_offsets = 0u64;
            let mut d_charset_sizes = 0u64;
            let mut d_mask_pattern = 0u64;

            check_cuda(cuMemAlloc_v2(&mut d_charset_data, charset_data.len()))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_offsets,
                charset_offsets.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_charset_sizes,
                charset_sizes.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemAlloc_v2(
                &mut d_mask_pattern,
                mask_pattern.len() * std::mem::size_of::<i32>(),
            ))?;

            // Use persistent output buffer (reuse or allocate)
            let d_output = self.ensure_output_buffer(output_size)?;

            // Copy data to GPU
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_data,
                charset_data.as_ptr() as *const _,
                charset_data.len(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_offsets,
                charset_offsets.as_ptr() as *const _,
                charset_offsets.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_charset_sizes,
                charset_sizes.as_ptr() as *const _,
                charset_sizes.len() * std::mem::size_of::<i32>(),
            ))?;
            check_cuda(cuMemcpyHtoD_v2(
                d_mask_pattern,
                mask_pattern.as_ptr() as *const _,
                mask_pattern.len() * std::mem::size_of::<i32>(),
            ))?;

            // Launch kernel
            let block_size: u32 = 256;
            let grid_size: u32 = batch_size.div_ceil(block_size as u64) as u32;

            let mut params = [
                &d_charset_data as *const _ as *mut _,
                &d_charset_offsets as *const _ as *mut _,
                &d_charset_sizes as *const _ as *mut _,
                &d_mask_pattern as *const _ as *mut _,
                &start_idx as *const _ as *mut _,
                &word_length as *const _ as *mut _,
                &d_output as *const _ as *mut _,
                &batch_size as *const _ as *mut _,
                &output_format as *const _ as *mut _,
            ];

            let kernel_to_use = if use_columnmajor {
                self.kernel_columnmajor
            } else if use_transposed {
                self.kernel_transposed
            } else {
                self.kernel
            };

            check_cuda(cuLaunchKernel(
                kernel_to_use,
                grid_size,
                1,
                1,
                block_size,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;

            // Wait for completion
            check_cuda(cuCtxSynchronize())?;

            // Copy results back
            let mut output = vec![0u8; output_size];
            check_cuda(cuMemcpyDtoH_v2(
                output.as_mut_ptr() as *mut _,
                d_output,
                output_size,
            ))?;

            // Cleanup temporary GPU memory (persistent buffer is reused)
            check_cuda(cuMemFree_v2(d_charset_data))?;
            check_cuda(cuMemFree_v2(d_charset_offsets))?;
            check_cuda(cuMemFree_v2(d_charset_sizes))?;
            check_cuda(cuMemFree_v2(d_mask_pattern))?;
            // Note: d_output is persistent and managed by self.persistent_output_buffer

            Ok(output)
        }
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            {
                // Free module and buffers inside our own context
                let _guard = ContextGuard::push(self.context).ok();

                // Free persistent output buffer if allocated
                if let Some(ptr) = self.persistent_output_buffer {
                    let _ = cuMemFree_v2(ptr);
                }

                let _ = cuModuleUnload(self.module);
            }

            // A context borrowed from the caller is never destroyed
            if self.owns_context {
                let _ = cuCtxDestroy_v2(self.context);
            }
        }
    }
}

/// RAII guard that makes a context current and restores the previous one on drop
///
/// Returned by [`GpuContext::make_current`]. It borrows the [`GpuContext`], so
/// the context cannot be destroyed while the guard is alive.
///
/// The guard is not `Send`: a context stack belongs to a thread, and dropping
/// the guard on another thread would pop that thread's context.
///
/// ```compile_fail
/// use gpu_scatter_gather::gpu::ContextGuard;
///
/// fn assert_send<T: Send>() {}
/// assert_send::<ContextGuard<'static>>();
/// ```
#[must_use = "the context is popped again as soon as the guard is dropped"]
pub struct ContextGuard<'a> {
    _ctx: PhantomData<&'a GpuContext>,
    // `_ctx` alone is not `Send` while `GpuContext` is not `Sync`; this marker
    // does not depend on that
    _not_send: PhantomData<*mut ()>,
}

impl ContextGuard<'_> {
    /// Push `context` onto the calling thread's context stack
    ///
    /// # Safety
    /// `context` must be a valid `CUcontext`.
    unsafe fn push(context: CUcontext) -> Result<Self> {
        unsafe {
            check_cuda(cuCtxPushCurrent_v2(context))
                .context("Failed to make CUDA context current")?;
        }
        Ok(Self {
            _ctx: PhantomData,
            _not_send: PhantomData,
        })
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let mut popped = ptr::null_mut();
            let _ = cuCtxPopCurrent_v2(&mut popped);
        }
    }
}

/// Check CUDA result and convert to anyhow error
unsafe fn check_cuda(result: CUresult) -> Result<()> {
    if result != CUresult::CUDA_SUCCESS {
        let mut error_str = ptr::null();
        cuGetErrorString(result, &mut error_str);
        let error_msg = if !error_str.is_null() {
            std::ffi::CStr::from_ptr(error_str)
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA error code: {result:?}")
        };
        anyhow::bail!("CUDA error: {error_msg}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn charset_ids_are_numbered_in_order_of_first_appearance() {
        let charsets = HashMap::from([
            (255, b"ab".to_vec()),
            (32, b"cde".to_vec()),
            (7, b"unused".to_vec()),
        ]);
        let tables = CharsetTables::new(&charsets, &[255, 32, 255]).expect("tables");
        assert_eq!(tables.data, b"abcde");
        assert_eq!(tables.offsets, [0, 2]);
        assert_eq!(tables.sizes, [2, 3]);
        assert_eq!(tables.mask_pattern, [0, 1, 0]);
    }

    #[test]
    fn charset_data_is_limited_to_512_bytes() {
        let charsets = HashMap::from([(1, vec![0; 512]), (2, vec![0; 1])]);
        assert!(CharsetTables::new(&charsets, &[1, 1]).is_ok());
        let error = CharsetTables::new(&charsets, &[1, 2]).err().expect("error");
        assert!(error.is::<CharsetDataTooLarge>(), "{error}");
    }

    use super::*;

    #[test]
    fn batch_of_zero_words_is_empty() {
        let mut ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipped: no usable CUDA device ({e})");
                return;
            }
        };
        let mut charsets = HashMap::new();
        charsets.insert(1usize, b"ab".to_vec());
        let mask = [1usize, 1usize];

        // Fresh context: no persistent buffer yet
        let out = ctx.generate_batch(&charsets, &mask, 0, 0, 0).unwrap();
        assert!(out.is_empty());
        assert_eq!(
            ctx.generate_batch(&charsets, &mask, 0, 4, 0).unwrap().len(),
            12
        );

        // Buffer allocated: a batch of 0 must not reach the kernel launch
        assert!(ctx
            .generate_batch(&charsets, &mask, 0, 0, 0)
            .unwrap()
            .is_empty());
        assert!(ctx
            .generate_batch_transposed(&charsets, &mask, 0, 0, 0)
            .unwrap()
            .is_empty());
        assert!(ctx
            .generate_batch_hybrid(&charsets, &mask, 0, 0, 0)
            .unwrap()
            .is_empty());
        assert_eq!(
            ctx.generate_batch_device(&charsets, &mask, 0, 0, 0)
                .unwrap(),
            (0, 0)
        );
        let stream_result =
            unsafe { ctx.generate_batch_device_stream(&charsets, &mask, 0, 0, ptr::null_mut(), 0) };
        assert_eq!(stream_result.unwrap(), (0, 0));

        assert_eq!(
            ctx.generate_batch(&charsets, &mask, 0, 4, 0).unwrap().len(),
            12
        );
    }
}
