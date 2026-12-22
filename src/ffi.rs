//! C Foreign Function Interface (FFI) layer
//!
//! This module exposes the GPU wordlist generator as a C library.
//!
//! Safety: All functions validate inputs and never panic across FFI boundary.

// FFI functions accept raw pointers from C, which is inherently unsafe but necessary
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::gpu::{CharsetDataTooLarge, GpuContext};
use crate::multigpu::MultiGpuContext;
use cuda_driver_sys::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::c_char;

// Error codes (matching C API specification)
pub const WG_SUCCESS: i32 = 0;
pub const WG_ERROR_INVALID_HANDLE: i32 = -1;
pub const WG_ERROR_INVALID_PARAM: i32 = -2;
pub const WG_ERROR_CUDA: i32 = -3;
pub const WG_ERROR_OUT_OF_MEMORY: i32 = -4;
pub const WG_ERROR_NOT_CONFIGURED: i32 = -5;
pub const WG_ERROR_BUFFER_TOO_SMALL: i32 = -6;
pub const WG_ERROR_KEYSPACE_OVERFLOW: i32 = -7;

// Output format modes
pub const WG_FORMAT_NEWLINES: i32 = 0; // Default: "word\n"
pub const WG_FORMAT_FIXED_WIDTH: i32 = 1; // Future: fixed width padding
pub const WG_FORMAT_PACKED: i32 = 2; // Future: no separators

/// Opaque handle to wordlist generator (exported to C)
#[repr(C)]
pub struct WordlistGenerator {
    _private: [u8; 0], // Zero-sized, prevents construction in C
}

/// Opaque handle to multi-GPU wordlist generator (exported to C)
#[repr(C)]
pub struct MultiGpuGenerator {
    _private: [u8; 0], // Zero-sized, prevents construction in C
}

/// Device batch result (zero-copy GPU memory access)
///
/// Contains a GPU device pointer for direct kernel-to-kernel data passing.
/// Memory is automatically freed on next generation or wg_destroy().
#[repr(C)]
pub struct BatchDevice {
    /// Device pointer to candidates (CUdeviceptr)
    pub data: u64,
    /// Number of candidates generated
    pub count: u64,
    /// Length of each word in characters
    pub word_length: usize,
    /// Bytes between word starts (stride)
    pub stride: usize,
    /// Total buffer size in bytes
    pub total_bytes: usize,
    /// Output format used (wg_WG_FORMAT_*)
    pub format: i32,
}

/// Internal generator state (not exposed to C)
struct GeneratorInternal {
    gpu: GpuContext,
    charsets: HashMap<usize, Vec<u8>>,
    mask: Option<Vec<usize>>,
    current_batch: Option<CUdeviceptr>, // Track active device memory
    output_format: i32,                 // Output format mode (WG_FORMAT_*)
}

/// Internal multi-GPU generator state (not exposed to C)
struct MultiGpuGeneratorInternal {
    multi_gpu: MultiGpuContext,
    charsets: HashMap<usize, Vec<u8>>,
    mask: Option<Vec<usize>>,
    output_format: i32,
}

impl GeneratorInternal {
    /// Free current device batch memory (if any)
    fn free_current_batch(&mut self) {
        if let Some(ptr) = self.current_batch.take() {
            // The batch lives in the generator's context, which may not be current
            let _guard = self.gpu.make_current().ok();
            unsafe {
                let _ = cuMemFree_v2(ptr);
            }
        }
    }
}

impl Drop for GeneratorInternal {
    fn drop(&mut self) {
        // Free any outstanding device memory
        self.free_current_batch();
    }
}

// Thread-local error storage
thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Error code for a failed generation
fn generation_error_code(error: &anyhow::Error) -> i32 {
    if error.is::<CharsetDataTooLarge>() {
        WG_ERROR_INVALID_PARAM
    } else {
        WG_ERROR_CUDA
    }
}

fn set_error(msg: String) {
    // Interior NUL bytes cannot be represented in a C string: drop them.
    let c_msg = CString::new(msg.replace('\0', "")).unwrap_or_default();
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = Some(c_msg);
    });
}

/// Helper: Convert opaque handle to internal reference
unsafe fn handle_to_internal<'a>(gen: *mut WordlistGenerator) -> Option<&'a mut GeneratorInternal> {
    if gen.is_null() {
        return None;
    }
    Some(&mut *(gen as *mut GeneratorInternal))
}

/// Create a new wordlist generator
///
/// # Arguments
/// * `ctx` - CUDA context (NULL to create a new one, non-NULL to use an existing one)
/// * `device_id` - CUDA device ID (0 to `wg_get_device_count() - 1`); ignored if `ctx` is provided
///
/// With `ctx` NULL the generator creates and owns a context on `device_id`.
/// An invalid `device_id` returns NULL and sets the error (see `wg_get_error`).
/// The new context stays current on the calling thread.
///
/// It is pushed on the calling thread's context stack, and `wg_destroy` removes
/// it from there only when called on that thread while it is the current (top)
/// context. Such a generator must therefore be destroyed on the thread that
/// created it, while its context is current there: pop any context pushed after
/// it first, and destroy several such generators in reverse order of creation.
/// Otherwise the destroyed context stays on the creating thread's stack, and
/// once it is current again, driver calls fail with
/// `CUDA_ERROR_CONTEXT_IS_DESTROYED`.
/// A caller that cannot guarantee this pops the context itself
/// (`cuCtxPopCurrent`) right after `wg_create`.
///
/// With a non-NULL `ctx` the generator loads its kernels into that context and
/// allocates its batches in it. `ctx` must be a valid `CUcontext` that outlives
/// the generator. The caller's current context is restored after each call,
/// and `wg_destroy` does not destroy `ctx`.
///
/// # Returns
/// Generator handle, or NULL on error
#[no_mangle]
pub extern "C" fn wg_create(ctx: *mut std::ffi::c_void, device_id: i32) -> *mut WordlistGenerator {
    // Catch any panics and return NULL
    let result = std::panic::catch_unwind(|| {
        let created = if ctx.is_null() {
            // Create our own GPU context on the requested device
            GpuContext::with_device(device_id)
        } else {
            // Use the context provided by the caller
            unsafe { GpuContext::from_existing(ctx as CUcontext) }
        };
        let gpu = match created {
            Ok(g) => g,
            Err(e) => {
                set_error(format!("Failed to create GPU context: {e}"));
                return std::ptr::null_mut();
            }
        };

        // Create internal state
        let internal = Box::new(GeneratorInternal {
            gpu,
            charsets: HashMap::new(),
            mask: None,
            current_batch: None,
            output_format: WG_FORMAT_NEWLINES, // Default format
        });

        // Convert to opaque pointer
        Box::into_raw(internal) as *mut WordlistGenerator
    });

    result.unwrap_or_else(|_| {
        set_error("Panic during initialization".to_string());
        std::ptr::null_mut()
    })
}

/// Destroy generator and free all resources
///
/// A context that the generator created (`wg_create` with a NULL `ctx`) is
/// destroyed too. Unless the caller popped it right after `wg_create`, call this
/// on the thread that created the generator, while that context is current
/// there (see `wg_create`). A `ctx` provided by the caller is never destroyed.
///
/// # Safety
/// Safe to call with NULL (no-op)
#[no_mangle]
pub extern "C" fn wg_destroy(gen: *mut WordlistGenerator) {
    if gen.is_null() {
        return;
    }

    unsafe {
        let _ = Box::from_raw(gen as *mut GeneratorInternal);
        // Box drop automatically frees everything
    }
}

/// Define a charset for use in masks
///
/// # Arguments
/// * `gen` - Generator handle
/// * `charset_id` - Identifier (1-255)
/// * `chars` - Character array
/// * `len` - Length of character array
///
/// The charsets a mask uses, each counted once, may hold at most 512 bytes in
/// total. Above that, generation returns `wg_WG_ERROR_INVALID_PARAM`.
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_set_charset(
    gen: *mut WordlistGenerator,
    charset_id: i32,
    chars: *const c_char,
    len: usize,
) -> i32 {
    // Validate handle
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    // Validate charset_id
    if charset_id <= 0 || charset_id > 255 {
        set_error(format!("Invalid charset_id: {charset_id}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Validate pointer
    if chars.is_null() {
        set_error("Null charset pointer".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    // Validate length
    if len == 0 || len > 512 {
        set_error(format!("Invalid charset length: {len}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Convert C string to Rust Vec<u8>
    let charset_bytes = unsafe { std::slice::from_raw_parts(chars as *const u8, len) }.to_vec();

    // Store charset
    internal.charsets.insert(charset_id as usize, charset_bytes);

    WG_SUCCESS
}

/// Set the mask pattern
///
/// # Arguments
/// * `gen` - Generator handle
/// * `mask` - Array of charset IDs
/// * `length` - Number of positions (word length)
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_set_mask(gen: *mut WordlistGenerator, mask: *const i32, length: i32) -> i32 {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    if mask.is_null() {
        set_error("Null mask pointer".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    if length <= 0 || length > 32 {
        set_error(format!("Invalid mask length: {length}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Convert C array to Rust Vec
    let mask_vec = unsafe { std::slice::from_raw_parts(mask, length as usize) }
        .iter()
        .map(|&x| x as usize)
        .collect::<Vec<_>>();

    // Validate all charset IDs exist
    for &charset_id in &mask_vec {
        if !internal.charsets.contains_key(&charset_id) {
            set_error(format!("Undefined charset ID in mask: {charset_id}"));
            return WG_ERROR_INVALID_PARAM;
        }
    }

    internal.mask = Some(mask_vec);

    WG_SUCCESS
}

/// Set output format mode
///
/// # Arguments
/// * `gen` - Generator handle
/// * `format` - Output format (wg_WG_FORMAT_*)
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_set_format(gen: *mut WordlistGenerator, format: i32) -> i32 {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    // Validate format
    if !(WG_FORMAT_NEWLINES..=WG_FORMAT_PACKED).contains(&format) {
        set_error(format!("Invalid format: {format}"));
        return WG_ERROR_INVALID_PARAM;
    }

    internal.output_format = format;
    WG_SUCCESS
}

/// Get total keyspace size
///
/// # Returns
/// Number of possible candidates, or 0 on error
#[no_mangle]
pub extern "C" fn wg_keyspace_size(gen: *mut WordlistGenerator) -> u64 {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => return 0,
        }
    };

    let mask = match &internal.mask {
        Some(m) => m,
        None => {
            set_error("Generator not configured (no mask set)".to_string());
            return 0;
        }
    };

    // Calculate keyspace: product of charset sizes
    let mut keyspace: u128 = 1;
    for &charset_id in mask {
        if let Some(charset) = internal.charsets.get(&charset_id) {
            keyspace = keyspace.saturating_mul(charset.len() as u128);
            if keyspace > u64::MAX as u128 {
                set_error("Keyspace overflow (>2^64)".to_string());
                return u64::MAX; // Saturate at max
            }
        }
    }

    keyspace as u64
}

/// Calculate required buffer size for host generation
///
/// # Returns
/// Required buffer size in bytes, or 0 on error
#[no_mangle]
pub extern "C" fn wg_calculate_buffer_size(gen: *mut WordlistGenerator, count: u64) -> usize {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => return 0,
        }
    };

    let mask = match &internal.mask {
        Some(m) => m,
        None => return 0,
    };

    let word_length = mask.len();

    // Calculate bytes per word based on format
    let bytes_per_word = match internal.output_format {
        WG_FORMAT_NEWLINES => word_length + 1,    // word + '\n'
        WG_FORMAT_FIXED_WIDTH => word_length + 1, // word + '\0' padding
        WG_FORMAT_PACKED => word_length,          // just the word, no separator
        _ => word_length + 1,                     // fallback to newlines
    };

    (count as usize).saturating_mul(bytes_per_word)
}

/// Get last error message for this thread
///
/// The argument is ignored. Multi-GPU callers pass NULL: a multi-GPU handle
/// has an incompatible pointer type.
///
/// # Returns
/// NUL-terminated error message string, or NULL if no error. The string is
/// owned by the library (do not free it) and stays valid until the next call
/// on the same thread that sets an error, or until that thread exits. Do not
/// pass it to another thread.
#[no_mangle]
pub extern "C" fn wg_get_error(_gen: *mut WordlistGenerator) -> *const c_char {
    LAST_ERROR.with(|e| match e.borrow().as_ref() {
        Some(err) => err.as_ptr(),
        None => std::ptr::null(),
    })
}

/// Generate batch and copy to host memory
///
/// # Returns
/// Number of bytes written, or negative error code. A `count` of 0 returns 0
/// and writes nothing.
#[no_mangle]
pub extern "C" fn wg_generate_batch_host(
    gen: *mut WordlistGenerator,
    start_idx: u64,
    count: u64,
    output_buffer: *mut u8,
    buffer_size: usize,
) -> isize {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE as isize;
            }
        }
    };

    if output_buffer.is_null() {
        set_error("Null output buffer".to_string());
        return WG_ERROR_INVALID_PARAM as isize;
    }

    let mask = match &internal.mask {
        Some(m) => m,
        None => {
            set_error("Generator not configured".to_string());
            return WG_ERROR_NOT_CONFIGURED as isize;
        }
    };

    // Check buffer size
    let required = wg_calculate_buffer_size(gen, count);
    if buffer_size < required {
        set_error(format!(
            "Buffer too small: need {required} bytes, have {buffer_size}"
        ));
        return WG_ERROR_BUFFER_TOO_SMALL as isize;
    }

    // Convert HashMap to format expected by generate_batch
    let charsets_map: HashMap<usize, Vec<u8>> = internal.charsets.clone();

    // Generate batch
    let result = internal.gpu.generate_batch(
        &charsets_map,
        mask,
        start_idx,
        count,
        internal.output_format,
    );

    match result {
        Ok(data) => {
            // Copy to caller's buffer
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), output_buffer, data.len());
            }
            data.len() as isize
        }
        Err(e) => {
            set_error(format!("Generation failed: {e}"));
            generation_error_code(&e) as isize
        }
    }
}

/// Generate batch in GPU memory (zero-copy)
///
/// This function generates candidates directly in GPU memory without copying to host.
/// The device pointer remains valid until the next generation call or wg_destroy().
///
/// # Arguments
/// * `gen` - Generator handle
/// * `start_idx` - Starting index in keyspace
/// * `count` - Number of candidates to generate
/// * `batch` - Output structure to fill with device pointer info
///
/// # Returns
/// wg_WG_SUCCESS or error code
///
/// A `count` of 0 returns wg_WG_SUCCESS with an empty batch: `data` is 0 and
/// `total_bytes` is 0, and nothing needs to be freed.
#[no_mangle]
pub extern "C" fn wg_generate_batch_device(
    gen: *mut WordlistGenerator,
    start_idx: u64,
    count: u64,
    batch: *mut BatchDevice,
) -> i32 {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    if batch.is_null() {
        set_error("Null batch pointer".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    let mask = match &internal.mask {
        Some(m) => m.clone(),
        None => {
            set_error("Generator not configured".to_string());
            return WG_ERROR_NOT_CONFIGURED;
        }
    };

    // Free previous batch (if any)
    internal.free_current_batch();

    // Convert HashMap
    let charsets_map: HashMap<usize, Vec<u8>> = internal.charsets.clone();

    // Generate batch on device
    let result = internal.gpu.generate_batch_device(
        &charsets_map,
        &mask,
        start_idx,
        count,
        internal.output_format,
    );

    match result {
        Ok((device_ptr, total_bytes)) => {
            // Store device pointer for auto-cleanup (none for an empty batch)
            if device_ptr != 0 {
                internal.current_batch = Some(device_ptr);
            }

            // Fill batch structure
            let word_length = mask.len();

            // Calculate stride based on format
            // Note: Kernel always writes with newlines (word_length + 1)
            // For packed format, consumers should use word_length stride and ignore '\n'
            let stride = match internal.output_format {
                WG_FORMAT_NEWLINES => word_length + 1,    // word + '\n'
                WG_FORMAT_FIXED_WIDTH => word_length + 1, // word + '\0' (same as newlines for now)
                WG_FORMAT_PACKED => word_length,          // just word (skip '\n')
                _ => word_length + 1,
            };

            unsafe {
                (*batch).data = device_ptr;
                (*batch).count = count;
                (*batch).word_length = word_length;
                (*batch).stride = stride;
                (*batch).total_bytes = total_bytes;
                (*batch).format = internal.output_format;
            }

            WG_SUCCESS
        }
        Err(e) => {
            set_error(format!("Device generation failed: {e}"));
            generation_error_code(&e)
        }
    }
}

/// Free device batch memory early (optional)
///
/// Device memory is automatically freed on next generation or wg_destroy(),
/// but this function allows explicit early cleanup.
///
/// # Arguments
/// * `gen` - Generator handle
/// * `batch` - Batch to free (data pointer will be set to 0)
#[no_mangle]
pub extern "C" fn wg_free_batch_device(gen: *mut WordlistGenerator, batch: *mut BatchDevice) {
    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => return,
        }
    };

    if batch.is_null() {
        return;
    }

    // Free device memory
    internal.free_current_batch();

    // Clear batch structure
    unsafe {
        (*batch).data = 0;
        (*batch).count = 0;
        (*batch).total_bytes = 0;
    }
}

/// Generate batch using CUDA stream (async)
///
/// Allows overlapping generation with other GPU operations.
/// Kernel launch returns immediately; use cuStreamSynchronize()
/// to wait for completion.
///
/// # Arguments
/// * `gen` - Generator handle
/// * `stream` - CUDA stream for async execution (null for default stream)
/// * `start_idx` - Starting index in keyspace
/// * `count` - Number of candidates to generate
/// * `batch` - [out] Batch result info
///
/// # Returns
/// wg_WG_SUCCESS or error code
///
/// A `count` of 0 returns wg_WG_SUCCESS with an empty batch: `data` is 0 and
/// `total_bytes` is 0, and nothing needs to be freed.
///
/// # Safety
/// Caller must synchronize stream before using batch.data.
/// Device pointer lifetime same as wg_generate_batch_device().
///
/// # Example
/// ```c
/// CUstream stream;
/// cuStreamCreate(&stream, 0);
///
/// struct wg_BatchDevice batch;
/// wg_generate_batch_stream(gen, stream, 0, 100000000, &batch);
///
/// // Do other work...
///
/// cuStreamSynchronize(stream);  // Wait for generation
/// // Now batch.data is valid
/// ```
#[no_mangle]
pub extern "C" fn wg_generate_batch_stream(
    gen: *mut WordlistGenerator,
    stream: CUstream,
    start_idx: u64,
    count: u64,
    batch: *mut BatchDevice,
) -> i32 {
    // Validate inputs
    if batch.is_null() {
        set_error("Batch pointer is null".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    let internal = unsafe {
        match handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    // Check if configured
    if internal.mask.is_none() {
        set_error("Mask not configured (call wg_set_mask first)".to_string());
        return WG_ERROR_NOT_CONFIGURED;
    }

    if internal.charsets.is_empty() {
        set_error("No charsets configured (call wg_set_charset first)".to_string());
        return WG_ERROR_NOT_CONFIGURED;
    }

    // Free previous batch (if any)
    internal.free_current_batch();

    // Generate on device using stream
    let mask = internal.mask.as_ref().unwrap();
    let word_length = mask.len();

    match unsafe {
        internal.gpu.generate_batch_device_stream(
            &internal.charsets,
            mask,
            start_idx,
            count,
            stream,
            internal.output_format,
        )
    } {
        Ok((device_ptr, buffer_size)) => {
            // Calculate stride based on output format
            let stride = match internal.output_format {
                WG_FORMAT_PACKED => word_length,          // No separator
                WG_FORMAT_NEWLINES => word_length + 1,    // word + newline
                WG_FORMAT_FIXED_WIDTH => word_length + 1, // word + null/padding
                _ => word_length + 1,
            };

            // Store device pointer for auto-cleanup (none for an empty batch)
            if device_ptr != 0 {
                internal.current_batch = Some(device_ptr);
            }

            // Fill batch info
            unsafe {
                (*batch).data = device_ptr;
                (*batch).count = count;
                (*batch).word_length = word_length;
                (*batch).stride = stride;
                (*batch).total_bytes = buffer_size;
                (*batch).format = internal.output_format;
            }

            WG_SUCCESS
        }
        Err(e) => {
            set_error(format!("GPU generation failed: {e}"));
            generation_error_code(&e)
        }
    }
}

/// Get library version string
///
/// Returns a static string with the library version.
/// This function never fails and always returns a valid pointer.
///
/// # Returns
/// Pointer to static NUL-terminated version string: the crate version from
/// `Cargo.toml` at build time (e.g., "1.2.3")
///
/// # Example
/// ```c
/// const char* version = wg_get_version();
/// printf("Library version: %s\n", version);
/// ```
#[no_mangle]
pub extern "C" fn wg_get_version() -> *const c_char {
    const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    VERSION.as_ptr() as *const c_char
}

/// Check if CUDA is available
///
/// Attempts to initialize CUDA and check for devices.
/// This function can be called before creating a generator
/// to verify CUDA is available.
///
/// # Returns
/// 1 if CUDA is available and working, 0 otherwise
///
/// # Example
/// ```c
/// if (!wg_cuda_available()) {
///     fprintf(stderr, "CUDA not available\n");
///     return -1;
/// }
/// // Safe to create generator
/// ```
#[no_mangle]
pub extern "C" fn wg_cuda_available() -> i32 {
    unsafe {
        // Try to initialize CUDA
        if cuInit(0) != CUresult::CUDA_SUCCESS {
            return 0;
        }

        // Check if at least one device exists
        let mut device_count = 0;
        if cuDeviceGetCount(&mut device_count) != CUresult::CUDA_SUCCESS {
            return 0;
        }

        if device_count > 0 {
            1
        } else {
            0
        }
    }
}

/// Get number of CUDA devices
///
/// Returns the count of CUDA-capable devices in the system.
/// Returns -1 if CUDA is not available or on error.
///
/// # Returns
/// Number of CUDA devices (>= 0) or -1 on error
///
/// # Example
/// ```c
/// int count = wg_get_device_count();
/// if (count < 0) {
///     fprintf(stderr, "CUDA error\n");
/// } else if (count == 0) {
///     fprintf(stderr, "No CUDA devices found\n");
/// } else {
///     printf("Found %d CUDA device(s)\n", count);
/// }
/// ```
#[no_mangle]
pub extern "C" fn wg_get_device_count() -> i32 {
    unsafe {
        // Initialize CUDA if needed
        if cuInit(0) != CUresult::CUDA_SUCCESS {
            return -1;
        }

        // Get device count
        let mut device_count = 0;
        if cuDeviceGetCount(&mut device_count) != CUresult::CUDA_SUCCESS {
            return -1;
        }

        device_count
    }
}

/// Get device information
///
/// Retrieves detailed information about a specific CUDA device.
///
/// # Arguments
/// * `device_id` - Device index (0 to wg_get_device_count() - 1)
/// * `name_out` - Buffer for device name (at least 256 bytes)
/// * `compute_cap_major_out` - Output for major compute capability
/// * `compute_cap_minor_out` - Output for minor compute capability
/// * `total_memory_out` - Output for total device memory in bytes
///
/// # Returns
/// wg_WG_SUCCESS or error code
///
/// # Example
/// ```c
/// int count = wg_get_device_count();
/// for (int i = 0; i < count; i++) {
///     char name[256];
///     int32_t major, minor;
///     uint64_t memory;
///
///     if (wg_get_device_info(i, name, &major, &minor, &memory) == wg_WG_SUCCESS) {
///         // PRId32 and PRIu64 come from <inttypes.h>
///         printf("Device %d: %s (sm_%" PRId32 "%" PRId32 ", %" PRIu64 " MB)\n",
///                i, name, major, minor, memory / (1024*1024));
///     }
/// }
/// ```
#[no_mangle]
pub extern "C" fn wg_get_device_info(
    device_id: i32,
    name_out: *mut c_char,
    compute_cap_major_out: *mut i32,
    compute_cap_minor_out: *mut i32,
    total_memory_out: *mut u64,
) -> i32 {
    unsafe {
        // Initialize CUDA if needed
        if cuInit(0) != CUresult::CUDA_SUCCESS {
            set_error("Failed to initialize CUDA".to_string());
            return WG_ERROR_CUDA;
        }

        // Validate device_id
        let mut device_count = 0;
        if cuDeviceGetCount(&mut device_count) != CUresult::CUDA_SUCCESS {
            set_error("Failed to get device count".to_string());
            return WG_ERROR_CUDA;
        }

        if device_id < 0 || device_id >= device_count {
            set_error(format!(
                "Invalid device_id: {} (valid range: 0-{})",
                device_id,
                device_count - 1
            ));
            return WG_ERROR_INVALID_PARAM;
        }

        // Validate output pointers
        if name_out.is_null() {
            set_error("name_out pointer is null".to_string());
            return WG_ERROR_INVALID_PARAM;
        }

        if compute_cap_major_out.is_null() {
            set_error("compute_cap_major_out pointer is null".to_string());
            return WG_ERROR_INVALID_PARAM;
        }

        if compute_cap_minor_out.is_null() {
            set_error("compute_cap_minor_out pointer is null".to_string());
            return WG_ERROR_INVALID_PARAM;
        }

        if total_memory_out.is_null() {
            set_error("total_memory_out pointer is null".to_string());
            return WG_ERROR_INVALID_PARAM;
        }

        // Get device handle
        let mut device = 0;
        if cuDeviceGet(&mut device, device_id) != CUresult::CUDA_SUCCESS {
            set_error(format!("Failed to get device {device_id}"));
            return WG_ERROR_CUDA;
        }

        // Get device name
        let mut name_buffer = vec![0i8; 256];
        if cuDeviceGetName(name_buffer.as_mut_ptr(), 256, device) != CUresult::CUDA_SUCCESS {
            set_error(format!("Failed to get name for device {device_id}"));
            return WG_ERROR_CUDA;
        }

        // Copy name to output buffer
        let name_len = name_buffer.iter().position(|&c| c == 0).unwrap_or(255);
        std::ptr::copy_nonoverlapping(name_buffer.as_ptr(), name_out, name_len.min(255));
        *name_out.add(name_len.min(255)) = 0; // Null terminate

        // Get compute capability
        let mut major = 0;
        let mut minor = 0;
        if cuDeviceGetAttribute(
            &mut major,
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        ) != CUresult::CUDA_SUCCESS
        {
            set_error(format!(
                "Failed to get compute capability major for device {device_id}"
            ));
            return WG_ERROR_CUDA;
        }

        if cuDeviceGetAttribute(
            &mut minor,
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        ) != CUresult::CUDA_SUCCESS
        {
            set_error(format!(
                "Failed to get compute capability minor for device {device_id}"
            ));
            return WG_ERROR_CUDA;
        }

        *compute_cap_major_out = major;
        *compute_cap_minor_out = minor;

        // Get total memory
        let mut total_mem = 0usize;
        if cuDeviceTotalMem_v2(&mut total_mem, device) != CUresult::CUDA_SUCCESS {
            set_error(format!("Failed to get total memory for device {device_id}"));
            return WG_ERROR_CUDA;
        }

        *total_memory_out = total_mem as u64;

        WG_SUCCESS
    }
}

// ===========================================================================
// Multi-GPU API
// ===========================================================================

/// Helper: Convert opaque multi-GPU handle to internal reference
unsafe fn multigpu_handle_to_internal<'a>(
    gen: *mut MultiGpuGenerator,
) -> Option<&'a mut MultiGpuGeneratorInternal> {
    if gen.is_null() {
        return None;
    }
    Some(&mut *(gen as *mut MultiGpuGeneratorInternal))
}

/// Create multi-GPU generator using all available devices
///
/// The calling thread's current CUDA context is the same after the call as
/// before it: the generator's contexts are never left current.
///
/// # Returns
/// Generator handle, or NULL on error
#[no_mangle]
pub extern "C" fn wg_multigpu_create() -> *mut MultiGpuGenerator {
    let result = std::panic::catch_unwind(|| {
        let multi_gpu = match MultiGpuContext::new() {
            Ok(ctx) => ctx,
            Err(e) => {
                set_error(format!("Failed to create multi-GPU context: {e}"));
                return std::ptr::null_mut();
            }
        };

        let internal = Box::new(MultiGpuGeneratorInternal {
            multi_gpu,
            charsets: HashMap::new(),
            mask: None,
            output_format: WG_FORMAT_NEWLINES,
        });

        Box::into_raw(internal) as *mut MultiGpuGenerator
    });

    result.unwrap_or_else(|_| {
        set_error("Panic during multi-GPU initialization".to_string());
        std::ptr::null_mut()
    })
}

/// Create multi-GPU generator using specific devices
///
/// # Arguments
/// * `device_ids` - Array of device IDs to use
/// * `num_devices` - Number of devices in array
///
/// The calling thread's current CUDA context is the same after the call as
/// before it: the generator's contexts are never left current.
///
/// # Returns
/// Generator handle, or NULL on error
#[no_mangle]
pub extern "C" fn wg_multigpu_create_with_devices(
    device_ids: *const i32,
    num_devices: i32,
) -> *mut MultiGpuGenerator {
    if device_ids.is_null() || num_devices <= 0 {
        set_error("Invalid device_ids or num_devices".to_string());
        return std::ptr::null_mut();
    }

    let result = std::panic::catch_unwind(|| {
        let device_ids_slice =
            unsafe { std::slice::from_raw_parts(device_ids, num_devices as usize) };

        let multi_gpu = match MultiGpuContext::with_devices(device_ids_slice) {
            Ok(ctx) => ctx,
            Err(e) => {
                set_error(format!("Failed to create multi-GPU context: {e}"));
                return std::ptr::null_mut();
            }
        };

        let internal = Box::new(MultiGpuGeneratorInternal {
            multi_gpu,
            charsets: HashMap::new(),
            mask: None,
            output_format: WG_FORMAT_NEWLINES,
        });

        Box::into_raw(internal) as *mut MultiGpuGenerator
    });

    result.unwrap_or_else(|_| {
        set_error("Panic during multi-GPU initialization".to_string());
        std::ptr::null_mut()
    })
}

/// Set charset for multi-GPU generator
///
/// # Arguments
/// * `gen` - Multi-GPU generator handle
/// * `charset_id` - Identifier (1-255)
/// * `chars` - Character array
/// * `len` - Length of character array
///
/// The charsets a mask uses, each counted once, may hold at most 512 bytes in
/// total. Above that, generation returns `wg_WG_ERROR_INVALID_PARAM`.
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_multigpu_set_charset(
    gen: *mut MultiGpuGenerator,
    charset_id: i32,
    chars: *const c_char,
    len: usize,
) -> i32 {
    let internal = unsafe {
        match multigpu_handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid multi-GPU generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    // Validate charset_id
    if charset_id <= 0 || charset_id > 255 {
        set_error(format!("Invalid charset_id: {charset_id}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Validate pointer
    if chars.is_null() {
        set_error("Null charset pointer".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    // Validate length
    if len == 0 || len > 512 {
        set_error(format!("Invalid charset length: {len}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Convert C string to Rust Vec<u8>
    let charset_bytes = unsafe { std::slice::from_raw_parts(chars as *const u8, len) }.to_vec();

    // Store charset
    internal.charsets.insert(charset_id as usize, charset_bytes);

    WG_SUCCESS
}

/// Set mask pattern for multi-GPU generator
///
/// # Arguments
/// * `gen` - Multi-GPU generator handle
/// * `mask` - Array of charset IDs
/// * `length` - Number of positions (word length)
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_multigpu_set_mask(
    gen: *mut MultiGpuGenerator,
    mask: *const i32,
    length: i32,
) -> i32 {
    let internal = unsafe {
        match multigpu_handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid multi-GPU generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    if mask.is_null() {
        set_error("Null mask pointer".to_string());
        return WG_ERROR_INVALID_PARAM;
    }

    if length <= 0 || length > 32 {
        set_error(format!("Invalid mask length: {length}"));
        return WG_ERROR_INVALID_PARAM;
    }

    // Convert C array to Rust Vec
    let mask_vec = unsafe { std::slice::from_raw_parts(mask, length as usize) }
        .iter()
        .map(|&x| x as usize)
        .collect::<Vec<_>>();

    // Validate all charset IDs exist
    for &charset_id in &mask_vec {
        if !internal.charsets.contains_key(&charset_id) {
            set_error(format!("Undefined charset ID in mask: {charset_id}"));
            return WG_ERROR_INVALID_PARAM;
        }
    }

    internal.mask = Some(mask_vec);

    WG_SUCCESS
}

/// Set output format for multi-GPU generator
///
/// # Arguments
/// * `gen` - Multi-GPU generator handle
/// * `format` - Output format (wg_WG_FORMAT_*)
///
/// # Returns
/// wg_WG_SUCCESS or error code
#[no_mangle]
pub extern "C" fn wg_multigpu_set_format(gen: *mut MultiGpuGenerator, format: i32) -> i32 {
    let internal = unsafe {
        match multigpu_handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid multi-GPU generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE;
            }
        }
    };

    // Validate format
    if !(WG_FORMAT_NEWLINES..=WG_FORMAT_PACKED).contains(&format) {
        set_error(format!("Invalid format: {format}"));
        return WG_ERROR_INVALID_PARAM;
    }

    internal.output_format = format;
    WG_SUCCESS
}

/// Generate batch using multiple GPUs
///
/// # Arguments
/// * `gen` - Multi-GPU generator handle
/// * `start_idx` - Starting index in keyspace
/// * `count` - Number of words to generate
/// * `output_buffer` - Output buffer
/// * `buffer_size` - Size of output buffer
///
/// # Returns
/// Number of bytes written, or negative error code
///
/// # Batch size limit
/// The output of one call, for all GPUs together, is limited to
/// 1 000 000 000 bytes, whatever `buffer_size` is. The output is `count` times
/// the bytes per word: word length + 1 for wg_WG_FORMAT_NEWLINES and
/// wg_WG_FORMAT_FIXED_WIDTH, word length for wg_WG_FORMAT_PACKED. A larger
/// `count` generates nothing and returns wg_WG_ERROR_CUDA, with the cause in
/// wg_get_error(); if `buffer_size` is also too small for `count`, the call
/// returns wg_WG_ERROR_BUFFER_TOO_SMALL instead. Split larger ranges into
/// several calls.
#[no_mangle]
pub extern "C" fn wg_multigpu_generate(
    gen: *mut MultiGpuGenerator,
    start_idx: u64,
    count: u64,
    output_buffer: *mut u8,
    buffer_size: usize,
) -> isize {
    let internal = unsafe {
        match multigpu_handle_to_internal(gen) {
            Some(g) => g,
            None => {
                set_error("Invalid multi-GPU generator handle".to_string());
                return WG_ERROR_INVALID_HANDLE as isize;
            }
        }
    };

    if output_buffer.is_null() {
        set_error("Null output buffer".to_string());
        return WG_ERROR_INVALID_PARAM as isize;
    }

    let mask = match &internal.mask {
        Some(m) => m,
        None => {
            set_error("Generator not configured".to_string());
            return WG_ERROR_NOT_CONFIGURED as isize;
        }
    };

    // Check buffer size
    let word_length = mask.len();
    let bytes_per_word = match internal.output_format {
        WG_FORMAT_NEWLINES => word_length + 1,
        WG_FORMAT_FIXED_WIDTH => word_length + 1,
        WG_FORMAT_PACKED => word_length,
        _ => word_length + 1,
    };
    let required = (count as usize).saturating_mul(bytes_per_word);

    if buffer_size < required {
        set_error(format!(
            "Buffer too small: need {required} bytes, have {buffer_size}"
        ));
        return WG_ERROR_BUFFER_TOO_SMALL as isize;
    }

    // Generate batch using multi-GPU
    let result = internal.multi_gpu.generate_batch(
        &internal.charsets,
        mask,
        start_idx,
        count,
        internal.output_format,
    );

    match result {
        Ok(data) => {
            // Copy to caller's buffer
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), output_buffer, data.len());
            }
            data.len() as isize
        }
        Err(e) => {
            set_error(format!("Multi-GPU generation failed: {e}"));
            generation_error_code(&e) as isize
        }
    }
}

/// Get number of GPUs being used
///
/// # Arguments
/// * `gen` - Multi-GPU generator handle
///
/// # Returns
/// Number of GPUs, or -1 on error
#[no_mangle]
pub extern "C" fn wg_multigpu_get_device_count(gen: *mut MultiGpuGenerator) -> i32 {
    let internal = unsafe {
        match multigpu_handle_to_internal(gen) {
            Some(g) => g,
            None => return -1,
        }
    };

    internal.multi_gpu.num_devices() as i32
}

/// Destroy multi-GPU generator and free all resources
///
/// May be called on any thread, whatever CUDA context is current there; the
/// current context of that thread and of the creating thread is not changed.
///
/// # Safety
/// Safe to call with NULL (no-op)
#[no_mangle]
pub extern "C" fn wg_multigpu_destroy(gen: *mut MultiGpuGenerator) {
    if gen.is_null() {
        return;
    }

    unsafe {
        let _ = Box::from_raw(gen as *mut MultiGpuGeneratorInternal);
        // Box drop automatically frees everything
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn wg_get_version_returns_crate_version() {
        let ptr = wg_get_version();
        assert!(!ptr.is_null());
        let version = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn wg_get_error_returns_nul_terminated_message() {
        // The String's buffer holds "errXtail" past its length: a pointer to
        // the raw String bytes would read all of it as a C string.
        let mut s = String::from("errXtail\0");
        s.truncate(3);
        set_error(s);
        let msg = unsafe { CStr::from_ptr(wg_get_error(std::ptr::null_mut())) };
        assert_eq!(msg.to_bytes(), b"err");
    }

    #[test]
    fn wg_get_error_after_ffi_error_matches_message() {
        let chars = b"abc";
        let rc = wg_set_charset(
            std::ptr::null_mut(),
            1,
            chars.as_ptr() as *const c_char,
            chars.len(),
        );
        assert!(rc < 0);
        let msg = unsafe { CStr::from_ptr(wg_get_error(std::ptr::null_mut())) };
        assert_eq!(msg.to_bytes(), b"Invalid generator handle");
    }

    #[test]
    fn generate_with_a_null_handle_sets_the_error_message() {
        let null = std::ptr::null_mut();
        let mut buffer = [0u8; 8];
        let mut batch = std::mem::MaybeUninit::<BatchDevice>::uninit();
        let check = |case: &str, expected: &str| {
            let msg = unsafe { CStr::from_ptr(wg_get_error(std::ptr::null_mut())) };
            assert_eq!(msg.to_bytes(), expected.as_bytes(), "{case}");
        };

        set_error("earlier error".to_string());
        let rc = wg_generate_batch_host(null, 0, 1, buffer.as_mut_ptr(), buffer.len());
        assert_eq!(rc, WG_ERROR_INVALID_HANDLE as isize);
        check("wg_generate_batch_host", "Invalid generator handle");

        set_error("earlier error".to_string());
        let rc = wg_generate_batch_device(null, 0, 1, batch.as_mut_ptr());
        assert_eq!(rc, WG_ERROR_INVALID_HANDLE);
        check("wg_generate_batch_device", "Invalid generator handle");

        set_error("earlier error".to_string());
        let rc = wg_multigpu_generate(
            std::ptr::null_mut(),
            0,
            1,
            buffer.as_mut_ptr(),
            buffer.len(),
        );
        assert_eq!(rc, WG_ERROR_INVALID_HANDLE as isize);
        check("wg_multigpu_generate", "Invalid multi-GPU generator handle");
    }

    #[test]
    fn set_error_removes_interior_nul() {
        set_error("a\0b".to_string());
        let msg = unsafe { CStr::from_ptr(wg_get_error(std::ptr::null_mut())) };
        assert_eq!(msg.to_bytes(), b"ab");
    }

    // GPU tests below need a CUDA device; each skips when there is none.

    fn last_error() -> String {
        LAST_ERROR.with(|e| {
            e.borrow()
                .as_ref()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default()
        })
    }

    fn new_caller_context() -> CUcontext {
        unsafe {
            assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
            let mut dev = 0;
            assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
            let mut ctx = std::ptr::null_mut();
            assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);
            ctx
        }
    }

    fn current_context() -> CUcontext {
        let mut cur = std::ptr::null_mut();
        unsafe {
            assert_eq!(cuCtxGetCurrent(&mut cur), CUresult::CUDA_SUCCESS);
        }
        cur
    }

    /// Configure charset 1 = "abc" and mask [1, 1]: the first words are aa, ab, ac, ba, ...
    fn configure(gen: *mut WordlistGenerator) {
        let chars = b"abc";
        assert_eq!(
            wg_set_charset(gen, 1, chars.as_ptr() as *const c_char, chars.len()),
            WG_SUCCESS
        );
        let mask = [1i32, 1i32];
        assert_eq!(wg_set_mask(gen, mask.as_ptr(), 2), WG_SUCCESS);
    }

    const EXPECTED_WORDS: &[u8] = b"aa\nab\nac\nba\nbb\nbc\nca\ncb\ncc\n";

    #[test]
    fn wg_create_rejects_invalid_device_id() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        for id in [wg_get_device_count(), -1] {
            let gen = wg_create(std::ptr::null_mut(), id);
            assert!(gen.is_null(), "device_id {id} must be rejected");
            assert!(last_error().contains("Invalid device_id"));
        }
    }

    #[test]
    fn wg_create_with_context_allocates_in_that_context_and_keeps_it_current() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        let ctx = new_caller_context();
        let gen = wg_create(ctx as *mut std::ffi::c_void, 0);
        assert!(!gen.is_null(), "{}", last_error());
        assert_eq!(current_context(), ctx);

        configure(gen);
        let mut batch = BatchDevice {
            data: 0,
            count: 0,
            word_length: 0,
            stride: 0,
            total_bytes: 0,
            format: 0,
        };
        assert_eq!(wg_generate_batch_device(gen, 0, 9, &mut batch), WG_SUCCESS);
        assert_eq!(current_context(), ctx);

        unsafe {
            let mut owner: CUcontext = std::ptr::null_mut();
            assert_eq!(
                cuPointerGetAttribute(
                    &mut owner as *mut CUcontext as *mut std::ffi::c_void,
                    CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                    batch.data,
                ),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(owner, ctx);

            let mut host = vec![0u8; batch.total_bytes];
            assert_eq!(
                cuMemcpyDtoH_v2(host.as_mut_ptr() as *mut _, batch.data, batch.total_bytes),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(host, EXPECTED_WORDS);
        }

        wg_destroy(gen);
        assert_eq!(current_context(), ctx);

        // The library must not have destroyed the caller's context
        unsafe {
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
        }
    }

    #[test]
    fn wg_destroy_in_reverse_order_leaves_no_destroyed_context_current() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        assert_eq!(unsafe { cuInit(0) }, CUresult::CUDA_SUCCESS);
        let before = current_context();

        let first = wg_create(std::ptr::null_mut(), 0);
        assert!(!first.is_null(), "{}", last_error());
        let first_ctx = current_context();
        let second = wg_create(std::ptr::null_mut(), 0);
        assert!(!second.is_null(), "{}", last_error());
        let second_ctx = current_context();
        assert_ne!(first_ctx, before);
        assert_ne!(second_ctx, first_ctx);

        // Give each generator a device batch for wg_destroy to free
        for gen in [first, second] {
            configure(gen);
            let mut batch = empty_batch();
            assert_eq!(wg_generate_batch_device(gen, 0, 9, &mut batch), WG_SUCCESS);
        }
        assert_eq!(current_context(), second_ctx);

        wg_destroy(second);
        assert_eq!(current_context(), first_ctx);
        assert_eq!(unsafe { cuCtxSynchronize() }, CUresult::CUDA_SUCCESS);
        wg_destroy(first);
        assert_eq!(current_context(), before);

        // The thread can still set up and use a context of its own
        let own = new_caller_context();
        unsafe {
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            assert_eq!(cuCtxDestroy_v2(own), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(current_context(), before);
    }

    #[test]
    fn wg_create_without_context_works_while_another_context_is_current() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        let gen = wg_create(std::ptr::null_mut(), 0);
        assert!(!gen.is_null(), "{}", last_error());
        configure(gen);

        let caller = new_caller_context();
        assert_eq!(current_context(), caller);

        let mut buf = vec![0u8; EXPECTED_WORDS.len()];
        let n = wg_generate_batch_host(gen, 0, 9, buf.as_mut_ptr(), buf.len());
        assert_eq!(n, EXPECTED_WORDS.len() as isize);
        assert_eq!(buf, EXPECTED_WORDS);
        assert_eq!(current_context(), caller);

        wg_destroy(gen);
        assert_eq!(current_context(), caller);
        unsafe {
            assert_eq!(cuCtxDestroy_v2(caller), CUresult::CUDA_SUCCESS);
        }
    }

    fn empty_batch() -> BatchDevice {
        BatchDevice {
            data: 0,
            count: 0,
            word_length: 0,
            stride: 0,
            total_bytes: 0,
            format: 0,
        }
    }

    fn pointer_context(ptr: u64) -> CUcontext {
        let mut owner: CUcontext = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                cuPointerGetAttribute(
                    &mut owner as *mut CUcontext as *mut std::ffi::c_void,
                    CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                    ptr,
                ),
                CUresult::CUDA_SUCCESS
            );
        }
        owner
    }

    fn read_device(batch: &BatchDevice) -> Vec<u8> {
        let mut host = vec![0u8; batch.total_bytes];
        unsafe {
            assert_eq!(
                cuMemcpyDtoH_v2(host.as_mut_ptr() as *mut _, batch.data, batch.total_bytes),
                CUresult::CUDA_SUCCESS
            );
        }
        host
    }

    #[test]
    fn device_and_stream_batches_use_the_generator_context_while_another_is_current() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        // Generator on a caller context
        let ctx = new_caller_context();
        let gen = wg_create(ctx as *mut std::ffi::c_void, 0);
        assert!(!gen.is_null(), "{}", last_error());
        configure(gen);
        let mut stream: CUstream = std::ptr::null_mut();
        unsafe {
            assert_eq!(cuStreamCreate(&mut stream, 0), CUresult::CUDA_SUCCESS);
        }

        // Generator on its own context
        let own = wg_create(std::ptr::null_mut(), 0);
        assert!(!own.is_null(), "{}", last_error());
        configure(own);

        // A third context is current while the generators run
        let other = new_caller_context();
        assert_eq!(current_context(), other);

        let mut batch = empty_batch();
        assert_eq!(wg_generate_batch_device(gen, 0, 9, &mut batch), WG_SUCCESS);
        assert_eq!(current_context(), other);
        assert_eq!(pointer_context(batch.data), ctx);
        unsafe {
            assert_eq!(cuCtxPushCurrent_v2(ctx), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(read_device(&batch), EXPECTED_WORDS);
        unsafe {
            let mut popped = std::ptr::null_mut();
            assert_eq!(cuCtxPopCurrent_v2(&mut popped), CUresult::CUDA_SUCCESS);
        }

        let mut batch = empty_batch();
        assert_eq!(
            wg_generate_batch_stream(gen, stream, 0, 9, &mut batch),
            WG_SUCCESS
        );
        assert_eq!(current_context(), other);
        assert_eq!(pointer_context(batch.data), ctx);
        unsafe {
            assert_eq!(cuCtxPushCurrent_v2(ctx), CUresult::CUDA_SUCCESS);
            assert_eq!(cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(read_device(&batch), EXPECTED_WORDS);
        unsafe {
            let mut popped = std::ptr::null_mut();
            assert_eq!(cuCtxPopCurrent_v2(&mut popped), CUresult::CUDA_SUCCESS);
        }

        // The generator with its own context also works from another current context
        let mut batch = empty_batch();
        assert_eq!(wg_generate_batch_device(own, 0, 9, &mut batch), WG_SUCCESS);
        assert_eq!(current_context(), other);
        assert_ne!(pointer_context(batch.data), other);

        wg_destroy(own);
        wg_destroy(gen);
        assert_eq!(current_context(), other);
        unsafe {
            assert_eq!(cuCtxDestroy_v2(other), CUresult::CUDA_SUCCESS);
            assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
        }
    }

    #[test]
    fn wg_multigpu_create_leaves_the_current_context_alone() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        let devices = [0i32];
        let before = current_context();
        let gen = wg_multigpu_create_with_devices(devices.as_ptr(), 1);
        assert!(!gen.is_null(), "{}", last_error());
        assert_eq!(current_context(), before);

        let caller = new_caller_context();
        // A caller context pushed on top does not keep a destroyed context alive
        wg_multigpu_destroy(gen);
        assert_eq!(current_context(), caller);
        assert_eq!(unsafe { cuCtxSynchronize() }, CUresult::CUDA_SUCCESS);
        unsafe {
            assert_eq!(cuCtxDestroy_v2(caller), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(current_context(), before);
    }

    #[test]
    fn wg_multigpu_destroy_on_another_thread_leaves_no_destroyed_context() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        for devices in [&[0i32][..], &[0i32, 0i32][..]] {
            let before = current_context();
            let gen = wg_multigpu_create_with_devices(devices.as_ptr(), devices.len() as i32);
            assert!(!gen.is_null(), "{}", last_error());
            assert_eq!(current_context(), before);

            let handle = gen as usize;
            std::thread::spawn(move || wg_multigpu_destroy(handle as *mut MultiGpuGenerator))
                .join()
                .unwrap();

            assert_eq!(current_context(), before);
            if before.is_null() {
                // Nothing is current, so a destroyed context cannot be either
                assert_eq!(
                    unsafe { cuCtxSynchronize() },
                    CUresult::CUDA_ERROR_INVALID_CONTEXT
                );
            } else {
                assert_eq!(unsafe { cuCtxSynchronize() }, CUresult::CUDA_SUCCESS);
            }
        }
    }

    #[test]
    fn single_device_batch_of_zero_words_is_empty() {
        if wg_get_device_count() <= 0 {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        let gen = wg_create(std::ptr::null_mut(), 0);
        assert!(!gen.is_null(), "{}", last_error());
        configure(gen);

        // Host variant
        let mut buf = vec![0xAAu8; 64];
        assert_eq!(
            wg_generate_batch_host(gen, 0, 0, buf.as_mut_ptr(), buf.len()),
            0,
            "{}",
            last_error()
        );
        assert!(buf.iter().all(|&b| b == 0xAA), "nothing may be written");

        // Device and stream variants, after a non-empty batch
        let mut batch = empty_batch();
        for use_stream in [false, true] {
            assert_eq!(wg_generate_batch_device(gen, 0, 9, &mut batch), WG_SUCCESS);
            assert_ne!(batch.data, 0);

            let rc = if use_stream {
                wg_generate_batch_stream(gen, std::ptr::null_mut(), 0, 0, &mut batch)
            } else {
                wg_generate_batch_device(gen, 0, 0, &mut batch)
            };
            assert_eq!(rc, WG_SUCCESS, "{}", last_error());
            assert_eq!(batch.data, 0);
            assert_eq!(batch.count, 0);
            assert_eq!(batch.total_bytes, 0);
            assert_eq!(batch.word_length, 2);
            assert_eq!(batch.stride, 3);
            assert_eq!(batch.format, WG_FORMAT_NEWLINES);
            let internal = unsafe { handle_to_internal(gen) }.unwrap();
            assert_eq!(internal.current_batch, None);

            wg_free_batch_device(gen, &mut batch);
        }

        // A following non-empty host batch still works
        let mut out = vec![0u8; 64];
        let n = wg_generate_batch_host(gen, 0, 9, out.as_mut_ptr(), out.len());
        assert_eq!(n, EXPECTED_WORDS.len() as isize, "{}", last_error());
        assert_eq!(&out[..n as usize], EXPECTED_WORDS);

        wg_destroy(gen);
    }
}
