# C API Specification: libgpu_scatter_gather

**Version**: 3.0 (Multi-GPU Update)
**Date**: November 22, 2025
**Status**: ✅ PRODUCTION READY (All Phases Complete + Multi-GPU)

---

## Implementation Status

| Phase | Status | Functions | Description |
|-------|--------|-----------|-------------|
| **Phase 1** | ✅ **COMPLETE** | 8 functions | Host memory API (baseline) |
| **Phase 2** | ✅ **COMPLETE** | 2 functions | Device pointer API (zero-copy) |
| **Phase 3** | ✅ **COMPLETE** | 1 function | Output format modes |
| **Phase 4** | ✅ **COMPLETE** | 1 function | Streaming API (async) |
| **Phase 5** | ✅ **COMPLETE** | 4 functions | Utility functions (includes device enumeration) |
| **Multi-GPU** | ✅ **COMPLETE** | 8 functions | Multi-GPU parallel generation (v1.1.0) |

**Total Implemented**: 24 functions (16 single-GPU + 8 multi-GPU)
**Test Coverage**: 20/20 tests passing (16 single-GPU + 4 multi-GPU)
**Documentation**: Complete (see docs/archive/PHASE*_SUMMARY.md)

🎉 **LIBRARY FEATURE-COMPLETE WITH MULTI-GPU SUPPORT** 🎉

---

## Overview

This document specifies the complete C API for `libgpu_scatter_gather`, a high-performance GPU-accelerated wordlist generation library designed for integration into password crackers and security tools.

---

## Header File

**Location**: `include/wordlist_generator.h`

> **The generated header is authoritative.** `include/wordlist_generator.h` is produced by cbindgen from `src/ffi.rs`. The function names in the listing below match it; the main differences in types and constants are:
>
> | This specification | Generated header |
> |---|---|
> | `wg_handle_t` | `struct wg_WordlistGenerator *` |
> | `wg_multigpu_handle_t` | `struct wg_MultiGpuGenerator *` |
> | `wg_batch_device_t` | `struct wg_BatchDevice` |
> | `WG_SUCCESS`, `WG_ERROR_*`, `WG_FORMAT_*` | `wg_WG_SUCCESS`, `wg_WG_ERROR_*`, `wg_WG_FORMAT_*` (cbindgen prefixes macros too) |
> | `wg_output_format_t`, `wg_error_t` | not defined; formats are `int32_t` and functions return `int32_t` codes |
> | `CUcontext` (in `wg_create`) | `void *` |
> | `CUdeviceptr` (in `wg_batch_device_t`) | `uint64_t` |
> | `char *` output buffers | `uint8_t *` |
>
> To use the unprefixed constant names, add a shim after including the header, for example `#define WG_SUCCESS wg_WG_SUCCESS` (as `tests/test_device_enumeration.c` does). The listing below shows the unprefixed names for readability.

```c
#ifndef WORDLIST_GENERATOR_H
#define WORDLIST_GENERATOR_H

#include <stddef.h>
#include <stdint.h>
#include <cuda.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ===========================================================================
 * Types and Constants
 * ===========================================================================
 */

/**
 * Opaque handle to wordlist generator instance
 */
typedef struct WordlistGenerator* wg_handle_t;

/**
 * Output format modes
 */
typedef enum {
    WG_FORMAT_NEWLINES = 0,     /**< Each word terminated by '\n' */
    WG_FORMAT_FIXED_WIDTH = 1,  /**< Fixed-width, null-padded */
    WG_FORMAT_PACKED = 2,       /**< No separators, packed */
} wg_output_format_t;

/**
 * Error codes
 */
typedef enum {
    WG_SUCCESS = 0,              /**< Operation successful */
    WG_ERROR_INVALID_HANDLE = -1,/**< NULL or invalid handle */
    WG_ERROR_INVALID_PARAM = -2, /**< Invalid parameter */
    WG_ERROR_CUDA = -3,          /**< CUDA runtime error */
    WG_ERROR_OUT_OF_MEMORY = -4, /**< Allocation failed */
    WG_ERROR_NOT_CONFIGURED = -5,/**< Generator not configured */
    WG_ERROR_BUFFER_TOO_SMALL = -6,/**< Output buffer too small */
    WG_ERROR_KEYSPACE_OVERFLOW = -7,/**< Reserved: no function returns it */
} wg_error_t;

/**
 * Device batch result
 */
typedef struct {
    CUdeviceptr data;           /**< Device pointer to candidates */
    uint64_t count;             /**< Number of candidates */
    size_t word_length;         /**< Length of each word (chars) */
    size_t stride;              /**< Bytes between word starts */
    size_t total_bytes;         /**< Total buffer size */
    wg_output_format_t format;  /**< Format used */
} wg_batch_device_t;

/*
 * ===========================================================================
 * Initialization and Teardown
 * ===========================================================================
 */

/**
 * Create a new wordlist generator instance
 *
 * @param ctx CUDA context to use (NULL = create new context)
 * @param device_id CUDA device ID (0 to wg_get_device_count() - 1); ignored if ctx is provided
 * @return Generator handle, or NULL on error
 *
 * @note If ctx is NULL, library creates and owns a context on device_id; it stays current on the calling thread
 * @note That context is pushed on the calling thread's context stack, and wg_destroy removes it from there only when called on that thread while it is the current (top) context
 * @note Such a generator must be destroyed on the thread that created it, while its context is current there: pop any context pushed after it first, and destroy several such generators in reverse order of creation
 * @note Otherwise the destroyed context stays on the creating thread's stack, and once it is current again, driver calls fail with CUDA_ERROR_CONTEXT_IS_DESTROYED
 * @note A caller that cannot guarantee this pops the context itself (cuCtxPopCurrent) right after wg_create
 * @note If ctx is NULL and device_id is invalid, returns NULL (see wg_get_error)
 * @note If ctx is provided, device_id is ignored and the device is taken from ctx
 * @note If ctx is provided, caller must keep context alive; the library never destroys it
 * @note If ctx is provided, batches are allocated in ctx and the caller's current context is restored after each call
 *
 * Example:
 *   wg_handle_t gen = wg_create(NULL, 0);
 *   if (!gen) {
 *       fprintf(stderr, "Failed to create generator\n");
 *       return -1;
 *   }
 */
wg_handle_t wg_create(CUcontext ctx, int device_id);

/**
 * Destroy generator and free all resources
 *
 * @param gen Generator handle
 *
 * @note Safe to call with NULL handle (no-op)
 * @note Automatically frees all device memory
 * @note If library created context, destroys it; a context provided by the caller is never destroyed
 * @note Unless the caller popped a library-created context right after wg_create, call wg_destroy on the thread that created the generator, while that context is current there (see wg_create)
 *
 * Example:
 *   wg_destroy(gen);
 */
void wg_destroy(wg_handle_t gen);

/*
 * ===========================================================================
 * Configuration
 * ===========================================================================
 */

/**
 * Define a charset for use in masks
 *
 * @param gen Generator handle
 * @param charset_id Charset identifier (1-255)
 * @param chars Null-terminated string of characters
 * @param len Number of bytes in chars (1 to 512)
 * @return WG_SUCCESS or error code
 *
 * @note charset_id must be unique and non-zero
 * @note The charsets a mask uses, each counted once, may hold at most 512
 *       bytes in total; above that, generation returns WG_ERROR_INVALID_PARAM
 * @note String is copied; caller retains ownership
 *
 * Example:
 *   wg_set_charset(gen, 1, "abcdefghijklmnopqrstuvwxyz", 26);
 *   wg_set_charset(gen, 2, "0123456789", 10);
 */
int wg_set_charset(
    wg_handle_t gen,
    int charset_id,
    const char* chars,
    size_t len
);

/**
 * Set the mask pattern
 *
 * @param gen Generator handle
 * @param mask Array of charset IDs
 * @param length Number of positions (word length)
 * @return WG_SUCCESS or error code
 *
 * @note All charset IDs must be previously defined
 * @note Maximum word length: 32 characters
 * @note Array is copied; caller retains ownership
 *
 * Example:
 *   int mask[] = {1, 1, 1, 1, 2, 2, 2, 2};  // "aaaa1234"
 *   wg_set_mask(gen, mask, 8);
 */
int wg_set_mask(
    wg_handle_t gen,
    const int* mask,
    int length
);

/**
 * Set output format mode
 *
 * @param gen Generator handle
 * @param format Output format
 * @return WG_SUCCESS or error code
 *
 * @note Default format is WG_FORMAT_NEWLINES
 * @note Format affects stride and buffer size calculations
 *
 * Example:
 *   wg_set_format(gen, WG_FORMAT_FIXED_WIDTH);
 */
int wg_set_format(
    wg_handle_t gen,
    wg_output_format_t format
);

/*
 * ===========================================================================
 * Keyspace Information
 * ===========================================================================
 */

/**
 * Get total keyspace size
 *
 * @param gen Generator handle
 * @return Number of possible candidates, or 0 on error
 *
 * @note Returns 0 if generator not configured
 * @note May overflow for very large keyspaces
 *
 * Example:
 *   uint64_t total = wg_keyspace_size(gen);
 *   printf("Keyspace: %llu candidates\n", total);
 */
uint64_t wg_keyspace_size(wg_handle_t gen);

/**
 * Calculate required buffer size for host generation
 *
 * @param gen Generator handle
 * @param count Number of candidates
 * @return Required buffer size in bytes, or 0 on error
 *
 * @note Accounts for current output format
 * @note Always returns size for worst-case alignment
 *
 * Example:
 *   size_t size = wg_calculate_buffer_size(gen, 1000000);
 *   char* buffer = malloc(size);
 */
size_t wg_calculate_buffer_size(
    wg_handle_t gen,
    uint64_t count
);

/*
 * ===========================================================================
 * Generation: Device Memory (Zero-Copy)
 * ===========================================================================
 */

/**
 * Generate batch in GPU memory (zero-copy)
 *
 * Candidates remain on GPU for direct consumption by hash kernels.
 * Device pointer is valid until next generation or wg_destroy().
 *
 * @param gen Generator handle
 * @param start_idx Starting index in keyspace
 * @param count Number of candidates to generate
 * @param batch [out] Batch result info
 * @return WG_SUCCESS or error code
 *
 * @note Caller must NOT free device pointer
 * @note Device pointer invalidated on next generation
 * @note The range is not checked against the keyspace: an index past the end
 *       wraps around (word i is the word at (start_idx + i) % keyspace) and
 *       the call returns WG_SUCCESS. This holds while start_idx+count is at
 *       most 2^64; beyond that the 64-bit index itself wraps first. Limit
 *       the range with wg_keyspace_size() to avoid repeated candidates
 * @note A count of 0 returns WG_SUCCESS with an empty batch: data is 0 and
 *       total_bytes is 0, and nothing needs to be freed
 *
 * Example:
 *   wg_batch_device_t batch;
 *   if (wg_generate_batch_device(gen, 0, 100000000, &batch) == WG_SUCCESS) {
 *       // Use batch.data in your GPU kernel
 *       my_hash_kernel<<<grid, block>>>((const char*)batch.data, ...);
 *   }
 */
int wg_generate_batch_device(
    wg_handle_t gen,
    uint64_t start_idx,
    uint64_t count,
    wg_batch_device_t* batch
);

/**
 * Free device batch (optional)
 *
 * Releases device memory early if you're done with it.
 * Not required - automatically freed on next generation or destroy.
 *
 * @param gen Generator handle
 * @param batch Batch to free
 *
 * @note Safe to call multiple times (idempotent)
 * @note batch->data set to 0 after freeing
 *
 * Example:
 *   wg_free_batch_device(gen, &batch);
 */
void wg_free_batch_device(
    wg_handle_t gen,
    wg_batch_device_t* batch
);

/*
 * ===========================================================================
 * Generation: Host Memory (Copy)
 * ===========================================================================
 */

/**
 * Generate batch and copy to host memory
 *
 * @param gen Generator handle
 * @param start_idx Starting index in keyspace
 * @param count Number of candidates to generate
 * @param output_buffer Pre-allocated host buffer
 * @param buffer_size Size of output buffer in bytes
 * @return Number of bytes written, or negative error code
 *
 * @note Buffer must be allocated by caller
 * @note Use wg_calculate_buffer_size() to get required size
 * @note Returns WG_ERROR_BUFFER_TOO_SMALL if buffer too small
 * @note A count of 0 returns 0 and writes nothing
 * @note The range is not checked, see wg_generate_batch_device()
 *
 * Example:
 *   size_t size = wg_calculate_buffer_size(gen, 1000000);
 *   char* buffer = malloc(size);
 *   ssize_t bytes = wg_generate_batch_host(gen, 0, 1000000, buffer, size);
 *   if (bytes < 0) {
 *       fprintf(stderr, "Generation failed: %d\n", (int)bytes);
 *   }
 */
ssize_t wg_generate_batch_host(
    wg_handle_t gen,
    uint64_t start_idx,
    uint64_t count,
    char* output_buffer,
    size_t buffer_size
);

/*
 * ===========================================================================
 * Streaming API (Advanced)
 * ===========================================================================
 */

/**
 * Generate batch using CUDA stream (async)
 *
 * Allows overlapping generation with other GPU operations.
 * Kernel launch returns immediately; use cuStreamSynchronize()
 * to wait for completion.
 *
 * @param gen Generator handle
 * @param stream CUDA stream for async execution
 * @param start_idx Starting index in keyspace
 * @param count Number of candidates to generate
 * @param batch [out] Batch result info
 * @return WG_SUCCESS or error code
 *
 * @note Caller must synchronize stream before using batch.data
 * @note Device pointer lifetime same as wg_generate_batch_device()
 * @note The range is not checked, see wg_generate_batch_device()
 * @note A count of 0 returns WG_SUCCESS with an empty batch: data is 0 and
 *       total_bytes is 0, and nothing needs to be freed
 *
 * Example:
 *   CUstream stream;
 *   cuStreamCreate(&stream, 0);
 *
 *   wg_batch_device_t batch;
 *   wg_generate_batch_stream(gen, stream, 0, 100000000, &batch);
 *
 *   // Do other work...
 *
 *   cuStreamSynchronize(stream);  // Wait for generation
 *   // Now batch.data is valid
 */
int wg_generate_batch_stream(
    wg_handle_t gen,
    CUstream stream,
    uint64_t start_idx,
    uint64_t count,
    wg_batch_device_t* batch
);

/*
 * ===========================================================================
 * Error Handling
 * ===========================================================================
 */

/**
 * Get last error message for this thread
 *
 * @param gen Ignored; multi-GPU callers pass NULL
 * @return NUL-terminated error message, or NULL if no error
 *
 * @note Thread-local error storage
 * @note The string is owned by the library (do not free it) and stays valid
 *       until the next call on the same thread that sets an error, or until
 *       that thread exits. Do not pass it to another thread
 * @note Safe to call with NULL handle
 *
 * Example:
 *   if (wg_set_charset(gen, 1, "abc", 3) != WG_SUCCESS) {
 *       fprintf(stderr, "Error: %s\n", wg_get_error(gen));
 *   }
 */
const char* wg_get_error(wg_handle_t gen);

/*
 * ===========================================================================
 * Utility Functions
 * ===========================================================================
 */

/**
 * Get library version
 *
 * @return Static NUL-terminated string; never NULL, do not free
 *
 * @note The string is the library's crate version (`version` in `Cargo.toml`) at build time
 *
 * Example:
 *   printf("libgpu_scatter_gather v%s\n", wg_get_version());
 */
const char* wg_get_version(void);

/**
 * Check if CUDA is available
 *
 * @return 1 if CUDA available, 0 otherwise
 *
 * Example:
 *   if (!wg_cuda_available()) {
 *       fprintf(stderr, "CUDA not available\n");
 *       return -1;
 *   }
 */
int wg_cuda_available(void);

/**
 * Get number of CUDA devices
 *
 * @return Number of CUDA devices, or -1 on error
 *
 * Example:
 *   int num_gpus = wg_get_device_count();
 *   printf("Found %d GPUs\n", num_gpus);
 */
int wg_get_device_count(void);

/**
 * Get device information
 *
 * Retrieves detailed information about a specific CUDA device.
 *
 * @param device_id         Device index (0 to wg_get_device_count() - 1)
 * @param name_out          [out] Buffer for device name (at least 256 bytes)
 * @param compute_cap_major_out [out] Major compute capability
 * @param compute_cap_minor_out [out] Minor compute capability
 * @param total_memory_out  [out] Total device memory in bytes
 *
 * @return WG_SUCCESS or error code
 *
 * Example:
 *   int count = wg_get_device_count();
 *   for (int i = 0; i < count; i++) {
 *       char name[256];
 *       int32_t major, minor;
 *       uint64_t memory;
 *
 *       if (wg_get_device_info(i, name, &major, &minor, &memory) == WG_SUCCESS) {
 *           // PRId32 and PRIu64 come from <inttypes.h>
 *           printf("Device %d: %s (sm_%" PRId32 "%" PRId32 ", %" PRIu64 " MB)\n",
 *                  i, name, major, minor, memory / (1024*1024));
 *       }
 *   }
 */
int wg_get_device_info(
    int device_id,
    char* name_out,
    int32_t* compute_cap_major_out,
    int32_t* compute_cap_minor_out,
    uint64_t* total_memory_out
);

#ifdef __cplusplus
}
#endif

#endif /* WORDLIST_GENERATOR_H */
```

---

## API Usage Patterns

### Pattern 1: Minimal Usage (Host Memory)

```c
#include <wordlist_generator.h>
#include <stdio.h>
#include <stdlib.h>

int main() {
    // 1. Create generator
    wg_handle_t gen = wg_create(NULL, 0);
    if (!gen) {
        fprintf(stderr, "Failed to create generator\n");
        return 1;
    }

    // 2. Configure
    wg_set_charset(gen, 1, "abc", 3);
    int mask[] = {1, 1, 1, 1};
    wg_set_mask(gen, mask, 4);

    // 3. Generate
    uint64_t count = 1000;
    size_t size = wg_calculate_buffer_size(gen, count);
    char* buffer = malloc(size);

    ssize_t bytes = wg_generate_batch_host(gen, 0, count, buffer, size);
    if (bytes < 0) {
        fprintf(stderr, "Error: %s\n", wg_get_error(gen));
        free(buffer);
        wg_destroy(gen);
        return 1;
    }

    // 4. Process
    printf("Generated %zd bytes:\n%.*s\n", bytes, (int)bytes, buffer);

    // 5. Cleanup
    free(buffer);
    wg_destroy(gen);
    return 0;
}
```

### Pattern 2: Zero-Copy GPU Integration

```c
#include <wordlist_generator.h>
#include <cuda.h>

// Your hash kernel
__global__ void hash_md5_kernel(
    const char* candidates,
    size_t stride,
    uint64_t count,
    unsigned char* hashes_out
) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    const char* word = candidates + (tid * stride);
    // Hash word, store in hashes_out[tid * 16]
}

int main() {
    // Initialize CUDA
    cuInit(0);
    CUdevice device;
    CUcontext context;
    cuDeviceGet(&device, 0);
    cuDevicePrimaryCtxRetain(&context, device);
    cuCtxSetCurrent(context);

    // Create generator with existing context
    wg_handle_t gen = wg_create(context, 0);

    // Configure
    wg_set_charset(gen, 1, "abcdefghijklmnopqrstuvwxyz0123456789", 36);
    int mask[] = {1,1,1,1,1,1,1,1};
    wg_set_mask(gen, mask, 8);
    wg_set_format(gen, WG_FORMAT_FIXED_WIDTH);

    // Allocate hash output
    CUdeviceptr d_hashes;
    cuMemAlloc(&d_hashes, 100000000 * 16);

    // Generate on GPU (batch.data lives in `context`, the context passed to wg_create)
    wg_batch_device_t batch;
    wg_generate_batch_device(gen, 0, 100000000, &batch);

    // Hash on GPU (zero-copy!)
    dim3 block(256);
    dim3 grid((batch.count + 255) / 256);
    hash_md5_kernel<<<grid, block>>>(
        (const char*)batch.data,
        batch.stride,
        batch.count,
        (unsigned char*)d_hashes
    );

    // Check hashes, etc.
    // ...

    cuMemFree(d_hashes);
    wg_destroy(gen);
    cuDevicePrimaryCtxRelease(device);
    return 0;
}
```

### Pattern 3: Multi-GPU Distributed

```c
#include <wordlist_generator.h>
#include <omp.h>

int main() {
    int num_gpus = wg_get_device_count();
    uint64_t keyspace = 36ULL * 36 * 36 * 36 * 36 * 36 * 36 * 36;
    uint64_t per_gpu = keyspace / num_gpus;

    #pragma omp parallel num_threads(num_gpus)
    {
        int gpu_id = omp_get_thread_num();

        // Each thread gets its own generator
        wg_handle_t gen = wg_create(NULL, gpu_id);

        // Configure (same for all)
        wg_set_charset(gen, 1, "abcdefghijklmnopqrstuvwxyz0123456789", 36);
        int mask[] = {1,1,1,1,1,1,1,1};
        wg_set_mask(gen, mask, 8);

        // Each GPU works on its partition
        uint64_t start = gpu_id * per_gpu;

        wg_batch_device_t batch;
        wg_generate_batch_device(gen, start, per_gpu, &batch);

        // Process on this GPU
        process_batch(gpu_id, &batch);

        wg_destroy(gen);
    }

    return 0;
}
```

---

## Error Handling Best Practices

### Always Check Return Values

```c
// BAD
wg_set_charset(gen, 1, "abc", 3);
wg_set_mask(gen, mask, 4);

// GOOD
if (wg_set_charset(gen, 1, "abc", 3) != WG_SUCCESS) {
    fprintf(stderr, "Error: %s\n", wg_get_error(gen));
    wg_destroy(gen);
    return 1;
}
if (wg_set_mask(gen, mask, 4) != WG_SUCCESS) {
    fprintf(stderr, "Error: %s\n", wg_get_error(gen));
    wg_destroy(gen);
    return 1;
}
```

### Cleanup on Error

```c
wg_handle_t gen = wg_create(NULL, 0);
char* buffer = NULL;

if (!gen) goto error;

if (wg_set_charset(gen, 1, "abc", 3) != WG_SUCCESS) goto error;

size_t size = wg_calculate_buffer_size(gen, 1000);
buffer = malloc(size);
if (!buffer) goto error;

// ... success path ...

free(buffer);
wg_destroy(gen);
return 0;

error:
    fprintf(stderr, "Error: %s\n", wg_get_error(gen));
    free(buffer);
    wg_destroy(gen);
    return 1;
```

---

## Thread Safety

### Rules

1. **Handle creation/destruction**: Not thread-safe
   - Create one handle per thread
   - Or protect with mutex

2. **Configuration**: Not thread-safe
   - Configure before multi-threading
   - Or protect with mutex

3. **Generation**: Thread-safe (different handles)
   - Multiple threads can generate simultaneously
   - Each must use its own handle

4. **Error messages**: Thread-local
   - Each thread has its own error buffer

### Multi-Threaded Example

```c
#include <pthread.h>

void* worker_thread(void* arg) {
    int thread_id = *(int*)arg;

    // Each thread creates its own generator
    wg_handle_t gen = wg_create(NULL, 0);

    // Configure (safe because handle is thread-local)
    wg_set_charset(gen, 1, "abc", 3);
    int mask[] = {1, 1, 1, 1};
    wg_set_mask(gen, mask, 4);

    // Generate (safe because handle is thread-local)
    wg_batch_device_t batch;
    wg_generate_batch_device(gen, thread_id * 1000000, 1000000, &batch);

    // Process...

    wg_destroy(gen);
    return NULL;
}

int main() {
    pthread_t threads[4];
    int thread_ids[4] = {0, 1, 2, 3};

    for (int i = 0; i < 4; i++) {
        pthread_create(&threads[i], NULL, worker_thread, &thread_ids[i]);
    }

    for (int i = 0; i < 4; i++) {
        pthread_join(threads[i], NULL);
    }

    return 0;
}
```

---

## Memory Management

### Device Memory Lifetime

```c
wg_batch_device_t batch1, batch2;

// Generate batch 1
wg_generate_batch_device(gen, 0, 1000, &batch1);
// batch1.data is valid

// Generate batch 2
wg_generate_batch_device(gen, 1000, 1000, &batch2);
// batch1.data is now INVALID (freed automatically)
// batch2.data is valid

// Destroy generator
wg_destroy(gen);
// batch2.data is now INVALID (freed automatically)
```

### Host Memory Ownership

```c
// Caller allocates
char* buffer = malloc(1000000);

// Library writes to it
wg_generate_batch_host(gen, 0, 10000, buffer, 1000000);

// Caller frees
free(buffer);
```

---

## Performance Tuning

### Batch Size Selection

```c
// Too small: Kernel launch overhead dominates
wg_generate_batch_device(gen, 0, 1000, &batch);  // BAD: 1K candidates

// Too large: May exhaust GPU memory
wg_generate_batch_device(gen, 0, 10000000000, &batch);  // BAD: 10B candidates

// Optimal: 10M - 100M candidates per batch
wg_generate_batch_device(gen, 0, 100000000, &batch);  // GOOD: 100M candidates
```

### Output Format Selection

```c
// Use FIXED_WIDTH for hash kernels (aligned access)
wg_set_format(gen, WG_FORMAT_FIXED_WIDTH);

// Use NEWLINES for file output / piping
wg_set_format(gen, WG_FORMAT_NEWLINES);

// Use PACKED for maximum throughput
wg_set_format(gen, WG_FORMAT_PACKED);
```

---

## Build and Linking

### CMake Example

```cmake
cmake_minimum_required(VERSION 3.17)
project(my_cracker C)

# Provides CUDA::cuda_driver (libcuda and the include directory of cuda.h)
find_package(CUDAToolkit REQUIRED)

set(WG_ROOT /path/to/gpu-scatter-gather)
find_library(WG_LIBRARY gpu_scatter_gather
    PATHS ${WG_ROOT}/target/release
    NO_DEFAULT_PATH REQUIRED)

add_executable(my_cracker main.c)

target_link_libraries(my_cracker
    ${WG_LIBRARY}
    CUDA::cuda_driver
)

target_include_directories(my_cracker PRIVATE
    ${WG_ROOT}/include
)
```

### Manual Compilation

```bash
# Compile your code
# (wordlist_generator.h includes <cuda.h>; CUDA_PATH is the toolkit root)
gcc -c main.c -I/path/to/gpu-scatter-gather/include \
    -I"${CUDA_PATH:-/usr/local/cuda}/include"

# Link with library
gcc main.o -o my_cracker \
    -L/path/to/gpu-scatter-gather/target/release \
    -lgpu_scatter_gather \
    -lcuda \
    -Wl,-rpath,/path/to/gpu-scatter-gather/target/release
```

---

## Multi-GPU API

**Version**: 1.1.0
**Status**: ✅ Production Ready (v1.1.0)

The multi-GPU API provides a simplified interface for utilizing multiple GPUs in parallel for wordlist generation, with automatic workload partitioning and result aggregation.

### Overview

The multi-GPU API automatically:
- Detects and initializes all available CUDA devices
- Partitions keyspace evenly across GPUs
- Launches parallel generation threads
- Aggregates results in correct order

**Key Benefits:**
- **90-95% scaling efficiency** (minimal overhead)
- **Automatic load balancing** across GPUs
- **Thread-safe** parallel execution
- **Simplified API** - no manual partitioning required

### Multi-GPU Types

```c
/**
 * Opaque handle to multi-GPU generator
 */
typedef struct MultiGpuGenerator* wg_multigpu_handle_t;
```

### Multi-GPU Errors

The multi-GPU functions report errors through the same `wg_get_error()`. It takes a single-GPU handle type and ignores the argument, so pass `NULL`; passing a multi-GPU handle is an incompatible pointer type.

```c
if (wg_multigpu_set_mask(gen, mask, 8) != WG_SUCCESS) {
    fprintf(stderr, "Error: %s\n", wg_get_error(NULL));
}
```

### Multi-GPU Functions

#### wg_multigpu_create

Create multi-GPU generator using all available devices.

```c
wg_multigpu_handle_t wg_multigpu_create(void);
```

**Returns:**
- Generator handle on success
- `NULL` on error (no CUDA devices available)

**Current context:**
- The calling thread's current CUDA context is the same after the call as before it. The generator's contexts are never left current.

**Example:**
```c
wg_multigpu_handle_t gen = wg_multigpu_create();
if (!gen) {
    fprintf(stderr, "Failed to create multi-GPU generator\n");
    return -1;
}
```

---

#### wg_multigpu_create_with_devices

Create multi-GPU generator using specific devices.

```c
wg_multigpu_handle_t wg_multigpu_create_with_devices(
    const int32_t* device_ids,
    int32_t num_devices
);
```

**Parameters:**
- `device_ids`: Array of device IDs to use (e.g., `{0, 1, 2}`)
- `num_devices`: Number of devices in array

**Returns:**
- Generator handle on success
- `NULL` on error

**Current context:**
- The calling thread's current CUDA context is the same after the call as before it. The generator's contexts are never left current.

**Example:**
```c
// Use only GPUs 0 and 2
int devices[] = {0, 2};
wg_multigpu_handle_t gen = wg_multigpu_create_with_devices(devices, 2);
```

---

#### wg_multigpu_set_charset

Define a charset for multi-GPU generator.

```c
int32_t wg_multigpu_set_charset(
    wg_multigpu_handle_t gen,
    int32_t charset_id,
    const char* chars,
    size_t len
);
```

**Parameters:**
- `gen`: Multi-GPU generator handle
- `charset_id`: Identifier (1-255)
- `chars`: Character array
- `len`: Length of array

**Returns:** `WG_SUCCESS` or error code

The charsets a mask uses, each counted once, may hold at most 512 bytes in
total. Above that, `wg_multigpu_generate` returns `WG_ERROR_INVALID_PARAM`.

---

#### wg_multigpu_set_mask

Set mask pattern for multi-GPU generator.

```c
int32_t wg_multigpu_set_mask(
    wg_multigpu_handle_t gen,
    const int32_t* mask,
    int32_t length
);
```

**Parameters:**
- `gen`: Multi-GPU generator handle
- `mask`: Array of charset IDs
- `length`: Mask length (word length)

**Returns:** `WG_SUCCESS` or error code

---

#### wg_multigpu_set_format

Set output format for multi-GPU generator.

```c
int32_t wg_multigpu_set_format(
    wg_multigpu_handle_t gen,
    int32_t format
);
```

**Parameters:**
- `gen`: Multi-GPU generator handle
- `format`: Output format (`WG_FORMAT_NEWLINES`, `WG_FORMAT_FIXED_WIDTH`, or `WG_FORMAT_PACKED`)

**Returns:** `WG_SUCCESS` or error code

---

#### wg_multigpu_generate

Generate batch using multiple GPUs.

```c
ssize_t wg_multigpu_generate(
    wg_multigpu_handle_t gen,
    uint64_t start_idx,
    uint64_t count,
    uint8_t* output_buffer,
    size_t buffer_size
);
```

**Parameters:**
- `gen`: Multi-GPU generator handle
- `start_idx`: Starting keyspace index
- `count`: Number of words to generate
- `output_buffer`: Output buffer (caller-allocated)
- `buffer_size`: Size of buffer in bytes

**Returns:**
- Number of bytes written on success
- Negative error code on failure
- `WG_ERROR_CUDA` if the output of `count` words exceeds the per-call limit (see Notes) and the buffer is large enough for it; `wg_get_error()` names the cause

**Notes:**
- The output of one call, for all GPUs together, is limited to 1 000 000 000 bytes, whatever `buffer_size` is. The output is `count` × bytes per word: word length + 1 for `WG_FORMAT_NEWLINES` and `WG_FORMAT_FIXED_WIDTH`, word length for `WG_FORMAT_PACKED`
- A larger `count` generates nothing. If `buffer_size` is also too small for `count`, the call returns `WG_ERROR_BUFFER_TOO_SMALL` instead of `WG_ERROR_CUDA`
- Split larger ranges into several calls, advancing `start_idx` by the `count` of each call
- The range is not checked against the keyspace, see `wg_generate_batch_device`
- Automatically partitions work across GPUs
- Each GPU processes roughly `count / num_gpus` words
- Results aggregated in correct order
- Thread-safe parallel execution

---

#### wg_multigpu_get_device_count

Get number of GPUs being used.

```c
int32_t wg_multigpu_get_device_count(wg_multigpu_handle_t gen);
```

**Parameters:**
- `gen`: Multi-GPU generator handle

**Returns:**
- Number of GPUs (>= 1)
- `-1` on error

---

#### wg_multigpu_destroy

Destroy multi-GPU generator and free resources.

```c
void wg_multigpu_destroy(wg_multigpu_handle_t gen);
```

**Parameters:**
- `gen`: Multi-GPU generator handle (safe to pass `NULL`)

**Notes:**
- Frees all GPU contexts
- May be called on any thread, whatever CUDA context is current there; the current context of that thread is not changed
- Always call before exit

---

### Multi-GPU Usage Example

```c
#include <wordlist_generator.h>
#include <stdio.h>
#include <stdlib.h>

int main() {
    // Create multi-GPU generator (uses all GPUs)
    wg_multigpu_handle_t gen = wg_multigpu_create();
    if (!gen) {
        fprintf(stderr, "No CUDA devices available\n");
        return 1;
    }

    printf("Using %d GPU(s)\n", wg_multigpu_get_device_count(gen));

    // Configure charsets
    wg_multigpu_set_charset(gen, 1, "abcdefghijklmnopqrstuvwxyz", 26);
    wg_multigpu_set_charset(gen, 2, "0123456789", 10);

    // Set mask: ?1?1?1?1?2?2?2?2 (4 letters + 4 digits)
    int mask[] = {1, 1, 1, 1, 2, 2, 2, 2};
    wg_multigpu_set_mask(gen, mask, 8);

    // Use packed format for maximum throughput
    wg_multigpu_set_format(gen, WG_FORMAT_PACKED);

    // Generate 100M words
    uint64_t batch_size = 100000000;
    size_t buffer_size = batch_size * 8;  // 8 bytes per word (packed)
    uint8_t* buffer = malloc(buffer_size);

    printf("Generating %llu words...\n", (unsigned long long)batch_size);

    ssize_t bytes = wg_multigpu_generate(gen, 0, batch_size, buffer, buffer_size);
    if (bytes < 0) {
        fprintf(stderr, "Generation failed with code %zd\n", bytes);
        free(buffer);
        wg_multigpu_destroy(gen);
        return 1;
    }

    printf("Generated %zd bytes\n", bytes);

    // Process output...
    // (write to file, pipe to cracker, etc.)

    free(buffer);
    wg_multigpu_destroy(gen);
    return 0;
}
```

### Multi-GPU Performance

**Expected Scaling Efficiency:**
- 2 GPUs: 90-95% efficiency (1.8-1.9× speedup)
- 4 GPUs: 90-95% efficiency (3.6-3.8× speedup)
- 8 GPUs: 85-90% efficiency (6.8-7.2× speedup)

**Overhead Sources:**
- Context switching: ~1-2%
- Output aggregation: ~1-3%
- Thread synchronization: ~1%
- Load imbalance: ~2-5%
- **Total: 5-11% overhead**

**Benchmark Results:**
See `docs/benchmarking/MULTI_GPU_RESULTS.md` for detailed performance measurements.

### Multi-GPU Best Practices

#### 1. Use Large Batch Sizes

```c
// BAD: Small batches don't saturate multiple GPUs
wg_multigpu_generate(gen, 0, 1000000, buffer, buf_size);  // 1M words

// GOOD: Large batches maximize parallelism
wg_multigpu_generate(gen, 0, 100000000, buffer, buf_size);  // 100M words
```

**Recommendation:** Use batch sizes of at least 10M words per GPU where the limit allows it. The limit of 1 000 000 000 output bytes per call for all GPUs together (see `wg_multigpu_generate`) takes precedence: with many GPUs or long words, a batch within it can be less than 10M words per GPU. For example, one call returns at most 83 333 333 words of 12 characters in packed format.

#### 2. Prefer Packed Format

```c
// Packed format maximizes throughput
wg_multigpu_set_format(gen, WG_FORMAT_PACKED);
```

**Why:** Eliminates separator overhead, reduces memory bandwidth requirements.

#### 3. Select Specific GPUs (Optional)

```c
// Use only high-end GPUs (skip integrated GPU)
int devices[] = {1, 2};  // Skip device 0 (integrated)
wg_multigpu_handle_t gen = wg_multigpu_create_with_devices(devices, 2);
```

#### 4. Check Device Count

```c
wg_multigpu_handle_t gen = wg_multigpu_create();
int num_gpus = wg_multigpu_get_device_count(gen);

if (num_gpus < 2) {
    printf("Warning: Multi-GPU API used with %d GPU(s)\n", num_gpus);
    // Consider using single-GPU API instead
}
```

### Multi-GPU vs Single-GPU API

| Feature | Single-GPU API | Multi-GPU API |
|---------|---------------|---------------|
| **Device Selection** | Manual (`wg_create(NULL, device_id)`) | Automatic or explicit list |
| **Workload Partitioning** | Manual | Automatic |
| **Result Aggregation** | Manual | Automatic |
| **Thread Safety** | Single-threaded | Multi-threaded |
| **Use Case** | Fine-grained control | Simplified parallel generation |
| **Overhead** | Minimal (~0%) | Low (~5-11%) |

**When to use Single-GPU API:**
- Advanced use cases requiring per-GPU control
- Custom workload distribution algorithms
- Direct GPU-to-GPU communication
- Zero-copy device pointer API needed

**When to use Multi-GPU API:**
- Standard wordlist generation
- Maximum throughput with minimal code
- Automatic scaling across GPUs
- Simplified integration

---

**End of C API Specification**
