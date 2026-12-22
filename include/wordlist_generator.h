/* libgpu_scatter_gather - Auto-generated C API */

#ifndef WORDLIST_GENERATOR_H
#define WORDLIST_GENERATOR_H

/* WARNING: Auto-generated from src/ffi.rs - DO NOT EDIT */

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <cuda.h>

#define wg_WG_SUCCESS 0

#define wg_WG_ERROR_INVALID_HANDLE -1

#define wg_WG_ERROR_INVALID_PARAM -2

#define wg_WG_ERROR_CUDA -3

#define wg_WG_ERROR_OUT_OF_MEMORY -4

#define wg_WG_ERROR_NOT_CONFIGURED -5

#define wg_WG_ERROR_BUFFER_TOO_SMALL -6

#define wg_WG_ERROR_KEYSPACE_OVERFLOW -7

#define wg_WG_FORMAT_NEWLINES 0

#define wg_WG_FORMAT_FIXED_WIDTH 1

#define wg_WG_FORMAT_PACKED 2

/**
 * Opaque handle to wordlist generator (exported to C)
 */
typedef struct wg_WordlistGenerator {
    uint8_t _private[0];
} wg_WordlistGenerator;

/**
 * Device batch result (zero-copy GPU memory access)
 *
 * Contains a GPU device pointer for direct kernel-to-kernel data passing.
 * Memory is automatically freed on next generation or wg_destroy().
 */
typedef struct wg_BatchDevice {
    /**
     * Device pointer to candidates (CUdeviceptr)
     */
    uint64_t data;
    /**
     * Number of candidates generated
     */
    uint64_t count;
    /**
     * Length of each word in characters
     */
    uintptr_t word_length;
    /**
     * Bytes between word starts (stride)
     */
    uintptr_t stride;
    /**
     * Total buffer size in bytes
     */
    uintptr_t total_bytes;
    /**
     * Output format used (wg_WG_FORMAT_*)
     */
    int32_t format;
} wg_BatchDevice;

/**
 * Opaque handle to multi-GPU wordlist generator (exported to C)
 */
typedef struct wg_MultiGpuGenerator {
    uint8_t _private[0];
} wg_MultiGpuGenerator;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Create a new wordlist generator
 *
 * # Arguments
 * * `ctx` - CUDA context (NULL to create a new one, non-NULL to use an existing one)
 * * `device_id` - CUDA device ID (0 to `wg_get_device_count() - 1`); ignored if `ctx` is provided
 *
 * With `ctx` NULL the generator creates and owns a context on `device_id`.
 * An invalid `device_id` returns NULL and sets the error (see `wg_get_error`).
 * The new context stays current on the calling thread.
 *
 * It is pushed on the calling thread's context stack, and `wg_destroy` removes
 * it from there only when called on that thread while it is the current (top)
 * context. Such a generator must therefore be destroyed on the thread that
 * created it, while its context is current there: pop any context pushed after
 * it first, and destroy several such generators in reverse order of creation.
 * Otherwise the destroyed context stays on the creating thread's stack, and
 * once it is current again, driver calls fail with
 * `CUDA_ERROR_CONTEXT_IS_DESTROYED`.
 * A caller that cannot guarantee this pops the context itself
 * (`cuCtxPopCurrent`) right after `wg_create`.
 *
 * With a non-NULL `ctx` the generator loads its kernels into that context and
 * allocates its batches in it. `ctx` must be a valid `CUcontext` that outlives
 * the generator. The caller's current context is restored after each call,
 * and `wg_destroy` does not destroy `ctx`.
 *
 * # Returns
 * Generator handle, or NULL on error
 */
struct wg_WordlistGenerator *wg_create(void *ctx, int32_t device_id);

/**
 * Destroy generator and free all resources
 *
 * A context that the generator created (`wg_create` with a NULL `ctx`) is
 * destroyed too. Unless the caller popped it right after `wg_create`, call this
 * on the thread that created the generator, while that context is current
 * there (see `wg_create`). A `ctx` provided by the caller is never destroyed.
 *
 * # Safety
 * Safe to call with NULL (no-op)
 */
void wg_destroy(struct wg_WordlistGenerator *gen);

/**
 * Define a charset for use in masks
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `charset_id` - Identifier (1-255)
 * * `chars` - Character array
 * * `len` - Length of character array
 *
 * The charsets a mask uses, each counted once, may hold at most 512 bytes in
 * total. Above that, generation returns `wg_WG_ERROR_INVALID_PARAM`.
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_set_charset(struct wg_WordlistGenerator *gen,
                       int32_t charset_id,
                       const char *chars,
                       uintptr_t len);

/**
 * Set the mask pattern
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `mask` - Array of charset IDs
 * * `length` - Number of positions (word length)
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_set_mask(struct wg_WordlistGenerator *gen, const int32_t *mask, int32_t length);

/**
 * Set output format mode
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `format` - Output format (wg_WG_FORMAT_*)
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_set_format(struct wg_WordlistGenerator *gen, int32_t format);

/**
 * Get total keyspace size
 *
 * # Returns
 * Number of possible candidates, or 0 on error
 */
uint64_t wg_keyspace_size(struct wg_WordlistGenerator *gen);

/**
 * Calculate required buffer size for host generation
 *
 * # Returns
 * Required buffer size in bytes, or 0 on error
 */
uintptr_t wg_calculate_buffer_size(struct wg_WordlistGenerator *gen, uint64_t count);

/**
 * Get last error message for this thread
 *
 * The argument is ignored. Multi-GPU callers pass NULL: a multi-GPU handle
 * has an incompatible pointer type.
 *
 * # Returns
 * NUL-terminated error message string, or NULL if no error. The string is
 * owned by the library (do not free it) and stays valid until the next call
 * on the same thread that sets an error, or until that thread exits. Do not
 * pass it to another thread.
 */
const char *wg_get_error(struct wg_WordlistGenerator *_gen);

/**
 * Generate batch and copy to host memory
 *
 * # Returns
 * Number of bytes written, or negative error code. A `count` of 0 returns 0
 * and writes nothing.
 */
intptr_t wg_generate_batch_host(struct wg_WordlistGenerator *gen,
                                uint64_t start_idx,
                                uint64_t count,
                                uint8_t *output_buffer,
                                uintptr_t buffer_size);

/**
 * Generate batch in GPU memory (zero-copy)
 *
 * This function generates candidates directly in GPU memory without copying to host.
 * The device pointer remains valid until the next generation call or wg_destroy().
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `start_idx` - Starting index in keyspace
 * * `count` - Number of candidates to generate
 * * `batch` - Output structure to fill with device pointer info
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 *
 * A `count` of 0 returns wg_WG_SUCCESS with an empty batch: `data` is 0 and
 * `total_bytes` is 0, and nothing needs to be freed.
 */
int32_t wg_generate_batch_device(struct wg_WordlistGenerator *gen,
                                 uint64_t start_idx,
                                 uint64_t count,
                                 struct wg_BatchDevice *batch);

/**
 * Free device batch memory early (optional)
 *
 * Device memory is automatically freed on next generation or wg_destroy(),
 * but this function allows explicit early cleanup.
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `batch` - Batch to free (data pointer will be set to 0)
 */
void wg_free_batch_device(struct wg_WordlistGenerator *gen, struct wg_BatchDevice *batch);

/**
 * Generate batch using CUDA stream (async)
 *
 * Allows overlapping generation with other GPU operations.
 * Kernel launch returns immediately; use cuStreamSynchronize()
 * to wait for completion.
 *
 * # Arguments
 * * `gen` - Generator handle
 * * `stream` - CUDA stream for async execution (null for default stream)
 * * `start_idx` - Starting index in keyspace
 * * `count` - Number of candidates to generate
 * * `batch` - [out] Batch result info
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 *
 * A `count` of 0 returns wg_WG_SUCCESS with an empty batch: `data` is 0 and
 * `total_bytes` is 0, and nothing needs to be freed.
 *
 * # Safety
 * Caller must synchronize stream before using batch.data.
 * Device pointer lifetime same as wg_generate_batch_device().
 *
 * # Example
 * ```c
 * CUstream stream;
 * cuStreamCreate(&stream, 0);
 *
 * struct wg_BatchDevice batch;
 * wg_generate_batch_stream(gen, stream, 0, 100000000, &batch);
 *
 * // Do other work...
 *
 * cuStreamSynchronize(stream);  // Wait for generation
 * // Now batch.data is valid
 * ```
 */
int32_t wg_generate_batch_stream(struct wg_WordlistGenerator *gen,
                                 CUstream stream,
                                 uint64_t start_idx,
                                 uint64_t count,
                                 struct wg_BatchDevice *batch);

/**
 * Get library version string
 *
 * Returns a static string with the library version.
 * This function never fails and always returns a valid pointer.
 *
 * # Returns
 * Pointer to static NUL-terminated version string: the crate version from
 * `Cargo.toml` at build time (e.g., "1.2.3")
 *
 * # Example
 * ```c
 * const char* version = wg_get_version();
 * printf("Library version: %s\n", version);
 * ```
 */
const char *wg_get_version(void);

/**
 * Check if CUDA is available
 *
 * Attempts to initialize CUDA and check for devices.
 * This function can be called before creating a generator
 * to verify CUDA is available.
 *
 * # Returns
 * 1 if CUDA is available and working, 0 otherwise
 *
 * # Example
 * ```c
 * if (!wg_cuda_available()) {
 *     fprintf(stderr, "CUDA not available\n");
 *     return -1;
 * }
 * // Safe to create generator
 * ```
 */
int32_t wg_cuda_available(void);

/**
 * Get number of CUDA devices
 *
 * Returns the count of CUDA-capable devices in the system.
 * Returns -1 if CUDA is not available or on error.
 *
 * # Returns
 * Number of CUDA devices (>= 0) or -1 on error
 *
 * # Example
 * ```c
 * int count = wg_get_device_count();
 * if (count < 0) {
 *     fprintf(stderr, "CUDA error\n");
 * } else if (count == 0) {
 *     fprintf(stderr, "No CUDA devices found\n");
 * } else {
 *     printf("Found %d CUDA device(s)\n", count);
 * }
 * ```
 */
int32_t wg_get_device_count(void);

/**
 * Get device information
 *
 * Retrieves detailed information about a specific CUDA device.
 *
 * # Arguments
 * * `device_id` - Device index (0 to wg_get_device_count() - 1)
 * * `name_out` - Buffer for device name (at least 256 bytes)
 * * `compute_cap_major_out` - Output for major compute capability
 * * `compute_cap_minor_out` - Output for minor compute capability
 * * `total_memory_out` - Output for total device memory in bytes
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 *
 * # Example
 * ```c
 * int count = wg_get_device_count();
 * for (int i = 0; i < count; i++) {
 *     char name[256];
 *     int32_t major, minor;
 *     uint64_t memory;
 *
 *     if (wg_get_device_info(i, name, &major, &minor, &memory) == wg_WG_SUCCESS) {
 *         // PRId32 and PRIu64 come from <inttypes.h>
 *         printf("Device %d: %s (sm_%" PRId32 "%" PRId32 ", %" PRIu64 " MB)\n",
 *                i, name, major, minor, memory / (1024*1024));
 *     }
 * }
 * ```
 */
int32_t wg_get_device_info(int32_t device_id,
                           char *name_out,
                           int32_t *compute_cap_major_out,
                           int32_t *compute_cap_minor_out,
                           uint64_t *total_memory_out);

/**
 * Create multi-GPU generator using all available devices
 *
 * The calling thread's current CUDA context is the same after the call as
 * before it: the generator's contexts are never left current.
 *
 * # Returns
 * Generator handle, or NULL on error
 */
struct wg_MultiGpuGenerator *wg_multigpu_create(void);

/**
 * Create multi-GPU generator using specific devices
 *
 * # Arguments
 * * `device_ids` - Array of device IDs to use
 * * `num_devices` - Number of devices in array
 *
 * The calling thread's current CUDA context is the same after the call as
 * before it: the generator's contexts are never left current.
 *
 * # Returns
 * Generator handle, or NULL on error
 */
struct wg_MultiGpuGenerator *wg_multigpu_create_with_devices(const int32_t *device_ids,
                                                             int32_t num_devices);

/**
 * Set charset for multi-GPU generator
 *
 * # Arguments
 * * `gen` - Multi-GPU generator handle
 * * `charset_id` - Identifier (1-255)
 * * `chars` - Character array
 * * `len` - Length of character array
 *
 * The charsets a mask uses, each counted once, may hold at most 512 bytes in
 * total. Above that, generation returns `wg_WG_ERROR_INVALID_PARAM`.
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_multigpu_set_charset(struct wg_MultiGpuGenerator *gen,
                                int32_t charset_id,
                                const char *chars,
                                uintptr_t len);

/**
 * Set mask pattern for multi-GPU generator
 *
 * # Arguments
 * * `gen` - Multi-GPU generator handle
 * * `mask` - Array of charset IDs
 * * `length` - Number of positions (word length)
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_multigpu_set_mask(struct wg_MultiGpuGenerator *gen, const int32_t *mask, int32_t length);

/**
 * Set output format for multi-GPU generator
 *
 * # Arguments
 * * `gen` - Multi-GPU generator handle
 * * `format` - Output format (wg_WG_FORMAT_*)
 *
 * # Returns
 * wg_WG_SUCCESS or error code
 */
int32_t wg_multigpu_set_format(struct wg_MultiGpuGenerator *gen, int32_t format);

/**
 * Generate batch using multiple GPUs
 *
 * # Arguments
 * * `gen` - Multi-GPU generator handle
 * * `start_idx` - Starting index in keyspace
 * * `count` - Number of words to generate
 * * `output_buffer` - Output buffer
 * * `buffer_size` - Size of output buffer
 *
 * # Returns
 * Number of bytes written, or negative error code
 *
 * # Batch size limit
 * The output of one call, for all GPUs together, is limited to
 * 1 000 000 000 bytes, whatever `buffer_size` is. The output is `count` times
 * the bytes per word: word length + 1 for wg_WG_FORMAT_NEWLINES and
 * wg_WG_FORMAT_FIXED_WIDTH, word length for wg_WG_FORMAT_PACKED. A larger
 * `count` generates nothing and returns wg_WG_ERROR_CUDA, with the cause in
 * wg_get_error(); if `buffer_size` is also too small for `count`, the call
 * returns wg_WG_ERROR_BUFFER_TOO_SMALL instead. Split larger ranges into
 * several calls.
 */
intptr_t wg_multigpu_generate(struct wg_MultiGpuGenerator *gen,
                              uint64_t start_idx,
                              uint64_t count,
                              uint8_t *output_buffer,
                              uintptr_t buffer_size);

/**
 * Get number of GPUs being used
 *
 * # Arguments
 * * `gen` - Multi-GPU generator handle
 *
 * # Returns
 * Number of GPUs, or -1 on error
 */
int32_t wg_multigpu_get_device_count(struct wg_MultiGpuGenerator *gen);

/**
 * Destroy multi-GPU generator and free all resources
 *
 * May be called on any thread, whatever CUDA context is current there; the
 * current context of that thread and of the creating thread is not changed.
 *
 * # Safety
 * Safe to call with NULL (no-op)
 */
void wg_multigpu_destroy(struct wg_MultiGpuGenerator *gen);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif /* WORDLIST_GENERATOR_H */
