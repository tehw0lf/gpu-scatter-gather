# cbindgen Setup Guide

**Purpose**: Automatically generate C header file from Rust FFI code

---

## What is cbindgen?

`cbindgen` is a tool that generates C/C++ header files from Rust source code. It reads your Rust FFI declarations and produces matching C headers automatically.

**Benefits**:
- No manual header maintenance
- Type safety (header always matches implementation)
- Automatic documentation from Rust doc comments
- Handles complex types correctly

---

## Installation

```bash
cargo install cbindgen
```

---

## Configuration File

Create `cbindgen.toml` in project root:

```toml
# cbindgen.toml

language = "C"
# Declare the functions extern "C" when the header is compiled as C++
cpp_compat = true
header = "/* libgpu_scatter_gather - Auto-generated C API */"
include_guard = "WORDLIST_GENERATOR_H"
autogen_warning = "/* WARNING: Auto-generated from src/ffi.rs - DO NOT EDIT */"

sys_includes = ["stddef.h", "stdint.h", "cuda.h"]
tab_width = 4

documentation = true
documentation_style = "doxy"

[parse]
parse_deps = false
include = ["src/ffi.rs"]

[export]
prefix = "wg_"
exclude = ["CUstream", "CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUdevice"]
# Excluded CUDA types are defined by cuda.h under their own names, so a
# rename that keeps the name must not receive the export prefix.
renaming_overrides_prefixing = true

[export.rename]
"CUstream" = "CUstream"
```

---

## Directory Structure

```
gpu-scatter-gather/
├── cbindgen.toml          # cbindgen configuration
├── Cargo.toml
├── build.rs               # Build script (runs cbindgen)
├── src/
│   ├── lib.rs
│   └── ffi.rs             # FFI declarations
├── include/
│   └── wordlist_generator.h  # Generated header (auto)
└── target/
    └── release/
        └── libgpu_scatter_gather.so
```

---

## Build Script

Create/update `build.rs`:

```rust
// build.rs

use std::env;
use std::path::PathBuf;

fn main() {
    // Get output directory
    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();

    // Run cbindgen
    let config = cbindgen::Config::from_file("cbindgen.toml")
        .expect("Unable to find cbindgen.toml");

    cbindgen::Builder::new()
        .with_crate(crate_dir)
        .with_config(config)
        .generate()
        .expect("Unable to generate bindings")
        .write_to_file("include/wordlist_generator.h");

    println!("cargo:rerun-if-changed=src/ffi.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
}
```

Add to `Cargo.toml`:

```toml
[build-dependencies]
cbindgen = "0.26"
```

---

## Example Input (Rust FFI)

```rust
// src/ffi.rs

use std::os::raw::c_char;

/// Opaque handle to wordlist generator
#[repr(C)]
pub struct WordlistGenerator {
    _private: [u8; 0],
}

// Output format modes
pub const WG_FORMAT_NEWLINES: i32 = 0;
pub const WG_FORMAT_FIXED_WIDTH: i32 = 1;
pub const WG_FORMAT_PACKED: i32 = 2;

/// Device batch result
#[repr(C)]
pub struct BatchDevice {
    /// Device pointer to candidates
    pub data: u64,
    /// Number of candidates
    pub count: u64,
    /// Length of each word
    pub word_length: usize,
    /// Bytes between word starts
    pub stride: usize,
    /// Total buffer size in bytes
    pub total_bytes: usize,
    /// Output format used (WG_FORMAT_*)
    pub format: i32,
}

/// Create a new wordlist generator
///
/// # Arguments
/// * `ctx` - CUDA context (NULL to create new)
/// * `device_id` - CUDA device ID (0 for first GPU)
///
/// # Returns
/// Generator handle, or NULL on error
#[no_mangle]
pub extern "C" fn wg_create(
    ctx: *mut std::ffi::c_void,
    device_id: i32,
) -> *mut WordlistGenerator {
    // ... implementation ...
    std::ptr::null_mut()
}

/// Destroy generator and free resources
#[no_mangle]
pub extern "C" fn wg_destroy(gen: *mut WordlistGenerator) {
    // ... implementation ...
}

/// Set charset
#[no_mangle]
pub extern "C" fn wg_set_charset(
    gen: *mut WordlistGenerator,
    charset_id: i32,
    chars: *const c_char,
    len: usize,
) -> i32 {
    // ... implementation ...
    0
}

/// Generate a batch in device memory
#[no_mangle]
pub extern "C" fn wg_generate_batch_device(
    gen: *mut WordlistGenerator,
    start_idx: u64,
    count: u64,
    batch: *mut BatchDevice,
) -> i32 {
    // ... implementation ...
    0
}
```

---

## Generated Output (C Header)

```c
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

#define wg_WG_FORMAT_NEWLINES 0

#define wg_WG_FORMAT_FIXED_WIDTH 1

#define wg_WG_FORMAT_PACKED 2

/**
 * Opaque handle to wordlist generator
 */
typedef struct wg_WordlistGenerator {
    uint8_t _private[0];
} wg_WordlistGenerator;

/**
 * Device batch result
 */
typedef struct wg_BatchDevice {
    /**
     * Device pointer to candidates
     */
    uint64_t data;
    /**
     * Number of candidates
     */
    uint64_t count;
    /**
     * Length of each word
     */
    uintptr_t word_length;
    /**
     * Bytes between word starts
     */
    uintptr_t stride;
    /**
     * Total buffer size in bytes
     */
    uintptr_t total_bytes;
    /**
     * Output format used (WG_FORMAT_*)
     */
    int32_t format;
} wg_BatchDevice;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Create a new wordlist generator
 *
 * # Arguments
 * * `ctx` - CUDA context (NULL to create new)
 * * `device_id` - CUDA device ID (0 for first GPU)
 *
 * # Returns
 * Generator handle, or NULL on error
 */
struct wg_WordlistGenerator *wg_create(void *ctx, int32_t device_id);

/**
 * Destroy generator and free resources
 */
void wg_destroy(struct wg_WordlistGenerator *gen);

/**
 * Set charset
 */
int32_t wg_set_charset(struct wg_WordlistGenerator *gen,
                       int32_t charset_id,
                       const char *chars,
                       uintptr_t len);

/**
 * Generate a batch in device memory
 */
int32_t wg_generate_batch_device(struct wg_WordlistGenerator *gen,
                                 uint64_t start_idx,
                                 uint64_t count,
                                 struct wg_BatchDevice *batch);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif /* WORDLIST_GENERATOR_H */
```

---

## Build Process

```bash
# Build library (runs cbindgen automatically)
cargo build --release

# Header is generated at: include/wordlist_generator.h
# Library is built at: target/release/libgpu_scatter_gather.so
```

---

## Manual Header Generation

```bash
# Generate header without building
cbindgen --config cbindgen.toml --crate gpu-scatter-gather --output include/wordlist_generator.h

# Verify header
cat include/wordlist_generator.h
```

---

## Common Issues

### Issue 1: cbindgen not finding types

**Solution**: Add to `cbindgen.toml`:
```toml
[parse]
parse_deps = true
include = ["src"]
extra_bindings = ["src/ffi.rs"]
```

### Issue 2: Missing CUDA types

**Solution**: Include cuda.h in sys_includes:
```toml
sys_includes = ["cuda.h"]
```

### Issue 3: Wrong struct layout

**Solution**: Use `#[repr(C)]` on all FFI structs in Rust

---

## Validation

### Test Header Compiles

```c
// test_header.c
#include "include/wordlist_generator.h"

int main() {
    struct wg_WordlistGenerator *gen = wg_create(NULL, 0);
    wg_destroy(gen);
    return 0;
}
```

```bash
gcc -c test_header.c -I. -I/usr/local/cuda/include
```

### Test Struct Sizes Match

```c
// test_layout.c
#include "include/wordlist_generator.h"
#include <assert.h>
#include <stdio.h>

int main() {
    printf("sizeof(struct wg_BatchDevice) = %zu\n", sizeof(struct wg_BatchDevice));
    // Should match Rust on a 64-bit target: five 8-byte fields, one int32_t
    // and 4 bytes of padding
    assert(sizeof(struct wg_BatchDevice) == 48);
    return 0;
}
```

---

**End of cbindgen Setup Guide**
