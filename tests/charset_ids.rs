//! Charset ids above the kernels' 32-entry tables, and the charset data limit

#![cfg(feature = "cuda")]

use cuda_driver_sys::*;
use gpu_scatter_gather::ffi::*;
use gpu_scatter_gather::gpu::GpuContext;
use gpu_scatter_gather::multigpu::MultiGpuContext;
use std::collections::HashMap;
use std::ffi::CStr;

fn cuda_available() -> bool {
    let available = wg_cuda_available() == 1;
    if !available {
        println!("No CUDA device, skipping");
    }
    available
}

/// The words `start..start + count` of the mask, computed on the CPU
fn expected(
    charsets: &HashMap<usize, Vec<u8>>,
    mask: &[usize],
    start: u64,
    count: u64,
    newlines: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    for index in start..start + count {
        let mut remaining = index;
        let mut word = vec![0; mask.len()];
        for (pos, id) in mask.iter().enumerate().rev() {
            let charset = &charsets[id];
            word[pos] = charset[(remaining % charset.len() as u64) as usize];
            remaining /= charset.len() as u64;
        }
        out.extend_from_slice(&word);
        if newlines {
            out.push(b'\n');
        }
    }
    out
}

/// Ids on both sides of 32, out of order and repeated, with distinct charsets
fn high_ids() -> (HashMap<usize, Vec<u8>>, Vec<usize>) {
    let charsets = HashMap::from([
        (1, b"xy".to_vec()),
        (31, b"ABC".to_vec()),
        (32, b"01234".to_vec()),
        (108, b"abcdefghijklmnopqrstuvwxyz".to_vec()),
        (255, b"!?".to_vec()),
    ]);
    (charsets, vec![255, 108, 32, 31, 1, 108])
}

#[test]
fn high_charset_ids_give_the_same_words_as_the_cpu() {
    if !cuda_available() {
        return;
    }
    let (charsets, mask) = high_ids();
    let (start, count) = (17, 2_000);
    let words = expected(&charsets, &mask, start, count, true);
    let mut gpu = GpuContext::new().expect("context");

    let plain = gpu.generate_batch(&charsets, &mask, start, count, 0);
    assert_eq!(plain.expect("standard"), words, "standard kernel");

    let transposed = gpu.generate_batch_transposed(&charsets, &mask, start, count, 0);
    assert_eq!(transposed.expect("transposed"), words, "transposed kernel");

    let hybrid = gpu.generate_batch_hybrid(&charsets, &mask, start, count, 0);
    assert_eq!(hybrid.expect("hybrid"), words, "column-major kernel");

    for (name, result) in [
        (
            "device",
            gpu.generate_batch_device(&charsets, &mask, start, count, 0),
        ),
        ("stream", unsafe {
            gpu.generate_batch_device_stream(
                &charsets,
                &mask,
                start,
                count,
                std::ptr::null_mut(),
                0,
            )
        }),
    ] {
        let (ptr, size) = result.expect(name);
        let mut out = vec![0u8; size];
        let _guard = gpu.make_current().expect("current");
        unsafe {
            assert_eq!(
                cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), ptr, size),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemFree_v2(ptr), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(out, words, "{name}");
    }

    let mut multi = MultiGpuContext::with_devices(&[0]).expect("multi");
    let out = multi.generate_batch(&charsets, &mask, start, count, 2);
    assert_eq!(
        out.expect("multi-GPU"),
        expected(&charsets, &mask, start, count, false)
    );
}

#[test]
fn a_full_keyspace_with_a_high_charset_id_is_generated() {
    if !cuda_available() {
        return;
    }
    let charsets = HashMap::from([(108, b"abcdefghijklmnopqrstuvwxyz".to_vec())]);
    let mask = [108; 4];
    let count = 26u64.pow(4);
    let mut gpu = GpuContext::new().expect("context");
    let out = gpu.generate_batch(&charsets, &mask, 0, count, 0);
    assert_eq!(
        out.expect("generate"),
        expected(&charsets, &mask, 0, count, true)
    );
}

#[test]
fn exactly_512_bytes_of_charset_data_are_generated() {
    if !cuda_available() {
        return;
    }
    // The second id is above 32, and the unused one must not count
    let charsets = HashMap::from([
        (1, (0..=255).collect::<Vec<u8>>()),
        (200, (0..=255).rev().collect()),
        (2, b"unused".to_vec()),
    ]);
    let mask = [1, 200];
    let mut gpu = GpuContext::new().expect("context");
    let out = gpu.generate_batch(&charsets, &mask, 60_000, 5_000, 2);
    assert_eq!(
        out.expect("generate"),
        expected(&charsets, &mask, 60_000, 5_000, false)
    );
}

#[test]
fn more_than_512_bytes_of_charset_data_are_rejected() {
    if !cuda_available() {
        return;
    }
    let charsets = HashMap::from([(1, vec![b'a'; 512]), (2, vec![b'b'; 1])]);
    let mut gpu = GpuContext::new().expect("context");
    let error = gpu
        .generate_batch(&charsets, &[1, 2], 0, 4, 0)
        .expect_err("513 bytes");
    assert!(error.to_string().contains("513"), "{error}");
}

fn last_error() -> String {
    let message = wg_get_error(std::ptr::null_mut());
    assert!(!message.is_null());
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_c_api_reports_too_much_charset_data_as_an_invalid_parameter() {
    if !cuda_available() {
        return;
    }
    let big = [b'a'; 512];
    let mask = [1, 2];
    let mut out = [0u8; 64];
    let mut batch = BatchDevice {
        data: 0,
        count: 0,
        word_length: 0,
        stride: 0,
        total_bytes: 0,
        format: 0,
    };

    let gen = wg_create(std::ptr::null_mut(), 0);
    assert!(!gen.is_null());
    for (id, len) in [(1, 512), (2, 1)] {
        assert_eq!(
            wg_set_charset(gen, id, big.as_ptr().cast(), len),
            WG_SUCCESS
        );
    }
    assert_eq!(wg_set_mask(gen, mask.as_ptr(), 2), WG_SUCCESS);
    let host = wg_generate_batch_host(gen, 0, 4, out.as_mut_ptr(), out.len());
    assert_eq!(host, WG_ERROR_INVALID_PARAM as isize);
    assert!(last_error().contains("513"), "{}", last_error());
    let device = wg_generate_batch_device(gen, 0, 4, &mut batch);
    assert_eq!(device, WG_ERROR_INVALID_PARAM);
    assert!(last_error().contains("513"), "{}", last_error());
    let stream = wg_generate_batch_stream(gen, std::ptr::null_mut(), 0, 4, &mut batch);
    assert_eq!(stream, WG_ERROR_INVALID_PARAM);
    assert!(last_error().contains("513"), "{}", last_error());
    wg_destroy(gen);

    let multi = wg_multigpu_create();
    assert!(!multi.is_null());
    for (id, len) in [(1, 512), (2, 1)] {
        assert_eq!(
            wg_multigpu_set_charset(multi, id, big.as_ptr().cast(), len),
            WG_SUCCESS
        );
    }
    assert_eq!(wg_multigpu_set_mask(multi, mask.as_ptr(), 2), WG_SUCCESS);
    let written = wg_multigpu_generate(multi, 0, 4, out.as_mut_ptr(), out.len());
    assert_eq!(written, WG_ERROR_INVALID_PARAM as isize);
    assert!(last_error().contains("513"), "{}", last_error());
    wg_multigpu_destroy(multi);
}
