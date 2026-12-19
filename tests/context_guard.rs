//! Using a worker's device pointer through the public API

#![cfg(feature = "cuda")]

use cuda_driver_sys::*;
use gpu_scatter_gather::multigpu::MultiGpuContext;
use std::collections::HashMap;
use std::ptr;

/// A context created by the test, standing in for the caller's own
struct CallerContext(CUcontext);

impl CallerContext {
    /// Create a context on device 0 (and make it current), or `None` without a device
    fn create_or_skip() -> Option<Self> {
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
            let mut device = 0;
            assert_eq!(cuDeviceGet(&mut device, 0), CUresult::CUDA_SUCCESS);
            let mut context = ptr::null_mut();
            assert_eq!(
                cuCtxCreate_v2(&mut context, 0, device),
                CUresult::CUDA_SUCCESS
            );
            Some(Self(context))
        }
    }
}

impl Drop for CallerContext {
    fn drop(&mut self) {
        unsafe {
            let _ = cuCtxDestroy_v2(self.0);
        }
    }
}

fn current_context() -> CUcontext {
    let mut current = ptr::null_mut();
    unsafe {
        assert_eq!(cuCtxGetCurrent(&mut current), CUresult::CUDA_SUCCESS);
    }
    current
}

#[test]
fn a_workers_device_pointer_can_be_copied_and_freed_under_the_guard() {
    let Some(caller) = CallerContext::create_or_skip() else {
        return;
    };
    let ctx = MultiGpuContext::with_devices(&[0]).expect("create");
    let gpu = ctx.worker(0).expect("worker 0").context();
    let charsets = HashMap::from([(0, b"ab".to_vec())]);

    let guard = gpu.make_current().expect("make current");
    assert_ne!(current_context(), caller.0);

    let (device_ptr, size) = gpu
        .generate_batch_device(&charsets, &[0, 0], 0, 4, 0)
        .expect("generate");
    let mut host = vec![0u8; size];
    unsafe {
        assert_eq!(
            cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), device_ptr, size),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemFree_v2(device_ptr), CUresult::CUDA_SUCCESS);
    }
    assert_eq!(host, b"aa\nab\nba\nbb\n");

    drop(guard);
    assert_eq!(current_context(), caller.0);
}

/// The test above keeps a context on the same device current, in which the copy
/// would work without the guard. Here no context is current, so only the guard
/// makes the pointer usable
#[test]
fn without_a_current_context_the_pointer_is_usable_only_under_the_guard() {
    let Some(probe) = CallerContext::create_or_skip() else {
        return;
    };
    drop(probe);
    assert!(current_context().is_null());

    let ctx = MultiGpuContext::with_devices(&[0]).expect("create");
    let gpu = ctx.worker(0).expect("worker 0").context();
    let charsets = HashMap::from([(0, b"ab".to_vec())]);
    let (device_ptr, size) = gpu
        .generate_batch_device(&charsets, &[0, 0], 0, 4, 0)
        .expect("generate");
    let mut host = vec![0u8; size];

    unsafe {
        assert_eq!(
            cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), device_ptr, size),
            CUresult::CUDA_ERROR_INVALID_CONTEXT
        );
    }

    let guard = gpu.make_current().expect("make current");
    unsafe {
        assert_eq!(
            cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), device_ptr, size),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemFree_v2(device_ptr), CUresult::CUDA_SUCCESS);
    }
    assert_eq!(host, b"aa\nab\nba\nbb\n");

    drop(guard);
    assert!(current_context().is_null());
}

#[test]
fn nested_guards_dropped_in_reverse_order_restore_the_callers_context() {
    let Some(caller) = CallerContext::create_or_skip() else {
        return;
    };
    let ctx = MultiGpuContext::with_devices(&[0, 0]).expect("create");
    let first = ctx.worker(0).expect("worker 0").context();
    let second = ctx.worker(1).expect("worker 1").context();

    let outer = first.make_current().expect("make first current");
    let first_context = current_context();
    let inner = second.make_current().expect("make second current");
    assert_ne!(current_context(), first_context);

    drop(inner);
    assert_eq!(current_context(), first_context);
    drop(outer);
    assert_eq!(current_context(), caller.0);
}
