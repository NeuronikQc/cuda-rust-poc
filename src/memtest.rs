use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
type CUresult = c_int;
# [link(name = "cuda")]
extern "C" {
    fn cuInit(f: c_uint) -> CUresult;
    fn cuCtxSetCurrent(c: *mut c_void) -> CUresult;
    fn cuDevicePrimaryCtxRetain(c: *mut *mut c_void, dev: c_int) -> CUresult;
    fn cuMemAllocManaged(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    fn cuPointerSetAttribute(p: *mut c_void, attr: c_uint, val: *const c_void, sz: usize) -> CUresult;
    fn cuMemcpyHtoD(d: *mut c_void, s: *const c_void, n: usize) -> CUresult;
    fn cuMemcpyDtoH(d: *mut c_void, s: *mut c_void, n: usize) -> CUresult;
}
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut p: *mut c_void = ptr::null_mut();
        // flags CU_MEMATTACHGLOBAL = 1, CU_MEMATTACHCURRENT = 2
        let r = cuMemAllocManaged(&mut p, 4096, 1);
        println!("cuMemAllocManaged: {} p={:p}", r, p);
        if r == 0 {
            let src = vec![1.0f32; 1024];
            println!("cuMemcpyHtoD: {}", cuMemcpyHtoD(p, src.as_ptr() as *const c_void, 4096));
            let mut dst = vec![0.0f32; 1024];
            println!("cuMemcpyDtoH: {} dst[0]={} dst[1023]={}", cuMemcpyDtoH(dst.as_mut_ptr() as *mut c_void, p, 4096), dst[0], dst[1023]);
        }
        let mut h: *mut c_void = ptr::null_mut();
        let rh = cuMemHostAlloc(&mut h, 4096, 1); // CU_MEMHOSTALLOC_DEVICEMAP=1
        println!("cuMemHostAlloc: {} h={:p}", rh, h);
    }
}
