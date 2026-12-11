// Diagnostic contexte CUDA sur GB10.
use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
# [link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    fn cuDeviceGet(dev: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    fn cuCtxGetDevice(dev: *mut c_int) -> CUresult;
    fn cuMemAlloc(dptr: *mut *mut c_void, bytesize: usize) -> CUresult;
    fn cuMemFree(dptr: *mut c_void) -> CUresult;
}
fn main() {
    unsafe {
        println!("cuInit: {}", cuInit(0));
        let mut n: c_int = 0;
        println!("cuDeviceGetCount: {}", cuDeviceGetCount(&mut n));
        let mut dev: CUdevice = 0;
        println!("cuDeviceGet: {} dev={}", cuDeviceGet(&mut dev, 0), dev);
        let mut ctx: CUcontext = ptr::null_mut();
        let r = cuDevicePrimaryCtxRetain(&mut ctx, dev);
        println!("cuDevicePrimaryCtxRetain: {} ctx={:p}", r, ctx);
        println!("cuCtxSetCurrent: {}", cuCtxSetCurrent(ctx));
        let mut cur: CUcontext = ptr::null_mut();
        println!("cuCtxGetCurrent: {} cur={:p}", cuCtxGetCurrent(&mut cur), cur);
        let mut d2: c_int = -1;
        println!("cuCtxGetDevice: {} d={}", cuCtxGetDevice(&mut d2), d2);
        let mut p: *mut c_void = ptr::null_mut();
        let r2 = cuMemAlloc(&mut p, 1024);
        println!("cuMemAlloc(1KiB): {} p={:p}", r2, p);
        if r2 == 0 { println!("cuMemFree: {}", cuMemFree(p)); }
    }
}
