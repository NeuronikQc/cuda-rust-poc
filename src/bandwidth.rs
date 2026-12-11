// Bandwidth probe: copy kernel (dst[i] = src[i]) over 64 MB, unified memory.
// Honest note: on GB10 the traffic stays in unified memory; the figure below is
// an effective-throughput estimate (read + write), not a hardware specification.
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
type CUresult = c_int;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
# [link(name = "cuda")]
extern "C" {
    fn cuInit(f: c_uint) -> CUresult;
    fn cuDevicePrimaryCtxRetain(c: *mut *mut c_void, dev: c_int) -> CUresult;
    fn cuCtxSetCurrent(c: *mut c_void) -> CUresult;
    fn cuModuleLoadData(m: *mut CUmodule, img: *const c_void) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, n: *const c_char) -> CUresult;
    fn cuMemAllocManaged(p: *mut *mut c_void, b: usize, f: c_uint) -> CUresult;
    fn cuLaunchKernel(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, sb: c_uint, s: *mut c_void, p: *mut *mut c_void, e: *mut *mut c_void) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
}
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry copy_kernel(.param .u64 src, .param .u64 dst, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f32 %f<4>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [src];\nld.param.u64 %d2, [dst];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nadd.u64 %d5, %d2, %d3;\nld.global.f32 %f1, [%d4];\nst.global.f32 [%d5], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("copy_kernel").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni = 16usize * 1024 * 1024; // 16M floats = 64 MB per buffer
        let bytes = ni * 4;
        let mut hsrc: *mut c_void = ptr::null_mut();
        let mut hdst: *mut c_void = ptr::null_mut();
        println!("AllocManaged src: {}", cuMemAllocManaged(&mut hsrc, bytes, 1));
        println!("AllocManaged dst: {}", cuMemAllocManaged(&mut hdst, bytes, 1));
        let src = std::slice::from_raw_parts_mut(hsrc as *mut f32, ni);
        let dst = std::slice::from_raw_parts_mut(hdst as *mut f32, ni);
        for i in 0..ni { src[i] = (i % 1000) as f32 * 0.5; dst[i] = -1.0; }
        let mut psrc: *mut c_void = hsrc;
        let mut pdst: *mut c_void = hdst;
        let mut pn: c_uint = ni as c_uint;
        let mut params: [*mut c_void; 3] = [&mut psrc as *mut *mut c_void as *mut c_void, &mut pdst as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = ((ni as u32) + threads - 1) / threads;
        // first launch: JIT
        let t0 = std::time::Instant::now();
        cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut());
        cuCtxSynchronize();
        let jit_ms = t0.elapsed().as_secs_f64() * 1e3;
        // 5 launches: steady-state
        let t1 = std::time::Instant::now();
        for _ in 0..5 {
            cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut());
            cuCtxSynchronize();
        }
        let steady_ms = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
        let ok = (0..ni).all(|i| dst[i] == src[i]);
        let traffic_mb = (2 * ni * 4) as f64 / (1024.0 * 1024.0);
        println!("Buffer: {} MB per buffer (src and dst)", ni * 4 / (1024 * 1024));
        println!("JIT first launch: {:.3} ms", jit_ms);
        println!("Steady-state (5 launches): {:.3} ms/launch", steady_ms);
        println!("Effective bandwidth: {:.1} GB/s (read+write traffic {:.0} MB/launch)", traffic_mb / (steady_ms / 1e3) / 1024.0, traffic_mb);
        println!("Copy verified: {}", if ok { "YES" } else { "NO" });
    }
}