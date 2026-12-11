// Estimate pi by counting points inside a unit circle. CPU generates N=65536
// points via xorshift32 (f32 in [0,1)); GPU counts inside (x*x+y*y<1) via a
// PREDICATED atom.global.add.u32 (@%p2, count max 65536, fits u32). pi_est =
// 4*count/N. mul/add/setp.lt.f32 + predicated atom.global.add.u32 (validated).
// NOTE: the increment must be predicated on the inside condition directly;
// an inverted @p bra NOT_INSIDE would count OUTSIDE points instead.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry monte_carlo_pi(.param .u64 points, .param .u64 count, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<8>;\n.reg .f32 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [points];\nmul.lo.u32 %r5, %r1, 2;\nmul.wide.u32 %d2, %r5, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.f32 %f1, [%d3];\nadd.u32 %r6, %r5, 1;\nmul.wide.u32 %d4, %r6, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f2, [%d5];\nmul.f32 %f3, %f1, %f1;\nmul.f32 %f4, %f2, %f2;\nadd.f32 %f5, %f3, %f4;\nmov.f32 %f6, 0f3F800000;\nsetp.lt.f32 %p2, %f5, %f6;\nld.param.u64 %d6, [count];\nmov.u32 %r7, 1;\n@%p2 atom.global.add.u32 %r8, [%d6], %r7;\nEND:\nret;\n}";
fn xorshift32(x: u32) -> u32 {
    let mut s = x;
    s ^= s.wrapping_shl(13);
    s ^= s.wrapping_shr(17);
    s ^= s.wrapping_shl(5);
    s
}
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("monte_carlo_pi").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hpoints: *mut c_void = ptr::null_mut();
        let mut hcount: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hpoints, (n as usize) * 2 * 4, 1), cuMemAllocManaged(&mut hcount, 4, 1));
        let points = std::slice::from_raw_parts_mut(hpoints as *mut f32, (n as usize) * 2);
        let count = std::slice::from_raw_parts_mut(hcount as *mut u32, 1);
        count[0] = 0;
        const INV: f32 = 1.0 / 4294967296.0;
        let mut state: u32 = 12345;
        let mut cpu_count: u32 = 0;
        for i in 0..n as usize {
            state = xorshift32(state);
            let rx = state;
            state = xorshift32(state);
            let ry = state;
            let x = (rx as f32) * INV;
            let y = (ry as f32) * INV;
            points[2 * i] = x;
            points[2 * i + 1] = y;
            let x2 = x * x;
            let y2 = y * y;
            let sum = x2 + y2;
            if sum < 1.0 { cpu_count += 1; }
        }
        let mut ppoints: *mut c_void = hpoints;
        let mut pcount: *mut c_void = hcount;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut ppoints as *mut *mut c_void as *mut c_void, &mut pcount as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let gpu_count = count[0];
        let pi_est = 4.0 * (gpu_count as f64) / (n as f64);
        println!("Monte_carlo_pi check: {} (cpu_count={} gpu_count={} pi_est={:.5})", if gpu_count == cpu_count { "EXACT" } else { "MISMATCH" }, cpu_count, gpu_count, pi_est);
    }
}
