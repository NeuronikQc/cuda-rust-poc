// Bounds-checked vadd: guard setp.ge + @%p1 bra before any load/store.
// N = 1000 (not a multiple of the block size -> last block partially active)
// and N = 65537 (257 blocks): the guarded region past N must stay untouched
// (sentinel -1.0).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry vadd_b(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .f32 %f<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [a];\nld.param.u64 %d2, [b];\nld.param.u64 %d3, [c];\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d1, %d4;\nadd.u64 %d6, %d2, %d4;\nadd.u64 %d7, %d3, %d4;\nld.global.f32 %f1, [%d5];\nld.global.f32 %f2, [%d6];\nadd.f32 %f3, %f1, %f2;\nst.global.f32 [%d7], %f3;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("vadd_b").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let cap: usize = 65600; // capacity: 65537 + guard margin
        let mut ha: *mut c_void = ptr::null_mut();
        let mut hb: *mut c_void = ptr::null_mut();
        let mut hc: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut ha, cap * 4, 1), cuMemAllocManaged(&mut hb, cap * 4, 1), cuMemAllocManaged(&mut hc, cap * 4, 1));
        let a = std::slice::from_raw_parts_mut(ha as *mut f32, cap);
        let b = std::slice::from_raw_parts_mut(hb as *mut f32, cap);
        let c = std::slice::from_raw_parts_mut(hc as *mut f32, cap);
        let mut pa0: *mut c_void = ha;
        let mut pa1: *mut c_void = hb;
        let mut pa2: *mut c_void = hc;
        let mut pn: c_uint = 0;
        let mut params: [*mut c_void; 4] = [&mut pa0 as *mut *mut c_void as *mut c_void, &mut pa1 as *mut *mut c_void as *mut c_void, &mut pa2 as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        // Case 1: N = 1000 (not a multiple of 256 -> 4 blocks, last block partially active)
        for i in 0..cap { a[i] = i as f32; b[i] = i as f32 * 2.0; c[i] = -1.0; }
        pn = 1000;
        let blocks1: c_uint = (1000 + threads - 1) / threads;
        println!("N=1000 launch: {}", cuLaunchKernel(f, blocks1, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("N=1000 sync: {}", cuCtxSynchronize());
        let exact1 = (0..1000).all(|i| (c[i] - (a[i] + b[i])).abs() < 1e-3);
        let guard1 = (1000..1024).all(|i| c[i] == -1.0);
        println!("N=1000: exact {} guard {}", if exact1 { "YES" } else { "NO" }, if guard1 { "YES" } else { "NO" });
        // Case 2: N = 65537 (257 blocks)
        for i in 0..cap { a[i] = i as f32 * 0.5; b[i] = i as f32 * 0.25; c[i] = -1.0; }
        pn = 65537;
        let blocks2: c_uint = (65537 + threads - 1) / threads;
        println!("N=65537 launch: {}", cuLaunchKernel(f, blocks2, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("N=65537 sync: {}", cuCtxSynchronize());
        let exact2 = (0..65537).all(|i| (c[i] - (a[i] + b[i])).abs() < 1e-3);
        let guard2 = (65537..cap).all(|i| c[i] == -1.0);
        println!("N=65537: exact {} guard {}", if exact2 { "YES" } else { "NO" }, if guard2 { "YES" } else { "NO" });
        let all_ok = exact1 && guard1 && exact2 && guard2;
        println!("ALL EXACT: {}", if all_ok { "YES" } else { "NO" });
    }
}