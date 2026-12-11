// SAXPY: y = a*x + y on 1M floats, unified memory, CPU reference comparison.
// PTX uses fma.rn.f32 (single rounding); all values stay exactly representable.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry saxpy(.param .u64 x, .param .u64 y, .param .u64 ascalar, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .f32 %f<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [x];\nld.param.u64 %d2, [y];\nld.param.u64 %d3, [ascalar];\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d1, %d4;\nadd.u64 %d6, %d2, %d4;\nld.global.f32 %f1, [%d5];\nld.global.f32 %f2, [%d6];\nld.global.f32 %f3, [%d3];\nfma.rn.f32 %f4, %f3, %f1, %f2;\nst.global.f32 [%d6], %f4;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("saxpy").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni = 1usize << 20;
        let bytes = ni * 4;
        let mut hx: *mut c_void = ptr::null_mut();
        let mut hy: *mut c_void = ptr::null_mut();
        let mut ha: *mut c_void = ptr::null_mut();
        println!("AllocManaged x: {}", cuMemAllocManaged(&mut hx, bytes, 1));
        println!("AllocManaged y: {}", cuMemAllocManaged(&mut hy, bytes, 1));
        println!("AllocManaged a: {}", cuMemAllocManaged(&mut ha, 4, 1));
        let x = std::slice::from_raw_parts_mut(hx as *mut f32, ni);
        let y = std::slice::from_raw_parts_mut(hy as *mut f32, ni);
        let ascalar = std::slice::from_raw_parts_mut(ha as *mut f32, 1);
        let a: f32 = 2.5;
        for i in 0..ni { x[i] = i as f32; y[i] = 1.0; }
        ascalar[0] = a;
        let mut pax: *mut c_void = hx;
        let mut pay: *mut c_void = hy;
        let mut paa: *mut c_void = ha;
        let mut pn: c_uint = ni as c_uint;
        let mut params: [*mut c_void; 4] = [&mut pax as *mut *mut c_void as *mut c_void, &mut pay as *mut *mut c_void as *mut c_void, &mut paa as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = ((ni as u32) + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: y = a*x + 1.0 (same value domain, exactly representable in f32)
        let ok = (0..ni).all(|i| (y[i] - (a * x[i] + 1.0)).abs() < 1e-3);
        println!("Exact result: {}", if ok { "YES" } else { "NO" });
        println!("sample y[0]={} y[1]={} y[1048575]={}", y[0], y[1], y[1048575]);
    }
}