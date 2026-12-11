// Softmax over 2048 floats in two launches (no inter-block barrier needed):
//   launch 1 (softmax_exp): e[i] = ex2.approx.f32(x[i] * log2(e)), sum += e[i]
//     via atom.global.add.f32 (f32 register operand, verified against driver);
//   launch 2 (softmax_div): out[i] = e[i] / sum via div.full.f32.
// Hardware approximation assumed: relative tolerance 1e-4 vs a CPU reference
// computed in f64. Splitting into two launches avoids any block-level barrier
// (a bar.sync cannot synchronize separate blocks and deadlocks otherwise).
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
const PTX_EXP: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry softmax_exp(.param .u64 x, .param .u64 e, .param .u64 sum, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f32 %f<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [x];\nld.param.u64 %d2, [e];\nld.param.u64 %d3, [sum];\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d1, %d4;\nadd.u64 %d6, %d2, %d4;\nld.global.f32 %f1, [%d5];\nmul.f32 %f2, %f1, 0f3FB8AA3B;\nex2.approx.f32 %f3, %f2;\nst.global.f32 [%d6], %f3;\natom.global.add.f32 %f4, [%d3], %f3;\nEND:\nret;\n}";
const PTX_DIV: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry softmax_div(.param .u64 e, .param .u64 sum, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f32 %f<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [e];\nld.param.u64 %d2, [sum];\nld.param.u64 %d3, [out];\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d1, %d4;\nadd.u64 %d6, %d3, %d4;\nld.global.f32 %f1, [%d5];\nld.global.f32 %f2, [%d2];\ndiv.full.f32 %f3, %f1, %f2;\nst.global.f32 [%d6], %f3;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut me: CUmodule = ptr::null_mut();
        let mut md: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData exp: {}", cuModuleLoadData(&mut me, CString::new(PTX_EXP).unwrap().as_ptr() as *const c_void));
        println!("cuModuleLoadData div: {}", cuModuleLoadData(&mut md, CString::new(PTX_DIV).unwrap().as_ptr() as *const c_void));
        let ne = CString::new("softmax_exp").unwrap();
        let nd = CString::new("softmax_div").unwrap();
        let mut fe: CUfunction = ptr::null_mut();
        let mut fd: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {} {}", cuModuleGetFunction(&mut fe, me, ne.as_ptr()), cuModuleGetFunction(&mut fd, md, nd.as_ptr()));
        let ni: u32 = 2048;
        let mut hx: *mut c_void = ptr::null_mut();
        let mut he: *mut c_void = ptr::null_mut();
        let mut hsum: *mut c_void = ptr::null_mut();
        let mut ho: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut hx, (ni as usize) * 4, 1), cuMemAllocManaged(&mut he, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hsum, 4, 1), cuMemAllocManaged(&mut ho, (ni as usize) * 4, 1));
        let x = std::slice::from_raw_parts_mut(hx as *mut f32, ni as usize);
        let sum = std::slice::from_raw_parts_mut(hsum as *mut f32, 1);
        let out = std::slice::from_raw_parts_mut(ho as *mut f32, ni as usize);
        for i in 0..ni as usize { x[i] = ((i as f32) - 1024.0) / 64.0; }
        sum[0] = 0.0;
        let mut p0: *mut c_void = hx;
        let mut p1: *mut c_void = he;
        let mut p2: *mut c_void = hsum;
        let mut p3: *mut c_void = ho;
        let mut pn: c_uint = ni;
        let mut params_exp: [*mut c_void; 4] = [&mut p0 as *mut *mut c_void as *mut c_void, &mut p1 as *mut *mut c_void as *mut c_void, &mut p2 as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let mut params_div: [*mut c_void; 4] = [&mut p1 as *mut *mut c_void as *mut c_void, &mut p2 as *mut *mut c_void as *mut c_void, &mut p3 as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (ni + threads - 1) / threads;
        println!("launch exp: {}", cuLaunchKernel(fe, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_exp.as_mut_ptr(), ptr::null_mut()));
        println!("sync exp: {}", cuCtxSynchronize());
        println!("launch div: {}", cuLaunchKernel(fd, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_div.as_mut_ptr(), ptr::null_mut()));
        println!("sync div: {}", cuCtxSynchronize());
        let mut ssum: f64 = 0.0;
        for i in 0..ni as usize { ssum += (x[i] as f64).exp(); }
        let mut maxrel: f64 = 0.0;
        for i in 0..ni as usize {
            let expected = (x[i] as f64).exp() / ssum;
            let rel = ((out[i] as f64) - expected).abs() / expected;
            if rel > maxrel { maxrel = rel; }
        }
        let ok = maxrel < 1e-4;
        println!("Softmax check: {} (max relative error {:.2e}, tolerance 1e-4)", if ok { "OK" } else { "MISMATCH" }, maxrel);
    }
}