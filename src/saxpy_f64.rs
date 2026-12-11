// SAXPY y = a*x + y for 65536 f64 elements. The scalar a is passed as a
// .f64 kernel parameter via ld.param.f64 (f64 immediates are rejected, 218).
// mul.f64 + add.f64 per element. Integer values -> exact, bit-exact vs a
// u64 CPU reference. y and out zeroed host-side (cuMemsetD8 returns 201 on
// GB10).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry saxpy_f64(.param .u64 x, .param .u64 y, .param .u64 out, .param .f64 a, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [x];\nld.param.u64 %d2, [y];\nld.param.u64 %d3, [out];\nld.param.f64 %fd1, [a];\nmul.wide.u32 %d4, %r1, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nadd.u64 %d6, %d2, %d4;\nld.global.f64 %fd3, [%d6];\nmul.f64 %fd4, %fd1, %fd2;\nadd.f64 %fd5, %fd4, %fd3;\nadd.u64 %d7, %d3, %d4;\nst.global.f64 [%d7], %fd5;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("saxpy_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hx: *mut c_void = ptr::null_mut();
        let mut hy: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hx, (n as usize) * 8, 1), cuMemAllocManaged(&mut hy, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let x = std::slice::from_raw_parts_mut(hx as *mut f64, n as usize);
        let y = std::slice::from_raw_parts_mut(hy as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { x[i] = (((i as u32) * 37 + 11) % 256) as f64; y[i] = (((i as u32) * 53 + 7) % 256) as f64; }
        for v in out.iter_mut() { *v = 0.0; }
        let a: f64 = 3.0;
        let mut px: *mut c_void = hx;
        let mut py: *mut c_void = hy;
        let mut pout: *mut c_void = hout;
        let mut pa: f64 = a;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 5] = [&mut px as *mut *mut c_void as *mut c_void, &mut py as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pa as *mut f64 as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[i] = a*x[i] + y[i] in u64 (a=3, integer values).
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            let exp = 3u64 * (x[i] as u64) + (y[i] as u64);
            if (out[i] as u64) != exp { if first_bad < 0 { first_bad = i as isize; expected_val = exp; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val as f64); }
        println!("Saxpy_f64 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[n as usize - 1]);
    }
}
