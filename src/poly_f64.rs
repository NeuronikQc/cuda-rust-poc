// Evaluate P(x) = c2*x^2 + c1*x + c0 for 1024 integer x values (0..63) with
// integer coefficients c0=1, c1=2, c2=3 in double precision. The coefficients
// are passed as .f64 kernel parameters (ld.param.f64, validated). Integer
// values -> exact (max P(63) = 3*63^2 + 2*63 + 1 = 12097 < 2^53). Uses only
// validated f64 instructions (ld.param.f64, mul.f64, add.f64, ld/st.global.f64).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry poly_f64(.param .u64 in, .param .u64 out, .param .f64 c0, .param .f64 c1, .param .f64 c2, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<12>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nld.param.f64 %fd2, [c2];\nld.param.f64 %fd3, [c1];\nld.param.f64 %fd4, [c0];\nmul.f64 %fd5, %fd1, %fd1;\nmul.f64 %fd6, %fd5, %fd2;\nmul.f64 %fd7, %fd1, %fd3;\nadd.f64 %fd8, %fd6, %fd7;\nadd.f64 %fd9, %fd8, %fd4;\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d4, %d5;\nst.global.f64 [%d6], %fd9;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("poly_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = (i as u32 % 64) as f64; }
        let c0: f64 = 1.0;
        let c1: f64 = 2.0;
        let c2: f64 = 3.0;
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pc0: f64 = c0;
        let mut pc1: f64 = c1;
        let mut pc2: f64 = c2;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 6] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pc0 as *mut f64 as *mut c_void, &mut pc1 as *mut f64 as *mut c_void, &mut pc2 as *mut f64 as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..n as usize {
            let x = (i as u32 % 64) as f64;
            let expected = 3.0 * x * x + 2.0 * x + 1.0;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0.0f64); }
        println!("Poly_f64 check: {} (out[0]={} out[1023]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
