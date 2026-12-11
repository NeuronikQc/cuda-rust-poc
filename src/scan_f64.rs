// Single-block double-precision prefix sum over 1024 elements: each thread i
// loops over input[0..=i] and accumulates in f64. n=1024, single block of
// 1024 threads. Values are integers 0..1023: the prefix sum max is
// 1023*1024/2 = 523,776 < 2^53, so the f64 accumulation is exact.
// shfl.sync is 32-bit only (it rejects .b64 registers), so a per-thread loop
// is used instead. Uses only validated instructions.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry scan_f64(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmov.u32 %r5, 0;\nmov.u32 %r6, 0;\ncvt.rn.f64.u32 %fd1, %r6;\nLOOP:\nsetp.gt.u32 %p2, %r6, %r1;\n@%p2 bra STORE;\nmul.wide.u32 %d2, %r6, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd2, [%d3];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u32 %r6, %r6, 1;\nbra LOOP;\nSTORE:\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d4, %d5;\nst.global.f64 [%d6], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("scan_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = i as f64; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, 1024, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..n as usize {
            let expected = (i as u64 * (i as u64 + 1) / 2) as f64;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0.0f64); }
        println!("Scan_f64 check: {} (out[0]={} out[1023]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
