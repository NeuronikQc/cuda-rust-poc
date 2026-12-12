// First n Fibonacci numbers mod 2^32 via iterative add.u32 (single-thread sequential loop).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry fib_u32(.param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<8>;\n.reg .pred %p<6>;\nmov.u32 %r1, %tid.x;\nsetp.ne.u32 %p1, %r1, 0;\n@%p1 bra END;\nmov.u32 %r5, 0;\nmov.u32 %r6, 1;\nmov.u32 %r3, 0;\nLOOP:\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p2, %r3, %r4;\n@%p2 bra END;\nld.param.u64 %d1, [out];\nmul.wide.u32 %d2, %r3, 4;\nadd.u64 %d3, %d1, %d2;\nst.global.u32 [%d3], %r5;\nadd.u32 %r7, %r5, %r6;\nmov.u32 %r5, %r6;\nmov.u32 %r6, %r7;\nadd.u32 %r3, %r3, 1;\nbra LOOP;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("fib_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        let mut po: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut po as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: first n Fibonacci numbers mod 2^32 (wrapping add).
        let mut a: u32 = 0;
        let mut b: u32 = 1;
        let mut all_exact = true;
        for i in 0..n as usize {
            if out[i] != a { all_exact = false; }
            let t = a.wrapping_add(b);
            a = b;
            b = t;
        }
        println!("Fib_u32 check: {} (out[0]={} out[10]={} out[n-1]={} all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, out[0], out[10], out[(n as usize) - 1], all_exact);
    }
}
