// Product mod 2^32 (natural u32 wraparound) of a u32 array via mul.lo.u32, single-thread sequential loop.
// All-odd values 1..255 so the wrapped product is a non-trivial odd number (never 0).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry prod_wrap_u32(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<12>;\n.reg .pred %p<6>;\nmov.u32 %r1, %tid.x;\nsetp.ne.u32 %p1, %r1, 0;\n@%p1 bra END;\nld.param.u32 %r4, [n];\nmov.u32 %r2, 1;\nmov.u32 %r3, 0;\nLOOP:\nsetp.ge.u32 %p2, %r3, %r4;\n@%p2 bra DONE;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r3, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nmul.lo.u32 %r2, %r2, %r5;\nadd.u32 %r3, %r3, 1;\nbra LOOP;\nDONE:\nld.param.u64 %d4, [out];\nst.global.u32 [%d4], %r2;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("prod_wrap_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, 1);
        for i in 0..n as usize { input[i] = ((i as u32 * 37 + 11) % 128) * 2 + 1; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: product mod 2^32 (wrapping multiply).
        let mut expected: u32 = 1;
        for i in 0..n as usize { expected = expected.wrapping_mul(input[i]); }
        println!("Prod_wrap_u32 check: {} (out[0]={} expected={})", if out[0] == expected { "EXACT" } else { "MISMATCH" }, out[0], expected);
    }
}
