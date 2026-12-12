// gcd of a[i],b[i] via subtraction-based Euclidean algorithm (sub.u32 + setp). Values 1..256 -> correct.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry gcd_u32(.param .u64 a, .param .u64 b, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<12>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nsetp.ne.u32 %p1, %r1, 0;\n@%p1 bra END;\nmov.u32 %r3, 0;\nARRAY_LOOP:\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p2, %r3, %r4;\n@%p2 bra END;\nld.param.u64 %d1, [a];\nmul.wide.u32 %d2, %r3, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nld.param.u64 %d4, [b];\nadd.u64 %d6, %d4, %d2;\nld.global.u32 %r6, [%d6];\nGCD_LOOP:\nsetp.eq.u32 %p3, %r5, %r6;\n@%p3 bra GCD_DONE;\nsetp.gt.u32 %p4, %r5, %r6;\n@%p4 bra A_GT_B;\nsub.u32 %r6, %r6, %r5;\nbra GCD_LOOP;\nA_GT_B:\nsub.u32 %r5, %r5, %r6;\nbra GCD_LOOP;\nGCD_DONE:\nld.param.u64 %d7, [out];\nadd.u64 %d8, %d7, %d2;\nst.global.u32 [%d8], %r5;\nadd.u32 %r3, %r3, 1;\nbra ARRAY_LOOP;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("gcd_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut ha: *mut c_void = ptr::null_mut();
        let mut hb: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut ha, (n as usize) * 4, 1), cuMemAllocManaged(&mut hb, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let a = std::slice::from_raw_parts_mut(ha as *mut u32, n as usize);
        let b = std::slice::from_raw_parts_mut(hb as *mut u32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        for i in 0..n as usize { a[i] = ((i as u32 * 37 + 11) % 256) + 1; b[i] = ((i as u32 * 53 + 29) % 256) + 1; }
        let mut pa: *mut c_void = ha;
        let mut pb: *mut c_void = hb;
        let mut po: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pa as *mut *mut c_void as *mut c_void, &mut pb as *mut *mut c_void as *mut c_void, &mut po as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: gcd via modulo-based Euclidean algorithm.
        fn gcd(mut x: u32, mut y: u32) -> u32 { while y != 0 { let t = y; y = x % y; x = t; } x }
        let mut all_exact = true;
        for i in 0..n as usize {
            let expected = gcd(a[i], b[i]);
            if out[i] != expected { all_exact = false; }
        }
        println!("Gcd_u32 check: {} (out[0]={} expected={}, all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, out[0], gcd(a[0], b[0]), all_exact);
    }
}
