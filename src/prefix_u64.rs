// Prefix sum of a u64 array via Hillis-Steele scan (global memory + bar.sync), single block.
// Values 0..255, n=256 -> max sum 256*255 = 65280, fits u64 -> exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry prefix_u64(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .pred %p<6>;\nmov.u32 %r1, %tid.x;\nld.param.u32 %r2, [n];\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.u64 %d5, [%d4];\nadd.u64 %d6, %d2, %d3;\nst.global.u64 [%d6], %d5;\nbar.sync 0;\nmov.u32 %r3, 1;\nSCAN_LOOP:\nsetp.lt.u32 %p2, %r1, %r3;\n@%p2 bra SKIP;\nmul.wide.u32 %d7, %r1, 8;\nadd.u64 %d8, %d2, %d7;\nld.global.u64 %d9, [%d8];\nsub.u32 %r4, %r1, %r3;\nmul.wide.u32 %d10, %r4, 8;\nadd.u64 %d11, %d2, %d10;\nld.global.u64 %d12, [%d11];\nadd.u64 %d13, %d9, %d12;\nst.global.u64 [%d8], %d13;\nSKIP:\nbar.sync 0;\nmul.lo.u32 %r3, %r3, 2;\nsetp.lt.u32 %p3, %r3, %r2;\n@%p3 bra SCAN_LOOP;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("prefix_u64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 256;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u64, n as usize);
        for i in 0..n as usize { input[i] = (i as u64 * 37 + 11) % 256; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[i] = sum of in[0..=i].
        let mut all_exact = true;
        let mut running: u64 = 0;
        for i in 0..n as usize {
            running += input[i];
            if out[i] != running { all_exact = false; }
        }
        println!("Prefix_u64 check: {} (out[n-1]={} expected={}, all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, out[n as usize - 1], running, all_exact);
    }
}
