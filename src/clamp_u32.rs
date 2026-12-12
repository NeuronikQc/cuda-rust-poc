// Clamp a u32 array to [lo, hi] via setp + selp. clamp(x,lo,hi)=min(max(x,lo),hi).
// selp.type d, a, b, p returns a when p true.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry clamp_u32(.param .u64 in, .param .u64 out, .param .u32 n, .param .u32 lo, .param .u32 hi)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<8>;\n.reg .pred %p<6>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u32 %r5, [lo];\nld.param.u32 %r6, [hi];\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r7, [%d4];\nsetp.lt.u32 %p2, %r7, %r5;\nselp.b32 %r8, %r5, %r7, %p2;\nsetp.gt.u32 %p3, %r8, %r6;\nselp.b32 %r9, %r6, %r8, %p3;\nadd.u64 %d5, %d2, %d3;\nst.global.u32 [%d5], %r9;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("clamp_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let lo: u32 = 100;
        let hi: u32 = 900;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        for i in 0..n as usize { input[i] = (i as u32 * 37 + 11) % 1000; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut plo: c_uint = lo;
        let mut phi: c_uint = hi;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut plo as *mut c_uint as *mut c_void, &mut phi as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: clamp each value to [lo, hi].
        let mut all_exact = true;
        for i in 0..n as usize {
            let v = input[i];
            let expected = if v < lo { lo } else if v > hi { hi } else { v };
            if out[i] != expected { all_exact = false; }
        }
        println!("Clamp_u32 check: {} (out[0]={} expected={}, all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, out[0], { let v = input[0]; if v < lo { lo } else if v > hi { hi } else { v } }, all_exact);
    }
}
