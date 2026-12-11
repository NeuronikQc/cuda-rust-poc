// Two-level floating-point prefix sum over 4096 elements (values i as f32).
// Intra-warp scan with shfl.sync + add.f32; warp totals in global memory;
// prefix across preceding warps. All partial sums are integers < 2^24, so
// f32 addition is exact and order-independent -> bit-exact vs CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry prefix_f32(.param .u64 in, .param .u64 out, .param .u64 warp_totals, .param .u32 n)\n{\n.reg .u32 %r<32>;\n.reg .u64 %d<16>;\n.reg .f32 %f<16>;\n.reg .b32 %b<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.f32 %f1, [%d3];\nmov.b32 %b1, %f1;\nmov.u32 %r20, 1;\nWLOOP:\nand.b32 %r7, %r3, 31;\nsub.u32 %r8, %r7, %r20;\nshfl.sync.b32.up %b2, %b1, %r20, 32, 0xffffffff;\nmov.b32 %f2, %b1;\nmov.b32 %f3, %b2;\nsetp.ge.s32 %p1, %r8, 0;\n@%p1 add.f32 %f4, %f2, %f3;\n@%p1 mov.b32 %b1, %f4;\nmul.lo.u32 %r12, %r20, 2;\nmov.u32 %r20, %r12;\nsetp.ge.u32 %p2, %r20, 32;\n@%p2 bra WDONE;\nbra WLOOP;\nWDONE:\nand.b32 %r14, %r3, 31;\nsetp.eq.u32 %p3, %r14, 31;\n@%p3 bra WTOTAL;\nbra SKIPWT;\nWTOTAL:\nmov.u32 %r15, %r1;\ndiv.u32 %r16, %r15, 256;\nmul.lo.u32 %r17, %r16, 8;\nmov.u32 %r19, %r3;\ndiv.u32 %r19, %r19, 32;\nadd.u32 %r18, %r17, %r19;\nld.param.u64 %d4, [warp_totals];\nmul.wide.u32 %d5, %r18, 4;\nadd.u64 %d6, %d4, %d5;\nmov.b32 %f5, %b1;\nst.global.f32 [%d6], %f5;\nSKIPWT:\nbar.sync 0;\nmov.u32 %r21, %r1;\ndiv.u32 %r22, %r21, 256;\nmul.lo.u32 %r23, %r22, 8;\nmov.u32 %r24, %r3;\ndiv.u32 %r24, %r24, 32;\nadd.u32 %r24, %r23, %r24;\nmov.f32 %f6, 0f00000000;\nmov.u32 %r26, 0;\nPLOOP:\nsetp.ge.u32 %p4, %r26, %r24;\n@%p4 bra PDONE;\nld.param.u64 %d7, [warp_totals];\nmul.wide.u32 %d8, %r26, 4;\nadd.u64 %d9, %d7, %d8;\nld.global.f32 %f7, [%d9];\nadd.f32 %f6, %f6, %f7;\nadd.u32 %r26, %r26, 1;\nbra PLOOP;\nPDONE:\nmov.b32 %f8, %b1;\nadd.f32 %f9, %f8, %f6;\nld.param.u64 %d10, [out];\nmul.wide.u32 %d11, %r1, 4;\nadd.u64 %d12, %d10, %d11;\nst.global.f32 [%d12], %f9;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("prefix_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut hwt: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1), cuMemAllocManaged(&mut hwt, 128 * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f32, n as usize);
        for i in 0..n as usize { input[i] = i as f32; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pwt: *mut c_void = hwt;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pwt as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..n as usize {
            let expected = (i as u32 * (i as u32 + 1) / 2) as f32;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0f32); }
        println!("Prefix_f32 check: {} (out[0]={} out[4095]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
