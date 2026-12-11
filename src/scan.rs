// Inclusive prefix sum (scan) of 4096 elements: two-level parallel scan.
// Level 1: within-warp inclusive scan via shfl.sync.b32.up (5 operands, width 32,
//   mask 0xffffffff — form verified against the driver by bisection on the result).
// Level 2: lane 31 of each warp writes the warp total to warp_totals[warp_gid];
//   after bar.sync, every thread adds the warp totals of the preceding warps of
//   its block. Integer values: exact result vs a CPU running sum.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry scan(.param .u64 in, .param .u64 out, .param .u64 warp_totals, .param .u32 n)\n{\n.reg .u32 %r<32>;\n.reg .u64 %d<16>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nmov.u32 %r6, %r5;\nmov.u32 %r20, 1;\nWLOOP:\nand.b32 %r7, %r3, 31;\nsub.u32 %r8, %r7, %r20;\nshfl.sync.b32.up %r9, %r6, %r20, 32, 0xffffffff;\nsetp.ge.s32 %p1, %r8, 0;\n@%p1 mov.u32 %r10, %r9;\n@%p1 bra WADD;\nmov.u32 %r10, 0;\nWADD:\nadd.u32 %r11, %r6, %r10;\nmov.u32 %r6, %r11;\nmul.lo.u32 %r12, %r20, 2;\nmov.u32 %r20, %r12;\nsetp.ge.u32 %p2, %r20, 32;\n@%p2 bra WDONE;\nbra WLOOP;\nWDONE:\nmov.u32 %r13, %r3;\nand.b32 %r14, %r13, 31;\nsetp.eq.u32 %p3, %r14, 31;\n@%p3 bra WTOTAL;\nbra SKIPWT;\nWTOTAL:\nmov.u32 %r15, %r1;\ndiv.u32 %r16, %r15, 256;\nmul.lo.u32 %r17, %r16, 8;\nmov.u32 %r19, %r3;\ndiv.u32 %r19, %r19, 32;\nadd.u32 %r18, %r17, %r19;\nld.param.u64 %d4, [warp_totals];\nmul.wide.u32 %d5, %r18, 4;\nadd.u64 %d6, %d4, %d5;\nst.global.u32 [%d6], %r6;\nSKIPWT:\nbar.sync 0;\nmov.u32 %r21, %r1;\ndiv.u32 %r22, %r21, 256;\nmul.lo.u32 %r23, %r22, 8;\nmov.u32 %r24, %r3;\ndiv.u32 %r24, %r24, 32;\nadd.u32 %r24, %r23, %r24;\nmov.u32 %r25, 0;\nmov.u32 %r26, 0;\nPLOOP:\nsetp.ge.u32 %p4, %r26, %r24;\n@%p4 bra PDONE;\nld.param.u64 %d7, [warp_totals];\nmul.wide.u32 %d8, %r26, 4;\nadd.u64 %d9, %d7, %d8;\nld.global.u32 %r28, [%d9];\nadd.u32 %r25, %r25, %r28;\nadd.u32 %r26, %r26, 1;\nbra PLOOP;\nPDONE:\nadd.u32 %r29, %r6, %r25;\nld.param.u64 %d10, [out];\nmul.wide.u32 %d11, %r1, 4;\nadd.u64 %d12, %d10, %d11;\nst.global.u32 [%d12], %r29;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("scan").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni: u32 = 4096;
        let warps: u32 = ni / 32; // 128 warps
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut hwt: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hout, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hwt, (warps as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, ni as usize);
        let output = std::slice::from_raw_parts_mut(hout as *mut u32, ni as usize);
        let warp_totals = std::slice::from_raw_parts_mut(hwt as *mut u32, warps as usize);
        for i in 0..ni as usize { input[i] = 1 + (i as u32 % 7); }
        for i in 0..warps as usize { warp_totals[i] = 0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pwt: *mut c_void = hwt;
        let mut pn: c_uint = ni;
        let mut params: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pwt as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (ni + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut acc: u64 = 0;
        let mut ok = true;
        for i in 0..ni as usize { acc += input[i] as u64; if output[i] as u64 != acc { ok = false; } }
        println!("Scan check: {} (last output {})", if ok { "EXACT" } else { "MISMATCH" }, output[(ni - 1) as usize]);
    }
}