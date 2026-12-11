// Inclusive prefix sum (scan) of 1024 f64 elements via Hillis-Steele:
// single block of 1024 threads, 10 steps (d = 1..512), each step copies
// src->dst, bar.sync, combines dst[tid] += src[tid-d] for tid >= d,
// bar.sync. Buffers ping-pong between bufA and bufB (unrolled in PTX with
// explicit ld.param per step -- no mov.u64 pointer swap, which is not in the
// validated instruction set). bar.sync is the validated synchronization
// instruction. Values 0..255 -> max prefix 1024*255 = 261,120 < 2^53 ->
// exact in f64, bit-exact vs a u64 CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry scan_f64_hillis(.param .u64 in, .param .u64 out, .param .u64 bufA, .param .u64 bufB, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<16>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [bufA];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %fd1, [%d4];\nadd.u64 %d5, %d2, %d3;\nst.global.f64 [%d5], %fd1;\n// step d=1 src=bufA dst=bufB\nld.param.u64 %d6, [bufA];\nld.param.u64 %d7, [bufB];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 1;\n@%p2 bra S0C;\nbra S0S;\nS0C:\nsub.u32 %r6, %r1, 1;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS0S:\nbar.sync 0;\n// step d=2 src=bufB dst=bufA\nld.param.u64 %d6, [bufB];\nld.param.u64 %d7, [bufA];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 2;\n@%p2 bra S1C;\nbra S1S;\nS1C:\nsub.u32 %r6, %r1, 2;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS1S:\nbar.sync 0;\n// step d=4 src=bufA dst=bufB\nld.param.u64 %d6, [bufA];\nld.param.u64 %d7, [bufB];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 4;\n@%p2 bra S2C;\nbra S2S;\nS2C:\nsub.u32 %r6, %r1, 4;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS2S:\nbar.sync 0;\n// step d=8 src=bufB dst=bufA\nld.param.u64 %d6, [bufB];\nld.param.u64 %d7, [bufA];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 8;\n@%p2 bra S3C;\nbra S3S;\nS3C:\nsub.u32 %r6, %r1, 8;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS3S:\nbar.sync 0;\n// step d=16 src=bufA dst=bufB\nld.param.u64 %d6, [bufA];\nld.param.u64 %d7, [bufB];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 16;\n@%p2 bra S4C;\nbra S4S;\nS4C:\nsub.u32 %r6, %r1, 16;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS4S:\nbar.sync 0;\n// step d=32 src=bufB dst=bufA\nld.param.u64 %d6, [bufB];\nld.param.u64 %d7, [bufA];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 32;\n@%p2 bra S5C;\nbra S5S;\nS5C:\nsub.u32 %r6, %r1, 32;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS5S:\nbar.sync 0;\n// step d=64 src=bufA dst=bufB\nld.param.u64 %d6, [bufA];\nld.param.u64 %d7, [bufB];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 64;\n@%p2 bra S6C;\nbra S6S;\nS6C:\nsub.u32 %r6, %r1, 64;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS6S:\nbar.sync 0;\n// step d=128 src=bufB dst=bufA\nld.param.u64 %d6, [bufB];\nld.param.u64 %d7, [bufA];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 128;\n@%p2 bra S7C;\nbra S7S;\nS7C:\nsub.u32 %r6, %r1, 128;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS7S:\nbar.sync 0;\n// step d=256 src=bufA dst=bufB\nld.param.u64 %d6, [bufA];\nld.param.u64 %d7, [bufB];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 256;\n@%p2 bra S8C;\nbra S8S;\nS8C:\nsub.u32 %r6, %r1, 256;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS8S:\nbar.sync 0;\n// step d=512 src=bufB dst=bufA\nld.param.u64 %d6, [bufB];\nld.param.u64 %d7, [bufA];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d6, %d8;\nld.global.f64 %fd1, [%d9];\nadd.u64 %d10, %d7, %d8;\nst.global.f64 [%d10], %fd1;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 512;\n@%p2 bra S9C;\nbra S9S;\nS9C:\nsub.u32 %r6, %r1, 512;\nmul.wide.u32 %d11, %r6, 8;\nadd.u64 %d12, %d6, %d11;\nld.global.f64 %fd2, [%d12];\nadd.f64 %fd3, %fd1, %fd2;\nadd.u64 %d13, %d7, %d8;\nst.global.f64 [%d13], %fd3;\nS9S:\nbar.sync 0;\nld.param.u64 %d14, [out];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d15, %d3;\nld.global.f64 %fd1, [%d4];\nadd.u64 %d5, %d14, %d3;\nst.global.f64 [%d5], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("scan_f64_hillis").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut hbufA: *mut c_void = ptr::null_mut();
        let mut hbufB: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbufA, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbufB, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        let bufA = std::slice::from_raw_parts_mut(hbufA as *mut f64, n as usize);
        let bufB = std::slice::from_raw_parts_mut(hbufB as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        for v in bufA.iter_mut() { *v = 0.0; }
        for v in bufB.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pbufA: *mut c_void = hbufA;
        let mut pbufB: *mut c_void = hbufB;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pbufA as *mut *mut c_void as *mut c_void, &mut pbufB as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut acc: u64 = 0;
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            acc += input[i] as u64;
            if (out[i] as u64) != acc { if first_bad < 0 { first_bad = i as isize; expected_val = acc; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val as f64); }
        println!("Scan_f64_hillis check: {} (out[0]={} out[1023]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
