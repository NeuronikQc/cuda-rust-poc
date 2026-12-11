// Inclusive prefix sum of 4096 f64 elements in a single block of 1024
// threads, each thread handling 4 contiguous elements. Three buffers:
// totals (preserved thread totals), bufA/bufB (Hillis-Steele ping-pong
// scan). Phase 1: each thread computes the local inclusive prefix of its 4
// elements into out[] and its total into totals[tid]. Phase 2: copy totals
// to bufA, Hillis-Steele scan (10 steps, d=1..512) with bar.sync between
// phases; the result lands in bufA (after an odd number of swaps, k=9).
// Phase 3: base = bufA[tid] - totals[tid] (exclusive prefix); out[tid*4+j]
// += base. Max prefix = 4096*255 = 1,044,480 < 2^53 -> exact in f64,
// bit-exact vs a u64 CPU reference. bar.sync is the validated
// synchronization instruction.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry prefix_f64_bar(.param .u64 in, .param .u64 out, .param .u64 totals, .param .u64 bufA, .param .u64 bufB, .param .u32 n)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<24>;\n.reg .f64 %fd<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nld.param.u32 %r2, [n];\nsetp.ge.u32 %p1, %r1, 1024;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nld.param.u64 %d3, [totals];\nmul.lo.u32 %r3, %r1, 4;\nmov.u32 %r4, 0;\ncvt.rn.f64.u32 %fd1, %r4;\nmov.u32 %r5, 0;\nP1L:\nsetp.ge.u32 %p2, %r5, 4;\n@%p2 bra P1S;\nadd.u32 %r6, %r3, %r5;\nmul.wide.u32 %d4, %r6, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nadd.f64 %fd1, %fd1, %fd2;\nmul.wide.u32 %d6, %r6, 8;\nadd.u64 %d7, %d2, %d6;\nst.global.f64 [%d7], %fd1;\nadd.u32 %r5, %r5, 1;\nbra P1L;\nP1S:\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d3, %d8;\nst.global.f64 [%d9], %fd1;\nbar.sync 0;\nld.param.u64 %d10, [bufA];\nmul.wide.u32 %d11, %r1, 8;\nadd.u64 %d12, %d3, %d11;\nld.global.f64 %fd3, [%d12];\nadd.u64 %d13, %d10, %d11;\nst.global.f64 [%d13], %fd3;\nbar.sync 0;\n// HS step d=1 src=bufA dst=bufB\nld.param.u64 %d14, [bufA];\nld.param.u64 %d15, [bufB];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 1;\n@%p3 bra H0C;\nbra H0S;\nH0C:\nsub.u32 %r7, %r1, 1;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH0S:\nbar.sync 0;\n// HS step d=2 src=bufB dst=bufA\nld.param.u64 %d14, [bufB];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 2;\n@%p3 bra H1C;\nbra H1S;\nH1C:\nsub.u32 %r7, %r1, 2;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH1S:\nbar.sync 0;\n// HS step d=4 src=bufA dst=bufB\nld.param.u64 %d14, [bufA];\nld.param.u64 %d15, [bufB];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 4;\n@%p3 bra H2C;\nbra H2S;\nH2C:\nsub.u32 %r7, %r1, 4;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH2S:\nbar.sync 0;\n// HS step d=8 src=bufB dst=bufA\nld.param.u64 %d14, [bufB];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 8;\n@%p3 bra H3C;\nbra H3S;\nH3C:\nsub.u32 %r7, %r1, 8;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH3S:\nbar.sync 0;\n// HS step d=16 src=bufA dst=bufB\nld.param.u64 %d14, [bufA];\nld.param.u64 %d15, [bufB];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 16;\n@%p3 bra H4C;\nbra H4S;\nH4C:\nsub.u32 %r7, %r1, 16;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH4S:\nbar.sync 0;\n// HS step d=32 src=bufB dst=bufA\nld.param.u64 %d14, [bufB];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 32;\n@%p3 bra H5C;\nbra H5S;\nH5C:\nsub.u32 %r7, %r1, 32;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH5S:\nbar.sync 0;\n// HS step d=64 src=bufA dst=bufB\nld.param.u64 %d14, [bufA];\nld.param.u64 %d15, [bufB];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 64;\n@%p3 bra H6C;\nbra H6S;\nH6C:\nsub.u32 %r7, %r1, 64;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH6S:\nbar.sync 0;\n// HS step d=128 src=bufB dst=bufA\nld.param.u64 %d14, [bufB];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 128;\n@%p3 bra H7C;\nbra H7S;\nH7C:\nsub.u32 %r7, %r1, 128;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH7S:\nbar.sync 0;\n// HS step d=256 src=bufA dst=bufB\nld.param.u64 %d14, [bufA];\nld.param.u64 %d15, [bufB];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 256;\n@%p3 bra H8C;\nbra H8S;\nH8C:\nsub.u32 %r7, %r1, 256;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH8S:\nbar.sync 0;\n// HS step d=512 src=bufB dst=bufA\nld.param.u64 %d14, [bufB];\nld.param.u64 %d15, [bufA];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d14, %d16;\nld.global.f64 %fd4, [%d17];\nadd.u64 %d18, %d15, %d16;\nst.global.f64 [%d18], %fd4;\nbar.sync 0;\nsetp.ge.u32 %p3, %r1, 512;\n@%p3 bra H9C;\nbra H9S;\nH9C:\nsub.u32 %r7, %r1, 512;\nmul.wide.u32 %d19, %r7, 8;\nadd.u64 %d20, %d14, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd6, %fd4, %fd5;\nadd.u64 %d21, %d15, %d16;\nst.global.f64 [%d21], %fd6;\nH9S:\nbar.sync 0;\nld.param.u64 %d22, [bufA];\nld.param.u64 %d23, [totals];\nmul.wide.u32 %d16, %r1, 8;\nadd.u64 %d17, %d22, %d16;\nld.global.f64 %fd7, [%d17];\nadd.u64 %d18, %d23, %d16;\nld.global.f64 %fd4, [%d18];\nsub.f64 %fd7, %fd7, %fd4;\nmul.lo.u32 %r8, %r1, 4;\nmov.u32 %r9, 0;\nP3L:\nsetp.ge.u32 %p4, %r9, 4;\n@%p4 bra P3S;\nadd.u32 %r10, %r8, %r9;\nmul.wide.u32 %d19, %r10, 8;\nadd.u64 %d20, %d2, %d19;\nld.global.f64 %fd5, [%d20];\nadd.f64 %fd5, %fd5, %fd7;\nst.global.f64 [%d20], %fd5;\nadd.u32 %r9, %r9, 1;\nbra P3L;\nP3S:\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("prefix_f64_bar").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let nthreads: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut htot: *mut c_void = ptr::null_mut();
        let mut hbufA: *mut c_void = ptr::null_mut();
        let mut hbufB: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1), cuMemAllocManaged(&mut htot, (nthreads as usize) * 8, 1), cuMemAllocManaged(&mut hbufA, (nthreads as usize) * 8, 1), cuMemAllocManaged(&mut hbufB, (nthreads as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        let totals = std::slice::from_raw_parts_mut(htot as *mut f64, nthreads as usize);
        let bufA = std::slice::from_raw_parts_mut(hbufA as *mut f64, nthreads as usize);
        let bufB = std::slice::from_raw_parts_mut(hbufB as *mut f64, nthreads as usize);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        for v in out.iter_mut() { *v = 0.0; }
        for v in totals.iter_mut() { *v = 0.0; }
        for v in bufA.iter_mut() { *v = 0.0; }
        for v in bufB.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut ptot: *mut c_void = htot;
        let mut pbufA: *mut c_void = hbufA;
        let mut pbufB: *mut c_void = hbufB;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 6] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut ptot as *mut *mut c_void as *mut c_void, &mut pbufA as *mut *mut c_void as *mut c_void, &mut pbufB as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, nthreads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: u64 prefix sum of all elements.
        let mut acc: u64 = 0;
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            acc += input[i] as u64;
            if (out[i] as u64) != acc { if first_bad < 0 { first_bad = i as isize; expected_val = acc; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val as f64); }
        println!("Prefix_f64_bar check: {} (out[0]={} out[4095]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
