// Inclusive prefix sum of 1024 u64 integers, single block of 1024 threads,
// Hillis-Steele scan (10 steps, d=1..512) with ping-pong bufA/bufB and
// bar.sync between phases. Mirrors the proven prefix_f64_bar HS structure
// but in u64 (add.u64 + ld/st.global.u64, all validated). Values are small
// integers so the prefix sum never overflows u64; bit-exact vs a u64 CPU
// reference. Result lands in bufA after 10 steps (odd number of swaps),
// then copied to out.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry scan_u64(.param .u64 in, .param .u64 out, .param .u64 bufA, .param .u64 bufB, .param .u32 n)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<24>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nld.param.u32 %r2, [n];\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [bufA];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.u64 %d5, [%d4];\nadd.u64 %d6, %d2, %d3;\nst.global.u64 [%d6], %d5;\nbar.sync 0;\n// HS step d=1 src=bufA dst=bufB\nld.param.u64 %d7, [bufA];\nld.param.u64 %d8, [bufB];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 1;\n@%p2 bra H0C;\nbra H0S;\nH0C:\nsub.u32 %r3, %r1, 1;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH0S:\nbar.sync 0;\n// HS step d=2 src=bufB dst=bufA\nld.param.u64 %d7, [bufB];\nld.param.u64 %d8, [bufA];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 2;\n@%p2 bra H1C;\nbra H1S;\nH1C:\nsub.u32 %r3, %r1, 2;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH1S:\nbar.sync 0;\n// HS step d=4 src=bufA dst=bufB\nld.param.u64 %d7, [bufA];\nld.param.u64 %d8, [bufB];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 4;\n@%p2 bra H2C;\nbra H2S;\nH2C:\nsub.u32 %r3, %r1, 4;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH2S:\nbar.sync 0;\n// HS step d=8 src=bufB dst=bufA\nld.param.u64 %d7, [bufB];\nld.param.u64 %d8, [bufA];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 8;\n@%p2 bra H3C;\nbra H3S;\nH3C:\nsub.u32 %r3, %r1, 8;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH3S:\nbar.sync 0;\n// HS step d=16 src=bufA dst=bufB\nld.param.u64 %d7, [bufA];\nld.param.u64 %d8, [bufB];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 16;\n@%p2 bra H4C;\nbra H4S;\nH4C:\nsub.u32 %r3, %r1, 16;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH4S:\nbar.sync 0;\n// HS step d=32 src=bufB dst=bufA\nld.param.u64 %d7, [bufB];\nld.param.u64 %d8, [bufA];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 32;\n@%p2 bra H5C;\nbra H5S;\nH5C:\nsub.u32 %r3, %r1, 32;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH5S:\nbar.sync 0;\n// HS step d=64 src=bufA dst=bufB\nld.param.u64 %d7, [bufA];\nld.param.u64 %d8, [bufB];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 64;\n@%p2 bra H6C;\nbra H6S;\nH6C:\nsub.u32 %r3, %r1, 64;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH6S:\nbar.sync 0;\n// HS step d=128 src=bufB dst=bufA\nld.param.u64 %d7, [bufB];\nld.param.u64 %d8, [bufA];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 128;\n@%p2 bra H7C;\nbra H7S;\nH7C:\nsub.u32 %r3, %r1, 128;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH7S:\nbar.sync 0;\n// HS step d=256 src=bufA dst=bufB\nld.param.u64 %d7, [bufA];\nld.param.u64 %d8, [bufB];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 256;\n@%p2 bra H8C;\nbra H8S;\nH8C:\nsub.u32 %r3, %r1, 256;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH8S:\nbar.sync 0;\n// HS step d=512 src=bufB dst=bufA\nld.param.u64 %d7, [bufB];\nld.param.u64 %d8, [bufA];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d7, %d9;\nld.global.u64 %d11, [%d10];\nadd.u64 %d12, %d8, %d9;\nst.global.u64 [%d12], %d11;\nbar.sync 0;\nsetp.ge.u32 %p2, %r1, 512;\n@%p2 bra H9C;\nbra H9S;\nH9C:\nsub.u32 %r3, %r1, 512;\nmul.wide.u32 %d13, %r3, 8;\nadd.u64 %d14, %d7, %d13;\nld.global.u64 %d15, [%d14];\nadd.u64 %d16, %d11, %d15;\nadd.u64 %d17, %d8, %d9;\nst.global.u64 [%d17], %d16;\nH9S:\nbar.sync 0;\nld.param.u64 %d18, [bufA];\nld.param.u64 %d19, [out];\nmul.wide.u32 %d20, %r1, 8;\nadd.u64 %d21, %d18, %d20;\nld.global.u64 %d22, [%d21];\nadd.u64 %d23, %d19, %d20;\nst.global.u64 [%d23], %d22;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("scan_u64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut hbufA: *mut c_void = ptr::null_mut();
        let mut hbufB: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbufA, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbufB, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u64, n as usize);
        let bufA = std::slice::from_raw_parts_mut(hbufA as *mut u64, n as usize);
        let bufB = std::slice::from_raw_parts_mut(hbufB as *mut u64, n as usize);
        for i in 0..n as usize { input[i] = (((i as u64) * 37 + 11) % 256); }
        for v in out.iter_mut() { *v = 0; }
        for v in bufA.iter_mut() { *v = 0; }
        for v in bufB.iter_mut() { *v = 0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pbufA: *mut c_void = hbufA;
        let mut pbufB: *mut c_void = hbufB;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pbufA as *mut *mut c_void as *mut c_void, &mut pbufB as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: u64 prefix sum.
        let mut acc: u64 = 0;
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            acc += input[i];
            if out[i] != acc { if first_bad < 0 { first_bad = i as isize; expected_val = acc; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val); }
        println!("Scan_u64 check: {} (out[0]={} out[1023]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
