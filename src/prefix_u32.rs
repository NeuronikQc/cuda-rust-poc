// Inclusive prefix sum of a u32 array via Hillis-Steele scan in global memory.
// Single block (256 threads), offsets 1,2,4,...,128, bar.sync 0 between offsets.
// Input integer-valued (0..255) -> prefix sum in 0..16711680, fits u32 -> exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry prefix_u32(.param .u64 buf, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<6>;\n.reg .pred %p<4>;\nmov.u32 %r1, %tid.x;\nld.param.u64 %d1, [buf];\nmov.u32 %r2, 1;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L1_ADD;\nbra L1_BAR;\nL1_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 4;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL1_BAR:\nbar.sync 0;\nmov.u32 %r2, 2;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L2_ADD;\nbra L2_BAR;\nL2_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 8;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL2_BAR:\nbar.sync 0;\nmov.u32 %r2, 4;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L3_ADD;\nbra L3_BAR;\nL3_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 16;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL3_BAR:\nbar.sync 0;\nmov.u32 %r2, 8;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L4_ADD;\nbra L4_BAR;\nL4_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 32;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL4_BAR:\nbar.sync 0;\nmov.u32 %r2, 16;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L5_ADD;\nbra L5_BAR;\nL5_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 64;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL5_BAR:\nbar.sync 0;\nmov.u32 %r2, 32;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L6_ADD;\nbra L6_BAR;\nL6_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 128;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL6_BAR:\nbar.sync 0;\nmov.u32 %r2, 64;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L7_ADD;\nbra L7_BAR;\nL7_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 256;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL7_BAR:\nbar.sync 0;\nmov.u32 %r2, 128;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra L8_ADD;\nbra L8_BAR;\nL8_ADD:\nld.global.u32 %r3, [%d3];\nsub.u64 %d4, %d3, 512;\nld.global.u32 %r4, [%d4];\nadd.u32 %r5, %r3, %r4;\nst.global.u32 [%d3], %r5;\nL8_BAR:\nbar.sync 0;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("prefix_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 256;
        let mut hbuf: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut hbuf, (n as usize) * 4, 1));
        let buf = std::slice::from_raw_parts_mut(hbuf as *mut u32, n as usize);
        for i in 0..n as usize { buf[i] = ((i as u32 * 37 + 11) % 256); }
        let mut pbuf: *mut c_void = hbuf;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut pbuf as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = 1;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: inclusive prefix sum.
        let mut expected: Vec<u32> = Vec::with_capacity(n as usize);
        let mut running: u32 = 0;
        for i in 0..n as usize { running = running.wrapping_add(((i as u32 * 37 + 11) % 256)); expected.push(running); }
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u32 = 0;
        for i in 0..n as usize {
            if buf[i] != expected[i] { if first_bad < 0 { first_bad = i as isize; expected_val = expected[i]; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, buf[first_bad as usize], expected_val); }
        println!("Prefix_u32 check: {} (buf[0]={} buf[255]={})", if ok { "EXACT" } else { "MISMATCH" }, buf[0], buf[(n - 1) as usize]);
    }
}
