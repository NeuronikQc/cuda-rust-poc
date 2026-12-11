// Bitonic sort of 1024 floats in a single block (1024 threads), mirroring the
// proven integer bitonic.rs structure: both threads of a compare-swap pair
// load the same pair, min.f32/max.f32 form the pair, selp.f32 orders it by
// sort direction ((i&k)==0 ascending), and each thread stores both elements.
// bar.sync separates the read phase from the write phase of every step (the
// race fix learned in round 6). Values are integers 0..1023 cast to f32
// (exactly representable): result is bit-exact vs the identity check.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry bitonic_f32(.param .u64 a, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<12>;\n.reg .f32 %f<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nld.param.u64 %d1, [a];\nmov.u32 %r2, 2;\nKOUTER:\nmov.u32 %r3, %r2;\ndiv.u32 %r3, %r3, 2;\nJOUTER:\nand.b32 %r4, %r1, %r3;\nadd.u32 %r5, %r1, %r3;\nadd.u32 %r7, %r4, %r4;\nsub.u32 %r6, %r5, %r7;\nand.b32 %r8, %r1, %r2;\nsetp.eq.u32 %p1, %r8, 0;\nsetp.lt.u32 %p2, %r1, %r6;\nselp.b32 %r9, %r1, %r6, %p2;\nselp.b32 %r10, %r6, %r1, %p2;\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.f32 %f1, [%d3];\nmul.wide.u32 %d4, %r6, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f2, [%d5];\nbar.sync 0;\nmin.f32 %f3, %f1, %f2;\nmax.f32 %f4, %f1, %f2;\nselp.f32 %f5, %f3, %f4, %p1;\nselp.f32 %f6, %f4, %f3, %p1;\nmul.wide.u32 %d6, %r9, 4;\nadd.u64 %d7, %d1, %d6;\nst.global.f32 [%d7], %f5;\nmul.wide.u32 %d8, %r10, 4;\nadd.u64 %d9, %d1, %d8;\nst.global.f32 [%d9], %f6;\nbar.sync 0;\ndiv.u32 %r3, %r3, 2;\nsetp.ge.u32 %p3, %r3, 1;\n@%p3 bra JOUTER;\nadd.u32 %r17, %r2, %r2;\nmov.u32 %r2, %r17;\nsetp.le.u32 %p4, %r2, 1024;\n@%p4 bra KOUTER;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("bitonic_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut h: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut h, (n as usize) * 4, 1));
        let data = std::slice::from_raw_parts_mut(h as *mut f32, n as usize);
        // Reverse order input: data[i] = 1023 - i (deterministic, no RNG).
        for i in 0..n as usize { data[i] = (n - 1 - i as u32) as f32; }
        let mut ph: *mut c_void = h;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut ph as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 1024;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..n as usize { if data[i] != i as f32 { if first_bad < 0 { first_bad = i as isize; } ok = false; } }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, data[first_bad as usize], first_bad as f32); }
        println!("Bitonic_f32 check: {} (data[0]={} data[1023]={})", if ok { "EXACT" } else { "MISMATCH" }, data[0], data[(n - 1) as usize]);
    }
}
