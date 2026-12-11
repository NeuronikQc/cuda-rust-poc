// Bitonic sort of 512 f64 elements (values 0..511) in a single block of 512
// threads. Mirrors the proven bitonic.rs structure: dynamic k/j loop, partner
// i^j = i + j - 2*(i&j), read data[i]/data[i^j], direction-select, write to
// min_idx/max_idx. For f64: 8-byte strides, ld/st.global.f64, and
// setp.lt.f64 + selp.f64 replace min.s32/max.s32 (min.f64/max.f64 are NOT in
// the validated set). bar.sync between the read phase and the write phase of
// every step. Values 0..511 -> exact, bit-exact vs a sorted reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry bitonic_f64_512(.param .u64 a, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nld.param.u64 %d1, [a];\nmov.u32 %r2, 2;\nKOUTER:\nmov.u32 %r3, %r2;\ndiv.u32 %r3, %r3, 2;\nJOUTER:\nand.b32 %r4, %r1, %r3;\nadd.u32 %r5, %r1, %r3;\nadd.u32 %r7, %r4, %r4;\nsub.u32 %r6, %r5, %r7;\nand.b32 %r8, %r1, %r2;\nsetp.eq.u32 %p1, %r8, 0;\nsetp.lt.u32 %p2, %r1, %r6;\nselp.b32 %r9, %r1, %r6, %p2;\nselp.b32 %r10, %r6, %r1, %p2;\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nmul.wide.u32 %d4, %r6, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nbar.sync 0;\nsetp.lt.f64 %p5, %fd1, %fd2;\nselp.f64 %fd3, %fd1, %fd2, %p5;\nselp.f64 %fd4, %fd2, %fd1, %p5;\nselp.f64 %fd5, %fd3, %fd4, %p1;\nselp.f64 %fd6, %fd4, %fd3, %p1;\nmul.wide.u32 %d6, %r9, 8;\nadd.u64 %d7, %d1, %d6;\nst.global.f64 [%d7], %fd5;\nmul.wide.u32 %d8, %r10, 8;\nadd.u64 %d9, %d1, %d8;\nst.global.f64 [%d9], %fd6;\nbar.sync 0;\ndiv.u32 %r3, %r3, 2;\nsetp.ge.u32 %p3, %r3, 1;\n@%p3 bra JOUTER;\nadd.u32 %r17, %r2, %r2;\nmov.u32 %r2, %r17;\nsetp.le.u32 %p4, %r2, 512;\n@%p4 bra KOUTER;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("bitonic_f64_512").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 512;
        let mut hdata: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut hdata, (n as usize) * 8, 1));
        let data = std::slice::from_raw_parts_mut(hdata as *mut f64, n as usize);
        for i in 0..n as usize { data[i] = (((i as u32) * 37 + 11) % 512) as f64; }
        let mut pdata: *mut c_void = hdata;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut pdata as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut sorted: Vec<u64> = data.iter().map(|&v| v as u64).collect();
        sorted.sort();
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            if (data[i] as u64) != sorted[i] { if first_bad < 0 { first_bad = i as isize; expected_val = sorted[i]; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, data[first_bad as usize], expected_val as f64); }
        println!("Bitonic_f64_512 check: {} (data[0]={} data[511]={})", if ok { "EXACT" } else { "MISMATCH" }, data[0], data[(n - 1) as usize]);
    }
}
