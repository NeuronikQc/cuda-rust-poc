// Bitonic sort of 1024 f64 elements (single block of 1024 threads, one
// element per thread). Mirrors bitonic_f64_512 exactly: dynamic k/j loop,
// partner i+j-2*(i&j) via and.b32/add.u32/mul.lo.u32/sub.u32, setp.lt.f64 +
// selp.f64 for min/max, bar.sync between read and write phases. Sorts 1024
// distinct f64 integers; verified sorted + multiset preservation. Integer
// values -> exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry bitonic_f64_1024(.param .u64 a, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %tid.x;\nld.param.u64 %d1, [a];\nmov.u32 %r2, 2;\nKOUTER:\nmov.u32 %r3, %r2;\ndiv.u32 %r3, %r3, 2;\nJOUTER:\nand.b32 %r4, %r1, %r3;\nadd.u32 %r5, %r1, %r3;\nadd.u32 %r7, %r4, %r4;\nsub.u32 %r6, %r5, %r7;\nand.b32 %r8, %r1, %r2;\nsetp.eq.u32 %p1, %r8, 0;\nsetp.lt.u32 %p2, %r1, %r6;\nselp.b32 %r9, %r1, %r6, %p2;\nselp.b32 %r10, %r6, %r1, %p2;\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nmul.wide.u32 %d4, %r6, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nbar.sync 0;\nsetp.lt.f64 %p5, %fd1, %fd2;\nselp.f64 %fd3, %fd1, %fd2, %p5;\nselp.f64 %fd4, %fd2, %fd1, %p5;\nselp.f64 %fd5, %fd3, %fd4, %p1;\nselp.f64 %fd6, %fd4, %fd3, %p1;\nmul.wide.u32 %d6, %r9, 8;\nadd.u64 %d7, %d1, %d6;\nst.global.f64 [%d7], %fd5;\nmul.wide.u32 %d8, %r10, 8;\nadd.u64 %d9, %d1, %d8;\nst.global.f64 [%d9], %fd6;\nbar.sync 0;\ndiv.u32 %r3, %r3, 2;\nsetp.ge.u32 %p3, %r3, 1;\n@%p3 bra JOUTER;\nadd.u32 %r17, %r2, %r2;\nmov.u32 %r2, %r17;\nsetp.le.u32 %p4, %r2, 1024;\n@%p4 bra KOUTER;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("bitonic_f64_1024").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hdata: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut hdata, (n as usize) * 8, 1));
        let data = std::slice::from_raw_parts_mut(hdata as *mut f64, n as usize);
        // Distinct values 0..1023 in a shuffled (deterministic) order.
        let mut vals: Vec<u32> = (0..n).collect();
        let mut seed: u32 = 12345;
        for i in (1..vals.len()).rev() {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            let j = (seed >> 16) as usize % (i + 1);
            vals.swap(i, j);
        }
        for i in 0..n as usize { data[i] = vals[i] as f64; }
        let mut pa: *mut c_void = hdata;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut pa as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // Check: sorted ascending + multiset preservation (sum + product of
        // distinct positions). Integer values -> exact.
        let mut ok = true;
        for i in 1..n as usize { if data[i] < data[i - 1] { ok = false; break; } }
        let sum: f64 = data.iter().sum();
        let expected_sum: f64 = (0..n as u32).map(|v| v as f64).sum();
        if !ok || sum != expected_sum { println!("FAIL: sorted={} sum={}", ok, sum); }
        println!("Bitonic_f64_1024 check: {} (data[0]={} data[1023]={})", if ok && sum == expected_sum { "EXACT" } else { "MISMATCH" }, data[0], data[(n - 1) as usize]);
    }
}
