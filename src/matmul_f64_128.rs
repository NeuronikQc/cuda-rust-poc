// Matrix-matrix product C = A*B (GEMM) in double precision: 128x128x128
// (values 0..15), one thread per output element, K loop with mul.f64 +
// add.f64. Accumulator zeroed with cvt.rn.f64.u32 from an explicitly zeroed
// register (PTX .reg is NOT zero-initialized). Sum of 128 products
// <= 128*15*15 = 28,800 < 2^53 -> exact in f64, bit-exact vs a u64 CPU
// reference computed from the same input arrays. Guard uses npix (total
// elements), not the side length.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matmul_f64_128(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 side, .param .u32 npix)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [npix];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u32 %r5, [side];\ndiv.u32 %r6, %r1, %r5;\nmul.lo.u32 %r7, %r6, %r5;\nsub.u32 %r8, %r1, %r7;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nld.param.u64 %d3, [C];\nmov.u32 %r9, 0;\ncvt.rn.f64.u32 %fd1, %r9;\nmov.u32 %r10, 0;\nLOOP:\nsetp.ge.u32 %p2, %r10, %r5;\n@%p2 bra STORE;\nmul.lo.u32 %r11, %r6, %r5;\nadd.u32 %r11, %r11, %r10;\nmul.wide.u32 %d4, %r11, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nmul.lo.u32 %r12, %r10, %r5;\nadd.u32 %r12, %r12, %r8;\nmul.wide.u32 %d6, %r12, 8;\nadd.u64 %d7, %d2, %d6;\nld.global.f64 %fd3, [%d7];\nmul.f64 %fd4, %fd2, %fd3;\nadd.f64 %fd1, %fd1, %fd4;\nadd.u32 %r10, %r10, 1;\nbra LOOP;\nSTORE:\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d3, %d8;\nst.global.f64 [%d9], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matmul_f64_128").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let side: u32 = 128;
        let na: usize = (side * side) as usize;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hC: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, na * 8, 1), cuMemAllocManaged(&mut hB, na * 8, 1), cuMemAllocManaged(&mut hC, na * 8, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f64, na);
        let B = std::slice::from_raw_parts_mut(hB as *mut f64, na);
        let C = std::slice::from_raw_parts_mut(hC as *mut f64, na);
        for i in 0..na { A[i] = (((i as u32) * 13 + 5) % 16) as f64; }
        for i in 0..na { B[i] = (((i as u32) * 29 + 3) % 16) as f64; }
        for v in C.iter_mut() { *v = 0.0; }
        let mut pA: *mut c_void = hA;
        let mut pB: *mut c_void = hB;
        let mut pC: *mut c_void = hC;
        let mut pside: c_uint = side;
        let mut pnpix: c_uint = na as c_uint;
        let mut params: [*mut c_void; 5] = [&mut pA as *mut *mut c_void as *mut c_void, &mut pB as *mut *mut c_void as *mut c_void, &mut pC as *mut *mut c_void as *mut c_void, &mut pside as *mut c_uint as *mut c_void, &mut pnpix as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = na as c_uint / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        let s = side as usize;
        for row in 0..s {
            for col in 0..s {
                let mut acc: u64 = 0;
                for k in 0..s {
                    acc += (A[row * s + k] as u64) * (B[k * s + col] as u64);
                }
                let idx = row * s + col;
                if (C[idx] as u64) != acc { if first_bad < 0 { first_bad = idx as isize; expected_val = acc; } ok = false; }
            }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, C[first_bad as usize], expected_val as f64); }
        println!("Matmul_f64_128 check: {} (C[0]={} C[16383]={})", if ok { "EXACT" } else { "MISMATCH" }, C[0], C[na - 1]);
    }
}
