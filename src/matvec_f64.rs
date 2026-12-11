// Matrix-vector product y = A*x (GEMV) in double precision: 256x256 matrix
// (values 0..15), one thread per row, K loop with mul.f64 + add.f64.
// Accumulator zeroed with cvt.rn.f64.u32 (mov.f64 immediate is rejected by
// the driver, 218). Sum of 256 products <= 256*15*15 = 57,600 < 2^53 ->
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matvec_f64(.param .u64 A, .param .u64 x, .param .u64 y, .param .u32 rows, .param .u32 cols)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [rows];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [x];\nld.param.u64 %d3, [y];\nld.param.u32 %r5, [cols];\nmov.u32 %r6, 0;\nmov.u32 %r7, 0;\ncvt.rn.f64.u32 %fd1, %r7;\nLOOP:\nmul.lo.u32 %r8, %r1, %r5;\nadd.u32 %r9, %r8, %r7;\nmul.wide.u32 %d4, %r9, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nmul.wide.u32 %d6, %r7, 8;\nadd.u64 %d7, %d2, %d6;\nld.global.f64 %fd3, [%d7];\nmul.f64 %fd4, %fd2, %fd3;\nadd.f64 %fd1, %fd1, %fd4;\nadd.u32 %r7, %r7, 1;\nsetp.lt.u32 %p2, %r7, %r5;\n@%p2 bra LOOP;\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d3, %d8;\nst.global.f64 [%d9], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matvec_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let side: u32 = 256;
        let na: usize = (side * side) as usize;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hx: *mut c_void = ptr::null_mut();
        let mut hy: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, na * 8, 1), cuMemAllocManaged(&mut hx, (side as usize) * 8, 1), cuMemAllocManaged(&mut hy, (side as usize) * 8, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f64, na);
        let x = std::slice::from_raw_parts_mut(hx as *mut f64, side as usize);
        let y = std::slice::from_raw_parts_mut(hy as *mut f64, side as usize);
        for i in 0..na { A[i] = (((i as u32) * 13 + 5) % 16) as f64; }
        for i in 0..side as usize { x[i] = (((i as u32) * 29 + 3) % 16) as f64; }
        let mut pA: *mut c_void = hA;
        let mut px: *mut c_void = hx;
        let mut py: *mut c_void = hy;
        let mut prows: c_uint = side;
        let mut pcols: c_uint = side;
        let mut params: [*mut c_void; 5] = [&mut pA as *mut *mut c_void as *mut c_void, &mut px as *mut *mut c_void as *mut c_void, &mut py as *mut *mut c_void as *mut c_void, &mut prows as *mut c_uint as *mut c_void, &mut pcols as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = side / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        // Reference computed from the integer-valued inputs (exact in u64).
        for row in 0..side as usize {
            let mut acc: u64 = 0;
            for k in 0..side as usize { acc += (A[row * side as usize + k] as u64) * (x[k] as u64); }
            if (y[row] as u64) != acc { if first_bad < 0 { first_bad = row as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad row {}: got {} expected {}", first_bad, y[first_bad as usize], 0.0f64); }
        println!("Matvec_f64 check: {} (y[0]={} y[255]={})", if ok { "EXACT" } else { "MISMATCH" }, y[0], y[(side - 1) as usize]);
    }
}
