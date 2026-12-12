// Matrix-vector multiply for u32: y[i] = sum_k A[i][k]*x[k].
// Values 0..2, cols=32 -> max sum 128, fits u32 -> exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matvec_u32(.param .u64 A, .param .u64 x, .param .u64 y, .param .u32 M, .param .u32 K)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<12>;\n.reg .pred %p<6>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [M];\nld.param.u32 %r5, [K];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nmov.u32 %r6, 0;\nmov.u32 %r7, 0;\nLOOP:\nsetp.ge.u32 %p2, %r7, %r5;\n@%p2 bra DONE;\nld.param.u64 %d1, [A];\nmul.lo.u32 %r8, %r1, %r5;\nadd.u32 %r9, %r8, %r7;\nmul.wide.u32 %d2, %r9, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r10, [%d3];\nld.param.u64 %d4, [x];\nmul.wide.u32 %d5, %r7, 4;\nadd.u64 %d6, %d4, %d5;\nld.global.u32 %r11, [%d6];\nmul.lo.u32 %r12, %r10, %r11;\nadd.u32 %r6, %r6, %r12;\nadd.u32 %r7, %r7, 1;\nbra LOOP;\nDONE:\nld.param.u64 %d7, [y];\nmul.wide.u32 %d8, %r1, 4;\nadd.u64 %d9, %d7, %d8;\nst.global.u32 [%d9], %r6;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matvec_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let rows: u32 = 256;
        let cols: u32 = 32;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hx: *mut c_void = ptr::null_mut();
        let mut hy: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, (rows * cols * 4) as usize, 1), cuMemAllocManaged(&mut hx, (cols * 4) as usize, 1), cuMemAllocManaged(&mut hy, (rows * 4) as usize, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut u32, (rows * cols) as usize);
        let x = std::slice::from_raw_parts_mut(hx as *mut u32, cols as usize);
        let y = std::slice::from_raw_parts_mut(hy as *mut u32, rows as usize);
        for i in 0..(rows * cols) as usize { A[i] = (i as u32 * 37 + 11) % 3; }
        for i in 0..cols as usize { x[i] = (i as u32 * 53 + 7) % 3; }
        let mut pA: *mut c_void = hA;
        let mut px: *mut c_void = hx;
        let mut py: *mut c_void = hy;
        let mut pM: c_uint = rows;
        let mut pK: c_uint = cols;
        let mut params: [*mut c_void; 5] = [&mut pA as *mut *mut c_void as *mut c_void, &mut px as *mut *mut c_void as *mut c_void, &mut py as *mut *mut c_void as *mut c_void, &mut pM as *mut c_uint as *mut c_void, &mut pK as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = rows / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: y[i] = sum_k A[i*cols+k]*x[k].
        let mut all_exact = true;
        for i in 0..rows as usize {
            let mut expected: u32 = 0;
            for k in 0..cols as usize { expected += A[i * cols as usize + k] * x[k]; }
            if y[i] != expected { all_exact = false; }
        }
        let expected0: u32 = { let mut e = 0; for k in 0..cols as usize { e += A[k] * x[k]; } e };
        println!("Matvec_u32 check: {} (y[0]={} expected={}, all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, y[0], expected0, all_exact);
    }
}
