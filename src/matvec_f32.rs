// Matrix-vector product y = A*x, A is 128x128, integer-valued. Mirrors
// matvec_f64 but in f32: one thread per output row, K loop with mul.f32 +
// add.f32. Accumulator zeroed with cvt.rn.f32.u32 from an explicitly zeroed
// register. Values are small integers so all products and the row sums are
// exactly representable in f32 (integers < 2^24), bit-exact vs a u64 CPU
// reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matvec_f32(.param .u64 A, .param .u64 x, .param .u64 y, .param .u32 rows, .param .u32 cols)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f32 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [rows];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [x];\nld.param.u64 %d3, [y];\nld.param.u32 %r5, [cols];\nmov.u32 %r6, 0;\nmov.u32 %r7, 0;\ncvt.rn.f32.u32 %f1, %r7;\nLOOP:\nmul.lo.u32 %r8, %r1, %r5;\nadd.u32 %r9, %r8, %r7;\nmul.wide.u32 %d4, %r9, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f2, [%d5];\nmul.wide.u32 %d6, %r7, 4;\nadd.u64 %d7, %d2, %d6;\nld.global.f32 %f3, [%d7];\nmul.f32 %f4, %f2, %f3;\nadd.f32 %f1, %f1, %f4;\nadd.u32 %r7, %r7, 1;\nsetp.lt.u32 %p2, %r7, %r5;\n@%p2 bra LOOP;\nmul.wide.u32 %d8, %r1, 4;\nadd.u64 %d9, %d3, %d8;\nst.global.f32 [%d9], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matvec_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let rows: u32 = 128;
        let cols: u32 = 128;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hx: *mut c_void = ptr::null_mut();
        let mut hy: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, (rows as usize * cols as usize) * 4, 1), cuMemAllocManaged(&mut hx, (cols as usize) * 4, 1), cuMemAllocManaged(&mut hy, (rows as usize) * 4, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f32, (rows as usize * cols as usize));
        let x = std::slice::from_raw_parts_mut(hx as *mut f32, cols as usize);
        let y = std::slice::from_raw_parts_mut(hy as *mut f32, rows as usize);
        for i in 0..rows as usize { for j in 0..cols as usize { A[i * cols as usize + j] = (((i + j) % 16) as u32) as f32; } }
        for j in 0..cols as usize { x[j] = (((j as u32) * 7 + 3) % 16) as f32; }
        for v in y.iter_mut() { *v = 0.0; }
        let mut pA: *mut c_void = hA;
        let mut px: *mut c_void = hx;
        let mut py: *mut c_void = hy;
        let mut prows: c_uint = rows;
        let mut pcols: c_uint = cols;
        let mut params: [*mut c_void; 5] = [&mut pA as *mut *mut c_void as *mut c_void, &mut px as *mut *mut c_void as *mut c_void, &mut py as *mut *mut c_void as *mut c_void, &mut prows as *mut c_uint as *mut c_void, &mut pcols as *mut c_uint as *mut c_void];
        let threads: c_uint = 128;
        let blocks: c_uint = (rows + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: u64 integer arithmetic.
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..rows as usize {
            let mut ref_sum: u64 = 0;
            for j in 0..cols as usize { ref_sum += (A[i * cols as usize + j] as u32 as u64) * (x[j] as u32 as u64); }
            if (y[i] as u32 as u64) != ref_sum { if first_bad < 0 { first_bad = i as isize; expected_val = ref_sum; } ok = false; }
        }
        if first_bad >= 0 { println!("bad row {}: got {} expected {}", first_bad, y[first_bad as usize], expected_val as f32); }
        println!("Matvec_f32 check: {} (y[0]={} y[127]={})", if ok { "EXACT" } else { "MISMATCH" }, y[0], y[(rows - 1) as usize]);
    }
}
