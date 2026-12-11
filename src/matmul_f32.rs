// 128x128x128 single-precision matrix multiply: C = A * B (row-major).
// One thread per output element, K loop with fma.rn.f32. Values are small
// integers (0..15) so every product and sum is exactly representable in f32:
// the result is bit-exact vs a CPU reference using f32::mul_add.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matmul_f32(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 side)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<16>;\n.reg .f32 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [side];\nmov.u32 %r5, 0;\nmul.lo.u32 %r5, %r4, %r4;\nsetp.ge.u32 %p1, %r1, %r5;\n@%p1 bra END;\ndiv.u32 %r6, %r1, %r4;\nmul.lo.u32 %r9, %r6, %r4;\nsub.u32 %r7, %r1, %r9;\nmov.u32 %r8, 0;\nmov.f32 %f1, 0f00000000;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nld.param.u64 %d3, [C];\nmul.lo.u32 %r10, %r6, %r4;\nLOOP:\nadd.u32 %r11, %r10, %r8;\nmul.wide.u32 %d4, %r11, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f2, [%d5];\nmul.lo.u32 %r12, %r8, %r4;\nadd.u32 %r13, %r12, %r7;\nmul.wide.u32 %d6, %r13, 4;\nadd.u64 %d7, %d2, %d6;\nld.global.f32 %f3, [%d7];\nfma.rn.f32 %f1, %f2, %f3, %f1;\nadd.u32 %r8, %r8, 1;\nsetp.lt.u32 %p2, %r8, %r4;\n@%p2 bra LOOP;\nmul.wide.u32 %d8, %r1, 4;\nadd.u64 %d9, %d3, %d8;\nst.global.f32 [%d9], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matmul_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let side: u32 = 128;
        let nn: usize = (side * side) as usize;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hC: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, nn * 4, 1), cuMemAllocManaged(&mut hB, nn * 4, 1), cuMemAllocManaged(&mut hC, nn * 4, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f32, nn);
        let B = std::slice::from_raw_parts_mut(hB as *mut f32, nn);
        let C = std::slice::from_raw_parts_mut(hC as *mut f32, nn);
        for i in 0..nn { A[i] = (((i as u32) * 13 + 5) % 16) as f32; B[i] = (((i as u32) * 29 + 3) % 16) as f32; }
        let mut pA: *mut c_void = hA;
        let mut pB: *mut c_void = hB;
        let mut pC: *mut c_void = hC;
        let mut pside: c_uint = side;
        let mut params: [*mut c_void; 4] = [&mut pA as *mut *mut c_void as *mut c_void, &mut pB as *mut *mut c_void as *mut c_void, &mut pC as *mut *mut c_void as *mut c_void, &mut pside as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = nn as c_uint / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for row in 0..side as usize {
            for col in 0..side as usize {
                let mut acc = 0.0f32;
                for k in 0..side as usize { acc = A[row * side as usize + k].mul_add(B[k * side as usize + col], acc); }
                let idx = row * side as usize + col;
                if C[idx] != acc { if first_bad < 0 { first_bad = idx as isize; } ok = false; }
            }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, C[first_bad as usize], 0.0f32); }
        println!("Matmul_f32 check: {} (C[0]={} C[16383]={})", if ok { "EXACT" } else { "MISMATCH" }, C[0], C[nn - 1]);
    }
}
