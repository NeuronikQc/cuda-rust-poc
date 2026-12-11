// Naive matrix multiplication C = A*B (256x256), one thread per output element.
// N is fixed to 256 in the PTX (shr 8 / and 255 / stride 256).
// Values are small integers (< 2^24): f32 arithmetic is exact on both sides,
// so the GPU result must equal the CPU triple loop bit for bit.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matmul(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 N)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<8>;\n.reg .f32 %f<4>;\n.reg .pred %p<3>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [N];\nmul.lo.u32 %r5, %r4, %r4;\nsetp.ge.u32 %p1, %r1, %r5;\n@%p1 bra END;\nshr.u32 %r6, %r1, 8;\nand.b32 %r7, %r1, 255;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nld.param.u64 %d3, [C];\nmov.u32 %r8, 0;\nmov.f32 %f1, 0f00000000;\nLOOP:\nsetp.ge.u32 %p2, %r8, %r4;\n@%p2 bra ENDLOOP;\nmul.lo.u32 %r9, %r6, 256;\nadd.u32 %r9, %r9, %r8;\nmul.wide.u32 %d4, %r9, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f2, [%d5];\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r7;\nmul.wide.u32 %d6, %r10, 4;\nadd.u64 %d7, %d2, %d6;\nld.global.f32 %f3, [%d7];\nfma.rn.f32 %f1, %f2, %f3, %f1;\nadd.u32 %r8, %r8, 1;\nbra LOOP;\nENDLOOP:\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d3, %d4;\nst.global.f32 [%d5], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matmul").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: usize = 256;
        let nn = n * n;
        let bytes = nn * 4;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hC: *mut c_void = ptr::null_mut();
        println!("AllocManaged A: {}", cuMemAllocManaged(&mut hA, bytes, 1));
        println!("AllocManaged B: {}", cuMemAllocManaged(&mut hB, bytes, 1));
        println!("AllocManaged C: {}", cuMemAllocManaged(&mut hC, bytes, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f32, nn);
        let B = std::slice::from_raw_parts_mut(hB as *mut f32, nn);
        let C = std::slice::from_raw_parts_mut(hC as *mut f32, nn);
        for i in 0..nn { A[i] = (i % 5) as f32; B[i] = ((i * 3) % 7) as f32; C[i] = -1.0; }
        // CPU reference triple loop (same order; exact integer-valued f32)
        let mut refC = vec![0.0f32; nn];
        for i in 0..n { for j in 0..n { let mut acc = 0.0f32; for k in 0..n { acc += A[i * n + k] * B[k * n + j]; } refC[i * n + j] = acc; } }
        let mut pa0: *mut c_void = hA;
        let mut pa1: *mut c_void = hB;
        let mut pa2: *mut c_void = hC;
        let mut pn: c_uint = n as c_uint;
        let mut params: [*mut c_void; 4] = [&mut pa0 as *mut *mut c_void as *mut c_void, &mut pa1 as *mut *mut c_void as *mut c_void, &mut pa2 as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = ((nn as u32) + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let ok = (0..nn).all(|i| C[i] == refC[i]);
        println!("Exact result: {}", if ok { "YES" } else { "NO" });
        println!("sample C[0]={} C[65535]={}", C[0], C[65535]);
    }
}