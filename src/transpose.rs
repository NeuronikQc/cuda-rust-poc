// Matrix transpose: 1024x1024 f32, out[j*N+i] = in[i*N+j].
// Index decomposition with shr/and (N = 1024, power of two).
// Small integer values: the f32 copy is exact, compared bit-for-bit
// against a CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry transpose(.param .u64 in, .param .u64 out, .param .u32 N)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .f32 %f<4>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [N];\nmul.lo.u32 %r5, %r4, %r4;\nsetp.ge.u32 %p1, %r1, %r5;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\n// i = idx / 1024 ; j = idx % 1024 (N is a power of two)\nshr.u32 %r6, %r1, 10;\nand.b32 %r7, %r1, 1023;\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.f32 %f1, [%d4];\nmul.lo.u32 %r8, %r7, 1024;\nadd.u32 %r8, %r8, %r6;\nmul.wide.u32 %d5, %r8, 4;\nadd.u64 %d6, %d2, %d5;\nst.global.f32 [%d6], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("transpose").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: usize = 1024;
        let nn = n * n;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged in: {}", cuMemAllocManaged(&mut hin, nn * 4, 1));
        println!("AllocManaged out: {}", cuMemAllocManaged(&mut hout, nn * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, nn);
        let output = std::slice::from_raw_parts_mut(hout as *mut f32, nn);
        for i in 0..nn { input[i] = (i % 97) as f32; output[i] = -1.0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n as c_uint;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = ((nn as u32) + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[j*N+i] = in[i*N+j]
        let mut ok = true;
        for i in 0..n { for j in 0..n { if output[j * n + i] != input[i * n + j] { ok = false; } } }
        println!("Exact result: {}", if ok { "YES" } else { "NO" });
        println!("sample out[0]={} out[1023]={} out[1048575]={}", output[0], output[1023], output[1048575]);
    }
}