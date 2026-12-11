// Dot product of two 4096-element f32 vectors, accumulated with
// atom.global.add.f32. Values are small integers (0..15), so every product
// and the running sum are exact integers < 2^24: the f32 accumulation is
// order-independent and bit-exact vs an integer CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry dot_f32(.param .u64 a, .param .u64 b, .param .u64 sum, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<12>;\n.reg .f32 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [a];\nld.param.u64 %d2, [b];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.f32 %f1, [%d4];\nadd.u64 %d5, %d2, %d3;\nld.global.f32 %f2, [%d5];\nmul.f32 %f3, %f1, %f2;\nld.param.u64 %d6, [sum];\natom.global.add.f32 %f4, [%d6], %f3;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("dot_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let mut ha: *mut c_void = ptr::null_mut();
        let mut hb: *mut c_void = ptr::null_mut();
        let mut hs: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut ha, (n as usize) * 4, 1), cuMemAllocManaged(&mut hb, (n as usize) * 4, 1), cuMemAllocManaged(&mut hs, 4, 1));
        let A = std::slice::from_raw_parts_mut(ha as *mut f32, n as usize);
        let B = std::slice::from_raw_parts_mut(hb as *mut f32, n as usize);
        let sum = std::slice::from_raw_parts_mut(hs as *mut f32, 1);
        for i in 0..n as usize { A[i] = (((i as u32) * 13 + 5) % 16) as f32; B[i] = (((i as u32) * 29 + 3) % 16) as f32; }
        // Zero the accumulator host-side (cuMemsetD8 returns 201 on GB10).
        sum[0] = 0.0;
        let mut pa: *mut c_void = ha;
        let mut pb: *mut c_void = hb;
        let mut ps: *mut c_void = hs;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pa as *mut *mut c_void as *mut c_void, &mut pb as *mut *mut c_void as *mut c_void, &mut ps as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // Integer CPU reference (exact): sum of products of small integers.
        let mut ref_sum: u64 = 0;
        for i in 0..n as usize { ref_sum += ((A[i] as u32) * (B[i] as u32)) as u64; }
        let gpu_sum = sum[0] as u64;
        println!("Dot_f32 check: {} (gpu={} ref={})", if gpu_sum == ref_sum { "EXACT" } else { "MISMATCH" }, gpu_sum, ref_sum);
    }
}
