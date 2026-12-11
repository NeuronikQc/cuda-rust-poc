// Dot product of two 65536-element integer signals in double precision.
// Accumulator zeroed with cvt.rn.f64.u32 from an explicitly zeroed register;
// mul.f64 + add.f64 per element; atom.global.add.f64 into a single
// accumulator. Sum <= 65536*15*15 = 14,745,600 < 2^53 -> exact in f64,
// bit-exact vs a u64 CPU reference. Accumulator zeroed host-side
// (cuMemsetD8 returns 201 on GB10).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry dot_f64_big(.param .u64 A, .param .u64 B, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %fd1, [%d4];\nadd.u64 %d5, %d2, %d3;\nld.global.f64 %fd2, [%d5];\nmul.f64 %fd3, %fd1, %fd2;\nld.param.u64 %d6, [out];\natom.global.add.f64 %fd4, [%d6], %fd3;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("dot_f64_big").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, (n as usize) * 8, 1), cuMemAllocManaged(&mut hB, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, 8, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut f64, n as usize);
        let B = std::slice::from_raw_parts_mut(hB as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, 1);
        for i in 0..n as usize { A[i] = (((i as u32) * 13 + 5) % 16) as f64; B[i] = (((i as u32) * 29 + 3) % 16) as f64; }
        out[0] = 0.0;
        let mut pA: *mut c_void = hA;
        let mut pB: *mut c_void = hB;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pA as *mut *mut c_void as *mut c_void, &mut pB as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: sum of A[i]*B[i] in u64.
        let mut ref_sum: u64 = 0;
        for i in 0..n as usize { ref_sum += (A[i] as u64) * (B[i] as u64); }
        let gpu_sum = out[0] as u64;
        println!("Dot_f64_big check: {} (gpu={} ref={})", if gpu_sum == ref_sum { "EXACT" } else { "MISMATCH" }, gpu_sum, ref_sum);
    }
}
