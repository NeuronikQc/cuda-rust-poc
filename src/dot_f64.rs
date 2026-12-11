// Sum of squares of 0..4095 in double precision: cvt.rn.f64.u32 + mul.f64 +
// atom.global.add.f64 (all validated by module load). The result
// 22,898,104,320 = 4095*4096*8191/6 is an integer < 2^53, so the f64
// accumulation is exact and order-independent; bit-exact vs a u64 CPU
// reference. The accumulator is zeroed host-side (cuMemsetD8 returns 201 on
// GB10).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry dot_f64(.param .u64 in, .param .u64 sum, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\ncvt.rn.f64.u32 %fd1, %r5;\nmul.f64 %fd2, %fd1, %fd1;\nld.param.u64 %d4, [sum];\natom.global.add.f64 %fd3, [%d4], %fd2;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("dot_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hsum: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hsum, 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let sum = std::slice::from_raw_parts_mut(hsum as *mut f64, 1);
        for i in 0..n as usize { input[i] = i as u32; }
        sum[0] = 0.0;
        let mut pin: *mut c_void = hin;
        let mut psum: *mut c_void = hsum;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut psum as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ref_sum: u64 = 0;
        for i in 0..n as u64 { ref_sum += i * i; }
        let gpu_sum = sum[0] as u64;
        println!("Dot_f64 check: {} (gpu={} ref={})", if gpu_sum == ref_sum { "EXACT" } else { "MISMATCH" }, gpu_sum, ref_sum);
    }
}
