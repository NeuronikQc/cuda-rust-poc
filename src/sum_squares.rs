// Sum of squares: sum_{i=0}^{n-1} i*i with atom.global.add.u64.
// PTX instructions covered: mul.wide.u32 (u32 x u32 -> u64, exact squaring)
// and atom.global.add.u64 (64-bit atomic accumulation).
// n = 65536; the GPU u64 accumulation is exact and compared against a
// u128 CPU reference (no floating point, no ordering dependence).
// Note: atom.global.add.u64 requires a .u64 source operand; passing a .u32
// register makes cuModuleLoadData fail with 218 (verified by bisection).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry sum_squares(.param .u64 in, .param .u64 sum, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [sum];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r5, [%d4];\nmul.wide.u32 %d6, %r5, %r5;\natom.global.add.u64 %d7, [%d2], %d6;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("sum_squares").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hsum: *mut c_void = ptr::null_mut();
        println!("AllocManaged in: {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1));
        println!("AllocManaged sum: {}", cuMemAllocManaged(&mut hsum, 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, ni as usize);
        let sum = std::slice::from_raw_parts_mut(hsum as *mut u64, 1);
        for i in 0..ni as usize { input[i] = i as u32; }
        sum[0] = 0;
        let mut pin: *mut c_void = hin;
        let mut psum: *mut c_void = hsum;
        let mut pn: c_uint = ni;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut psum as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (ni + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // u128 CPU reference (exact)
        let mut cpu: u128 = 0;
        for i in 0..ni as u128 { cpu += i * i; }
        let ok = (sum[0] as u128) == cpu;
        println!("Sum of squares: {} expected {} {}", sum[0], cpu, if ok { "OK" } else { "MISMATCH" });
    }
}