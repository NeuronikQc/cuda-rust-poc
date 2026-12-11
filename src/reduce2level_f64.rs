// Two-level reduction in double precision: 65536 elements (values 0..255)
// reduced to 256 partial sums via atom.global.add.f64 (one atomic add per
// element into partials[i % 256]), then the host sums the 256 partials.
// Total sum <= 65536*255 = 16,711,680 < 2^53 -> exact in f64, bit-exact vs
// a u64 CPU reference. Partials zeroed host-side (cuMemsetD8 returns 201 on
// GB10). The atomic add constant is 1.0 via cvt.rn.f64.u32 from an
// explicitly set register (PTX .reg is NOT zero-initialized).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry reduce2level_f64(.param .u64 in, .param .u64 partials, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nld.param.u64 %d4, [partials];\nand.b32 %r5, %r1, 255;\nmul.wide.u32 %d5, %r5, 8;\nadd.u64 %d6, %d4, %d5;\natom.global.add.f64 %fd3, [%d6], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("reduce2level_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let nparts: u32 = 256;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hpart: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hpart, (nparts as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let partials = std::slice::from_raw_parts_mut(hpart as *mut f64, nparts as usize);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        for v in partials.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut ppart: *mut c_void = hpart;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut ppart as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // Host sums the 256 partials; compare against a u64 reference.
        let mut gpu_total: u64 = 0;
        for v in partials.iter() { gpu_total += *v as u64; }
        let mut ref_total: u64 = 0;
        for i in 0..n as usize { ref_total += input[i] as u64; }
        println!("Reduce2level_f64 check: {} (gpu={} ref={})", if gpu_total == ref_total { "EXACT" } else { "MISMATCH" }, gpu_total, ref_total);
    }
}
