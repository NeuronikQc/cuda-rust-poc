// Atomic floating-point histogram: 65536 integer values (0..255) counted into
// 256 float bins with atom.global.add.f32. Every bin count is an exact
// integer < 2^24, so the float accumulation is exact and order-independent;
// bit-exact vs a CPU reference count. Bins are zeroed host-side (cuMemsetD8
// returns 201 on GB10).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry hist_f32(.param .u64 in, .param .u64 hist, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .f32 %f<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\ndiv.u32 %r6, %r5, 256;\nmul.lo.u32 %r7, %r6, 256;\nsub.u32 %r8, %r5, %r7;\nld.param.u64 %d4, [hist];\nmul.wide.u32 %d5, %r8, 4;\nadd.u64 %d6, %d4, %d5;\nmov.f32 %f1, 0f3F800000;\natom.global.add.f32 %f2, [%d6], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("hist_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hhist: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hhist, 256 * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let hist = std::slice::from_raw_parts_mut(hhist as *mut f32, 256);
        for i in 0..n as usize { input[i] = ((i as u32) * 37 + 11) % 256; }
        for v in hist.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut phist: *mut c_void = hhist;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut phist as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ref_hist = [0u32; 256];
        for i in 0..n as usize { ref_hist[input[i] as usize] += 1; }
        let mut ok = true;
        let mut first_bad: isize = -1;
        for b in 0..256 { if (hist[b] as u32) != ref_hist[b] { if first_bad < 0 { first_bad = b as isize; } ok = false; } }
        if first_bad >= 0 { println!("bad bin {}: got {} expected {}", first_bad, hist[first_bad as usize], ref_hist[first_bad as usize] as f32); }
        let total: u32 = hist.iter().map(|&v| v as u32).sum();
        println!("Hist_f32 check: {} (sum={} expected={})", if ok { "EXACT" } else { "MISMATCH" }, total, n);
    }
}
