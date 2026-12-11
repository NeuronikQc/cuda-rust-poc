// 2D joint histogram of two 4096-element integer signals into 16x16=256
// bins via atom.global.add.f32. Count 1.0 via mov.f32 immediate
// 0f3F800000 (validated in hist_f32). Sum of 4096 counts in f32 = exactly
// 4096 (integers < 2^24 are exact in f32). Per-bin comparison vs a CPU
// reference. Bin buffer zeroed host-side (cuMemsetD8 returns 201 on GB10).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry hist2d_f32(.param .u64 A, .param .u64 B, .param .u64 hist, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f32 %f<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r5, [%d4];\nadd.u64 %d5, %d2, %d3;\nld.global.u32 %r6, [%d5];\ndiv.u32 %r7, %r5, 16;\ndiv.u32 %r8, %r6, 16;\nmul.lo.u32 %r9, %r7, 16;\nadd.u32 %r10, %r9, %r8;\nld.param.u64 %d6, [hist];\nmul.wide.u32 %d7, %r10, 4;\nadd.u64 %d8, %d6, %d7;\nmov.f32 %f1, 0f3F800000;\natom.global.add.f32 %f2, [%d8], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("hist2d_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let bins: u32 = 256;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hhist: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, (n as usize) * 4, 1), cuMemAllocManaged(&mut hB, (n as usize) * 4, 1), cuMemAllocManaged(&mut hhist, (bins as usize) * 4, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut u32, n as usize);
        let B = std::slice::from_raw_parts_mut(hB as *mut u32, n as usize);
        let hist = std::slice::from_raw_parts_mut(hhist as *mut f32, bins as usize);
        for i in 0..n as usize { A[i] = ((i as u32) * 37 + 11) % 256; B[i] = ((i as u32) * 53 + 7) % 256; }
        for v in hist.iter_mut() { *v = 0.0; }
        let mut pA: *mut c_void = hA;
        let mut pB: *mut c_void = hB;
        let mut phist: *mut c_void = hhist;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pA as *mut *mut c_void as *mut c_void, &mut pB as *mut *mut c_void as *mut c_void, &mut phist as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: per-bin counts via the same bin formula.
        let mut ref_bins = vec![0u32; bins as usize];
        for i in 0..n as usize {
            let bin = (A[i] / 16) * 16 + (B[i] / 16);
            ref_bins[bin as usize] += 1;
        }
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: f64 = 0.0;
        for b in 0..bins as usize {
            if (hist[b] as u32) != ref_bins[b] { if first_bad < 0 { first_bad = b as isize; expected_val = ref_bins[b] as f64; } ok = false; }
        }
        let total: u32 = hist.iter().map(|&v| v as u32).sum();
        if first_bad >= 0 { println!("bad bin {}: got {} expected {}", first_bad, hist[first_bad as usize], expected_val); }
        println!("Hist2d_f32 check: {} (sum={} expected={} total_ok={})", if ok && total == n { "EXACT" } else { "MISMATCH" }, total, n, total == n);
    }
}
