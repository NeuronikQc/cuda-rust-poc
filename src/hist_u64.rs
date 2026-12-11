// Histogram of 65536 u64 values bucketed by their low 8 bits. Input =
// (i*2654435761+12345) as u64 (full range). GPU loads the low 32 bits of each
// u64 element (ld.global.u32 from the 8-byte element address), computes bin =
// low32 & 255 (and.b32 immediate, validated), increments bins[bin] via
// atom.global.add.u32 (256 u32 counters, counts max 65536, fits u32).
// Bit-exact vs a CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry hist_u64(.param .u64 in, .param .u64 bins, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<12>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nand.b32 %r6, %r5, 255;\nld.param.u64 %d4, [bins];\nmul.wide.u32 %d5, %r6, 4;\nadd.u64 %d6, %d4, %d5;\nmov.u32 %r7, 1;\natom.global.add.u32 %r8, [%d6], %r7;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("hist_u64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hbins: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbins, 256 * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u64, n as usize);
        let bins = std::slice::from_raw_parts_mut(hbins as *mut u32, 256);
        for i in 0..n as usize { input[i] = (i as u64).wrapping_mul(2654435761).wrapping_add(12345); }
        for b in bins.iter_mut() { *b = 0; }
        let mut pin: *mut c_void = hin;
        let mut pbins: *mut c_void = hbins;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pbins as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: bin = (value as u32) & 255, count per bin.
        let mut ref_bins = vec![0u32; 256];
        for i in 0..n as usize {
            let value = (i as u64).wrapping_mul(2654435761).wrapping_add(12345);
            let bin = ((value as u32) & 255) as usize;
            ref_bins[bin] += 1;
        }
        let total_ref: u32 = ref_bins.iter().sum();
        let total_gpu: u32 = bins.iter().sum();
        let mut ok = bins == ref_bins.as_slice();
        println!("Hist_u64 check: {} (total_gpu={} total_ref={} sum_bins_match={})", if ok && total_gpu == total_ref { "EXACT" } else { "MISMATCH" }, total_gpu, total_ref, if total_gpu == total_ref { "YES" } else { "NO" });
    }
}
