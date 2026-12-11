// Histogram of 65536 values (0..255) into 256 bins via atom.global.add.u32
// (validated instruction, same form as reduction.rs). Integer counts:
// exact result vs a CPU reference count, bin by bin.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry histogram(.param .u64 in, .param .u64 hist, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [hist];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r5, [%d4];\nmul.wide.u32 %d5, %r5, 4;\nadd.u64 %d6, %d2, %d5;\nmov.u32 %r7, 1;\natom.global.add.u32 %r6, [%d6], %r7;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("histogram").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hhist: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hhist, 256 * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, ni as usize);
        let hist = std::slice::from_raw_parts_mut(hhist as *mut u32, 256);
        for i in 0..ni as usize { input[i] = ((i as u32) * 7 + 13) % 256; }
        for i in 0..256 { hist[i] = 0; }
        let mut pin: *mut c_void = hin;
        let mut phist: *mut c_void = hhist;
        let mut pn: c_uint = ni;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut phist as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (ni + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut refc = [0u32; 256];
        for i in 0..ni as usize { refc[(((i as u32) * 7 + 13) % 256) as usize] += 1; }
        let mut ok = true;
        let mut first_bad: isize = -1;
        for b in 0..256 { if hist[b] != refc[b] { if first_bad < 0 { first_bad = b as isize; } ok = false; } }
        if first_bad >= 0 { println!("bad bin {}: got {} expected {}", first_bad, hist[first_bad as usize], refc[first_bad as usize]); }
        println!("Histogram check: {} (total {})", if ok { "EXACT" } else { "MISMATCH" }, hist.iter().sum::<u32>());
    }
}
