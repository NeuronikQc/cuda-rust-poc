// Top-16 of 65536 distinct integers (values 1..65536) via atom.global.max.u32
// (validated instruction). 16 rounds: each round resets a scalar max to 0,
// launch 1 accumulates the global max via atom.global.max.u32, the host reads
// it back, launch 2 masks every element equal to that max to 0 (sentinel).
// Result: the 16 largest values in descending order. Exact vs CPU reference.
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
const PTX_FINDMAX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry findmax(.param .u64 v, .param .u64 smax, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [v];\nld.param.u64 %d2, [smax];\nmul.wide.u32 %d3, %r1, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r5, [%d4];\natom.global.max.u32 %r6, [%d2], %r5;\nEND:\nret;\n}";
const PTX_MASK: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry maskmax(.param .u64 v, .param .u32 m, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [v];\nld.param.u32 %r5, [m];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r6, [%d3];\nsetp.eq.u32 %p2, %r6, %r5;\n@%p2 mov.u32 %r6, 0;\nst.global.u32 [%d3], %r6;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut mf: CUmodule = ptr::null_mut();
        let mut mm: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {} {}", cuModuleLoadData(&mut mf, CString::new(PTX_FINDMAX).unwrap().as_ptr() as *const c_void), cuModuleLoadData(&mut mm, CString::new(PTX_MASK).unwrap().as_ptr() as *const c_void));
        let nfx = CString::new("findmax").unwrap();
        let nmx = CString::new("maskmax").unwrap();
        let mut ff: CUfunction = ptr::null_mut();
        let mut fm: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {} {}", cuModuleGetFunction(&mut ff, mf, nfx.as_ptr()), cuModuleGetFunction(&mut fm, mm, nmx.as_ptr()));
        let ni: u32 = 65536;
        let mut hv: *mut c_void = ptr::null_mut();
        let mut hs: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hv, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hs, 4, 1));
        let v = std::slice::from_raw_parts_mut(hv as *mut u32, ni as usize);
        let smax = std::slice::from_raw_parts_mut(hs as *mut u32, 1);
        for i in 0..ni as usize { v[i] = i as u32 + 1; }
        smax[0] = 0;
        let threads: c_uint = 256;
        let blocks: c_uint = ni / threads;
        let mut pv: *mut c_void = hv;
        let mut ps: *mut c_void = hs;
        let mut pn: c_uint = ni;
        let mut pm: c_uint = 0;
        let mut params_find: [*mut c_void; 3] = [&mut pv as *mut *mut c_void as *mut c_void, &mut ps as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let mut params_mask: [*mut c_void; 3] = [&mut pv as *mut *mut c_void as *mut c_void, &mut pm as *mut c_uint as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let mut topk = [0u32; 16];
        for round in 0..16 {
            smax[0] = 0;
            cuLaunchKernel(ff, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_find.as_mut_ptr(), ptr::null_mut());
            cuCtxSynchronize();
            let m = smax[0];
            topk[round] = m;
            pm = m;
            cuLaunchKernel(fm, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_mask.as_mut_ptr(), ptr::null_mut());
            cuCtxSynchronize();
        }
        let expected: Vec<u32> = (0..16).map(|i| 65536 - i as u32).collect();
        let mut ok = true;
        for i in 0..16 { if topk[i] != expected[i] { ok = false; } }
        println!("Topk check: {} (top16[0]={} top16[15]={})", if ok { "EXACT" } else { "MISMATCH" }, topk[0], topk[15]);
    }
}
