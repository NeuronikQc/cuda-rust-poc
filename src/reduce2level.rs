// Two-level (two-launch) reduction of 65536 integers:
//   launch 1 (partial): each thread atomically adds input[i] into
//     partials[blockIdx.x] via atom.global.add.u32 (validated form, same as
//     reduction.rs);
//   launch 2 (final): each thread atomically adds partials[tid] into a single
//     scalar (guarded tid < nb). Integer values: exact result vs the known
//     sum of 0..65535 = 2147450880.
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
const PTX_PARTIAL: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry partial(.param .u64 in, .param .u64 partials, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmov.u32 %r3, %tid.x;\nmul.lo.u32 %r4, %r1, %r2;\nadd.u32 %r5, %r4, %r3;\nld.param.u32 %r6, [n];\nsetp.ge.u32 %p1, %r5, %r6;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [partials];\nmul.wide.u32 %d3, %r5, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r7, [%d4];\nmul.wide.u32 %d5, %r1, 4;\nadd.u64 %d6, %d2, %d5;\natom.global.add.u32 %r8, [%d6], %r7;\nEND:\nret;\n}";
const PTX_FINAL: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry final(.param .u64 partials, .param .u64 total, .param .u32 nb)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r3, %tid.x;\nld.param.u32 %r4, [nb];\nsetp.ge.u32 %p1, %r3, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [partials];\nld.param.u64 %d2, [total];\nmul.wide.u32 %d3, %r3, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r5, [%d4];\natom.global.add.u32 %r6, [%d2], %r5;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut mp: CUmodule = ptr::null_mut();
        let mut mf: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {} {}", cuModuleLoadData(&mut mp, CString::new(PTX_PARTIAL).unwrap().as_ptr() as *const c_void), cuModuleLoadData(&mut mf, CString::new(PTX_FINAL).unwrap().as_ptr() as *const c_void));
        let np = CString::new("partial").unwrap();
        let nf = CString::new("final").unwrap();
        let mut fp: CUfunction = ptr::null_mut();
        let mut ff: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {} {}", cuModuleGetFunction(&mut fp, mp, np.as_ptr()), cuModuleGetFunction(&mut ff, mf, nf.as_ptr()));
        let ni: u32 = 65536;
        let threads: c_uint = 256;
        let blocks: c_uint = ni / threads;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hpart: *mut c_void = ptr::null_mut();
        let mut htotal: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hpart, (blocks as usize) * 4, 1), cuMemAllocManaged(&mut htotal, 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, ni as usize);
        let partials = std::slice::from_raw_parts_mut(hpart as *mut u32, blocks as usize);
        let total = std::slice::from_raw_parts_mut(htotal as *mut u32, 1);
        for i in 0..ni as usize { input[i] = i as u32; }
        for i in 0..blocks as usize { partials[i] = 0; }
        total[0] = 0;
        let mut pin: *mut c_void = hin;
        let mut ppart: *mut c_void = hpart;
        let mut pn: c_uint = ni;
        let mut params_p: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut ppart as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel partial: {}", cuLaunchKernel(fp, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_p.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize partial: {}", cuCtxSynchronize());
        let mut ptotal: *mut c_void = htotal;
        let mut pnb: c_uint = blocks;
        let mut params_f: [*mut c_void; 3] = [&mut ppart as *mut *mut c_void as *mut c_void, &mut ptotal as *mut *mut c_void as *mut c_void, &mut pnb as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel final: {}", cuLaunchKernel(ff, 1, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params_f.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize final: {}", cuCtxSynchronize());
        let expected: u32 = 2147450880;
        println!("Reduction2 check: {} (total {} expected {})", if total[0] == expected { "EXACT" } else { "MISMATCH" }, total[0], expected);
    }
}
