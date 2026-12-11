// Min/max of 65536 u64 integers. Mirrors reduce_f64_minmax in u64.
// Kernel 1 block_minmax_u64: one thread per block, O(per_block) loop,
// min/max init from the first element (mov.u64 register-to-register),
// setp.lt.u64 + predicated branches. Kernel 2 reduce_minmax_u64: single
// thread, loops over the 256 block minima/maxima, init from bmin[0]/bmax[0].
// Values are integers 0..255 -> exact. Tests setp.lt.u64 + mov.u64 +
// st.global.u64.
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
const PTX1: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry block_minmax_u64(.param .u64 in, .param .u64 bmin, .param .u64 bmax, .param .u32 per_block)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<16>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [bmin];\nld.param.u64 %d3, [bmax];\nld.param.u32 %r2, [per_block];\nmul.lo.u32 %r3, %r1, %r2;\nmul.wide.u32 %d4, %r3, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.u64 %d6, [%d5];\nmov.u64 %d7, %d6;\nmov.u32 %r6, 0;\nLOOP:\nsetp.ge.u32 %p1, %r6, %r2;\n@%p1 bra STORE;\nmul.lo.u32 %r7, %r1, %r2;\nadd.u32 %r8, %r7, %r6;\nmul.wide.u32 %d8, %r8, 8;\nadd.u64 %d9, %d1, %d8;\nld.global.u64 %d10, [%d9];\nsetp.lt.u64 %p2, %d10, %d6;\n@%p2 bra UMIN;\nbra UMAXCHECK;\nUMIN:\nmov.u64 %d6, %d10;\nbra UMAXCHECK;\nUMAXCHECK:\nsetp.lt.u64 %p3, %d7, %d10;\n@%p3 bra UMAX;\nbra NEXT;\nUMAX:\nmov.u64 %d7, %d10;\nNEXT:\nadd.u32 %r6, %r6, 1;\nbra LOOP;\nSTORE:\nmul.wide.u32 %d11, %r1, 8;\nadd.u64 %d12, %d2, %d11;\nst.global.u64 [%d12], %d6;\nmul.wide.u32 %d13, %r1, 8;\nadd.u64 %d14, %d3, %d13;\nst.global.u64 [%d14], %d7;\nret;\n}";
const PTX2: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry reduce_minmax_u64(.param .u64 bmin, .param .u64 bmax, .param .u64 out_min, .param .u64 out_max, .param .u32 count)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .pred %p<4>;\nld.param.u64 %d1, [bmin];\nld.param.u64 %d2, [bmax];\nld.param.u32 %r1, [count];\nld.global.u64 %d3, [%d1];\nmov.u64 %d4, %d3;\nld.global.u64 %d5, [%d2];\nmov.u64 %d10, %d5;\nmov.u32 %r2, 1;\nLOOP:\nsetp.ge.u32 %p1, %r2, %r1;\n@%p1 bra STORE;\nmul.wide.u32 %d6, %r2, 8;\nadd.u64 %d7, %d1, %d6;\nld.global.u64 %d11, [%d7];\nsetp.lt.u64 %p2, %d11, %d4;\n@%p2 bra UMIN;\nbra UMAXCHECK;\nUMIN:\nmov.u64 %d4, %d11;\nbra UMAXCHECK;\nUMAXCHECK:\nadd.u64 %d8, %d2, %d6;\nld.global.u64 %d12, [%d8];\nsetp.lt.u64 %p3, %d10, %d12;\n@%p3 bra UMAX;\nbra NEXT;\nUMAX:\nmov.u64 %d10, %d12;\nNEXT:\nadd.u32 %r2, %r2, 1;\nbra LOOP;\nSTORE:\nld.param.u64 %d9, [out_min];\nld.param.u64 %d13, [out_max];\nst.global.u64 [%d9], %d4;\nst.global.u64 [%d13], %d10;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut f1: CUfunction = ptr::null_mut();
        let mut f2: CUfunction = ptr::null_mut();
        let ptx1 = CString::new(PTX1).unwrap();
        let mut m1: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k1: {}", cuModuleLoadData(&mut m1, ptx1.as_ptr() as *const c_void));
        let n1 = CString::new("block_minmax_u64").unwrap();
        println!("cuModuleGetFunction k1: {}", cuModuleGetFunction(&mut f1, m1, n1.as_ptr()));
        let ptx2 = CString::new(PTX2).unwrap();
        let mut m2: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k2: {}", cuModuleLoadData(&mut m2, ptx2.as_ptr() as *const c_void));
        let n2 = CString::new("reduce_minmax_u64").unwrap();
        println!("cuModuleGetFunction k2: {}", cuModuleGetFunction(&mut f2, m2, n2.as_ptr()));
        let n: u32 = 65536;
        let nblocks: u32 = 256;
        let per_block: u32 = n / nblocks;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hbmin: *mut c_void = ptr::null_mut();
        let mut hbmax: *mut c_void = ptr::null_mut();
        let mut hmin: *mut c_void = ptr::null_mut();
        let mut hmax: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hbmin, (nblocks as usize) * 8, 1), cuMemAllocManaged(&mut hbmax, (nblocks as usize) * 8, 1), cuMemAllocManaged(&mut hmin, 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u64, n as usize);
        let bmin = std::slice::from_raw_parts_mut(hbmin as *mut u64, nblocks as usize);
        let bmax = std::slice::from_raw_parts_mut(hbmax as *mut u64, nblocks as usize);
        let gmin = std::slice::from_raw_parts_mut(hmin as *mut u64, 1);
        println!("AllocManaged2: {}", cuMemAllocManaged(&mut hmax, 8, 1));
        let gmax = std::slice::from_raw_parts_mut(hmax as *mut u64, 1);
        for i in 0..n as usize { input[i] = (((i as u64) * 37 + 11) % 256); }
        for v in bmin.iter_mut() { *v = 0; }
        for v in bmax.iter_mut() { *v = 0; }
        gmin[0] = 0; gmax[0] = 0;
        let mut pin: *mut c_void = hin;
        let mut pbmin: *mut c_void = hbmin;
        let mut pbmax: *mut c_void = hbmax;
        let mut pper: c_uint = per_block;
        let mut params1: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pbmin as *mut *mut c_void as *mut c_void, &mut pbmax as *mut *mut c_void as *mut c_void, &mut pper as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k1: {}", cuLaunchKernel(f1, nblocks, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params1.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k1: {}", cuCtxSynchronize());
        let mut pbmin2: *mut c_void = hbmin;
        let mut pbmax2: *mut c_void = hbmax;
        let mut pgmin: *mut c_void = hmin;
        let mut pgmax: *mut c_void = hmax;
        let mut pcount: c_uint = nblocks;
        let mut params2: [*mut c_void; 5] = [&mut pbmin2 as *mut *mut c_void as *mut c_void, &mut pbmax2 as *mut *mut c_void as *mut c_void, &mut pgmin as *mut *mut c_void as *mut c_void, &mut pgmax as *mut *mut c_void as *mut c_void, &mut pcount as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k2: {}", cuLaunchKernel(f2, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params2.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k2: {}", cuCtxSynchronize());
        // CPU reference.
        let ref_min = input.iter().min().copied().unwrap();
        let ref_max = input.iter().max().copied().unwrap();
        println!("Reduce_u64_minmax check: {} (min gpu={} ref={} max gpu={} ref={})", if gmin[0] == ref_min && gmax[0] == ref_max { "EXACT" } else { "MISMATCH" }, gmin[0], ref_min, gmax[0], ref_max);
    }
}
