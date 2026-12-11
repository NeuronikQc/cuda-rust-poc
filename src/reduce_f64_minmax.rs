// Min and max of 65536 integers (values 0..255) in double precision. Two
// kernels: kernel 1 computes per-block min/max into block_min[b] /
// block_max[b] (one thread per block, O(per_block) loop); kernel 2 reduces
// the 256 block minima to a single min and the block maxima to a single max
// via a single thread looping with setp.lt.f64 + selp.f64 (atom.global.min/max.f64
// are NOT validated). Values are integers -> exact, bit-exact vs a CPU
// reference. Accumulators initialized via cvt.rn.f64.u32 from an explicitly
// zeroed/one register (PTX .reg is NOT zero-initialized).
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
const PTX1: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry block_minmax_f64(.param .u64 in, .param .u64 bmin, .param .u64 bmax, .param .u32 per_block)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [bmin];\nld.param.u64 %d3, [bmax];\nld.param.u32 %r2, [per_block];\nmul.lo.u32 %r3, %r1, %r2;\nmul.wide.u32 %d4, %r3, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd1, [%d5];\nmov.f64 %fd2, %fd1;\nmov.u32 %r6, 0;\nLOOP:\nsetp.ge.u32 %p1, %r6, %r2;\n@%p1 bra STORE;\nmul.lo.u32 %r7, %r1, %r2;\nadd.u32 %r8, %r7, %r6;\nmul.wide.u32 %d6, %r8, 8;\nadd.u64 %d7, %d1, %d6;\nld.global.f64 %fd4, [%d7];\nsetp.lt.f64 %p2, %fd4, %fd1;\n@%p2 bra UMIN;\nbra UMAXCHECK;\nUMIN:\nmov.f64 %fd1, %fd4;\nbra UMAXCHECK;\nUMAXCHECK:\nsetp.lt.f64 %p3, %fd2, %fd4;\n@%p3 bra UMAX;\nbra NEXT;\nUMAX:\nmov.f64 %fd2, %fd4;\nNEXT:\nadd.u32 %r6, %r6, 1;\nbra LOOP;\nSTORE:\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d2, %d8;\nst.global.f64 [%d9], %fd1;\nmul.wide.u32 %d10, %r1, 8;\nadd.u64 %d11, %d3, %d10;\nst.global.f64 [%d11], %fd2;\nret;\n}";
const PTX2: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry reduce_minmax_f64(.param .u64 bmin, .param .u64 bmax, .param .u64 out_min, .param .u64 out_max, .param .u32 count)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nld.param.u64 %d1, [bmin];\nld.param.u64 %d2, [bmax];\nld.param.u32 %r1, [count];\nmov.u32 %r2, 0;\ncvt.rn.f64.u32 %fd1, %r2;\ncvt.rn.f64.u32 %fd2, %r2;\nmov.u32 %r3, 0;\nLOOP:\nsetp.ge.u32 %p1, %r3, %r1;\n@%p1 bra STORE;\nmul.wide.u32 %d3, %r3, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %fd3, [%d4];\nsetp.lt.f64 %p2, %fd3, %fd1;\n@%p2 bra UMIN;\nbra UMAXCHECK;\nUMIN:\nmov.f64 %fd1, %fd3;\nbra UMAXCHECK;\nUMAXCHECK:\nadd.u64 %d5, %d2, %d3;\nld.global.f64 %fd4, [%d5];\nsetp.lt.f64 %p3, %fd2, %fd4;\n@%p3 bra UMAX;\nbra NEXT;\nUMAX:\nmov.f64 %fd2, %fd4;\nNEXT:\nadd.u32 %r3, %r3, 1;\nbra LOOP;\nSTORE:\nld.param.u64 %d6, [out_min];\nld.param.u64 %d7, [out_max];\nst.global.f64 [%d6], %fd1;\nst.global.f64 [%d7], %fd2;\nret;\n}";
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
        let n1 = CString::new("block_minmax_f64").unwrap();
        println!("cuModuleGetFunction k1: {}", cuModuleGetFunction(&mut f1, m1, n1.as_ptr()));
        let ptx2 = CString::new(PTX2).unwrap();
        let mut m2: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k2: {}", cuModuleLoadData(&mut m2, ptx2.as_ptr() as *const c_void));
        let n2 = CString::new("reduce_minmax_f64").unwrap();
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
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let bmin = std::slice::from_raw_parts_mut(hbmin as *mut f64, nblocks as usize);
        let bmax = std::slice::from_raw_parts_mut(hbmax as *mut f64, nblocks as usize);
        let gmin = std::slice::from_raw_parts_mut(hmin as *mut f64, 1);
        let mut hmax2: *mut c_void = ptr::null_mut();
        println!("AllocManaged2: {}", cuMemAllocManaged(&mut hmax2, 8, 1));
        let gmax = std::slice::from_raw_parts_mut(hmax2 as *mut f64, 1);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        for v in bmin.iter_mut() { *v = 0.0; }
        for v in bmax.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut ppb: c_uint = per_block;
        let mut params1: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut hbmin as *mut *mut c_void as *mut c_void, &mut hbmax as *mut *mut c_void as *mut c_void, &mut ppb as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k1: {}", cuLaunchKernel(f1, nblocks, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params1.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k1: {}", cuCtxSynchronize());
        let mut pmin: *mut c_void = hmin;
        let mut pmax: *mut c_void = hmax2;
        let mut pcount: c_uint = nblocks;
        let mut params2: [*mut c_void; 5] = [&mut hbmin as *mut *mut c_void as *mut c_void, &mut hbmax as *mut *mut c_void as *mut c_void, &mut pmin as *mut *mut c_void as *mut c_void, &mut pmax as *mut *mut c_void as *mut c_void, &mut pcount as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k2: {}", cuLaunchKernel(f2, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params2.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k2: {}", cuCtxSynchronize());
        // CPU reference: min and max of all elements.
        let mut ref_min: u64 = u64::MAX;
        let mut ref_max: u64 = 0;
        for i in 0..n as usize {
            let v = input[i] as u64;
            if v < ref_min { ref_min = v; }
            if v > ref_max { ref_max = v; }
        }
        let gpu_min = gmin[0] as u64;
        let gpu_max = gmax[0] as u64;
        println!("Reduce_f64_minmax check: {} (min gpu={} ref={} max gpu={} ref={})", if gpu_min == ref_min && gpu_max == ref_max { "EXACT" } else { "MISMATCH" }, gpu_min, ref_min, gpu_max, ref_max);
    }
}
