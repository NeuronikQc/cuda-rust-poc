// Two-step block reduction in double precision: 65536 elements (values
// 0..255), 256 threads each summing 256 contiguous elements into
// partials[tid] with add.f64 (step 1: one thread per partial, no race), then
// a second kernel adds the 256 partials with atom.global.add.f64 into a
// single accumulator. Total sum <= 65536*255 = 16,711,680 < 2^53 -> exact in
// f64, bit-exact vs a u64 CPU reference. Accumulators zeroed host-side
// (cuMemsetD8 returns 201 on GB10).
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
const PTX1: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry block_reduce_f64(.param .u64 in, .param .u64 partials, .param .u32 n, .param .u32 per_thread)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmov.u32 %r12, 0;\ncvt.rn.f64.u32 %fd1, %r12;\nld.param.u32 %r5, [per_thread];\nmov.u32 %r6, 0;\nLOOP:\nsetp.ge.u32 %p2, %r6, %r5;\n@%p2 bra STORE;\nmul.lo.u32 %r7, %r1, %r5;\nadd.u32 %r8, %r7, %r6;\nmul.wide.u32 %d2, %r8, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd2, [%d3];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u32 %r6, %r6, 1;\nbra LOOP;\nSTORE:\nld.param.u64 %d4, [partials];\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d4, %d5;\nst.global.f64 [%d6], %fd1;\nEND:\nret;\n}";
const PTX2: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry reduce_partials_f64(.param .u64 partials, .param .u64 out, .param .u32 count)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [count];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [partials];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nld.param.u64 %d4, [out];\natom.global.add.f64 %fd2, [%d4], %fd1;\nEND:\nret;\n}";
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
        println!("cuModuleLoadData step1: {}", cuModuleLoadData(&mut m1, ptx1.as_ptr() as *const c_void));
        let n1 = CString::new("block_reduce_f64").unwrap();
        println!("cuModuleGetFunction step1: {}", cuModuleGetFunction(&mut f1, m1, n1.as_ptr()));
        let ptx2 = CString::new(PTX2).unwrap();
        let mut m2: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData step2: {}", cuModuleLoadData(&mut m2, ptx2.as_ptr() as *const c_void));
        let n2 = CString::new("reduce_partials_f64").unwrap();
        println!("cuModuleGetFunction step2: {}", cuModuleGetFunction(&mut f2, m2, n2.as_ptr()));
        let n: u32 = 65536;
        let per_thread: u32 = 256;
        let nthreads: u32 = 256;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hpart: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hpart, (nthreads as usize) * 8, 1), cuMemAllocManaged(&mut hout, 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let partials = std::slice::from_raw_parts_mut(hpart as *mut f64, nthreads as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, 1);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        out[0] = 0.0;
        let mut pin: *mut c_void = hin;
        let mut ppart: *mut c_void = hpart;
        let mut pn: c_uint = n;
        let mut pper: c_uint = per_thread;
        let mut params1: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut ppart as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pper as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel step1: {}", cuLaunchKernel(f1, 1, 1, 1, nthreads, 1, 1, 0, ptr::null_mut(), params1.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize step1: {}", cuCtxSynchronize());
        let mut pout: *mut c_void = hout;
        let mut pcount: c_uint = nthreads;
        let mut params2: [*mut c_void; 3] = [&mut ppart as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pcount as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel step2: {}", cuLaunchKernel(f2, 1, 1, 1, nthreads, 1, 1, 0, ptr::null_mut(), params2.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize step2: {}", cuCtxSynchronize());
        // CPU reference: sum of all elements in u64.
        let mut ref_sum: u64 = 0;
        for i in 0..n as usize { ref_sum += input[i] as u64; }
        let gpu_sum = out[0] as u64;
        println!("Block_reduce_f64 check: {} (gpu={} ref={})", if gpu_sum == ref_sum { "EXACT" } else { "MISMATCH" }, gpu_sum, ref_sum);
    }
}
