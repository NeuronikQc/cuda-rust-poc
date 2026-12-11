// Multi-block prefix sum in double precision: N=8192 elements (values
// 0..255), 8 blocks of 1024 elements. Kernel 1: one thread per block sums
// its 1024 elements into sums[b]. Kernel 2: one thread computes the
// exclusive prefix of the 8 block sums into offsets[b]. Kernel 3: each block
// (256 threads, 4 elements each) applies offsets[b] plus the sum of all
// preceding elements. Max prefix = 8192*255 = 2,088,960 < 2^53 -> exact in
// f64. All accumulators initialized via cvt.rn.f64.u32 from an explicitly
// zeroed register (PTX .reg is NOT zero-initialized).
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
const PTX1: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry block_sums_f64(.param .u64 in, .param .u64 sums, .param .u32 per_block)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [sums];\nmov.u32 %r2, 0;\ncvt.rn.f64.u32 %fd1, %r2;\nld.param.u32 %r3, [per_block];\nmov.u32 %r4, 0;\nLOOP:\nsetp.ge.u32 %p1, %r4, %r3;\n@%p1 bra STORE;\nmul.lo.u32 %r5, %r1, %r3;\nadd.u32 %r6, %r5, %r4;\nmul.wide.u32 %d3, %r6, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %fd2, [%d4];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u32 %r4, %r4, 1;\nbra LOOP;\nSTORE:\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d2, %d5;\nst.global.f64 [%d6], %fd1;\nret;\n}";
const PTX2: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry offsets_f64(.param .u64 sums, .param .u64 offsets, .param .u32 nblocks)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<8>;\n.reg .f64 %fd<4>;\n.reg .pred %p<4>;\nld.param.u64 %d1, [sums];\nld.param.u64 %d2, [offsets];\nmov.u32 %r1, 0;\ncvt.rn.f64.u32 %fd1, %r1;\nld.param.u32 %r2, [nblocks];\nLOOP:\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra END;\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d2, %d3;\nst.global.f64 [%d4], %fd1;\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d1, %d5;\nld.global.f64 %fd2, [%d6];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u32 %r1, %r1, 1;\nbra LOOP;\nEND:\nret;\n}";
const PTX3: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry apply_f64(.param .u64 in, .param .u64 offsets, .param .u64 out, .param .u32 per_block, .param .u32 chunk)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<10>;\n.reg .f64 %fd<4>;\n.reg .pred %p<4>;\nmov.u32 %r6, %ctaid.x;\nmov.u32 %r7, %tid.x;\nld.param.u32 %r4, [per_block];\nld.param.u32 %r8, [chunk];\nmul.lo.u32 %r9, %r7, %r8;\nld.param.u64 %d1, [offsets];\nmul.wide.u32 %d2, %r6, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nld.param.u64 %d4, [in];\nld.param.u64 %d9, [out];\nmul.lo.u32 %r11, %r6, %r4;\nmov.u32 %r10, 0;\nPRE:\nsetp.ge.u32 %p1, %r10, %r9;\n@%p1 bra CHUNK;\nadd.u32 %r12, %r11, %r10;\nmul.wide.u32 %d5, %r12, 8;\nadd.u64 %d6, %d4, %d5;\nld.global.f64 %fd2, [%d6];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u32 %r10, %r10, 1;\nbra PRE;\nCHUNK:\nmov.u32 %r13, 0;\nCL:\nadd.u32 %r15, %r11, %r9;\nadd.u32 %r15, %r15, %r13;\nmul.wide.u32 %d7, %r15, 8;\nadd.u64 %d8, %d4, %d7;\nld.global.f64 %fd2, [%d8];\nadd.f64 %fd1, %fd1, %fd2;\nadd.u64 %d5, %d9, %d7;\nst.global.f64 [%d5], %fd1;\nadd.u32 %r13, %r13, 1;\nsetp.lt.u32 %p2, %r13, %r8;\n@%p2 bra CL;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let mut f1: CUfunction = ptr::null_mut();
        let mut f2: CUfunction = ptr::null_mut();
        let mut f3: CUfunction = ptr::null_mut();
        let ptx1 = CString::new(PTX1).unwrap();
        let mut m1: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k1: {}", cuModuleLoadData(&mut m1, ptx1.as_ptr() as *const c_void));
        let n1 = CString::new("block_sums_f64").unwrap();
        println!("cuModuleGetFunction k1: {}", cuModuleGetFunction(&mut f1, m1, n1.as_ptr()));
        let ptx2 = CString::new(PTX2).unwrap();
        let mut m2: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k2: {}", cuModuleLoadData(&mut m2, ptx2.as_ptr() as *const c_void));
        let n2 = CString::new("offsets_f64").unwrap();
        println!("cuModuleGetFunction k2: {}", cuModuleGetFunction(&mut f2, m2, n2.as_ptr()));
        let ptx3 = CString::new(PTX3).unwrap();
        let mut m3: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k3: {}", cuModuleLoadData(&mut m3, ptx3.as_ptr() as *const c_void));
        let n3 = CString::new("apply_f64").unwrap();
        println!("cuModuleGetFunction k3: {}", cuModuleGetFunction(&mut f3, m3, n3.as_ptr()));
        let n: u32 = 8192;
        let per_block: u32 = 1024;
        let nblocks: u32 = 8;
        let chunk: u32 = 4;
        let nthreads: u32 = 256;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hsums: *mut c_void = ptr::null_mut();
        let mut hoffs: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hsums, (nblocks as usize) * 8, 1), cuMemAllocManaged(&mut hoffs, (nblocks as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let sums = std::slice::from_raw_parts_mut(hsums as *mut f64, nblocks as usize);
        let offsets = std::slice::from_raw_parts_mut(hoffs as *mut f64, nblocks as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        for v in sums.iter_mut() { *v = 0.0; }
        for v in offsets.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut psums: *mut c_void = hsums;
        let mut pper: c_uint = per_block;
        let mut params1: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut psums as *mut *mut c_void as *mut c_void, &mut pper as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k1: {}", cuLaunchKernel(f1, nblocks, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params1.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k1: {}", cuCtxSynchronize());
        let mut poffs: *mut c_void = hoffs;
        let mut pnb: c_uint = nblocks;
        let mut params2: [*mut c_void; 3] = [&mut psums as *mut *mut c_void as *mut c_void, &mut poffs as *mut *mut c_void as *mut c_void, &mut pnb as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k2: {}", cuLaunchKernel(f2, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params2.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k2: {}", cuCtxSynchronize());
        let mut pout: *mut c_void = hout;
        let mut pchunk: c_uint = chunk;
        let mut params3: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut poffs as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pper as *mut c_uint as *mut c_void, &mut pchunk as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k3: {}", cuLaunchKernel(f3, nblocks, 1, 1, nthreads, 1, 1, 0, ptr::null_mut(), params3.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k3: {}", cuCtxSynchronize());
        // CPU reference: u64 prefix sum of all elements.
        let mut acc: u64 = 0;
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for i in 0..n as usize {
            acc += input[i] as u64;
            if (out[i] as u64) != acc { if first_bad < 0 { first_bad = i as isize; expected_val = acc; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val as f64); }
        println!("Prefix_f64_multiblock check: {} (out[0]={} out[8191]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
