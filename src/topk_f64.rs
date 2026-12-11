// Top-K selection of the K=16 largest values from 4096 distinct elements
// (0..4095) in double precision. Two kernels: count_greater_f64 counts,
// for each element i, the number of elements strictly greater (cnt[i]) via a
// per-thread O(n) loop using setp.lt.f64 (validated; setp.gt.f64 is NOT
// validated -> driver rejects with 218) and predicated branches instead of
// predicated add.u32 (only @p mov/@p bra are validated). compact_topk_f64
// computes slot = #{j < i : cnt[j] < k} and stores out[slot] = in[i] when
// cnt[i] < k. Safe because kernel 1 fully wrote cnt before kernel 2 reads it.
// Values are distinct integers -> exact, bit-exact vs a CPU reference that
// collects the top-K in index order.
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
const PTX1: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry count_greater_f64(.param .u64 in, .param .u64 cnt, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nmov.u32 %r6, 0;\nmov.u32 %r7, 0;\nLOOP:\nmul.wide.u32 %d4, %r7, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd2, [%d5];\nsetp.lt.f64 %p2, %fd1, %fd2;\n@%p2 bra INC;\nbra NOINC;\nINC:\nadd.u32 %r6, %r6, 1;\nNOINC:\nadd.u32 %r7, %r7, 1;\nsetp.lt.u32 %p3, %r7, %r4;\n@%p3 bra LOOP;\nld.param.u64 %d6, [cnt];\nmul.wide.u32 %d7, %r1, 4;\nadd.u64 %d8, %d6, %d7;\nst.global.u32 [%d8], %r6;\nEND:\nret;\n}";
const PTX2: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry compact_topk_f64(.param .u64 in, .param .u64 cnt, .param .u64 top, .param .u32 n, .param .u32 k)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<14>;\n.reg .f64 %fd<8>;\n.reg .pred %p<6>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [cnt];\nld.param.u32 %r2, [k];\nmov.u32 %r8, 0;\nmov.u32 %r9, 0;\nSLOOP:\nmul.wide.u32 %d3, %r9, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r10, [%d4];\nsetp.lt.u32 %p2, %r10, %r2;\n@%p2 bra SINC;\nbra SNOINC;\nSINC:\nadd.u32 %r8, %r8, 1;\nSNOINC:\nadd.u32 %r9, %r9, 1;\nsetp.lt.u32 %p3, %r9, %r1;\n@%p3 bra SLOOP;\nmul.wide.u32 %d12, %r1, 4;\nadd.u64 %d13, %d1, %d12;\nld.global.u32 %r11, [%d13];\nsetp.lt.u32 %p4, %r11, %r2;\n@%p4 bra STORE;\nbra END;\nSTORE:\nld.param.u64 %d5, [in];\nld.param.u64 %d6, [top];\nmul.wide.u32 %d7, %r8, 8;\nadd.u64 %d8, %d6, %d7;\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d5, %d9;\nld.global.f64 %fd1, [%d10];\nst.global.f64 [%d8], %fd1;\nEND:\nret;\n}";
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
        let n1 = CString::new("count_greater_f64").unwrap();
        println!("cuModuleGetFunction k1: {}", cuModuleGetFunction(&mut f1, m1, n1.as_ptr()));
        let ptx2 = CString::new(PTX2).unwrap();
        let mut m2: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData k2: {}", cuModuleLoadData(&mut m2, ptx2.as_ptr() as *const c_void));
        let n2 = CString::new("compact_topk_f64").unwrap();
        println!("cuModuleGetFunction k2: {}", cuModuleGetFunction(&mut f2, m2, n2.as_ptr()));
        let n: u32 = 4096;
        let k: u32 = 16;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hcnt: *mut c_void = ptr::null_mut();
        let mut htop: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hcnt, (n as usize) * 4, 1), cuMemAllocManaged(&mut htop, (k as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let cnt = std::slice::from_raw_parts_mut(hcnt as *mut u32, n as usize);
        let top = std::slice::from_raw_parts_mut(htop as *mut f64, k as usize);
        for i in 0..n as usize { input[i] = i as f64; }
        for v in top.iter_mut() { *v = 0.0; }
        let mut pin: *mut c_void = hin;
        let mut pcnt: *mut c_void = hcnt;
        let mut pn: c_uint = n;
        let mut params1: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pcnt as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel k1: {}", cuLaunchKernel(f1, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params1.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k1: {}", cuCtxSynchronize());
        let mut ptop: *mut c_void = htop;
        let mut pk: c_uint = k;
        let mut params2: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pcnt as *mut *mut c_void as *mut c_void, &mut ptop as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pk as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel k2: {}", cuLaunchKernel(f2, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params2.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize k2: {}", cuCtxSynchronize());
        // CPU reference: the K largest values collected in index order.
        let mut expected: Vec<u64> = Vec::new();
        for i in 0..n as usize {
            let mut c: u64 = 0;
            for j in 0..n as usize { if (input[j] as u64) > (input[i] as u64) { c += 1; } }
            if c < k as u64 { expected.push(input[i] as u64); }
        }
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u64 = 0;
        for j in 0..expected.len() {
            if (top[j] as u64) != expected[j] { if first_bad < 0 { first_bad = j as isize; expected_val = expected[j]; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, top[first_bad as usize], expected_val as f64); }
        println!("Topk_f64 check: {} (top[0]={} top[15]={})", if ok { "EXACT" } else { "MISMATCH" }, top[0], top[(k - 1) as usize]);
    }
}
