// Binary search in a sorted distinct u32 array. arr[i]=i*2 (0..2046, 1024
// elems, distinct). queries[j]=((j*37+11)%1024)*2 (always in arr). Each thread
// searches one query; result = index. setp/selp/bra/div.u32 (all validated).
// Bit-exact vs a CPU binary search.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry binary_search_u32(.param .u64 arr, .param .u64 queries, .param .u64 out, .param .u32 n, .param .u32 qn)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [qn];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [queries];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nmov.u32 %r6, 0;\nld.param.u32 %r7, [n];\nsub.u32 %r8, %r7, 1;\nmov.u32 %r9, 0;\nSEARCH_LOOP:\nsetp.lt.u32 %p2, %r8, %r6;\n@%p2 bra DONE;\nadd.u32 %r10, %r6, %r8;\nmov.u32 %r13, 2;\ndiv.u32 %r11, %r10, %r13;\nld.param.u64 %d4, [arr];\nmul.wide.u32 %d5, %r11, 4;\nadd.u64 %d6, %d4, %d5;\nld.global.u32 %r12, [%d6];\nsetp.eq.u32 %p3, %r12, %r5;\n@%p3 bra FOUND;\nsetp.lt.u32 %p4, %r12, %r5;\n@%p4 bra LESS;\nsub.u32 %r8, %r11, 1;\nbra SEARCH_LOOP;\nLESS:\nadd.u32 %r6, %r11, 1;\nbra SEARCH_LOOP;\nFOUND:\nmov.u32 %r9, %r11;\nDONE:\nld.param.u64 %d7, [out];\nmul.wide.u32 %d8, %r1, 4;\nadd.u64 %d9, %d7, %d8;\nst.global.u32 [%d9], %r9;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("binary_search_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let qn: u32 = 65536;
        let mut harr: *mut c_void = ptr::null_mut();
        let mut hq: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut harr, (n as usize) * 4, 1), cuMemAllocManaged(&mut hq, (qn as usize) * 4, 1), cuMemAllocManaged(&mut hout, (qn as usize) * 4, 1));
        let arr = std::slice::from_raw_parts_mut(harr as *mut u32, n as usize);
        let queries = std::slice::from_raw_parts_mut(hq as *mut u32, qn as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, qn as usize);
        for i in 0..n as usize { arr[i] = (i as u32) * 2; }
        for j in 0..qn as usize { queries[j] = (((j as u32) * 37 + 11) % 1024) * 2; }
        let mut parr: *mut c_void = harr;
        let mut pq: *mut c_void = hq;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut pqn: c_uint = qn;
        let mut params: [*mut c_void; 5] = [&mut parr as *mut *mut c_void as *mut c_void, &mut pq as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pqn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = qn / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: binary search, expected index = (j*37+11)%1024.
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut got_val: u32 = 0;
        let mut expected_val: u32 = 0;
        for j in 0..qn as usize {
            let target = queries[j];
            let mut lo: i64 = 0;
            let mut hi: i64 = n as i64 - 1;
            let mut found: u32 = 0xFFFFFFFF;
            while lo <= hi {
                let mid = ((lo + hi) / 2) as u32;
                if arr[mid as usize] == target { found = mid; break; }
                else if arr[mid as usize] < target { lo = mid as i64 + 1; }
                else { hi = mid as i64 - 1; }
            }
            let expected = ((j as u32) * 37 + 11) % 1024;
            if out[j] != found || found != expected { if first_bad < 0 { first_bad = j as isize; got_val = out[j]; expected_val = expected; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, got_val, expected_val); }
        println!("Binary_search_u32 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(qn - 1) as usize]);
    }
}
