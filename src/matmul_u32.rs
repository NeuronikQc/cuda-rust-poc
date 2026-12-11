// Integer matrix multiply C = A*B, 128x128 u32. A[i]=(i*37+11)%256,
// B[i]=(i*53+7)%256. Each output = sum of 128 products (max 255*255=65025,
// sum max 128*65025=8323200 < 2^32, no overflow). Bit-exact vs a CPU reference
// (u32 wrapping, no overflow). Uses mul.lo.u32/add.u32/ld/st.global.u32 (all
// validated).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry matmul_u32(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<16>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\ndiv.u32 %r5, %r1, %r4;\nmul.lo.u32 %r6, %r5, %r4;\nsub.u32 %r7, %r1, %r6;\nmov.u32 %r8, 0;\nmov.u32 %r9, 0;\nKLOOP:\nmul.lo.u32 %r10, %r5, %r4;\nadd.u32 %r11, %r10, %r9;\nmul.lo.u32 %r12, %r9, %r4;\nadd.u32 %r13, %r12, %r7;\nld.param.u64 %d1, [A];\nld.param.u64 %d2, [B];\nmul.wide.u32 %d3, %r11, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.u32 %r14, [%d4];\nmul.wide.u32 %d5, %r13, 4;\nadd.u64 %d6, %d2, %d5;\nld.global.u32 %r15, [%d6];\nmul.lo.u32 %r16, %r14, %r15;\nadd.u32 %r8, %r8, %r16;\nadd.u32 %r9, %r9, 1;\nsetp.lt.u32 %p2, %r9, %r4;\n@%p2 bra KLOOP;\nld.param.u64 %d7, [C];\nmul.lo.u32 %r17, %r5, %r4;\nadd.u32 %r18, %r17, %r7;\nmul.wide.u32 %d8, %r18, 4;\nadd.u64 %d9, %d7, %d8;\nst.global.u32 [%d9], %r8;\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("matmul_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 128;
        let total = (n * n) as usize;
        let mut hA: *mut c_void = ptr::null_mut();
        let mut hB: *mut c_void = ptr::null_mut();
        let mut hC: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hA, total * 4, 1), cuMemAllocManaged(&mut hB, total * 4, 1), cuMemAllocManaged(&mut hC, total * 4, 1));
        let A = std::slice::from_raw_parts_mut(hA as *mut u32, total);
        let B = std::slice::from_raw_parts_mut(hB as *mut u32, total);
        let C = std::slice::from_raw_parts_mut(hC as *mut u32, total);
        for i in 0..total { A[i] = ((i as u32) * 37 + 11) % 256; B[i] = ((i as u32) * 53 + 7) % 256; }
        let mut pA: *mut c_void = hA;
        let mut pB: *mut c_void = hB;
        let mut pC: *mut c_void = hC;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pA as *mut *mut c_void as *mut c_void, &mut pB as *mut *mut c_void as *mut c_void, &mut pC as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (total as u32) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: C[r][c] = sum_k A[r][k]*B[k][c] (u32, no overflow).
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u32 = 0;
        for r in 0..n as usize { for c in 0..n as usize {
            let mut acc: u32 = 0;
            for k in 0..n as usize { acc = acc.wrapping_add(A[r * n as usize + k].wrapping_mul(B[k * n as usize + c])); }
            let idx = r * n as usize + c;
            if C[idx] != acc { if first_bad < 0 { first_bad = idx as isize; expected_val = acc; } ok = false; }
        } }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, C[first_bad as usize], expected_val); }
        println!("Matmul_u32 check: {} (C[0]={} C[16383]={})", if ok { "EXACT" } else { "MISMATCH" }, C[0], C[total - 1]);
    }
}
