// Bit-reversal permutation of 1024 integers: out[bitrev(i)] = in[i], where
// bitrev(i) reverses the 10 bits of i. Computed per thread with a
// 10-iteration loop using only validated instructions (and.b32,
// mul.lo.u32 by 2 instead of shl, shr.u32, add.u32, setp, bra). Bit reversal
// is an involution on powers of two, so the mapping is a bijection;
// verified by a seen[] multiset check. Integer values -> exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry bitrev(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<20>;\n.reg .u64 %d<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nmov.u32 %r5, %r1;\nmov.u32 %r6, 0;\nmov.u32 %r7, 0;\nBL:\nand.b32 %r8, %r5, 1;\nmul.lo.u32 %r9, %r6, 2;\nadd.u32 %r6, %r9, %r8;\nshr.u32 %r5, %r5, 1;\nadd.u32 %r7, %r7, 1;\nsetp.lt.u32 %p2, %r7, 10;\n@%p2 bra BL;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r10, [%d3];\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r6, 4;\nadd.u64 %d6, %d4, %d5;\nst.global.u32 [%d6], %r10;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("bitrev").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 1024;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        for i in 0..n as usize { input[i] = ((i as u32) * 37 + 11) % 256; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: bitrev(i) = reverse of the low 10 bits of i.
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut seen = vec![0u32; n as usize];
        for i in 0..n as usize {
            let mut rev: u32 = 0;
            let mut v: u32 = i as u32;
            for _ in 0..10 { rev = (rev << 1) | (v & 1); v >>= 1; }
            if out[rev as usize] != input[i] { if first_bad < 0 { first_bad = i as isize; } ok = false; }
            seen[rev as usize] += 1;
        }
        let bijection = seen.iter().all(|&c| c == 1);
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0u32); }
        println!("Bitrev check: {} (bijection={} sum={})", if ok && bijection { "EXACT" } else { "MISMATCH" }, if bijection { "YES" } else { "NO" }, out.iter().sum::<u32>());
    }
}
