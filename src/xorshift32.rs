// Marsaglia 32-bit PRNG, 4 rounds per thread, deterministic (seed-derived) so
// bit-exact vs a CPU reference. Uses xor.b32/shl.b32/shr.u32 (all validated).
// seed = (i*2654435761)|1 (odd -> non-zero state). Registers %r0..%r15 only
// (symbolic names like %r_state are NOT covered by .reg .u32 %r<16> -> 218).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry xorshift32(.param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nmov.u32 %r5, 2654435761;\nmul.lo.u32 %r6, %r1, %r5;\nmov.u32 %r7, 1;\nor.b32 %r8, %r6, %r7;\nmov.u32 %r9, 0;\nROUND_LOOP:\nmov.u32 %r10, 13;\nshl.b32 %r11, %r8, %r10;\nxor.b32 %r8, %r8, %r11;\nmov.u32 %r12, 17;\nshr.u32 %r13, %r8, %r12;\nxor.b32 %r8, %r8, %r13;\nmov.u32 %r14, 5;\nshl.b32 %r15, %r8, %r14;\nxor.b32 %r8, %r8, %r15;\nadd.u32 %r9, %r9, 1;\nmov.u32 %r0, 4;\nsetp.lt.u32 %p2, %r9, %r0;\n@%p2 bra ROUND_LOOP;\nld.param.u64 %d1, [out];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nst.global.u32 [%d3], %r8;\nEND:\nret;\n}";
fn xorshift32_rounds(x: u32, rounds: u32) -> u32 {
    let mut state = x;
    for _ in 0..rounds {
        state ^= state.wrapping_shl(13);
        state ^= state.wrapping_shr(17);
        state ^= state.wrapping_shl(5);
    }
    state
}
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("xorshift32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {}", cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 2] = [&mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: seed = (i*2654435761)|1, 4 xorshift32 rounds.
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: u32 = 0;
        for i in 0..n as usize {
            let seed = ((i as u32).wrapping_mul(2654435761)) | 1;
            let e = xorshift32_rounds(seed, 4);
            if out[i] != e { if first_bad < 0 { first_bad = i as isize; expected_val = e; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {:#010x} expected {:#010x}", first_bad, out[first_bad as usize], expected_val); }
        println!("Xorshift32 check: {} (out[0]={:#010x} out[65535]={:#010x})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
