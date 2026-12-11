// 1D convolution (stencil) of a 4096-element integer signal with kernel
// [1, 2, 3] in double precision:
//   out[i] = in[i-1] + 2*in[i] + 3*in[i+1]  (edge clamp via setp + mov).
// Integer values -> exact in f64 (max |out| = 6*255 = 1530 < 2^53). Uses only
// validated f64 instructions (add.f64, ld/st.global.f64). f64 immediates are
// rejected by the driver (218, see NOTES.md), so 2*x and 3*x are computed by
// repeated addition instead of mul by an immediate. f32->f64 conversion
// (cvt.rn.f64.f32) is also rejected (218), so inputs are integer-valued f64.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry conv1d_f64(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<16>;\n.reg .f64 %fd<12>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nadd.f64 %fd2, %fd1, %fd1;\nsub.u32 %r5, %r1, 1;\nsetp.eq.u32 %p2, %r1, 0;\n@%p2 mov.u32 %r5, 0;\nmul.wide.u32 %d4, %r5, 8;\nadd.u64 %d5, %d1, %d4;\nld.global.f64 %fd3, [%d5];\nadd.f64 %fd4, %fd3, %fd2;\nadd.u32 %r6, %r1, 1;\nsub.u32 %r20, %r4, 1;\nsetp.eq.u32 %p3, %r1, %r20;\n@%p3 mov.u32 %r6, %r20;\nmul.wide.u32 %d6, %r6, 8;\nadd.u64 %d7, %d1, %d6;\nld.global.f64 %fd5, [%d7];\nadd.f64 %fd6, %fd5, %fd5;\nadd.f64 %fd7, %fd6, %fd5;\nadd.f64 %fd8, %fd4, %fd7;\nld.param.u64 %d8, [out];\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d8, %d9;\nst.global.f64 [%d10], %fd8;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("conv1d_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 4096;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut first_expected = 0.0f64;
        for i in 0..n as usize {
            let im1 = if i == 0 { 0 } else { i - 1 };
            let ip1 = if i == n as usize - 1 { n as usize - 1 } else { i + 1 };
            let expected = input[im1] + 2.0 * input[i] + 3.0 * input[ip1];
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; first_expected = expected; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], first_expected); }
        println!("Conv1d_f64 check: {} (out[0]={} out[4095]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
