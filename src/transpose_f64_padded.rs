// Transpose a 256x256 f64 matrix with row padding. Input is stored with a
// row stride of 272 (256 + 16 padding) to avoid bank conflicts; output is a
// contiguous 256x256 matrix. out[r*256+c] = in[c*272+r]. Integer values ->
// exact, bit-exact vs a CPU reference. Uses only validated instructions
// (ld/st.global.f64, div.u32, mul.lo.u32, add.u32, setp, bra).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry transpose_f64_padded(.param .u64 in, .param .u64 out, .param .u32 n, .param .u32 stride)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nmul.lo.u32 %r5, %r4, %r4;\nsetp.ge.u32 %p1, %r1, %r5;\n@%p1 bra END;\nld.param.u32 %r6, [stride];\ndiv.u32 %r7, %r1, %r4;\nmul.lo.u32 %r8, %r7, %r4;\nsub.u32 %r9, %r1, %r8;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.lo.u32 %r10, %r9, %r6;\nadd.u32 %r11, %r10, %r7;\nmul.wide.u32 %d3, %r11, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %fd1, [%d4];\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d2, %d5;\nst.global.f64 [%d6], %fd1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("transpose_f64_padded").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 256;
        let stride: u32 = 272;
        let in_size: usize = (stride * n) as usize;
        let out_size: usize = (n * n) as usize;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, in_size * 8, 1), cuMemAllocManaged(&mut hout, out_size * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, in_size);
        let output = std::slice::from_raw_parts_mut(hout as *mut f64, out_size);
        for r in 0..n as usize {
            for c in 0..n as usize {
                input[r * stride as usize + c] = ((((r * 256 + c) as u32) * 37 + 11) % 256) as f64;
            }
        }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut pstride: c_uint = stride;
        let mut params: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pstride as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = out_size as c_uint / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[r*256+c] = in[c*272+r].
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: f64 = 0.0;
        for r in 0..n as usize {
            for c in 0..n as usize {
                let exp = input[c * stride as usize + r];
                let idx = r * n as usize + c;
                if output[idx] != exp { if first_bad < 0 { first_bad = idx as isize; expected_val = exp; } ok = false; }
            }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, output[first_bad as usize], expected_val); }
        println!("Transpose_f64_padded check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, output[0], output[out_size - 1]);
    }
}
