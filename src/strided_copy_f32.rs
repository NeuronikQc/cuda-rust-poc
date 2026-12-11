// Copy a 256x256 f32 matrix whose INPUT is stored with a row stride of 272
// (padding) into a contiguous 256x256 OUTPUT. The existing strided_2d_copy
// is u32; this is the f32 version. out[r*256+c] = in[r*272+c] via
// div.u32/mul.lo.u32/sub.u32 for index decomposition. Integer values ->
// exact. Uses only validated instructions.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry strided_copy_f32(.param .u64 in, .param .u64 out, .param .u32 n, .param .u32 in_stride, .param .u32 out_width)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<12>;\n.reg .f32 %f<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u32 %r5, [out_width];\ndiv.u32 %r6, %r1, %r5;\nmul.lo.u32 %r7, %r6, %r5;\nsub.u32 %r8, %r1, %r7;\nld.param.u32 %r9, [in_stride];\nmul.lo.u32 %r10, %r6, %r9;\nadd.u32 %r11, %r10, %r8;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.wide.u32 %d3, %r11, 4;\nadd.u64 %d4, %d1, %d3;\nld.global.f32 %f1, [%d4];\nmul.wide.u32 %d5, %r1, 4;\nadd.u64 %d6, %d2, %d5;\nst.global.f32 [%d6], %f1;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("strided_copy_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let in_stride: u32 = 272;
        let out_width: u32 = 256;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (256usize * in_stride as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, 256 * in_stride as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f32, n as usize);
        for r in 0..256usize { for c in 0..256usize { input[r * in_stride as usize + c] = ((((r * in_stride as usize + c) as u32) * 37 + 11) % 256) as f32; } }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut pin_stride: c_uint = in_stride;
        let mut pout_width: c_uint = out_width;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pin_stride as *mut c_uint as *mut c_void, &mut pout_width as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[r*256+c] == in[r*272+c].
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: f32 = 0.0;
        for r in 0..256usize { for c in 0..256usize {
            let o = out[r * 256 + c];
            let e = input[r * in_stride as usize + c];
            if o != e { if first_bad < 0 { first_bad = (r * 256 + c) as isize; expected_val = e; } ok = false; }
        } }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val); }
        println!("Strided_copy_f32 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
