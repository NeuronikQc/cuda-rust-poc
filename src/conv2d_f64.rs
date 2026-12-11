// 3x3 sharpen convolution [0,-1,0,-1,5,-1,0,-1,0] on a 256x256 image in
// double precision. Weights are passed via a global-memory array and loaded
// with ld.global.f64 (f64 immediates are rejected by the driver, 218). Edge
// clamp via setp + @p mov. Integer values -> exact in f64, bit-exact vs an
// i64 CPU reference. Accumulator zeroed with cvt.rn.f64.u32 from an
// explicitly zeroed register (PTX .reg is NOT zero-initialized).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry conv2d_f64(.param .u64 in, .param .u64 out, .param .u64 w, .param .u32 n, .param .u32 npix)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<12>;\n.reg .f64 %fd<16>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nld.param.u32 %r20, [npix];\nsetp.ge.u32 %p1, %r1, %r20;\n@%p1 bra END;\ndiv.u32 %r5, %r1, %r4;\nmul.lo.u32 %r6, %r5, %r4;\nsub.u32 %r7, %r1, %r6;\nmov.u32 %r8, %r4;\nsub.u32 %r8, %r8, 1;\nsub.u32 %r9, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r9, 0;\nadd.u32 %r15, %r5, 1;\nmov.u32 %r11, %r15;\nsetp.ge.u32 %p3, %r15, %r4;\n@%p3 mov.u32 %r11, %r8;\nsub.u32 %r12, %r7, 1;\nsetp.eq.u32 %p4, %r7, 0;\n@%p4 mov.u32 %r12, 0;\nmov.u32 %r13, %r7;\nadd.u32 %r16, %r7, 1;\nmov.u32 %r14, %r16;\nsetp.ge.u32 %p5, %r16, %r4;\n@%p5 mov.u32 %r14, %r8;\nld.param.u64 %d1, [w];\nmov.u32 %r17, 0;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd0, [%d3];\nmov.u32 %r17, 1;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd1, [%d3];\nmov.u32 %r17, 2;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd2, [%d3];\nmov.u32 %r17, 3;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd3, [%d3];\nmov.u32 %r17, 4;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd4, [%d3];\nmov.u32 %r17, 5;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd5, [%d3];\nmov.u32 %r17, 6;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd6, [%d3];\nmov.u32 %r17, 7;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd7, [%d3];\nmov.u32 %r17, 8;\nmul.wide.u32 %d2, %r17, 8;\nadd.u64 %d3, %d1, %d2;\nld.global.f64 %fd8, [%d3];\nld.param.u64 %d6, [in];\nmov.u32 %r18, 0;\ncvt.rn.f64.u32 %fd9, %r18;\nmul.lo.u32 %r18, %r9, %r4;\nadd.u32 %r18, %r18, %r12;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd0;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r9, %r4;\nadd.u32 %r18, %r18, %r13;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd1;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r9, %r4;\nadd.u32 %r18, %r18, %r14;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd2;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r5, %r4;\nadd.u32 %r18, %r18, %r12;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd3;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r5, %r4;\nadd.u32 %r18, %r18, %r13;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd4;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r5, %r4;\nadd.u32 %r18, %r18, %r14;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd5;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r11, %r4;\nadd.u32 %r18, %r18, %r12;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd6;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r11, %r4;\nadd.u32 %r18, %r18, %r13;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd7;\nadd.f64 %fd9, %fd9, %fd11;\nmul.lo.u32 %r18, %r11, %r4;\nadd.u32 %r18, %r18, %r14;\nmul.wide.u32 %d4, %r18, 8;\nadd.u64 %d5, %d6, %d4;\nld.global.f64 %fd10, [%d5];\nmul.f64 %fd11, %fd10, %fd8;\nadd.f64 %fd9, %fd9, %fd11;\nld.param.u64 %d7, [out];\nmul.wide.u32 %d8, %r1, 8;\nadd.u64 %d9, %d7, %d8;\nst.global.f64 [%d9], %fd9;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("conv2d_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 256;
        let npix: usize = (n * n) as usize;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        let mut hw: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, npix * 8, 1), cuMemAllocManaged(&mut hout, npix * 8, 1), cuMemAllocManaged(&mut hw, 9 * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, npix);
        let output = std::slice::from_raw_parts_mut(hout as *mut f64, npix);
        let weights = std::slice::from_raw_parts_mut(hw as *mut f64, 9);
        for i in 0..npix { input[i] = (((i as u32) * 37 + 11) % 256) as f64; }
        let wv: [i64; 9] = [0, -1, 0, -1, 5, -1, 0, -1, 0];
        for k in 0..9 { weights[k] = wv[k] as f64; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pw: *mut c_void = hw;
        let mut pn: c_uint = n;
        let mut pnpix: c_uint = npix as c_uint;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pw as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void, &mut pnpix as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = npix as c_uint / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: identical tap order (row-major weights), edge clamp.
        let nn = n as usize;
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: i64 = 0;
        for y in 0..nn {
            for x in 0..nn {
                let cyA = if y == 0 { 0 } else { y - 1 };
                let cyC = if y + 1 >= nn { nn - 1 } else { y + 1 };
                let cxA = if x == 0 { 0 } else { x - 1 };
                let cxC = if x + 1 >= nn { nn - 1 } else { x + 1 };
                let mut acc: i64 = 0;
                acc += wv[0] * input[cyA * nn + cxA] as i64;
                acc += wv[1] * input[cyA * nn + x] as i64;
                acc += wv[2] * input[cyA * nn + cxC] as i64;
                acc += wv[3] * input[y * nn + cxA] as i64;
                acc += wv[4] * input[y * nn + x] as i64;
                acc += wv[5] * input[y * nn + cxC] as i64;
                acc += wv[6] * input[cyC * nn + cxA] as i64;
                acc += wv[7] * input[cyC * nn + x] as i64;
                acc += wv[8] * input[cyC * nn + cxC] as i64;
                let idx = y * nn + x;
                if (output[idx] as i64) != acc { if first_bad < 0 { first_bad = idx as isize; expected_val = acc; } ok = false; }
            }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, output[first_bad as usize], expected_val as f64); }
        println!("Conv2d_f64 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, output[0], output[npix - 1]);
    }
}
