// f32 port of the existing u32 conv2d. 256x256 f32 image, values
// (i*37+11)%256 as f32 (integer-valued). 5-point cross:
// out = 5*center - up - down - left - right (clamped borders). Integer result
// (max 1275, min -1020) -> exact in f32. Uses mul.f32/add/sub.f32, @p mov,
// ld/st.global.f32 (all validated). mov.f32 immediate 0f40A00000 = 5.0.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry conv2d_f32(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<16>;\n.reg .f32 %f<8>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nshr.u32 %r5, %r1, 8;\nand.b32 %r6, %r1, 255;\nld.param.u64 %d1, [in];\nmul.lo.u32 %r7, %r5, 256;\nadd.u32 %r8, %r7, %r6;\nmul.wide.u32 %d2, %r8, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.f32 %f1, [%d3];\nmov.f32 %f2, 0f40A00000;\nmul.f32 %f3, %f1, %f2;\nsub.u32 %r9, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r9, 0;\nmul.lo.u32 %r10, %r9, 256;\nadd.u32 %r11, %r10, %r6;\nmul.wide.u32 %d4, %r11, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f4, [%d5];\nsub.f32 %f3, %f3, %f4;\nadd.u32 %r12, %r5, 1;\nsetp.eq.u32 %p3, %r5, 255;\n@%p3 mov.u32 %r12, 255;\nmul.lo.u32 %r13, %r12, 256;\nadd.u32 %r14, %r13, %r6;\nmul.wide.u32 %d6, %r14, 4;\nadd.u64 %d7, %d1, %d6;\nld.global.f32 %f5, [%d7];\nsub.f32 %f3, %f3, %f5;\nsub.u32 %r15, %r6, 1;\nsetp.eq.u32 %p4, %r6, 0;\n@%p4 mov.u32 %r15, 0;\nmul.lo.u32 %r16, %r5, 256;\nadd.u32 %r17, %r16, %r15;\nmul.wide.u32 %d8, %r17, 4;\nadd.u64 %d9, %d1, %d8;\nld.global.f32 %f6, [%d9];\nsub.f32 %f3, %f3, %f6;\nadd.u32 %r18, %r6, 1;\nsetp.eq.u32 %p5, %r6, 255;\n@%p5 mov.u32 %r18, 255;\nmul.lo.u32 %r19, %r5, 256;\nadd.u32 %r20, %r19, %r18;\nmul.wide.u32 %d10, %r20, 4;\nadd.u64 %d11, %d1, %d10;\nld.global.f32 %f7, [%d11];\nsub.f32 %f3, %f3, %f7;\nld.param.u64 %d12, [out];\nmul.wide.u32 %d13, %r1, 4;\nadd.u64 %d14, %d12, %d13;\nst.global.f32 [%d14], %f3;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("conv2d_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f32, n as usize);
        for i in 0..n as usize { input[i] = ((((i as u32) * 37 + 11) % 256) as f32); }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out = 5*center - up - down - left - right (clamped).
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut got_val: f32 = 0.0;
        let mut expected_val: f32 = 0.0;
        for i in 0..n as usize {
            let row = (i as u32 >> 8) as usize;
            let col = (i as u32 & 255) as usize;
            let center = input[i];
            let up = input[(if row == 0 { 0 } else { row - 1 }) * 256 + col];
            let down = input[(if row == 255 { 255 } else { row + 1 }) * 256 + col];
            let left = input[row * 256 + (if col == 0 { 0 } else { col - 1 })];
            let right = input[row * 256 + (if col == 255 { 255 } else { col + 1 })];
            let expected = 5.0_f32 * center - up - down - left - right;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; got_val = out[i]; expected_val = expected; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, got_val, expected_val); }
        println!("Conv2d_f32 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
