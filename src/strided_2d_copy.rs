// Copy a 128x64 logical integer matrix stored with row stride 80 (padding 16)
// into a contiguous 128x64 output: out[i] = in[(i/cols)*stride + (i%cols)].
// Integer values -> exact vs a CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry strided_2d_copy(.param .u64 in, .param .u64 out, .param .u32 rows, .param .u32 cols, .param .u32 stride)\n{\n.reg .u32 %r<24>;\n.reg .u64 %d<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [rows];\nmul.lo.u32 %r5, %r4, %r4;\nld.param.u32 %r6, [cols];\nmul.lo.u32 %r7, %r4, %r6;\nsetp.ge.u32 %p1, %r1, %r7;\n@%p1 bra END;\ndiv.u32 %r8, %r1, %r6;\nmul.lo.u32 %r9, %r8, %r6;\nsub.u32 %r10, %r1, %r9;\nld.param.u32 %r11, [stride];\nmul.lo.u32 %r12, %r8, %r11;\nadd.u32 %r13, %r12, %r10;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r13, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r14, [%d3];\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r1, 4;\nadd.u64 %d6, %d4, %d5;\nst.global.u32 [%d6], %r14;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("strided_2d_copy").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let rows: u32 = 128;
        let cols: u32 = 64;
        let stride: u32 = 80;
        let in_n: usize = (rows * stride) as usize;
        let out_n: usize = (rows * cols) as usize;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, in_n * 4, 1), cuMemAllocManaged(&mut hout, out_n * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, in_n);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, out_n);
        for i in 0..in_n { input[i] = ((i as u32) * 37 + 11) % 256; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut prows: c_uint = rows;
        let mut pcols: c_uint = cols;
        let mut pstride: c_uint = stride;
        let mut params: [*mut c_void; 5] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut prows as *mut c_uint as *mut c_void, &mut pcols as *mut c_uint as *mut c_void, &mut pstride as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (out_n as c_uint + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..out_n {
            let row = i / cols as usize;
            let col = i % cols as usize;
            let expected = input[row * stride as usize + col];
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0u32); }
        println!("Strided_2d_copy check: {} (out[0]={} out[8191]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[out_n - 1]);
    }
}
