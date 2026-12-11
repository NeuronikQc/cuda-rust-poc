// 3x3 box blur of a 256x256 integer image: out[i] = (sum of the 9-clamped
// neighborhood) / 9. Border pixels clamp to the edge (setp.eq.u32 + @p mov,
// validated form). Integer division truncates on both sides: bit-exact vs a
// CPU reference computing the same clamp + integer division.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry blur(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<64>;\n.reg .u64 %d<16>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nshr.u32 %r5, %r1, 8;\nand.b32 %r6, %r1, 255;\nmov.u32 %r7, 0;\nsub.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r8, 0;\nsub.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 0;\n@%p3 mov.u32 %r9, 0;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nsub.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r8, 0;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r6;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nsub.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r8, 0;\nadd.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 255;\n@%p3 mov.u32 %r9, 255;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nmov.u32 %r8, %r5;\nsub.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 0;\n@%p3 mov.u32 %r9, 0;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nmov.u32 %r8, %r5;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r6;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nmov.u32 %r8, %r5;\nadd.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 255;\n@%p3 mov.u32 %r9, 255;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nadd.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 255;\n@%p2 mov.u32 %r8, 255;\nsub.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 0;\n@%p3 mov.u32 %r9, 0;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nadd.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 255;\n@%p2 mov.u32 %r8, 255;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r6;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\nadd.u32 %r8, %r5, 1;\nsetp.eq.u32 %p2, %r5, 255;\n@%p2 mov.u32 %r8, 255;\nadd.u32 %r9, %r6, 1;\nsetp.eq.u32 %p3, %r6, 255;\n@%p3 mov.u32 %r9, 255;\nmul.lo.u32 %r10, %r8, 256;\nadd.u32 %r10, %r10, %r9;\nmul.wide.u32 %d2, %r10, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r11, [%d3];\nadd.u32 %r7, %r7, %r11;\ndiv.u32 %r12, %r7, 9;\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r1, 4;\nadd.u64 %d6, %d4, %d5;\nst.global.u32 [%d6], %r12;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("blur").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let side: u32 = 256;
        let ni: u32 = side * side;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hout, (ni as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, ni as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, ni as usize);
        for i in 0..ni as usize { input[i] = ((i as u32) * 37 + 11) % 256; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = ni;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = ni / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_bad: u32 = 0;
        for i in 0..ni as usize {
            let row = (i as u32 >> 8) as i32;
            let col = (i as u32 & 255) as i32;
            let mut s = 0u32;
            for dr in [-1i32, 0, 1] { for dc in [-1i32, 0, 1] {
                let rr = (row + dr).clamp(0, 255) as u32;
                let cc = (col + dc).clamp(0, 255) as u32;
                s += input[(rr * 256 + cc) as usize];
            } }
            let expected = s / 9;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; expected_bad = expected; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_bad); }
        println!("Blur check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(ni - 1) as usize]);
    }
}
