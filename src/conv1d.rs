// 1D 5-tap convolution (filter [1,2,3,2,1]) over 65536 integer-valued floats.
// Boundary threads (i < 2 or i >= n-2) are guarded (setp + @%p bra, validated
// form from edge.rs) and store 0. mul.f32 + add.f32 in a fixed order; all
// values are small integers so the result is bit-exact vs a CPU reference
// computed in the same order.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry conv(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<24>;\n.reg .f32 %f<16>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, 2;\n@%p1 bra C1;\nbra STORE0;\nC1:\nsub.u32 %r5, %r4, 2;\nsetp.lt.u32 %p2, %r1, %r5;\n@%p2 bra COMPUTE;\nbra STORE0;\nCOMPUTE:\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nsub.u32 %r6, %r1, 2;\nmul.wide.u32 %d4, %r6, 4;\nadd.u64 %d5, %d1, %d4;\nld.global.f32 %f1, [%d5];\nmul.f32 %f2, %f1, 0f3F800000;\nsub.u32 %r7, %r1, 1;\nmul.wide.u32 %d6, %r7, 4;\nadd.u64 %d7, %d1, %d6;\nld.global.f32 %f3, [%d7];\nmul.f32 %f4, %f3, 0f40000000;\nadd.f32 %f5, %f2, %f4;\nld.global.f32 %f6, [%d3];\nmul.f32 %f7, %f6, 0f40400000;\nadd.f32 %f8, %f5, %f7;\nadd.u32 %r8, %r1, 1;\nmul.wide.u32 %d8, %r8, 4;\nadd.u64 %d9, %d1, %d8;\nld.global.f32 %f9, [%d9];\nmul.f32 %f10, %f9, 0f40000000;\nadd.f32 %f11, %f8, %f10;\nadd.u32 %r9, %r1, 2;\nmul.wide.u32 %d10, %r9, 4;\nadd.u64 %d11, %d1, %d10;\nld.global.f32 %f12, [%d11];\nmul.f32 %f13, %f12, 0f3F800000;\nadd.f32 %f14, %f11, %f13;\nld.param.u64 %d12, [out];\nmul.wide.u32 %d13, %r1, 4;\nadd.u64 %d14, %d12, %d13;\nst.global.f32 [%d14], %f14;\nbra END;\nSTORE0:\nmov.f32 %f15, 0f00000000;\nld.param.u64 %d15, [out];\nmul.wide.u32 %d16, %r1, 4;\nadd.u64 %d17, %d15, %d16;\nst.global.f32 [%d17], %f15;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("conv").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (ni as usize) * 4, 1), cuMemAllocManaged(&mut hout, (ni as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, ni as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f32, ni as usize);
        for i in 0..ni as usize { input[i] = ((i as i32) % 101) as f32 - 50.0; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = ni;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = (ni + threads - 1) / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        let w = [1.0f32, 2.0, 3.0, 2.0, 1.0];
        let mut ok = true;
        let mut first_bad: isize = -1;
        for i in 0..ni as usize {
            let expected = if i < 2 || i >= ni as usize - 2 { 0.0 } else {
                let base = i as isize;
                let mut s = 0.0f32;
                for k in 0..5 { s += input[(base + k as isize - 2) as usize] * w[k]; }
                s
            };
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], if first_bad < 2 || first_bad as usize >= ni as usize - 2 { 0.0 } else { 0.0 }); }
        println!("Conv check: {} (out[0]={} out[2]={} out[3]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[2], out[3]);
    }
}
