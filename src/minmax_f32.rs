// Min and max of an f32 array via a single-thread sequential loop + min.f32/max.f32.
// Integer-valued 0..255 -> min/max exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry minmax_f32(.param .u64 in, .param .u64 out_min, .param .u64 out_max, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<12>;\n.reg .f32 %f<8>;\n.reg .pred %p<6>;\nmov.u32 %r1, %tid.x;\nsetp.ne.u32 %p1, %r1, 0;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.global.f32 %f1, [%d1];\nld.global.f32 %f2, [%d1];\nmov.u32 %r2, 1;\nLOOP:\nld.param.u32 %r3, [n];\nsetp.ge.u32 %p2, %r2, %r3;\n@%p2 bra DONE;\nmul.wide.u32 %d2, %r2, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.f32 %f3, [%d3];\nmin.f32 %f1, %f1, %f3;\nmax.f32 %f2, %f2, %f3;\nadd.u32 %r2, %r2, 1;\nbra LOOP;\nDONE:\nld.param.u64 %d4, [out_min];\nst.global.f32 [%d4], %f1;\nld.param.u64 %d5, [out_max];\nst.global.f32 [%d5], %f2;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("minmax_f32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hmin: *mut c_void = ptr::null_mut();
        let mut hmax: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hmin, 4, 1), cuMemAllocManaged(&mut hmax, 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f32, n as usize);
        let out_min = std::slice::from_raw_parts_mut(hmin as *mut f32, 1);
        let out_max = std::slice::from_raw_parts_mut(hmax as *mut f32, 1);
        for i in 0..n as usize { input[i] = (i % 256) as f32; }
        let mut pin: *mut c_void = hin;
        let mut pmin: *mut c_void = hmin;
        let mut pmax: *mut c_void = hmax;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pmin as *mut *mut c_void as *mut c_void, &mut pmax as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: min and max of all elements.
        let mut expected_min = input[0];
        let mut expected_max = input[0];
        for i in 0..n as usize {
            if input[i] < expected_min { expected_min = input[i]; }
            if input[i] > expected_max { expected_max = input[i]; }
        }
        println!("Minmax_f32 check: {} (min={} expected_min={}, max={} expected_max={})", if out_min[0] == expected_min && out_max[0] == expected_max { "EXACT" } else { "MISMATCH" }, out_min[0], expected_min, out_max[0], expected_max);
    }
}
