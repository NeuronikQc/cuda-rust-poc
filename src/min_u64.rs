// Min of a u64 array via atom.global.min.u64.
// Accumulator initialized to u64::MAX via a kernel (init_max_u64) since
// cuMemsetD8 returns 201 on GB10. Input integer-valued (0..255) -> min is exact.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry init_max_u64(.param .u64 out)\n{\n.reg .u32 %r<4>;\n.reg .u64 %d<4>;\n.reg .pred %p<4>;\nmov.u32 %r1, %tid.x;\nsetp.eq.u32 %p1, %r1, 0;\n@%p1 bra INIT;\nret;\nINIT:\nld.param.u64 %d1, [out];\nmov.u64 %d2, 18446744073709551615;\nst.global.u64 [%d1], %d2;\nret;\n}\n.visible .entry min_u64(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<12>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.u64 %d5, [%d4];\natom.global.min.u64 %d6, [%d2], %d5;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n_init = CString::new("init_max_u64").unwrap();
        let mut f_init: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction(init): {}", cuModuleGetFunction(&mut f_init, m, n_init.as_ptr()));
        let n_min = CString::new("min_u64").unwrap();
        let mut f_min: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction(min): {}", cuModuleGetFunction(&mut f_min, m, n_min.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u64, 1);
        for i in 0..n as usize { input[i] = ((i as u64 * 37 + 11) % 256); }
        // Initialize accumulator to u64::MAX using the init kernel (single thread).
        let mut pout: *mut c_void = hout;
        let mut init_params: [*mut c_void; 1] = [&mut pout as *mut *mut c_void as *mut c_void];
        println!("cuLaunchKernel(init): {}", cuLaunchKernel(f_init, 1, 1, 1, 1, 1, 1, 0, ptr::null_mut(), init_params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize(init): {}", cuCtxSynchronize());
        let mut pin: *mut c_void = hin;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel(min): {}", cuLaunchKernel(f_min, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize(min): {}", cuCtxSynchronize());
        // CPU reference: min of all elements.
        let mut expected: u64 = u64::MAX;
        for i in 0..n as usize { if input[i] < expected { expected = input[i]; } }
        println!("Min_u64 check: {} (out[0]={} expected={})", if out[0] == expected { "EXACT" } else { "MISMATCH" }, out[0], expected);
    }
}
