// Min/max of 65536 u32 integers via atom.global.min.u32 + atom.global.max.u32
// (both validated). Input values 0..255. min accumulator init u32::MAX
// host-side -> min(MAX, values) = true min; max init 0 -> max(0, values) =
// true max. Bit-exact vs a CPU reference.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry reduce_u32_minmax(.param .u64 in, .param .u64 out_min, .param .u64 out_max, .param .u32 n)\n{\n.reg .u32 %r<12>;\n.reg .u64 %d<8>;\n.reg .pred %p<2>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nld.param.u64 %d4, [out_min];\natom.global.min.u32 %r6, [%d4], %r5;\nld.param.u64 %d5, [out_max];\natom.global.max.u32 %r7, [%d5], %r5;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("reduce_u32_minmax").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hmin: *mut c_void = ptr::null_mut();
        let mut hmax: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hmin, 4, 1), cuMemAllocManaged(&mut hmax, 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let out_min = std::slice::from_raw_parts_mut(hmin as *mut u32, 1);
        let out_max = std::slice::from_raw_parts_mut(hmax as *mut u32, 1);
        for i in 0..n as usize { input[i] = ((i as u32) * 37 + 11) % 256; }
        out_min[0] = u32::MAX;
        out_max[0] = 0;
        let mut pin: *mut c_void = hin;
        let mut pmin: *mut c_void = hmin;
        let mut pmax: *mut c_void = hmax;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 4] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pmin as *mut *mut c_void as *mut c_void, &mut pmax as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: min/max of input.
        let ref_min = input.iter().min().copied().unwrap();
        let ref_max = input.iter().max().copied().unwrap();
        println!("Reduce_u32_minmax check: {} (min gpu={} ref={}, max gpu={} ref={})", if out_min[0] == ref_min && out_max[0] == ref_max { "EXACT" } else { "MISMATCH" }, out_min[0], ref_min, out_max[0], ref_max);
    }
}
