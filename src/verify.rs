// Verification avec codes d'erreur explicites.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry vadd(.param .u64 a, .param .u64 b, .param .u64 c)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .f32 %f<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u64 %d1, [a];\nld.param.u64 %d2, [b];\nld.param.u64 %d3, [c];\nmul.wide.u32 %d4, %r1, 4;\nadd.u64 %d5, %d1, %d4;\nadd.u64 %d6, %d2, %d4;\nadd.u64 %d7, %d3, %d4;\nld.global.f32 %f1, [%d5];\nld.global.f32 %f2, [%d6];\nadd.f32 %f3, %f1, %f2;\nst.global.f32 [%d7], %f3;\nret;\n}";
fn main() {
    unsafe {
        let r = cuInit(0); println!("cuInit: {}", r);
        let mut ctx: *mut c_void = ptr::null_mut();
        println!("cuDevicePrimaryCtxRetain: {}", cuDevicePrimaryCtxRetain(&mut ctx, 0));
        println!("cuCtxSetCurrent: {}", cuCtxSetCurrent(ctx));
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("vadd").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let ni = 1usize << 20;
        let bytes = ni * 4;
        let mut ha: *mut c_void = ptr::null_mut();
        let mut hb: *mut c_void = ptr::null_mut();
        let mut hc: *mut c_void = ptr::null_mut();
        println!("AllocManaged A: {} p={:p}", cuMemAllocManaged(&mut ha, bytes, 1), ha);
        println!("AllocManaged B: {} p={:p}", cuMemAllocManaged(&mut hb, bytes, 1), hb);
        println!("AllocManaged C: {} p={:p}", cuMemAllocManaged(&mut hc, bytes, 1), hc);
        let a = std::slice::from_raw_parts_mut(ha as *mut f32, ni);
        let b = std::slice::from_raw_parts_mut(hb as *mut f32, ni);
        let c = std::slice::from_raw_parts_mut(hc as *mut f32, ni);
        for i in 0..ni { a[i] = i as f32; b[i] = i as f32 * 2.0; c[i] = -1.0; }
        let threads: c_uint = 256;
        let blocks: c_uint = ((ni as u32) + threads - 1) / threads;
        let mut pa0: *mut c_void = ha;
        let mut pa1: *mut c_void = hb;
        let mut pa2: *mut c_void = hc;
        let mut params: [*mut c_void; 3] = [&mut pa0 as *mut *mut c_void as *mut c_void, &mut pa1 as *mut *mut c_void as *mut c_void, &mut pa2 as *mut *mut c_void as *mut c_void];
        // 1er launch (JIT) - verifie le code
        let t0 = std::time::Instant::now();
        let rl = cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut());
        println!("cuLaunchKernel: {}", rl);
        let rs = cuCtxSynchronize();
        println!("cuCtxSynchronize: {} (apres JIT)", rs);
        println!("JIT time: {:.3} ms", t0.elapsed().as_secs_f64() * 1e3);
        println!("c[0]={} c[1]={} c[100]={} c[1048575]={}", c[0], c[1], c[100], c[1048575]);
        let ok = (0..ni).all(|i| (c[i] - (a[i] + b[i])).abs() < 1e-3);
        println!("Resultat exact: {}", if ok { "OUI" } else { "NON" });
        // steady-state avec verification
        let t1 = std::time::Instant::now();
        let mut rl2 = 0;
        let mut rs2 = 0;
        for _ in 0..10 {
            rl2 = cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut());
            rs2 = cuCtxSynchronize();
        }
        println!("Steady: launch={} sync={} temps={:.3} ms/launch", rl2, rs2, t1.elapsed().as_secs_f64() * 1e3 / 10.0);
    }
}
