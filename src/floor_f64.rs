// Floor of a f64 array. Algorithm: t = cvt.rni.u32.f64(x) (round-to-nearest);
// u = cvt.rn.f64.u32(t) (back to f64, exact since t <= 65535); p = (u > x);
// out = u - (p ? 1 : 0) = u + (p ? -1 : 0). -1.0 via sub.f64(0, 1); 1.0 via
// cvt.rn.f64.u32(r=1). Input ((i*37+11)%256) + 0.75 (fraction 0.75 -> rni
// rounds up, u=x+0.25>x, p=true, floor=u-1=integer below). Bit-exact vs
// CPU floor.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry floor_f64(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<12>;\n.reg .f64 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nld.param.u64 %d2, [out];\nmul.wide.u32 %d3, %r1, 8;\nadd.u64 %d4, %d1, %d3;\nld.global.f64 %f1, [%d4];\ncvt.rni.u32.f64 %r5, %f1;\ncvt.rn.f64.u32 %f2, %r5;\nsetp.gt.f64 %p2, %f2, %f1;\nmov.u32 %r6, 1;\ncvt.rn.f64.u32 %f3, %r6;\nsub.f64 %f4, %f1, %f1;\nsub.f64 %f5, %f4, %f3;\nselp.f64 %f6, %f5, %f4, %p2;\nadd.f64 %f7, %f2, %f6;\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d2, %d5;\nst.global.f64 [%d6], %f7;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("floor_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { input[i] = ((i as u32 * 37 + 11) % 256) as f64 + 0.75; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[i] = input[i].floor().
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: f64 = 0.0;
        for i in 0..n as usize {
            let e = input[i].floor();
            if out[i] != e { if first_bad < 0 { first_bad = i as isize; expected_val = e; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val); }
        println!("Floor_f64 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
