// Min of three f64 arrays (a, b, c) -> out = min(a, b, c).
// t1 = min(a, b) via setp.gt.f64 + selp.f64 (p = (a > b); selp(a, b, p) =
// (a>b ? a : b) = min). out = min(t1, c) via setp.gt.f64 + selp.f64.
// Input integer-valued (-128..127) -> exact. All instructions validated.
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry min3_f64(.param .u64 a, .param .u64 b, .param .u64 c, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<8>;\n.reg .u64 %d<16>;\n.reg .f64 %f<8>;\n.reg .pred %p<4>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [a];\nld.param.u64 %d2, [b];\nld.param.u64 %d3, [c];\nld.param.u64 %d4, [out];\nmul.wide.u32 %d5, %r1, 8;\nadd.u64 %d6, %d1, %d5;\nld.global.f64 %f1, [%d6];\nadd.u64 %d7, %d2, %d5;\nld.global.f64 %f2, [%d7];\nadd.u64 %d8, %d3, %d5;\nld.global.f64 %f3, [%d8];\nsetp.gt.f64 %p2, %f1, %f2;\nselp.f64 %f4, %f2, %f1, %p2;\nsetp.gt.f64 %p3, %f4, %f3;\nselp.f64 %f5, %f3, %f4, %p3;\nmul.wide.u32 %d9, %r1, 8;\nadd.u64 %d10, %d4, %d9;\nst.global.f64 [%d10], %f5;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("min3_f64").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut ha: *mut c_void = ptr::null_mut();
        let mut hb: *mut c_void = ptr::null_mut();
        let mut hc: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {} {} {}", cuMemAllocManaged(&mut ha, (n as usize) * 8, 1), cuMemAllocManaged(&mut hb, (n as usize) * 8, 1), cuMemAllocManaged(&mut hc, (n as usize) * 8, 1), cuMemAllocManaged(&mut hout, (n as usize) * 8, 1));
        let a = std::slice::from_raw_parts_mut(ha as *mut f64, n as usize);
        let b = std::slice::from_raw_parts_mut(hb as *mut f64, n as usize);
        let c = std::slice::from_raw_parts_mut(hc as *mut f64, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut f64, n as usize);
        for i in 0..n as usize { a[i] = ((i as i32 * 37 + 11) % 256 - 128) as f64; b[i] = ((i as i32 * 53 + 7) % 256 - 128) as f64; c[i] = ((i as i32 * 91 + 3) % 256 - 128) as f64; }
        let mut pa: *mut c_void = ha;
        let mut pb: *mut c_void = hb;
        let mut pc: *mut c_void = hc;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 5] = [&mut pa as *mut *mut c_void as *mut c_void, &mut pb as *mut *mut c_void as *mut c_void, &mut pc as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: out[i] = min(a[i], b[i], c[i]).
        let mut ok = true;
        let mut first_bad: isize = -1;
        let mut expected_val: f64 = 0.0;
        for i in 0..n as usize {
            let e = a[i].min(b[i]).min(c[i]);
            if out[i] != e { if first_bad < 0 { first_bad = i as isize; expected_val = e; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], expected_val); }
        println!("Min3_f64 check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(n - 1) as usize]);
    }
}
