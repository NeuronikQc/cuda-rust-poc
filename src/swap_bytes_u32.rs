// Byte-swap (bswap) of a u32 array via and.b32/shl.b32/shr.b32/or.b32.
// bswap(x) = ((x&0xFF)<<24) | ((x&0xFF00)<<8) | ((x&0xFF0000)>>8) | ((x&0xFF000000)>>24).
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
const PTX: &str = ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry swap_bytes_u32(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<16>;\n.reg .u64 %d<8>;\n.reg .pred %p<6>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nld.param.u64 %d1, [in];\nmul.wide.u32 %d2, %r1, 4;\nadd.u64 %d3, %d1, %d2;\nld.global.u32 %r5, [%d3];\nmov.u32 %r6, 255;\nmov.u32 %r7, 65280;\nmov.u32 %r8, 16711680;\nmov.u32 %r9, 4278190080;\nand.b32 %r10, %r5, %r6;\nshl.b32 %r10, %r10, 24;\nand.b32 %r11, %r5, %r7;\nshl.b32 %r11, %r11, 8;\nor.b32 %r10, %r10, %r11;\nand.b32 %r12, %r5, %r8;\nshr.b32 %r12, %r12, 8;\nor.b32 %r10, %r10, %r12;\nand.b32 %r13, %r5, %r9;\nshr.b32 %r13, %r13, 24;\nor.b32 %r14, %r10, %r13;\nld.param.u64 %d4, [out];\nadd.u64 %d5, %d4, %d2;\nst.global.u32 [%d5], %r14;\nEND:\nret;\n}";
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = CString::new(PTX).unwrap();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void));
        let n = CString::new("swap_bytes_u32").unwrap();
        let mut f: CUfunction = ptr::null_mut();
        println!("cuModuleGetFunction: {}", cuModuleGetFunction(&mut f, m, n.as_ptr()));
        let n: u32 = 65536;
        let mut hin: *mut c_void = ptr::null_mut();
        let mut hout: *mut c_void = ptr::null_mut();
        println!("AllocManaged: {} {}", cuMemAllocManaged(&mut hin, (n as usize) * 4, 1), cuMemAllocManaged(&mut hout, (n as usize) * 4, 1));
        let input = std::slice::from_raw_parts_mut(hin as *mut u32, n as usize);
        let out = std::slice::from_raw_parts_mut(hout as *mut u32, n as usize);
        for i in 0..n as usize { input[i] = i as u32 * 37 + 11; }
        let mut pin: *mut c_void = hin;
        let mut pout: *mut c_void = hout;
        let mut pn: c_uint = n;
        let mut params: [*mut c_void; 3] = [&mut pin as *mut *mut c_void as *mut c_void, &mut pout as *mut *mut c_void as *mut c_void, &mut pn as *mut c_uint as *mut c_void];
        let threads: c_uint = 256;
        let blocks: c_uint = n / threads;
        println!("cuLaunchKernel: {}", cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()));
        println!("cuCtxSynchronize: {}", cuCtxSynchronize());
        // CPU reference: bswap(x) = x.swap_bytes().
        let mut all_exact = true;
        for i in 0..n as usize {
            let expected = input[i].swap_bytes();
            if out[i] != expected { all_exact = false; }
        }
        println!("Swap_bytes_u32 check: {} (out[0]={:#010x} expected={:#010x}, all_exact={})", if all_exact { "EXACT" } else { "MISMATCH" }, out[0], input[0].swap_bytes(), all_exact);
    }
}
