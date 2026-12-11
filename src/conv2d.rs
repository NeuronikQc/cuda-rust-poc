// 3x3 sharpen convolution of a 256x256 integer image:
//   out = 5*center - up - down - left - right  (kernel [0,-1,0,-1,5,-1,0,-1,0]).
// Border pixels clamp to the edge (setp.eq.u32 + @p mov, validated form).
// u32 wrapping arithmetic on both sides: bit-exact vs a CPU reference.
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
fn build_ptx() -> String {
    let mut s = String::new();
    s.push_str(".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry conv2d(.param .u64 in, .param .u64 out, .param .u32 n)\n{\n.reg .u32 %r<48>;\n.reg .u64 %d<48>;\n.reg .pred %p<8>;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmul.lo.u32 %r1, %r1, %r2;\nmov.u32 %r3, %tid.x;\nadd.u32 %r1, %r1, %r3;\nld.param.u32 %r4, [n];\nsetp.ge.u32 %p1, %r1, %r4;\n@%p1 bra END;\nshr.u32 %r5, %r1, 8;\nand.b32 %r6, %r1, 255;\nld.param.u64 %d1, [in];\n");
    // 5 positions: center (no clamp), up, down, left, right (clamped row/col).
    // Each position: clamp row/col, compute flat index, load, accumulate.
    let mut acc: u32 = 0;
    let mut reg: u32 = 10;
    // center: row, col as-is
    s.push_str(&format!("mul.lo.u32 %r{}, %r5, 256;\nadd.u32 %r{}, %r{}, %r6;\n", reg, reg + 1, reg));
    s.push_str(&format!("mul.wide.u32 %d{}, %r{}, 4;\nadd.u64 %d{}, %d1, %d{};\nld.global.u32 %r{}, [%d{}];\n", reg + 2, reg + 1, reg + 3, reg + 2, reg + 4, reg + 3));
    // acc = 5 * center
    s.push_str(&format!("mul.lo.u32 %r{}, %r{}, 5;\n", reg + 5, reg + 4));
    acc = reg + 5;
    reg += 6;
    // up: row-1 clamped to 0, col as-is
    s.push_str(&format!("sub.u32 %r{}, %r5, 1;\nsetp.eq.u32 %p2, %r5, 0;\n@%p2 mov.u32 %r{}, 0;\n", reg, reg));
    s.push_str(&format!("mul.lo.u32 %r{}, %r{}, 256;\nadd.u32 %r{}, %r{}, %r6;\n", reg + 1, reg, reg + 2, reg + 1));
    s.push_str(&format!("mul.wide.u32 %d{}, %r{}, 4;\nadd.u64 %d{}, %d1, %d{};\nld.global.u32 %r{}, [%d{}];\n", reg + 3, reg + 2, reg + 4, reg + 3, reg + 5, reg + 4));
    s.push_str(&format!("sub.u32 %r{}, %r{}, %r{};\n", acc, acc, reg + 5));
    reg += 6;
    // down: row+1 clamped to 255, col as-is
    s.push_str(&format!("add.u32 %r{}, %r5, 1;\nsetp.eq.u32 %p2, %r5, 255;\n@%p2 mov.u32 %r{}, 255;\n", reg, reg));
    s.push_str(&format!("mul.lo.u32 %r{}, %r{}, 256;\nadd.u32 %r{}, %r{}, %r6;\n", reg + 1, reg, reg + 2, reg + 1));
    s.push_str(&format!("mul.wide.u32 %d{}, %r{}, 4;\nadd.u64 %d{}, %d1, %d{};\nld.global.u32 %r{}, [%d{}];\n", reg + 3, reg + 2, reg + 4, reg + 3, reg + 5, reg + 4));
    s.push_str(&format!("sub.u32 %r{}, %r{}, %r{};\n", acc, acc, reg + 5));
    reg += 6;
    // left: row as-is, col-1 clamped to 0
    s.push_str(&format!("sub.u32 %r{}, %r6, 1;\nsetp.eq.u32 %p3, %r6, 0;\n@%p3 mov.u32 %r{}, 0;\n", reg, reg));
    s.push_str(&format!("mul.lo.u32 %r{}, %r5, 256;\nadd.u32 %r{}, %r{}, %r{};\n", reg + 1, reg + 2, reg + 1, reg));
    s.push_str(&format!("mul.wide.u32 %d{}, %r{}, 4;\nadd.u64 %d{}, %d1, %d{};\nld.global.u32 %r{}, [%d{}];\n", reg + 3, reg + 2, reg + 4, reg + 3, reg + 5, reg + 4));
    s.push_str(&format!("sub.u32 %r{}, %r{}, %r{};\n", acc, acc, reg + 5));
    reg += 6;
    // right: row as-is, col+1 clamped to 255
    s.push_str(&format!("add.u32 %r{}, %r6, 1;\nsetp.eq.u32 %p3, %r6, 255;\n@%p3 mov.u32 %r{}, 255;\n", reg, reg));
    s.push_str(&format!("mul.lo.u32 %r{}, %r5, 256;\nadd.u32 %r{}, %r{}, %r{};\n", reg + 1, reg + 2, reg + 1, reg));
    s.push_str(&format!("mul.wide.u32 %d{}, %r{}, 4;\nadd.u64 %d{}, %d1, %d{};\nld.global.u32 %r{}, [%d{}];\n", reg + 3, reg + 2, reg + 4, reg + 3, reg + 5, reg + 4));
    s.push_str(&format!("sub.u32 %r{}, %r{}, %r{};\n", acc, acc, reg + 5));
    reg += 6;
    // store
    s.push_str(&format!("ld.param.u64 %d{}, [out];\nmul.wide.u32 %d{}, %r1, 4;\nadd.u64 %d{}, %d{}, %d{};\nst.global.u32 [%d{}], %r{};\nEND:\nret;\n}}", reg + 1, reg + 2, reg + 3, reg + 1, reg + 2, reg + 3, acc));
    s
}
fn main() {
    unsafe {
        cuInit(0);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, 0);
        cuCtxSetCurrent(ctx);
        let ptx = build_ptx();
        let mut m: CUmodule = ptr::null_mut();
        println!("cuModuleLoadData: {}", cuModuleLoadData(&mut m, CString::new(ptx).unwrap().as_ptr() as *const c_void));
        let n = CString::new("conv2d").unwrap();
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
        for i in 0..ni as usize {
            let row = (i as u32 >> 8) as i32;
            let col = (i as u32 & 255) as i32;
            let c = input[i] as i32;
            let up = input[((row - 1).clamp(0, 255) as u32 * 256 + col as u32) as usize] as i32;
            let down = input[((row + 1).clamp(0, 255) as u32 * 256 + col as u32) as usize] as i32;
            let left = input[(row as u32 * 256 + (col - 1).clamp(0, 255) as u32) as usize] as i32;
            let right = input[(row as u32 * 256 + (col + 1).clamp(0, 255) as u32) as usize] as i32;
            let expected = (5 * c - up - down - left - right) as u32;
            if out[i] != expected { if first_bad < 0 { first_bad = i as isize; } ok = false; }
        }
        if first_bad >= 0 { println!("bad index {}: got {} expected {}", first_bad, out[first_bad as usize], 0u32); }
        println!("Conv2d check: {} (out[0]={} out[65535]={})", if ok { "EXACT" } else { "MISMATCH" }, out[0], out[(ni - 1) as usize]);
    }
}
