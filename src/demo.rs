// Kernel CUDA 100% Rust : rustc + PTX inline + Driver API.
// Pas de nvcc, pas de CUDA C++, pas de cargo : rustc et libcuda (pilote) suffisent.
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    fn cuDeviceGet(dev: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceComputeCapability(major: *mut c_int, minor: *mut c_int, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, module: CUmodule, name: *const c_char) -> CUresult;
    fn cuMemAlloc(dptr: *mut *mut c_void, bytesize: usize) -> CUresult;
    fn cuMemAllocManaged(dptr: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
    fn cuMemcpyHtoD(dptr: *mut c_void, src: *const c_void, count: usize) -> CUresult;
    fn cuMemcpyDtoH(dst: *mut c_void, src: *mut c_void, count: usize) -> CUresult;
    fn cuMemFree(dptr: *mut c_void) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction,
        gridX: c_uint, gridY: c_uint, gridZ: c_uint,
        blockX: c_uint, blockY: c_uint, blockZ: c_uint,
        sharedMemBytes: c_uint, hStream: *mut c_void,
        kernelParams: *mut *mut c_void, extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
}

const PTX: &str = "
.version 8.0
.target sm_75
.address_size 64
.visible .entry vadd(.param .u64 a, .param .u64 b, .param .u64 c)
{
    .reg .u32   %r<8>;
    .reg .u64   %d<16>;
    .reg .f32   %f<8>;

    // i = blockIdx.x * blockDim.x + threadIdx.x
    mov.u32     %r1, %ctaid.x;
    mov.u32     %r2, %ntid.x;
    mul.lo.u32  %r1, %r1, %r2;
    mov.u32     %r3, %tid.x;
    add.u32     %r1, %r1, %r3;

    // adresses des tableaux
    ld.param.u64 %d1, [a];
    ld.param.u64 %d2, [b];
    ld.param.u64 %d3, [c];

    // offset en octets = 4 * i
    mul.wide.u32 %d4, %r1, 4;
    add.u64      %d5, %d1, %d4;
    add.u64      %d6, %d2, %d4;
    add.u64      %d7, %d3, %d4;

    // c[i] = a[i] + b[i]
    ld.global.f32 %f1, [%d5];
    ld.global.f32 %f2, [%d6];
    add.f32       %f3, %f1, %f2;
    st.global.f32 [%d7], %f3;

    ret;
}
";

fn check(res: CUresult, what: &str) {
    assert_eq!(res, 0, "{what} a echoue (CUresult {res})");
}

fn main() {
    let n: usize = 1 << 20; // 1 048 576 floats
    let bytes = n * std::mem::size_of::<f32>();

    // Un seul bloc unsafe : tout le FFI du pilote CUDA.
    unsafe {
    check(cuInit(0), "cuInit");
    let mut count: c_int = 0;
    check(cuDeviceGetCount(&mut count), "cuDeviceGetCount");
    let mut dev: CUdevice = 0;
    check(cuDeviceGet(&mut dev, 0), "cuDeviceGet");

    let mut name = [0u8; 100];
    check(cuDeviceGetName(name.as_mut_ptr() as *mut c_char, 100, dev), "cuDeviceGetName");
    let mut maj: c_int = 0;
    let mut min: c_int = 0;
    check(cuDeviceComputeCapability(&mut maj, &mut min, dev), "cuDeviceComputeCapability");

    let mut ctx: CUcontext = ptr::null_mut();
    check(cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

    let ptx = CString::new(PTX).expect("PTX sans NUL interne");
    let mut module: CUmodule = ptr::null_mut();
    check(cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData (JIT du PTX)");
    let fname = CString::new("vadd").unwrap();
    let mut func: CUfunction = ptr::null_mut();
    check(cuModuleGetFunction(&mut func, module, fname.as_ptr()), "cuModuleGetFunction");

    let mut da: *mut c_void = ptr::null_mut();
    let mut db: *mut c_void = ptr::null_mut();
    let mut dc: *mut c_void = ptr::null_mut();
    // GB10/Tegra : cuMemAlloc echoue (201) ; cuMemAllocManaged fonctionne (memoire unifiee).
    check(cuMemAllocManaged(&mut da, bytes, 1), "cuMemAllocManaged a");
    check(cuMemAllocManaged(&mut db, bytes, 1), "cuMemAllocManaged b");
    check(cuMemAllocManaged(&mut dc, bytes, 1), "cuMemAllocManaged c");

    // GB10 : memoire unifiee -> ecriture directe via le pointeur, pas de memcpy.
    let a = std::slice::from_raw_parts_mut(da as *mut f32, n);
    let b = std::slice::from_raw_parts_mut(db as *mut f32, n);
    let c = std::slice::from_raw_parts_mut(dc as *mut f32, n);
    for i in 0..n { a[i] = i as f32; b[i] = i as f32 * 2.0; }

    let threads: c_uint = 256;
    let blocks: c_uint = ((n as u32) + threads - 1) / threads;
    let mut pa0: *mut c_void = da;
    let mut pa1: *mut c_void = db;
    let mut pa2: *mut c_void = dc;
    let mut params: [*mut c_void; 3] = [&mut pa0 as *mut *mut c_void as *mut c_void, &mut pa1 as *mut *mut c_void as *mut c_void, &mut pa2 as *mut *mut c_void as *mut c_void];
    let t0 = std::time::Instant::now();
    check(
        cuLaunchKernel(func, blocks, 1, 1, threads, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()),
        "cuLaunchKernel",
    );
    check(cuCtxSynchronize(), "cuCtxSynchronize");
    let elapsed = t0.elapsed();

    // Lecture directe de la memoire unifiee (deja dans c via le pointeur).

    let ok = (0..n).all(|i| (c[i] - (a[i] + b[i])).abs() < 1e-3);

    println!("GPU          : {}", String::from_utf8_lossy(&name).trim_matches('\0').to_string());
    println!("Compute Cap. : sm_{}.{}", maj, min);
    println!("Kernel       : vadd (PTX .version 8.0, compile par rustc, JIT par le pilote)");
    println!("Taille       : {} floats, {} blocs x {} threads", n, blocks, threads);
    println!("Resultat     : c = a + b exact pour tout i : {}", if ok { "OUI" } else { "NON" });
    println!("Temps launch+sync : {:.3} ms", elapsed.as_secs_f64() * 1e3);

    check(cuMemFree(da), "free a");
    check(cuMemFree(db), "free b");
    check(cuMemFree(dc), "free c");
    if !ok { std::process::exit(1); }
    }
}
