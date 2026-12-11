// Device information via cuDeviceGetAttribute.
// Attribute constants verified against the local cuda.h (CUDA 13.0,
// /usr/local/cuda-13.0/include/cuda.h): values below are taken from that header.
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
type CUresult = c_int;
type CUdevice = c_int;
# [link(name = "cuda")]
extern "C" {
    fn cuInit(f: c_uint) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    fn cuDeviceGet(dev: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceComputeCapability(major: *mut c_int, minor: *mut c_int, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(c: *mut *mut c_void, dev: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(c: *mut c_void) -> CUresult;
    fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
}

// CUdevice_attribute values (cuda.h, CUDA 13.0):
const ATTR_MAX_THREADS_PER_BLOCK: c_int = 1;
const ATTR_CLOCK_RATE: c_int = 13;               // kHz
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_INTEGRATED: c_int = 18;
const ATTR_CAN_MAP_HOST_MEMORY: c_int = 19;
const ATTR_CONCURRENT_KERNELS: c_int = 31;
const ATTR_MEMORY_CLOCK_RATE: c_int = 36;        // kHz
const ATTR_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;  // bits
const ATTR_MANAGED_MEMORY: c_int = 83;

fn attr(dev: CUdevice, which: c_int) -> c_int {
    unsafe {
        let mut v: c_int = -1;
        let r = cuDeviceGetAttribute(&mut v, which, dev);
        if r != 0 { return -r; }
        v
    }
}

fn main() {
    unsafe {
        cuInit(0);
        let mut n: c_int = 0;
        cuDeviceGetCount(&mut n);
        println!("Device count: {}", n);
        let mut dev: CUdevice = 0;
        cuDeviceGet(&mut dev, 0);
        let mut name = [0u8; 100];
        cuDeviceGetName(name.as_mut_ptr() as *mut c_char, 100, dev);
        let mut maj: c_int = 0;
        let mut min: c_int = 0;
        cuDeviceComputeCapability(&mut maj, &mut min, dev);
        let mut ctx: *mut c_void = ptr::null_mut();
        cuDevicePrimaryCtxRetain(&mut ctx, dev);
        cuCtxSetCurrent(ctx);
        println!("Device: {}", String::from_utf8_lossy(&name).trim_matches('\0').to_string());
        println!("Compute capability: sm_{}.{}", maj, min);
        println!("Multiprocessors: {}", attr(dev, ATTR_MULTIPROCESSOR_COUNT));
        println!("Max threads per block: {}", attr(dev, ATTR_MAX_THREADS_PER_BLOCK));
        println!("Core clock: {} MHz", attr(dev, ATTR_CLOCK_RATE) / 1000);
        println!("Memory clock: {} MHz", attr(dev, ATTR_MEMORY_CLOCK_RATE) / 1000);
        println!("Global memory bus width: {} bits", attr(dev, ATTR_GLOBAL_MEMORY_BUS_WIDTH));
        println!("Integrated: {}", attr(dev, ATTR_INTEGRATED));
        println!("Can map host memory: {}", attr(dev, ATTR_CAN_MAP_HOST_MEMORY));
        println!("Concurrent kernels: {}", attr(dev, ATTR_CONCURRENT_KERNELS));
        println!("Managed memory support: {}", attr(dev, ATTR_MANAGED_MEMORY));
        let mut total: usize = 0;
        let rt = cuDeviceTotalMem_v2(&mut total, dev);
        println!("Total memory: {} bytes ({:.2} GiB) [cuDeviceTotalMem_v2 -> {}]", total, total as f64 / (1024.0 * 1024.0 * 1024.0), rt);
    }
}