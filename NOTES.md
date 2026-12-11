# NOTES — cuda-rust-poc (project memory)

## Original objective

Prove that a CUDA kernel can be written **entirely in Rust** (rustc + inline
PTX + Driver API), without nvcc nor cargo, and measure whether Rust performance
surpasses the reference system performance (C++ baseline) on a free GPU.

## Done (2026-12-10)

- GPU freed from all load; bench_rust and bench_cuda (C++ baseline) measured.
- Verdict: Rust surpasses the reference (allocation 3324×, kernel 1 %, launch
  overhead 8 %, bandwidth 1 %, compute-sanitizer 0 errors).
- cuda-rust-poc folder created: 7 programs .rs + binaries.

## English repository + growth (2026-12-11)

- Repository fully translated to English (sources, README, notes, results,
  test suite).
- 5 new programs added: saxpy (fma.rn.f32), reduction (atom.global.add.u32),
  matmul 256×256 (bit-for-bit vs CPU), bandwidth probe (64 MB copy),
  device_info (cuDeviceGetAttribute, constants verified against local cuda.h).
- CI: GitHub Actions compile-check (rustc --emit=metadata, no libcuda on
  runners) + shellcheck.
- GB10 limits documented honestly (memcpy 201, cuMemFree managed 201,
  zero-copy 700, bandwidth 166 GB/s < spec 273 GB/s).

## Next step (if resumed)

- Optional out-of-scope extensions: cuBLAS/cuDNN/NVRTC/multi-GPU.
