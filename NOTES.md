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

## Round 3: parallel scan + softmax (2026-12-11)

- Two new validation programs, 17 total:
  - `scan`: inclusive prefix sum of 4096 integers. Two-level parallel scan:
    intra-warp scan via `shfl.sync.b32.up` (5 operands, width 32, mask
    0xffffffff — form validated against the driver by bisection on the
    result), inter-warp offsets via `warp_totals` + `bar.sync`.
    **EXACT** (last value 16381 = sum of inputs).
  - `softmax`: softmax over 2048 floats in two launches (no inter-block
    barrier): `ex2.approx.f32` + `atom.global.add.f32` for the sum, then
    `div.full.f32` per element. **OK** (max relative error 1.6e-6 <
    1e-4 tolerance, f64 CPU reference).
- PTX driver validation (bisection, cuModuleLoadData must return 0):
  - Valid: `shfl.sync.b32.up d, a, offset, 32, 0xffffffff` (5 operands;
    width must be a power of two — 31 rejected or semantically wrong),
    `atom.global.add.f32` (f32 register source), `ex2.approx.f32`,
    `div.full.f32`, `bar.sync 0`, `mul.wide.u32`.
  - Rejected (218): `atom.global.add.u64` with a .u32 source; `cvt.u64.u32`
    chains; `shfl` with width 31; `shfl.sync.b32.up` with only 4 operands;
    any instruction referencing a register outside the declared `.reg` range.
- Two real bugs found and fixed (kept documented for reproducibility):
  1. scan: the lane guard used `tid.x` (block-wide index) instead of
     `tid.x & 31` (lane index), so warps >= 1 added their own value on the
     out-of-range shfl.
  2. softmax: the host passed the wrong parameter arrays (n received a
     pointer) and the div kernel read `sum[i]` instead of the scalar
     `sum[0]`.
- Test suite: `tests/run-all.sh` extended with scan + softmax expectations;
  full run = ALL TESTS PASS (17 programs, exit 0).
- shellcheck clean; README updated (17 programs); COMPLETE-DOSSIER.md
  regenerated (98 KB, self-contained).

## Next step (if resumed)

- Optional out-of-scope extensions: cuBLAS/cuDNN/NVRTC/multi-GPU.
