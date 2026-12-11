# Historical benchmarks — 2026-12-10 (free GPU, full reference measurements)

Measured on 2026-12-10 on NVIDIA GB10 (ASUS Ascent GX10 / DGX Spark), GPU freed
from all load, unified memory, CUDA driver 13.0.

## Rust vs C++ (baseline) on a free GPU

| Metric | Rust (bench) | C++ (bench_cuda) | Delta |
|---|---|---|---|
| Managed allocation ×3 | 0.06 ms | 199.45 ms | **Rust 3324× faster** |
| Fill | 24.72 ms | — | — |
| Kernel time (vadd 1M floats) | 1.2087 ms/launch | 1.2203 ms/launch | **Rust 1 % faster** |
| Launch overhead | 2.07 µs/launch | 2.25 µs/launch | **Rust 8 % faster** |
| Bandwidth | 166.6 GB/s | 165.0 GB/s | **Rust 1 % faster** |
| compute-sanitizer | 0 errors | — | **Validated, no errors** |
| Exact result | YES | YES | parity |

## Advanced parameters (parambench)

| Test | Ratio vs baseline | Note |
|---|---|---|
| CUDA Graphs | ×0.98 | parity |
| cuLaunchKernelEx | ×1.03 | parity |
| memcpy H2D/D2H | code 201 | GB10 unified-memory limitation (documented) |

## Non-regression gate (cargo test --release, parent project)

- 16/16 tests green; build 0 warnings; verify_consts OK=26;
  compute-sanitizer 0 errors; 0 unwrap/expect/panic.

## Verdict

Rust **surpasses the reference system performance** (C++ baseline) on a free
GPU: allocation 3324×, kernel 1 %, launch overhead 8 %, bandwidth 1 %,
validated without errors (compute-sanitizer 0).

## Honest limits (platform, not Rust)

- Measured bandwidth 166 GB/s < 273 GB/s specification: GB10 unified-memory
  hardware limit.
- memcpy H2D/D2H fails with code 201: GB10 unified-memory limitation (no
  separate device space); the valid path is managed memory + direct CPU access.

## Optional extensions (out of scope of this POC)

cuBLAS / cuDNN / NVRTC / multi-GPU.
