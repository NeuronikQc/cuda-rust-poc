# CUDA 100 % Rust — POC without nvcc, without cargo, without CUDA C++

**CUDA kernel written in pure Rust: `rustc` + inline PTX + Driver API (`libcuda`).**

No dependencies beyond the standard toolchain: neither the NVIDIA Compiler
Driver (`nvcc`), nor cargo, nor any third-party crate. The PTX is embedded in
the binary and JIT-compiled by the driver on first launch.

- **License: [CC0 1.0 Universal](LICENSE) — public domain, free for any use**
  (commercial, modification, redistribution, no attribution required).
- **Measurement hardware: NVIDIA GB10 (ASUS Ascent GX10 / DGX Spark), compute
  capability sm_12.1, unified memory, CUDA driver 13.0.**
- **Language: Rust (rustc only, no external crates).**

## Contents

| File | Role | Measured verdict |
|---|---|---|
| [`src/demo.rs`](src/demo.rs) | Full demonstration: GPU diagnostic + `vadd` PTX kernel + exactness check on 1M floats | **YES** (c = a+b exact) |
| [`src/bench.rs`](src/bench.rs) | Bounded benchmark: 10 `vadd` launches (1M floats), steady-state | **YES** exact |
| [`src/managed.rs`](src/managed.rs) | Managed memory (`cuMemAllocManaged`) + kernel, direct CPU read | **YES** exact |
| [`src/verify.rs`](src/verify.rs) | Rigorous verification: JIT, boundaries (c[0], c[1048575]), steady-state | **YES** exact |
| [`src/saxpy.rs`](src/saxpy.rs) | SAXPY `y = a*x + y` on 1M floats, `fma.rn.f32`, CPU reference | **YES** exact |
| [`src/reduction.rs`](src/reduction.rs) | Integer reduction via `atom.global.add.u32`, sum 0..65535 | **OK** exact |
| [`src/matmul.rs`](src/matmul.rs) | Naive matrix multiply C = A*B (256×256), `fma.rn.f32` loop, CPU triple-loop reference | **YES** exact (bit-for-bit) |
| [`src/transpose.rs`](src/transpose.rs) | Matrix transpose 1024×1024, `shr`/`and` index decomposition, CPU reference | **YES** exact |
| [`src/edge.rs`](src/edge.rs) | Bounds-checked `vadd` (`setp.ge` + `@%p1 bra` guard), N=1000 and N=65537, guard region untouched | **YES** exact + guard |
| [`src/sum_squares.rs`](src/sum_squares.rs) | Sum of squares `i*i` via `mul.wide.u32` + `atom.global.add.u64`, n=65536, u128 CPU reference | **OK** exact (93,822,844,764,160) |
| [`src/scan.rs`](src/scan.rs) | Inclusive prefix sum (scan) of 4096 ints: two-level parallel scan, `shfl.sync.b32.up` warp scan + inter-warp offsets, CPU running-sum reference | **EXACT** (last = 16381) |
| [`src/softmax.rs`](src/softmax.rs) | Softmax over 2048 floats, two launches (`ex2.approx.f32` + `atom.global.add.f32` sum, then `div.full.f32`), f64 CPU reference | **OK** (max rel. error 1.6e-6 < 1e-4) |
| [`src/histogram.rs`](src/histogram.rs) | Histogram of 65536 values into 256 bins via `atom.global.add.u32`, CPU reference count | **EXACT** (total 65536) |
| [`src/conv1d.rs`](src/conv1d.rs) | 1D 5-tap convolution `[1,2,3,2,1]` over 65536 floats, boundary guard (`setp`+`@%p bra`), bit-exact vs CPU | **EXACT** |
| [`src/blur2d.rs`](src/blur2d.rs) | 3×3 box blur of a 256×256 integer image (edge clamp via `setp.eq.u32`+`@p mov`, integer `/9`), CPU reference | **EXACT** (bit-exact) |
| [`src/reduce2level.rs`](src/reduce2level.rs) | Two-level reduction (two launches): per-block partials via `atom.global.add.u32`, then scalar sum, sum 0..65535 | **EXACT** (2147450880) |
| [`src/bitonic.rs`](src/bitonic.rs) | Bitonic sort of 1024 integers in one block (`min.s32`/`max.s32`/`selp.b32`, `bar.sync` between read/write phases), CPU-sorted reference | **EXACT** |
| [`src/topk.rs`](src/topk.rs) | Top-16 of 65536 integers via `atom.global.max.u32` (16 find+mask rounds), CPU reference | **EXACT** |
| [`src/conv2d.rs`](src/conv2d.rs) | 3×3 sharpen convolution `[0,-1,0,-1,5,-1,0,-1,0]` of a 256×256 integer image (edge clamp, u32 wrapping), CPU reference | **EXACT** (bit-exact) |
| [`src/gemv.rs`](src/gemv.rs) | Matrix-vector product y = A·x (4096×4096 integers, one thread per row, K loop), u32 exact vs CPU reference | **EXACT** |
| [`src/hist2d.rs`](src/hist2d.rs) | 2D joint histogram of two 256×256 images into a 16×16=256-bin grid (`atom.global.add.u32`), CPU reference | **EXACT** |
| [`src/prefix_f32.rs`](src/prefix_f32.rs) | Two-level floating-point prefix sum over 4096 values (`shfl.sync` + `add.f32`, exact for integers < 2²⁴) | **EXACT** (bit-exact) |
| [`src/matmul_f32.rs`](src/matmul_f32.rs) | 128×128×128 single-precision matrix multiply C=A·B (one thread per output, K loop, `fma.rn.f32`, small integers → bit-exact) | **EXACT** (bit-exact) |
| [`src/gather.rs`](src/gather.rs) | Strided gather `out[i]=in[(i·7+13)%n]` over 65536 integers, gcd(7,65536)=1 → bijection proven by seen[] check | **EXACT** (bijection) |
| [`src/dot_f32.rs`](src/dot_f32.rs) | Dot product of two 4096-element f32 vectors via `atom.global.add.f32` (small integers → order-independent, exact) | **EXACT** |
| [`src/bitonic_f32.rs`](src/bitonic_f32.rs) | Bitonic sort of 1024 floats in one block (`min.f32`/`max.f32`/`selp.f32`, `bar.sync` read/write phases) | **EXACT** |
| [`src/hist_f32.rs`](src/hist_f32.rs) | Atomic float histogram: 65536 values into 256 float bins (`atom.global.add.f32`, exact counts < 2²⁴) | **EXACT** |
| [`src/dot_f64.rs`](src/dot_f64.rs) | Sum of squares 0..4095 in f64 (`cvt.rn.f64.u32` + `mul.f64` + `atom.global.add.f64`, exact integer < 2⁵³) | **EXACT** |
| [`src/matmul_f64.rs`](src/matmul_f64.rs) | 64×64×64 double-precision matrix multiply C=A·B (`mul.f64`+`add.f64` K loop, `cvt.rn.f64.u32` zero-init, small integers → bit-exact) | **EXACT** (bit-exact) |
| [`src/bitonic_f64.rs`](src/bitonic_f64.rs) | Bitonic sort of 256 f64 values in one block (`setp.lt.f64`+`selp.f64`, `bar.sync` read/write phases) | **EXACT** |
| [`src/reduce_f64.rs`](src/reduce_f64.rs) | Reduce 262 144 integers to one f64 sum (`atom.global.add.f64`, exact integer < 2⁵³) | **EXACT** |
| [`src/transpose_f64.rs`](src/transpose_f64.rs) | 256×256 f64 matrix transpose in global memory (no shared memory: register-offset shared rejected 218) | **EXACT** |
| [`src/scan_f64.rs`](src/scan_f64.rs) | Single-block f64 prefix sum over 1024 elements (per-thread O(n) loop, no shfl; exact integer < 2⁵³) | **EXACT** |
| [`src/conv1d_f64.rs`](src/conv1d_f64.rs) | 1D convolution stencil [1,2,3] of a 4096-element signal in f64 (`add.f64`, edge clamp; no f64 immediates — rejected 218) | **EXACT** |
| [`src/poly_f64.rs`](src/poly_f64.rs) | Polynomial evaluation `P(x)=c2·x²+c1·x+c0` in f64 (`ld.param.f64` + `mul.f64`/`add.f64`, integer coefficients → exact) | **EXACT** |
| [`src/strided_2d_copy.rs`](src/strided_2d_copy.rs) | Copy a 128×64 logical matrix with row stride 80 into contiguous output (`div.u32`/`mul.lo.u32`, integer → exact) | **EXACT** |
| [`src/bitrev.rs`](src/bitrev.rs) | Bit-reversal permutation of 1024 integers (`out[bitrev(i)]=in[i]`, 10-iteration loop, `and.b32`/`mul.lo.u32`/`shr.u32`) | **EXACT** (bijection) |
| [`src/matvec_f64.rs`](src/matvec_f64.rs) | Matrix-vector product y=A·x (256×256 f64, `mul.f64`+`add.f64`, `cvt.rn.f64.u32` zero-init, exact < 2⁵³) | **EXACT** |
| [`src/hist2d_f64.rs`](src/hist2d_f64.rs) | 2D joint histogram of two 4096-element integer signals into a 16×16 grid (`atom.global.add.f64`, exact integer counts) | **EXACT** |
| [`src/block_reduce_f64.rs`](src/block_reduce_f64.rs) | Two-step f64 reduction: 256 threads × 256 elements into partials, then `atom.global.add.f64` (exact < 2⁵³) | **EXACT** |
| [`src/conv2d_f64.rs`](src/conv2d_f64.rs) | 3×3 sharpen convolution on a 256×256 f64 image (weights via global-memory array, edge clamp, exact) | **EXACT** |
| [`src/prefix_f64_multiblock.rs`](src/prefix_f64_multiblock.rs) | Multi-block f64 prefix sum (3 kernels: block sums, exclusive offsets, apply; N=8192, exact < 2⁵³) | **EXACT** |
| [`src/matmul_f64_128.rs`](src/matmul_f64_128.rs) | GEMM C=A·B 128×128×128 f64 (one thread per output, `mul.f64`+`add.f64` K loop, exact < 2⁵³) | **EXACT** |
| [`src/scan_f64_hillis.rs`](src/scan_f64_hillis.rs) | Inclusive f64 prefix sum of 1024 elements via Hillis-Steele (10 steps, `bar.sync`, ping-pong buffers, exact < 2⁵³) | **EXACT** |
| [`src/hist_f64.rs`](src/hist_f64.rs) | 1D histogram of 65536 elements into 256 f64 bins (`atom.global.add.f64`, exact integer counts) | **EXACT** |
| [`src/topk_f64.rs`](src/topk_f64.rs) | Top-K=16 selection from 4096 distinct f64 values (count-greater + compact kernels, `setp.lt.f64`, exact) | **EXACT** |
| [`src/reduce2level_f64.rs`](src/reduce2level_f64.rs) | Two-level f64 reduction: 65536 elements → 256 partial sums via `atom.global.add.f64`, host sums partials (exact < 2⁵³) | **EXACT** |
| [`src/bitonic_f64_512.rs`](src/bitonic_f64_512.rs) | Bitonic sort of 512 f64 elements (dynamic k/j loop, `setp.lt.f64`+`selp.f64`, `bar.sync`, exact) | **EXACT** |
| [`src/transpose_f64_padded.rs`](src/transpose_f64_padded.rs) | Transpose 256×256 f64 matrix with row stride 272 padding (bank-conflict avoidance, integer → exact) | **EXACT** |
| [`src/reduce_f64_minmax.rs`](src/reduce_f64_minmax.rs) | Min/max of 65536 f64 integers (per-block min/max + single-thread final reduce, `setp.lt.f64`+`selp.f64`, exact) | **EXACT** |
| [`src/gather_f64.rs`](src/gather_f64.rs) | Gather 65536 f64 integers `out[i]=in[(i·7+13)%n]` (gcd(7,65536)=1 → bijection via `seen[]`, integer → exact) | **EXACT** (bijection) |
| [`src/dot_f64_big.rs`](src/dot_f64_big.rs) | Dot product of two 65536-element integer signals in f64 (`mul.f64`+`add.f64`, `atom.global.add.f64`, exact < 2⁵³) | **EXACT** |
| [`src/saxpy_f64.rs`](src/saxpy_f64.rs) | SAXPY `y = a·x + y` for 65536 f64 elements (scalar `a` as `.f64` kernel parameter via `ld.param.f64`, `mul.f64`+`add.f64`, integer → exact) | **EXACT** |
| [`src/prefix_f64_bar.rs`](src/prefix_f64_bar.rs) | Inclusive prefix sum of 4096 f64 elements, 1 block of 1024 threads × 4 elements (3 buffers: totals + bufA/bufB ping-pong, `bar.sync`, Hillis-Steele 10 steps, exact < 2⁵³) | **EXACT** |
| [`src/bitonic_f64_1024.rs`](src/bitonic_f64_1024.rs) | Bitonic sort of 1024 f64 elements (single block of 1024 threads, mirrors `bitonic_f64_512` with k ≤ 1024, distinct values, sorted + sum verified) | **EXACT** |
| [`src/hist2d_f32.rs`](src/hist2d_f32.rs) | 2D joint histogram of two 4096-element integer signals into 16×16=256 bins via `atom.global.add.f32` (count 1.0 via `mov.f32` immediate, per-bin + sum verified) | **EXACT** |
| [`src/reduce_u64.rs`](src/reduce_u64.rs) | Sum of 65536 u64 integers via `atom.global.add.u64` (`ld.global.u64` + u64 source, exact < 2⁶⁴) | **EXACT** |
| [`src/matvec_f32.rs`](src/matvec_f32.rs) | Matrix-vector product `y = A·x`, A 128×128, integer-valued in f32 (`mul.f32`+`add.f32`, one thread per row, exact < 2²⁴) | **EXACT** |
| [`src/reduce_u64_minmax.rs`](src/reduce_u64_minmax.rs) | Min/max of 65536 u64 integers (per-block min/max + single-thread final reduce, `setp.lt.u64`+`mov.u64`+`st.global.u64`, exact) | **EXACT** |
| [`src/bitops_b32.rs`](src/bitops_b32.rs) | Integer bit manipulation `y = (~(x^(x<<3)) & 0xFFFF) | (x>>2)` via `xor.b32`/`or.b32`/`not.b32`/`shl.b32`/`and.b32`/`shr.u32`, bit-exact | **EXACT** |
| [`src/scan_u64.rs`](src/scan_u64.rs) | Inclusive prefix sum of 1024 u64 integers, Hillis-Steele scan (10 steps, `add.u64`+`ld/st.global.u64`+`bar.sync`, ping-pong bufA/bufB, exact) | **EXACT** |
| [`src/popc_b32.rs`](src/popc_b32.rs) | Population count of 65536 integers via `popc.b32` (varied bit patterns via hash multiplier, bit-exact vs `count_ones()`) | **EXACT** |
| [`src/atom_max_u64.rs`](src/atom_max_u64.rs) | Max of 65536 u64 integers via `atom.global.max.u64` (non-negative values, accumulator init 0 host-side, bit-exact) | **EXACT** |
| [`src/clz_loop_b32.rs`](src/clz_loop_b32.rs) | Leading-zero count of 65536 u32 via a shift loop (`setp.eq.u32`+`shr.u32`+`add.u32`+`sub.u32`, bit-exact vs `leading_zeros()`; pivoted from `bfind.b32` which the driver rejects) | **EXACT** |
| [`src/atom_min_u64.rs`](src/atom_min_u64.rs) | Min of 65536 u64 integers via `atom.global.min.u64` (accumulator init `u64::MAX` host-side, bit-exact) | **EXACT** |
| [`src/strided_copy_f32.rs`](src/strided_copy_f32.rs) | Copy a 256×256 f32 matrix from a row-stride-272 (padded) input into a contiguous output via `div.u32`/`mul.lo.u32`/`sub.u32` (f32 version of the u32 `strided_2d_copy`, integer → exact) | **EXACT** |
| [`src/gather_u64.rs`](src/gather_u64.rs) | Gather 65536 u64 values `out[i]=in[(i·7+13)%n]` (gcd(7,65536)=1 → bijection via `seen[]`, `ld/st.global.u64`, integer → exact) | **EXACT** (bijection) |
| [`src/scatter_u32.rs`](src/scatter_u32.rs) | Scatter 65536 u32 values `out[(i·7+13)%n]=values[i]` (inverse of gather, bijective → every slot written once, `st.global.u32` to computed indices, integer → exact) | **EXACT** |
| [`src/brev_b32.rs`](src/brev_b32.rs) | Reverse the bit order of 65536 u32 via `brev.b32` (validated this round; input = Knuth multiplicative hash over the full 32-bit range, bit-exact vs `reverse_bits()`) | **EXACT** |
| [`src/reduce_u32_minmax.rs`](src/reduce_u32_minmax.rs) | Min/max of 65536 u32 integers via `atom.global.min.u32`+`atom.global.max.u32` (min init `u32::MAX`, max init 0, bit-exact) | **EXACT** |
| [`src/xorshift32.rs`](src/xorshift32.rs) | Marsaglia 32-bit PRNG, 4 rounds/thread, deterministic seed-derived (bit-exact vs CPU; `xor.b32`/`shl.b32`/`shr.u32`) | **EXACT** |
| [`src/matmul_u32.rs`](src/matmul_u32.rs) | Integer matrix multiply C=A·B, 128×128 u32 (max sum 8,323,200 < 2³², no overflow; `mul.lo.u32`/`add.u32`, bit-exact) | **EXACT** |
| [`src/binary_search_u32.rs`](src/binary_search_u32.rs) | Binary search in a sorted distinct u32 array (arr[i]=i·2, queries always present; `setp`/`bra`/`div.u32`, bit-exact vs CPU) | **EXACT** |
| [`src/conv2d_f32.rs`](src/conv2d_f32.rs) | f32 port of the u32 `conv2d`: 5-point cross `5·center−up−down−left−right` on a 256×256 f32 image (integer-valued → exact; `mul/sub.f32`, `@p mov`) | **EXACT** |
| [`src/monte_carlo_pi.rs`](src/monte_carlo_pi.rs) | Estimate π by counting unit-circle points (xorshift32-generated f32 points; **predicated** `@%p2 atom.global.add.u32`; π≈3.14441) | **EXACT** |
| [`src/hist_u64.rs`](src/hist_u64.rs) | Histogram of 65536 u64 values bucketed by low 8 bits (`ld.global.u32` low-half + `and.b32` + `atom.global.add.u32`, bit-exact) | **EXACT** |
| [`src/abs_f64.rs`](src/abs_f64.rs) | Absolute value of a f64 array via `selp.f64`+`sub.f64`+`setp.lt.f64` (`zero=x−x`, `negx=0−x`, `p=(x<0)`; integer-valued → exact) | **EXACT** |
| [`src/transpose_u32.rs`](src/transpose_u32.rs) | Transpose a 256×256 u32 matrix `out[c·n+r]=in[r·n+c]` (one output element/thread via `div.u32`/`mul.lo.u32`/`sub.u32`, permutation → exact) | **EXACT** |
| [`src/convert_f64_f32.rs`](src/convert_f64_f32.rs) | Convert a f64 array to f32 via `cvt.rn.f32.f64` (note: `cvt.rn.f64.f32` is REJECTED, but `cvt.rn.f32.f64` works; input multiples of 0.125 exactly representable → bit-exact) | **EXACT** |
| [`src/round_f64_u32.rs`](src/round_f64_u32.rs) | Round a f64 array to u32 via `cvt.rni.u32.f64` (input fraction 0.25, never a tie → rounds down, matching Rust `.round()`, bit-exact) | **EXACT** |
| [`src/sign_f64.rs`](src/sign_f64.rs) | Sign of a f64 array via `setp.lt.f64`+`setp.gt.f64`+`selp.f64` (`1.0` via `cvt.rn.f64.u32`, `−1.0` via `sub.f64`; `selp` returns first operand when p true → integer-valued → exact) | **EXACT** |
| [`src/max3_f64.rs`](src/max3_f64.rs) | Max of three f64 arrays via nested `setp.lt.f64`+`selp.f64` (`max(a,b)` then `max(t1,c)`; `selp` returns first operand when p true → integer-valued → exact) | **EXACT** |
| [`src/ceil_f64.rs`](src/ceil_f64.rs) | Ceiling of a f64 array via `cvt.rni.u32.f64`+`cvt.rn.f64.u32`+`setp.lt.f64`+`selp.f64`+`add.f64` (`u=rni(x)`, `p=(u<x)`, `out=u+(p?1:0)`; fraction 0.25 → exact) | **EXACT** |
| [`src/min3_f64.rs`](src/min3_f64.rs) | Min of three f64 arrays via nested `setp.gt.f64`+`selp.f64` (`min(a,b)` then `min(t1,c)`; `selp` returns first operand when p true → integer-valued → exact) | **EXACT** |
| [`src/clamp_f64.rs`](src/clamp_f64.rs) | Clamp a f64 array to [lo, hi] via two `selp.f64` (`t1=(x<lo)?lo:x`; `out=(t1>hi)?hi:t1`; `lo=−50`/`hi=50` via `cvt.rn.f64.u32`+`sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/floor_f64.rs`](src/floor_f64.rs) | Floor of a f64 array via `cvt.rni.u32.f64`+`cvt.rn.f64.u32`+`setp.gt.f64`+`selp.f64`+`sub.f64` (`u=rni(x)`, `p=(u>x)`, `out=u+(p?−1:0)`; fraction 0.75 → exact) | **EXACT** |
| [`src/max2_f64.rs`](src/max2_f64.rs) | Max of two f64 arrays via `setp.lt.f64`+`selp.f64` (`p=(a<b)`; `selp(b,a,p)=(p?b:a)=max`; `selp` returns first operand when p true → integer-valued → exact) | **EXACT** |
| [`src/min2_f64.rs`](src/min2_f64.rs) | Min of two f64 arrays via `setp.gt.f64`+`selp.f64` (`p=(a>b)`; `selp(b,a,p)=(p?b:a)=min`; `selp` returns first operand when p true → integer-valued → exact) | **EXACT** |
| [`src/step_f64.rs`](src/step_f64.rs) | Heaviside step function of a f64 array via `setp.ge.f64`+`selp.f64` (`out=(x≥0)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/eq_f64.rs`](src/eq_f64.rs) | Equality check of two f64 arrays via `setp.eq.f64`+`selp.f64` (`out=(a==b)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/ne_f64.rs`](src/ne_f64.rs) | Inequality check of two f64 arrays via `setp.eq.f64`+`sub.f64` (`out=(a!=b)?1:0`; `p=(a==b)`, `selp(zero,one,p)=(p?zero:one)`; integer-valued → exact) | **EXACT** |
| [`src/lt_f64.rs`](src/lt_f64.rs) | Less-than check of two f64 arrays via `setp.lt.f64`+`selp.f64` (`out=(a<b)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/gt_f64.rs`](src/gt_f64.rs) | Greater-than check of two f64 arrays via `setp.gt.f64`+`selp.f64` (`out=(a>b)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/le_f64.rs`](src/le_f64.rs) | Less-or-equal check of two f64 arrays via `setp.le.f64`+`selp.f64` (`out=(a≤b)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/ge_f64.rs`](src/ge_f64.rs) | Greater-or-equal check of two f64 arrays via `setp.ge.f64`+`selp.f64` (`out=(a≥b)?1:0`; `1.0` via `cvt.rn.f64.u32`, `0.0` via `sub.f64`; integer-valued → exact) | **EXACT** |
| [`src/neg_f64.rs`](src/neg_f64.rs) | Negation of a f64 array via `sub.f64` (`neg=0−x`, `0.0` via `sub.f64(x,x)`; integer-valued → exact) | **EXACT** |
| [`src/double_f64.rs`](src/double_f64.rs) | Double a f64 array via `add.f64(x,x)` (`out=2x`; integer-valued → exact) | **EXACT** |
| [`src/square_f64.rs`](src/square_f64.rs) | Square a f64 array via `mul.f64(x,x)` (`out=x²`; integer-valued −128..127 → x² in 0..16384 exactly representable → exact) | **EXACT** |
| [`src/triple_f64.rs`](src/triple_f64.rs) | Triple a f64 array via `add.f64(x,x)`+`add.f64(x+x,x)` (`out=3x`; integer-valued −128..127 → 3x in −384..381 exactly representable → exact) | **EXACT** |
| [`src/cube_f64.rs`](src/cube_f64.rs) | Cube a f64 array via `mul.f64`+`mul.f64` (`out=x³`; integer-valued −32..31 → x³ in −32768..29791 exactly representable → exact) | **EXACT** |
| [`src/quad_f64.rs`](src/quad_f64.rs) | Quad a f64 array via `(x*x)*(x*x)` (`out=x⁴`; integer-valued −16..15 → x⁴ in 0..65536 exactly representable → exact) | **EXACT** |
| [`src/sub_f64.rs`](src/sub_f64.rs) | Subtract b from a via `sub.f64` (`out=a−b`; integer-valued −128..127 → a−b in −255..255 exactly representable → exact) | **EXACT** |
| [`src/add_f64.rs`](src/add_f64.rs) | Add two f64 arrays via `add.f64` (`out=a+b`; integer-valued −128..127 → a+b in −256..254 exactly representable → exact) | **EXACT** |
| [`src/mul_f64.rs`](src/mul_f64.rs) | Multiply two f64 arrays via `mul.f64` (`out=a×b`; integer-valued −16..15 → a×b in −240..225 exactly representable → exact) | **EXACT** |
| [`src/half_f64.rs`](src/half_f64.rs) | Half a f64 array via `mul.f64` with 0.5 (0.5 via bit pattern `mov.u64`+`mov.b64`; integer-valued −128..127 → x·0.5 exactly representable → exact) | **EXACT** |
| [`src/quint_f64.rs`](src/quint_f64.rs) | Fifth power of a f64 array via `((x*x)*(x*x))*x` (`out=x⁵`; integer-valued −8..7 → x⁵ in −32768..16807 exactly representable → exact) | **EXACT** |
| [`src/sixth_f64.rs`](src/sixth_f64.rs) | Sixth power of a f64 array via `(x³)*(x³)` (`out=x⁶`; integer-valued −4..3 → x⁶ in 0..4096 exactly representable → exact) | **EXACT** |
| [`src/tenth_f64.rs`](src/tenth_f64.rs) | Tenth power of a f64 array via `(x⁵)*(x⁵)` (`out=x¹⁰`; integer-valued −2..1 → x¹⁰ in 0..1024 exactly representable → exact) | **EXACT** |
| [`src/twelfth_f64.rs`](src/twelfth_f64.rs) | Twelfth power of a f64 array via `(x⁶)*(x⁶)` (`out=x¹²`; integer-valued −2..1 → x¹² in 0..4096 exactly representable → exact) | **EXACT** |
| [`src/sum_u32.rs`](src/sum_u32.rs) | Sum of a u32 array via `atom.global.add.u32` (`out=Σx`; integer-valued 0..255 → sum fits u32 → exact; `cuMemsetD8`→201 on GB10, accumulator zeroed by `cuMemAllocManaged`) | **EXACT** |
| [`src/max_u32.rs`](src/max_u32.rs) | Max of a u32 array via `atom.global.max.u32` (`out=max(x)`; integer-valued 0..255 → exact; accumulator zeroed by `cuMemAllocManaged`) | **EXACT** |
| [`src/prefix_u32.rs`](src/prefix_u32.rs) | Inclusive prefix sum of a u32 array via Hillis-Steele scan in global memory (single block, offsets 1..128, `bar.sync 0`; integer-valued 0..255 → prefix sum fits u32 → exact) | **EXACT** |
| [`src/min_u32.rs`](src/min_u32.rs) | Min of a u32 array via `atom.global.min.u32` (`out=min(x)`; accumulator initialized to u32::MAX via a kernel since `cuMemsetD8`→201 on GB10; integer-valued 0..255 → exact) | **EXACT** |
| [`src/prod_u32.rs`](src/prod_u32.rs) | Product of a u32 array via a sequential per-thread loop (`out=Πx`; integer-valued 1..3, N=16 → product in 1..3¹⁶ = 43046721 fits u32 → exact) | **EXACT** |
| [`src/max_u64.rs`](src/max_u64.rs) | Max of a u64 array via `atom.global.max.u64` (`out=max(x)`; integer-valued 0..255 → exact; accumulator zeroed by `cuMemAllocManaged`) | **EXACT** |
| [`src/min_u64.rs`](src/min_u64.rs) | Min of a u64 array via `atom.global.min.u64` (`out=min(x)`; accumulator initialized to u64::MAX via a kernel since `cuMemsetD8`→201 on GB10; integer-valued 0..255 → exact) | **EXACT** |
| [`src/sum_f64.rs`](src/sum_f64.rs) | Sum of a u64 array via `atom.global.add.f64` (`out=Σx`; reads low 32 bits of each u64 element — integer-valued 0..255 → exact; accumulator zeroed by `cuMemAllocManaged`) | **EXACT** |
| [`src/prod_f64.rs`](src/prod_f64.rs) | Product of a u32 array via a single-thread sequential loop (`out=Πx`; accumulator init 1.0 via bit pattern 0x3FF0000000000000, `mul.f64`; integer-valued 1..3 → exact) | **EXACT** |
| [`src/matvec_u32.rs`](src/matvec_u32.rs) | Matrix-vector multiply for u32 (`y[i]=Σₖ A[i][k]·x[k]`; one thread per row, sequential k-loop, `mul.lo.u32`+`add.u32`; values 0..2, cols=32 → max sum 128 fits u32 → exact) | **EXACT** |
| [`src/clamp_u32.rs`](src/clamp_u32.rs) | Clamp a u32 array to [lo,hi] via `setp`+`selp` (`clamp(x,lo,hi)=min(max(x,lo),hi)`; `selp.type d,a,b,p` returns a when p true; integer-valued 0..999, lo=100 hi=900 → exact) | **EXACT** |
| [`src/dot_u32.rs`](src/dot_u32.rs) | Dot product of two u32 arrays via `atom.global.add.u32` (`out=Σa[i]·b[i]`; values 0..2, products 0..4, max sum 65536·4=262144 fits u32 → exact) | **EXACT** |
| [`src/sum_u64.rs`](src/sum_u64.rs) | Sum of a u64 array via `atom.global.add.u64` with .u64 source (validated; values 0..255, max sum 65536·255=16711680 fits u64 → exact; accumulator zeroed by `cuMemAllocManaged`) | **EXACT** |
| [`src/rot_u32.rs`](src/rot_u32.rs) | Rotate-left a u32 array by k bits via `shl.b32`+`shr.b32`+`or.b32` (`rotl(x,k)=(x<<k)｜(x>>(32-k))`; k=7 fixed; bit-exact) | **EXACT** |
| [`src/prefix_u64.rs`](src/prefix_u64.rs) | Prefix sum of a u64 array via Hillis-Steele scan (global memory + `bar.sync`, single block n=256; **`bar.sync` required between the copy step and the scan to avoid a race**); values 0..255 → exact | **EXACT** |
| [`src/sign_i32.rs`](src/sign_i32.rs) | Sign of a signed i32 array via `setp.lt.s32`/`setp.gt.s32`+`selp` (`sign(x)=-1/0/1`; values -100..100 → exact) | **EXACT** |
| [`src/abs_i32.rs`](src/abs_i32.rs) | Absolute value of a signed i32 array via `setp.lt.s32`+`sub.u32`+`selp` (`abs(x)=(x<0)?-x:x`, `-x=0-x`; values -1000..1000 → exact) | **EXACT** |
| [`src/parity_u32.rs`](src/parity_u32.rs) | Parity (XOR of all bits) of a u32 array via `popc.b32` then `and.b32` with 1 (`parity(x)=popcount(x)%2`) | **EXACT** |
| [`src/swap_bytes_u32.rs`](src/swap_bytes_u32.rs) | Byte-swap (bswap) of a u32 array via `and.b32`/`shl.b32`/`shr.b32`/`or.b32` (`bswap(x)=((x&0xFF)<<24)｜((x&0xFF00)<<8)｜((x&0xFF0000)>>8)｜((x&0xFF000000)>>24)`) | **EXACT** |
| [`src/ctz_u32.rs`](src/ctz_u32.rs) | Count trailing zeros (ctz) of a u32 array via a `setp`/`and`/`shr` loop (`ctz(0)=32`, `ctz(odd)=0`, `ctz(2^k)=k`; input 0..65535 → exact) | **EXACT** |
| [`src/avg_u32.rs`](src/avg_u32.rs) | Average = sum÷n of a u32 array via `div.u32` (single-thread sequential loop; integer division truncated; values 0..255, n=65536 → sum fits u32 → exact) | **EXACT** |
| [`src/clamp_f32.rs`](src/clamp_f32.rs) | Clamp an f32 array to [lo, hi] via `min.f32`/`max.f32` (`clamp(x,lo,hi)=max(min(x,hi),lo)`; integer-valued 0..999, lo=100 hi=900 → exact) | **EXACT** |
| [`src/minmax_f32.rs`](src/minmax_f32.rs) | Min and max of an f32 array via a single-thread sequential loop + `min.f32`/`max.f32` (integer-valued 0..255 → exact) | **EXACT** |
| [`src/sum_f32.rs`](src/sum_f32.rs) | Sum an f32 array via `atom.global.add.f32` (integer-valued 0..255, n=65536 → sum < 2²⁴ → exact) | **EXACT** |
| [`src/prod_wrap_u32.rs`](src/prod_wrap_u32.rs) | Product mod 2³² (natural u32 wraparound) of a u32 array via `mul.lo.u32`, single-thread sequential loop (all-odd values 1..255 → non-trivial odd result) | **EXACT** |
| [`src/fma_f32.rs`](src/fma_f32.rs) | out[i] = a[i]·b[i] + c[i] via `fma.rn.f32` (fused multiply-add; integer-valued 0..255 → exact) | **EXACT** |
| [`src/poly_f32.rs`](src/poly_f32.rs) | Evaluate p(x)=x²+x+1 via Horner (x+1)x+1 using `fma.rn.f32` (1.0 built from IEEE-754 bit pattern 0x3F800000; integer x 0..255 → exact) | **EXACT** |
| [`src/gcd_u32.rs`](src/gcd_u32.rs) | gcd of a[i],b[i] via subtraction-based Euclidean algorithm (`sub.u32` + `setp`; values 1..256 → correct) | **EXACT** |
| [`src/fib_u32.rs`](src/fib_u32.rs) | First n Fibonacci numbers mod 2³² via iterative `add.u32` (single-thread sequential loop; out[10]=55=fib(10) → exact) | **EXACT** |
| [`src/reverse_bits_u32.rs`](src/reverse_bits_u32.rs) | Reverse the bits of each u32 via a 32-iteration loop (`shl`/`shr`/`and`/`or`; input 0..65535 → exact) | **EXACT** |
| [`src/isqrt_u32.rs`](src/isqrt_u32.rs) | Integer square root via linear scan (find largest k with k·k ≤ n) using `mul.lo.u32` (values 0..65535 → exact) | **EXACT** |
| [`src/pow_u32.rs`](src/pow_u32.rs) | a[i]·b[i]... a[i]^b[i] mod 2³² via repeated squaring (`mul.lo.u32` + `and.b32` + `shr.b32`; base 1..256, exp 0..15 → exact) | **EXACT** |
| [`src/sum_digits_u32.rs`](src/sum_digits_u32.rs) | Sum decimal digits of each u32 via a `div.u32` loop (digit = n − (n/10)·10; values across u32 range → exact) | **EXACT** |
| [`src/bandwidth.rs`](src/bandwidth.rs) | Bandwidth probe: 64 MB copy kernel, effective throughput estimate | measured (honest estimate) |
| [`src/device_info.rs`](src/device_info.rs) | Device attributes via `cuDeviceGetAttribute` (constants verified against local cuda.h) | informational |
| [`src/memtest.rs`](src/memtest.rs) | Memory API test: `cuMemAlloc`, `cuMemAllocManaged`, memcpy, `cuMemHostAlloc` | GB10 diagnostic (see limits) |
| [`src/zerocopy.rs`](src/zerocopy.rs) | Zero-copy attempt (`cuMemHostAlloc` + host pointers in kernel) | documented FAILURE (code 700) on GB10 |
| [`src/diag.rs`](src/diag.rs) | Low-level CUDA context diagnostic | GB10 diagnostic |

## Reference results (2026-12-10, free GPU, full measurements)

**Rust vs C++ baseline** on the same GPU (details:
[`results/benchmark-history-2026-12-10.md`](results/benchmark-history-2026-12-10.md)):

| Metric | Rust | C++ (baseline) | Verdict |
|---|---|---|---|
| Managed allocation | 0.06 ms | 199.45 ms | **Rust 3324× faster** |
| Kernel time (vadd 1M) | 1.2087 ms | 1.2203 ms | **Rust 1 % faster** |
| Launch overhead | 2.07 µs | 2.25 µs | **Rust 8 % faster** |
| Bandwidth | 166.6 GB/s | 165.0 GB/s | **Rust 1 % faster** |
| compute-sanitizer | 0 errors | — | **Validated, no errors** |

## Re-verification (2026-12-11, this repository)

Every program was recompiled and re-executed on the reference machine; the full
output is in [`results/verification-2026-12-11.txt`](results/verification-2026-12-11.txt).
Run `tests/run-all.sh` to reproduce.

The French-language build output of 2026-12-11 is archived in
[`results/archive-verification-2026-12-11-french-build.txt`](results/archive-verification-2026-12-11-french-build.txt)
(historical record, kept verbatim).

## CI

[`/.github/workflows/ci.yml`](.github/workflows/ci.yml) compile-checks every
program with `rustc --emit=metadata` (no libcuda needed on GitHub runners) and
lints the shell scripts. Runtime tests require a CUDA GPU and run on the
reference machine only.

## Known limits (honest — GB10 platform, not Rust defects)

1. **Unified memory GB10**: `cuMemcpyHtoD`/`cuMemcpyDtoH` and `cuMemAlloc`
   (separate device memory) return code 201 — GB10 has no separate device
   space. The valid path is `cuMemAllocManaged` + direct CPU read/write.
2. **`cuMemFree` on managed memory**: code 201 on GB10 (the `demo` panics at
   that point AFTER confirming the exact result; the driver frees at process
   exit).
3. **Zero-copy (`cuMemHostAlloc`)**: `cuLaunchKernel` succeeds but
   `cuCtxSynchronize` returns 700 — host zero-copy is not supported on this
   platform.
4. **Measured bandwidth 166 GB/s < 273 GB/s specification**: hardware limit of
   the GB10 unified memory, reproducibly measured, not a defect of the Rust
   path.
5. The `demo` stops on the `cuMemFree` assert (limit 2); `managed`, `verify`,
   `bench`, `saxpy`, `reduction` and `matmul` are validation programs
   without that assert.

## Build

```bash
./build.sh          # compiles the 147 programs with rustc -O (no other dependency)
./tests/run-all.sh  # recompile + run everything + check expected results
```

Each program runs directly: `./bin/managed`, `./bin/verify`, etc.
Requirements: rustc (tested with 1.100.1), NVIDIA driver (`libcuda.so.1`), CUDA GPU.

## Technical notes

- PTX `.version 8.0`, `.target sm_75` (up-compatible to sm_12.1 via driver JIT).
- Driver API linkage: `#[link(name = "cuda")]` + `extern "C"` — signatures
  `cuInit`, `cuDeviceGetCount`, `cuModuleLoadData`, `cuLaunchKernel`, etc.
- The driver JIT-compiles the embedded PTX on first `cuLaunchKernel`
  (measured: ~0.1–3 ms cold, then steady-state).
- Device attribute constants in `device_info.rs` are taken from the local
  `cuda.h` (CUDA 13.0), not from memory.

## License

CC0 1.0 Universal — see [LICENSE](LICENSE). Public domain: commercial use,
modification and redistribution free, **no attribution required**.
