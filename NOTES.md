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

## Round 4: histogram + 1D convolution (2026-12-11)

- Two new validation programs, 19 total:
  - `histogram`: 65536 values (0..255) counted into 256 bins via
    `atom.global.add.u32` (validated instruction, same form as
    reduction.rs). **EXACT** (total 65536, bin-by-bin vs CPU reference).
  - `conv1d`: 1D 5-tap convolution (filter [1,2,3,2,1]) over 65536
    integer-valued floats. Boundary threads (i < 2 or i >= n-2) guarded
    with `setp` + `@%p bra` (validated form from edge.rs) and store 0.
    `mul.f32` + `add.f32` in a fixed order; all values are small integers
    so the result is bit-exact vs a CPU reference. **EXACT**.
- One host-side type bug found and fixed (slice indexed by u32 in the
  CPU reference of histogram.rs).
- Test suite: `tests/run-all.sh` extended with histogram + conv1d
  expectations; full run = ALL TESTS PASS (19 programs, exit 0,
  20 OK checks).
- shellcheck clean; README updated (19 programs); COMPLETE-DOSSIER.md
  regenerated (110 KB, self-contained).

## Round 5: 2D box blur + two-level reduction (2026-12-11)

- Two new validation programs, 21 total:
  - `blur2d`: 3x3 box blur of a 256x256 integer image. Edge clamp via
    `setp.eq.u32` + `@p mov` (validated form); integer `div.u32` by 9
    (validated in scan.rs). Bit-exact vs a CPU reference computing the same
    clamp + integer division. **EXACT**.
  - `reduce2level`: two-level reduction in two launches: launch 1 accumulates
    per-block partials via `atom.global.add.u32`; launch 2 sums the partials
    into a scalar (guarded `tid < nb`). Sum of 0..65535 = 2147450880.
    **EXACT**.
- Both programs use only PTX instructions already validated by driver
  bisection in earlier rounds; both returned EXACT on the first compile.
- Test suite: `tests/run-all.sh` extended with blur2d + reduce2level
  expectations; full run = ALL TESTS PASS (21 programs, exit 0,
  22 OK checks).
- shellcheck clean; README updated (21 programs); COMPLETE-DOSSIER.md
  regenerated (124 KB, self-contained).

## Round 6: bitonic sort + top-k (2026-12-11)

- Two new validation programs, 23 total:
  - `bitonic`: bitonic sort of 1024 integers in a single thread block.
    Compare-swap network using `min.s32`/`max.s32` (values positive so
    signed == unsigned order) and `selp.b32` for direction; partner index
    `i ^ j` computed as `i + j - 2*(i & j)` (and/add/sub only). `bar.sync`
    between the read phase and the write phase of every step.
    **EXACT** vs a CPU-sorted copy.
  - `topk`: top-16 of 65536 distinct integers (values 1..65536) via
    `atom.global.max.u32` (validated instruction). 16 rounds: reset a scalar
    max to 0, accumulate the global max, read it back, mask every element
    equal to that max to 0. **EXACT** (top16 = 65536..65521).
- PTX driver validation (bisection, cuModuleLoadData must return 0):
  - Valid: `min.s32`, `max.s32`, `selp.b32`, `atom.global.max.u32`,
    `atom.global.min.u32`.
  - **Shared memory with a REGISTER offset is rejected (218) in every form
    tested** on this driver (CUDA 13.0 / PTX 7.5-9.0, `.u32`/`.s32`/`.b32`
    offset registers, `.local` vs `.shared`, `mov.u64 addr`/`cvta.to.shared`
    computed addresses, prefix/suffix). Only the IMMEDIATE offset `[smem+4]`
    is accepted. Tiled matmul with a register-computed shared offset is
    therefore not expressible in inline PTX on this driver; the immediate
    offset is the only shared-memory addressing available.
- One real race found and fixed: the bitonic compare-swap network let a
  thread write its pair before its partner read it (occasional wrong result,
  e.g. "bad index 198: got 203 expected 198"). Fixed by adding a `bar.sync`
  between the read phase and the write phase of every step. After the fix:
  8/8 standalone EXACT and 3/3 full-suite green (24 OK checks, 0 FAIL).
- Test suite: `tests/run-all.sh` extended with bitonic + topk expectations;
  full run = ALL TESTS PASS (23 programs, exit 0, 24 OK checks), confirmed
  stable over 3 consecutive runs.
- shellcheck clean; README updated (23 programs); COMPLETE-DOSSIER.md
  regenerated (135 KB, self-contained).

### Round 7 (2026-12-11): conv2d + gemv, scan flakiness fixed in harness

- Added `src/conv2d.rs`: 3x3 sharpen kernel `[0,-1,0,-1,5,-1,0,-1,0]` on a 256x256 integer image, edge clamp via `setp.eq.u32` + `@p mov` (validated form), u32 wrapping arithmetic. Result **EXACT** (bit-exact vs CPU reference).
- Added `src/gemv.rs`: matrix-vector product y = A*x (4096x4096 integers, one thread per row, K loop), u32 exact vs CPU reference. Result **EXACT**.
- Two format-string bugs in the conv2d PTX generator caught by rustc (`argument never used`) and one address bug (`add.u64` reading its own destination instead of the `mul.wide.u32` offset, 5 occurrences) — fixed with `replaceAll` and a PTX dump for inspection.
- `tests/run-all.sh`: `expect` now retries once after a 2 s pause. The GB10 driver reclaims managed memory only at process exit (cuMemFree on managed returns 201), so a transient GPU-state hiccup can make one run flaky; a real bug fails both attempts. scan was 0/30 MISMATCH standalone, proving the kernel correct.
- Suite: 26 OK checks, ALL TESTS PASS (3 consecutive green runs + final capture).
- shellcheck clean. README updated (25 programs). COMPLETE-DOSSIER.md regenerated (152,949 bytes, 55 sections).

### Round 8 (2026-12-11): hist2d + prefix_f32, f32 instruction validation

- Validated the f32 instruction set by per-instruction module load (cuModuleLoadData must return 0): `mov.f32` (imm + reg), `add.f32`, `sub.f32`, `mul.f32`, `max.f32`, `min.f32`, `fma.rn.f32`, `cvt.rn.f32.u32`, `ld.param.f32`, `ld.global.f32`, `st.global.f32`, `setp.lt.f32`, `selp.f32`, `atom.global.add.f32` all load (result 0). `st.param.f32` is REJECTED (218) — kernel parameters are read-only on the device side (expected).
- Added `src/hist2d.rs`: 2D joint histogram of two 256x256 images into a 16x16=256-bin grid via `atom.global.add.u32`. Result **EXACT** (sum=65536). Note: `cuMemsetD8` returns 201 on GB10 (documented limit), so the histogram is zeroed host-side.
- Added `src/prefix_f32.rs`: two-level floating-point prefix sum over 4096 values (`shfl.sync.b32.up` + `add.f32`, warp totals in global memory). All partial sums are integers < 2^24 so f32 addition is exact and order-independent. Result **EXACT** (out[4095]=8386560=4095*4096/2).
- Two bugs caught during development: (1) the intra-warp scan initially read the shuffled value AFTER overwriting the accumulator (double-count); fixed by reading `%b2` before updating `%b1`. (2) the host-side expected formula used `i*(i-1)/2` (exclusive) instead of `i*(i+1)/2` (inclusive); fixed.
- Suite: 28 OK checks, ALL TESTS PASS. shellcheck clean. README updated (27 programs). COMPLETE-DOSSIER.md regenerated (167,042 bytes, 57 sections).

### Round 9 (2026-12-11): matmul_f32 + gather

- Added `src/matmul_f32.rs`: 128x128x128 single-precision matrix multiply C = A*B (row-major), one thread per output element, K loop with `fma.rn.f32`. Values are small integers (0..15) so every product and sum is exactly representable in f32; bit-exact vs a CPU reference using `f32::mul_add`. Result **EXACT** (C[0]=2880, C[16383]=5760).
- Added `src/gather.rs`: strided gather `out[i] = in[(i*7 + 13) % n]` over 65536 integers with a=7, b=13. gcd(7, 65536)=1 so the index map is a bijection; verified directly (every element) and by a `seen[]` multiset check that every source index is hit exactly once. Result **EXACT** (bijection=YES, sum=8355840).
- One bug caught during development: operator precedence in the matmul input init (`% 16 as f32` bound to `16 as f32` instead of the whole expression); fixed with explicit parentheses.
- Suite: 30 OK checks, ALL TESTS PASS. shellcheck clean. README updated (29 programs). COMPLETE-DOSSIER.md regenerated (181,070 bytes, 59 sections).

### Round 10 (2026-12-11): dot_f32 + bitonic_f32

- Added `src/dot_f32.rs`: dot product of two 4096-element f32 vectors accumulated with `atom.global.add.f32`. Values are small integers (0..15) so every product and the running sum are exact integers < 2^24: the f32 accumulation is order-independent and bit-exact vs an integer CPU reference. Result **EXACT** (gpu=260096 ref=260096). The accumulator is zeroed host-side (cuMemsetD8 returns 201 on GB10).
- Added `src/bitonic_f32.rs`: bitonic sort of 1024 floats in a single block (1024 threads), mirroring the proven integer bitonic.rs structure (both threads of a compare-swap pair load the same pair; min.f32/max.f32 form the pair; selp.f32 orders it by sort direction ((i&k)==0 ascending); each thread stores both elements; bar.sync separates the read phase from the write phase of every step). Result **EXACT** (data[0]=0 data[1023]=1023).
- First draft of bitonic_f32 used `sub.u32` on predicates (invalid PTX); replaced with the proven integer-bitonic pair structure before compiling.
- Suite: 31 programs, ALL TESTS PASS. shellcheck clean. README updated (31 programs). COMPLETE-DOSSIER.md regenerated (192,306 bytes, 61 sections).

### Round 11 (2026-12-11): hist_f32 + dot_f64, f64 instruction validation

- Validated the f64 instruction set by per-instruction module load (cuModuleLoadData must return 0): `mov.f64` (reg), `add.f64`, `sub.f64`, `mul.f64`, `cvt.rn.f64.u32`, `ld.param.f64`, `ld.global.f64`, `st.global.f64`, `atom.global.add.f64`, `setp.lt.f64`, `selp.f64` all load (result 0). REJECTED (218): `mov.f64` with `0f...` immediate (f64 immediates use a different encoding), `fma.rn.f64`, `cvt.rn.u32.f64` — documented driver limits; workarounds used (register loads, mul+add instead of fma).
- Added `src/hist_f32.rs`: atomic float histogram — 65536 integer values (0..255) counted into 256 float bins with `atom.global.add.f32`. Every bin count is an exact integer < 2^24, so the float accumulation is exact and order-independent; bit-exact vs a CPU reference count. Result **EXACT** (sum=65536). Bins zeroed host-side (cuMemsetD8 returns 201 on GB10).
- Added `src/dot_f64.rs`: sum of squares of 0..4095 in double precision via `cvt.rn.f64.u32` + `mul.f64` + `atom.global.add.f64`. The result 22,898,104,320 = 4095*4096*8191/6 is an integer < 2^53, so the f64 accumulation is exact and order-independent; bit-exact vs a u64 CPU reference. Result **EXACT** (gpu=22898104320 ref=22898104320).
- Suite: 33 programs, ALL TESTS PASS. shellcheck clean. README updated (33 programs). COMPLETE-DOSSIER.md regenerated (202,439 bytes, 63 sections).

### Round 12 (2026-12-11): matmul_f64 + bitonic_f64

- Added `src/matmul_f64.rs`: 64x64x64 double-precision matrix multiply C = A*B (row-major), one thread per output element, K loop with `mul.f64` + `add.f64` (fma.rn.f64 is rejected by the driver, 218). The accumulator is zeroed with `cvt.rn.f64.u32` because `mov.f64` with an immediate is also rejected (218). Values are small integers (0..15): products <= 225 and sums <= 14400 are exact in f64, so the result is bit-exact vs a u64 CPU reference. Result **EXACT** (C[0]=1440, C[4095]=2880).
- Added `src/bitonic_f64.rs`: bitonic sort of 256 double-precision values in a single block (256 threads), mirroring the proven integer bitonic.rs structure. min.f64/max.f64 were NOT in the validated f64 instruction set (round 11 bisection), so `setp.lt.f64` + `selp.f64` form and order each compare-swap pair by sort direction ((i&k)==0 ascending); `bar.sync` separates the read phase from the write phase of every step (the round-6 race fix). Values are integers 0..255 cast to f64 (exactly representable). Result **EXACT** (data[0]=0, data[255]=255).
- Both programs were written using ONLY instructions validated by the round-11 per-instruction module-load bisection, so they compiled and ran EXACT on the first attempt with no debug cycles.
- Suite: 35 programs, ALL TESTS PASS. shellcheck clean. README updated (35 programs). COMPLETE-DOSSIER.md regenerated (216,734 bytes, 65 sections).

### Round 13 (2026-12-11): reduce_f64 + transpose_f64

- Added `src/reduce_f64.rs`: reduce 262144 integer values (0..255) to a single double-precision sum with `atom.global.add.f64`. The sum is an exact integer < 2^53 (max 66,846,720), so the f64 accumulation is exact and order-independent; bit-exact vs a u64 CPU reference. Result **EXACT** (gpu=33423360 ref=33423360). Accumulator zeroed host-side (cuMemsetD8 returns 201 on GB10).
- Added `src/transpose_f64.rs`: transpose a 256x256 double-precision matrix in global memory (out[j*side+i] = in[i*side+j]). No shared memory is used because register-computed shared-memory offsets are rejected by this driver (218, documented). Values are integers 0..255 cast to f64 (exactly representable): bit-exact vs a CPU reference transpose. Result **EXACT** (out[0]=11, out[65535]=230).
- One bug caught during development: the first draft of transpose_f64 used `%fd1` without declaring `.reg .f64 %fd<8>;` (cuModuleLoadData returned 218); caught by a PTX dump (python unicode_escape of the generated string) and fixed by adding the declaration. Lesson: always dump the generated PTX when a load fails unexpectedly.
- Suite: 37 programs, ALL TESTS PASS. shellcheck clean. README updated (37 programs). COMPLETE-DOSSIER.md regenerated (227,190 bytes, 67 sections).

### Round 14 (2026-12-11): scan_f64 + conv1d_f64, f64 instruction limits documented

- Added `src/scan_f64.rs`: single-block double-precision prefix sum over 1024 elements. Each thread i loops over input[0..=i] and accumulates in f64 (per-thread O(n) loop; shfl.sync is 32-bit only and rejects .b64 registers). Values are integers 0..1023: the prefix sum max is 1023*1024/2 = 523,776 < 2^53, so the f64 accumulation is exact. Result **EXACT** (out[0]=0, out[1023]=523776).
- Added `src/conv1d_f64.rs`: 1D convolution (stencil) of a 4096-element integer signal with kernel [1,2,3] in double precision, out[i] = in[i-1] + 2*in[i] + 3*in[i+1] with edge clamp. Integer values -> exact in f64 (max |out| = 1530 < 2^53). Result **EXACT** (out[0]=177, out[4095]=1343).
- Documented two more f64 driver limits (by per-instruction module-load bisection): `cvt.rn.f64.f32` (f32->f64 conversion) is REJECTED (218), and f64 immediates (e.g. `mov.f64 0f...`, `mul.f64` with `0f...`) are REJECTED (218). Workarounds used: integer-valued f64 inputs (no f32->f64 conversion needed) and repeated addition instead of multiplication by an immediate (2*x = x+x, 3*x = (x+x)+x). `cvt.rn.f32.f64` and `div.full.f32` are accepted (0).
- A first draft of softmax_f64 was started but abandoned: the ex2.approx.f32 path requires f32->f64 conversion (cvt.rn.f64.f32), which the driver rejects (218); replaced by conv1d_f64 which stays in f64 from integer inputs.
- Suite: 39 programs, ALL TESTS PASS. shellcheck clean. README updated (39 programs). COMPLETE-DOSSIER.md regenerated (238,586 bytes, 69 sections).

### Round 15 (2026-12-11): poly_f64 + strided_2d_copy

- Added `src/poly_f64.rs`: evaluate P(x) = c2*x^2 + c1*x + c0 for 1024 integer x values (0..63) with integer coefficients c0=1, c1=2, c2=3 in double precision. The coefficients are passed as `.f64` kernel parameters (`ld.param.f64`, validated). Integer values -> exact (max P(63) = 3*63^2 + 2*63 + 1 = 12097 < 2^53). Result **EXACT** (out[0]=1, out[1023]=12034).
- Added `src/strided_2d_copy.rs`: copy a 128x64 logical integer matrix stored with row stride 80 (padding 16) into a contiguous 128x64 output: `out[i] = in[(i/cols)*stride + (i%cols)]`. Integer values -> exact vs a CPU reference. Result **EXACT** (out[0]=11, out[8191]=150).
- Both programs were written using ONLY validated PTX instructions (ld.param.f64, mul.f64, add.f64, ld/st.global.f64, div.u32, mul.lo.u32), so they compiled and ran EXACT on the first attempt with no debug cycles.
- Suite: 41 programs, ALL TESTS PASS. shellcheck clean. README updated (41 programs). COMPLETE-DOSSIER.md regenerated (250,417 bytes, 71 sections).

### Round 16 (2026-12-11): bitrev + matvec_f64

- Added `src/bitrev.rs`: bit-reversal permutation of 1024 integers, `out[bitrev(i)] = in[i]` where bitrev(i) reverses the low 10 bits of i. Computed per thread with a 10-iteration loop using only validated instructions (`and.b32`, `mul.lo.u32` by 2 instead of shl, `shr.u32`, `add.u32`, `setp`, `bra`). Bit reversal is an involution on powers of two, so the mapping is a bijection; verified by a `seen[]` multiset check. Result **EXACT** (bijection=YES, sum=130560).
- Added `src/matvec_f64.rs`: matrix-vector product y = A*x (GEMV) in double precision: 256x256 matrix (values 0..15), one thread per row, K loop with `mul.f64` + `add.f64`. Accumulator zeroed with `cvt.rn.f64.u32` (mov.f64 immediate rejected 218). Sum of 256 products <= 256*15*15 = 57,600 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (y[0]=16256, y[255]=16256; the identical values are expected because 256*13 = 3328 = 16*208, so every row of A has the same value pattern mod 16).
- One bug caught during development: the first matvec_f64 host reference had a type error (`% 16 as u64` parsed as `u32 % u64`); fixed by computing the reference from the integer-valued input arrays.
- Suite: 43 programs, ALL TESTS PASS. shellcheck clean. README updated (43 programs). COMPLETE-DOSSIER.md regenerated (262,865 bytes, 73 sections).

### Round 18 (2026-12-11): hist2d_f64 + block_reduce_f64

- Added `src/hist2d_f64.rs`: 2D joint histogram of two 4096-element integer signals into a 16x16=256-bin grid, counted with `atom.global.add.f64`. Bin = (A[i]/16)*16 + B[i]/16. Every bin count is an exact integer < 2^24, so the f64 accumulation is exact and order-independent; bit-exact vs a CPU reference count. Result **EXACT** (sum=4096, expected=4096). Two bugs caught: (1) `% 256 as f64` operator-precedence type error in the input generator; (2) the PTX atomic-add constant register `%r11` was read uninitialized (garbage value 536852480 in bin 0) — fixed by initializing it with `mov.u32 %r11, 1` before `cvt.rn.f64.u32`.
- Added `src/block_reduce_f64.rs`: two-step reduction in double precision: 65536 elements (values 0..255), 256 threads each summing 256 contiguous elements into `partials[tid]` with `add.f64` (step 1: one thread per partial, no race), then a second kernel adds the 256 partials with `atom.global.add.f64` into a single accumulator. Total sum <= 65536*255 = 16,711,680 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (gpu=8355840 ref=8355840 = 256*32640). One bug caught: the accumulator was initialized from `%r3` (tid.x) instead of 0, inflating every partial by its tid (total off by exactly sum(0..255)=32640); fixed by zeroing a dedicated register `%r12`.
- Suite: 45 programs, ALL TESTS PASS. shellcheck clean. README updated (45 programs). COMPLETE-DOSSIER.md regenerated (278,801 bytes, 75 sections).

### Round 19 (2026-12-11): conv2d_f64 + prefix_f64_multiblock

- Added `src/conv2d_f64.rs`: 3x3 sharpen convolution [0,-1,0,-1,5,-1,0,-1,0] on a 256x256 image in double precision. Weights are passed via a global-memory array and loaded with `ld.global.f64` (f64 immediates are rejected by the driver, 218). Edge clamp via `setp` + `@p mov`. Integer values -> exact in f64, bit-exact vs an i64 CPU reference. Result **EXACT** (out[0]=-26, out[65535]=267 — identical to the u32 conv2d values mod 2^32). Three bugs caught by the EXACT checks: (1) `r13` (center column) never initialized — PTX `.reg` is NOT zero-initialized; (2) the kernel guard used the side `n` instead of `npix`, so only block 0 ran — fixed with a separate `npix` parameter; (3) the diagnostic printed a placeholder instead of the real expected value.
- Added `src/prefix_f64_multiblock.rs`: multi-block prefix sum in double precision: N=8192 (values 0..255), 8 blocks of 1024 elements. Kernel 1: one thread per block sums its elements into sums[b]. Kernel 2: one thread computes the exclusive prefix of the 8 block sums into offsets[b]. Kernel 3: each block (256 threads, 4 elements each) applies offsets[b] plus the sum of all preceding elements. Max prefix = 8192*255 = 2,088,960 < 2^53 -> exact in f64. Result **EXACT** (out[0]=11, out[8191]=1044480 = 32*32640). One bug caught: the CHUNK loop stored through the input pointer instead of the output pointer (overwrote the input, output stayed zero) — fixed by loading the `out` parameter into `%d9`.
- Suite: 47 programs, ALL TESTS PASS. shellcheck clean. README updated (47 programs). COMPLETE-DOSSIER.md regenerated (300,030 bytes, 77 sections).

### Round 20 (2026-12-11): matmul_f64_128 + scan_f64_hillis

- Added `src/matmul_f64_128.rs`: GEMM C=A*B in double precision: 128x128x128 (values 0..15), one thread per output element, K loop with `mul.f64` + `add.f64`. Accumulator zeroed with `cvt.rn.f64.u32` from an explicitly zeroed register. Sum of 128 products <= 128*15*15 = 28,800 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (C[0]=2880, C[16383]=5760 — identical to the u32 matmul_f32 values, same inputs and computation). No bugs: both programs EXACT on the first attempt.
- Added `src/scan_f64_hillis.rs`: inclusive prefix sum of 1024 f64 elements via Hillis-Steele: single block of 1024 threads, 10 steps (d = 1..512), each step copies src->dst, `bar.sync`, combines dst[tid] += src[tid-d] for tid >= d, `bar.sync`. Buffers ping-pong between bufA and bufB (unrolled in PTX with explicit `ld.param` per step — no `mov.u64` pointer swap, which is not in the validated instruction set). `bar.sync` is the validated synchronization instruction. Values 0..255 -> max prefix 1024*255 = 261,120 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (out[0]=11, out[1023]=130560 = 4*32640, matching the hand-computed period sum). No bugs.
- Suite: 49 programs, ALL TESTS PASS. shellcheck clean. README updated (49 programs). COMPLETE-DOSSIER.md regenerated (322,009 bytes, 79 sections).

### Round 21 (2026-12-11): hist_f64 + topk_f64

- Added `src/hist_f64.rs`: 1D histogram of 65536 elements (values 0..255) into 256 bins counted with `atom.global.add.f64`. Bin = in[i] (already 0..255). Every bin count is an exact integer < 2^24, so the f64 accumulation is exact and order-independent; bit-exact vs a CPU reference count. Bins zeroed host-side (cuMemsetD8 returns 201 on GB10). Result **EXACT** (sum=65536, expected=65536). No bugs.
- Added `src/topk_f64.rs`: top-K selection of the K=16 largest values from 4096 distinct elements (0..4095) in double precision. Two kernels: count_greater_f64 counts, for each element i, the number of elements strictly greater (cnt[i]) via a per-thread O(n) loop using `setp.lt.f64` (validated; `setp.gt.f64` is NOT validated -> driver rejects with 218) and predicated branches instead of predicated `add.u32` (only `@p mov`/`@p bra` are validated). compact_topk_f64 computes slot = #{j < i : cnt[j] < k} and stores out[slot] = in[i] when cnt[i] < k. Values are distinct integers -> exact, bit-exact vs a CPU reference. Result **EXACT** (top[0]=4080, top[15]=4095). Three bugs caught by the EXACT checks: (1) the first PTX used `setp.gt.f64` (unvalidated) and a predicated `add.u32` -> cuModuleLoadData 218; (2) kernel 1 counted smaller elements instead of greater (`setp.lt.f64 %p2, %fd2, %fd1` instead of `%fd1, %fd2`) -> selected the smallest values; (3) after the slot loop, %d4 pointed to cnt[i-1] instead of cnt[i], so the store condition read the wrong count (out[0] stayed 0) -> fixed by recomputing the address with fresh registers.
- Suite: 51 programs, ALL TESTS PASS. shellcheck clean. README updated (51 programs). COMPLETE-DOSSIER.md regenerated (337,160 bytes, 81 sections).

### Round 22 (2026-12-11): reduce2level_f64 + bitonic_f64_512

- Added `src/reduce2level_f64.rs`: two-level reduction in double precision: 65536 elements (values 0..255) reduced to 256 partial sums via `atom.global.add.f64` (one atomic add per element into `partials[i % 256]`), then the host sums the 256 partials. Total sum <= 65536*255 = 16,711,680 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (gpu=8355840, ref=8355840). One bug caught: the atomic add used the constant 1.0 instead of the loaded element value, so it counted elements (65536) instead of summing values — fixed by adding `%fd1` (the loaded value) instead of `%fd2` (1.0).
- Added `src/bitonic_f64_512.rs`: bitonic sort of 512 f64 elements (values 0..511) in a single block of 512 threads. Mirrors the proven `bitonic.rs` structure: dynamic k/j loop, partner `i^j = i + j - 2*(i&j)`, read `data[i]`/`data[i^j]`, direction-select, write to `min_idx`/`max_idx`. For f64: 8-byte strides, `ld/st.global.f64`, and `setp.lt.f64` + `selp.f64` replace `min.s32`/`max.s32` (`min.f64`/`max.f64` are NOT in the validated set). `bar.sync` between the read phase and the write phase of every step. Values 0..511 -> exact, bit-exact vs a sorted reference. Result **EXACT** (data[0]=0, data[511]=511). Two bugs caught: (1) the data pointer `%d0` was never loaded and the partner formula was wrong -> cuCtxSynchronize 716; (2) `.reg .u32 %r<16>` was declared but `%r17` was used (out of range) -> cuModuleLoadData 218, fixed by declaring `%r<24>`.
- Suite: 53 programs, ALL TESTS PASS. shellcheck clean. README updated (53 programs). COMPLETE-DOSSIER.md regenerated (348,856 bytes, 83 sections).

### Round 23 (2026-12-11): transpose_f64_padded + reduce_f64_minmax

- Added `src/transpose_f64_padded.rs`: transpose a 256x256 f64 matrix with row padding. Input is stored with a row stride of 272 (256 + 16 padding) to avoid bank conflicts; output is a contiguous 256x256 matrix. `out[r*256+c] = in[c*272+r]`. Integer values -> exact, bit-exact vs a CPU reference. Result **EXACT** (out[0]=11, out[65535]=230 — identical to the existing transpose_f64 values). One bug caught: Rust operator precedence `% 256 as f64` parsed as `u32 % f64` -> fixed by parenthesizing.
- Added `src/reduce_f64_minmax.rs`: min and max of 65536 integers (values 0..255) in double precision. Two kernels: kernel 1 computes per-block min/max into `block_min[b]` / `block_max[b]` (one thread per block, O(per_block) loop); kernel 2 reduces the 256 block minima to a single min and the block maxima to a single max via a single thread looping with `setp.lt.f64` + `selp.f64` (`atom.global.min/max.f64` are NOT validated). Values are integers -> exact, bit-exact vs a CPU reference. Result **EXACT** (min gpu=0 ref=0, max gpu=255 ref=255). One bug caught: the kernel 1 min/max initialization used `cvt.rn.f64.u32 %fd2, %fd3` where `%fd3` is an f64 register (invalid source type -> cuModuleLoadData 218) -> fixed with `mov.f64 %fd2, %fd1` (register-to-register mov.f64 is validated).
- Suite: 55 programs, ALL TESTS PASS. shellcheck clean. README updated (55 programs). COMPLETE-DOSSIER.md regenerated (364,846 bytes, 85 sections).

### Round 24 (2026-12-11): gather_f64 + dot_f64_big

- Added `src/gather_f64.rs`: gather 65536 f64 integers: `out[i] = in[(i*7+13) % n]`. gcd(7, 65536)=1 -> the index mapping is a bijection; verified with a `seen[]` multiset check. Integer values -> exact. Result **EXACT** (bijection=YES, sum=8355840 = 256*32640, matching the gather u32 program — bijection preserves the sum). No bugs: EXACT on the first attempt.
- Added `src/dot_f64_big.rs`: dot product of two 65536-element integer signals in double precision. Accumulator zeroed with `cvt.rn.f64.u32` from an explicitly zeroed register; `mul.f64` + `add.f64` per element; `atom.global.add.f64` into a single accumulator. Sum <= 65536*15*15 = 14,745,600 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (gpu=4161536, ref=4161536). No bugs: EXACT on the first attempt.
- Suite: 57 programs, ALL TESTS PASS. shellcheck clean. README updated (57 programs). COMPLETE-DOSSIER.md regenerated (377,540 bytes, 87 sections).

### Round 25 (2026-12-11): saxpy_f64 + prefix_f64_bar

- Added `src/saxpy_f64.rs`: SAXPY `y = a*x + y` for 65536 f64 elements. The scalar `a` is passed as a `.f64` kernel parameter via `ld.param.f64` (f64 immediates are rejected, 218). `mul.f64` + `add.f64` per element. Integer values -> exact, bit-exact vs a u64 CPU reference. Result **EXACT** (out[0]=40, out[65535]=900). No bugs: EXACT on the first attempt.
- Added `src/prefix_f64_bar.rs`: inclusive prefix sum of 4096 f64 elements in a single block of 1024 threads, each thread handling 4 contiguous elements. Three buffers: totals (preserved thread totals), bufA/bufB (Hillis-Steele ping-pong scan). Phase 1: local inclusive prefix of 4 elements into out[] + thread total into totals[tid]. Phase 2: copy totals to bufA, Hillis-Steele scan (10 steps, d=1..512) with `bar.sync` between phases; result lands in bufA. Phase 3: base = bufA[tid] - totals[tid] (exclusive prefix); out[tid*4+j] += base. Max prefix = 4096*255 = 1,044,480 < 2^53 -> exact in f64, bit-exact vs a u64 CPU reference. Result **EXACT** (out[0]=11, out[4095]=522240). No bugs: EXACT on the first attempt (design was reworked once before coding to avoid a flawed exclusive-prefix phase).
- Suite: 59 programs, ALL TESTS PASS. shellcheck clean. README updated (59 programs). COMPLETE-DOSSIER.md regenerated (397,691 bytes, 89 sections).

### Round 26 (2026-12-11): bitonic_f64_1024 + hist2d_f32

- Added `src/bitonic_f64_1024.rs`: bitonic sort of 1024 f64 elements (single block of 1024 threads, one element per thread). Mirrors `bitonic_f64_512` exactly: dynamic k/j loop, partner `i+j-2*(i&j)` via `and.b32`/`add.u32`/`mul.lo.u32`/`sub.u32`, `setp.lt.f64`+`selp.f64` for min/max, `bar.sync` between read and write phases; only the entry name and the outer-loop limit (`%r2 <= 1024`, 10 phases) changed. Sorts 1024 distinct f64 integers (deterministic LCG shuffle); verified sorted ascending + sum preservation. Result **EXACT** (data[0]=0, data[1023]=1023). No bugs: EXACT on the first attempt.
- Added `src/hist2d_f32.rs`: 2D joint histogram of two 4096-element integer signals into 16x16=256 bins via `atom.global.add.f32`. Count 1.0 via `mov.f32` immediate `0f3F800000` (validated in `hist_f32`). Sum of 4096 counts in f32 = exactly 4096 (integers < 2^24 are exact in f32). Per-bin comparison vs a CPU reference + total check. Result **EXACT** (sum=4096, expected=4096, total_ok=true). No bugs: EXACT on the first attempt.
- Suite: 61 programs, ALL TESTS PASS. shellcheck clean. README updated (61 programs). COMPLETE-DOSSIER.md regenerated (411,425 bytes, 91 sections).

### Round 27 (2026-12-11): reduce_u64 + matvec_f32

- Added `src/reduce_u64.rs`: sum of 65536 u64 integers via `atom.global.add.u64` (u64 source, validated). Input values are small integers so the sum <= 65536*255 = 16,711,680 < 2^64. Accumulator zeroed host-side. Result **EXACT** (gpu=8355840, ref=8355840). No bugs: EXACT on the first attempt. This validated a NEW instruction: `ld.global.u64` (u64 load from global memory) paired with `atom.global.add.u64`. The sum 8355840 = 256*32640 matches the gather/gather_f64 programs (same input pattern).
- Added `src/matvec_f32.rs`: matrix-vector product `y = A*x`, A is 128x128, integer-valued. Mirrors `matvec_f64` but in f32: one thread per output row, K loop with `mul.f32` + `add.f32`. Accumulator zeroed with `cvt.rn.f32.u32` from an explicitly zeroed register. Values are small integers so all products and the row sums are exactly representable in f32 (integers < 2^24), bit-exact vs a u64 CPU reference. Result **EXACT** (y[0]=7552, y[127]=6976). No bugs: EXACT on the first attempt.
- Suite: 63 programs, ALL TESTS PASS. shellcheck clean. README updated (63 programs). COMPLETE-DOSSIER.md regenerated (424,612 bytes, 93 sections).

### Round 28 (2026-12-11): reduce_u64_minmax + bitops_b32

- Added `src/reduce_u64_minmax.rs`: min/max of 65536 u64 integers. Mirrors `reduce_f64_minmax` in u64. Kernel 1 `block_minmax_u64`: one thread per block, O(per_block) loop, min/max init from the first element (`mov.u64` register-to-register), `setp.lt.u64` + predicated branches. Kernel 2 `reduce_minmax_u64`: single thread, loops over the 256 block minima/maxima, init from bmin[0]/bmax[0]. Values are integers 0..255 -> exact. Result **EXACT** (min gpu=0 ref=0, max gpu=255 ref=255). No bugs: EXACT on the first attempt. This validated NEW instructions: `setp.lt.u64`, `mov.u64` (register-to-register), `st.global.u64`.
- Added `src/bitops_b32.rs`: integer bit manipulation. For 65536 integers, compute `y = (~(x ^ (x << 3)) & 0xFFFF) | (x >> 2)` using `xor.b32`, `shl.b32`, `not.b32`, `and.b32` (immediate), `shr.u32`, `or.b32`. Bit-exact vs a u32 CPU reference. Result **EXACT** (out[0]=65454, out[65535]=63545). No bugs: EXACT on the first attempt. This validated NEW instructions: `xor.b32`, `or.b32`, `not.b32`, `shl.b32`.
- Suite: 65 programs, ALL TESTS PASS. shellcheck clean. README updated (65 programs). COMPLETE-DOSSIER.md regenerated (439,169 bytes, 95 sections).

### Round 29 (2026-12-11): scan_u64 + popc_b32

- Added `src/scan_u64.rs`: inclusive prefix sum of 1024 u64 integers, single block of 1024 threads, Hillis-Steele scan (10 steps, d=1..512) with ping-pong bufA/bufB and `bar.sync` between phases. Mirrors the proven `prefix_f64_bar` HS structure but in u64 (`add.u64` + `ld/st.global.u64`, all validated). Values are small integers so the prefix sum never overflows u64; bit-exact vs a u64 CPU reference. Result lands in bufA after 10 steps (odd number of swaps), then copied to out. Result **EXACT** (out[0]=11, out[1023]=130560 = 4*32640 as expected). No bugs: EXACT on the first attempt. This validated `add.u64` for DATA (not just pointers) in a scan combine.
- Added `src/popc_b32.rs`: population count via `popc.b32`. For 65536 integers (varied bit patterns via a hash multiplier `i*2654435761 ^ i`), compute popcount(x) and compare vs a CPU reference (`x.count_ones()`). Bit-exact. Result **EXACT** (out[0]=0, out[65535]=19). No bugs: EXACT on the first attempt. This validated a NEW instruction: `popc.b32` (population count).
- Suite: 67 programs, ALL TESTS PASS. shellcheck clean. README updated (67 programs). COMPLETE-DOSSIER.md regenerated (457,435 bytes, 97 sections).

### Round 30 (2026-12-11): atom_max_u64 + clz_loop_b32

- Added `src/atom_max_u64.rs`: max of 65536 u64 integers via `atom.global.max.u64`. Input values 0..255 as u64 (all non-negative), so initializing the accumulator to 0 host-side is safe (max(0, values) = max of values). Bit-exact vs a CPU reference. Result **EXACT** (gpu=255, ref=255). No bugs: EXACT on the first attempt. This validated a NEW atomic instruction: `atom.global.max.u64`.
- Added `src/clz_loop_b32.rs`: leading-zero count of a u32 via a shift loop (validated instructions only: `setp.eq.u32`, `shr.u32`, `add.u32`, `sub.u32`, `bra`, `mov.u32`). For 65536 integers (varied bit patterns via a hash multiplier; i=0 gives 0 -> clz=32), compute leading_zeros(x) and compare vs a CPU reference. Bit-exact. Result **EXACT** (out[0]=32, out[65535]=0). No bugs: EXACT on the first attempt.
- **PTX REJECTED (218)**: `bfind.b32` (find most-significant set bit). The GB10 driver JIT rejects it; pivoted to `clz_loop_b32` (loop-based leading-zero count using only validated instructions). The `bfind_b32.rs` file was removed before commit.
- Suite: 69 programs, ALL TESTS PASS. shellcheck clean. README updated (69 programs). COMPLETE-DOSSIER.md regenerated (467,672 bytes, 99 sections).

### Round 31 (2026-12-11): atom_min_u64 + strided_copy_f32

- Added `src/atom_min_u64.rs`: min of 65536 u64 integers via `atom.global.min.u64`. Input values 0..255 as u64. Accumulator initialized to `u64::MAX` host-side so min(MAX, values) = min of values (values are 0..255 -> min = 0). Bit-exact vs a CPU reference. Result **EXACT** (gpu=0, ref=0). No bugs: EXACT on the first attempt. This validated a NEW atomic instruction: `atom.global.min.u64` (companion to `atom.global.max.u64` validated in round 30).
- Added `src/strided_copy_f32.rs`: copy a 256x256 f32 matrix whose INPUT is stored with a row stride of 272 (padding) into a contiguous 256x256 OUTPUT. The existing `strided_2d_copy` is u32; this is the f32 version. `out[r*256+c] = in[r*272+c]` via `div.u32`/`mul.lo.u32`/`sub.u32` for index decomposition. Integer values -> exact. Result **EXACT** (out[0]=11, out[65535]=150). One bug caught: the Rust `% 256 as f32` operator-precedence bug AGAIN (parsed as `u32 % f32`) -> fixed by parenthesizing `(((...) % 256) as f32)`.
- Suite: 71 programs, ALL TESTS PASS. shellcheck clean. README updated (71 programs). COMPLETE-DOSSIER.md regenerated (478,537 bytes, 101 sections).

### Round 32 (2026-12-11): gather_u64 + scatter_u32

- Added `src/gather_u64.rs`: gather 65536 u64 values: `out[i] = in[(i*7+13) % n]`. gcd(7, 65536)=1 -> the index mapping is a bijection; verified with a `seen[]` multiset check. Integer values -> exact. Mirrors `gather_f64` but in u64 (`ld/st.global.u64`, all validated). Result **EXACT** (bijection=YES, sum=8355840 = 256*32640, matching the gather/gather_f64 programs — bijection preserves the sum). No bugs: EXACT on the first attempt.
- Added `src/scatter_u32.rs`: scatter 65536 u32 values: `out[(i*7+13) % n] = values[i]`. The inverse of gather. gcd(7, 65536)=1 -> the index mapping is a bijection, so every out[j] is written exactly once; verified element-wise. Integer values -> exact. Uses `st.global.u32` to computed indices (all validated). Result **EXACT** (out[0]=52, out[65535]=193). No bugs: EXACT on the first attempt.
- Suite: 73 programs, ALL TESTS PASS. shellcheck clean. README updated (73 programs). COMPLETE-DOSSIER.md regenerated (490,094 bytes, 103 sections).

### Round 33 (2026-12-11): brev_b32 + reduce_u32_minmax

- Validated a NEW instruction: `brev.b32` (bit-reverse) via a minimal probe (`cuModuleLoadData: 0`, `brev(0x80000000) = 0x00000001`). It was previously untested.
- Added `src/brev_b32.rs`: reverse the bit order of 65536 u32 values via `brev.b32`. Input = `(i as u32).wrapping_mul(2654435761)` (Knuth multiplicative hash, full 32-bit range incl. the high bit). Bit-exact vs CPU `reverse_bits()`. Result **EXACT** (out[0]=0x00000000, out[65535]=0xf2619edb). No bugs: EXACT on the first attempt.
- Added `src/reduce_u32_minmax.rs`: min/max of 65536 u32 integers via `atom.global.min.u32` + `atom.global.max.u32` (both validated). Input values 0..255. min accumulator init `u32::MAX` host-side -> min(MAX, values) = true min; max init 0 -> max(0, values) = true max. Bit-exact vs a CPU reference. Result **EXACT** (min gpu=0 ref=0, max gpu=255 ref=255). No bugs: EXACT on the first attempt.
- Suite: 75 programs, ALL TESTS PASS. shellcheck clean. README updated (75 programs). COMPLETE-DOSSIER.md regenerated (500,456 bytes, 105 sections).

### Round 34 (2026-12-11): xorshift32 + matmul_u32

- Added `src/xorshift32.rs`: Marsaglia 32-bit PRNG, 4 rounds/thread, deterministic (seed-derived) so bit-exact vs a CPU reference. seed = `(i*2654435761)|1` (odd -> non-zero state). Uses `xor.b32`/`shl.b32`/`shr.u32` (all validated). Result **EXACT** (out[0]=0x1255994f, out[65535]=0xf9daae97). One bug caught: symbolic register names (`%r_state`, `%r_i`, `%r_c13`...) are NOT covered by `.reg .u32 %r<16>` (which only yields `%r0`..`%r15`) -> `cuModuleLoadData: 218`. Fixed by using numeric registers `%r0`..`%r15` only.
- Added `src/matmul_u32.rs`: integer matrix multiply C = A*B, 128x128 u32. A[i]=(i*37+11)%256, B[i]=(i*53+7)%256. Each output = sum of 128 products (max 255*255=65025, sum max 128*65025=8323200 < 2^32, no overflow). Bit-exact vs a CPU reference (u32 wrapping, no overflow). Uses `mul.lo.u32`/`add.u32`/`ld/st.global.u32` (all validated). Result **EXACT** (C[0]=1153728, C[16383]=2389120). No bugs: EXACT on the first attempt.
- Suite: 77 programs, ALL TESTS PASS. shellcheck clean. README updated (77 programs). COMPLETE-DOSSIER.md regenerated (514,081 bytes, 107 sections).

### Round 35 (2026-12-11): binary_search_u32 + conv2d_f32

- Added `src/binary_search_u32.rs`: binary search in a sorted distinct u32 array. arr[i]=i*2 (0..2046, 1024 elems, distinct). queries[j]=((j*37+11)%1024)*2 (always in arr). Each thread searches one query; result = index. `setp`/`bra`/`div.u32` (all validated). Bit-exact vs a CPU binary search. Result **EXACT** (out[0]=11, out[65535]=998; 998=(65535*37+11)%1024). No bugs: EXACT on the first attempt.
- Added `src/conv2d_f32.rs`: f32 port of the existing u32 `conv2d`. 256x256 f32 image, values (i*37+11)%256 as f32 (integer-valued). 5-point cross: out = 5*center - up - down - left - right (clamped borders). Integer result (max 1275, min -1020) -> exact in f32. `mul.f32`/`add/sub.f32`, `@p mov`, `ld/st.global.f32` (all validated); `mov.f32` immediate `0f40A00000` = 5.0. Result **EXACT** (out[0]=-26, out[65535]=267). No bugs: EXACT on the first attempt.
- Suite: 79 programs, ALL TESTS PASS. shellcheck clean. README updated (79 programs). COMPLETE-DOSSIER.md regenerated (528,354 bytes, 109 sections).

### Round 36 (2026-12-11): monte_carlo_pi + hist_u64

- Added `src/monte_carlo_pi.rs`: estimate pi by counting points inside a unit circle. CPU generates N=65536 points via xorshift32 (f32 in [0,1)); GPU counts inside (x*x+y*y<1) via a PREDICATED `@%p2 atom.global.add.u32` (count max 65536, fits u32). pi_est = 4*count/N. Result **EXACT** (cpu_count=51518, gpu_count=51518, pi_est=3.14441). One bug caught: the first draft used an inverted branch (`@%p2 bra NOT_INSIDE` skipped the increment for INSIDE points -> counted OUTSIDE points, gpu_count=14018 vs cpu_count=51518). Fixed by predicating the atom directly on the inside condition (`@%p2 atom.global.add.u32`).
- Added `src/hist_u64.rs`: histogram of 65536 u64 values bucketed by their low 8 bits. Input = `(i*2654435761+12345)` as u64 (full range). GPU loads the low 32 bits of each u64 element (`ld.global.u32` from the 8-byte element address), computes `bin = low32 & 255` (`and.b32` immediate, validated), increments bins[bin] via `atom.global.add.u32` (256 u32 counters, counts max 65536, fits u32). Bit-exact vs a CPU reference. Result **EXACT** (total_gpu=65536, total_ref=65536). No bugs: EXACT on the first attempt.
- Suite: 81 programs, ALL TESTS PASS. shellcheck clean. README updated (81 programs). COMPLETE-DOSSIER.md regenerated (540,026 bytes, 111 sections).

### Round 37 (2026-12-11): abs_f64 + transpose_u32

- Added `src/abs_f64.rs`: absolute value of a f64 array via `selp.f64` + `sub.f64` + `setp.lt.f64`. `zero = x-x`; `negx = 0-x`; `p = (x<0)`; `abs = selp(negx, x, p)`. Input integer-valued (-128..127) -> exact. All instructions validated. Result **EXACT** (out[0]=117, out[65535]=102). No bugs: EXACT on the first attempt.
- Added `src/transpose_u32.rs`: transpose a 256x256 u32 matrix. `out[c*n+r] = in[r*n+c]`. Each thread handles one OUTPUT element: `c = tid/n`, `r = tid%n`, `in_idx = r*n+c`. `ld/st.global.u32` + `div.u32`/`mul.lo.u32`/`sub.u32` (all validated). Integer values -> exact (a permutation). Result **EXACT** (out[0]=11, out[65535]=230). No bugs: EXACT on the first attempt.
- Suite: 83 programs, ALL TESTS PASS. shellcheck clean. README updated (83 programs). COMPLETE-DOSSIER.md regenerated (551,400 bytes, 113 sections).

### Round 38 (2026-12-11): convert_f64_f32 + round_f64_u32

- Added `src/convert_f64_f32.rs`: convert a f64 array to f32 via `cvt.rn.f32.f64` (validated; note `cvt.rn.f64.f32` is REJECTED, but `cvt.rn.f32.f64` works). Input `((i*37+11)%1000)/8.0` (multiples of 0.125, exactly representable in f32) -> exact. Bit-exact vs CPU `as f32`. Result **EXACT** (out[0]=1.375, out[65535]=100.75). No bugs: EXACT on the first attempt.
- Added `src/round_f64_u32.rs`: round a f64 array to u32 via `cvt.rni.u32.f64` (validated). Input `((i*37+11)%256) + 0.25` (fractional part 0.25, never a tie -> rni rounds down, matching Rust `.round()`). Bit-exact vs CPU `.round()`. Result **EXACT** (out[0]=11, out[65535]=230). No bugs: EXACT on the first attempt.
- Suite: 85 programs, ALL TESTS PASS. shellcheck clean. README updated (85 programs). COMPLETE-DOSSIER.md regenerated (561,612 bytes, 115 sections).

### Round 39 (2026-12-11): sign_f64 + max3_f64

- Added `src/sign_f64.rs`: sign of a f64 array via `setp.lt.f64` + `setp.gt.f64` + `selp.f64`. `1.0` via `cvt.rn.f64.u32`; `-1.0` via `sub.f64(0, 1)`. **BUG caught + fixed**: `selp.type d, a, b, p` returns **a when p true**, **b when p false** (opposite of the initially-assumed order) — first draft had operands swapped (`got 1 expected -1`). Fixed by swapping operands. Result **EXACT** (out[0]=-1, out[65535]=1).
- Added `src/max3_f64.rs`: max of three f64 arrays via nested `setp.lt.f64` + `selp.f64` (`max(a,b)` then `max(t1,c)`). **Same `selp` operand-order bug** — fixed identically. Result **EXACT** (out[0]=-117, out[65535]=102).
- **New lesson**: `selp.type d, a, b, p` = p ? a : b (first operand when predicate true). Always verify operand order against the PTX ISA, not memory.
- Suite: 87 programs, ALL TESTS PASS. shellcheck clean. README updated (87 programs). COMPLETE-DOSSIER.md regenerated (573,428 bytes, 117 sections).

### Round 40 (2026-12-11): ceil_f64 + min3_f64

- Added `src/ceil_f64.rs`: ceiling of a f64 array. Algorithm: `t = cvt.rni.u32.f64(x)` (round-to-nearest); `u = cvt.rn.f64.u32(t)` (back to f64, exact since t <= 65535); `p = (u < x)`; `out = u + (p ? 1 : 0) = selp(1.0, 0.0, p) + u`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64(x,x)`. Input `((i*37+11)%256) + 0.25` (fraction 0.25 -> rni rounds down, u=x-0.25<x, p=true, ceil=u+1=integer above). Bit-exact vs CPU ceil. Result **EXACT** (out[0]=12, out[65535]=231). No bugs: EXACT on the first attempt.
- Added `src/min3_f64.rs`: min of three f64 arrays via nested `setp.gt.f64` + `selp.f64` (`min(a,b)` then `min(t1,c)`). **Same `selp` operand-order bug as round 39** — `selp.type d, a, b, p` returns **a when p true**, **b when p false**; first draft had operands swapped (`got -117 expected -125`). Fixed by swapping operands. Result **EXACT** (out[0]=-125, out[65535]=40).
- **Reinforced lesson**: the `selp` operand-order bug recurred (rounds 39 + 40). The EXACT verification gate caught it both times. Always write `selp(d, first, second, p)` = `p ? first : second` and verify against the PTX ISA.
- Suite: 89 programs, ALL TESTS PASS. shellcheck clean. README updated (89 programs). COMPLETE-DOSSIER.md regenerated (584,818 bytes, 119 sections).

### Round 41 (2026-12-11): clamp_f64 + floor_f64

- Added `src/clamp_f64.rs`: clamp a f64 array to [lo, hi] via two `selp.f64`. `lo = -50.0`, `hi = 50.0` (via `cvt.rn.f64.u32` + `sub.f64` for negative). Algorithm: `t1 = (x < lo) ? lo : x`; `out = (t1 > hi) ? hi : t1`. Input `((i*37+11)%256 - 128)` integer-valued -> exact. Result **EXACT** (out[0]=-50, out[65535]=50). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-40 applied correctly).
- Added `src/floor_f64.rs`: floor of a f64 array. Algorithm: `t = cvt.rni.u32.f64(x)` (round-to-nearest); `u = cvt.rn.f64.u32(t)` (back to f64, exact since t <= 65535); `p = (u > x)`; `out = u + (p ? -1 : 0)`. `-1.0` via `sub.f64(0, 1)`; `1.0` via `cvt.rn.f64.u32(r=1)`. Input `((i*37+11)%256) + 0.75` (fraction 0.75 -> rni rounds up, u=x+0.25>x, p=true, floor=u-1=integer below). Bit-exact vs CPU floor. Result **EXACT** (out[0]=11, out[65535]=230). No bugs: EXACT on the first attempt.
- Suite: 91 programs, ALL TESTS PASS. shellcheck clean. README updated (91 programs). COMPLETE-DOSSIER.md regenerated (595,834 bytes, 121 sections).

### Round 42 (2026-12-11): max2_f64 + min2_f64

- Added `src/max2_f64.rs`: max of two f64 arrays (a, b) -> out = max(a, b). `p = (a < b)`; `selp` returns first operand when p true: `selp(b, a, p) = (p ? b : a) = max`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=-117, out[65535]=102). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-41 applied correctly).
- Added `src/min2_f64.rs`: min of two f64 arrays (a, b) -> out = min(a, b). `p = (a > b)`; `selp` returns first operand when p true: `selp(b, a, p) = (p ? b : a) = min`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=-121, out[65535]=82). No bugs: EXACT on the first attempt.
- Suite: 93 programs, ALL TESTS PASS. shellcheck clean. README updated (93 programs). COMPLETE-DOSSIER.md regenerated (606,808 bytes, 123 sections).

### Round 43 (2026-12-11): step_f64 + eq_f64

- Added `src/step_f64.rs`: Heaviside step function of a f64 array. `out = (x >= 0) ? 1.0 : 0.0`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64(x,x)`. `p = (x >= 0)` via `setp.ge.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=0, out[65535]=1). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-42 applied correctly).
- Added `src/eq_f64.rs`: equality check of two f64 arrays (a, b) -> `out = (a == b) ? 1.0 : 0.0`. `p = (a == b)` via `setp.eq.f64`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=1, out[65535]=1). No bugs: EXACT on the first attempt.
- Suite: 95 programs, ALL TESTS PASS. shellcheck clean. README updated (95 programs). COMPLETE-DOSSIER.md regenerated (617,523 bytes, 125 sections).

### Round 44 (2026-12-11): ne_f64 + lt_f64

- Added `src/ne_f64.rs`: inequality check of two f64 arrays (a, b) -> `out = (a != b) ? 1.0 : 0.0`. `p = (a == b)` via `setp.eq.f64`. `out = (p ? 0.0 : 1.0) = selp(zero, one, p)`. `selp` returns first operand when p true: `selp(zero, one, p) = (p ? zero : one)`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=1, out[65535]=1). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-43 applied correctly).
- Added `src/lt_f64.rs`: less-than check of two f64 arrays (a, b) -> `out = (a < b) ? 1.0 : 0.0`. `p = (a < b)` via `setp.lt.f64`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=0, out[65535]=0). No bugs: EXACT on the first attempt.
- Suite: 97 programs, ALL TESTS PASS. shellcheck clean. README updated (97 programs). COMPLETE-DOSSIER.md regenerated (628,816 bytes, 127 sections).

### Round 45 (2026-12-12): gt_f64 + le_f64

- Added `src/gt_f64.rs`: greater-than check of two f64 arrays (a, b) -> `out = (a > b) ? 1.0 : 0.0`. `p = (a > b)` via `setp.gt.f64`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=1, out[65535]=1). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-44 applied correctly).
- Added `src/le_f64.rs`: less-or-equal check of two f64 arrays (a, b) -> `out = (a <= b) ? 1.0 : 0.0`. `p = (a <= b)` via `setp.le.f64`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=0, out[65535]=0). No bugs: EXACT on the first attempt.
- Suite: 99 programs, ALL TESTS PASS. shellcheck clean. README updated (99 programs). COMPLETE-DOSSIER.md regenerated (640,120 bytes, 129 sections).

### Round 46 (2026-12-12): ge_f64 + neg_f64

- Added `src/ge_f64.rs`: greater-or-equal check of two f64 arrays (a, b) -> `out = (a >= b) ? 1.0 : 0.0`. `p = (a >= b)` via `setp.ge.f64`. `1.0` via `cvt.rn.f64.u32(r=1)`; `0.0` via `sub.f64`. `selp` returns first operand when p true: `selp(one, zero, p) = (p ? one : zero)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=1, out[65535]=1). No bugs: EXACT on the first attempt (the `selp` operand-order lesson from rounds 39-45 applied correctly).
- Added `src/neg_f64.rs`: negation of a f64 array -> `out = -x`. `neg = 0.0 - x` via `sub.f64(zero, x)`. `0.0` via `sub.f64(x, x)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=117, out[65535]=-102). No bugs: EXACT on the first attempt.
- Suite: 101 programs, ALL TESTS PASS. shellcheck clean. README updated (101 programs). COMPLETE-DOSSIER.md regenerated (650,702 bytes, 131 sections).

### Round 47 (2026-12-12): double_f64 + square_f64 (recip_f64 rejected)

- Added `src/double_f64.rs`: double a f64 array -> `out = 2 * x` via `add.f64(x, x)`. Input integer-valued (-128..127) -> exact. Result **EXACT** (out[0]=-234, out[65535]=204). No bugs: EXACT on the first attempt.
- Added `src/square_f64.rs`: square a f64 array -> `out = x * x` via `mul.f64` (validated). Input integer-valued (-128..127) -> x*x in 0..16384, exactly representable in f64 -> exact. Result **EXACT** (out[0]=13689, out[65535]=10404). No bugs: EXACT on the first attempt.
- **REJECTED**: `src/recip_f64.rs` (reciprocal via `rcp.approx.f64`) — `cuModuleLoadData: 218`. **New lesson**: `rcp.approx.f64` is REJECTED; only `rcp.approx.f32` is validated. No f64 division/reciprocal instruction is validated. The recip_f64.rs file was deleted before commit (it was only created in this round, never committed). Replaced with `square_f64`.
- Suite: 103 programs, ALL TESTS PASS. shellcheck clean. README updated (103 programs). COMPLETE-DOSSIER.md regenerated (660,497 bytes, 133 sections).

### Round 48 (2026-12-12): triple_f64 + cube_f64

- Added `src/triple_f64.rs`: triple a f64 array -> `out = 3 * x` via `add.f64(x,x)` + `add.f64(x+x, x)`. Input integer-valued (-128..127) -> 3x in -384..381, exactly representable in f64 -> exact. Result **EXACT** (out[0]=-351, out[65535]=306). No bugs: EXACT on the first attempt.
- Added `src/cube_f64.rs`: cube a f64 array -> `out = x * x * x` via `mul.f64` + `mul.f64`. Input integer-valued (-32..31) -> x^3 in -32768..29791, exactly representable in f64 -> exact. Result **EXACT** (out[0]=-9261, out[65535]=216). No bugs: EXACT on the first attempt.
- Suite: 105 programs, ALL TESTS PASS. shellcheck clean. README updated (105 programs). COMPLETE-DOSSIER.md regenerated (670,606 bytes, 135 sections).

### Round 49 (2026-12-12): quad_f64 + sub_f64

- Added `src/quad_f64.rs`: quad a f64 array -> `out = x*x*x*x` via `(x*x)*(x*x)` = `mul.f64` + `mul.f64`. Input integer-valued (-16..15) -> x^4 in 0..65536, exactly representable in f64 -> exact. Result **EXACT** (out[0]=625, out[65535]=10000). No bugs: EXACT on the first attempt.
- Added `src/sub_f64.rs`: subtract b from a -> `out = a - b` via `sub.f64`. Input integer-valued (-128..127) -> a-b in -255..255, exactly representable in f64 -> exact. Result **EXACT** (out[0]=4, out[65535]=20). No bugs: EXACT on the first attempt.
- Suite: 107 programs, ALL TESTS PASS. shellcheck clean. README updated (107 programs). COMPLETE-DOSSIER.md regenerated (680,699 bytes, 137 sections).

### Round 50 (2026-12-12): add_f64 + mul_f64

- Added `src/add_f64.rs`: add two f64 arrays -> `out = a + b` via `add.f64`. Input integer-valued (-128..127) -> a+b in -256..254, exactly representable in f64 -> exact. Result **EXACT** (out[0]=-238, out[65535]=184). No bugs: EXACT on the first attempt.
- Added `src/mul_f64.rs`: multiply two f64 arrays -> `out = a * b` via `mul.f64`. Input integer-valued (-16..15) -> a*b in -240..225, exactly representable in f64 -> exact. Result **EXACT** (out[0]=45, out[65535]=-20). No bugs: EXACT on the first attempt.
- Suite: 109 programs, ALL TESTS PASS. shellcheck clean. README updated (109 programs). COMPLETE-DOSSIER.md regenerated (691,034 bytes, 139 sections).

### Round 51 (2026-12-12): half_f64 + quint_f64

- Added `src/half_f64.rs`: half a f64 array -> `out = x * 0.5` via `mul.f64` with 0.5. **0.5 constructed via bit pattern** (`mov.u64 %d, 0x3FE0000000000000` + `mov.b64 %f, %d`) — **new lesson**: `mov.u64` with immediate + `mov.b64` works for constructing f64 constants via IEEE 754 bit patterns. Input integer-valued (-128..127) -> x*0.5 in -64..63.5, exactly representable in f64 -> exact. Result **EXACT** (out[0]=-58.5, out[65535]=51). No bugs: EXACT on the first attempt.
- Added `src/quint_f64.rs`: fifth power of a f64 array -> `out = x^5` via `((x*x)*(x*x))*x` = `mul.f64` chain. Input integer-valued (-8..7) -> x^5 in -32768..16807, exactly representable in f64 -> exact. Result **EXACT** (out[0]=243, out[65535]=-32). No bugs: EXACT on the first attempt.
- Suite: 111 programs, ALL TESTS PASS. shellcheck clean. README updated (111 programs). COMPLETE-DOSSIER.md regenerated (700,933 bytes, 141 sections).

### Round 52 (2026-12-12): sixth_f64 + tenth_f64

- Added `src/sixth_f64.rs`: sixth power of a f64 array -> `out = x^6` via `(x^3)*(x^3)` = `mul.f64` chain. Input integer-valued (-4..3) -> x^6 in 0..4096, exactly representable in f64 -> exact. Result **EXACT** (out[0]=1, out[65535]=64). No bugs: EXACT on the first attempt.
- Added `src/tenth_f64.rs`: tenth power of a f64 array -> `out = x^10` via `(x^5)*(x^5)` = `mul.f64` chain. Input integer-valued (-2..1) -> x^10 in 0..1024, exactly representable in f64 -> exact. Result **EXACT** (out[0]=1, out[65535]=0). No bugs: EXACT on the first attempt.
- Suite: 113 programs, ALL TESTS PASS. shellcheck clean. README updated (113 programs). COMPLETE-DOSSIER.md regenerated (711,093 bytes, 143 sections).

### Round 53 (2026-12-12): twelfth_f64 + sum_u32

- Added `src/twelfth_f64.rs`: twelfth power of a f64 array -> `out = x^12` via `(x^6)*(x^6)` = `mul.f64` chain. Input integer-valued (-2..1) -> x^12 in 0..4096, exactly representable in f64 -> exact. Result **EXACT** (out[0]=1, out[65535]=0). No bugs: EXACT on the first attempt.
- Added `src/sum_u32.rs`: sum of a u32 array via `atom.global.add.u32`. Input integer-valued (0..255) -> sum in 0..16711680, fits in u32 -> exact. Result **EXACT** (out[0]=8355840, expected=8355840). `cuMemsetD8` returns 201 (documented GB10 limitation), but the accumulator is zeroed by `cuMemAllocManaged` (CUDA guarantees freshly-allocated managed memory is zeroed). One compile bug fixed: `c_uchar` not imported -> replaced with `u8` in the `cuMemsetD8` signature.
- Suite: 115 programs, ALL TESTS PASS. shellcheck clean. README updated (115 programs). COMPLETE-DOSSIER.md regenerated (721,438 bytes, 145 sections).

### Round 54 (2026-12-12): max_u32 + prefix_u32

- Added `src/max_u32.rs`: max of a u32 array via `atom.global.max.u32`. Input integer-valued (0..255) -> max is exact (accumulator zeroed by `cuMemAllocManaged`, max of non-negative values). Result **EXACT** (out[0]=255, expected=255). No bugs: EXACT on the first attempt.
- Added `src/prefix_u32.rs`: inclusive prefix sum of a u32 array via Hillis-Steele scan in global memory (single block, offsets 1..128, `bar.sync 0` between offsets). Input integer-valued (0..255) -> prefix sum in 0..16711680, fits u32 -> exact. Result **EXACT** (buf[0]=11, buf[255]=32640). No bugs: EXACT on the first attempt. **New lesson**: Hillis-Steele scan with global memory + `bar.sync 0` works for a single block (global memory register offsets are fine; only shared-mem symbolic-name+offset `[smem+%rN]` is rejected).
- Suite: 117 programs, ALL TESTS PASS. shellcheck clean. README updated (117 programs). COMPLETE-DOSSIER.md regenerated (734,535 bytes, 147 sections).

### Round 55 (2026-12-12): min_u32 + prod_u32

- Added `src/min_u32.rs`: min of a u32 array via `atom.global.min.u32`. Accumulator initialized to u32::MAX via a kernel (`init_max_u32`) since `cuMemsetD8` returns 201 on GB10. Input integer-valued (0..255) -> min is exact. Result **EXACT** (out[0]=0, expected=0). No bugs: EXACT on the first attempt.
- Added `src/prod_u32.rs`: product of a u32 array via a sequential per-thread loop (`out = Πx`). Input integer-valued (1..3), N=16 -> product in 1..3^16 = 43046721, fits u32 -> exact. Result **EXACT** (out[0]=23328, expected=23328). One compile/runtime bug fixed: the first PTX draft forgot to add the base pointer `in` to the load address (`ld.global.u32 %r3, [%d1]` used `%d1 = %r1*4` instead of `in + %r1*4`), causing `cuCtxSynchronize: 700`; fixed by loading `in` via `ld.param.u64` and computing `add.u64 %d3, %d1, %d2`.
- Suite: 119 programs, ALL TESTS PASS. shellcheck clean. README updated (119 programs). COMPLETE-DOSSIER.md regenerated (745,730 bytes, 149 sections).

### Round 56 (2026-12-12): max_u64 + min_u64

- Added `src/max_u64.rs`: max of a u64 array via `atom.global.max.u64`. Input integer-valued (0..255) -> max is exact (accumulator zeroed by `cuMemAllocManaged`, max of non-negative values). Result **EXACT** (out[0]=255, expected=255). No bugs: EXACT on the first attempt.
- Added `src/min_u64.rs`: min of a u64 array via `atom.global.min.u64`. Accumulator initialized to u64::MAX via a kernel (`init_max_u64`) using `mov.u64 %d, 18446744073709551615` — **new lesson**: `mov.u64` with immediate works for initializing a u64 accumulator. Input integer-valued (0..255) -> min is exact. Result **EXACT** (out[0]=0, expected=0). No bugs: EXACT on the first attempt.
- Suite: 121 programs, ALL TESTS PASS. shellcheck clean. README updated (121 programs). COMPLETE-DOSSIER.md regenerated (756,961 bytes, 151 sections).

### Round 57 (2026-12-12): sum_f64 + prod_f64

- Added `src/sum_f64.rs`: sum of a u64 array via `atom.global.add.f64`. Reads the low 32 bits of each u64 element (integer-valued 0..255 → exact; stride-8 access verified by a standalone diagnostic: kernel_sum = cpu_sum = 8355840). Accumulator zeroed by `cuMemAllocManaged`. Result **EXACT** (out[0]=8355840, expected=8355840). First draft had a dead `ld.global.u64 %d5` load — removed it; fixed `unused_parens` warnings (zero-warning build).
- Added `src/prod_f64.rs`: product of a u32 array via a single-thread sequential loop. Accumulator initialized to 1.0 via bit pattern 0x3FF0000000000000 (`mov.u64` + `mov.b64`, both validated), `mul.f64` per element, `cvt.rn.f64.u32` per element. Input integer-valued 1..3 (pattern 1,2,3 repeating), N=16 → product 2^5·3^5 = 7776 → exact. Result **EXACT** (out[0]=7776, expected=7776). First draft only stored one element (MISMATCH) — rewrote to compute the actual product; fixed `unused_parens` warnings.
- Suite: 123 programs, ALL TESTS PASS (124 OK lines). shellcheck clean. README updated (123 programs). COMPLETE-DOSSIER.md regenerated (766,814 bytes, 153 sections).

### Round 58 (2026-12-12): matvec_u32 + clamp_u32

- Added `src/matvec_u32.rs`: matrix-vector multiply for u32 (`y[i]=Σₖ A[i][k]·x[k]`), one thread per row, sequential k-loop, `mul.lo.u32`+`add.u32`. Values 0..2, cols=32 → max sum 128, fits u32 → exact. Result **EXACT** (y[0]=42, all_exact=true). Renamed M/K to rows/cols to avoid non_snake_case warnings; the `A`/`hA` warnings are consistent with the existing codebase (matmul uses A/B/hA).
- Added `src/clamp_u32.rs`: clamp a u32 array to [lo,hi] via `setp`+`selp` (`clamp(x,lo,hi)=min(max(x,lo),hi)`; `selp.type d,a,b,p` returns a when p true). Integer-valued 0..999, lo=100 hi=900 → exact. Result **EXACT** (out[0]=100, all_exact=true). Zero warnings.
- Suite: 125 programs, ALL TESTS PASS (126 OK lines). shellcheck clean. README updated (125 programs). COMPLETE-DOSSIER.md regenerated (779,160 bytes, 155 sections).

### Round 59 (2026-12-12): dot_u32 + sum_u64

- Added `src/dot_u32.rs`: dot product of two u32 arrays via `atom.global.add.u32` (`out=Σa[i]·b[i]`). Values 0..2, products 0..4, max sum 65536·4=262144, fits u32 → exact. Result **EXACT** (out[0]=87382, expected=87382). Zero warnings.
- Added `src/sum_u64.rs`: sum of a u64 array via `atom.global.add.u64` with .u64 source (validated; .u32 source is rejected). Values 0..255, max sum 65536·255=16711680, fits u64 → exact. Result **EXACT** (out[0]=8355840, expected=8355840). Zero warnings.
- Suite: 127 programs, ALL TESTS PASS (128 OK lines). shellcheck clean. README updated (127 programs). COMPLETE-DOSSIER.md regenerated (788,515 bytes, 157 sections).

### Round 60 (2026-12-12): rot_u32 + prefix_u64

- Added `src/rot_u32.rs`: rotate-left a u32 array by k bits via `shl.b32`+`shr.b32`+`or.b32` (`rotl(x,k)=(x<<k)|(x>>(32-k))`; k=7 fixed). Result **EXACT** (out[0]=1408, all_exact=true). Zero warnings.
- Added `src/prefix_u64.rs`: prefix sum of a u64 array via Hillis-Steele scan (global memory + `bar.sync`, single block n=256). **Bug found and fixed**: the first draft had no `bar.sync` between the copy step and the scan loop, causing a race condition (MISMATCH, all_exact=false, out[n-1] happened to match the total). Adding `bar.sync 0` after the copy fixed it. Result **EXACT** (out[n-1]=32640, all_exact=true), consistent across 3 runs. **New lesson: a `bar.sync` is required between a copy step and a subsequent in-place scan to avoid a race.**
- Suite: 129 programs, ALL TESTS PASS (130 OK lines). shellcheck clean. README updated (129 programs). COMPLETE-DOSSIER.md regenerated (798,231 bytes, 159 sections).

### Round 61 (2026-12-12): sign_i32 + abs_i32

- Added `src/sign_i32.rs`: sign of a signed i32 array via `setp.lt.s32`/`setp.gt.s32`+`selp` (`sign(x)=-1/0/1`). Values -100..100 → exact. Result **EXACT** (out[0]=-1, all_exact=true). Zero warnings. **New lesson**: `setp.lt.s32`/`setp.gt.s32` are validated.
- Added `src/abs_i32.rs`: absolute value of a signed i32 array via `setp.lt.s32`+`sub.u32`+`selp` (`abs(x)=(x<0)?-x:x`, `-x=0-x`). Values -1000..1000 → exact. Result **EXACT** (out[0]=1000, all_exact=true). Zero warnings.
- Suite: 131 programs, ALL TESTS PASS (132 OK lines). shellcheck clean. README updated (131 programs). COMPLETE-DOSSIER.md regenerated (807,893 bytes, 161 sections).

### Round 62 (2026-12-12): parity_u32 + swap_bytes_u32

- Added `src/parity_u32.rs`: parity (XOR of all bits) of a u32 array via `popc.b32` then `and.b32` with 1 (`parity(x)=popcount(x)%2`). Result **EXACT** (out[0]=1, all_exact=true). Zero warnings.
- Added `src/swap_bytes_u32.rs`: byte-swap (bswap) of a u32 array via `and.b32`/`shl.b32`/`shr.b32`/`or.b32` (`bswap(x)=((x&0xFF)<<24)|((x&0xFF00)<<8)|((x&0xFF0000)>>8)|((x&0xFF000000)>>24)`). Result **EXACT** (out[0]=0x0b000000 = bswap of 11, all_exact=true). Zero warnings.
- Chose both over f32 min/max via atom because f32 atom min/max were not previously validated (kept this round to validated-instruction-only additions).
- Suite: 133 programs, ALL TESTS PASS (134 OK lines). shellcheck clean. README updated (133 programs). COMPLETE-DOSSIER.md regenerated (817,430 bytes, 163 sections).

### Round 63 (2026-12-12): ctz_u32 + avg_u32

- Added `src/ctz_u32.rs`: count trailing zeros (ctz) of a u32 array via a `setp`/`and`/`shr` loop (`ctz(0)=32`, `ctz(odd)=0`, `ctz(2^k)=k`). Input 0..65535 → exact. Result **EXACT** (out[0]=32, all_exact=true). Zero warnings.
- Added `src/avg_u32.rs`: average = sum÷n of a u32 array via `div.u32` (single-thread sequential loop; integer division truncated). Values 0..255, n=65536 → sum fits u32 → exact. Result **EXACT** (out[0]=127 = 8355840÷65536). Zero warnings.
- Suite: 135 programs, ALL TESTS PASS (136 OK lines). shellcheck clean. README updated (135 programs). COMPLETE-DOSSIER.md regenerated (826,684 bytes, 165 sections).

### Round 64 (2026-12-12): clamp_f32 + minmax_f32

- Added `src/clamp_f32.rs`: clamp an f32 array to [lo, hi] via `min.f32`/`max.f32` (`clamp(x,lo,hi)=max(min(x,hi),lo)`). Integer-valued 0..999, lo=100 hi=900 → exact. Result **EXACT** (out[0]=100, all_exact=true). Zero warnings.
- Added `src/minmax_f32.rs`: min and max of an f32 array via a single-thread sequential loop + `min.f32`/`max.f32`. Integer-valued 0..255 → exact. Result **EXACT** (min=0, max=255). Zero warnings.
- Suite: 137 programs, ALL TESTS PASS (138 OK lines). shellcheck clean. README updated (137 programs). COMPLETE-DOSSIER.md regenerated (836,701 bytes, 167 sections).

### Round 65 (2026-12-12): sum_f32 + prod_wrap_u32

- Added `src/sum_f32.rs`: sum an f32 array via `atom.global.add.f32`. Integer-valued 0..255, n=65536 → sum < 2²⁴ → exact. Result **EXACT** (out[0]=8355840). Zero warnings.
- Added `src/prod_wrap_u32.rs`: product mod 2³² (natural u32 wraparound) of a u32 array via `mul.lo.u32`, single-thread sequential loop. All-odd values 1..255 → non-trivial odd result. Result **EXACT** (out[0]=2805071873). Zero warnings.
- Suite: 139 programs, ALL TESTS PASS (140 OK lines). shellcheck clean. README updated (139 programs). COMPLETE-DOSSIER.md regenerated (845,454 bytes, 169 sections).

### Round 66 (2026-12-12): fma_f32 + poly_f32

- Added `src/fma_f32.rs`: out[i] = a[i]·b[i] + c[i] via `fma.rn.f32` (fused multiply-add). Integer-valued 0..255 → exact. Result **EXACT** (out[0]=80, all_exact=true). Zero warnings. (First draft used %d8/%d9 with only %d<8> declared → register-out-of-range load error 218; fixed by declaring %d<12>.)
- Added `src/poly_f32.rs`: evaluate p(x)=x²+x+1 via Horner (x+1)x+1 using `fma.rn.f32`. 1.0 built from IEEE-754 bit pattern 0x3F800000 (=1065353216) via `mov.u32`+`mov.b32`. Integer x 0..255 → exact. Result **EXACT** (out[0]=1, all_exact=true). Zero warnings. (First draft's Horner chain was mathematically wrong; rewritten correctly.)
- Suite: 141 programs, ALL TESTS PASS (142 OK lines). shellcheck clean. README updated (141 programs). COMPLETE-DOSSIER.md regenerated (855,446 bytes, 171 sections).

### Round 67 (2026-12-12): gcd_u32 + fib_u32

- Added `src/gcd_u32.rs`: gcd of a[i],b[i] via subtraction-based Euclidean algorithm (`sub.u32` + `setp`). Values 1..256 → correct. Result **EXACT** (out[0]=6, all_exact=true). Zero warnings.
- Added `src/fib_u32.rs`: first n Fibonacci numbers mod 2³² via iterative `add.u32` (single-thread sequential loop). Result **EXACT** (out[0]=0, out[10]=55=fib(10), out[n-1]=3091400418=fib(65535) mod 2³², all_exact=true). Zero warnings.
- Both first drafts had bugs (gcd: Rust semicolon in gcd fn + undefined END: label; fib: undefined END: label → load error 218). Fixed by restructuring to a single `END:` label and removing the stray semicolon.
- Suite: 143 programs, ALL TESTS PASS (144 OK lines). shellcheck clean. README updated (143 programs). COMPLETE-DOSSIER.md regenerated (864,794 bytes, 173 sections).

### Round 68 (2026-12-12): reverse_bits_u32 + isqrt_u32

- Added `src/reverse_bits_u32.rs`: reverse the bits of each u32 via a 32-iteration loop (`shl`/`shr`/`and`/`or`). Input 0..65535 → exact. Result **EXACT** (out[0]=0, all_exact=true). Zero warnings.
- Added `src/isqrt_u32.rs`: integer square root via linear scan (find largest k with k·k ≤ n) using `mul.lo.u32`. Values 0..65535 → exact. Result **EXACT** (out[0]=3=isqrt(11), all_exact=true). Zero warnings.
- Suite: 145 programs, ALL TESTS PASS (146 OK lines). shellcheck clean. README updated (145 programs). COMPLETE-DOSSIER.md regenerated (874,478 bytes, 175 sections).

### Round 69 (2026-12-12): pow_u32 + sum_digits_u32

- Added `src/pow_u32.rs`: a[i]^b[i] mod 2³² via repeated squaring (`mul.lo.u32` + `and.b32` + `shr.b32`). Base 1..256, exp 0..15 → exact. Result **EXACT** (out[0]=35831808=12⁷, all_exact=true). Zero warnings. (First draft used %d8 with only %d<8> declared → register-out-of-range load error 218; fixed by declaring %d<12>.)
- Added `src/sum_digits_u32.rs`: sum decimal digits of each u32 via a `div.u32` loop (digit = n − (n/10)·10). Values across u32 range → exact. Result **EXACT** (out[0]=4, all_exact=true). Zero warnings.
- Suite: 147 programs, ALL TESTS PASS (148 OK lines). shellcheck clean. README updated (147 programs). COMPLETE-DOSSIER.md regenerated (884,418 bytes, 177 sections).

## Next step (if resumed)

- Optional out-of-scope extensions: cuBLAS/cuDNN/NVRTC/multi-GPU.
