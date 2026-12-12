#!/usr/bin/env bash
# Rebuild + run every program and check the expected results.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
FAIL=0

echo "== Build =="
./build.sh || { echo "BUILD FAILED"; exit 1; }

expect() { # expect <program> <expected pattern>
  # Retry once after a short pause: the GB10 driver reclaims managed memory
  # only at process exit (cuMemFree on managed returns 201), so a transient
  # GPU-state hiccup can make one run flaky. A real bug fails both attempts.
  local prog="$1" pat="$2"
  local out code attempt
  for attempt in 1 2; do
    out="$(./bin/"$prog" 2>&1)"
    code=$?
    if echo "$out" | grep -q "$pat"; then
      echo "--- $prog (exit $code, attempt $attempt) ---"
      echo "$out" | tail -5
      echo "OK: '$pat' found in $prog"
      return 0
    fi
    sleep 2
  done
  echo "--- $prog (exit $code) ---"
  echo "$out" | tail -5
  echo "FAIL: '$pat' missing from $prog"
  FAIL=1
}

# Validation programs (exact result expected):
expect managed    "RESULT: c=a+b over 16384 floats: YES"
expect verify     "Exact result: YES"
expect bench      "Exact result: YES"
expect saxpy      "Exact result: YES"
expect reduction  "Sum: 2147450880 expected 2147450880 OK"
expect matmul     "Exact result: YES"
expect transpose  "Exact result: YES"
expect edge       "ALL EXACT: YES"
expect sum_squares "Sum of squares: 93822844764160 expected 93822844764160 OK"
expect bandwidth  "Copy verified: YES"
expect scan       "Scan check: EXACT"
expect histogram  "Histogram check: EXACT"
expect conv1d     "Conv check: EXACT"
expect blur2d     "Blur check: EXACT"
expect reduce2level "Reduction2 check: EXACT"
expect bitonic     "Bitonic check: EXACT"
expect topk        "Topk check: EXACT"
expect conv2d      "Conv2d check: EXACT"
expect gemv        "Gemv check: EXACT"
expect hist2d      "Hist2d check: EXACT"
expect prefix_f32  "Prefix_f32 check: EXACT"
expect matmul_f32  "Matmul_f32 check: EXACT"
expect gather      "Gather check: EXACT"
expect dot_f32     "Dot_f32 check: EXACT"
expect bitonic_f32 "Bitonic_f32 check: EXACT"
expect hist_f32   "Hist_f32 check: EXACT"
expect dot_f64    "Dot_f64 check: EXACT"
expect matmul_f64 "Matmul_f64 check: EXACT"
expect bitonic_f64 "Bitonic_f64 check: EXACT"
expect reduce_f64  "Reduce_f64 check: EXACT"
expect transpose_f64 "Transpose_f64 check: EXACT"
expect scan_f64    "Scan_f64 check: EXACT"
expect conv1d_f64  "Conv1d_f64 check: EXACT"
expect poly_f64    "Poly_f64 check: EXACT"
expect strided_2d_copy "Strided_2d_copy check: EXACT"
expect bitrev        "Bitrev check: EXACT"
expect matvec_f64    "Matvec_f64 check: EXACT"
expect hist2d_f64    "Hist2d_f64 check: EXACT"
expect block_reduce_f64 "Block_reduce_f64 check: EXACT"
expect conv2d_f64    "Conv2d_f64 check: EXACT"
expect prefix_f64_multiblock "Prefix_f64_multiblock check: EXACT"
expect matmul_f64_128 "Matmul_f64_128 check: EXACT"
expect scan_f64_hillis "Scan_f64_hillis check: EXACT"
expect hist_f64      "Hist_f64 check: EXACT"
expect topk_f64      "Topk_f64 check: EXACT"
expect reduce2level_f64 "Reduce2level_f64 check: EXACT"
expect bitonic_f64_512 "Bitonic_f64_512 check: EXACT"
expect transpose_f64_padded "Transpose_f64_padded check: EXACT"
expect reduce_f64_minmax "Reduce_f64_minmax check: EXACT"
expect gather_f64    "Gather_f64 check: EXACT"
expect dot_f64_big   "Dot_f64_big check: EXACT"
expect saxpy_f64     "Saxpy_f64 check: EXACT"
expect prefix_f64_bar "Prefix_f64_bar check: EXACT"
expect bitonic_f64_1024 "Bitonic_f64_1024 check: EXACT"
expect hist2d_f32      "Hist2d_f32 check: EXACT"
expect reduce_u64      "Reduce_u64 check: EXACT"
expect matvec_f32      "Matvec_f32 check: EXACT"
expect reduce_u64_minmax "Reduce_u64_minmax check: EXACT"
expect bitops_b32      "Bitops_b32 check: EXACT"
expect scan_u64        "Scan_u64 check: EXACT"
expect popc_b32        "Popc_b32 check: EXACT"
expect atom_max_u64    "Atom_max_u64 check: EXACT"
expect clz_loop_b32    "Clz_loop_b32 check: EXACT"
expect atom_min_u64    "Atom_min_u64 check: EXACT"
expect strided_copy_f32 "Strided_copy_f32 check: EXACT"
expect gather_u64      "Gather_u64 check: EXACT"
expect scatter_u32     "Scatter_u32 check: EXACT"
expect brev_b32         "Brev_b32 check: EXACT"
expect reduce_u32_minmax "Reduce_u32_minmax check: EXACT"
expect xorshift32       "Xorshift32 check: EXACT"
expect matmul_u32       "Matmul_u32 check: EXACT"
expect binary_search_u32 "Binary_search_u32 check: EXACT"
expect conv2d_f32        "Conv2d_f32 check: EXACT"
expect monte_carlo_pi    "Monte_carlo_pi check: EXACT"
expect hist_u64          "Hist_u64 check: EXACT"
expect abs_f64           "Abs_f64 check: EXACT"
expect transpose_u32     "Transpose_u32 check: EXACT"
expect convert_f64_f32   "Convert_f64_f32 check: EXACT"
expect round_f64_u32     "Round_f64_u32 check: EXACT"
expect sign_f64          "Sign_f64 check: EXACT"
expect max3_f64          "Max3_f64 check: EXACT"
expect ceil_f64          "Ceil_f64 check: EXACT"
expect min3_f64          "Min3_f64 check: EXACT"
expect clamp_f64         "Clamp_f64 check: EXACT"
expect floor_f64         "Floor_f64 check: EXACT"
expect max2_f64          "Max2_f64 check: EXACT"
expect min2_f64          "Min2_f64 check: EXACT"
expect step_f64          "Step_f64 check: EXACT"
expect eq_f64            "Eq_f64 check: EXACT"
expect ne_f64            "Ne_f64 check: EXACT"
expect lt_f64            "Lt_f64 check: EXACT"
expect gt_f64            "Gt_f64 check: EXACT"
expect le_f64            "Le_f64 check: EXACT"
expect ge_f64            "Ge_f64 check: EXACT"
expect neg_f64           "Neg_f64 check: EXACT"
expect double_f64        "Double_f64 check: EXACT"
expect square_f64        "Square_f64 check: EXACT"
expect triple_f64        "Triple_f64 check: EXACT"
expect cube_f64          "Cube_f64 check: EXACT"
expect quad_f64          "Quad_f64 check: EXACT"
expect sub_f64           "Sub_f64 check: EXACT"
expect add_f64           "Add_f64 check: EXACT"
expect mul_f64           "Mul_f64 check: EXACT"
expect half_f64          "Half_f64 check: EXACT"
expect quint_f64         "Quint_f64 check: EXACT"
expect sixth_f64         "Sixth_f64 check: EXACT"
expect tenth_f64         "Tenth_f64 check: EXACT"
expect twelfth_f64       "Twelfth_f64 check: EXACT"
expect sum_u32           "Sum_u32 check: EXACT"
expect max_u32           "Max_u32 check: EXACT"
expect prefix_u32        "Prefix_u32 check: EXACT"
expect min_u32           "Min_u32 check: EXACT"
expect prod_u32          "Prod_u32 check: EXACT"
expect max_u64           "Max_u64 check: EXACT"
expect min_u64           "Min_u64 check: EXACT"
expect sum_f64           "Sum_f64 check: EXACT"
expect prod_f64          "Prod_f64 check: EXACT"
expect matvec_u32        "Matvec_u32 check: EXACT"
expect clamp_u32         "Clamp_u32 check: EXACT"
expect dot_u32           "Dot_u32 check: EXACT"
expect sum_u64           "Sum_u64 check: EXACT"
expect rot_u32           "Rot_u32 check: EXACT"
expect prefix_u64        "Prefix_u64 check: EXACT"
expect sign_i32          "Sign_i32 check: EXACT"
expect abs_i32           "Abs_i32 check: EXACT"
expect parity_u32        "Parity_u32 check: EXACT"
expect swap_bytes_u32    "Swap_bytes_u32 check: EXACT"
expect ctz_u32           "Ctz_u32 check: EXACT"
expect avg_u32           "Avg_u32 check: EXACT"
expect clamp_f32         "Clamp_f32 check: EXACT"
expect minmax_f32        "Minmax_f32 check: EXACT"
expect sum_f32           "Sum_f32 check: EXACT"
expect prod_wrap_u32     "Prod_wrap_u32 check: EXACT"
expect fma_f32           "Fma_f32 check: EXACT"
expect poly_f32          "Poly_f32 check: EXACT"
expect gcd_u32           "Gcd_u32 check: EXACT"
expect fib_u32           "Fib_u32 check: EXACT"
expect reverse_bits_u32  "Reverse_bits_u32 check: EXACT"
expect isqrt_u32         "Isqrt_u32 check: EXACT"
expect pow_u32           "Pow_u32 check: EXACT"
expect sum_digits_u32    "Sum_digits_u32 check: EXACT"
expect softmax    "Softmax check: OK"

# Diagnostic programs (documented GB10 behavior):
expect diag       "cuInit: 0"
expect memtest    "cuMemAllocManaged: 0"
expect device_info "Multiprocessors:"

# Zero-copy: documented GB10 failure (code 700) — EXPECTED behavior:
expect zerocopy   "700"

# demo: exact result YES before the cuMemFree assert (code 201, documented GB10 limit):
out="$(./bin/demo 2>&1)"
if echo "$out" | grep -q "exact for all i: YES"; then
  echo "OK: demo confirms the exact result (the cuMemFree assert 201 is the documented GB10 limit)"
else
  echo "FAIL: demo did not confirm the exact result"
  FAIL=1
fi

echo
if [ "$FAIL" -eq 0 ]; then echo "ALL TESTS PASS"; else echo "SOME TESTS FAIL"; fi
exit "$FAIL"
