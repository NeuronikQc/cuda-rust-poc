#!/usr/bin/env bash
# Compile all CUDA-Rust programs with rustc alone (no other dependency).
# Usage: ./build.sh   (requires rustc and the NVIDIA driver libcuda)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin
for f in src/*.rs; do
  name="$(basename "$f" .rs)"
  echo "rustc -O src/$name.rs -> bin/$name"
  rustc -O -o "bin/$name" "$f"
done
echo "OK: $(ls bin | wc -l) binaries in bin/"
