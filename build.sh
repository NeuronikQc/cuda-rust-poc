#!/usr/bin/env bash
# Compile les 7 programmes CUDA-Rust avec rustc seul (aucune autre dépendance).
# Usage : ./build.sh   (nécessite rustc >= 1.75 et libcuda du pilote NVIDIA)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin
for f in src/*.rs; do
  name="$(basename "$f" .rs)"
  echo "rustc -O src/$name.rs -> bin/$name"
  rustc -O -o "bin/$name" "$f"
done
echo "OK : $(ls bin | wc -l) binaires dans bin/"
