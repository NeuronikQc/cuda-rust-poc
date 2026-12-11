# NOTES — cuda-rust-poc (mémoire de projet)

## Objectif initial

Prouver qu'un kernel CUDA peut être écrit **entièrement en Rust** (rustc + PTX
inline + Driver API), sans nvcc ni cargo, et mesurer si les performances Rust
surpassent les performances de référence du système (baseline C++) sur GPU libre.

## Fait (2026-12-10)

- GPU libéré de toute charge ; bench_rust et bench_cuda (baseline C++) mesurés.
- Verdict : Rust surpasse la référence (allocation 3324×, noyau 1 %, overhead 8 %,
  bande passante 1 %, compute-sanitizer 0 erreur).
- Dossier cuda-rust-poc créé : 7 programmes .rs + binaires.

## Ré-vérification (2026-12-11)

- Dépôt GitHub public prepare : relecture des sources, capture complète des sorties
  dans results/verification-complete-2026-12-11.txt.
- Limites GB10 documentées : memcpy H2D/D2H 201, cuMemAlloc 201, cuMemFree managé 201,
  zero-copy 700, bande passante 166 GB/s < spec 273 GB/s.

## Prochaine étape (si reprise)

- Extensions optionnelles hors périmètre : cuBLAS/cuDNN/NVRTC/multi-GPU.
