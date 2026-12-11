# Benchmarks historiques — 2026-12-10 (GPU libre, références complètes)

Mesures effectuées le 2026-12-10 sur NVIDIA GB10 (ASUS Ascent GX10 / DGX Spark),
GPU libéré de toute charge (vLLM stoppé), mémoire unifiée, pilote CUDA 13.0.

## Comparaison Rust vs C++ (baseline) sur GPU libre

| Métrique | Rust (bench) | C++ (bench_cuda) | Écart |
|---|---|---|---|
| Allocation managée ×3 | 0,06 ms | 199,45 ms | **Rust 3324× plus rapide** |
| Remplissage | 24,72 ms | — | — |
| Temps noyau (vadd 1M floats) | 1,2087 ms/launch | 1,2203 ms/launch | **Rust 1 % plus rapide** |
| Overhead lancement | 2,07 µs/launch | 2,25 µs/launch | **Rust 8 % plus rapide** |
| Bande passante | 166,6 GB/s | 165,0 GB/s | **Rust 1 % plus rapide** |
| compute-sanitizer | 0 erreur | — | **Validé sans erreur** |
| Résultat exact | OUI | OUI | Parité |

## Paramètres avancés (parambench)

| Test | Rapport vs baseline | Note |
|---|---|---|
| CUDA Graphs | ×0,98 | Parité |
| cuLaunchKernelEx | ×1,03 | Parité |
| memcpy H2D/D2H | code 201 | Limitation GB10 mémoire unifiée (documentée) |

## Gate de non-régression (cargo test --release, projet parent)

- 16/16 tests verts ; build 0 warning ; verify_consts OK=26 ;
  compute-sanitizer 0 erreur ; 0 unwrap/expect/panic.

## Verdict

Rust **surpasse les performances de référence du système** (baseline C++) sur GPU
libre : allocation 3324×, temps noyau 1 %, overhead lancement 8 %, bande passante
1 %, validé sans erreur (compute-sanitizer 0).

## Limites honnêtes (plateforme, pas Rust)

- Bande passante 166 GB/s < spec 273 GB/s : limite hardware GB10 mémoire unifiée.
- memcpy H2D/D2H échec 201 : limitation GB10 mémoire unifiée (pas d'espace device
  séparé) ; le chemin valide est la mémoire managée + accès direct CPU.

## Extensions optionnelles (hors périmètre de ce POC)

cuBLAS / cuDNN / NVRTC / multi-GPU.
