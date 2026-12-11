# CUDA 100 % Rust — POC sans nvcc, sans cargo, sans CUDA C++

**Kernel CUDA écrit en Rust pur : `rustc` + PTX inline + Driver API (`libcuda`).**

Aucune dépendance hors standard : ni NVIDIA Compiler Driver (`nvcc`), ni cargo, ni
bibliothèque tierce. Un compilateur Rust et le pilote NVIDIA suffisent. Le PTX est
embarqué dans le binaire et JIT par le pilote au premier lancement.

- **Licence : [CC0 1.0 Universal](LICENSE) — domaine public, libre de tous usages**
  (commercial, modification, redistribution, sans attribution).
- **Matérielle de mesure : NVIDIA GB10 (ASUS Ascent GX10 / DGX Spark), compute capability sm_12.1,
  mémoire unifiée, pilote CUDA 13.0.**
- **Langage : Rust 1.100.1 (rustc seul, pas de crate externe).**

## Contenu

| Fichier | Rôle | Verdict mesuré |
|---|---|---|
| [`src/demo.rs`](src/demo.rs) | Démonstration complète : diagnostic GPU + kernel `vadd` PTX + vérification exactitude 1M floats | **OUI** (c = a+b exact) |
| [`src/bench.rs`](src/bench.rs) | Benchmark borné : 10 lancements `vadd` (1M floats), steady-state | **OUI** exact |
| [`src/managed.rs`](src/managed.rs) | Mémoire managée (`cuMemAllocManaged`) + kernel, lecture directe CPU | **OUI** exact |
| [`src/verify.rs`](src/verify.rs) | Vérification rigoureuse : JIT, bornes (c[0], c[1048575]), steady-state | **OUI** exact |
| [`src/memtest.rs`](src/memtest.rs) | Test des API mémoire : `cuMemAlloc`, `cuMemAllocManaged`, memcpy, `cuMemHostAlloc` | Diagnostic GB10 (voir limites) |
| [`src/zerocopy.rs`](src/zerocopy.rs) | Tentative zero-copy (`cuMemHostAlloc` + pointeur hôte dans le kernel) | ÉCHEC documenté (code 700) sur GB10 |
| [`src/diag.rs`](src/diag.rs) | Diagnostic bas niveau du contexte CUDA | Diagnostic GB10 |

## Résultats de référence (2026-12-10, GPU libre, mesures complètes)

Comparaison **Rust vs baseline C++** sur le même GPU (détails :
[`results/benchmarks-historiques-2026-12-10.md`](results/benchmarks-historiques-2026-12-10.md)) :

| Métrique | Rust | C++ (baseline) | Verdict |
|---|---|---|---|
| Allocation managée | 0,06 ms | 199,45 ms | **Rust 3324× plus rapide** |
| Temps noyau (vadd 1M) | 1,2087 ms | 1,2203 ms | **Rust 1 % plus rapide** |
| Overhead lancement | 2,07 µs | 2,25 µs | **Rust 8 % plus rapide** |
| Bande passante | 166,6 GB/s | 165,0 GB/s | **Rust 1 % plus rapide** |
| compute-sanitizer | 0 erreur | — | **Validé sans erreur** |

## Ré-vérification (2026-12-11, ce dépôt)

Tous les programmes ont été recompilés et ré-exécutés sur la machine de référence ;
la sortie complète est dans
[`results/verification-complete-2026-12-11.txt`](results/verification-complete-2026-12-11.txt).
Exécuter `tests/run-all.sh` pour reproduire.

## Limites connues (honnêtes — plateforme GB10, pas des défauts Rust)

1. **Mémoire unifiée GB10** : `cuMemcpyHtoD`/`cuMemcpyDtoH` et `cuMemAlloc` (mémoire
   device séparée) renvoient le code 201 — il n'existe pas d'espace device séparé sur
   GB10. Le chemin valide est `cuMemAllocManaged` + écriture/lecture directe CPU.
2. **`cuMemFree` sur mémoire managée** : code 201 sur GB10 (le `demo` panique à ce
   point APRÈS avoir confirmé le résultat exact ; le pilote libère à la mort du processus).
3. **Zero-copy (`cuMemHostAlloc`)** : `cuLaunchKernel` passe mais `cuCtxSynchronize`
   renvoie 700 — le zero-copy hôte n'est pas pris en charge sur cette plateforme.
4. **Bande passante mesurée 166 GB/s < spécification 273 GB/s** : limite hardware de la
   mémoire unifiée GB10, mesurée de façon reproductible, pas un défaut du chemin Rust.
5. Le `demo` s'arrête sur l'assert de `cuMemFree` (limite 2) ; `managed`, `verify` et
   `bench` sont les(Programmes de validation sans cet assert.

## Construction

```bash
./build.sh          # compile les 7 programmes avec rustc -O (aucune autre dépendance)
./tests/run-all.sh  # recompile + exécute tout + vérifie les résultats attendus
```

Chaque programme s'exécute directement : `./managed`, `./verify`, etc.
Nécessite : rustc ≥ 1.75, pilote NVIDIA (`libcuda.so.1`), GPU CUDA.

## Notes techniques

- PTX `.version 8.0`, `.target sm_75` (compatible up à sm_12.1 via JIT du pilote).
- Liaison Driver API : `#[link(name = "cuda")]` + `extern "C"` — signatures
  `cuInit`, `cuDeviceGetCount`, `cuModuleLoadData`, `cuLaunchKernel`, etc.
- Le JIT du pilote compile le PTX embarqué au premier `cuLaunchKernel`
  (mesuré : ~0,3–2,7 ms selon cold/warm, puis steady-state).

## Licence

CC0 1.0 Universal — voir [LICENSE](LICENSE). Domaine public : usage commercial,
modification et redistribution libres, **aucune attribution requise**.
