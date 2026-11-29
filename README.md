# Platonic Manifolds (`project-89/platonic-manifolds`)

**Zero-neural-network spectral-nematic representation geometry, rigid Platonic alignment, and $E(3)$-invariant physical domain manifolds.**

> **Core Ethos:** *No hype, all physics, math, and geometry.* Pretrained neural models trained by backpropagation converge onto a shared relational subspace (up to orthogonal rotation) because gradient descent approximates a pre-existing convex spherical equilibrium of the underlying coupling operator. Here we provide the reusable pure-math **`zero_nn`** library, plug-in physical domain encoders (starting with fail-closed world graphs and $E(3)$-invariant 3D molecular electron density), reproducible benchmarks, focused preprints, and verbatim independent Claude Opus adversarial audits.

---

## 2-Second CPU Quickstart (`pip install -e .`, NumPy + SciPy Only)

```bash
pip install -e .
python papers/01_zero_nn_platonic_manifold/reproduce.py
pytest -q
```

Verify in `< 2 s` on any laptop CPU:
- **InfoNCE ≡ Nematic Lohe algebraic identity** (`|err| ≤ 2.2e-16`; Lean 4 verified in `project-89/Foundation`).
- **Sub-millisecond zero-anchor-drift online insertion** (`0.02 ms` Nyström / `0.60 ms` Frozen-Bath Lohe, `0.0` anchor drift, `cos = 0.9998` global basin uniqueness).
- **Strictly causal prefix nematic anti-collapse** (`0.0e+00` future leakage in FP64/FP32; `6.9% → 90.8%` zero-NN depth-16 MQAR).
- **Rigid orthogonal Procrustes $R \in O(d)$ recovery** (`cos > 0.999999`).

---

## Reusable `zero_nn` Library API

Designed to be imported cleanly by sibling repos (`project-89/lohecore`, `project-89/coherence-compression`, `project-89/Foundation`) and external researchers:

```python
from zero_nn import (
    build_sym_knn_coupling,
    solve_nematic_lohe,
    solve_burg_logdet_lohe,
    adiabatic_burg_step,
    insert_online_burg_lohe,
    solve_tikhonov_resolvent,
    solve_tikhonov_heat_kernel,
    solve_directed_bipartite_product_sphere,
    water_filling_diagnostics,
    solve_nystrom,
    insert_online_nystrom,
    insert_online_frozen_bath,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
    fit_rigid_procrustes,
    verify_infonce_nematic_identity,
)
```

Optional domain extras: `pip install -e ".[chem]"` (`RDKit`, `scikit-learn`), `.[dft]` (`PySCF`), `.[llm]` (`torch`, `transformers`).

---

## Research Papers Inside This Program (`papers/`)

| Paper | Folder | Evidence Tier | Headline Result |
|---|---|---|---|
| **Paper 0 — *The Platonic Rotation*** | [`papers/00_platonic_rotation/`](papers/00_platonic_rotation/README.md) | `MEASURED` | Constructive orthogonal rotation aligns `gemini-embedding-001` ↔ `text-embedding-3-large` at **`99.3%` held-out top-1** across 10 domains (`D* ≈ 109`, 7 embedders, Platonic Centroid Score). |
| **Paper 1 — *The Analytical Shape of Shared Representations* (Zero-NN Core)** | [`papers/01_zero_nn_platonic_manifold/`](papers/01_zero_nn_platonic_manifold/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Opus-Audited)` | InfoNCE 2nd-order uniformity `≡` Nematic Lohe (`|err| ≤ 2.2e-16`); universal 1-D Pareto collapse (`59.9%` Top-10 across 5 LLMs); live 5-LLM fail-closed `E6 v4` causal steering **`24.61%` vs. `2.92%`** (`p = 0.0002`); `E7b` $O(d)$ symmetry breaking (`N0` null confirmed → `16–128` anchors). |
| **Paper 2 — *Do $E(3)$-Invariant 3D Spectra Beat 2D Graphs on Novel Scaffolds?*** | [`papers/02_3d_molecular_resonance/`](papers/02_3d_molecular_resonance/PAPER_DRAFT.md) | `MEASURED (Opus 5.5 + Fable 5.2 Audited E7c + R3D v1.1 + v2 + v3)` | Pure 2D graphs steer 5 live LLMs (`E7c`: `34.68%` vs. `2.03%`, `p ≤ 0.0002`). Scaled `R3D v1.1` (`N = 1,011`, `27` classes, `469` clusters, `20 × 5` CV, DFT `4/5` gates `r = 0.966–0.999`): `4/10` Holm PASS (`H2a/b/c`, `H7`); `H6`/`H8` fusion lift not supported. Pre-registered **`R3D v2`** (`MolecularFieldGeometry.lean`, `50` Lean thms): `2/8` Holm PASS (`V2-H2` `+8.01 pp` paired with adverse `3D < 2D` `-4.85 pp`; `V2-H8` calibrated live 5-LLM steering `+0.9954` vs on-manifold cross-class null, `5/5` LLMs Holm-5 sig, donor-specific not 3D-specific). Pre-registered **`R3D v3`** (`PREREGISTRATION_R3D_v3.md`, `DarbouxEnsembleGeometry.lean` `41` Lean thms on `Foundation/main @ 749cb4487`, `2,218` nodes, expanded `N = 597` ChEMBL `SINGLE PROTEIN` cohort + Cohort A Tiers 1–3, Fable 5.2 audited): **`2/7` Holm PASS** — confirming standalone 3D still trails 2D graphs (`-4.55` / `-11.19 pp`) and matched 2D pharmacophores (`V3-H2..H6` FAIL), while isolating (1) an **Aggregation × Pose-Family PSD–Localization Trade-off** on single targets (local Darboux `max` beats inertial-only `+2.80 pp` `p=0.012` and fixed-frame Haussler PSD sum `+10.32 pp` `p_holm ≤ 0.0032`, while hurting `-5.26 pp` under PSD sum; `V3-H1` composite `+4.07 pp`), and (2) **regularized `diag = 0` Diffusion Nyström (`D=192`) beating train-converged rank-saturated Nematic Lohe (`PR_train = 28.8`) by `+7.08 to +7.99 pp`** (`V3-H7` `p_holm7 ≤ 0.0007`, replicated on 100% strictly PSD kernel `+7.13 to +7.93 pp`). |

---

## Formal Lean 4 Verification (`project-89/Foundation`)

All mathematical theorems underlying `zero_nn` are machine-checked in Lean 4 (`0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`) in **`project-89/Foundation`** (`2,256` `GenViews`-verified nodes on `main @ 796c3cd51`, expanding to **`2,275` nodes** on verified branch `feat/causal-burg-sherman-morrison-lean @ 548c8e680`, including `PlatonicProcrustes.lean`, `CouplingLaplacianPlatonic.lean`, `ZeroNNFrontierTheorems.lean`, `SpectralLoheNystromDuality.lean` (`38` thms, Fable 5.2 2-round PASS: water-filling Fiedler transition, Nematic Lohe ≡ Diffusion Nyström at $\gamma_{\text{Nys}}=\mathrm{Tr}(K_+)$, Von Neumann Heat Kernel & Burg Log-Det Resolvent full-rank cures, Jordan–Wielandt directed product sphere), `CausalBurgShermanMorrison.lean` (`19` thms, `1 .rooted` + `18 .mathematics`, 3-round Fable 5.2 PASS `0 P0 / 0 P1`: $O(D^2)$ Sherman–Morrison rank-1 precision & Matrix Determinant Lemma information-gain telescoping, Resolvent ≡ Huber-Nematic tangent duality, sign-flip chart instability vs. adiabatic retraction stability, and `SU(2)` spine bridge), `MolecularFieldGeometry.lean` (`50` thms), and `DarbouxEnsembleGeometry.lean` (`41` thms)).

- **Exploratory `R3D v3.2` Spectral Duality Validation (`results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md`):** On `20 × 5` strict novel-scaffold folds across both Cohort B (`N=597`, `28` targets) and Cohort A Tier 1 (`N=1,011`, `27` ATC-2 classes), scale-invariant zero-eigendecomposition **Burg Log-Det Lohe** (`solve_burg_logdet_lohe`, `PR = 188.9 / 188.4`, `0.00e+00` inductive drift) lifts fixed-$\gamma=10$ Lohe by **`+9.93 pp` (`45.86%`)** on Cohort B and **`+7.95 pp` (`33.99%`)** on Cohort A (`p_holm42 = 0.0042` on both), matching its exact closed-form Graph Laplacian Resolvent optimum (`45.87%` B / `33.41%` A) to `0.01 pp` on Cohort B and beating Diffusion Nyström $t=0.5$ (`+2.84 pp` B / `+2.29 pp` A; `tikh_resolvent` `+2.86 pp` `p_holm42 = 0.0042` on Cohort B).
- **Exploratory Spectral-Oscillator Dynamics Suite (`results/FINDINGS_OVERNIGHT_SPECTRAL_DYNAMICS_2026-11-29.md`, `zero_nn v0.3.0`, Fable 5.2 R2 Empirical `0 P0 / 0 P1` + R3 Lean `PASS`):** Across 5 real 7B–9B LLMs (`val_241 → test_388`), all 5 full-rank analytical families form a narrow Pareto plateau (`66.5%–68.6%` test Top-10; `nematic_lohe_auto_g=45.4` `68.6%` vs `nystrom_t=0.5` `68.2%`, `p=0.529`; $S^{127} \times S^{127}$ product sphere `68.5%`). Under streaming `30% → 100%` vocabulary updates behind a frozen Procrustes chart $R_0$ (`5` seeds, object-cluster Holm-9), **zero-drift fresh query insertion into a frozen $t=0$ bath** accounts for virtually the entire gain (`ctrl_frozen_res_t0_fresh_rows = 57.24%`, `+7.55 pp` vs stale `49.68%`, `p_holm9 ≤ 0.0009`, zero `eigh` / zero ODE; frozen-bath Burg/Nematic `57.86% / 57.77%`), while moving Burg anchors behind frozen $R_0$ carries a `-0.95 pp` cost (`p_holm9 = 0.0336`) and sign-canonicalized fresh `eigh` collapses (`2.22%`). For causal sequence anti-collapse, $O(T D^2)$ Sherman–Morrison satisfies exact FP64/FP32 invariants (`0.0e+00` Gate 0 causality) and recovers quadratic nematic accuracy in the large-ridge Huber limit (`39.6% → 80.6%` vs `81.8%` at `m=48`), while being `~1.3–1.4×` slower than fair running-sum `causal_prefix_nematic_force` (making running-sum nematic preferred unless online $P_t$ and information gains $\log(1 + z_t^\top P_{t-1} z_t)$ are required).

---

## Repository Structure

```text
platonic-manifolds/
├── zero_nn/                  # Core NumPy/SciPy library v0.3.0 (nematic_lohe, burg_resolvent, nystrom, causal_nematic, procrustes)
├── domains/                  # Plug-in zero-NN physical domain encoders
│   └── chemistry_3d_r3d/     # R3D v0: exact Waasmaier-Kirfel Debye + pH 7.4 Lebedev ESP + PySCF DFT check
├── papers/
│   ├── 00_platonic_rotation/
│   ├── 01_zero_nn_platonic_manifold/
│   └── 02_3d_molecular_resonance/
├── results/                  # Compact verified JSON benchmark summaries (Pareto, online, causal, R3D, DFT)
├── audits/                   # Verbatim independent Claude Opus pre-run & post-run audits
└── tests/                    # Fast CPU CI invariant & hygiene tests
```

---

## Licensing & Attribution

- **Code (`zero_nn/`, `domains/`, `tests/`, scripts):** `Apache-2.0` (`LICENSE`)
- **Papers, figures, benchmark summaries & verbatim audits:** `CC-BY-4.0`
- **ChEMBL Attribution (for `E7c` / `R3D` drug cohort):** Data from the ChEMBL Database — https://chembl.gitbook.io/chembl-interface-documentation/about.

---

## Coherence Lattice Ecosystem

| Repository | Focus | License |
|---|---|---|
| **`project-89/coherence-lattice`** | Thin front-door meta-repo, `PROGRAM_MAP.md`, `.gitmodules`, stewardship | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/Foundation`** | Lean 4 formal math spine (`2,256` nodes, `0 sorry`) + `Living Mind` organisms | `Apache-2.0` / `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/platonic-manifolds`** *(this repo)* | Zero-NN representation geometry, `zero_nn` library, Platonic Rotation, 2D/3D molecular resonance | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/coherence-compression`** | Transformer & Video-DiT anatomy, `M7+M8` virtual-memory KV folding, `Gate 18` portable memory | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/llama.cpp-fold`** | Experimental C++/Metal GGUF runtime fork (`Fold-KV`) | `MIT` |
| **`project-89/geometry-of-consciousness`** | Falsifiable consciousness measurement framework & interactive web edition | `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/lohecore`** *(staging)* | Next-gen native product-fiber geometric sequence architecture | `AGPL-3.0-only` + Commercial Dual License |
