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
    solve_nystrom,
    insert_online_nystrom,
    insert_online_frozen_bath,
    causal_prefix_nematic_force,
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
| **Paper 2 — *Do $E(3)$-Invariant 3D Spectra Beat 2D Graphs on Novel Scaffolds?*** | [`papers/02_3d_molecular_resonance/`](papers/02_3d_molecular_resonance/PAPER_DRAFT.md) | `MEASURED (Opus-Audited E7c + R3D v1.1 + R3D v2)` | Pure 2D graphs steer 5 live LLMs (`E7c`: `34.68%` vs. `2.03%`, `p ≤ 0.0002`). Scaled `R3D v1.1` (`N = 1,011`, `27` classes, `469` clusters, `20 × 5` CV, DFT `4/5` gates `r = 0.966–0.999`): `4/10` Holm PASS (`H2a/b/c`, `H7`); `H6`/`H8` fusion lift not supported. Pre-registered **`R3D v2`** (`PREREGISTRATION_R3D_v2.md`, 3 novel-scaffold tiers incl. ATC-3 & ChEMBL single targets, `50`-thm Lean 4 companion `MolecularFieldGeometry.lean` merged on `Foundation/main @ 99783ebc0`, Opus-audited): **`2/8` Holm PASS** (`V2-H2` 3D > size+charge `+8.01 pp`, `p_holm8 = 0.0021`, though 3D loses to 2D `-4.85 pp`; `V2-H8` calibrated live 5-LLM steering beats exact on-manifold cross-class donor-permutation null `+0.9954`, `5/5` LLMs Holm-5 sig, `p_holm8 ≤ 0.0008`, post-hoc pure Schur + Nyström estimator, donor-specific not 3D-specific; 29-class ATC-3 live steering `17.74%` vs `1.99%`); matched 2D-topological pharmacophores dissolve apparent 3D gains (`V2-H3..H6` FAIL), while exploratory **parameter-free pure Schur `K_2D ⊙ K_R3D_v2` + Nyström `D=192`** reaches **`31.54%`** ATC-2 (`29.82%` ATC-3, `27.11%` / `35.69%` STEMFREE single targets) and beats Lohe by `+2.83–5.02 pp` under harmonized diagonals. |

---

## Formal Lean 4 Verification (`project-89/Foundation`)

All mathematical theorems underlying `zero_nn` are machine-checked in Lean 4 (`0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`, reviewed via Claude Opus adversarial audit to Unconditional PASS) in **`project-89/Foundation`** (`2,177` `GenViews`-verified nodes across Modules 1–11 + `Rung2_Matter_3D/MolecularFieldGeometry.lean`, including `PlatonicProcrustes.lean`, `CouplingLaplacianPlatonic.lean`, `ZeroNNFrontierTheorems.lean`, and `MolecularFieldGeometry.lean`).

---

## Repository Structure

```text
platonic-manifolds/
├── zero_nn/                  # Core NumPy/SciPy library (nematic_lohe, nystrom, causal_nematic, procrustes)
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
| **`project-89/Foundation`** | Lean 4 formal math spine (`2,177` nodes, `0 sorry`) + `Living Mind` organisms | `Apache-2.0` / `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/platonic-manifolds`** *(this repo)* | Zero-NN representation geometry, `zero_nn` library, Platonic Rotation, 2D/3D molecular resonance | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/coherence-compression`** | Transformer & Video-DiT anatomy, `M7+M8` virtual-memory KV folding, `Gate 18` portable memory | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/llama.cpp-fold`** | Experimental C++/Metal GGUF runtime fork (`Fold-KV`) | `MIT` |
| **`project-89/geometry-of-consciousness`** | Falsifiable consciousness measurement framework & interactive web edition | `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/lohecore`** *(staging)* | Next-gen native product-fiber geometric sequence architecture | `AGPL-3.0-only` + Commercial Dual License |
