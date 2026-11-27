# Paper B: From 3D Electron Clouds to Human Language (`E7c` + `R3D v0`)

Dedicated cross-modal chemistry & 3D molecular electron-density paper folder inside the **Platonic Manifolds** research program (`project-89/platonic-manifolds`).

- **Paper Draft (`v0.1.0`):** `PAPER_DRAFT.md`
- **Core Zero-NN Theory Companion (Paper A):** `../zero_nn_platonic_manifold/MANUSCRIPT.md`
- **Source Code & Frozen Results (in `wayfaring`):**
  - `experiments/r3d_zero_nn_electron_density/r3d_physics.py`
  - `experiments/r3d_zero_nn_electron_density/verify_r3d_gates.py` (`7/7` CI gates PASS)
  - `experiments/r3d_zero_nn_electron_density/validate_tier_b_dft.py` (PySCF `B3LYP/def2-SVP ddCOSMO`, `r = 0.9788`)
  - `experiments/r3d_zero_nn_electron_density/bench_r3d_vs_2d_and_language.py` (16-arm strict scaffold/Butina-0.4 benchmark)
  - `experiments/zero_nn_e7_frontier/FINDINGS_E7.md` (`E7c` live 5-LLM 2D steering, Opus-audited)
  - `experiments/zero_nn_e7_frontier/AUDIT_LEGACY_ELECTRON_DENSITY_2026-11-27.md` (quarantined Nov 2025 legacy audit)

Data attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
