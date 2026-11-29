# Paper B: Do $E(3)$-Invariant 3D Electron-Density and Electrostatic Spectra Beat 2D Molecular Graphs on Novel Scaffolds? (`E7c` + `R3D v1.1` + `R3D v2` + `R3D v3`)

Dedicated cross-modal chemistry & 3D molecular resonance paper folder inside the **Platonic Manifolds** research program (`project-89/platonic-manifolds`).

- **Paper Draft (`v3.0.0`, AI-assisted Claude Opus 5.5 & Claude Fable 5.2 audited across `v0`, `v1`, `v1.1`, `H8 v1.1`, `R3D v2`, and `R3D v3`):** `PAPER_DRAFT.md`
- **Master Auto-Generated Findings Reports:** `FINDINGS_R3D_v3.md` (`v3.1.1` post-Fable-5.2 Round-2 audit: Darboux-frame 3D molecular fields, Boltzmann ensembles, expanded `N = 597` ChEMBL `SINGLE PROTEIN` bioisostere cohort, PSD–localization trade-off, Nyström vs. rank-saturated Lohe convergence proof, 41-thm Lean 4 companion `DarbouxEnsembleGeometry.lean`), `FINDINGS_R3D_v2.md` (`v2.1` post-Opus/Fable audit: matched 2D-topological controls, parameter-free Schur fusion, calibrated live 5-LLM steering, 50-thm Lean 4 companion `MolecularFieldGeometry.lean`), and `FINDINGS_R3D_v1_1.md` (`R3D v1.1` + `H8 v1.1`; archived `v0` report retained in `FINDINGS_R3D_v0.md`)
- **Core Zero-NN Theory Companion (Paper A):** `../zero_nn_platonic_manifold/MANUSCRIPT.md`
- **Source Code, Pre-Registration, Raw JSONs & AI-Assisted Opus Audits (in `wayfaring`):**
  - `experiments/r3d_v1_molecular_resonance/PREREGISTRATION_R3D_v1.md` (frozen before runs, SHA-256 `bcdca9989bd96517`)
  - `experiments/r3d_v1_molecular_resonance/protonation_engine_v1_1.py` (`73/73` in-sample panel; full-cohort OpenBabel 3.1.0 adjudication in `cache/protonation_v1_1_adjudication_155.json`)
  - `experiments/r3d_v1_molecular_resonance/r3d_v1_1_physics.py` & `verify_r3d_v1_1_gates.py` (`9/9` CI gates PASS)
  - `experiments/r3d_v1_molecular_resonance/compute_r3d_v1_1_cohort.py` (`N = 1,011`, `27` classes, `469` non-chaining clusters)
  - `experiments/r3d_v1_molecular_resonance/bench_r3d_v1_1.py` (`20` genuinely distinct `5`-fold splits, unified `m = 10` Holm: `4/10` PASS — `H2a/b/c`, `H7`; `6/10` FAIL — `H1`, `H3`, `H4`, `H5`, `H6`, `H8`)
  - `experiments/r3d_v1_molecular_resonance/validate_tier_b_v2_1_dft.py` (`36/36` converged `RI-JK B3LYP/def2-SVP(D)+ddCOSMO`, `4/5` gates PASS)
  - `experiments/r3d_v1_molecular_resonance/prepare_e7c_3d_v1_1_gpu_bundle.py` & `eval_e7c_3d_v1_1_gpu.py` (new `v1.1` `subject_last_token` 5-LLM steering experiment: `ORACLE_CLASS_CENTROID = +3.763` nats / `53.53%` Bal Acc; `H8` NOT SUPPORTED `p = 0.534`, CI `[-0.2572, +0.2717]`; exploratory steering shifts all 5 tested LLMs well above chance on `max ECFP4 = 0.3934`; archived buggy `v1.0` preserved verbatim in `eval_e7c_3d_gpu.py` / `results_e7c_3d_gpu.json`)
  - `experiments/r3d_v1_molecular_resonance/OPUS_ADVERSARIAL_AUDIT_R3D_v1_2026-11-27.md`, `OPUS_ADVERSARIAL_AUDIT_R3D_v1_1_2026-11-27.md`, & `OPUS_ADVERSARIAL_AUDIT_H8_v1_1_2026-11-28.md`
  - `experiments/r3d_zero_nn_electron_density/` (archived `R3D v0` + `OPUS_ADVERSARIAL_AUDIT_R3D_v0_2026-11-27.md`)
  - `experiments/zero_nn_e7_frontier/FINDINGS_E7.md` (`E7c` live 5-LLM 2D steering, Opus-audited)

Data attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
