# M3D-19 · Astra R1 Cold-Start Pre-Run Adversarial Audit

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only)  
**Preregistration HEAD:** `4cb8f3afa4a06a0656a0fcc4165ccb6f75422c92`  
**Foundation HEAD:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`  
**Reviewed draft bundle SHA-256:** `ef22e996cdcb48793a57593fe57dff2604d788773f63bc33f04750a1ceda1685`  
**Lean SHA-256:** `fce55c6f98434d49eebf4dda85aa9d87efa288a9a78439b2477bf0dcac2b4683`  
**R1 Verdict:** **BLOCK** (`1 P0 · 4 P1 · 4 P2`) — all resolved before R2 verification and locked commit.

---

## Summary of R1 Findings & Applied Fixes

- **P0-1 (Historical parity schema crash in `fullfield_run.py`):** Fixed schema keys to `arch["classes"][old_arm]["available"]` / `["fixed_labels"]` and `arch["scores"][old_arm]["qwen"]["strict_top10"]`; extended checks to all four `static_kridge_full_*` and `static_kridge_b_*` settings plus per-split parity (`verify_part_a_split_parity`), and added a mandatory pre-flight `Part A f0d0` parity gate BEFORE touching any fresh cohort.
- **P1-1 (Part-A native-radius normalization in `fullfield_transfer.py`):** Restored exact historical `candidate_axes(y_mat[te] - x_tr.mean(0), fit[1][:, :WIDTH])` for both Part-A targets (`qwen` and `zeronn`), while preserving Part B2's separately preregistered conventions (`Qwen2.5-7B` native radius, `ZeroNN` post-projection unit).
- **P1-2 (Prescribed-control net external work & terminal amplitude recovery in `fullfield_physics.py`):** Recovered actual terminal amplitudes `x_term = w_final / sup.env` on prescribed trajectories and recorded `ext_work_align`, telescoping `ext_maint_delta`, and `ext_work_net_F = ext_work_align - ext_maint_delta` separately across `gain`, `rank0`, `frozrank`, and `tieavg`.
- **P1-3 (Clean execution guard & recursive inherited-manifest custody in `fullfield_run.py`):** Restored single-thread BLAS env checks (`OPENBLAS/OMP/VECLIB/MKL=1`), recursive SHA-256 verification across all 6 manifests (`inputs.sha256` through `fullfield_inputs.sha256`), Git tracking/cleanliness checks across all 21 imported `DEPENDENCY_FILES`, and preregistration diff check against `PLAN_COMMIT`.
- **P1-4 (No-overwrite recording guard & CLI validation in `fullfield_run.py`):** Refused recording into any existing output directory and rejected `--reverse` without `--verify`.
- **P2-1..P2-4 polishes:** Asserted exact synchronized time-mesh equality after common-mesh refinement; added explicit B1 disclosure that same-class swaps require continuous identity targets and are non-estimable on pharmacology-only B1 (reporting macro `true_vote_frac` and `per_class_recall`); preserved `protonation_fallback` flags from `protonation_engine_v1_1` in B1/B2 diagnostics; retained Lean continuous positivity scope clearly alongside unconditional discrete midpoint step positivity.

## Verified R1 Checks Passing Without Changes

- `fullfield_inputs.sha256`: **19/19 PASS**; all five inherited manifest contents: **PASS**.
- `lean/FullFieldLattice.lean`: compiled with `-DwarningAsError=true`, `0 sorry`, `0 admit`, `0` custom axioms, all 6 printed theorem declarations strictly on `[propext, Classical.choice, Quot.sound]`.
- Synthetic differential ascent identity error: `2.39e-10`; anchor/reference/unaffected-query drift: `0/0/0`; native-radius dual PCA error: `9.58e-15`; Holm-4 & masked group resampling independently verified; zero fresh-target leakage in predictive pathways.
