# M3D-20 Pre-Run Adversarial Audit — Round 1 (`PAULI_REVIEW_R1.md`)

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only, strictly outcome-blind)  
**Thread Link:** `[Astra R1 Pre-Run Adversarial Audit of M3D-20 (pauli01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A725d597e-f47e-45e8-9a0c-2651c3fc040e%3Adelegate-task%3Am3d20-astra-prerun-r1-001)`  
**R1 Verdict:** `BLOCKED — FIXES REQUIRED` (`3 P0 · 6 P1 · 3 P2`)  
**Scope:** Strictly read-only, outcome-blind verification of `lean/PauliScreenedLattice.lean`, `PAULI_PROTOCOL.md`, `pauli_inputs.sha256`, and all 7 Python modules (`pauli_cohort.py`, `pauli_physics.py`, `pauli_transfer.py`, `pauli_summary.py`, `pauli_run.py`, `pauli_view.py`, `test_pauli.py`).

---

## R1 Findings & Surgical Resolutions

### Blocking `P0` Findings (`3 / 3` Resolved)

1. **P0-1 — Continuous positivity assumed globally in `screened_clr_positive` (`lean/PauliScreenedLattice.lean:1527–1579`)**
   - *Finding:* Theorem 7 assumed `∀ s, 0 < x s` globally rather than proving strict positivity for `t ≥ 0` from `0 < x 0` alone.
   - *Fix:* Removed `∀ s, 0 < x s` completely; proved `∀ u ∈ [0, t], 0 < x u` purely from `0 < x 0`, continuity, `|c s| ≤ 1/2`, and the Pauli-CLR ODE via first-zero exclusion (`IsCompact.exists_isMinOn` on `{s ∈ [0, t] | x s ≤ 0}` + `monotoneOn_of_deriv_nonneg`), then deduced both `x 0 * exp(-η(1/4 + 2/r)t) ≤ x t` and `0 < x t`. Recompiled with `lake env lean -DwarningAsError=true`: `0 errors`, `0 warnings`, `0 sorry`, all `8/8` theorems strictly on `[propext, Classical.choice, Quot.sound]`.

2. **P0-2 — Floating-point sign-flip tolerance `1e-15` discarded mathematically tied discrete permutations (`pauli_summary.py:39–45, 145–154`)**
   - *Finding:* `np.sum(wd)` vs `signs @ wd` BLAS rounding differences exceeded `1e-15` on percentage-scale discrete macro recall and retrieval statistics, dropping 49 tied permutations on a synthetic 430-row reproducer.
   - *Fix:* Applied a shared scale-aware tolerance `tol = max(1e-12, 1e-12 * np.sum(np.abs(wd)))` across both `_paired_group_diff_stats` and `_macro_recall_contrast`, documented in `PAULI_PROTOCOL.md`, and added exact rational (`Fraction`) and integer regression tests in `test_pauli.py` (`0.0` discrepancy).

3. **P0-3 — C1 sign-flip exactness requires paired component sign-symmetry under the null (`PAULI_PROTOCOL.md:139–140`)**
   - *Finding:* A fixed disjoint training bath removes cross-fitting dependence but does not guarantee sign symmetry under skewed zero-mean errors.
   - *Fix:* Explicitly qualified `H1` and `H4` in `PAULI_PROTOCOL.md` and `pauli_view.py`: exact finite-sample sign-flip validity requires conditional paired component sign-symmetry; otherwise intervals and $p$-values are approximate conditional inference on the fixed reference bath.

### Blocking `P1` Findings (`6 / 6` Resolved)

4. **P1-1 — Inherited `CERT_TOL` was already negative (`-1e-11`) and `MAX_BISECT` was `4` (`pauli_physics.py:12–13`)**
   - *Finding:* Negating inherited `CERT_TOL` reversed the acceptance floor to `+1e-11` (rejecting stationary and near-stationary PSD systems) and limited bisections to `4` instead of `8`.
   - *Fix:* Defined local positive `CERT_TOL = 1e-12` and `MAX_BISECT = 8` in `pauli_physics.py`, avoided incrementing `n_bisections` on the final unattempted subdivision, and added stationary 2-node, near-stationary 3-node, and identical-subkernel certification regression tests in `test_pauli.py`.

5. **P1-2 — Optional `256`-D C3 sensitivity could abort primary `128`-D study on rank `< 256` (`pauli_transfer.py:117–135, 342–344, 406–407`, `pauli_summary.py:376–391`)**
   - *Finding:* A legal sparse bath with `128 ≤ rank < 256` would raise during optional sensitivity evaluation before returning the valid `128`-D primary record.
   - *Fix:* Added `strict_rank=True` (enforced on primary `128`-D) vs `strict_rank=False` (on optional `256`-D sensitivity), recording insufficient-rank sensitivity arms explicitly as `available: false` with achieved rank and reason without aborting or reducing chart width.

6. **P1-3 — Recursive custody omitted inherited manifest contents, historical split receipts, and `probe_e7c_name_alignment.py`; CLI exposed `--allow-dirty`/`--skip-part-a` (`pauli_run.py`)**
   - *Finding:* Only the immediate `fullfield_inputs.sha256` manifest was traversed, omitting the full 7-manifest chain, historical scaling/fullfield01 split receipts, and `probe_e7c_name_alignment.py`; production CLI allowed testing flags.
   - *Fix:* Traversed all 6 inherited manifests (`fullfield_run.INHERITED_MANIFESTS`) + `pauli_inputs.sha256`, verified all 16 historical scaling cohort/split files against `results/molecular_2d_scaling/receipts.sha256` and all 15 `fullfield01/a/` parity files against `results/molecular_3d_reconstructed/fullfield01/receipts.sha256`, added `probe_e7c_name_alignment.py` to `DEPENDENCY_FILES`, enforced `git ls-files --error-unmatch`, and removed `--allow-dirty` and `--skip-part-a` from the CLI completely.

7. **P1-4 — Exploratory `evolve_pauli_subkernel_clr` recombined query drive with evolved weights (`pauli_physics.py:577–581`, `PAULI_PROTOCOL.md:68–77`)**
   - *Finding:* Terminal exploratory readout violated the fixed-original-drive convention.
   - *Fix:* Applied evolved PSD inverse `B_T = (K_T + γ I)^{-1}` directly to original `(k0, kq0)` (`u_ref = k0 @ B_T`, `u_q = kq0 @ B_T`), documented `η = 0.5` and median-drive `r_sub` in `PAULI_PROTOCOL.md`, and verified fixed-drive parity in `test_pauli.py`.

8. **P1-5 — Part A omitted prescribed `spelling` control and locked paired dense-vs-sparse contrast (`pauli_transfer.py:425–503`, `pauli_summary.py:453–479`)**
   - *Finding:* `trial_part_a` did not score boundary 1–3 char-gram `spelling`, `summarize_m3d20` skipped language-only arms, and Part A lacked the locked `pauli_charge_g1 − pauli_sparse_g1` paired contrast.
   - *Fix:* Added reference-only boundary 1–3 char-gram `spelling` to `trial_part_a`, updated Part-A aggregation to include language-only arms, and added `part_a_secondary["dense_vs_sparse_screened"]` averaging repeated draws per molecule before intact component inference.

9. **P1-6 — C2 withdrawal-excluded sensitivity retained withdrawn molecules in training baths (`pauli_cohort.py:497–500`, `pauli_transfer.py:279–296`, `pauli_summary.py:305–310`)**
   - *Finding:* Filtering predictions post-hoc left 18–25 withdrawn representatives inside each training fold.
   - *Fix:* Rebuilt a dedicated clean sensitivity bath per fold strictly from the `178` non-withdrawn parents (`10` classes, `≥ 3` training refs/class/fold, preserving locked fold assignments) with zero withdrawn molecules in training or test.

### Non-Blocking `P2` Notes (`3 / 3` Addressed)

- **P2-1:** Narrowed `PAULI_PROTOCOL.md` formal theorem wording (`screened_global_max` uniqueness without global Hessian claim; PD premise of `charge_ridge_identity` with singular centered case qualified separately).
- **P2-2:** Isolated optional spectral audit (`compute_diagnostics=True`) after the pure zero-eigendecomposition Cholesky solve in `pauli_charge_solve`, verified bit-identical in `test_pauli.py`.
- **P2-3:** Added inference and archived-target reuse disclosures to `pauli_view.py` and scaled the C1 bar chart across both displayed `10-NN` and linear values so no bar clips.
