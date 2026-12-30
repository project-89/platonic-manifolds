# Pre-Run Independent Adversarial Review Record — Experiment R-J17

**Cold-Start Cross-Provider Auditor:** Claude Opus 5.6 (`claudeAgent / claude-opus-5-6`, `effort: high`)  
**Final Pre-Run Verdict:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 6 non-blocking P2 notes`)  
**Locked 12-File `pre_run_bundle_sha256`:** `8393ad2a1576a8f7792c1e5cd0472be33d2254eec67dc227ca27e41acf8f99fc`  
**Upstream `Foundation` Pin:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (`10/10` Lean 4 declarations verified under `-B` and `-B -O`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).

---

## Round 1 — `REVISIONS REQUIRED` (`2 P0 / 4 P1 / 8 P2`)

- **Audit Thread:** [R-J17 Pre-Run Adversarial Review (Round 1, Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ad9f6cddc-9c09-424a-90b2-11d047528a1e%3Adelegate-task%3Arj17-prerun-review-r1-opus56)
- **Pre-fix Bundle SHA-256:** `a5136966b433cfcbdf6ba887c05a82980497d533cae560136fdf2ff4c33b72b0`
- **All 6 Blocking Findings Resolved Before Round 2:**
  1. **`P0-1` (Mean-Field Screening Length `g_p = 2 α K*`):** Bijective `(3x+1, 5x+1) mod 2^k` shortcuts give 2 outgoing + 2 incoming links of weight `0.5 α K*` (`g_p = 2 α K*`, `g_s = (1 - α) K*`), so Lean Theorem 7 yields `μ_MF(α) = arccosh(1 / (1 - α))` and `α(b, u) = 1 - 1 / cosh(u / b)`. Fixed forward/inverse formulas, unit test, matched 4-point interior grid anchored at `b = 16` (`P2-5`), and mean-field wording.
  2. **`P0-2` (Consistent `N + 1` Mass Matrix):** Added `0.5` boundary end-caps to `mass[0]` and `mass[-1]` in `segment_lam1` so total lumped mass equals `N + 1 = 257.0` matching the fine chain, dropping `DEV` adaptive-zoom eigenvalue error from `1.04%` to `0.124%` (`max <= 0.4%` across all 256 seam positions).
  3. **`P1-1` (Matched `Living-Rigid` Recovery & Physical Readout-Noise Controls):** Added matched noise-free `Living-Rigid` zoom in Gates 3A-1D & 3A-2D and noise-free `Living-Rigid`/`Living-Fourier` AUROC reporting in Gate 2 (explicitly disclosing noise-free Float64 parity), plus matched finite-precision readout noise (`sigma_read = 0.05` in Gate 2, `sigma_read = 0.01` in Gate 3A-1D with identical noise stream across Kirchhoff vs. Rigid) and a paired Holm sign test (`g3a1_noisy_recovery_kirch_vs_rigid`).
  4. **`P1-2` (Principled Gate 3B Horizon):** Derived `T_run = ceil((1/gamma_min) * ln(0.48 / 0.002)) + 3.0 = 86.0` directly from the slowest admissible subcritical rate `c_max = 0.40` (`K0_max = 0.48`), lifting `DEV` minimum Aharonov–Bohm suppression from `52×` to `1,100.8×`.
  5. **`P1-3` (Non-Vacuous Scored Check Count):** Removed structural `work_auto == 0.0` and `g2_frozen_schur_blind_to_seam_vs_decoy` from scored checks (retaining them as logged invariants) and replaced vacuous `α = 1.0` drop check with non-vacuous `α = 0.99` (`near_weyl99_drop <= 0.02`, nonzero local bond `0.01 K*`), keeping non-vacuous `α = 1.0` global coherence collapse (`weyl1_alarm_frac >= 0.90`).
  6. **`P1-4` (Strengthened Lean 4 Theorems 5 & 6 + Theorem 3 Scope):** Proved arbitrary-depth inductive binary Kirchhoff tree exactness (`KirchTree`, `treeG t = (treeFineR t)⁻¹`) and `zoomActiveNodes M 2 L < treeLeaves M 2 L` in Theorem 5; unified `P ⊕ Q` Feshbach–Schur block inverse, zero static `P×P` sensitivity, and compressed `P`-port Aharonov–Bohm reciprocity on `Fin p ⊕ Fin q` in Theorem 6; narrowed Theorem 3 docstrings/README/`check.py` to unwrapped lift (`|A0| <= pi/2` on `S^1`) and regenerated `receipt.json`.
  - Also applied `P2-3`, `P2-4`, `P2-7`, and `P2-8` (`require_clean_git_head` verifying clean tracked tree + clean R-J17 directories).

---

## Round 2 — **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 6 P2`)

- **Audit Thread:** [R-J17 Pre-Run Final Verification (Round 2, Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A1c4fb69f-8ceb-4090-b0e1-406538bc5f00%3Adelegate-task%3Arj17-prerun-review-r2-opus56-final)
- **Independent Verification Confirmed by Opus 5.6:**
  - `check.py` (`-B` and `-B -O`): `VERIFIED 10 declarations, 0 sorry, standard axioms only`, stored `receipt.json` matches.
  - Unit tests (`-B -O` and `-B`): `5/5 OK` in both modes.
  - `run.py --smoke --workers 4`: `PASS`, `4/4` gates, `49/49` checks, `60` worlds in `10.55s`.
  - `pre_run_bundle_sha256`: `8393ad2a1576a8f7792c1e5cd0472be33d2254eec67dc227ca27e41acf8f99fc` (unchanged, zero modifications).
- **6 Non-Blocking P2 Guardrails Preserved for Post-Run Write-Up:**
  1. Do not cite `DEV` pass of `g2_living_fourier_washes_out_with_b` as evidence (`b = 4` is small; confirmatory `b = 6 → 24` is well-conditioned).
  2. Report Gate 2 noisy-rigid AUROC alongside noisy-Schur across all bands (`b = 6, 12, 24`).
  3. Treat Gate 4B's chance bound (`8 vs 8` clocks) as a null consistency diagnostic (~`16.6%` union false-reject risk under a true null), not proof of equivalence.
  4. Note `g3b_exact_zero_static_pp_leakage` is a structural disjoint-port invariant verified numerically (`0.0`).
  5. Note Lean's `0⁻¹ = 0` convention in Theorem 5 (physical reading requires strictly positive leaf conductances `K > 0`, which hold throughout the experiment).
  6. Describe Theorem 6 accurately as a conjunction of the `P ⊕ Q` block-inverse/zero-static-difference law and the `P ⊕ Q` gauge-twisted compressed-port reciprocity law under their respective hypotheses.
