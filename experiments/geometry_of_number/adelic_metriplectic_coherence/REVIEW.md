# Pre-Run Independent Adversarial Review — Experiment `R-J13` (`adelic_metriplectic_coherence`)

- **Referee:** Independent cold-start **Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)**
- **Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (**`P0: 0 · P1: 0 · P2: 3`** non-blocking reporting observations)
- **Approved `pre_run_bundle_sha256` (12 files):** `a5f93cb121b3ca799439ee2cec6e41b2bf61d0ecbd315dee1521a86e6de3f234`
- **Approved Lean Source SHA-256 (`AdelicMetriplecticCoherence.lean`):** `a6a9f539cf8e03933e69354ff140b95dde4ab83804595536e8bde5900eb17b8d`
- **Required `Foundation` HEAD:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`

---

## Review Rounds & Verbatim Audit Threads

1. **Round 1 — [R-J13 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A9046fc9b-f567-4e27-ae2a-e3358594168a%3Adelegate-task%3Arj13-prerun-review-r1-astra)**
   - **Disposition:** `REVISIONS REQUIRED` (`P0: 0 · P1: 5 · P2: 3`) on initial candidate bundle `0aca47da3756d3def1884c78a0b177f95c3d18653e1d5db9a677347aa2fa97cb`.
   - **Substantive Findings Closed Before Round 2:**
     - **P1-1 (Gate 2 rivals):** Replaced zero/constant placeholders with genuine measured matrix responses (`commuting_pool_matrices` + measured `||[S^d, S]||_F^2/(2q)` for `commuting_shifts_only_arm`, and raw bounded commutator magnitude `||[U, S_q]||_F^2/(2q)` on `pool_matrices` for `unfiltered_non_affine_arm`).
     - **P1-2 (Gate 3 target-bandwidth leakage):** Replaced target-scaled `sigma_r` with fixed target-independent apparatus constant `GATE3_SIGMA_R = 0.0012` (zero bits of `N_true` leakage through the measurement bandwidth).
     - **P1-3 (Gate 4 deterministic inference model):** Removed stochastic Holm sign tests from fixed-prime Gate 4 and replaced them with pre-registered deterministic finite-bank win counts and mean-separation floors, restricting Holm–Bonferroni sign tests strictly to the randomized `n = 24` world ensembles in Gates 2 and 3.
     - **P1-4 (Lean formal scope):** Narrowed docstrings and `receipt.json` scope for Theorems 8, 9, and 12 to exact verified statements, and added exact $J$-sector Hermitian-energy orthogonality (`1b`) to Theorem 9 while clearly distinguishing analytically derived / numerically audited coupled trajectory balance (`dF/dt = D_M`).
     - **P1-5 (Gate 4 endpoint causality):** Added `frozen_matched_endpoint_chiral` (`endpoint_equiv_diff <= 1e-12`), labeled `commuting_circ_amp_matched` as externally amplitude-matched, and bounded Gate 4's living `CliffordCLR` causal claim strictly to autonomous coupling selection (`K_0 = 0.25 -> 0` vs `K* ≈ 2.4786`).
     - **P2-6, P2-7, P2-8:** Added coupled wavefunction refinement check `refine_ratio_psi <= 0.30`, updated protocol constants (`K* ≈ 2.4786`, unconditioned scrambling, `W_2 W_3 = W_3 W_2` within the collectively non-Abelian `{W_2, W_3, W_5}` family), and set pre-audit confirmatory archive tier to `PRELIMINARY / EXPLORATORY (pre-audit confirmatory archive)`.

2. **Round 2 — [R-J13 Pre-Run Final Verification (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ad556465e-a7b0-479f-9de7-015fa618d554%3Adelegate-task%3Arj13-prerun-review-r2-astra-final)**
   - **Disposition:** **`APPROVED FOR PIN`** (`P0: 0 · P1: 0 · P2: 3`) on locked bundle `a5f93cb121b3ca799439ee2cec6e41b2bf61d0ecbd315dee1521a86e6de3f234`.
   - **Independent Verification:** Lean checker `-B` and `-B -O` (`12` declarations, `0 sorry`, standard axioms only), unit tests `-B` and `-B -O` (`8/8`), `DEV --smoke --workers 4` (`4/4` gates, `47/47` checks, `5.52s`), exact bundle & Lean SHA-256 match, zero workstation path leaks, strictly read-only custody (zero sealed confirmatory worlds opened).

---

## Preserved Non-Blocking Reporting Qualifications (P2 Notes from Round 2)

1. **Gate 2 observable description:** The raw commutator comparator in `physics.py` clips values to `[0, 1]`, and `worlds.py` draws independent noise realizations with matched noise scale for commuting replacement matrices; report this comparator as bounded and noise-distribution-matched.
2. **Gate 3 candidate-bank scope:** Although the apparatus bandwidth `GATE3_SIGMA_R = 0.0012` leaks zero bits of `N_true`, the constructed 96-resonator benchmark bank remains target-centered with symmetric local and modular wrap neighborhoods (which the detector does not exploit); interpret recovery strictly within this constructed multi-scale candidate-bank filtering task.
3. **Gate 1 docstring precision:** `verify_first_laws_gate1()` performs selected finite-dimensional numerical spot checks accompanying the full Lean 4 kernel receipt (`receipt.json`), as accurately stated in `PROTOCOL.md`.
