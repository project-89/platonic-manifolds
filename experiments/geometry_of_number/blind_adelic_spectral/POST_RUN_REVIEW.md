# Experiment R-J14 Post-Run Independent Adversarial Audit Record

- **Experiment:** `R-J14` (`blind_adelic_spectral` — Target-Independent Contiguous-Window AM-GM Schur Interference & Multi-Diagnostic Deterministic Spectral Universality on Living `CliffordCLR`)
- **Independent Auditor:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: "high"`, cold-start read-only session)
- **Verbatim Audit Thread:** [R-J14 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A38dc6430-6604-462d-b584-9942ee9bf2fd%3Adelegate-task%3Arj14-postrun-audit-astra)
- **Pre-Run Review Threads:** [Round 1 (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ab6ea34dd-fe2e-4c91-9f66-59996842a36a%3Adelegate-task%3Arj14-prerun-review-r1-astra) · [Round 2 APPROVED FOR PIN (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A980e5bf5-48fb-4359-a8f0-b493aad6bde1%3Adelegate-task%3Arj14-prerun-review-r2-astra-final)
- **Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 2 non-blocking P2 documentation notes`)
- **Promotion Status:** **CLEARED for `MEASURED (Audited)`** — preserving the original immutable overall sealed confirmatory verdict **`FAIL` (`3/4` gates, `47/48` checks)** with zero post-hoc alteration.

---

## 1. Provenance, Bit-Exact Replay & Lean Verification

| Verification | Audited Result |
|---|---|
| `PIN` commit | `62b55d26d021cbbb81a561712520bd8d43b22126` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`) | `c3d91d7770d51d16bcb7b8f2248e38dd09432a06` |
| `Foundation` HEAD (clean) | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| `git diff --name-only PIN..ARCHIVE` | Exactly the 4 result files under `results/geometry_of_number/blind_adelic_spectral/` |
| `pre_run_bundle_sha256` (12 files) | `b0006d2f1cffc81229560df37a3dc4aa0d5b7e9d3014d177c069a334c42bdf43` |
| `BlindAdelicSpectralUniversality.lean` SHA-256 | `26281b3ba31a4882091364a1077d44dbf99960c613964294ccb44666f9028457` |
| Lean 4 kernel checker (`-B` & `-B -O`) | `PASS` — `10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only |
| Unit tests (`-B` & `-B -O`) | `PASS` — `7/7` in both modes |
| Optimized 8-worker replay (`-B -O`) | **`BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)`** (`49.44s` auditor; `51.57s` / `51.68s` author) |
| Archived `summary.json` SHA-256 | `022fc312fb44d553e0735a0caa42c36ac38ec3469e39de4fc4e930fac327e11d` |
| Archived `per_world.jsonl` SHA-256 | `c68dfa26a81f749ba2e62bbd5fc86a87e7bb9113225d8ead8ee311aaa4f40561` |
| Archived `raw_arrays.npz` SHA-256 | `22ef68396d5875168d49baafa4fe56f7fd05612e2f6ea82d3b9ab4e358f5c4b2` |
| Archived `receipts.sha256` SHA-256 | `98512137d32c08e4d97e6c5c5e55945a328f87ce075d357a99f59a42a9797f4d` |
| Local workstation path scan | Zero concrete home-directory leaks across `R-J14`, `platonic-manifolds`, and all 8 pinned `Foundation` proof dependencies (note: unrelated legacy `Foundation` files outside the pinned dependencies contain pre-existing paths) |

---

## 2. Independent Clean-Room Recomputation (Without Importing `score.py` or `physics.py`)

- **Accounting:** `76` total evaluations (`1` spot panel + `3` ODE trajectories in `summary.json`; `72` rows in `per_world.jsonl` = `24` Gate 2 + `24` Gate 3 + `24` Gate 4), `192/192` finite `.npz` arrays (`0 NaN`, `0 Inf`), `24` distinct unseen confirmatory prime clocks `503..653` verified disjoint from all prior splits and Artin ladders.
- **Gate Verdicts Recomputed Clean-Room:**
  - Gate 1: `12/12` `PASS`
  - Gate 2: `10/10` `PASS` (`5/5` one-sided Holm-5 exact sign tests `24W/0L`, `p_holm = 2.98023224e-7`; two-sided sensitivity `5.96046448e-7`)
  - Gate 3: `10/10` `PASS` (`4/5` non-leaky rivals `24W/0L`, `p_holm = 2.98023224e-7`; vs `simple_leaky_schur` `23W/1L`, one-sided `p_holm = 1.49011612e-6`, two-sided `2.98023224e-6`)
  - Gate 4: `15/16` **`FAIL`** — all `96/96` archived spectra (`24 × 4`) independently unfolded and verified (`min_unfolded_diff = 1.41432807e-5 > 0`, max floating-point discrepancy `<= 1.64e-13`), `72/72` nearest-KS classifications (`24/24` Poisson, `24/24` GOE, `24/24` GUE), `9/9` deterministic bank comparisons unanimous `24/24`; independent reconstruction of all `48` intermediate-flux Hamiltonians (`Phi_scale in {0.15, 0.40}`) agreed to `<= 6.51e-14`, confirming `g4_flux_crossover_ordered = False` (`0.535078 -> 0.597061 -> 0.595430 -> 0.600680`, intermediate reversal `-0.001631`, while `r(0.40) - r(0.0) = +0.060352 > 0.04` passed).
- **Overall Sealed Verdict Confirmed:** **`FAIL` · `3/4` gates · `47/48` checks.**

---

## 3. Mandatory Interpretive Guardrails (All 9 Enforced)

1. **Preserve the overall `FAIL`:** Report `3/4` gates and `47/48` checks prominently; audit clearance certifies the reliability of all archived measurements, including the failed flux-ordering prediction.
2. **State the blind-window prior precisely:** Target-independent contiguous integer layout (`W = 2400`) with a known interior prior `[L + 200, L + 2200)`, fixed apparatus bandwidth `BLIND_SIGMA_R = 0.00038`, and full classical evaluation of all `2,400` candidates (`O(W)`). Gate 3 samples feasible target pairs followed by a uniformly chosen feasible jammer. No unrestricted-blindness or search-speedup claims.
3. **Separate multiplication from living adaptation:** Multiplicative Schur beats additive `CliffordCLR` on BOTH point-estimate recovery (`1.000` vs `0.000` exact in Gate 2; `0.972` vs `0.373` F1 in Gate 3) and bond concentration purity (`0.9999` / `1.0000` vs `0.0078` / `0.0132`). Against `simple_leaky_schur`, point estimates tie in Gate 2 (`1.000` vs `1.000`) and are close in Gate 3 (`0.972` vs `0.958`, exact-both `22/24` vs `19/24`); living `CliffordCLR`'s primary incremental contribution over leaky Schur is sharp thresholded bond concentration (`0.9999` vs `0.6148` in Gate 2; `1.0000` vs `0.7988` in Gate 3).
4. **Restrict statistical claims to registered endpoints:** Holm-5 exact sign tests apply to the registered equal-weight recovery-and-purity composites (`alpha = 0.01`), not standalone point-estimate superiority over `simple_leaky_schur`. Gate 4 uses deterministic finite-bank comparisons with zero stochastic significance claims.
5. **Bound spectral causality explicitly:** The equal-weight Frobenius-matched `blind_mixed_6ch` control reaches `<r> = 0.600492` (nearly matching living chiral `0.600680`), and `frozen_matched_endpoint` has `0.0` gap-ratio discrepancy. Living `CliffordCLR` is NOT required to produce GUE-like gap statistics once strong Weyl channels are present; its empirically supported causal contribution in Gate 4 is **autonomous Weyl channel purification** (`purity = 0.999999999990` vs `0.500000` blind mixed, starving commuting shifts from `0.25 -> 2.40e-11`) and **autonomous supercritical coupling growth** (`0.25 -> 2.4786` vs `2.09e-5` subcritical).
6. **Keep universality claims strictly finite-size:** Gate 4 demonstrates finite-size agreement with Poisson/GOE/GUE reference bands and nearest-KS classification across `24` sealed primes `503..653` (zero random draws). It does not establish asymptotic ensemble universality, goodness-of-fit acceptance, or anything about the Riemann Hypothesis.
7. **Preserve the flux-saturation explanation strictly as `HYPOTHESIS`:** Explaining `r(0.15) = 0.5971` early saturation via Pandey–Mehta `Phi_c ~ 1/sqrt(q)` scaling is a **post-hoc physical hypothesis** formed after observing the failed check; testing it requires an independent future pre-registered size-dependent flux-scaling experiment.
8. **Keep formal and empirical tiers distinct:** The 10 Lean 4 declarations are `PROVEN (Lean 4)` under their stated premises; noisy recovery, coupled ODE trajectories, and finite spectral classifications are `MEASURED (Audited)` empirical findings; Gate 1's `work_auto = 0.0` is structural in the autonomous implementation.
9. **Leave the sealed archive immutable:** Never overwrite `results/geometry_of_number/blind_adelic_spectral/{summary.json,per_world.jsonl,raw_arrays.npz,receipts.sha256}`; audit promotion is recorded here and in `README.md` while preserving the original pre-audit label and all four SHA-256 digests unchanged.

---

## 4. Non-Blocking P2 Documentation Notes

- **P2-1 (`DEV` Prime Reuse):** The 6 `DEV` smoke primes `{71, 73, 79, 83, 89, 97}` overlap `R-J13`'s `DEV` smoke split; all `24` sealed confirmatory primes `503..653` remain 100% disjoint from every prior experiment and Artin witness ladder.
- **P2-2 (Unfolding Scope):** Nearest-neighbor consecutive gap ratio `<r>` is computed directly on raw sorted middle-80% bulk eigenvalues, while `P(s < 0.25)`, exact Wigner-surmise KS classification, and long-range spectral rigidity `Sigma^2(L = 3.0)` are computed on strictly-monotonic smooth Gaussian-CDF unfolded middle-80% bulk spectra (`sigma = 0.12 * span`, `min_unfolded_diff > 0` across all `96` unfolded spectra).
