# Experiment R-J14 Pre-Run Independent Adversarial Review Log

- **Experiment:** `R-J14` (`blind_adelic_spectral` — Target-Independent Contiguous-Window AM-GM Schur Interference & Multi-Diagnostic Deterministic Spectral Universality on Living `CliffordCLR`)
- **Referee:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: "high"`)
- **Foundation Pin:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`
- **Lean 4 Companion:** `experiments/geometry_of_number/blind_adelic_spectral_proof/BlindAdelicSpectralUniversality.lean` (`10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, SHA-256 `26281b3ba31a4882091364a1077d44dbf99960c613964294ccb44666f9028457`)
- **Approved `pre_run_bundle_sha256`:** `b0006d2f1cffc81229560df37a3dc4aa0d5b7e9d3014d177c069a334c42bdf43`
- **Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 2 non-blocking P2 documentation notes`)

---

## Round 1 — Full Scientific & Formal Audit

- **Verbatim Thread Link:** [R-J14 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ab6ea34dd-fe2e-4c91-9f66-59996842a36a%3Adelegate-task%3Arj14-prerun-review-r1-astra)
- **Bundle SHA Audited:** `803d2820a4f94cfc732709f7cdcf7b4a9f12a72abab8fa1d18f1f53b5ee011bd`
- **Disposition:** `REVISIONS REQUIRED` (`0 P0 / 5 P1 / 4 P2`)

### Findings & Resolutions Applied Before Round 2

| ID | Severity | Finding Summary | Resolution Implemented |
|---|---|---|---|
| `P1-1` | `P1` | Gate 3 target pairs such as offsets `(900, 1480)` can leave an empty feasible jammer set (`RuntimeError` possible on confirmatory). | Added exact `_feasible_gate3_jammers(w_start, t1, t2)` pre-check inside joint `(t1, t2)` sampling in `worlds.py`, rejecting infeasible pairs before uniform conditional jammer sampling; documented conditional feasible-triple law in `PROTOCOL.md`; added unit regression test. |
| `P1-2` | `P1` | `_detect_discrete_peaks` selected any point above `0.25 * k_max` without requiring a local maximum, allowing broad shoulders to generate false peaks. | Upgraded `_detect_discrete_peaks` in `physics.py` to extract genuine discrete local maxima first (collapsing flat plateaus `[i..j]` to midpoint `(i+j)//2`) before threshold & radius-5 NMS; added broad-Gaussian and flat-plateau unit regressions. |
| `P1-3` | `P1` | Pointwise `np.maximum` across targets/interferers in Gates 2 & 3 was nonlinear clipping rather than physical incoherent intensity superposition. | Replaced `np.maximum` with incoherent intensity summation `I / max(1, max I)` in `physics.py` and updated `PROTOCOL.md`. |
| `P1-4` | `P1` | Primary `frozen_k0_chiral` control froze only 3 Weyl channels at `K_0 = 0.25` instead of all 6 channels matching the living initial state. | Updated `h_frozen_k0` in `physics.py` to freeze all 6 channels (`3` Weyl + `3` shifts) at `K_0 = 0.25`, retaining 3-Weyl-only `r_frozen_k0_weyl_only` as a companion diagnostic; aligned `g4_bank_r_gue_vs_frozen_k0` margin proportionally from `0.13` to `0.10` (keeping `24/24` unanimous wins). |
| `P1-5` | `P1` | Several Gate 4 mean-difference margins were enforced in `score.py` without appearing in `PROTOCOL.md`, and Gate 2 heading stated `11` instead of `10` checks. | Synchronized every Gate 4 mean-difference margin (`0.08`, `0.02`, `0.80`, `0.50`, `0.10`) and corrected Gate 2 check count to `10` in `PROTOCOL.md`. |
| `P2-6` | `P2` | Structural blindness prose overstated zero prior knowledge despite the known interior prior `[L + 200, L + 2200)`. | Narrowed wording in `PROTOCOL.md` to "target-independent contiguous integer candidate layout with a known interior prior `[L + 200, L + 2200)`". |
| `P2-7` | `P2` | Unconstrained degree-5 polynomial unfolding had no monotonicity check (`searchsorted` assumes monotone unfolded levels). | Enforced `min_unfolded_diff > 0` in `physics.py` and `score.py`; `DEV --smoke` immediately caught actual non-monotonicity (`-0.3686`) on `q = 83` melted! Replaced `polyfit(deg=5)` with strictly-monotonic smooth macroscopic Gaussian-CDF unfolding (`sigma = 0.12 * (E_max - E_min)`), whose derivative is strictly positive everywhere (`min_unfolded_diff = 0.002395 > 0` on `DEV`). |
| `P2-8` | `P2` | `g4_flux_crossover_ordered` did not explicitly enforce complete 4-point ordering `r(0.0) < r(0.15) < r(0.40) < r(1.0)`. | Enforced strict 4-point ordering plus `r(0.40) > r(0.0) + 0.04` in `score.py` and `PROTOCOL.md`. |
| `P2-9` | `P2` | Lean `receipt.json` `scope` prose omitted the `K != 0` premise on transpose breaking and used looser wording than the formal statements. | Tightened `scope` string in `check.py` (explicit `K != 0`, computational-basis wording, channel-wise wording, constant-count zero characterization) and refreshed `receipt.json` via `check.py --out receipt.json`. |

---

## Round 2 — Final Pre-Run Verification

- **Verbatim Thread Link:** [R-J14 Pre-Run Final Verification (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A980e5bf5-48fb-4359-a8f0-b493aad6bde1%3Adelegate-task%3Arj14-prerun-review-r2-astra-final)
- **Bundle SHA Verified:** `b0006d2f1cffc81229560df37a3dc4aa0d5b7e9d3014d177c069a334c42bdf43`
- **Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 2 non-blocking P2 documentation notes`)
- **Closure:** `9/9` Round 1 findings (`P1-1..P1-5`, `P2-6..P2-9`) verified `CLOSED`.
- **Independent Executions Verified by Referee:**
  - Lean 4 kernel checker (`-B` and `-B -O`): `PASS — 10 declarations, 0 sorry, standard axioms only`.
  - Unit tests (`-B` and `-B -O`): `PASS — 7/7`.
  - `DEV --smoke --workers 4`: `PASS — 4/4 gates, 48/48 checks`.
  - `--print-bundle-sha`: exact match `b0006d2f1cffc81229560df37a3dc4aa0d5b7e9d3014d177c069a334c42bdf43`.
  - Zero confirmatory worlds or primes touched.

### Non-Blocking Round 2 P2 Documentation Notes (Recorded for Post-Run `README.md`)
1. **DEV Prime Reuse (`PROTOCOL.md:15`):** The 6 `DEV` smoke primes `{71, 73, 79, 83, 89, 97}` are shared with `R-J13`'s `DEV` smoke split; **confirmatory prime isolation (`24` unseen primes `503..653`, completely disjoint from all prior experiments and Artin witness ladders) remains 100% intact.**
2. **Unfolding Scope Clarification (`PROTOCOL.md:74,81`):** Nearest-neighbor consecutive gap ratio `<r>` is computed directly on raw sorted middle-80% bulk eigenvalues (as is standard in RMT), while the other three diagnostics (`P(s < 0.25)`, exact Wigner-surmise KS classification, and long-range spectral rigidity `Sigma^2(L = 3.0)`) are computed on the strictly-monotonic Gaussian-CDF unfolded middle-80% bulk spectra (`melted`, `ring_1d`, `living_goe`, `living_gue`), with `min_unfolded_diff > 0` verified across every unfolded spectrum.

Both documentation nuances are preserved transparently here without mutating the approved pre-run bundle (`b0006d2f1cffc81229560df37a3dc4aa0d5b7e9d3014d177c069a334c42bdf43`) and will be restated clearly in post-run `README.md`.
