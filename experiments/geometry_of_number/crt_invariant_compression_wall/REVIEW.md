# Pre-Run Independent Adversarial Review — Experiment R-J16 (`crt_invariant_compression_wall`)

## Review Record & Audit Routing

- **Initial Routing (Astra, `codex / gpt-6.3-astra`, `reasoningEffort: high`):**
  [R-J16 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A08cd9c27-4d00-47f8-8f30-185cbf4bcaf5%3Adelegate-task%3Arj16-prerun-review-r1-astra)
  - **Disposition:** Review declined on provider policy covering theoretical assessments of composite-ring spectral distinguishability (no files edited, no sealed rings accessed). Policy boundary respected transparently; cold-start independent review routed to Carbon High (`antigravity / gemini-4-carbon`, `thought_level: high`).
- **Round 1 Adversarial Review (Carbon High, `antigravity / gemini-4-carbon`, `thought_level: high`):**
  [R-J16 Pre-Run Adversarial Review (Round 1, Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A08cd9c27-4d00-47f8-8f30-185cbf4bcaf5%3Adelegate-task%3Arj16-prerun-review-r1-carbon)
  - **Disposition:** `REVISIONS REQUIRED` (`0 P0 / 1 P1 / 2 P2`)
  - **Key Catch (`P1-1`):** Identified unreduced `float64` `x * k` phase multiplication in `dft_matrix_exact(n)` (`~2.91e6` / `~1,700` turns on `N = 1711`), whose `libm` `sincos` range-reduction jitter (`1.9e-13..4.5e-13`) split exact wrap-blind mirror degeneracies across the hardcoded `1e-13` cutoff in `consecutive_gap_ratio`, scrambling Gate 4 `fourier` `<r>`.
- **Round 2 Final Pre-Run Verification (Carbon High, `antigravity / gemini-4-carbon`, `thought_level: high`):**
  [R-J16 Pre-Run Final Verification (Round 2, Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ab8feb828-8cd9-47fd-b3ce-271b2a16700f%3Adelegate-task%3Arj16-prerun-review-r2-carbon-final)
  - **Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`, zero open findings).

## Round 1 Closure Table

| Finding | Severity | Closure & Independent Verification |
|---|---|---|
| `P1-1` | `P1` | **Closed.** Reduced `((x * k) % n)` in exact `int64` inside `dft_matrix_exact(n)` (matching Lean `dftMatrix`) and scaled the exact-degeneracy cutoff in `consecutive_gap_ratio` by spectral span (`1e-12 * max(1.0, span)`). `max_fourier_mag_diff` dropped to `8.23e-15` and `fourier` locked onto `AUROC(S_spec) = AUROC(r) = AUROC(k_mean) = 0.5000`. |
| `P2-1` | `P2` | **Closed.** Clarified `ortho_smooth_potential(143, amp=0.1)` in `g1_nyquist_wall_and_smooth_bridge` and explicit smoke thresholds (`>= 0.85` / `>= 0.83`) in `g3_amp0_strong_separation` inside `PROTOCOL.md`. |
| `P2-2` | `P2` | **Closed.** Added `DEV` ring `n = 299` regression test verifying `||F^H F - I||_F <= 1e-12` and `M = 25` `fourier` mirror-degeneracy pair gaps `<= 1e-13`. |

## Pre-Run Verification & Locked Provenance

- **Lean 4 (`check.py` under `-B` and `-B -O`):** `VERIFIED 10 declarations, 0 sorry, standard axioms only` (`Foundation` HEAD `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).
- **Unit Tests (`-B` and `-B -O`):** `5/5 OK`.
- **DEV Smoke (`--smoke --workers 8`, `26` DEV rings):** `4/4` gates, `44/44` checks `PASS`.
- **Locked `pre_run_bundle_sha256`:** `74a5d2c4db77eead677363a0fe65ffafb42ecc483f04a778721dd0ed155f9cf9`
- **Lean Source SHA-256 (`CrtInvariantCompressionWall.lean`):** `3bd73e6eca482426bb5399d44634867955079092537046cf02481e9dcd904fa9`
- **Lean Receipt SHA-256 (`receipt.json`):** `226635afc172641252c2a61e190872e4faf9f8aea1956576e82c3fa8e6adbe3e`
