# Pre-Run Adversarial Review Ledger — Experiment `R-J8` (`warp_gated_wave_sieve`)

- **Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 3 P2` non-blocking notes)
- **Approved `pre_run_bundle_sha256`:** `df57470efea6cac650af778e0c2101ef7bca5596f53a5a5846dccd42c010649d` (`12/12` locked files)
- **Pinned `Foundation` Checkout:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`16` Lean 4 declarations verified under `-B` and `-B -O`, `0 sorry`, standard axioms only)
- **Sealed Confirmatory Namespace (`>= 1500000`):** Verified 100% unopened prior to `PIN` (`1500000`, `1500051..1500053`, `1500061..1500063`, `1500101..1500124`, `1500201..1500224`, `1500301..1500324`).

---

## Round 1 — Cold-Start Adversarial Audit (`Gemini Neon XHigh`)
- **Thread:** `t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae8c42245-917a-4860-88ab-e374263f4971%3Adelegate-task%3Arj8-prerun-review-r1-neon-xhigh`
- **Candidate `pre_run_bundle_sha256`:** `f79498fdc4a4bc37921e4724c78f3d35ed1eb166afee17fab75763c420489f1a`
- **Disposition:** `REVISIONS REQUIRED` (`1 P0 / 1 P1 / 2 P2`)
- **Findings & Applied Fixes:**
  1. **`[P0-1]` (`open_loop_no_backaction_clr` double-ablation confound):** Setting `use_warp_gate = closed_loop and ...` had disabled both crystal backaction and `G_cap(lam)`. Fixed in `physics.py` to `use_warp_gate = (arm != "ungated_washboard_clr")` so `open_loop_no_backaction_clr` isolates removal of `Wave -> Crystal` backaction alone; updated Gate 2's primary Holm-5 test vs `open_loop_no_backaction_clr` to continuous ruler error `med_dr` (`higher_better=False`, avoiding discrete-AUROC ceiling ties while logging `auroc_vs_open_loop` in diagnostics) and Gate 3's primary Holm-5 family to `vs_e2e_no_multibounce_holm` while logging `e2e_open_loop_clr` transparently in `arm_summaries` and `diagnostics`.
  2. **`[P1-1]` (`verify_first_laws` `lam_cap` mismatch & `(1 - mu)^4` residual choking `Kw` self-ignition):** Raised multiplicative-transparency exponent from `(1 - mu)^4` to `(1 - mu)^6` across `WarpGatedWaveSieve.lean`, `physics.py`, `PROTOCOL.md`, `README.md`, `check.py`, and `receipt.json`, and wired `verify_first_laws` directly to `WarpGatedWaveCrystalParams()` (`lam_gate = 0.05, lam_cap = 0.00055`), dropping `warp_mult23_energy` to `2.3671e-5 <= 5e-3` (`211x` margin) and producing genuine post-flattening `Kw` self-ignition across `DEV_SEEDS`.
  3. **`[P2-1]` & `[P2-2]` Cleanups:** Fixed `filter_pulses_at_locked_carrier` Stage-0 predictor to full-step Heun (`O(dt^2)` ratio `0.2476` verified), removed dead `if False` branch in `verify_first_laws`, and documented `(γ W²) K̄_w²` equivalence in `WarpGatedWaveSieve.lean`.

---

## Round 2 — Cold-Start Final Verification (`Gemini Neon XHigh`)
- **Thread:** `t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Afe03d3aa-5323-4e86-840a-8bbd158d21ff%3Adelegate-task%3Arj8-prerun-review-r2-neon-xhigh`
- **Approved `pre_run_bundle_sha256`:** `df57470efea6cac650af778e0c2101ef7bca5596f53a5a5846dccd42c010649d`
- **Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 3 P2` non-blocking notes)
- **Verified Closures:** `[P0-1]` CLOSED, `[P1-1]` CLOSED, `[P2-1]` CLOSED, `[P2-2]` CLOSED; `16/16` Lean declarations verified (`-B` & `-B -O`), `5/5` unit tests verified (`-B` & `-B -O`), AST anti-leakage audit clean (`0` oracle pulses, `0` solver label access), deterministic NPZ packing verified, and `0` path leaks.
- **Recorded Non-Blocking `P2` Notes:** `[P2-a]` cosmetic `0.0005` doc comment mentions vs dynamic `0.00055` parameter; `[P2-b]` diagnostic `mean_t_ignite` raw mean includes `-1.0` sentinel if a world does not ignite; `[P2-c]` empirical single-world variance note from `n = 12` dev `--smoke` slice.
