# Experiment R-J4 Independent Pre-Run Adversarial Review (`REVIEW.md`)

- **Reviewer:** Cold-start read-only Codex (`gpt-6.3-astra`)
- **Final Disposition:** **`APPROVED FOR PIN`** (**`P0: 0 · P1: 0 · P2: 0`**)
- **Verified 15-File `pre_run_bundle_sha256`:** `d9234a03688a79cce4d6ccf7c7ffa4e17120824674449cb026041685595ad10c`
- **Verified `dataset_sha256`:** `4ae3a00ee2d3cfc5246856841d2ee52c75654dfccbeeff83ec63c7d0fc634fe7` (`N = 2,097`, `0` DEV overlap, `63/63` sieve-neutral famous neighbors)
- **Verified Lean 4 Proof (`PlatonicPrimeHorizon.lean`):** `eaf22305ee050beebc8e543ed10f3253d73bc18f402bb436ef4dd191533e45f7` (`10` declarations, `0 sorry`, standard axioms only, Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)

---

## Round-1 Audit (`REVISIONS REQUIRED — P0: 0 · P1: 7 · P2: 3`)

- **P1-1 (Non-vacuous Gaussian calibration & non-constant mod-4):** Upgraded Gaussian calibration to `B = 2000` (`min Holm-6 = 6/2001 = 0.002999 < 0.01`) and replaced constant `n % 4 == 0` with non-constant `n % 4 == 1` (`max residual <= 2.01e-15`).
- **P1-2 (Freedman–Lane observed-vs-null rank equivalence):** Retained full nuisance fit `Y* = Y_hat_iso + R_iso[perm]` in isometric `X` space and zeroed machine-epsilon leverage-1 residual rows (`zero_tol = 1e-9`) in `unit_rows`, closing identity-permutation error to `<= 1.11e-16` across all scales.
- **P1-3 (Unequal-variance quartile cliff calibration):** Replaced raw score exchange with scale-invariant nonparametric DeLong studentized `quartile_cliff_delong_test` (independent 20,000-trial stress checks: `1.10%` and `1.115%` at nominal `1%` under opposing `10×` variance / SD ratios).
- **P1-4 (Narrow-bin magnitude & surface-rule balance):** Rebuilt `dataset.py` with narrow magnitude-bin matching across `D = 4, 5, 6` and round-robin last-digit `{1, 3, 7, 9}` balancing inside `D = 4`, keeping all `16` magnitude and surface-rule balance metrics within `[0.46, 0.54]` (including `D = 4 Q2` `n/1000 + 1[n%10==7]` at `0.5292`).
- **P1-5 (Famous-prime specificity vs leading-digit & small-divisor sieves):** Required all `63/63` `C_famous_near` neighbors to be coprime to `2·3·5·7·11·13 = 30030`, evaluated primary specific memory via Monte Carlo within-pair sign-flip (`P_famous vs C_famous_near`), applied out-of-sample `Q_surf` removal on the famous geometry path, and verified both `leading_digit_1_or_9_control` and `small_divisor_sieve_7_11_13` (plus an independent landmark-local sieve) score exact `0.5000`.
- **P1-6 (Zero co-divisibility inside `C_small` & per-panel preservation):** Enforced strictly pure single-divisor `C_small` (`0` co-divisible items across all `592` items), verified `Q_surf` preservation directly on all `9` pure divisor panels (`>= 0.8137`, floor `0.78`) and pooled (`>= 0.9315`, floor `0.85`), and aligned `D = 3` composites-only anchor to the same `include_last2=True` `Q_surf` basis (`85 × 47`).
- **P1-7 (Scorer intersections, equivalence & custody-gated regimes):** Enforced `d3_strong_both` intersection, both cliff modalities, all `12` D5/D6 survival endpoints + `4` DeLong upper-95% equivalence bounds (`< 0.65`), both geometry & logit Q2 lookup symmetry, custody override, and corroborated sieve classification.
- **P2-8 / P2-9 / P2-10:** Scoped cross-model alignment strictly as shared residual structure beyond `Q_surf` (+ `Q_surf + lead2` ablation), corrected `D = 3` counts (`122/63/22`) and roles in `PROTOCOL.md`, updated Monte Carlo sign-flip wording + `B = 2000` oracle budget, and fixed post-archive `--verify-replay` receipt verification.

## Round-2 Audit (`REVISIONS REQUIRED — P0: 0 · P1: 2 · P2: 1`)

Closed `P1-1, P1-2, P1-3, P1-6, P1-7, P2-8, P2-9, P2-10`; identified remaining `P1-4` (`Q2` surface-rule `0.5420`), `P1-5` (`17/26` `C_famous_near` divisible by `7/11/13`), and `P2` (sign-flip wording & oracle `B = 2000`). All three fixed before Round 3.

## Round-3 Final Verification (`APPROVED FOR PIN — P0: 0 · P1: 0 · P2: 0`)

Independently confirmed `P1-4`, `P1-5`, and `P2` closed, `9/9` unit tests PASS (including Lean 4 kernel check), `63/63` sieve-neutral famous neighbors (`0.5000` oracle & landmark-local sieve), `q2_surfrule = 0.5292`, and exact 15-file `BUNDLE_SHA256 = d9234a03688a79cce4d6ccf7c7ffa4e17120824674449cb026041685595ad10c`.
