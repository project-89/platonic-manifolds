# Experiment R-J3 Pre-Run Adversarial Review Log

Independent cold-start pre-run scientific audit conducted by Codex (`gpt-6.3-astra`, `reasoningEffort: high`) prior to locking the execution `PIN` and unsealing the confirmatory `201..999` activations or extracting the two unseen replication models (`Falcon3-7B-Base`, `Gemma-2-9B`).

## Round 1 — `REVISIONS REQUIRED` (`2 P0 / 4 P1 / 3 P2`)

- **Candidate 18-file `pre_run_bundle_sha256`:** `a55f52a3726a2982404f643cc8e57b0fdd0514ffd457e2d3da00f95b0f662239`
- **Verified unchanged:** Row-vector Affine Weyl order, `so(16)` commutant map, joint + conjugation variational potential and gradients, `SO(D)` Cayley midpoint RK2, Simpson weights, `det = ±1` two-path `O(D)` equivariance (`< 4.1e-15`), zero-leakage train/test splits, `Q_dec_pair10` (`rank = 120/799`, `mod 4` residual `1.28e-15`, `mod 8` residual `0.7084`), and all `13` Lean 4 theorems (`0 sorry`, standard axioms only).
- **Scientific blockers caught & fixed before PIN:**
  1. **P0-1 (`operators.py`):** Conjugation permutation contraction used `bij,jk,bkl,il->b` (`Q A Q`) instead of `bji,jk,bkl,il->b` (`Q^T A Q`), creating spurious significance on independent AR(1) sequences. Fixed to `bji,jk,bkl,il->b` and added AR(1) regression test.
  2. **P0-2 (`operators.py`, `run.py`):** Post-projection label permutation on `Q_dec_pair10`-residualized vectors ignored projection-induced row covariance, rejecting `6/6` pure Gaussian noise panels on `mult-7` and `mult-13`. Replaced inside `operators.py` with `eval_gate3_freedman_lane` (re-projecting `Y^{(pi)} = (I - Q Q^T) (Pi E_red)` before centering, unit-normalizing, and scoring; `B = 3000`, leaving locked R-J2 `geometry.py` untouched).
  3. **P1-1 & P1-2 (`operators.py`):** Fixed-operator pentuple sign-flipping and independent edge-destination shuffling ignored shared-operator estimation variance and shared-vertex `+1` edge overlap (`114/1000` Gaussian false rejects). Replaced with unified within-split whole-vertex permutation (`perm_tr` within `S_tr`, `perm_te` within `S_te`) that preserves the entire arithmetic graph and refits all four Ridge operators from scratch on every permutation (`B = 2000`).
  4. **P1-3 (`score.py`, `PROTOCOL.md`):** Replaced four separate Holm-6 loops on `{8, 7, 11, 13}` with a single strict **Holm-24** adjustment across all `6 x 4 = 24` model-by-modulus tests (`24 / 3001 = 0.0080 < 0.01`).
  5. **P1-4 (`score.py`, `PROTOCOL.md`):** Replaced marginal metric-win counts in Gate 4 (`operator_rival_cauterization` and `random_derange_conj_beats_live_point`) with strict within-pair joint conjunction counts (`>= 3/4` pairs jointly clearing all required inequalities).
  6. **P2-1 / P2-2 / P2-3:** Added `REPO_ROOT` to `sys.path` in `extract_extra.py` and `-m` invocation in `REPLAY.md`; qualified the Kabsch `SO(12)` initialization on `live_point` in `physics.py` and `PROTOCOL.md`; updated comments to exact `67` `x3` training pairs (`333 -> 999`) and `w_op = 0.35`.

## Round 2 — `APPROVED FOR PIN` (`0 P0 / 0 P1 / 2 P2`)

- **Approved 18-file `pre_run_bundle_sha256`:** `969a147db6f9a30b4b0d3b4bea25a505455a6c11c6e92a33fde18d994550a0de`
- **Verified Lean 4 proof (`PlatonicOperatorBridge.lean`):** `24fcc79787397d96ca5a68a871f894a69ff11d6c814eb5759e128bf45a6ef93e` (`13` declarations, `0 sorry`, standard axioms only, Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).
- **Independent Round-2 calibration receipts:**
  - `P0-1`: Max contraction error `3.33e-15`; AR(1) seed 89 `p_conj = 0.8826` (`+1`), `0.0150` (`x2`) — zero spurious pass.
  - `P0-2`: Max reduced-vs-full Gram discrepancy `2.66e-15`; `0/6` pure Gaussian noise passes and `0/6` strong-spelling + noise passes across Holm-24 and Holm-6 (`B = 3000`).
  - `P1-1 / P1-2`: `120` independent Gaussian noise panels (`B = 2000`): Weyl clash `1/120` at `0.01` (`5/120` at `0.05`), target hit `0/120` at `0.01` (`3/120` at `0.05`), held-out `+1` `0/120` at `0.01` (`3/120` at `0.05`), seed 81 `p = 0.4973`.
  - `P1-3 / P1-4`: Holm-24 and Gate-4 joint conjunction scorer verified at both failing and passing boundaries.
  - Offline verification: `14/14` tests PASS under `-B` and `-B -O`; prior locked bundles (`R-J2`, `R-X14`) `100%` untouched; confirmatory activations unopened.

### Non-Blocking P2 Qualifications Recorded for Final Interpretation
- **P2-A (Approximate Freedman–Lane null):** Reduced-Gram re-projection is numerically identical (`2.66e-15`) to full-ambient re-projection and empirically calibrated on both pure noise and strong spelling + noise (`0/6` false passes), while statistically it is an approximate randomization test (`P Pi P Pi^T P != P` in general; trace `577.38` vs `679`). Report as an empirically checked approximate Freedman–Lane randomization test rather than exact finite-sample Gaussian covariance preservation.
- **P2-B (Descriptive transported-operator p-values):** Under independent AR(1) sequences, randomly interleaved train/test integers retain serial dependence so exploratory `p_held_transport_perm` (which does NOT enter the pre-registered verdict) can reject autocorrelated nulls. Keep `held_transport_cos` / `p_held_transport_perm` strictly descriptive.
