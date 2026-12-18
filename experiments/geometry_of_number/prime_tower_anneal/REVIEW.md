# Experiment R-X12 Pre-Run Adversarial Review Trail

**Independent Referee:** `gpt-6.3-astra` (`reasoningEffort = xhigh`, cold-start read-only delegates via T3 Code).  
**Protocol:** Bounded 2-round pre-run scientific audit (`Round 1` full audit -> `Round 2` verification of fixes + closure of final reclassification & minor notes). Zero production seeds (`500001..500111`) were touched during review.

---

## Round 1 — Full Pre-Run Adversarial Audit

- **Pre-lock bundle SHA-256 reviewed:** `101a03aadced7cf6ec9f2c0ccab4155640a4adde727dc00f0c045d9989cfe378`
- **Lean source SHA-256:** `af155e1363f47fa1ac8a9a444042ffd98cf6411c53a1daac5297bbd88993ef48`
- **Tally:** `0 P0 · 7 P1 · 3 P2` — Verdict: `REVISIONS REQUIRED`
- **Summary of findings & fixes applied before Round 2:**
  1. **P1.1 (`quotient_shadow_instability_criterion` scope):** Narrowed `PrimeTowerAnneal.lean`, `check.py`, `README.md`, and `PROTOCOL.md` strictly to the sufficient quadratic destabilization bound (`v ≠ 0`, `D_i(K) < γ_d p_C`); removed converse stability inference and full-Hessian claim; registered escape from quotient shadows as an empirical hypothesis (`HYPOTHESIS -> MEASURED`); raised Gate 6 `gd_f_hot` from `3.00` to `5.50`.
  2. **P1.2 (Formal handoff, parity & monotone claims):** Removed stale header reference to `product_bundle_first_law_and_zero_work_release`; narrowed `product_bundle_zero_work_handoff_unit_sphere` to the unit-sphere embedding identity (noting capital continuity is audited numerically in Gate 1); narrowed parity-lift claims to the explicit matrix obstruction and orthogonal embedding; phrased interval theorems as nondecreasing (`MonotoneOn`) capital with zero explicit cooling work; refreshed `receipt.json`.
  3. **P1.3 (Gate 3 shared bond schedule + strictly positive living mobility):** Replaced all `η_K = 0` phases in designated living arms (`run_spawn_product_to_full`, `run_conformal_sl2`, `run_adelic_crystal`) with strictly positive soft-to-full living mobility ramps (`η_K(t) > 0` for all `t >= 0`); unified Gate 3's `(γ_d(t), η_K(t))` schedule bit-identically across `spawn_product_d9`, `spawn_direct_d9`, `frozen_d4`, and `cold_d9`.
  4. **P1.4 (Gate 3 developmental lineage declaration):** Explicitly declared `q_map : V_30 -> V_6` as a developmental-lineage input shared across Gate 3 warm arms (and Gate 1 spawn audit), distinct from the label-free transition-only inputs of Gates 1 (compact/conformal), 2, 4, 5, and 6.
  5. **P1.5 (Zero bond clamping & fail-fast scale bounds):** Replaced `bessel_r0` and `clr_cost_slope` floors with exact `O(K^6)` Taylor series for `K < 1e-4` (smooth & exact down to `K = 1e-200`, zero floor); removed all `np.maximum(..., 1e-12)` clamps across all 4 solvers in `physics.py` with fail-fast positivity checks (`K > 0`) on midpoints and full steps; replaced silent `np.clip(lam_, -20, 20)` with fail-fast `|λ| <= 20` overflow checks.
  6. **P1.6 (Gate 4 compute/annealing parity & R-X11 schedule):** Matched `run_compact_so8_open` to `7000` steps (`R_batch=8`); added matched scale-width cooling to `run_conformal_m_estimator_flow` (`huber`, `tukey`); restored exact historical R-X11 mobility schedule (`0.30*T / 0.20*T, η_K = 0.25`) for `rx11_fixed_sigma`.
  7. **P1.7 (`PROTOCOL.md` vs `score.py` 1-to-1 sync + `spawn_norm`):** Added `spawn_norm <= 1e-12` to Gate 1 (`24` checks; `83` total) and registered all Holm family sizes, `ci95_lo > 0` rules, effect-size margins, normalized balance residual, and Gate 6's canonical prime-product log consistency metric.
  8. **P2.8–P2.10:** Replaced additive seed offsets with SHA-256 purpose-specific `_sub_seed` streams; documented quadrature (`∫_0^K` vs Foundation `∫_1^K`), `γ_2 = g2/N`, and `1e-14` tie tolerance and added stratified clean/corrupt bootstrap for Gate 2's pooled contrast; added production overwrite protection (`--force` required to overwrite archived outputs).

---

## Round 2 — Verification Review & Final Pre-Lock Closure

- **Pre-lock bundle SHA-256 reviewed:** `752ecd4bc13e50d58092b6c13a2615a5c14ff328df9e8f1dd3ed0d656d7aa067`
- **Lean source SHA-256:** `6de70f33edf047f37df54a4ba67ccd810625186da69cfc603e5754b63e5c0df3`
- **Tally:** `0 P0 · 1 P1 · 3 P2` — `9/10` Round 1 findings (`P1.1–P1.5, P1.7, P2.8–P2.10`) **RESOLVED**; `17/17` Lean `-B` & `-B -O` PASS (`0 warnings`); `10/10` unit tests PASS; `18/18` independent finite-difference checks PASS (max norm discrepancy `6.81e-10`); Bessel relative error `<= 3.33e-16`; Gate 3 schedule max diff `0`; Huber/Tukey cooling diff `0`; full-duration adelic unclamped `min K = 1.324e-17 > 0`; `86/86` exact sign-test checks PASS; `83/83` decision rules matched.
- **Referee Disposition:** *"Close the Gate 4 comparison-class discrepancy, record the minor notes, recompute the bundle digest and proceed to the clean lock. No additional broad adversarial round is warranted."*
- **Final pre-lock closure applied before `PIN`:**
  - **R2 P1 (`compact_so8` comparison class):** Reclassified `compact_so8` in `PROTOCOL.md` explicitly as a **compute-matched cross-geometry package comparison** (`7000` steps × `8` restarts, disclosing its distinct `dt = 0.04, T_cool = 98.0` (`35%`) and initial bond mobility `0.009` vs conformal `dt = 0.01, T_cool = 31.5` (`45%`) and `0.0025`).
  - **R2 P2.1 (Gate 1 spawn lineage disclosure):** Extended the `q_map` lineage disclosure in `PROTOCOL.md` to `_worker_gate1_spawn`.
  - **R2 P2.2 (Terminal scale guard):** Added terminal `max|λ| <= 20` and finiteness checks immediately after the RK2 loop in `run_conformal_sl2`, `run_adelic_crystal`, and `run_conformal_m_estimator_flow`.
  - **R2 P2.3 (Formal wording):** Added `v ≠ 0` to `PROTOCOL.md` §1 and removed residual `"strictly autonomously"` wording at `PrimeTowerAnneal.lean:383`, followed by full `-B` and `-B -O` Lean kernel re-verification, `receipt.json` refresh, and `10/10` unit-test re-verification.
