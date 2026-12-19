# Experiment R-X13 Pre-Run Adversarial Review Record

**Reviewer:** Independent cold cross-provider audit (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only).  
**Outcome:** **APPROVED TO LOCK & RUN** after bounded 2-round review (`0 P0`, `0 P1` open).

## Round 1 (`REVISIONS REQUIRED` — `0 P0`, `5 P1`, `4 P2`)

1. **P1.1 — Gate 5 causal-control regression (`physics.py:821`):** `frozen_k` checked only `frozen_k_anneal`, allowing `preserved_k_held` and `scrambled_k_held` to fall through to live CLR. **Fix:** Restored `frozen_k = mode in ("frozen_k_anneal", "preserved_k_held", "scrambled_k_held")` and added `test_gate5_fork_frozen_controls_hold_k_exact` verifying bit-exact `K` preservation on both frozen fork controls and active evolution on `live_fork`.
2. **P1.2 — Formal theorem scope (`PROTOCOL.md`, `prime_tower_equilibrium_proof/README.md`, `check.py`):** Qualified exact hypotheses of `degree_scaled_global_quotient_dominance` (weak `N`-dependence of `Delta_log` and empirical status of `alpha_eq = 0.25` vs the `Z_42` worst-case bound `0.407033`), `adelic_coupled_first_law_pointwise` / `adelic_coupled_interval_pos_and_post_cool_ascent`, `faithful_lie_cauterization_from_separation`, and constructive upper-bound witness scope of `primorial30_minimax_cosine_29_div_59` and `primorial42_minimax_cosine_43_div_85`.
3. **P1.3 — Capital normalization & relative surplus:** Documented the `∫_0^1 Φ_5'(s) ds ≈ 0.8325353744` per-bond offset between Foundation (`1`) and Python (`0`), the relative surplus bound in `clr_resting_surplus_closed_form_bound`, and the compact `γ_2 = g2 / N` mapping.
4. **P1.4 — Complete 91-check specification:** Enumerated all 91 enforced checks, invariant tolerances, `max_abs_lam < 3.0`, all 29 mean-gain floors, multiplier-only/composition endpoints, and `rx12_max_cos - live_max_cos >= 0.10` in `PROTOCOL.md`.
5. **P1.5 — Added-lies corruption convention:** Specified `+20%` / `+25%` added lies and exact contaminated edge fractions `|E_lie|/E` (`14/86`, `31/156`, `45/225`, `24/122`, `37/187`).
6. **P2 notes also addressed:** Unique-mode tie-breaking in `baselines.py:run_transition_table`, historical `beta = 10.0` for `rx11_spawn_d8`, separate IRLS vs RK2 budget disclosure, exact local R-X12 PIN (`e88cc1e`) and archive (`8aa78e9`) commit SHAs, and sequential world RNG vs SHA-256 solver RNG clarification.

## Round 2 (`APPROVED TO LOCK & RUN` — `0 P0`, `0 P1`, `1 P2 doc note`)

- All 5 P1 fixes and 4 P2 notes verified **PASS** (`15/15` Lean 4 declarations under `-B -O`, `0 sorry`, standard axioms only, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`; `9/9` pytest passing; full-length DEV verification of bit-exact frozen fork arrays and active live fork evolution; independent directional finite-difference verification of factor-of-2 shared-bond dissipation to `5.8e-10`).
- **Final P2 doc fix applied before locking `PIN`:** Corrected Gate 6 sector breakdown in `PROTOCOL.md` to `18 / 90` shared, `6 / 32` Archimedean-only, and `13 / 65` finite-only (totaling `37 / 187`).
