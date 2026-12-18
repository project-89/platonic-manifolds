# Experiment R-X11 Pre-Run Adversarial Review Trail

**Independent Reviewer:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, cold-start read-only review)  
**Bounded Red-Teaming Protocol:** 2 pre-run rounds (Round 1 full scientific audit → Round 2 verification of R1 fixes + final 3-line P1-04 / P2 cleanup before clean Git lock).  
**Lean 4 Pin:** `Foundation` commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`; `PrimeTower.lean` (`32` declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).

---

## Round 1 Audit Summary (`0 P0 / 7 P1 / 6 P2` → `REVISIONS REQUIRED`)

| ID | Severity | Finding | Resolution |
|---|---|---|---|
| P1-01 | P1 | Constant-mobility interval theorem did not cover the bounded time-dependent soft-start schedule; additive maintenance offset (`1` vs `0` lower limit) undocumented. | Proved `conformal_sl2_living_clr_ascent_on_interval_schedule` in `PrimeTower.lean` for arbitrary bounded nonnegative mobility `0 ≤ η_K(t) ≤ η_max` (`32` verified decls, `0 sorry`, standard axioms only); documented exact additive offset `E * Phi_r(1)` in `PROTOCOL.md` & `prime_tower_proof/README.md`. |
| P1-02 | P1 | Gates 1 and 5 restoration checks were vacuous or hardcoded `restore_state_diff = 0.0`, and compact init renormalized `Q`. | Added `renormalize_init: bool = True` to `run_compact_so` and genuine in-memory NPZ serialization + zero-step restart (`steps=0, renormalize_init=False`) measuring actual max diffs over all state components and capital. |
| P1-03 | P1 | Gate 2 `live_nematic` removed InfoNCE while also raising `γ₂` from `0.25` to `1.0`. | Made `live_nematic` strictly coefficient-matched (`γ₂ = 0.25, γ_d = 0`); added `live_nematic_strong` (`γ₂ = 1.0, γ_d = 0`) as a separately named exploratory competitor. |
| P1-04 | P1 | Gate 3 gave the growing arm hardcoded `I_4` for `×7` while giving frozen `D=4` a random rotation, and ran `D=4->8` unconditionally without wiring `infonce_trig`. | Fitted equal data-derived `SO(4)` quotient operators `R_quot` solely from observed Stage-2 transitions via Procrustes SVD for both arms, and wired genuine branching on `infonce_trig` and `nematic_trig`. |
| P1-05 | P1 | Gate 4 graded `mult_only_no_s` on overall held-out edges (12/17 additive) and passed an unfiltered lie mask. | Graded confirmatory `g4_held_mult_vs_mult_only` strictly on multiplicative held-out edges (`×2, ×3, ×5`), filtered the lie mask consistently, and kept overall accuracy as a separate missing-op diagnostic. |
| P1-06 | P1 | `run_irls_aff` clipped fitted slope `a_k` without recomputing the conditional intercept and did not refit final operators on the returned normalized `x`. | Recomputed exact conditional ridge-regularized intercept given bounded `a_k`, and added a final constrained operator refit against the returned normalized `x`. |
| P1-07 | P1 | Comparing `compact_so8_open` `log|det R|` against affine `λ` was an incommensurate readout contrast; pairwise ordering canceled common shifts in `u_0`. | Replaced the statistical `log|det R|` test with commensurate unseen composite multiplication accuracy `g4_comp_vs_compact_so8` (`×4, ×6, ×9, ×10, ×15, ×25`), kept `log|det R|=0` strictly as a structural readout corollary, and registered direct non-canceling hidden-zero spread (`zero_spread_units`) and integer reconstruction MAE (`n_hat_mae`). |
| P2-01..06 | P2 | Lie suffix ordering & denominator docs; `O(8)` witness & `sl2Mat_det` wording; conformal Huber/Tukey `4K/σ²` curvature match; `×25` composite listing; Gate 6 valid log-ratio count; genuine multiprocessing test. | All six P2 items resolved. |

---

## Round 2 Verification Summary (`0 P0 / 1 P1 / 2 P2`) & Final Pre-Lock Closure

Round 2 independently confirmed **6/7 P1s and 5/6 P2s resolved**, `32/32` Lean declarations passing under `-B -O`, `7/7` unit/invariant tests passing, split/holdout disjointness on `10/10` DEV worlds, independent sign-test recomputation across `38` cases, and `0.0` restoration diffs across Gate 1 & Gate 5 DEV worlds. Three remaining surgical items were fixed immediately before committing the pre-run lock:
1. **P1-04 residual:** Removed the post-inheritance `0.05` Cayley perturbation on `R8_init` in `run.py` and added an explicit runtime guard `assert np.array_equal(R8_init[:, :, :4, :4], R4_init)` verifying bit-identical inherited operator blocks at solver entry.
2. **P2 (Gate 4 error cap):** Removed the silent `min(..., float(W))` caps on `zero_spread_units` and `n_hat_mae` in `run.py` (preserving exact uncapped values; finite fallback `W` applies only if fewer than 3 prime dilations are non-degenerate, declared in `PROTOCOL.md`).
3. **P2 (`prime_tower_proof/README.md` wording):** Narrowed `sl2Mat_det` / `sl2_residual_zero_iff_affApply` description strictly to the upper-triangular `SL(2, R)` matrix and real-line equivalence proved in Lean (noting the transverse `y`-component equivalence follows by elementary algebra).

Per the bounded scientific red-teaming protocol (2-round pre-run cap, zero Lean or core-ODE changes after Round 2), all P0/P1 findings are closed and the experiment is locked at clean Git `HEAD` prior to running any production seed (`400001..400106`).
