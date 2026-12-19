# Experiment R-X14 Pre-Run Bounded Cold Adversarial Review Record

**Independent Referee:** `codex / gpt-6.3-astra (reasoningEffort = xhigh)`, read-only, fresh cold-start context per round (2 rounds max per bounded red-teaming standard).  
**Final Verdict:** **`APPROVED TO LOCK`** (`0 P0 · 0 P1 · 2 non-blocking P2 notes`).  
**Approved `pre_run_bundle_sha256`:** `b3a5957fd85b43f533861ecfcd14fbc78ba8489248b6753aff8214dc30731497` (12 bundle files, bit-identical at execution `PIN`).

---

## Round 1 Summary (`0 P0 · 2 P1 · 3 P2` — `REVISIONS REQUIRED`)

- **Physics, living-lattice controls, seed custody, and statistics:** Passed on the first pass (`6/6` pytest, Gate 1 DEV RK2 refinement ratios `0.252..0.265` with `1.000` prediction agreement and `0` restore error, exact Foundation `K*(5) = 1.4742699694568584` and offset `0.8325353744254747`, zero live clamps, zero prediction leakage, `587` distinct seed IDs).
- **P1.1 (Formal scope vs proved conclusions):** Required qualifying arbitrary-composite claims to **squarefree composites** (`Function.Injective p`) and stating the spherical dimension `d = ∑(p_j - 1)` constructively rather than claiming a dimension-minimality lower bound over arbitrary embeddings.
- **P1.2 (`α = 0.45` interpretation & operational collapse proxy):** Required distinguishing the conditional ideal-witness comparison (`hbulk`, exact true-edge alignment, resting/starved bonds, exact `m`-to-1 multiplicity at every shadow site) from the empirical single-pair collapse proxy (`max_cos >= 0.95`), reporting exact world-specific limiting sufficient `α_crit` values (`0.378369`, `0.407033`, `0.471533`, `0.525074`), and keeping numerical collapse outcomes strictly empirical across all `α`.
- **P2.1–P2.3:** Recommended calibrating Gate 2 as a fresh confirmatory contrast matched to R-X13's observed `R_batch = 8` onset regime (`+9.5 pp`, `12.5%` collapse), explicitly disclosing Gate 5's margin/cutoff relation to R-X13, listing all literal evaluator check keys and DEV seed usage in `PROTOCOL.md`, and adding `README.md`, `REPLAY.md`, and `test_prime_ladder_phase.py` to `BUNDLE_FILES`.

---

## Round 2 Summary (`0 P0 · 0 P1 · 2 Non-Blocking P2 Notes` — `APPROVED TO LOCK`)

- **All Round 1 findings (`P1.1`, `P1.2`, `P2.1`, `P2.2`, `P2.3`) verified RESOLVED.**
- **Lean 4 kernel (`PROVEN (Lean 4)`):** `21` declarations (`11` theorems + `10` lemmas), `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified under both `-B` and `-B -O` against pinned Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.
- **Protocol ↔ Evaluator 1-to-1 structural verification:** `93/93` literal evaluator check keys matched across all 5 gates (`26 / 9 / 29 / 15 / 14`) and Holm families (`4 / 12 / 7 / 6`), `6/6` pytest passed (`2.60s`), `587` distinct seed IDs verified.
- **Non-blocking P2 notes recorded verbatim (not altering execution or bundle hash):**
  - `P2-A`: In `PROTOCOL.md`, the strict endpoint for the `Z_42` conditional ideal-witness sufficient inequality at `α = 0.45` is `ε_max ≈ 0.0172917516`; the rounded display `0.017292` slightly rounds upward (conservative display: `0 < ε < 0.01729175`).
  - `P2-B`: In `PrimeLadderPhase.lean` commentary on Theorem 9 (`beta12_horizon_separation_rx14_ladder_vs_210`), logarithmic scaling refers strictly to maintaining the positive separation gap `Δ_log > 0` in this sufficient comparison (not a universal dynamical impossibility); Theorem 11's shadow premise permits **at least** `m` coincident sites per site, of which exact `m`-to-1 multiplicity is a valid specialization.
