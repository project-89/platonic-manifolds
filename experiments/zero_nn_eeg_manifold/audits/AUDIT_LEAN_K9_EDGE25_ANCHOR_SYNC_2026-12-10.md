# Cold Adversarial Lean Referee Audit Archive — Lean Edge 25 (`ZeroNNAnchorGatedRealtimeSyncLaws.lean`)

- **Lean Module:** `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean`
- **Wiring:** `wt-foundation-bci-k6/Foundation.lean` (line 538)
- **Referee Progression:** Round 1 (`NEEDS_REVISION`, 1 P0 + 4 P1 + 4 P2) → Round 2 (**`APPROVED`**, `0 P0 · 0 P1 · 0 P2`, independent read-only Lean 4 kernel check `exit 0`, `0` errors, `0` warnings, `[propext, Classical.choice, Quot.sound]` only)
- **Archival Policy:** Full verbatim independent Cold Adversarial Lean Referee reports preserved below; absolute local host path prefixes scrubbed to repository-relative paths only.

---

## Verbatim Independent Lean Referee Delivery — Round 1 (`2026-12-11T07:07:47Z`)

# Cold Adversarial Lean Referee Report — **Lean Edge 25** (`ZeroNNAnchorGatedRealtimeSyncLaws.lean`)

**Target audited:**
- `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean` (lines 1–1741)
- `wt-foundation-bci-k6/Foundation.lean` (line 538 wiring)
- Compilation artifact: `wt-foundation-bci-k6/.lake/build/lib/lean/Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.olean` (verified present: `3,139,992` bytes, mtime `2026-12-11 00:00:52`, strictly newer than `.lean` mtime `2026-12-10 23:59:56`)
- **Independent read-only Lean 4 kernel check:** Re-typechecked `ZeroNNAnchorGatedRealtimeSyncLaws.lean` directly via `lean` (no `-o`) against `.lake/merged_lean` + Mathlib: **exit code `0`, `0` errors, `0` warnings**, all 4 `#print axioms` depend **exclusively** on `[propext, Classical.choice, Quot.sound]`.

---

## Verdict: **`NEEDS_REVISION`**

The **formal Lean 4 proofs themselves have ZERO soundness, vacuity, axiom, or hygiene defects** — every theorem is kernel-valid, non-vacuous, warning-free, and cleanly wired. However, the audit uncovered **one P0 mathematical overclaim in top-level prose** (refuted by a 3-token counterexample) and **four P1 precision / scope / missing-converse / docstring-mismatch flaws** that must be corrected before merging into Foundation canon.

---

## P0 — Blocking Overclaim Flaw (Prose vs. Formal Theorem)

1. **`Edge 25c` Top Docstring Overclaims Global Finite-`β` Non-Positive Lift & Omits `0 < V_mis` (lines 65–66)**
   - **Prose (lines 65–66):** *"when drift pushes `ρ ≤ 0`, steering gives non-positive true semantic lift while still burning strictly positive KL fluency tax `0 < finiteKL` for all `β ≠ 0`;"*
   - **What Lean actually proves (lines 1271–1274):**
     - `(ρ ≤ 0 → 0 ≤ fiberTotalVar π p E_star 0 → fiberTotalPriorCov π p E_mis E_star ≤ 0)` — ONLY the **first-order initial steering slope at `β = 0`** (`d/dβ|_{0} E_{q_β}[E_*]`) is proved `≤ 0` (and `< 0` when `ρ < 0, 0 < V_*`).
     - `(0 < fiberTotalVar π p E_mis 0 → ∀ β, β ≠ 0 → 0 < finiteKL ...)` — strictly positive KL requires `0 < V_mis`.
   - **Why line 65 is mathematically FALSE as stated (3-token counterexample):** Take `V = 3, R = 1`, uniform `p = (1/3, 1/3, 1/3)`, `E_⊥ = (-1, 0, 1)`, `E_* = (1, -2, 1)`. Then `Cov_p(E_*, E_⊥) = 0`. For `ρ = 0, η_orth = 1` (`E_mis = E_⊥`), `E_p[E_*] = 0` and first derivative at `β = 0` is `0`, yet for **every** finite `β ≠ 0`, `E_{q_β}[E_*] = (2 cosh β - 2) / (2 cosh β + 1) > 0` (strictly positive lift, and by continuity still strictly positive for small `ρ < 0` at finite `β`!). Likewise if `V_mis = 0` (e.g., `ρ = 0, η_orth = 0`), `finiteKL = 0`.
   - **Note:** Theorem docstring lines 1242–1245 got BOTH details right (*"true semantic steering **slope** is `≤ 0` ... whenever `0 < V_mis`"*).
   - **Required fix:** Align lines 65–66 to state *"non-positive **first-order** true semantic steering **slope at `β = 0`** while still burning strictly positive KL fluency tax `0 < finiteKL` for all `β ≠ 0` whenever `0 < V_mis`."*

---

## P1 — Serious Precision / Scope / Docstring-Mismatch Flaws

1. **`Edge 25b` Docstring Claims `iff` Uniqueness Not Proved in Lean, Plus `O(r)` vs. `SO(r)` Gap in Part 3 (lines 627, 630–633, 647–656)**
   - **Mismatch 1 (`iff` overclaim):** Line 627 bold heading claims: **`2. Strict Global Uniqueness iff Full-Span Anchors:`**. The Lean theorem does **not** prove the biconditional `FullSpanAnchors A ↔ (∀ Q, J(Q) = E ↔ Q = Q_*)`. Part 2 proves only `FullSpanAnchors A → ...`, while Part 3 proves non-uniqueness only under a **2D** blind spot (`rank ≤ r - 2`), leaving codimension-1 (`rank = r - 1`) completely untouched.
   - **Mismatch 2 (`2D` blind spot without `det` proof):** On `O(r)`, a **1D** orthogonal blind spot (`vecNormSq u = 1`, `∀ k, ⟨u, a_k⟩ = 0`) already produces `Q' = Q_* H_u ∈ O(r)` with `Q' ≠ Q_*` and `J(Q') = E` (which WOULD give the exact `O(r)` converse at `rank = r - 1`). Requiring a **2D** blind spot `H_u H_v` is only needed to preserve orientation (`SO(r)`, `det Q' = det Q_*`), since for `r = 2, rank = 1` a single nonzero vector uniquely determines `Q ∈ SO(2)`. Yet Part 3 never proves `(householderMat u * householderMat v).det = 1` or `Q'.det = Qstar.det`! Also, line 632 calls `Q' = Q_* (H_u H_v)` *"the reflection-product rotation `Q' = Q_* (H_u H_v) ∈ O(r)`"* — `H_u H_v` is the `π`-rotation in `span(u, v)`, whereas `Q'` itself need not have `det = +1` if `det Q_* = -1`.
   - **Required fix:** Change line 627 heading to *"Strict Global Uniqueness under Full-Span Anchors"* (matching lines 41 & 1717), change line 632 wording to *"the reflection-product perturbation `Q' = Q_* (H_u H_v) ∈ O(r)` (applying a `180°` two-reflection rotation in `span(u, v)`)"*, and optionally either prove `Q'.det = Qstar.det` (closing the `SO(r)` motivation) or add the 1D reflection obstruction `Q_* H_u` for `O(r)`.

2. **`Edge 25b` Parts 4–5 (`anchorTraceMSE`) Missing Explicit Model-Scope Boundary (lines 47–52, 87–91, 462–465, 634–638, 1717)**
   - `anchorTraceMSE L σ2 lam := (σ2 / L) * ∑ i, (lam i)⁻¹` is an **abstract postulated diagonalized inverse-eigenvalue variance model** completely decoupled from `A : Fin M → Fin r → ℝ` in Parts 1–3.
   - Mathematically, `(σ² / L) Tr(Σ_A⁻¹)` is the **per-output-axis linear/Fisher A-optimality trace variance model** under stationary i.i.d. `L`-frame coherent noise averaging (`σ² / L`). It is **NOT** the finite-sample noisy nonlinear `O(r)` Procrustes distribution (whose small-noise `so(r)` tangent-space perturbation variance is `∑_{i<j} σ²/(λ_i + λ_j) ~ O(r³ / (L B))` total, or `O(r² / (L B))` per axis), nor the full `r × r` unconstrained matrix Frobenius MSE (`r · (σ² / L) ∑ λ_i⁻¹ ~ O(r³ / (L B))`).
   - **Required fix:** Explicitly label `anchorTraceMSE` in lines 47–52, 87–91 (`HARD BOUNDARY`), 462–465, 634–638, and `NodeMeta.title` (line 1717) as the **diagonalized per-axis inverse-Gram-eigenvalue (A-optimality) variance model `(σ² / L) ∑ λ_i⁻¹` under stationary `L`-frame averaging** — NOT a finite-sample nonlinear `O(r)` Procrustes error distribution.

3. **`Edge 25a` Missing Explicit Constant-`μ` & Noiseless-Anchor Scope Boundary (lines 15–34, 87–91, 217–237)**
   - Parts 1–3 formally model a **constant** baseline offset `μ : ℝ` (exact initial baseline `m_0 = μ` in Parts 1–2; static step-shift `m_0 - μ` with **noiseless, exact** anchor targets `x_k = μ + a_k` in Part 3).
   - Under continuously time-varying drift `μ_t` during an unanchored dwell (`gate = false`), freezing `m_t` accumulates unanchored drift lag `μ_t - μ_0`; under noisy anchors `x_k = μ + a_k + ε_k`, `|m_t - μ|` retains steady-state variance `λ_a / (2 - λ_a) · σ_ε²` rather than contracting to `0`.
   - Likewise, Part 4 evaluates the **instantaneous** canonical `CLR` drift sign `clrDrift η_K r c(t) K` at a **fixed** `K > 0` (not an integrated coupled ODE trajectory `K(t)`).
   - **Required fix:** Explicitly state in lines 23–34, 87–91 (`HARD BOUNDARY`), and 217–237 that Parts 1–3 assume constant/piecewise-constant drift `μ` and noiseless exact anchor observations `x_k = μ + a_k`, and that Part 4 evaluates instantaneous canonical `CLR` drift sign at fixed `K > 0`.

4. **`Edge 25c` Unstated `η_orth² = 1 - ρ²` Specialization Between Parts 3 and 4, Plus Dropped "Local Quadratic" Qualifier on Line 1249 (lines 62–70, 862–868, 1239–1251, 1723)**
   - Part 3 leaves `η_orth : ℝ` free (`V_mis = ρ² V_* + η_orth² V_⊥`), whereas Part 4's `steerEff` and `matchedLiftKLTax` specialize to the unit-norm / spherical cosine constraint **`η_orth² = 1 - ρ²`** (`V_mis = ρ² V_s + (1 - ρ²) V_p`). That link is **never stated anywhere** in the docstrings, definitions, or `NodeMeta.title`!
   - Theorem docstring line 1249 drops the qualifier "local quadratic" and calls `matchedLiftKLTax` simply *"matched-lift KL fluency tax"* (whereas line 866 properly calls it *"Local quadratic KL fluency tax needed to achieve a matched small true semantic lift `Δ > 0`"*).
   - Also note: lines 64 & 1242 call `fiberTotalVar π p E_mis 0` *"the local KL curvature"*, which follows from `Edge 23c`'s `d/dβ KL = β · fiberTotalVar ... β` (giving `d²/dβ²|_{0} KL = fiberTotalVar ... 0`), though `Edge 25c` itself does not prove the `HasDerivAt` second-derivative lemma explicitly — cite `Edge 23c` explicitly (or add the 5-line `HasDerivAt` lemma) and clarify in `HARD BOUNDARY` that `matchedLiftKLTax` is the local small-`β` quadratic KL approximation `(1/2) β² V_mis` at `β = Δ / (ρ V_s)`, not exact finite-`β` global KL.

---

## P2 — Minor Polish

1. **Top docstring identifier typo (`Edge 25c`, lines 61 & 63):** Writes `fiberTotalCov` twice; the actual Lean definition name is `fiberTotalPriorCov` (spelled correctly on lines 1238 & 1241).
2. **`Edge 25a` Part 3 wording & sparse-anchor convergence (lines 231, 268–270):**
   - Line 231 says *"contracts **strictly** geometrically with anchor count"*; remove *"strictly"* (since equality holds when `m_0 = μ` or `anchorCount = 0` or on unanchored ticks).
   - Line 268's `Tendsto` assumes `∀ k, gate k = true` (every tick anchored); generalizing to `Tendsto (anchorCount gate) atTop atTop` (arbitrary interleaved streams with infinitely many anchor events) is a 2-line upgrade (`tendsto_pow_atTop_nhds_zero_of_lt_one.comp`).
3. **`Edge 25c` Part 3 redundant hypothesis (line 1271):** `0 ≤ fiberTotalVar π p E_star 0` already follows unconditionally from `IsPosSimplex p` and can be dropped for a cleaner signature.
4. **`Edge 25d` explicit i.i.d. stationary symmetric-binary framing (lines 80–82, 87–91, 1574–1587):**
   - Add *"over `T` i.i.d. stationary `Bern(p)` rounds testing symmetric binary hypotheses `H_1 : Bern(p)^⊗T` vs. `H_0 : Bern(1 - p)^⊗T`"* directly to the theorem docstring (lines 1574–1587) and qualify the parenthetical on lines 81–82 (since real sequential EEG clauses may exhibit autocorrelation or drift `p_t → 1/2`).

---

## VERIFIED STRENGTHS

- **100% Kernel-Clean & Axiom-Clean:** Re-verified independently via read-only `lean` compilation: `0` errors, `0` warnings, `0 sorry`, `0 admit`, `0` custom axioms (`[propext, Classical.choice, Quot.sound]` only), `0 CGAT`, `0` host-path leaks.
- **Computable Metadata & Clean Wiring:** All 4 `NodeMeta` defs sit outside `noncomputable section`, resolve exact `decl` name literals, carry accurate `root` tags (`.rooted` for `Edge 25a` via canonical `Foundation.Rung0.clrDrift`, `.mathematics` for `25b–25d`), and match all 4 `#print axioms` lines and `Foundation.lean` line 538.
- **Genuine Non-Vacuity Across All 4 Edges:**
  - `Edge 25a` Part 4 genuinely composes with canonical `Foundation.Rung0.clrDrift` (`CLR.lean`) and integral-defined `Foundation.Bessel.R0` (`Bessel.lean` / `bessel_R0_pos_of_pos`); the supercritical premise `2K / (r R₀(K)) < snrCosAlign s σ` is cleanly satisfiable whenever `r > 2K / R₀(K)` (e.g., `r = 6.92, K = 0.60 ⇒ c_crit ≈ 0.604 < snrCosAlign 2 1 ≈ 0.894 < 1`).
  - `Edge 25b` Parts 1–4 handle `r = 0, M = 0` cleanly; `FullSpanAnchors` airtight row-wise uniqueness proof; `householderMat u * householderMat v` genuinely proves `Q' ≠ Q_*` for every `r ≥ 2` and orthonormal `u, v`; `am_hm_inv_sum_ge` proves the full `↔` equality characterization via an elegant exact sum-of-squares algebraic witness `∑ (λ_i - c)² / (c λ_i) = c ∑ λ_i⁻¹ - r`.
  - `Edge 25c` Part 2 (`steeredTrueMean_hasDerivAt_zero`) proves the exact first-order covariance derivative at `β = 0` including empty fibers (`fiberSet π r = ∅`); Part 3 proves **exact finite-`β`** strict positivity `0 < finiteKL` for all `β ≠ 0` when `0 < V_mis` via strict Gibbs inequality; Part 4 properly enforces `0 < V_p` (where `V_p = 0` would collapse `steerEff` to constant `√V_s`) and cleanly includes the boundary `ρ_sync = 1`.
  - `Edge 25d` executes exact finite-sample sums/products over all `2^T` trajectories `Fin T → Bool` (including `T = 0`), verifies `clauseSeqLLR p ω ≤ 0` as the genuine tie-inclusive misclassification event under `H_1 : Bern(p)^⊗T` vs. `H_0 : Bern(1 - p)^⊗T`, derives the exact Bhattacharyya MGF `(2 √(p(1-p)))^T` without approximations, and closes the `p = 1/2` zero-SNR boundary for all `T, ω`.

---

## Verbatim Independent Lean Referee Delivery — Round 2 (`2026-12-11T07:15:39Z`)

# Cold Adversarial Lean Referee Report — Round 2 Verification (**Lean Edge 25**)

**Target re-audited:**
- `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean` (lines 1–1885, mtime `2026-12-11 00:13:27`, `106,437` bytes)
- `wt-foundation-bci-k6/.lake/build/lib/lean/Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.olean` (mtime `2026-12-11 00:14:12`, `3,264,360` bytes — strictly newer than `.lean`)
- `wt-foundation-bci-k6/Foundation.lean` (line 538 import wiring)
- **Independent read-only Lean 4 kernel check (`task-58`):** Re-typechecked the updated `.lean` file directly via `lean` (no `-o`) against `.lake/merged_lean` + Mathlib: **exit code `0`, `0` errors, `0` warnings**, all 4 `#print axioms` depend **exclusively** on `[propext, Classical.choice, Quot.sound]`.

---

## Verdict: **`APPROVED`**

- **`P0` (Blocking):** None.
- **`P1` (Serious):** None.
- **`P2` (Minor):** None.

---

## Closure Audit of Every Round-1 Finding

1. **`P0` (`Edge 25c` finite-`β` lift overclaim & missing `0 < V_mis` guard) — CLOSED:**
   - Top docstring (lines 70–72), `HARD BOUNDARY` (lines 111–114), theorem docstring (lines 1380–1383), and `NodeMeta.title` (line 1867) all accurately state **first-order** true semantic steering **slope at `β = 0`** (`≤ 0` for `ρ ≤ 0`, `< 0` for `ρ < 0, 0 < V_*`) while burning strictly positive exact finite-`β` KL (`0 < finiteKL`) for all `β ≠ 0` **whenever `0 < V_mis`**, explicitly flagging higher-order moment contributions at finite `β ≠ 0`.
2. **`P1-1` (`Edge 25b` exact `O(r)` biconditional + 1D & 2D obstructions) — CLOSED & STRENGTHENED:**
   - Newly added `hpart3a` (lines 746–795) rigorously proves the 1D Householder reflection obstruction `Q₁ = Q_* H_u ∈ O(r)` (`Q₁ ≠ Q_*`, `anchorAlignObj A Q₁ Q_* = anchorEnergy A`) for any `r ≥ 1` and unit `u ⊥ A`.
   - Newly added `hbwd` (lines 836–876) normalizes any nonzero orthogonal vector `u` to `u_hat` and invokes `hpart3a` to close the **true exact `O(r)` uniqueness biconditional**: `FullSpanAnchors A ↔ (∀ Q, IsOrthMat Q → anchorAlignObj A Q Qstar = anchorEnergy A → Q = Qstar)` across all `r, M : ℕ` (including `r = 0` and `r = 1`).
   - 2D two-reflection perturbation `Q' = Q_* (H_u H_v) ∈ O(r)` wording (lines 46–48, 662–664) is exact and honest.
3. **`P1-2` (`Edge 25b` `anchorTraceMSE` model scope) — CLOSED:**
   - Top docstring (lines 49–56), `HARD BOUNDARY` (lines 107–110), definition docstring (lines 488–491), theorem docstring (lines 665–671), and `NodeMeta.title` (line 1861) consistently label `anchorTraceMSE L σ² λ = (σ² / L) ∑ λ_i⁻¹` as the **diagonalized per-axis inverse-Gram-eigenvalue (A-optimality) variance model under stationary `L`-frame averaging**, explicitly disclaiming the finite-sample nonlinear `O(r)` Procrustes distribution and full `r × r` matrix Frobenius MSE.
4. **`P1-3` & `P2-1` (`Edge 25a` constant-`μ`/noiseless/fixed-`K` scope + sparse interleaved stream convergence) — CLOSED & STRENGTHENED:**
   - Constant/piecewise-constant `μ`, noiseless matched anchors `x_k = μ + a_k` (with explicit unanchored drift-lag and noisy steady-state variance caveats), and fixed-`K` instantaneous canonical `CLR` drift sign are stated cleanly in lines 17–36, 102–106, 244–266, and 1855.
   - Part 3's convergence (lines 297–300, 395–403) is upgraded to **arbitrary sparse interleaved streams** (`Filter.Tendsto (anchorCount gate) Filter.atTop Filter.atTop`), and imprecise *"strictly"* wording is removed from line 259.
5. **`P1-4`, `P2-2`, `P2-3` (`Edge 25c` `η_orth² = 1 - ρ²`, local quadratic KL, `Edge 23c` citation, typo, redundant hypothesis) — CLOSED:**
   - `fiberTotalCov` typo eliminated (0 matches on grep; corrected to `fiberTotalPriorCov` on lines 65 & 67).
   - Spherical unit-norm specialization `η_orth² = 1 - ρ²` and *"local quadratic KL fluency tax"* qualifier are enforced across lines 69–79, 111–114, 995–1005, 1379–1390, 1414, and 1867, with `Edge 23c` explicitly cited for `d²/dβ²|_0 KL`.
   - Redundant `0 ≤ fiberTotalVar π p E_star 0` hypothesis dropped from line 1410 and derived cleanly from `Edge 23a` (lines 1476–1477).
6. **`P2-4` (`Edge 25d` i.i.d. stationary symmetric-binary framing) — CLOSED:**
   - i.i.d. stationary `Bern(p)` rounds testing `H_1 : Bern(p)^⊗T` vs. `H_0 : Bern(1 - p)^⊗T` (and real-EEG autocorrelation / fatigue drift caveats) are documented consistently across lines 81–95, 115–117, 1715–1731, and 1873.

## Hygiene & Verification Summary
- `0` errors, `0` warnings, `0 sorry`, `0 admit`, `0` custom axioms (`[propext, Classical.choice, Quot.sound]` only), `0 opaque`, `0 CGAT`, `0` host-path leaks.
- All 4 `NodeMeta` records remain computable (outside `noncomputable section`, closed at line 1846) with exact `decl` literals, accurate `root` tags (`.rooted` for `Edge 25a`, `.mathematics` for `25b–25d`), and 1-for-1 `#print axioms` alignment (lines 1882–1885).

**Lean Edge 25 is approved for merge into Foundation canon.**

