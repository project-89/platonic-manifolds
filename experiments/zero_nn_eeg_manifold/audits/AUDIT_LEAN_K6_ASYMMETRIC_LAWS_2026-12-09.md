# Verbatim Cold Adversarial Formal-Methods Audit Archive — Lean 4 Pilot K6 (`ZeroNNAsymmetricBrainLanguageLaws.lean`)

- **Target:** `foundation/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (15 theorems, `Edges 18a–22c`, `0 sorry`, `0 warnings`, standard axioms `[propext, Classical.choice, Quot.sound]`, committed `e3cca7b64` on `exp/lean-bci-k6-asymmetric-bridge`)
- **Final Verdict:** **APPROVED FOR ADMISSION (`0 P0`, `0 P1`)** after Round 2 verification

---

## Round 1 Audit (Initial Rejection — 2 P0 + 5 P1)

# Cold Adversarial Formal-Methods Audit Report
**Target:** `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (1,103 lines, 15 theorems, Edges 18a–22c)  
**Kernel Verification (read-only `lean` v4.31.0-rc1):** Exit 0, zero warnings, zero `sorry`/`admit`, all 15 `#print axioms` strictly in `[propext, Classical.choice, Quot.sound]`.  
**Admission Verdict:** **REJECT AS-IS — 2 `P0` blocking defects (1 vacuous theorem for all `V ≠ 2`, 1 trivial `L * 0 = 0` tautology) and 5 `P1` substantive tightenings (including 3 unused-hypothesis `have _ :=` linter bypasses and unproven docstring/title claims) must be fixed before admission into `Foundation` or governing Pilot K6.**

---

## `P0` — Blocking Defects (Must Fix Before Commit)

### P0-1. Edge 19c, Conjunct 1 is **vacuously true for EVERY vocabulary size `V ≠ 2`** (`V = 1` and all `V ≥ 3`)
- **Location:** Lines 490–496 (`entropy_gated_forced_slot_protection_and_quadratic_beta_star`).
- **Defect:** The theorem assumes globally `hp : ∀ v, 0 < p v` and `hsum : ∑ v : Fin V, p v = 1` (L491), and then Conjunct 1 assumes:
  ```lean
  p vstar = 1 - ε → p u = ε → 0 < E u - E vstar → ...
  ```
  Because `0 < E u - E vstar` forces `u ≠ vstar`, we have `p vstar + p u = (1 - ε) + ε = 1 = ∑ v : Fin V, p v`. Thus:
  - For `V = 1`: `u = vstar`, contradicting `0 < E u - E vstar` (vacuous).
  - For **every `V ≥ 3`** (including every real language vocabulary): there exists a third token `w ∉ {vstar, u}` with `0 < p w`, giving `1 < p vstar + p u + p w ≤ ∑ v, p v = 1`, **contradiction!**
  - Conjunct 1 is **only satisfiable when `V = 2`**. For all `V ≥ 3`, its hypotheses are contradictory and the obstruction theorem proves nothing.
- **Concrete Fix:** Replace the `V = 2`-only `p vstar = 1 - ε`, `p u = ε` assumptions with the exact universal `iff` threshold (non-vacuous for all `V ≥ 2` and any `p` with `∀ v, 0 < p v`):
  ```lean
  (∀ (vstar u : Fin V) (β : ℝ), 0 < E u - E vstar →
    (gibbsTilt p E β vstar < gibbsTilt p E β u ↔
      Real.log (p vstar / p u) / (E u - E vstar) < β))
  ```
  If you also want an `ε`-parameterized forced-slot corollary that is non-vacuous for all `V ≥ 2`, pair:
  1. **Safe regime** (valid for all `V ≥ 2` with `p vstar ≥ 1 - ε`, `p u ≤ ε`): `β ≤ Real.log ((1 - ε) / ε) / (E u - E vstar) → gibbsTilt p E β u ≤ gibbsTilt p E β vstar`.
  2. **Guaranteed flip** (valid for all `V ≥ 2` with `p vstar ≤ 1 - ε` and `δ ≤ p u` for `0 < δ < ε`, or directly `Real.log (p vstar / p u) / (E u - E vstar) < β`): guarantees `gibbsTilt p E β vstar < gibbsTilt p E β u`.

### P0-2. Edge 21b, Conjunct 1 is a **trivial tautology `(∀ L : ℝ, L * 0 = 0)`** masquerading as the Zero-Support PoE Veto Catastrophe
- **Location:** Lines 715, 720–731 (`poe_zero_support_veto_catastrophe_and_dirichlet_floor_bound`).
- **Defect:** Line 726 states `(∀ L : ℝ, L * 0 = 0)` and line 731 proves it by `fun L => mul_zero L`. It does not mention `V`, `P_LM`, a zero-support token `v_true`, a competing token `v_alt`, an acoustic likelihood vector `L : Fin V → ℝ`, or a normalized Bayes PoE posterior.
- **Concrete Fix:** Define the normalized Bayes PoE posterior:
  ```lean
  noncomputable def poePost {V : ℕ} (L P : Fin V → ℝ) (v : Fin V) : ℝ :=
    (L v * P v) / ∑ w : Fin V, L w * P w
  ```
  Replace `(∀ L : ℝ, L * 0 = 0)` with the actual normalized veto-vs-recovery dichotomy:
  1. **Zero-Support Veto Catastrophe:** For any `L : Fin V → ℝ` (`∀ v, 0 < L v`) and `v_true v_alt : Fin V` with `P_LM v_true = 0` and `0 < P_LM v_alt`, `0 < ∑ w, L w * P_LM w`, `poePost L P_LM v_true = 0`, and `poePost L P_LM v_true < poePost L P_LM v_alt` — regardless of how large `L v_true / L v_alt` is.
  2. **Dirichlet-Floor Uniform Bound & Acoustic Overridability:** Letting `P_ε v := (1 - ε) * P_LM v + ε * P_bg v`, prove `∑ v, P_ε v = 1`, `∀ v, 0 < ε * pmin ∧ ε * pmin ≤ P_ε v ∧ P_ε v ≤ 1`, `∀ v, -Real.log (P_ε v) ≤ -Real.log (ε * pmin)`, AND for any `L` (`∀ v, 0 < L v`) and any `v_true, v_alt`, `L v_alt / (ε * pmin) < L v_true → poePost L P_ε v_alt < poePost L P_ε v_true`.

---

## `P1` — Substantive Tightenings Needed Before Commit

### P1-1. Edge 18b has **linter-bypass `have _ := hpa; have _ := hpb`**, a hardcoded `0 * u.2 j` tautology, and unnormalized tilt ratios
- **Location:** Lines 185–208 (`split_subspace_syntactic_zero_tax_invariance`, specifically L189 and L206–207).
- **Defect:**
  1. Lines 206–207 (`have _ := hpa; have _ := hpb`) exist purely to silence `linter.unusedVariables` because `mul_div_mul_right` + Mathlib's total `Real.log` never use `0 < p_a` or `0 < p_b`.
  2. Line 189 hardcodes `(0 : ℝ) * u.2 j` into `E`, making Conjuncts 1–2 (`E (a_sem, a_syn) = ∑ δ_sem i * a_sem i` and `E (a_sem, a_syn) = E (a_sem, b_syn)`) trivial `simp [E]` reductions rather than a genuine orthogonal-subspace invariance law.
  3. Lines 192–194 compute an unnormalized ratio rather than the normalized Gibbs tilt `gibbsTilt p E β` (or difference of logs `log(p_β a) - log(p_β b) = log p_a - log p_b`).
- **Concrete Fix:** Formulate orthogonality genuinely — e.g., take `δ : (Fin d1 → ℝ) × (Fin d2 → ℝ)` with `hδ_syn : ∀ j, δ.2 j = 0` (or better, an orthogonal projector `P : Matrix (Fin D) (Fin D) ℝ` with `Pᵀ = P`, `P * P = P`, `δ = P *ᵥ v`, `P *ᵥ a = P *ᵥ b`, proving `dotProduct δ a = dotProduct δ b` from `dotProduct (P *ᵥ v) (a - b) = dotProduct v (P *ᵥ (a - b)) = 0`), AND state invariance in terms of log-odds difference `Real.log (p_a * Real.exp (β * E a) / Z) - Real.log (p_b * Real.exp (β * E b) / Z) = Real.log p_a - Real.log p_b` (with `0 < Z`, or directly via `gibbsTilt`), genuinely consuming `hpa` and `hpb` and deleting `have _ := hpa; have _ := hpb`.

### P1-2. Edge 19c, Conjunct 3 claims **"uniquely maximized / uniquely picks `β* = μ/λ`"**, which is false at `varE = 0` and unproven even for `varE > 0`
- **Location:** Lines 488–489 (docstring), 498–501 (theorem), 1026 (`NodeMeta` title).
- **Defect:** Conjunct 3 allows `0 ≤ varE` (when `varE = 0`, `J(β) ≡ 0` for all `β ∈ ℝ`, so `β* = μ/λ` is NOT unique) and only proves the square completion and weak `≤`; it never states or proves uniqueness (nor strict `<` for `β ≠ μ/λ` when `0 < varE`).
- **Concrete Fix:** Add the uniqueness conjunct under `0 < varE`:
  ```lean
  (0 < varE → ∀ β,
    (μ * β * varE - (lam / 2) * β ^ 2 * varE = (μ ^ 2 * varE) / (2 * lam) ↔ β = μ / lam))
  ```
  (or `0 < varE → β ≠ μ / lam → J β < (μ ^ 2 * varE) / (2 * lam)`), and qualify docstring/title with `Var(E) > 0`.

### P1-3. Edge 20c has **unused-hypothesis bypass `have _ := hP`**, unproven uniqueness & convergence claims, and misses the positive floor for `P ≥ 2`
- **Location:** Lines 640–651, 672 (`strike_depression_resource_floor_and_recovery_fixed_point`), 1044 (`NodeMeta` title).
- **Defect:**
  1. Line 672 (`have _ := hP`) silences the unused-variable linter because Nat truncated subtraction makes `0 - 1 = 0 = 1 - 1`, so `P = 0` silently collapses to `P = 1` without `hP : 1 ≤ P` ever being used.
  2. Both docstring (L641: "unique equilibrium fixed point") and `NodeMeta` (L1044: "reaches unique fixed point") claim **uniqueness** and **convergence**, yet L651 only proves existence of one fixed point `r* ∈ [0, 1)`.
  3. The theorem is named `..._resource_floor_...`, yet only proves `0 ≤ rstar` (which equals `0` at `P = 1`) and never proves the strictly positive floor `2 ≤ P → 0 < rstar`.
- **Concrete Fix:**
  - Parameterize by `k : ℕ` silent recovery ticks (cycle period `P = k + 1 ≥ 1`, eliminating truncated `P - 1` and the dead `hP`), OR keep `P` with `hP : 1 ≤ P` and use `hP` via `P = (P - 1) + 1`.
  - Prove **uniqueness**: `∀ x : ℝ, (1 - u) * (1 - q * (1 - x)) = x ↔ x = rstar`.
  - Prove **strict global contraction**: `∀ x : ℝ, |(1 - u) * (1 - q * (1 - x)) - rstar| = ((1 - u) * q) * |x - rstar|` with `0 ≤ (1 - u) * q ∧ (1 - u) * q < 1` (certifying convergence from any initial state).
  - Prove **positive floor** when there is ≥ 1 recovery tick: `2 ≤ P → 0 < rstar` (or `1 ≤ k → 0 < rstar`).

### P1-4. Edge 21a theorem name claims **`lower_perplexity_prior_strictly_lifts_expected_log_odds`**, yet the statement proves only two equalities (zero strict inequalities, no lower-PPL premise, no `L` in Conjunct 2)
- **Location:** Lines 687–712 (`bayes_poe_lower_perplexity_prior_strictly_lifts_expected_log_odds`).
- **Defect:** Neither conjunct contains `<` or `>`, neither assumes `P2` has lower perplexity / KL than `P1`, and Conjunct 2 (`∑ s, Q s * (log (P2 s) - log (P1 s)) = finiteKL Q P1 - finiteKL Q P2`) doesn't even reference `L` or log-odds.
- **Concrete Fix:** Add a third conjunct directly proving the strict lift equivalence connecting lower KL / lower cross-entropy (`PPL(Q, P2) < PPL(Q, P1)`) to strictly positive expected log-posterior gain under `L`:
  ```lean
  (finiteKL Q P2 < finiteKL Q P1 ↔
    0 < ∑ s : Fin S, Q s * (Real.log (L s * P2 s) - Real.log (L s * P1 s)))
  ```
  (and note that for normalized posteriors `(L s * P s) / Z`, Conjunct 1 also holds directly because `Z` cancels in the paired ratio).

### P1-5. Edge 22c, Conjunct 5 trivializes scale invariance with an unbound dummy `N` and is sign-misleading for `c < 0`
- **Location:** Lines 937–938, 947–953 (`bilateral_parity_odd_lateralization_currents_in_so4`).
- **Defect:** Conjunct 5 asserts `(c * Ω i j) / (c * N) = Ω i j / N` for an arbitrary free variable `N ≠ 0` and any `c ≠ 0` (literally cancelling `c / c` via `field_simp`). It never binds `N` to an actual `P_LR`-invariant matrix norm of `Ω`, AND for a true norm `N(Ω) = ‖Ω‖_F`, rescaling `Ω ↦ c • Ω` scales `N(c • Ω) = |c| * N(Ω)`, not `c * N(Ω)` — so for `c < 0`, the linear normalized currents `Ω_{03}/‖Ω‖_F` and `Ω_{12}/‖Ω‖_F` actually flip sign!
- **Concrete Fix:** Define `frobNormSq Ω := (chiralEnergyL Ω + chiralEnergyR Ω) / 2` (or `∑ i, ∑ j, (Ω i j)^2`), prove `frobNormSq (bilateralSwap4 * Ω * bilateralSwap4ᵀ) = frobNormSq Ω` (proving normalization preserves `P_LR`-oddness), and prove scale invariance for `0 < c` (positive amplitude rescaling) with `N := Real.sqrt (frobNormSq Ω)` for the linear currents and `N² := frobNormSq Ω` (valid for all `c ≠ 0`) for the quadratic contrasts.

---

## `P2` — Minor Polish & Epistemic Hygiene

1. **Edge 18a (L84–99):** Very clean and mathematically solid. Optional polish: add the direct global-minimum corollary `∀ w, totalCouplingRisk DL lamSq vB (wienerModeWeight lamSq vB) ≤ totalCouplingRisk DL lamSq vB w`.
2. **Edge 18c (L217–279):** Clean and non-vacuous; all hypotheses used. Optional polish: strengthen mode-count monotonicity (`card_1 ≤ card_M`) to set inclusion `filter_1 ⊆ filter_M` plus strict unlocking `(∃ k ∈ range DL, vM < lamSq k ∧ lamSq k ≤ v1) → card_1 < card_M`.
3. **Edge 19a (L356, L360–365):** Substantive and clean (`HasDerivAt` proofs are solid). Add 2-line `Monotone (gibbsMean p E)` (via `monotone_of_deriv_nonneg`) to make the theorem name `..._monotone_semantic_lift` literal; clarify in docstring that `∑ p = 1` is not required for the stated identities (only for `D_KL ≥ 0`).
4. **Edge 19c, Conjunct 2 (L486–487, L497, L1026):** No entropy `H(p)` or gate function `g(H)` appears in the Lean type — only `β = 0`. Either formalize `β_eff = β_0 * g` with `g = 0`, or qualify the docstring/title as "`β = 0` (e.g., when an entropy gate zeroes `β_eff`) preserves `p_0 = p` and `D_KL = 0`".
5. **Edge 20b (L615–633):** Clean, sound, non-vacuous; however `hE12 : E2 < E1` is only used to derive `0 < E1`. Strengthening Conjunct 2 to `∃ N : ℕ, 1 ≤ N ∧ ∀ n ≥ N, (1 - u) ^ n * E1 < E2` makes `hE12` force `N ≥ 1` and proves persistence below `E2`.
6. **Edge 20c (L649–651):** Prove by induction that `((fun x => (1 - α) * x + α)^[k] r) = 1 - (1 - α)^k * (1 - r)` rather than asserting the closed form `(1 - α)^(P - 1)` directly without linking it to the 1-step recovery map in Conjunct 3.
7. **Edge 21a (L685, L688–696):** Docstring L685 writes `(∑ Q = 1)`, whereas the Lean signature omits `∑ Q = 1` (because `finiteKL` is defined without normalization and `Q s * log(Q s)` cancels term-by-term). Align docstring and signature (note that the algebraic identity holds for any positive `Q`, specializing to true probability KL when `∑ Q = 1`), and optionally state Conjunct 1 for normalized Bayes posteriors.
8. **Edge 21b (L718, L728–730):** Include `0 < ε * pmin` (or `0 < P_ε v`) explicitly in the conclusion to match docstring `P_ε(s) ≥ ε p_min > 0`.
9. **Edge 21c (L747–771):** Sound and clean. Optional polish: add strict inequality when `0 < lam ∧ lam < 1 ∧ p1 ≠ p2` and/or corpus-averaged expected NLL / KL convexity.
10. **Edge 22a & 22b (L846–927, L939, L1068, L1074):** Concrete `bilateralPerm4 = (0↔3)(1↔2)` (`det = +1`) vs `frontalPerm4 = (1↔2)` (`det = -1`) and Hodge-star signs of `chiralEnergyL`/`chiralEnergyR` are 100% exact. Polish:
    - Explicitly define `chiralChi`, add the 1-line universal `SO(4)`-invariant blindness corollary in 22a (`∀ F, (∀ R, Rᵀ * R = 1 → Matrix.det R = 1 → F (R * Ω * Rᵀ) = F Ω) → F (P_LR * Ω * P_LRᵀ) = F Ω`), and include `E_L + E_R` conservation + normalized `χ` flip in 22b.
    - **Hard-Boundary phrasing polish:** Soften `NodeMeta` L1068 (`"proving bilateral L/R MI blindness"`) and docstring L939 (`"cleanly separating Left vs. Right motor imagery"`) to mathematical statements about exact `P_LR`-mirrored skew states `(Ω, P_LR Ω P_LRᵀ)`, keeping biological EEG MI strictly in the empirical boundary.

---

## Clean / Verified Items (Pass)
- **Edges 18a, 18c, 19a, 19b, 20a, 20b, 21c, 22a, 22b:** Core mathematical statements and proofs are sound, non-vacuous, and algebraically/analytically exact (modulo the minor P2 polish notes above).
- **Hard Boundary & Metadata Hygiene:**
  - All 15 `NodeMeta` definitions (L991–1083) have `rung := 0`, `kind := .proven`, `root := .mathematics`, `imports := []`, and match the 15 `theorem` names 1-to-1 via `` ``decl ``.
  - All 15 `#print axioms` checks (L1089–1103) cover all 15 theorems 1-to-1 and verify strictly `[propext, Classical.choice, Quot.sound]` with Lean 4.31.0-rc1.
  - Zero `sorry`, zero `admit`, zero custom axioms, zero retired `CGAT` references, and zero local filesystem path leaks.
- **Admission reminder (outside file):** Module is currently untracked and not yet imported in `Foundation.lean`; after addressing P0/P1 findings, add `import Foundation.Rung0_Substrate.ZeroNNAsymmetricBrainLanguageLaws` to `Foundation.lean` and regenerate `generated/registry.yaml`.

---

## Round 2 Re-Audit (Final Admission — APPROVED, 0 P0, 0 P1)

# Round 2 Cold Adversarial Re-Audit Report
**Target:** `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (1,361 lines, 15 theorems, Edges 18a–22c) + `wt-foundation-bci-k6/Foundation.lean` (L535 import)  
**Kernel Verification (read-only `lean` v4.31.0-rc1):** Exit 0, **zero warnings** (`linter.unusedVariables.analyzeTactics true` active with **zero** `have _ :=` suppressions), zero `sorry`/`admit`, all 15 `#print axioms` strictly in `[propext, Classical.choice, Quot.sound]`.

## Verdict: **APPROVED FOR ADMISSION (`0 P0`, `0 P1`)**

Every Round 1 `P0` and `P1` finding is fully closed, mathematically sound, non-vacuous, and kernel-verified:

| Round 1 Finding | Status | Verification Summary |
|---|---|---|
| **P0-1** (Edge 19c `V ≠ 2` vacuity) | **CLOSED** | L529–535 proves exact universal `iff` threshold `gibbsTilt p E β vstar < gibbsTilt p E β u ↔ Real.log (p vstar / p u) / (E u - E vstar) < β` AND forced-slot safe bound (`1 - ε ≤ p vstar`, `p u ≤ ε`, `β ≤ log((1-ε)/ε)/Δ → gibbsTilt u ≤ gibbsTilt vstar`), both non-vacuous for all `V ≥ 2`. |
| **P0-2** (Edge 21b `L * 0 = 0` tautology) | **CLOSED** | L804 defines normalized `poePost`; L871–945 proves full normalized zero-support veto (`poePost L P_LM v_true = 0 < poePost L P_LM v_alt` for arbitrary `L > 0`), Soft Dirichlet Floor (`∑ P_ε = 1`, `0 < ε * pmin ≤ P_ε v ≤ 1`, NLL ceiling), AND acoustic override (`L v_alt / (ε * pmin) < L v_true → poePost L P_ε v_alt < poePost L P_ε v_true`). |
| **P1-1** (Edge 18b dummy `have _ :=` & `0 * u.2 j`) | **CLOSED** | L188–230 uses genuine symmetric idempotent projector `Pᵀ = P`, `P * P = P`, proves `⟨P v, w - P w⟩ = 0`, `⟨δ, a⟩ = ⟨δ, b⟩` for `P a = P b`, and normalized log-odds invariance genuinely consuming `hpa`, `hpb`, `hZ` (zero `have _ :=`). |
| **P1-2** (Edge 19c Conjunct 3 uniqueness) | **CLOSED** | L541–543 proves exact uniqueness `0 < varE → (J β = μ² varE / (2 lam) ↔ β = μ / lam)`; docstring and `NodeMeta` (L1284) explicitly qualify `Var(E) > 0`. |
| **P1-3** (Edge 20c `have _ := hP`, uniqueness, contraction, floor) | **CLOSED** | L726–795 parameterizes cleanly by `k : ℕ` silent ticks (zero `have _ :=`, zero truncated `P - 1`), proves `(recStep ^[k]) x = 1 - (1 - α)^k (1 - x)` by induction, proves uniqueness `T x = x ↔ x = rstar`, strict positive floor `1 ≤ k → 0 < rstar`, and exact global contraction `|T x - rstar| = ((1 - u) * q) * |x - rstar|` with `(1 - u) * q ∈ [0, 1)`. |
| **P1-4** (Edge 21a missing strict lift) | **CLOSED** | L826–827 adds strict-lift `iff` conjunct `finiteKL Q P2 < finiteKL Q P1 ↔ 0 < ∑ s, Q s * (Real.log (L s * P2 s) - Real.log (L s * P1 s))` and aligns docstring on `Q` weights (L809). |
| **P1-5** (Edge 22c unbound dummy `N` & `c < 0` sign) | **CLOSED** | L1055 defines `frobNormSq4 Ω = (E_L + E_R)/2` (= `∑_{i<j} Ω_{ij}²`, verified exact); L1181–1244 proves `frobNormSq4 Ω' = frobNormSq4 Ω`, positive rescaling (`0 < c`) invariance for `Ω_{03}/√frobNormSq4` and `Ω_{12}/√frobNormSq4`, and nonzero rescaling (`c ≠ 0`) invariance for quadratic contrasts over `frobNormSq4`. |
| **P2 upgrades & Hygiene** | **VERIFIED** | `Monotone (gibbsMean p E)` in 19a (L389); `1 ≤ N ∧ ∀ n ≥ N` in 20b (L685); `chiralChi` + universal `SO(4)`-invariant blindness in 22a (L1074–1077); `E_L + E_R` conservation + `χ ↦ -χ` in 22b (L1119–1125); clean mathematical Hard-Boundary phrasing across all 15 `NodeMeta` entries (L1251–1340); 15/15 1-to-1 match across `theorem` / `NodeMeta` / `#print axioms`; `Foundation.lean` L535 import verified; zero path leaks / zero `CGAT` / zero `have _ :=`. |

### Optional Non-Blocking Micro-Note (`P2`, does not block admission)
- **Edge 21a docstring (L815):** Refers to `∑ Q(s) (log(L(s) P2(s)) - log(L(s) P1(s)))` as "expected joint log-posterior gain" — calling it "expected joint log-likelihood gain" (unnormalized Bayes numerator `L(s) P(s)`) is slightly more exact than "log-posterior", since the Lean formula is already displayed verbatim next to it.

**Admission Sign-Off:** Ready for `lake build`, `gen_views` (`generated/registry.yaml`), and full `bash ci/check.sh` admission into `Foundation`.
