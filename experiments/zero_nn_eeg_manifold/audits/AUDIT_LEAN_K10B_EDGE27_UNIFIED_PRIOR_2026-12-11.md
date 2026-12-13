# Independent Cold Adversarial Lean Referee Audit — `Edge 27a–27c` (R1 → R2 `APPROVED`)

- **Target File:** `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean` (wired at `Foundation.lean:540`)
- **Committed SHA:** `wt-foundation-bci-k6 @ 0d1a5c32b`
- **Referee Subagent:** Independent read-only `research` subagent (`Cold Adversarial Lean Referee Edge 27`, conversation `10157258-15e8-489b-ac90-7be0d6fd4590`)
- **Outcome:** Round 1 `NEEDS_REVISION` (`1 P0 · 5 P1 · 2 P2`) → All remediated → **Round 2 `APPROVED` (`0 P0 · 0 P1 · 1 P2` wording nit fixed before commit; `spine_law_strict 2/2`, `0` errors, `0` warnings, `0 sorry`, `[propext, Classical.choice, Quot.sound]`)**.

---

## Verbatim Round 1 Audit (`NEEDS_REVISION`)

# Cold Adversarial Lean Referee Report — `Edge 27a–27c`

**Files Audited:**
- `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean` (915 lines)
- `wt-foundation-bci-k6/Foundation.lean` (line 540 diff verified clean: single `import` line added)

---

## Verdict: **`NEEDS_REVISION`**

The proofs compile cleanly with standard Lean axioms only (`[propext, Classical.choice, Quot.sound]`), `0 sorry`, `0` custom axioms, and `0` vacuity failures (all premises of `Edge 27a–27c` are simultaneously satisfiable with concrete physical witnesses). However, there is **1 blocking `P0` defect** (`Edge 27c` fails `GenViews`'s `spine_law_strict` audit due to conjunction piggybacking of a non-spine Part 1) and **5 material `P1` defects** (130 lines of canon duplication despite claiming "zero duplication", unlinked `q` in `Edge 27a` Part 4, prose-exceeds-theorem strict-`<` overclaim in `Edge 27c` Part 2, missing non-degeneracy unit-norm/zero-mean property for `scaleDCQuotient` in `Edge 27b` Part 3, and missing `HARD BOUNDARY` scope caveats).

---

## Summary Table

| Category | Count / Status | Details |
|---|---:|---|
| **`P0` (Blocking)** | **1** | `Edge 27c` fails `spine_law_strict` (`spine_conjunction_bundle`, `2/3` conjuncts reach `clrDrift`) |
| **`P1` (Material)** | **5** | 130-line `R0Monotone`/`Edge 26c` duplication; unlinked free `q` in `27a` Part 4; prose-exceeds-theorem strict `<` claim in `27c` Part 2; missing unit-norm/zero-mean & fused-prior link in `27b` Part 3; missing `HARD BOUNDARY` caveat block |
| **`P2` (Polish)** | **2** | Unused `p_prior < 1` hypothesis (`_` at L833) + missing `unusedVariables` option / `#print axioms`; `27c` Part 2 compares `Nat.ceil` upper bounds rather than actual first-crossing times `T_prior ≤ T_raw` |
| **Axioms / `sorry`** | **PASS** | All 3 theorems kernel-checked via `#print axioms`: `[propext, Classical.choice, Quot.sound]` only; `0 sorry`, `0 admit`, `0` custom axioms |
| **Hygiene** | **PASS** | `0` path leaks (`/Users/`, `/home/`, username), `0` retired `CGAT` usage, `Foundation.lean:540` single clean import |
| **`NodeMeta` Computability** | **PASS** | All 3 `node_*` defs & `RegisteredNodes_Edge27` outside `noncomputable section`; `#eval` verified; exact `decl` name matches |
| **Root-Flag (`spine_law_strict`)** | **FAIL (`P0`)** | `27a` (`.mathematics`, `0/4`) PASS; `27b` (`.mathematics`, `0/4`) PASS; **`27c` (`.rooted`, `2/3`) FAILS `spine_law_strict` → `spine_conjunction_bundle`** |
| **Non-Vacuity** | **PASS** | All premises in `27a`, `27b` (incl. `det Q = -1`), and `27c` Parts 2 & 3 verified simultaneously satisfiable with concrete physical witnesses |

---

## Detailed Findings

### Blocking (`P0`)

#### `[P0-1]` `Edge 27c` (`root := .rooted`) fails `spine_law_strict` — Conjunction Piggybacking (`2/3` conjuncts)
- **Lines:** `ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean:758-804`, `903-907`; governance code in `Tools/GenViews.lean:576-642`.
- **Kernel-Verified Evidence:** Running `GenViews.lean`'s exact `stripForalls` + `splitConjuncts` + `reachesSpineLaw` classifier in-memory against the compiled `.olean` outputs:
  ```text
  unified_prior_clr_diffusion_speedup_and_bias_immunity: totalConj=3, reachesCLR_per_conj=[false, true, true]
  ```
- **Why it fails:** Top-level Conjunct 1 (`lines 760-767`, `bhattacharyyaFactor` & `confirmTicksReq` speedup ratio) is pure elementary arithmetic (a 10-line corollary of `Edge 26d` Part 2b) and reaches **zero** constants in `GenViews.spineLawObjects`. `GenViews.classifySemanticTier` (`Tools/GenViews.lean:639-642`) therefore classifies `Edge 27c` as **`spine_conjunction_bundle`**, NOT **`spine_law_strict`**. (By contrast, `Edge 26c` kept all `3/3` top-level conjuncts on `clrTrajClamped`/`clrAdvanceTraj`, putting `confirmTicksReq` in `.mathematics` `Edge 26d`.)
- **Minimal Fix:** Move Part 1 (`lines 760-767`, `807-831`) out of `Edge 27c` into `Edge 27b` (or a dedicated `.mathematics` theorem `Edge 27d`), leaving `Edge 27c` with strictly its genuine `Spine.clr` parts (`2/2` conjuncts reaching `Foundation.Rung0.clrDrift` ⇒ `spine_law_strict`). Do **not** wrap Part 1 under a shared outer `∀` with Part 2 just to game `splitConjuncts`.

---

### Material (`P1`)

#### `[P1-1]` ~130 lines of verbatim duplication of existing `Foundation` canon despite claiming "zero duplication"
- **Lines:** `8-18`, `49-50`, `66-68`, `560-687`, `717-724`, `906`.
- **Details:** The file header claims `"with zero duplication"` and `NodeMeta` L906 claims `"via R0' > 0"`, yet Section 3 re-proves four results already in the compiled `Foundation` canon (and already transitively imported!):
  1. `R0_deriv_pos_of_pos` (`L562-651`, **90 lines**) duplicates `Foundation.Bessel.R0_deriv_pos` (`Foundation/Rung0_Substrate/R0Monotone.lean:187`, already transitively imported via `BesselTuran`).
  2. `R0_strictMonoOn_pos` (`L654-661`, 8 lines) is strictly weaker than `Foundation.Bessel.R0_strictMonoOn : StrictMonoOn R0 (Set.Ici 0)` (`R0Monotone.lean:215`).
  3. `R0_pos_of_pos` (`L664-687`, 24 lines) duplicates `ZeroNNPhaseSpaceBrainManifoldCouplingLaws.bessel_R0_pos_of_pos` (already transitively imported via `ZeroNNClosedLoopPhaseDiffusionLaws`) and `div_pos (I1_pos K hK) (I0_pos K)`.
  4. `private lemma clrTrajClamped_ge_floor` (`L717-724`, 8 lines) duplicates the public `ZeroNNClosedLoopPhaseDiffusionLaws.clrTrajClamped_ge_floor` (`ZeroNNClosedLoopPhaseDiffusionLaws.lean:1318`).
  - Moreover, imports `BesselDeriv`, `BesselFamily`, and `BesselTuran` (`L66-68`) are used **only** inside these duplicated helpers and nowhere else in the file.
- **Note on mathematical validity:** The duplicated proofs themselves (including `intervalIntegral.integral_pos`, `In_recurrence 0`, `I2c_eq`, `clrStepClamped_mono`, `clrTrajClamped_mono_c`) are 100% mathematically airtight; `clrStepClamped_mono` and `clrTrajClamped_mono_c` are genuinely new and should be kept.
- **Minimal Fix:** Replace `L66-68` with `import Foundation.Rung0_Substrate.R0Monotone`; delete `R0_deriv_pos_of_pos`, `R0_strictMonoOn_pos`, `R0_pos_of_pos`, and the private duplicate `clrTrajClamped_ge_floor`; invoke `R0_strictMonoOn`, `bessel_R0_pos_of_pos`, and `ZeroNNClosedLoopPhaseDiffusionLaws.clrTrajClamped_ge_floor` directly. Update docstring `L49-50` and `L906` to credit `R0Monotone.R0_strictMonoOn`.

#### `[P1-2]` `Edge 27a`: Unlinked free `q : ℝ` in Part 4 & pre-expanded affine `rawVoteExpect` / `polRandVoteExpect`
- **Lines:** `95-104`, `268-270`, `271-320`.
- **Verification of substance:**
  - `rawVoteExpect p_pos p_neg σ` faithfully evaluates to `2 p_pos - 1` (`σ = +1`) and `1 - 2 p_neg` (`σ = -1`), and `polRandVoteExpect` faithfully equals `(1/2)(E[ŷ(σ)] - E[ŷ(-σ)])`.
  - `expect_blindSecondMomentStat` (`L142-255`) is a **100% genuine, airtight `2^T` product-space U-statistic proof** over `Fin T → Bool` (NOT fiat).
- **Material Modeling Gap:**
  1. Part 4 (`L287-289`) quantifies over a completely **free, unlinked `q : ℝ`** and never connects `q` to `rawVoteExpect`, `polRandVoteExpect`, `balancedAcc`, or `threshBias` — despite docstring `L269-270` asserting *"(hence `0` at `q = 1/2` and `(2 p_bal - 1)²` under blind polarity-randomized readout!)"* in prose only.
  2. Because `rawVoteExpect` is defined already pre-expanded as `σ * (p_pos + p_neg - 1) + (p_pos - p_neg)`, Parts 1–3 reduce to trivial 3-line `ring` identities extracting the even/odd parts of `a σ + b`, without deriving the marginal single-trial probability from the binary classifier kernel `P(ŷ = +1 | y = +1) = p_pos`, `P(ŷ = -1 | y = -1) = p_neg` and uniform `π ∈ Bool` polarity flips.
- **Minimal Fix:** Define the single-trial probabilities `qRaw p_pos p_neg σ := (1 + rawVoteExpect p_pos p_neg σ) / 2` and `qPolRand p_pos p_neg σ := (1 + polRandVoteExpect p_pos p_neg σ) / 2` (ideally derived from an explicit `Bool × Bool` joint `(π, ŷ)` classifier kernel), and instantiate `expect_blindSecondMomentStat` directly inside `Edge 27a` Part 4 to prove:
  - `E_{qRaw}[blindSecondMomentStat T] = (rawVoteExpect p_pos p_neg σ)²` (`= (threshBias p_pos p_neg)² > 0` at chance `p_pos + p_neg = 1` when `p_pos ≠ p_neg`),
  - `E_{qPolRand}[blindSecondMomentStat T] = (polRandVoteExpect p_pos p_neg σ)²` (`= 0` at chance; `= (2 p_bal - 1)²` when `σ² = 1`),
  - plus PMF nonnegativity `0 ≤ seqVoteProb T (qPolRand p_pos p_neg σ) ω` when `p_pos, p_neg ∈ [0, 1]` and `σ ∈ {-1, +1}`.

#### `[P1-3]` `Edge 27c` Part 2 prose-exceeds-theorem overclaim: strict `<` for `t ≥ 1` claimed in docstring, only `≤` proved
- **Lines:** `54-55` (header) vs. `780-781` (theorem).
- **Details:** Header `L54-55` states: *"gives pointwise trajectory dominance `K_raw(t) ≤ K_prior(t)` **(strictly `<` for `t ≥ 1` above floor)**"*, yet `L780-781` only states and proves weak inequality `≤` (`htraj_le`).
- **Mathematical Check:** Strict `<` for **every** `t ≥ 1` actually holds unconditionally under Part 2's hypotheses! Because `K ↦ (1 - 2η/r)K + η μ_raw R₀(K)` is strictly increasing on `(0, ∞)` and exceeds `K_floor` at `K_floor` (since `δ_raw > 0`), neither `K_raw(t)` nor `K_prior(t)` ever hits the clamp `K_floor` for `t ≥ 1`, so the strict drift lift at `t = 0` propagates inductively to `K_raw(t) < K_prior(t)` for all `t ≥ 1`.
- **Minimal Fix:** Either add `(∀ t : ℕ, 1 ≤ t → clrTrajClamped K_floor η r (fun _ => μ_raw) K0 t < clrTrajClamped K_floor η r (fun _ => μ_prior) K0 t)` to Part 2 (~12 lines of proof), or delete the unproved parenthetical on `L55`.

#### `[P1-4]` `Edge 27b` Part 3: Missing unit-norm / zero-mean non-degeneracy for `scaleDCQuotient` & decoupled `O(D)` identity
- **Lines:** `350-351`, `378-381`, `406-410`, `540-556`.
- **Edge-Case Audit:**
  - Constant vectors (`vecCenter x = 0`, including all `C = 1` vectors): `Real.sqrt (∑ (vecCenter x j)²) = 0`, so Lean's `0 / 0 = 0` makes `scaleDCQuotient (g * x + d) = 0 = scaleDCQuotient x` hold identically (`L552-553`). Algebraically sound.
  - Improper reflections (`det Q = -1`, e.g., `Q = diag(-1, 1, ...)`): `Qᵀ * Q = 1` does not restrict to `SO(D)`, so `dotProduct (Q.mulVec u) (Q.mulVec w) = dotProduct u w` is genuinely non-vacuous for `det Q = -1`.
- **Material Gaps:**
  1. Part 3a (`L406-407`) proves **only** affine invariance `scaleDCQuotient (g * x + d) = scaleDCQuotient x` — a property trivially satisfied by the constant zero function `f ≡ 0`. It never proves that for non-constant `x` (`∃ i j, x i ≠ x j`, hence `C ≥ 2`), `scaleDCQuotient x` actually has **unit norm** (`∑ i, (scaleDCQuotient x i)² = 1`) and **zero mean** (`∑ i, scaleDCQuotient x i = 0`).
  2. Docstring `L380-381` claims `Q` *"preserves fused prior norms and inner-product scores identically"*, whereas Part 3b (`L408-410`) is just a bare 1-line standalone `dotProduct` identity never connected to `invVarWeight` / precision-fused vectors or norms (`u = w`), overlapping with `Edge 25b`/`Edge 26b`/`Edge 26d`.
- **Minimal Fix:** Add `(∑ i, scaleDCQuotient x i = 0) ∧ ((∃ i j, x i ≠ x j) → ∑ i, (scaleDCQuotient x i) ^ 2 = 1)` to Part 3a (~15 lines), and in Part 3b explicitly state equivariance of precision-fused prior vectors `Q.mulVec (∑ m, invVarWeight v m • u m) = ∑ m, invVarWeight v m • Q.mulVec (u m)` alongside norm and inner-product preservation.

#### `[P1-5]` Missing `HARD BOUNDARY` scope-caveat section (standard in `Edge 25` and `Edge 26`)
- **Lines:** `1-61`.
- **Details:** Unlike `Edge 25` (`L97-118`) and `Edge 26` (`L107-134`), `Edge 27` omits an explicit `HARD BOUNDARY (do not round up)` block disclosing its model idealizations:
  - `27a`: stationary i.i.d. trials with fixed `(p_pos, p_neg)`; expectation identity only (no finite-sample tail bound).
  - `27b`: Part 1 assumes independent/uncorrelated and unbiased aligned modalities; Part 2 assumes oracle `(V_n, Δ²)` rather than finite-sample Empirical-Bayes estimates `(V̂_n, Δ̂²)`; Part 3a maps constant / `C = 1` vectors to `0` via `0 / 0 = 0`.
  - `27c`: Parts 2 & 3 analyze **deterministic mean-field** coherence streams `c_t ≡ 𝔼[ĉ_t]`, NOT stochastic fluctuating finite-window U-statistics `ĉ_t = blindSecondMomentStat T ω_t` (which have positive variance at chance `p_bal = 1/2` and can momentarily exceed `4/r`); moreover, `cCritAt r K_lock < μ_raw < 1` requires lattice coordination `r > 2 K_lock / (μ_raw * R₀(K_lock)) > 4 / (2 p_raw - 1)²` (e.g., `r > 112` at `K_lock = 1, p_raw = 0.60`), matching `Edge 26c`'s explicit `r`-regime disclosure.
- **Minimal Fix:** Add a concise `HARD BOUNDARY (do not round up)` section to the module header.

---

### Minor Polish (`P2`)

#### `[P2-1]` Unused hypothesis `p_prior < 1` (`L772`/`L833`), missing `unusedVariables` linter option, and missing `#print axioms`
- **Lines:** `772`, `833`, module header/footer.
- **Details:** `p_prior < 1` (`L772`) is discarded as `_` (`L833`). Either use it to conclude `μ_prior < 1` (confirming physical range `μ_raw < μ_prior < 1`), or document it as a domain guard. Consider adding `set_option linter.unusedVariables.analyzeTactics true` and `#print axioms` footer lines (as in `Edge 26`), and remember to rebuild `Foundation` and run `lake env lean --run Tools/GenViews.lean` before commit (currently `Foundation.olean` and `generated/registry.yaml` / `generated/BRIDGE_AUDIT.md` do not yet reflect `Edge 27`).

#### `[P2-2]` `Edge 27c` Part 2 compares conservative `Nat.ceil` bounds rather than actual crossing times
- **Lines:** `783-786`.
- **Details:** From `htraj_le` (`∀ t, K_raw(t) ≤ K_prior(t)`), it follows in 1 line that `∀ t, K_lock ≤ K_raw(t) → K_lock ≤ K_prior(t)` (hence actual first-commit time `T_first_prior ≤ T_first_raw`, stronger than comparing only conservative `Nat.ceil` upper bounds).

---

## Verified Non-Vacuity & Positive Checks

1. **`Edge 27b` Parts 1 & 2 (SOLID):** Orthogonal sum-of-squares global optimality over all affine combinations `∑ w_m = 1` (`L441-478`), strict dominance for `M ≥ 2` (`L479-497`), strict improvement under `v_new > 0` (`L498-501`), and genuine composition with `Edge 16c`'s `crossHumanShrinkMSE` & `cross_human_prior_shrinkage_exact_crossover` (`L505-539`, adding dual dominance `< Δ²`, harmonic precision identity `(V_n⁻¹ + Δ²⁻¹)⁻¹`, strict negative-transfer crossover, and strict decay of `α*`) are **100% airtight and non-vacuous**.
2. **`Edge 27c` Non-Vacuity Witnesses (VERIFIED):**
   - **Part 2:** `K_floor = 0.1, K0 = 0.2, K_lock = 1.0` (`R₀(1.0) ≈ 0.44639`), `r = 20`, `η = 1 < 10`, `p_raw = 0.85` (`μ_raw = 0.49`), `p_prior = 0.90` (`μ_prior = 0.64`) ⇒ `cCritAt 20 1.0 ≈ 0.2240 < 0.49 < 0.64 < 1`. All premises satisfied simultaneously.
   - **Part 3:** `K_floor = 0.1, K0 = 0.2, K_lock = 1.0`, `r = 10`, `η = 1 < 5`, `p_pos = 0.9, p_neg = 0.1` (`p_pos + p_neg = 1`, `b² = 0.64 ≤ 1`), `σ = ±1` ⇒ `cCritAt 10 1.0 ≈ 0.4480 < 0.64 ≤ 1`. All premises satisfied simultaneously.
3. **Zero Duplication with `Edge 16c` / `Edge 25` / `Edge 26`:** `Edge 27b` genuinely composes `Edge 16c` (`cross_human_prior_shrinkage_exact_crossover`), and `Edge 27c` genuinely composes `Edge 26c`/`Edge 26d` (`clr_crystallization_latch_false_commit_suppression_and_advance`, `foldcore_personal_adaptation_vs_stateless_frozen_readout`); duplication is isolated to the four `R0Monotone` / `Edge 24` / `Edge 26c` helper lemmas flagged in `[P1-1]`.

---

## Verbatim Round 2 Audit (`APPROVED`)

# Cold Adversarial Lean Referee Report (Round 2) — `Edge 27a–27c`

**Files Audited:**
- `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean` (969 lines, freshly typechecked in-memory: `exit 0`, **0 errors, 0 warnings**)
- `wt-foundation-bci-k6/Foundation.lean` (single clean `import` at line 540 verified via `git diff`)

---

## Verdict: **`APPROVED`**

Every Round 1 `P0`, `P1`, and `P2` finding has been independently verified closed directly against the Lean 4 kernel and `GenViews.lean`'s exact `spine_law_strict` algorithm.

---

## Summary Table

| Category | Round 1 → Round 2 | Kernel-Verified Status |
|---|---|---|
| **`P0` (Blocking)** | `1 → 0` | **PASS** — `Edge 27c` now `spine_law_strict (2/2)` |
| **`P1` (Material)** | `5 → 0` | **PASS** — all 5 closed cleanly with zero regressions |
| **`P2` (Non-blocking polish)** | `2 → 1` | 1 tiny wording nit on L773 (`"strictly earlier"` vs. `"no later"`, exact formula already adjacent); optional |
| **Full Typecheck (`lean`)** | **PASS** | `exit 0` in 12s, **0 errors, 0 warnings** (`set_option linter.unusedVariables.analyzeTactics true`) |
| **Axioms / `sorry`** | **PASS** | All 3 theorems kernel-checked via `#print axioms`: `[propext, Classical.choice, Quot.sound]` only; `0 sorry`, `0 admit`, `0` custom axioms |
| **Hygiene** | **PASS** | `0` path leaks (`/Users/`, `/home/`, username), `0` retired `CGAT` usage |
| **`NodeMeta` Computability** | **PASS** | All 3 `node_*` defs & `RegisteredNodes_Edge27` computable outside `noncomputable section`; `#eval` verified; exact `decl` matches |
| **Root-Flag (`GenViews` Audit)** | **PASS** | `27a`: `standalone_mathematics (0/4)` · `27b`: `standalone_mathematics (0/5)` · **`27c`: `spine_law_strict (2/2)`** |

---

## Closure Verification by Finding

1. **`[P0-1]` `spine_law_strict` on `Edge 27c` — CLOSED (Kernel-Verified):**
   Running `GenViews.lean`'s exact `stripForalls` + `splitConjuncts` + `reachesCLR` check against the fresh `.olean` yields:
   ```text
   blind_probe_polarity_randomization_bias_annihilation_and_balanced_signal: totalConj=4, spineConj=0, reachesCLR=[false, false, false, false], tier=standalone_mathematics
   multimodal_precision_fusion_dominance_and_safe_ood_gating: totalConj=5, spineConj=0, reachesCLR=[false, false, false, false, false], tier=standalone_mathematics
   unified_prior_clr_diffusion_speedup_and_bias_immunity: totalConj=2, spineConj=2, reachesCLR=[true, true], tier=spine_law_strict
   ```
   Pure-math `bhattacharyyaFactor`/`confirmTicksReq` speedup ratio was cleanly relocated to `Edge 27b` Part 4 (`root := .mathematics`, `L503-510`, `L683-708`), leaving `Edge 27c` strictly `Spine.clr` (`2/2`).

2. **`[P1-1]` Zero Canon Duplication — CLOSED:**
   `BesselDeriv`/`BesselFamily`/`BesselTuran` imports and all ~130 duplicated lines were deleted. Now imports `Foundation.Rung0_Substrate.R0Monotone` (`L71`) and `ZeroNNPhaseSpaceBrainManifoldCouplingLaws` (`L73`), directly calling `R0_strictMonoOn` (`L723`), `bessel_R0_pos_of_pos` (`L741, L837, L841, L860`), and `ZeroNNClosedLoopPhaseDiffusionLaws.clrTrajClamped_ge_floor` (`L762, L893`).

3. **`[P1-2]` `Edge 27a` Explicit Classifier Kernel + Linked U-Statistic — CLOSED:**
   - `classifierHitProb` (`L108-110`) explicitly encodes `P(ŷ = true | y = true) = p_pos`, `P(ŷ = false | y = false) = p_neg`.
   - `rawVoteExpect` (`L113-114`), `polRandVoteExpect` (`L118-122`, using `(π == σ_b)` as the exact isomorphism `(Bool, ==) ≅ ({±1}, *)`), `qRaw` (`L125-126`), and `qPolRand` (`L130-131`) are all genuinely derived from `classifierHitProb`.
   - Part 4 (`L325-338`, `L366-386`) directly instantiates `expect_blindSecondMomentStat` on both `qRaw` and `qPolRand`, proving valid nonnegative `2^T` product PMFs summing to `1`, exact `(rawVoteExpect)²` (`> 0` at chance when `p_+ ≠ p_-`), and exact `(2 p_bal - 1)²` (`= 0` identically at chance).

4. **`[P1-3]` + `[P2-1]` + `[P2-2]` `Edge 27c` Part 1 Strict Dominance, `μ_prior < 1`, & Crossing Dominance — CLOSED:**
   - Verified `clrUnclamped_strictMono_K` (`L715-729`), `hKf_lift_raw` (`L855-870`, via `cCritAt_strictMonoOn_pos`), and `htraj_lt` (`L871-907`): 100% airtight inductive proof that neither trajectory hits `K_floor` for `t ≥ 1` and `K_raw(t) < K_prior(t)` strictly for EVERY `t ≥ 1`.
   - `p_prior < 1` is now actively used to prove `μ_raw < μ_prior ∧ μ_prior < 1` (`L792, L830-832`).
   - Actual crossing dominance `∀ t, K_lock ≤ K_raw(t) → K_lock ≤ K_prior(t)` added (`L798-799, L908-910`).

5. **`[P1-4]` `Edge 27b` Part 3 Non-Degenerate `scaleDCQuotient` & `O(D)` Fused-Prior Equivariance — CLOSED:**
   - Part 3a (`L491-494, L640-670`) proves exact affine invariance, exact zero mean `∑ i, scaleDCQuotient x i = 0`, and exact unit norm `∑ i, (scaleDCQuotient x i)² = 1` for every non-constant signal (`∃ i j, x i ≠ x j`).
   - Part 3b (`L495-501, L671-682`) defines `fusedPriorVec` (`L407-408`) and proves `O(D)` equivariance `Q.mulVec (fusedPriorVec v u) = fusedPriorVec v (fun m => Q.mulVec (u m))`, fused norm preservation, and fused retrieval inner-product preservation for arbitrary `Qᵀ * Q = 1` (including improper reflections `det Q = -1`).

6. **`[P1-5]` `HARD BOUNDARY` Header Block — CLOSED:**
   `L20-35` clearly and honestly discloses all idealizations across `27a`, `27b`, and `27c` (including stationary i.i.d. expectation-only scope, uncorrelated modalities, oracle `(V_n, Δ²)`, constant-vector `0/0 = 0`, deterministic mean-field `CLR` vs. finite-window U-statistic fluctuations, and the `r > 4 / (2 p_raw - 1)²` coordination regime).

---

## Remaining Non-Blocking Polish (`P2`: 1)

- **`[P2-1]` Minor docstring wording on `L773`:** Line 773 says `"actual crossing is strictly earlier (K_lock ≤ K_raw(t) → K_lock ≤ K_prior(t))"` — in discrete integer ticks `ℕ`, that implication yields `"no later"` (`T_prior ≤ T_raw`, since both can cross on the same tick `t`), which header `L59-60` already states accurately as `"actual crossing-time dominance"`. Non-blocking (the exact formula is printed inline); optional 2-word tweak on next touch, alongside regenerating `generated/registry.yaml` & `generated/BRIDGE_AUDIT.md` via `GenViews` on merge.
