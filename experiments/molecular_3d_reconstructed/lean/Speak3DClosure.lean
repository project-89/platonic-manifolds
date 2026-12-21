import Mathlib

/-!
# M3D-25 (`speak3d01`) · 1D Norm-Preserving Closed-Loop Frame Transport,
  Stereo/Mirror Identical-Transcript Obstruction, Binary Free-Gen Identities & KV-Cache Refinement

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`,
standard axioms `[propext, Classical.choice, Quot.sound]` only):

1. `weighted_blend_norm_le` — Triangle inequality for nonnegative-weighted displacement blends:
   `‖∑ m, w m • δ m‖ ≤ ∑ m, w m * ‖δ m‖`.
2. `gamma_bounds_and_restoration` — For normalized nonnegative weights (`∑ w_m = 1`),
   denominator floor `ε > 0`, cap `γ_max ≥ 1`, and mean radius `r_bar ≥ ε` (guaranteed by
   `∀ m, ‖δ m‖ ≥ ε`), `γ = min (r_bar / max r_hat ε) γ_max` satisfies `1 ≤ γ ≤ γ_max`,
   `‖γ • v_blend‖ = γ * r_hat`, and exact restoration `‖γ • v_blend‖ = r_bar` whenever
   `r_hat ≥ ε` and `r_bar ≤ γ_max * r_hat`.
3. `transport_antisymmetric` — Exact same-state antisymmetry of 1D transported displacement
   `Δh(α, s, γ, v) = (α * s * γ) • v` under dose sign flip (`s ↦ -s`), calibration swap
   (`v ↦ -v`), and exact vanishing at `s = 0`.
4. `positive_scale_rms_cancel` — Exact invariance of homogeneous calibration-RMS normalized
   and symmetrically clipped scalar doses under positive rescaling `a > 0`, plus exact sign
   reversal under `a < 0` (explaining scalar 1D slope-shuffle degeneracy).
5. `equal_dose_equal_transcript` — Induction over any deterministic causal closed-loop
   autoregressive decoder proving equal initial prefix and equal scalar dose imply identical
   generated transcripts at every horizon `T` and identical downstream parser verdicts.
6. `blind_stereo_and_mirror_obstruction` — Exact identical-transcript obstruction for both
   stereo-blind 2D graph functionals on stereoisomer pairs and reflection-even (`E(3)`)
   functionals on exact mirror pairs `(x, J x)`, plus exact reflection-parity decomposition.
7. `binary_pair_disc_identity` — Exact algebraic identity `D = A + (1 - P) / 2` linking binary
   free-generation pair discrimination `D`, unconditional exact accuracy `A`, and clean parsed
   coverage `P` (pointwise over all 16 verdict pairs and averaged over any finite panel), plus
   exact witness `(neg, conflict) ↦ D = 3/4, both_correct = 0`.
8. `partner_exchange_complement` — Exact offline partner-exchange complementarity
   `D(z₊, z₋) = 1 - D(z₋, z₊)` and constant-prediction ceiling `D(c, c) = 1/2`,
   `both_correct(c, c) = 0`.
9. `cached_prefix_refinement` — Induction proving exact bit-for-bit transcript equivalence
   between full-prefix uncached decoding and KV-cached incremental decoding under explicit
   causal cache-refinement assumptions.

HARD BOUNDARY:
- These theorems prove their exact mathematical statements under stated premises. They do NOT
  certify RDKit conformer quality, CUDA BF16 floating-point rounding equality, or empirical
  LLM steering accuracy.
-/

namespace M3D25.Speak3DClosure

open Finset
open scoped BigOperators

/-! ## 1–3. 1D Minkowski Norm Restoration & Transport Antisymmetry -/

/-- **Theorem 1 (`weighted_blend_norm_le`).**
Triangle inequality for any nonnegative-weighted linear blend of vectors in a real normed space. -/
theorem weighted_blend_norm_le {M : ℕ} {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (w : Fin M → ℝ) (hw : ∀ m, 0 ≤ w m) (δ : Fin M → E) :
    ‖∑ m : Fin M, w m • δ m‖ ≤ ∑ m : Fin M, w m * ‖δ m‖ := by
  calc
    ‖∑ m : Fin M, w m • δ m‖ ≤ ∑ m : Fin M, ‖w m • δ m‖ := norm_sum_le _ _
    _ = ∑ m : Fin M, w m * ‖δ m‖ := by
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [norm_smul, Real.norm_of_nonneg (hw m)]

/-- Mean weighted radius `r_bar` is at least `r_floor` when weights form a simplex and every
component satisfies `‖δ m‖ ≥ r_floor`. -/
lemma mean_radius_ge_floor {M : ℕ} {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (w : Fin M → ℝ) (hw : ∀ m, 0 ≤ w m) (hsum : ∑ m : Fin M, w m = 1)
    (δ : Fin M → E) (r_floor : ℝ) (hfloor : ∀ m, r_floor ≤ ‖δ m‖) :
    r_floor ≤ ∑ m : Fin M, w m * ‖δ m‖ := by
  calc
    r_floor = (∑ m : Fin M, w m) * r_floor := by rw [hsum, one_mul]
    _ = ∑ m : Fin M, w m * r_floor := by rw [Finset.sum_mul]
    _ ≤ ∑ m : Fin M, w m * ‖δ m‖ :=
      Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_left (hfloor m) (hw m)

/-- **Theorem 2 (`gamma_bounds_and_restoration`).**
Calibration-only Minkowski norm-restoration factor `γ = min (r_bar / max r_hat ε) γ_max` satisfies:
(i) `1 ≤ γ ≤ γ_max` whenever `r_bar ≥ ε > 0` and `γ_max ≥ 1`;
(ii) `‖γ • v_blend‖ = γ * r_hat`;
(iii) in the uncapped, above-floor regime (`ε ≤ r_hat` and `r_bar ≤ γ_max * r_hat`), exact
restoration `‖γ • v_blend‖ = r_bar` holds identically. -/
theorem gamma_bounds_and_restoration {M : ℕ} {E : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (w : Fin M → ℝ) (hw : ∀ m, 0 ≤ w m) (δ : Fin M → E)
    (ε γ_max : ℝ) (hε : 0 < ε) (hγmax : 1 ≤ γ_max)
    (hrbar_ge : ε ≤ ∑ m : Fin M, w m * ‖δ m‖) :
    let v_blend := ∑ m : Fin M, w m • δ m
    let r_bar := ∑ m : Fin M, w m * ‖δ m‖
    let r_hat := ‖v_blend‖
    let γ := min (r_bar / max r_hat ε) γ_max
    (1 ≤ γ ∧ γ ≤ γ_max) ∧
    ‖γ • v_blend‖ = γ * r_hat ∧
    (ε ≤ r_hat → r_bar ≤ γ_max * r_hat → ‖γ • v_blend‖ = r_bar) := by
  intro v_blend r_bar r_hat γ
  have htri : r_hat ≤ r_bar := weighted_blend_norm_le w hw δ
  have hden_pos : 0 < max r_hat ε := lt_of_lt_of_le hε (le_max_right _ _)
  have hden_le : max r_hat ε ≤ r_bar := max_le htri hrbar_ge
  have hratio_ge_one : 1 ≤ r_bar / max r_hat ε := (one_le_div hden_pos).2 hden_le
  have hγ_ge_one : 1 ≤ γ := le_min hratio_ge_one hγmax
  have hγ_le_max : γ ≤ γ_max := min_le_right _ _
  have hγ_nonneg : 0 ≤ γ := le_trans zero_le_one hγ_ge_one
  have hnorm : ‖γ • v_blend‖ = γ * r_hat := by
    rw [norm_smul, Real.norm_of_nonneg hγ_nonneg]
  refine ⟨⟨hγ_ge_one, hγ_le_max⟩, hnorm, ?_⟩
  intro hhat_ge huncapped
  have hmax_eq : max r_hat ε = r_hat := max_eq_left hhat_ge
  have hhat_pos : 0 < r_hat := lt_of_lt_of_le hε hhat_ge
  have hratio_le : r_bar / max r_hat ε ≤ γ_max := by
    rw [hmax_eq]
    exact (div_le_iff₀ hhat_pos).2 huncapped
  have hγ_eq : γ = r_bar / r_hat := by
    change min (r_bar / max r_hat ε) γ_max = r_bar / r_hat
    rw [min_eq_left hratio_le, hmax_eq]
  rw [hnorm, hγ_eq, div_mul_cancel₀ _ (ne_of_gt hhat_pos)]

/-- 1D transported hidden-state displacement at fixed pre-intervention state. -/
def transport1D {E : Type*} [AddCommGroup E] [Module ℝ E]
    (α s γ : ℝ) (v : E) : E :=
  (α * s * γ) • v

/-- **Theorem 3 (`transport_antisymmetric`).**
At an identical pre-intervention state `(γ, v)`, the 1D transported displacement is strictly
antisymmetric under both dose negation (`s ↦ -s`) and calibration-direction negation (`v ↦ -v`),
and vanishes identically at `s = 0`. -/
theorem transport_antisymmetric {E : Type*} [AddCommGroup E] [Module ℝ E]
    (α s γ : ℝ) (v : E) :
    transport1D α (-s) γ v = -transport1D α s γ v ∧
    transport1D α s γ (-v) = -transport1D α s γ v ∧
    transport1D α 0 γ v = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold transport1D
    have h : α * (-s) * γ = -(α * s * γ) := by ring
    rw [h, neg_smul]
  · unfold transport1D
    rw [smul_neg]
  · unfold transport1D
    simp

/-! ## 4. Positive-Scale RMS Cancellation & Scalar Slope-Shuffle Degeneracy -/

noncomputable def rms {N : ℕ} (g : Fin N → ℝ) : ℝ :=
  Real.sqrt ((∑ i : Fin N, (g i) ^ 2) / (N : ℝ))

def clipSym (B x : ℝ) : ℝ :=
  max (-B) (min B x)

private lemma rms_scale {N : ℕ} (a : ℝ) (g : Fin N → ℝ) :
    rms (fun i => a * g i) = |a| * rms g := by
  unfold rms
  have hsum : (∑ i : Fin N, (a * g i) ^ 2) / (N : ℝ) =
      a ^ 2 * ((∑ i : Fin N, (g i) ^ 2) / (N : ℝ)) := by
    have h1 : ∑ i : Fin N, (a * g i) ^ 2 = a ^ 2 * ∑ i : Fin N, (g i) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [h1, mul_div_assoc]
  rw [hsum, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

/-- **Theorem 4 (`positive_scale_rms_cancel`).**
For any scalar linear readout `f(x) = a * g(x)` with zero intercept:
(i) any positive scalar `a > 0` cancels identically under calibration RMS normalization and
    symmetric clipping `clipSym B`;
(ii) any negative scalar `a < 0` produces the exact negative normalized dose (explaining why
    scalar 1D calibration-label shuffles collapse to `±s(x)`). -/
theorem positive_scale_rms_cancel {N : ℕ} (g_cal : Fin N → ℝ) (g_q B : ℝ) :
    (∀ a : ℝ, 0 < a →
      (a * g_q) / rms (fun i => a * g_cal i) = g_q / rms g_cal ∧
      clipSym B ((a * g_q) / rms (fun i => a * g_cal i)) = clipSym B (g_q / rms g_cal)) ∧
    (∀ a : ℝ, a < 0 →
      (a * g_q) / rms (fun i => a * g_cal i) = -(g_q / rms g_cal)) := by
  refine ⟨?_, ?_⟩
  · intro a ha
    have habs : |a| = a := abs_of_pos ha
    have h1 : (a * g_q) / rms (fun i => a * g_cal i) = g_q / rms g_cal := by
      rw [rms_scale, habs, mul_div_mul_left _ _ (ne_of_gt ha)]
    exact ⟨h1, by rw [h1]⟩
  · intro a ha
    have habs : |a| = -a := abs_of_neg ha
    have hne : a ≠ 0 := ne_of_lt ha
    rw [rms_scale, habs]
    have hden : -a * rms g_cal = a * (-rms g_cal) := by ring
    rw [hden, mul_div_mul_left _ _ hne, div_neg]

/-! ## 5–6. Deterministic Closed-Loop Decoding & Stereo/Mirror Identical-Transcript Obstruction -/

/-- Deterministic closed-loop greedy autoregressive decoder of horizon `T` steps. -/
def greedyDecode {Tok Dose : Type*} (step : List Tok → Dose → Tok)
    (prompt : List Tok) (s : Dose) : ℕ → List Tok
  | 0 => []
  | T + 1 =>
    let gen := greedyDecode step prompt s T
    gen ++ [step (prompt ++ gen) s]

/-- **Theorem 5 (`equal_dose_equal_transcript`).**
If two inputs receive equal scalar dose `s₁ = s₂` under the same initial prompt and deterministic
closed-loop decoder, their generated token transcripts are identical at every horizon `T` and any
deterministic downstream parser returns identical verdicts. -/
theorem equal_dose_equal_transcript {Tok Dose Verdict : Type*}
    (step : List Tok → Dose → Tok) (parse : List Tok → Verdict)
    (prompt : List Tok) (s₁ s₂ : Dose) (hs : s₁ = s₂) (T : ℕ) :
    greedyDecode step prompt s₁ T = greedyDecode step prompt s₂ T ∧
    parse (greedyDecode step prompt s₁ T) = parse (greedyDecode step prompt s₂ T) := by
  have htr : greedyDecode step prompt s₁ T = greedyDecode step prompt s₂ T := by
    subst hs
    rfl
  exact ⟨htr, congrArg parse htr⟩

/-- **Theorem 6 (`blind_stereo_and_mirror_obstruction`).**
(i) Any stereo-blind feature factoring through 2D graph connectivity `g2d` produces identical doses
    and identical closed-loop transcripts on any stereoisomer pair (`g2d m₋ = g2d m₊`);
(ii) For any reflection involution `J` (`J (J x) = x`), any feature `f : Mol → ℝ` decomposes
    uniquely into `J`-even `f⁺(x) = (f(x) + f(J x)) / 2` and `J`-odd `f⁻(x) = (f(x) - f(J x)) / 2`,
    and any `J`-even (mirror-blind) dose map produces identical closed-loop transcripts on every
    exact mirror pair `(x, J x)`. -/
theorem blind_stereo_and_mirror_obstruction
    {Mol Graph Tok Verdict : Type*}
    (step : List Tok → ℝ → Tok) (parse : List Tok → Verdict)
    (prompt : List Tok) (T : ℕ) :
    (∀ (g2d : Mol → Graph) (h : Graph → ℝ) (m₁ m₂ : Mol),
      g2d m₁ = g2d m₂ →
      greedyDecode step prompt (h (g2d m₁)) T = greedyDecode step prompt (h (g2d m₂)) T ∧
      parse (greedyDecode step prompt (h (g2d m₁)) T) =
        parse (greedyDecode step prompt (h (g2d m₂)) T)) ∧
    (∀ (J : Mol → Mol), (∀ x, J (J x) = x) → ∀ (f : Mol → ℝ) (x : Mol),
      let f_even := fun y => (f y + f (J y)) / 2
      let f_odd := fun y => (f y - f (J y)) / 2
      f x = f_even x + f_odd x ∧
      f_even (J x) = f_even x ∧
      f_odd (J x) = -f_odd x ∧
      greedyDecode step prompt (f_even (J x)) T = greedyDecode step prompt (f_even x) T) := by
  refine ⟨?_, ?_⟩
  · intro g2d h m₁ m₂ hsame
    exact equal_dose_equal_transcript step parse prompt (h (g2d m₁)) (h (g2d m₂))
      (congrArg h hsame) T
  · intro J hJ f x f_even f_odd
    have hsum : f x = f_even x + f_odd x := by
      dsimp [f_even, f_odd]
      ring
    have heven : f_even (J x) = f_even x := by
      dsimp [f_even]
      rw [hJ x]
      ring
    have hodd : f_odd (J x) = -f_odd x := by
      dsimp [f_odd]
      rw [hJ x]
      ring
    have htr : greedyDecode step prompt (f_even (J x)) T =
        greedyDecode step prompt (f_even x) T :=
      (equal_dose_equal_transcript step parse prompt _ _ heven T).1
    exact ⟨hsum, heven, hodd, htr⟩

/-! ## 7–8. Binary Free-Generation Scoring Identities & Partner-Exchange Complementarity -/

inductive BinVerdict
  | neg
  | pos
  | none
  | conflict
  deriving DecidableEq

def verdictVal : BinVerdict → ℝ
  | .neg => -1
  | .pos => 1
  | .none => 0
  | .conflict => 0

noncomputable def pairDisc (z_neg z_pos : BinVerdict) : ℝ :=
  (1 : ℝ) / 2 + (verdictVal z_pos - verdictVal z_neg) / 4

noncomputable def exactAcc (z_neg z_pos : BinVerdict) : ℝ :=
  ((if z_neg = .neg then (1 : ℝ) else 0) + (if z_pos = .pos then (1 : ℝ) else 0)) / 2

noncomputable def parsedCov (z_neg z_pos : BinVerdict) : ℝ :=
  ((if z_neg = .neg ∨ z_neg = .pos then (1 : ℝ) else 0) +
   (if z_pos = .neg ∨ z_pos = .pos then (1 : ℝ) else 0)) / 2

def bothCorrect (z_neg z_pos : BinVerdict) : ℝ :=
  if z_neg = .neg ∧ z_pos = .pos then 1 else 0

/-- **Theorem 7 (`binary_pair_disc_identity`).**
(i) Pointwise over all 16 pairs `(z_neg, z_pos)`, `pairDisc = exactAcc + (1 - parsedCov) / 2`;
(ii) Dataset-averaged over any finite index set `S : Finset ι` (`S.Nonempty`), the exact mean
     identity holds identically;
(iii) Witness: `(neg, conflict)` yields `pairDisc = 3/4` despite `bothCorrect = 0`. -/
theorem binary_pair_disc_identity :
    (∀ z_neg z_pos : BinVerdict,
      pairDisc z_neg z_pos = exactAcc z_neg z_pos + (1 - parsedCov z_neg z_pos) / 2) ∧
    (pairDisc .neg .conflict = 3 / 4 ∧ bothCorrect .neg .conflict = 0) ∧
    (∀ {ι : Type*} (S : Finset ι), S.Nonempty → ∀ (z_neg z_pos : ι → BinVerdict),
      (∑ i ∈ S, pairDisc (z_neg i) (z_pos i)) / (S.card : ℝ) =
      (∑ i ∈ S, exactAcc (z_neg i) (z_pos i)) / (S.card : ℝ) +
        (1 - (∑ i ∈ S, parsedCov (z_neg i) (z_pos i)) / (S.card : ℝ)) / 2) := by
  have hpt : ∀ z_neg z_pos : BinVerdict,
      pairDisc z_neg z_pos = exactAcc z_neg z_pos + (1 - parsedCov z_neg z_pos) / 2 := by
    intro a b
    cases a <;> cases b <;> simp [pairDisc, exactAcc, parsedCov, verdictVal] <;> norm_num
  refine ⟨hpt, ?_, ?_⟩
  · simp [pairDisc, bothCorrect, verdictVal]
    norm_num
  · intro ι S hS z_neg z_pos
    have hcard : (S.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hS)
    have hsum : ∑ i ∈ S, pairDisc (z_neg i) (z_pos i) =
        ∑ i ∈ S, exactAcc (z_neg i) (z_pos i) +
          ((S.card : ℝ) - ∑ i ∈ S, parsedCov (z_neg i) (z_pos i)) / 2 := by
      calc
        ∑ i ∈ S, pairDisc (z_neg i) (z_pos i)
            = ∑ i ∈ S, (exactAcc (z_neg i) (z_pos i) + (1 - parsedCov (z_neg i) (z_pos i)) / 2) :=
              Finset.sum_congr rfl fun i _ => hpt (z_neg i) (z_pos i)
        _ = (∑ i ∈ S, exactAcc (z_neg i) (z_pos i)) +
              ∑ i ∈ S, (1 - parsedCov (z_neg i) (z_pos i)) / 2 := Finset.sum_add_distrib
        _ = (∑ i ∈ S, exactAcc (z_neg i) (z_pos i)) +
              (∑ i ∈ S, (1 - parsedCov (z_neg i) (z_pos i))) / 2 := by
              rw [Finset.sum_div]
        _ = (∑ i ∈ S, exactAcc (z_neg i) (z_pos i)) +
              ((S.card : ℝ) - ∑ i ∈ S, parsedCov (z_neg i) (z_pos i)) / 2 := by
              rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one]
    rw [hsum]
    field_simp [hcard]

/-- **Theorem 8 (`partner_exchange_complement`).**
(i) Exchanging partners complements pair discrimination identically: `pairDisc z₊ z₋ = 1 - pairDisc z₋ z₊`;
(ii) Any constant prediction (`z_neg = z_pos = c`) achieves `pairDisc c c = 1/2` and `bothCorrect c c = 0`. -/
theorem partner_exchange_complement :
    (∀ z_neg z_pos : BinVerdict,
      pairDisc z_pos z_neg = 1 - pairDisc z_neg z_pos) ∧
    (∀ c : BinVerdict,
      pairDisc c c = 1 / 2 ∧ bothCorrect c c = 0) := by
  refine ⟨?_, ?_⟩
  · intro a b
    unfold pairDisc
    ring
  · intro c
    cases c <;> simp [pairDisc, bothCorrect, verdictVal]

/-! ## 9. KV-Cached Prefix Refinement -/

/-- Incremental KV-cached decoder returning final `(cache, generated_tokens)` after `T` steps. -/
def cachedDecodeAux {Tok Dose Cache : Type*}
    (prefill : List Tok → Dose → Cache × Tok)
    (nextStep : Cache → Tok → Dose → Cache × Tok)
    (prompt : List Tok) (s : Dose) : ℕ → Option (Cache × Tok) × List Tok
  | 0 => (Option.none, [])
  | 1 =>
    let (c, tok) := prefill prompt s
    (some (c, tok), [tok])
  | T + 2 =>
    match cachedDecodeAux prefill nextStep prompt s (T + 1) with
    | (some (c, lastTok), gen) =>
      let (c', tok') := nextStep c lastTok s
      (some (c', tok'), gen ++ [tok'])
    | (Option.none, gen) => (Option.none, gen)

/-- **Theorem 9 (`cached_prefix_refinement`).**
Under an explicit causal cache-refinement invariant `Inv : List Tok → Dose → Cache → Prop`:
- `h_prefill`: `prefill prompt s = (c₀, t₀)` satisfies `Inv prompt s c₀` and `t₀ = fullStep prompt s`;
- `h_next`: whenever `Inv seq s c`, `nextStep c tok s = (c', t')` satisfies
  `Inv (seq ++ [tok]) s c'` and `t' = fullStep (seq ++ [tok]) s`;
the incremental KV-cached decoder produces the EXACT same token transcript as full-prefix
uncached decoding `greedyDecode fullStep prompt s T` for every step horizon `T : ℕ`. -/
theorem cached_prefix_refinement {Tok Dose Cache : Type*}
    (fullStep : List Tok → Dose → Tok)
    (prefill : List Tok → Dose → Cache × Tok)
    (nextStep : Cache → Tok → Dose → Cache × Tok)
    (Inv : List Tok → Dose → Cache → Prop)
    (prompt : List Tok) (s : Dose)
    (h_prefill :
      let res := prefill prompt s
      Inv prompt s res.1 ∧ res.2 = fullStep prompt s)
    (h_next : ∀ seq c tok, Inv seq s c →
      let res := nextStep c tok s
      Inv (seq ++ [tok]) s res.1 ∧ res.2 = fullStep (seq ++ [tok]) s) :
    ∀ T : ℕ, (cachedDecodeAux prefill nextStep prompt s T).2 = greedyDecode fullStep prompt s T := by
  have hmain : ∀ k : ℕ,
      ∃ c lastTok,
        cachedDecodeAux prefill nextStep prompt s (k + 1) =
          (some (c, lastTok), greedyDecode fullStep prompt s (k + 1)) ∧
        Inv (prompt ++ greedyDecode fullStep prompt s k) s c ∧
        lastTok = fullStep (prompt ++ greedyDecode fullStep prompt s k) s := by
    intro k
    induction k with
    | zero =>
      refine ⟨(prefill prompt s).1, (prefill prompt s).2, ?_, ?_, ?_⟩
      · simp [cachedDecodeAux, greedyDecode, h_prefill.2]
      · simpa [greedyDecode] using h_prefill.1
      · simpa [greedyDecode] using h_prefill.2
    | succ m ih =>
      rcases ih with ⟨c, lastTok, haux, hinv, hlast⟩
      have hstep := h_next (prompt ++ greedyDecode fullStep prompt s m) c lastTok hinv
      refine ⟨(nextStep c lastTok s).1, (nextStep c lastTok s).2, ?_, ?_, ?_⟩
      · simp only [cachedDecodeAux, haux]
        have hseq : prompt ++ greedyDecode fullStep prompt s (m + 1) =
            prompt ++ greedyDecode fullStep prompt s m ++ [lastTok] := by
          simp [greedyDecode, hlast, List.append_assoc]
        have htok : (nextStep c lastTok s).2 =
            fullStep (prompt ++ greedyDecode fullStep prompt s (m + 1)) s := by
          rw [hseq]
          exact hstep.2
        simp [greedyDecode, htok]
      · have hseq : prompt ++ greedyDecode fullStep prompt s (m + 1) =
            prompt ++ greedyDecode fullStep prompt s m ++ [lastTok] := by
          simp [greedyDecode, hlast, List.append_assoc]
        rw [hseq]
        exact hstep.1
      · have hseq : prompt ++ greedyDecode fullStep prompt s (m + 1) =
            prompt ++ greedyDecode fullStep prompt s m ++ [lastTok] := by
          simp [greedyDecode, hlast, List.append_assoc]
        rw [hseq]
        exact hstep.2
  intro T
  cases T with
  | zero => rfl
  | succ k =>
    rcases hmain k with ⟨c, lastTok, haux, _, _⟩
    rw [haux]

#print axioms weighted_blend_norm_le
#print axioms gamma_bounds_and_restoration
#print axioms transport_antisymmetric
#print axioms positive_scale_rms_cancel
#print axioms equal_dose_equal_transcript
#print axioms blind_stereo_and_mirror_obstruction
#print axioms binary_pair_disc_identity
#print axioms partner_exchange_complement
#print axioms cached_prefix_refinement

end M3D25.Speak3DClosure
