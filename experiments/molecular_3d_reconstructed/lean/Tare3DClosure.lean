import Mathlib

/-!
# M3D-26 (`tare3d01`) · Molecule-Blind Prompt Taring, Symmetric Centered Clipping,
  Threshold-Clearance Restoration, Norm-Matched Routing & Switched Living CLR

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`,
standard axioms `[propext, Classical.choice, Quot.sound]` only):

1.  `centered_clip_bounded` — For `0 ≤ D ≤ U - |t|`, `|t + clipSym D z| ≤ U`.
2.  `centered_clip_odd` — For `0 ≤ D`, `T_t(-z) + T_t(z) = 2 * t` (exact centered oddness).
3.  `tare_blind_transcript_obstruction` — Equal molecular readouts imply equal tared scalars,
    identical closed-loop greedy transcripts at every horizon `T`, and identical parser verdicts
    under ANY fixed molecule-blind tare `t`, gain `α`, and clip radius `D`.
4.  `tare_blind_pair_zero` — Identical verdicts imply `bothCorrect = 0` and `pairDisc = 1/2`
    (covering `.neg`, `.pos`, `.none`, and `.conflict`), so fixed molecule-blind taring cannot
    create nonzero `bothCorrect` on pair-invariant blind controls.
5.  `reflection_odd_tared_readout` — For a reflection involution `J` (`J (J X) = X`) and odd
    readout `f (J X) = -f X`, positive scaling `α` and centered clipping `0 ≤ D` yield exact
    centered antisymmetry `T_t (α * f (J X)) + T_t (α * f X) = 2 * t` and exact swap identity
    `T_t (α * f (J X)) = t - clipSym D (α * f X)`.
6.  `threshold_bias_blocks_switch` — For an affine monotone decision score `S(u) = b + k * u`
    (`k > 0`), `|b| > k * |d|` forces strictly identical signs at `+d` and `-d` (`0 < S(d) * S(-d)`).
7.  `threshold_exact_tare_restores` — At exact tare `t = -b / k` with `d > 0`, `S(t + d) = k * d > 0`
    and `S(t - d) = -(k * d) < 0`.
8.  `threshold_approx_tare_margin` — Under finite calibration resolution `|t + b / k| ≤ e` and
    molecular clearance `d > e`, both strict signs are restored with score margin at least `k * (d - e)`.
9.  `same_history_const_norm_match` — For unit constant direction `c` (`‖c‖ = 1`), any vector `v`,
    and any effective scalar `u` (including tare + molecular increment), `‖u • v‖ = ‖(u * ‖v‖) • c‖`.
10. `paired_tare_increment_match` — For identical history `v`, unit constant direction `c`, centered
    displacement `d`, and arbitrary routing tares `t₁, t₂`, translated interventions have identical
    scalar increments `(t_k + d) - t_k = d` and identical displacement norms relative to their own
    tare baselines: `‖(t₁ + d) • v - t₁ • v‖ = ‖((t₂ + d) * ‖v‖) • c - (t₂ * ‖v‖) • c‖`.
11. `switched_clr_phase_ascent` — On any fixed environment phase with positive weights `a` and
    positive mobilities `m`, CLR velocity `v ℓ = m ℓ * (c ℓ - μ)` conserves the weighted budget
    exactly (`∑ a_ℓ v_ℓ = 0`), ascends capital at rate `∑ a_ℓ m_ℓ (c_ℓ - μ)² ≥ 0`, and ascends
    strictly whenever two drives differ.
12. `switched_clr_positive_floor` — Unconditional relative-floor interior positivity lower bound
    propagated across any finite sequence of environment switches with exact state handoff (no
    resets or artificial floor injections required).
13. `directional_drive_melting_bound` — Given positive mobility floor `m_i(t) ≥ m_* > 0` and
    directional drive gap `c_i(t) - μ(t) ≥ δ > 0` on `[0, T]`, prove `x_i(T) - x_i(0) ≥ m_* * δ * T`,
    together with the zero-gap counterexample showing positive mobility alone (`c_i = μ`) produces
    zero motion forever.

HARD BOUNDARY:
- These theorems prove their exact real-analytic / algebraic statements under stated premises.
  They do NOT establish an affine threshold inside a real LLM, CUDA BF16 floating-point identity,
  global convergence of empirical environment switching, or downstream behavioral capability.
-/

namespace M3D26.Tare3DClosure

open Finset Set
open scoped BigOperators

/-! ## Core Shared Definitions -/

/-- Symmetric clipping to `[-D, D]`. -/
def clipSym (D z : ℝ) : ℝ :=
  max (-D) (min D z)

/-- Centered tared scalar transform `T_t(z) = t + clipSym D z`. -/
def taredScalar (t D z : ℝ) : ℝ :=
  t + clipSym D z

/-- Deterministic closed-loop greedy autoregressive decoder of horizon `T` steps. -/
def greedyDecode {Tok Dose : Type*} (step : List Tok → Dose → Tok)
    (prompt : List Tok) (u : Dose) : ℕ → List Tok
  | 0 => []
  | T + 1 =>
    let gen := greedyDecode step prompt u T
    gen ++ [step (prompt ++ gen) u]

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

def bothCorrect (z_neg z_pos : BinVerdict) : ℝ :=
  if z_neg = .neg ∧ z_pos = .pos then 1 else 0

/-- Relative-floor scale-invariant predictive capital `-(1/2) log((L + ε L_ref) / L_ref)`. -/
noncomputable def predCapital (L L_ref ε : ℝ) : ℝ :=
  -(1 / 2 : ℝ) * Real.log ((L + ε * L_ref) / L_ref)

/-- Total relative-floor predictive + richness capital on `K` coordinates. -/
noncomputable def totalCapital {K : ℕ} (a x : Fin K → ℝ) (L L_ref ε η_rich : ℝ) : ℝ :=
  predCapital L L_ref ε + η_rich * ∑ j : Fin K, a j * Real.log (x j)

/-! ## Helper Lemmas for Symmetric Clipping -/

lemma clipSym_le (D z : ℝ) (hD : 0 ≤ D) : clipSym D z ≤ D := by
  unfold clipSym
  exact max_le (by linarith) (min_le_left D z)

lemma neg_le_clipSym (D z : ℝ) : -D ≤ clipSym D z := by
  unfold clipSym
  exact le_max_left (-D) (min D z)

lemma abs_clipSym_le (D z : ℝ) (hD : 0 ≤ D) : |clipSym D z| ≤ D :=
  abs_le.mpr ⟨neg_le_clipSym D z, clipSym_le D z hD⟩

lemma clipSym_neg (D z : ℝ) (hD : 0 ≤ D) : clipSym D (-z) = -clipSym D z := by
  unfold clipSym
  by_cases hz1 : z ≤ -D
  · rw [min_eq_left (by linarith : D ≤ -z), max_eq_right (by linarith : -D ≤ D)]
    rw [min_eq_right (by linarith : z ≤ D), max_eq_left hz1]
    ring
  · push Not at hz1
    by_cases hz2 : z ≤ D
    · rw [min_eq_right (by linarith : -z ≤ D), max_eq_right (by linarith : -D ≤ -z)]
      rw [min_eq_right hz2, max_eq_right hz1.le]
    · push Not at hz2
      rw [min_eq_right (by linarith : -z ≤ D), max_eq_left (by linarith : -z ≤ -D)]
      rw [min_eq_left hz2.le, max_eq_right (by linarith : -D ≤ D)]

/-! ## 1–2. Centered Clipping Bounds & Exact Oddness Around Tare Center -/

/-- **Theorem 1 (`centered_clip_bounded`).**
For any `0 ≤ D ≤ U - |t|` and any real `z`, the tared clipped scalar `t + clipSym D z`
satisfies `|t + clipSym D z| ≤ U`. -/
theorem centered_clip_bounded (t D U z : ℝ) (hD0 : 0 ≤ D) (hDU : D ≤ U - |t|) :
    |taredScalar t D z| ≤ U := by
  unfold taredScalar
  have hclip : |clipSym D z| ≤ D := abs_clipSym_le D z hD0
  calc
    |t + clipSym D z| ≤ |t| + |clipSym D z| := abs_add_le t (clipSym D z)
    _ ≤ |t| + D := by linarith
    _ ≤ U := by linarith

/-- **Theorem 2 (`centered_clip_odd`).**
Centered tared clipping is exactly odd around `t`: `T_t(-z) + T_t(z) = 2 * t`
(equivalently `T_t(-z) = 2 * t - T_t(z)`). -/
theorem centered_clip_odd (t D z : ℝ) (hD : 0 ≤ D) :
    taredScalar t D (-z) + taredScalar t D z = 2 * t ∧
    taredScalar t D (-z) = 2 * t - taredScalar t D z := by
  have hsum : taredScalar t D (-z) + taredScalar t D z = 2 * t := by
    unfold taredScalar
    rw [clipSym_neg D z hD]
    ring
  exact ⟨hsum, by linarith⟩

/-! ## 3–5. Molecule-Blind Tare Obstruction & Exact Mirror Centered Antisymmetry -/

/-- **Theorem 3 (`tare_blind_transcript_obstruction`).**
For any fixed molecule-blind tare `t`, gain `α`, clip radius `D`, prompt, deterministic
closed-loop decoder `step`, and parser `parse`, equal molecular readouts `f X = f Y` imply
equal effective tared scalars, identical transcripts at every horizon `T`, and identical verdicts. -/
theorem tare_blind_transcript_obstruction {Mol Tok Verdict : Type*}
    (step : List Tok → ℝ → Tok) (parse : List Tok → Verdict)
    (prompt : List Tok) (f : Mol → ℝ) (t α D : ℝ) (X Y : Mol)
    (hblind : f X = f Y) (T : ℕ) :
    let uX := taredScalar t D (α * f X)
    let uY := taredScalar t D (α * f Y)
    uX = uY ∧
    greedyDecode step prompt uX T = greedyDecode step prompt uY T ∧
    parse (greedyDecode step prompt uX T) = parse (greedyDecode step prompt uY T) := by
  intro uX uY
  have hu : uX = uY := by
    dsimp only [uX, uY]
    rw [hblind]
  have htr : greedyDecode step prompt uX T = greedyDecode step prompt uY T := by
    rw [hu]
  exact ⟨hu, htr, congrArg parse htr⟩

/-- **Theorem 4 (`tare_blind_pair_zero`).**
Identical verdicts (`z₁ = z₂`, covering `.neg`, `.pos`, `.none`, and `.conflict`) force
`bothCorrect = 0` and `pairDisc = 1 / 2`. Consequently, under any fixed molecule-blind tare,
any pair-invariant blind readout (`f X = f Y`) has `bothCorrect = 0` and `pairDisc = 1 / 2`. -/
theorem tare_blind_pair_zero {Mol Tok : Type*}
    (step : List Tok → ℝ → Tok) (parse : List Tok → BinVerdict)
    (prompt : List Tok) (f : Mol → ℝ) (t α D : ℝ) (T : ℕ) :
    (∀ z : BinVerdict, bothCorrect z z = 0 ∧ pairDisc z z = 1 / 2) ∧
    (∀ X Y : Mol, f X = f Y →
      let zX := parse (greedyDecode step prompt (taredScalar t D (α * f X)) T)
      let zY := parse (greedyDecode step prompt (taredScalar t D (α * f Y)) T)
      bothCorrect zX zY = 0 ∧ pairDisc zX zY = 1 / 2) := by
  have hdiag : ∀ z : BinVerdict, bothCorrect z z = 0 ∧ pairDisc z z = 1 / 2 := by
    intro z
    cases z <;> simp [bothCorrect, pairDisc, verdictVal]
  refine ⟨hdiag, ?_⟩
  intro X Y hblind zX zY
  have hz : zX = zY :=
    (tare_blind_transcript_obstruction step parse prompt f t α D X Y hblind T).2.2
  rw [hz]
  exact hdiag zY

/-- **Theorem 5 (`reflection_odd_tared_readout`).**
For any reflection involution `J` (`∀ X, J (J X) = X`) and reflection-odd readout
`f (J X) = -f X`, scaling by `α` and applying symmetric centered clipping around `t`
satisfies exact centered antisymmetry `T_t(α f(JX)) + T_t(α f(X)) = 2t` and exact swap
equality `T_t(α f(JX)) = t - clipSym D (α f(X))`. -/
theorem reflection_odd_tared_readout {Mol : Type*}
    (J : Mol → Mol) (f : Mol → ℝ) (hodd : ∀ X, f (J X) = -f X)
    (t α D : ℝ) (hD : 0 ≤ D) (X : Mol) :
    taredScalar t D (α * f (J X)) + taredScalar t D (α * f X) = 2 * t ∧
    taredScalar t D (α * f (J X)) = t - clipSym D (α * f X) := by
  have hneg : α * f (J X) = -(α * f X) := by
    rw [hodd X]
    ring
  rw [hneg]
  refine ⟨(centered_clip_odd t D (α * f X) hD).1, ?_⟩
  unfold taredScalar
  rw [clipSym_neg D (α * f X) hD]
  ring

/-! ## 6–8. Affine Monotone Threshold Bias, Exact Tare Restoration & Approximate Clearance Margin -/

/-- Affine monotone decision score `S(u) = b + k * u`. -/
def affineScore (b k u : ℝ) : ℝ :=
  b + k * u

/-- **Theorem 6 (`threshold_bias_blocks_switch`).**
For `S(u) = b + k * u` with `k > 0`, whenever `|b| > k * |d|`, the two opposite displacements
`+d` and `-d` receive identical strict signs (`0 < S(d) * S(-d)`), blocking a sign switch. -/
theorem threshold_bias_blocks_switch (b k d : ℝ) (hk : 0 < k) (hbias : k * |d| < |b|) :
    ((0 < b → 0 < affineScore b k d ∧ 0 < affineScore b k (-d)) ∧
     (b < 0 → affineScore b k d < 0 ∧ affineScore b k (-d) < 0)) ∧
    0 < affineScore b k d * affineScore b k (-d) := by
  have hkd_nn : 0 ≤ k * |d| := mul_nonneg hk.le (abs_nonneg d)
  have hkd_ge_pos : k * d ≤ k * |d| := mul_le_mul_of_nonneg_left (le_abs_self d) hk.le
  have hkd_ge_neg : -(k * d) ≤ k * |d| := by
    have h1 : -d ≤ |d| := neg_le_abs d
    have h2 : k * (-d) ≤ k * |d| := mul_le_mul_of_nonneg_left h1 hk.le
    linarith
  have hpos : 0 < b → 0 < affineScore b k d ∧ 0 < affineScore b k (-d) := by
    intro hb
    have habs : |b| = b := abs_of_pos hb
    unfold affineScore
    constructor <;> linarith
  have hneg : b < 0 → affineScore b k d < 0 ∧ affineScore b k (-d) < 0 := by
    intro hb
    have habs : |b| = -b := abs_of_neg hb
    unfold affineScore
    constructor <;> linarith
  refine ⟨⟨hpos, hneg⟩, ?_⟩
  rcases lt_trichotomy b 0 with hb | rfl | hb
  · rcases hneg hb with ⟨h1, h2⟩
    exact mul_pos_of_neg_of_neg h1 h2
  · rw [abs_zero] at hbias
    linarith
  · rcases hpos hb with ⟨h1, h2⟩
    exact mul_pos h1 h2

/-- **Theorem 7 (`threshold_exact_tare_restores`).**
At exact threshold center `t = -b / k` (`k > 0`), any positive displacement `d > 0`
restores exact opposite strict signs `S(t + d) = k * d > 0` and `S(t - d) = -(k * d) < 0`. -/
theorem threshold_exact_tare_restores (b k d : ℝ) (hk : 0 < k) (hd : 0 < d) :
    let t := -b / k
    affineScore b k (t + d) = k * d ∧
    affineScore b k (t - d) = -(k * d) ∧
    0 < affineScore b k (t + d) ∧
    affineScore b k (t - d) < 0 := by
  intro t
  have hk0 : k ≠ 0 := hk.ne'
  have hplus : affineScore b k (t + d) = k * d := by
    unfold affineScore
    dsimp only [t]
    field_simp [hk0]
    ring
  have hminus : affineScore b k (t - d) = -(k * d) := by
    unfold affineScore
    dsimp only [t]
    field_simp [hk0]
    ring
  have hkd : 0 < k * d := mul_pos hk hd
  exact ⟨hplus, hminus, by linarith, by linarith⟩

/-- **Theorem 8 (`threshold_approx_tare_margin`).**
Under finite calibration error `|t + b / k| ≤ e` (`k > 0`) and molecular clearance `d > e`,
both strict signs are restored with guaranteed score margin at least `k * (d - e) > 0`. -/
theorem threshold_approx_tare_margin (b k t d e : ℝ)
    (hk : 0 < k) (herr : |t + b / k| ≤ e) (hclear : e < d) :
    0 < k * (d - e) ∧
    k * (d - e) ≤ affineScore b k (t + d) ∧
    affineScore b k (t - d) ≤ -(k * (d - e)) ∧
    0 < affineScore b k (t + d) ∧
    affineScore b k (t - d) < 0 := by
  have hk0 : k ≠ 0 := hk.ne'
  have hmargin_pos : 0 < k * (d - e) := mul_pos hk (sub_pos.mpr hclear)
  rcases abs_le.mp herr with ⟨hlo, hhi⟩
  have hrew_p : affineScore b k (t + d) = k * ((t + b / k) + d) := by
    unfold affineScore
    field_simp [hk0]
    ring
  have hrew_m : affineScore b k (t - d) = k * ((t + b / k) - d) := by
    unfold affineScore
    field_simp [hk0]
    ring
  have hplus : k * (d - e) ≤ affineScore b k (t + d) := by
    rw [hrew_p]
    exact mul_le_mul_of_nonneg_left (by linarith) hk.le
  have hminus : affineScore b k (t - d) ≤ -(k * (d - e)) := by
    rw [hrew_m]
    have h1 : k * ((t + b / k) - d) ≤ k * (e - d) :=
      mul_le_mul_of_nonneg_left (by linarith) hk.le
    linarith
  exact ⟨hmargin_pos, hplus, hminus, lt_of_lt_of_le hmargin_pos hplus, by linarith⟩

/-! ## 9–10. Same-History Norm-Matched Routing & Paired Tare Increment Identity -/

/-- **Theorem 9 (`same_history_const_norm_match`).**
For any real normed space `E`, dynamic field vector `v : E`, unit constant direction `c : E`
(`‖c‖ = 1`), and arbitrary effective scalar `u : ℝ` (including tare + molecular increment),
the dynamic intervention `u • v` and constant-direction intervention `(u * ‖v‖) • c` have
identical norms. -/
theorem same_history_const_norm_match {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (u : ℝ) (v c : E) (hc : ‖c‖ = 1) :
    ‖u • v‖ = ‖(u * ‖v‖) • c‖ := by
  rw [norm_smul, norm_smul, hc, mul_one, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (norm_nonneg v)]

/-- **Theorem 10 (`paired_tare_increment_match`).**
For identical history `v : E`, unit constant direction `c : E` (`‖c‖ = 1`), centered molecular
displacement `d : ℝ`, and arbitrary routing tares `t₁, t₂ : ℝ`, the scalar increments relative
to each arm's own tare baseline are identically `d`, and the vector displacement norms from
their respective `tare_only` baselines match identically. -/
theorem paired_tare_increment_match {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (t₁ t₂ d : ℝ) (v c : E) (hc : ‖c‖ = 1) :
    (t₁ + d) - t₁ = d ∧
    (t₂ + d) - t₂ = d ∧
    ‖(t₁ + d) • v - t₁ • v‖ = ‖((t₂ + d) * ‖v‖) • c - (t₂ * ‖v‖) • c‖ := by
  refine ⟨by ring, by ring, ?_⟩
  have h1 : (t₁ + d) • v - t₁ • v = d • v := by
    rw [add_smul, add_sub_cancel_left]
  have h2 : ((t₂ + d) * ‖v‖) • c - (t₂ * ‖v‖) • c = (d * ‖v‖) • c := by
    have hs : (t₂ + d) * ‖v‖ = t₂ * ‖v‖ + d * ‖v‖ := by ring
    rw [hs, add_smul, add_sub_cancel_left]
  rw [h1, h2]
  exact same_history_const_norm_match d v c hc

/-! ## 11–13. Switched Living CLR Ascent, Multi-Phase Positivity & Directional Drive Melting Bound -/

/-- **Theorem 11 (`switched_clr_phase_ascent`).**
Within any fixed environment phase (`K ≥ 1`) with positive weights `a`, positive mobilities `m`,
and drives `c`, CLR velocity `v ℓ = m ℓ * (c ℓ - μ)` with mobility-weighted mean drive
`μ = (∑ a_j m_j c_j) / (∑ a_j m_j)` satisfies:
(i) exact budget conservation `∑ a_ℓ v_ℓ = 0`;
(ii) exact capital ascent identity `∑ a_ℓ c_ℓ v_ℓ = ∑ a_ℓ m_ℓ (c_ℓ - μ)² ≥ 0`;
(iii) strict capital ascent `> 0` whenever any two drives differ (`∃ i j, c i ≠ c j`). -/
theorem switched_clr_phase_ascent {K : ℕ} [Nonempty (Fin K)]
    (a m c : Fin K → ℝ) (ha : ∀ ℓ, 0 < a ℓ) (hm : ∀ ℓ, 0 < m ℓ) :
    let den : ℝ := ∑ j : Fin K, a j * m j
    let μ : ℝ := (∑ j : Fin K, a j * m j * c j) / den
    let v : Fin K → ℝ := fun ℓ => m ℓ * (c ℓ - μ)
    (∑ ℓ : Fin K, a ℓ * v ℓ = 0) ∧
    (∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ = ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2) ∧
    (0 ≤ ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ) ∧
    ((∃ i j : Fin K, c i ≠ c j) → 0 < ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ) := by
  intro den μ v
  have hden_pos : 0 < den :=
    Finset.sum_pos (fun j _ => mul_pos (ha j) (hm j)) Finset.univ_nonempty
  have hden_ne : den ≠ 0 := hden_pos.ne'
  have hcons : ∑ ℓ : Fin K, a ℓ * v ℓ = 0 := by
    have h1 : ∑ ℓ : Fin K, a ℓ * v ℓ =
        (∑ ℓ : Fin K, a ℓ * m ℓ * c ℓ) - μ * den := by
      simp only [v, den]
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      ring
    rw [h1]
    dsimp only [μ]
    field_simp [hden_ne]
    ring
  have hasc_eq : ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ = ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2 := by
    have hdiff : ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ - ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2 =
        μ * ∑ ℓ : Fin K, a ℓ * v ℓ := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      dsimp only [v]
      ring
    rw [hcons, mul_zero, sub_eq_zero] at hdiff
    exact hdiff
  have hasc_nn : 0 ≤ ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ := by
    rw [hasc_eq]
    exact Finset.sum_nonneg fun ℓ _ => mul_nonneg (mul_pos (ha ℓ) (hm ℓ)).le (sq_nonneg _)
  refine ⟨hcons, hasc_eq, hasc_nn, ?_⟩
  rintro ⟨i, j, hne⟩
  rw [hasc_eq]
  have hex : ∃ ℓ : Fin K, c ℓ - μ ≠ 0 := by
    by_cases hi : c i - μ = 0
    · refine ⟨j, ?_⟩
      intro hj
      exact hne (by linarith)
    · exact ⟨i, hi⟩
  rcases hex with ⟨ℓ, hℓ⟩
  exact Finset.sum_pos'
    (fun k _ => mul_nonneg (mul_pos (ha k) (hm k)).le (sq_nonneg _))
    ⟨ℓ, Finset.mem_univ ℓ, mul_pos (mul_pos (ha ℓ) (hm ℓ)) (sq_pos_of_ne_zero hℓ)⟩

/-- Explicit phase interior floor function `x_min(a, B, F0, ε, η_rich, k)`. -/
noncomputable def phaseFloor {K : ℕ} (a : Fin K → ℝ) (B F0 ε η_rich : ℝ) (k : Fin K) : ℝ :=
  Real.exp
    ((F0 + (1 / 2 : ℝ) * Real.log ε -
      η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) /
      (η_rich * a k))

/-- Single-phase floored-capital interior positivity lemma. -/
lemma single_phase_floor_bound {K : ℕ}
    (a x : Fin K → ℝ) {L L_ref ε η_rich B F0 : ℝ}
    (ha : ∀ j, 0 < a j) (hx : ∀ j, 0 < x j)
    (hL : 0 ≤ L) (hLref : 0 < L_ref) (hε : 0 < ε) (hη : 0 < η_rich)
    (hbudget : ∑ j : Fin K, a j * x j = B)
    (hascent : F0 ≤ totalCapital a x L L_ref ε η_rich) :
    ∀ k : Fin K, 0 < phaseFloor a B F0 ε η_rich k ∧ phaseFloor a B F0 ε η_rich k ≤ x k := by
  intro k
  refine ⟨Real.exp_pos _, ?_⟩
  have hpred_ub : predCapital L L_ref ε ≤ -(1 / 2 : ℝ) * Real.log ε := by
    unfold predCapital
    have hratio : ε ≤ (L + ε * L_ref) / L_ref := by
      rw [le_div_iff₀ hLref]
      linarith
    have hlog : Real.log ε ≤ Real.log ((L + ε * L_ref) / L_ref) :=
      Real.log_le_log hε hratio
    linarith
  have hx_ub : ∀ j : Fin K, x j ≤ B / a j := by
    intro j
    rw [le_div_iff₀ (ha j)]
    have hle : a j * x j ≤ ∑ m : Fin K, a m * x m :=
      Finset.single_le_sum (fun m _ => mul_nonneg (ha m).le (hx m).le) (Finset.mem_univ j)
    linarith [hbudget]
  have hlog_ub : ∑ j ∈ Finset.univ.erase k, a j * Real.log (x j) ≤
      ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j) := by
    refine Finset.sum_le_sum fun j _ => ?_
    exact mul_le_mul_of_nonneg_left (Real.log_le_log (hx j) (hx_ub j)) (ha j).le
  have hsplit : ∑ j : Fin K, a j * Real.log (x j) =
      a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (x j) :=
    (Finset.add_sum_erase Finset.univ (fun j => a j * Real.log (x j)) (Finset.mem_univ k)).symm
  have hrich_lb : F0 + (1 / 2 : ℝ) * Real.log ε ≤
      η_rich * (a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) := by
    have h1 : F0 ≤ -(1 / 2 : ℝ) * Real.log ε + η_rich * ∑ j : Fin K, a j * Real.log (x j) := by
      unfold totalCapital at hascent
      linarith
    have h2 : η_rich * ∑ j : Fin K, a j * Real.log (x j) ≤
        η_rich * (a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) := by
      rw [hsplit]
      exact mul_le_mul_of_nonneg_left (by linarith) hη.le
    linarith
  have hden : 0 < η_rich * a k := mul_pos hη (ha k)
  have hlog_k :
      (F0 + (1 / 2 : ℝ) * Real.log ε -
        η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) / (η_rich * a k) ≤
      Real.log (x k) := by
    rw [div_le_iff₀ hden]
    linarith
  unfold phaseFloor
  calc
    Real.exp ((F0 + (1 / 2 : ℝ) * Real.log ε -
        η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) / (η_rich * a k))
        ≤ Real.exp (Real.log (x k)) := Real.exp_le_exp.mpr hlog_k
    _ = x k := Real.exp_log (hx k)

/-- **Theorem 12 (`switched_clr_positive_floor`).**
Across any finite sequence of `P` environment phases with continuous state handoff
`x(0) → x(1) → ... → x(P)`, if:
- the initial state `x 0` is strictly positive;
- every phase `p < P` preserves the weighted budget `∑ a_j * x (p+1) j = B`;
- every phase `p < P` has fixed environment parameters `L_end p ≥ 0`, `L_ref p > 0`, `ε > 0`,
  `η_rich > 0`, stays strictly positive on its phase endpoint, and satisfies phase-local
  capital ascent `totalCapital a (x p) (L_start p) (L_ref p) ε η_rich ≤ totalCapital a (x (p+1)) (L_end p) (L_ref p) ε η_rich`;
then EVERY phase endpoint `x (p+1)` satisfies the explicit strict positive lower bound
`0 < phaseFloor a B (F_start p) ε η_rich k ≤ x (p+1) k` with NO resets or artificial floor injection. -/
theorem switched_clr_positive_floor {K P : ℕ}
    (a : Fin K → ℝ) (x : Fin (P + 1) → Fin K → ℝ)
    (L_start L_end L_ref : Fin P → ℝ) {ε η_rich B : ℝ}
    (ha : ∀ j, 0 < a j)
    (hx_pos : ∀ p : Fin (P + 1), ∀ j : Fin K, 0 < x p j)
    (hL_end : ∀ p : Fin P, 0 ≤ L_end p)
    (hL_ref : ∀ p : Fin P, 0 < L_ref p)
    (hε : 0 < ε) (hη : 0 < η_rich)
    (hbudget : ∀ p : Fin (P + 1), ∑ j : Fin K, a j * x p j = B)
    (hphase_ascent : ∀ p : Fin P,
      totalCapital a (x p.castSucc) (L_start p) (L_ref p) ε η_rich ≤
      totalCapital a (x p.succ) (L_end p) (L_ref p) ε η_rich) :
    ∀ (p : Fin P) (k : Fin K),
      let F_start := totalCapital a (x p.castSucc) (L_start p) (L_ref p) ε η_rich
      0 < phaseFloor a B F_start ε η_rich k ∧
      phaseFloor a B F_start ε η_rich k ≤ x p.succ k := by
  intro p k F_start
  exact single_phase_floor_bound a (x p.succ) ha (hx_pos p.succ)
    (hL_end p) (hL_ref p) hε hη (hbudget p.succ) (hphase_ascent p) k

/-- **Theorem 13 (`directional_drive_melting_bound`).**
(i) For any coordinate trajectory `x : ℝ → ℝ` that is continuous on `[0, T]` (`T ≥ 0`) and
    satisfies the CLR differential equation `HasDerivAt x (m t * (c t - μ t)) t` on `(0, T)`
    with positive mobility floor `m t ≥ m_star > 0` and directional drive gap
    `c t - μ t ≥ δ > 0`, the coordinate advances by at least `x T - x 0 ≥ m_star * δ * T`.
(ii) Necessity of the directional drive gap: whenever `c t = μ t` identically on `(0, T)`,
    even with arbitrarily large positive mobility `m t > 0`, `x T - x 0 = 0` (zero motion). -/
theorem directional_drive_melting_bound
    (x m c μ : ℝ → ℝ) {T m_star δ : ℝ} (hT : 0 ≤ T)
    (hcont : ContinuousOn x (Icc 0 T))
    (hderiv : ∀ t ∈ Ioo 0 T, HasDerivAt x (m t * (c t - μ t)) t) :
    ((0 < m_star → 0 < δ →
      (∀ t ∈ Ioo 0 T, m_star ≤ m t) →
      (∀ t ∈ Ioo 0 T, δ ≤ c t - μ t) →
      m_star * δ * T ≤ x T - x 0) ∧
     ((∀ t ∈ Ioo 0 T, c t = μ t) → x T - x 0 = 0)) := by
  refine ⟨?_, ?_⟩
  · intro hm_pos hδ_pos hm_lb hgap_lb
    rcases eq_or_lt_of_le hT with rfl | hTpos
    · simp
    · obtain ⟨τ, hτ, hslope⟩ := exists_hasDerivAt_eq_slope x (fun t => m t * (c t - μ t))
        hTpos hcont hderiv
      have hprod : m_star * δ ≤ m τ * (c τ - μ τ) :=
        mul_le_mul (hm_lb τ hτ) (hgap_lb τ hτ) hδ_pos.le (le_trans hm_pos.le (hm_lb τ hτ))
      have hTne : T - 0 ≠ 0 := by linarith
      have hmul : (x T - x 0) = (m τ * (c τ - μ τ)) * T := by
        have h1 : m τ * (c τ - μ τ) = (x T - x 0) / T := by
          simpa [sub_zero] using hslope
        rw [h1, div_mul_cancel₀ _ hTpos.ne']
      rw [hmul]
      exact mul_le_mul_of_nonneg_right hprod hTpos.le
  · intro hzero
    rcases eq_or_lt_of_le hT with rfl | hTpos
    · simp
    · obtain ⟨τ, hτ, hslope⟩ := exists_hasDerivAt_eq_slope x (fun t => m t * (c t - μ t))
        hTpos hcont hderiv
      have h0 : m τ * (c τ - μ τ) = 0 := by
        rw [hzero τ hτ, sub_self, mul_zero]
      have h1 : (x T - x 0) / T = 0 := by
        simpa [sub_zero, h0] using hslope.symm
      exact (div_eq_zero_iff.mp h1).resolve_right hTpos.ne'

#print axioms centered_clip_bounded
#print axioms centered_clip_odd
#print axioms tare_blind_transcript_obstruction
#print axioms tare_blind_pair_zero
#print axioms reflection_odd_tared_readout
#print axioms threshold_bias_blocks_switch
#print axioms threshold_exact_tare_restores
#print axioms threshold_approx_tare_margin
#print axioms same_history_const_norm_match
#print axioms paired_tare_increment_match
#print axioms switched_clr_phase_ascent
#print axioms switched_clr_positive_floor
#print axioms directional_drive_melting_bound

end M3D26.Tare3DClosure
