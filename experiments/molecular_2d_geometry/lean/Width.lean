import Foundation.Rung0_Substrate.SpectralRankAndDirectedLatentGeometry

/-! The finite positive spectrum diagnostic used by M2D-01/04.
  The entries are eigenvalues after clipping at zero, including the leading mode.
  These are statements about spectral mass, independent of prediction accuracy. -/

open Finset Foundation.Rung0.SpectralRankDirected
noncomputable section
namespace Molecular2D
variable {n : ℕ}

def topModes (n d : ℕ) : Finset (Fin n) := univ.filter (fun i => i.val < d)
def mass (v : Fin n → ℝ) (s : Finset (Fin n)) : ℝ := ∑ i ∈ s, (v i)^2
def covers (v : Fin n → ℝ) (r : ℝ) (d : ℕ) : Prop :=
  r * mass v univ ≤ mass v (topModes n d)

theorem prefix_full (n : ℕ) : topModes n n = univ := by
  ext i
  simp [topModes]

theorem prefix_card {d : ℕ} (hd : d ≤ n) : (topModes n d).card = d := by
  let f : Fin d ↪ Fin n := Fin.castLEEmb hd
  have h : topModes n d = univ.map f := by
    ext i
    simp only [topModes, mem_filter, mem_univ, true_and, mem_map]
    constructor
    · exact fun hi => ⟨⟨i.val, hi⟩, Fin.ext rfl⟩
    · rintro ⟨j, rfl⟩
      exact j.isLt
  rw [h, card_map, card_univ, Fintype.card_fin]

theorem covers_mono (v : Fin n → ℝ) (r : ℝ) {d e : ℕ}
    (hd : covers v r d) (h : d ≤ e) : covers v r e := by
  apply le_trans hd
  apply sum_le_sum_of_subset_of_nonneg
  · intro i hi
    exact mem_filter.mpr ⟨mem_univ _, lt_of_lt_of_le (mem_filter.mp hi).2 h⟩
  · exact fun i _ _ => sq_nonneg (v i)

theorem covers_scale_iff (v : Fin n → ℝ) (r : ℝ) (d : ℕ)
    {c : ℝ} (hc : 0 < c) : covers (fun i => c * v i) r d ↔ covers v r d := by
  have hm (s : Finset (Fin n)) : mass (fun i => c * v i) s = c^2 * mass v s := by
    simp only [mass, mul_pow, mul_sum]
  unfold covers
  rw [hm, hm, mul_left_comm r, mul_le_mul_iff_right₀ (sq_pos_of_pos hc)]

theorem minimal_width (v : Fin n → ℝ) (h : 0 < mass v univ)
    {r : ℝ} (hr : 0 < r) (hu : r ≤ 1) :
    ∃ d : ℕ, 0 < d ∧ d ≤ n ∧ ∀ e, covers v r e ↔ d ≤ e := by
  classical
  have hfull : covers v r n := by
    unfold covers
    rw [prefix_full]
    exact mul_le_of_le_one_left h.le hu
  have hex : ∃ d, covers v r d := ⟨n, hfull⟩
  refine ⟨Nat.find hex, ?_, Nat.find_min' hex hfull, fun e =>
    ⟨Nat.find_min' hex, fun hde => covers_mono v r (Nat.find_spec hex) hde⟩⟩
  apply Nat.pos_of_ne_zero
  intro hz
  have hf := Nat.find_spec hex
  rw [hz] at hf
  have empty : topModes n 0 = ∅ := by ext i; simp [topModes]
  unfold covers at hf
  rw [empty, mass, mass, sum_empty] at hf
  exact (not_lt_of_ge hf) (mul_pos hr h)

theorem threshold_exists {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (horder : Antitone v) (d : ℕ) :
    ∃ a : ℝ, 0 ≤ a ∧ (∀ i ∈ topModes n d, a ≤ v i) ∧
      (∀ j ∈ (topModes n d)ᶜ, v j ≤ a) := by
  by_cases h : d < n
  · refine ⟨v ⟨d,h⟩, hv _, fun i hi => horder ?_, fun j hj => horder ?_⟩
    · exact Fin.le_def.mpr (le_of_lt (mem_filter.mp hi).2)
    · exact Fin.le_def.mpr (le_of_not_gt fun h' => (mem_compl.mp hj)
        (mem_filter.mpr ⟨mem_univ _, h'⟩))
  · refine ⟨0, le_rfl, fun i _ => hv i, fun j hj => ?_⟩
    exact False.elim ((mem_compl.mp hj) (mem_filter.mpr
      ⟨mem_univ _, lt_of_lt_of_le j.isLt (le_of_not_gt h)⟩))

/-- The leading d modes maximize squared mass over subsets of size at most d.
    This is coordinate selection in the eigenbasis, not a unit-row optimum. -/
theorem prefix_optimal {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (horder : Antitone v) {d : ℕ} (hd : d ≤ n)
    (s : Finset (Fin n)) (hs : s.card ≤ d) : mass v s ≤ mass v (topModes n d) := by
  obtain ⟨a, ha, htop, htail⟩ := threshold_exists hv horder d
  let p := topModes n d
  have cmp : (s \ p).card ≤ (p \ s).card := by
    have h₁ := card_sdiff_add_card_inter s p
    have h₂ := card_sdiff_add_card_inter p s
    rw [inter_comm p s] at h₂
    have hp : p.card = d := prefix_card hd
    omega
  have hdiff : mass v (s \ p) ≤ mass v (p \ s) := by
    calc
      _ ≤ ∑ _i ∈ s \ p, a^2 := sum_le_sum fun i hi =>
        pow_le_pow_left₀ (hv i) (htail i (mem_compl.mpr (mem_sdiff.mp hi).2)) 2
      _ ≤ ∑ _i ∈ p \ s, a^2 := by
        simp only [sum_const, nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast cmp) (sq_nonneg a)
      _ ≤ _ := sum_le_sum fun i hi => pow_le_pow_left₀ ha (htop i (mem_sdiff.mp hi).1) 2
  have diff (u w : Finset (Fin n)) :
      mass v (u \ w) + mass v (u ∩ w) = mass v u := by
    have e : u \ (u ∩ w) = u \ w := by ext i; simp
    rw [← e]
    exact sum_sdiff inter_subset_left
  have hp := diff p s
  rw [inter_comm p s] at hp
  change mass v s ≤ mass v p
  linarith [diff s p]

/-- A concentration bound for the discarded squared mass. The threshold
    separates head from tail even at ties. No eigenvector assumptions. -/
theorem tail_bound {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (horder : Antitone v) {d : ℕ} (hd : d ≤ n) :
    4 * (d : ℝ) * mass v (topModes n d)ᶜ ≤ (∑ i, v i)^2 := by
  obtain ⟨a, ha, htop, htail⟩ := threshold_exists hv horder d
  have hh : (d : ℝ) * a ≤ ∑ i ∈ topModes n d, v i := by
    simpa only [sum_const, nsmul_eq_mul, prefix_card hd] using
      (sum_le_sum htop : (∑ _i ∈ topModes n d, a) ≤ _)
  have ht : mass v (topModes n d)ᶜ ≤ a * ∑ i ∈ (topModes n d)ᶜ, v i := by
    rw [mul_sum]
    exact sum_le_sum fun i hi => by
      rw [sq]
      exact mul_le_mul_of_nonneg_right (htail i hi) (hv i)
  have hu : mass v (topModes n d)ᶜ ≤ a * ((∑ i, v i) - d * a) := by
    apply le_trans ht
    apply mul_le_mul_of_nonneg_left _ ha
    linarith [sum_add_sum_compl (topModes n d) v]
  apply le_trans (mul_le_mul_of_nonneg_left hu (by positivity : 0 ≤ 4 * (d : ℝ)))
  nlinarith [sq_nonneg ((∑ i, v i) - 2 * d * a)]

/-- Sufficient width for 95% mass from Foundation's spectral participation
    ratio. Conservative, not necessary, and unrelated to downstream scores. -/
theorem five_pr_sufficient {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (horder : Antitone v) (hm : 0 < mass v univ)
    {d : ℕ} (hd : d ≤ n) (hdpos : 0 < d)
    (hpr : 5 * spectralPR v ≤ (d : ℝ)) : covers v (19 / 20) d := by
  change 5 * ((∑ i, v i)^2 / mass v univ) ≤ (d : ℝ) at hpr
  rw [← mul_div_assoc, div_le_iff₀ hm] at hpr
  have ht : 20 * mass v (topModes n d)ᶜ ≤ mass v univ := by
    apply le_of_mul_le_mul_left _ (by exact_mod_cast hdpos : (0 : ℝ) < d)
    linarith [tail_bound hv horder hd]
  have split : mass v (topModes n d) + mass v (topModes n d)ᶜ = mass v univ :=
    sum_add_sum_compl _ _
  unfold covers
  linarith

end Molecular2D
