import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D

variable {H B V : Type*} [AddCommGroup V]

/-- The score may normalize the difference and then apply any fitted direction. -/
theorem fixed_first_contrast (f : H → V) (g : B → V) (score : V → ℝ)
    (h : H) (b c : B) :
    score ((f h + g b) - (f h + g c)) = score (g b - g c) := by
  rw [add_sub_add_left_eq_sub]

theorem fixed_second_contrast (f : H → V) (g : B → V) (score : V → ℝ)
    (h k : H) (b : B) :
    score ((f h + g b) - (f k + g b)) = score (f h - f k) := by
  rw [add_sub_add_right_eq_sub]

/-- All anchored mixed differences vanish exactly when the table splits into
two additive terms. Test this on the actual vectors before pair normalization. -/
theorem additive_iff_mixed_zero (v : H → B → V) (h₀ : H) (b₀ : B) :
    (∃ (f : H → V) (g : B → V), ∀ h b, v h b = f h + g b) ↔
    ∀ h b, (v h b - v h b₀) - (v h₀ b - v h₀ b₀) = 0 := by
  constructor
  · rintro ⟨f, g, hv⟩ h b
    simp only [hv, add_sub_add_left_eq_sub, sub_self]
  · intro hm
    refine ⟨fun h => v h b₀, fun b => v h₀ b - v h₀ b₀, ?_⟩
    intro h b
    exact sub_eq_iff_eq_add'.mp (sub_eq_zero.mp (hm h b))

noncomputable def pairCredit (ε m : ℝ) : ℝ :=
  if ε < m then 1 else if m < -ε then 0 else 1/2

/-- A band-only code gives a tie when both candidates share that band. -/
theorem one_property_tie {ε : ℝ} (hε : 0 ≤ ε) (f : H → V) (h : H)
    (score : V → ℝ) (hs : score 0 = 0) :
    pairCredit ε (score (f h - f h)) = 1/2 := by
  rw [sub_self, hs]
  simp [pairCredit, not_lt.mpr hε]

/-- The first panel holds the encoded band fixed. The second panel can
have arbitrary margins. Both receive half the total weight. -/
theorem one_property_ceiling {I J : Type*} [Fintype I] [Fintype J]
    {ε : ℝ} (hε : 0 ≤ ε) (f : H → V) (h : I → H)
    (score : I → V → ℝ) (hs : ∀ i, score i 0 = 0) (other : J → ℝ)
    (p : I → ℝ) (q : J → ℝ) (hp : ∑ i, p i = 1)
    (hq : ∑ j, q j = 1) (hq0 : ∀ j, 0 ≤ q j) :
    ((∑ i, p i * pairCredit ε (score i (f (h i) - f (h i)))) +
      (∑ j, q j * pairCredit ε (other j))) / 2 ≤ 3/4 := by
  have bound : ∑ j, q j * pairCredit ε (other j) ≤ ∑ j, q j := by
    apply Finset.sum_le_sum
    intro j _
    apply mul_le_of_le_one_right (hq0 j)
    unfold pairCredit
    split_ifs <;> norm_num
  simp_rw [fun i => one_property_tie hε f (h i) (score i) (hs i)]
  rw [← Finset.sum_mul, hp]
  linarith

end Molecular2D
