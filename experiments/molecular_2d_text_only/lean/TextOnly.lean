import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Group.Units.Equiv
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- M2D-L10. One site-label assignment is shared across all text
prompts and corpus draws. The three labels are ortho, meta and para. -/
namespace Molecular2D

abbrev TextLabelMap := Equiv.Perm (Fin 3)

theorem textOnly_maps : Fintype.card TextLabelMap = 6 := by
  rw [Fintype.card_perm, Fintype.card_fin]
  rfl

/-- Including the observed mapping in the global upper tail forces
at least one of the six assignments to count. -/
theorem textOnly_tail (score : TextLabelMap → ℝ) :
    (1:ℝ)/6 ≤ ((Finset.univ.filter fun p => score 1 ≤ score p).card : ℝ) /
      Fintype.card TextLabelMap := by
  have hi : 1 ∈ (Finset.univ.filter fun p => score 1 ≤ score p) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, le_rfl⟩
  have h := Finset.card_pos.mpr ⟨_, hi⟩
  rw [textOnly_maps]
  norm_num
  linarith [show (1:ℝ) ≤ ((Finset.univ.filter fun p => score 1 ≤ score p).card : ℝ)
    by exact_mod_cast h]

noncomputable def textOnlyCredit (ε d : ℝ) : ℝ :=
  if ε < d then 1 else if d < -ε then 0 else 1/2

/-- A fixed text query compares two candidate descriptions. Every
assignment has a reverse comparison, including half-credit ties. -/
theorem textOnly_mean (score : Fin 3 → ℝ) (a b : Fin 3) (ε : ℝ) (hε : 0 ≤ ε) :
    (∑ p : TextLabelMap, textOnlyCredit ε (score (p a) - score (p b))) / 6 = 1/2 := by
  have rev (d : ℝ) : textOnlyCredit ε d + textOnlyCredit ε (-d) = 1 := by
    unfold textOnlyCredit
    split_ifs <;> linarith
  have eq : (∑ p : TextLabelMap, textOnlyCredit ε (score (p a) - score (p b))) =
      ∑ p : TextLabelMap, textOnlyCredit ε (score (p b) - score (p a)) := by
    apply Fintype.sum_equiv (Equiv.mulRight (Equiv.swap a b))
    intro p
    simp
  have h : (∑ p : TextLabelMap, textOnlyCredit ε (score (p a) - score (p b))) +
      (∑ p : TextLabelMap, textOnlyCredit ε (score (p b) - score (p a))) = 6 := by
    rw [← Finset.sum_add_distrib]
    calc
      _ = ∑ _ : TextLabelMap, (1:ℝ) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← neg_sub (score (p a)) (score (p b))]
        exact rev _
      _ = 6 := by simp [textOnly_maps]
  linarith

/-- On a pair of sites the score improvement from matching rather
than crossing is the contrast of their two score rows. -/
theorem textOnly_contrast (s : Fin 3 → Fin 3 → ℝ) (a b : Fin 3) :
    (s a a + s b b) - (s a b + s b a) =
      (s a a - s b a) - (s a b - s b b) := by ring

end Molecular2D
