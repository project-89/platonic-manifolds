import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace GeometryOfNumber

/-- Alternating edges of a six-cycle. Each vertex participates once in each matching. -/
def contrast (s : ℝ → ℝ → ℝ) (i j k l m n : ℝ) : ℝ :=
  s i j + s k l + s m n - (s j k + s l m + s n i)

/-- Equal endpoint contributions and any function of the absolute gap cancel
on this family, regardless of sign of the steps. Pair interactions may remain. -/
theorem matched_ring_cancel (f g : ℝ → ℝ) (x a b c : ℝ) :
    contrast (fun u v => f u + f v + g |v - u|)
      x (x+a) (x+a+b) (x+a+b+c) (x+b+c) (x+c) = 0 := by
  have h₁ : x+b+c-(x+a+b+c) = -a := by ring
  have h₂ : x+c-(x+b+c) = -b := by ring
  have h₃ : x-(x+c) = -c := by ring
  simp only [contrast]
  rw [h₁, h₂, h₃, abs_neg, abs_neg, abs_neg,
      add_sub_cancel_left, add_sub_cancel_left, add_sub_cancel_left]
  ring

end GeometryOfNumber
