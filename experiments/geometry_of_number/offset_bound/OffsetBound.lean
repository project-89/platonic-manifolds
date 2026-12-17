import SecondProbe
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Tactic.Ring

/-!
# How precisely can two external readings determine a hidden offset?

Closed error rectangles may overlap. Scalar target intervals must then
admit a common estimate. This criterion is sharp for any specified family.
-/

namespace Platonic.OffsetBound
open Platonic.SecondProbe
noncomputable section

variable {x y : Reading} {e d a b : ℝ}

/-- Every deterministic reader incurs at least half the target gap on one
of the two histories at some shared report, even at boundary contact. -/
theorem half_gap (hy : |x.1-y.1| ≤ 2*e) (hz : |x.2-y.2| ≤ 2*d)
    (read : Reading → ℝ) (a b : ℝ) :
    ∃ p, admits e d x p ∧ admits e d y p ∧
      |a-b| / 2 ≤ max |read p - a| |read p - b| := by
  obtain ⟨p, hx, hy'⟩ := overlap_iff.mpr ⟨hy, hz⟩
  refine ⟨p, hx, hy', ?_⟩
  have h := common_implies_close (x := a) (y := b) (z := read p)
    (le_max_left _ |read p - b|) (le_max_right _ _)
  linarith

/-- The obstruction for a relative tolerance uses multiplication,
so a zero target requires an exactly zero estimate. -/
theorem relative_obstruction {tol : ℝ}
    (hy : |x.1-y.1| ≤ 2*e) (hz : |x.2-y.2| ≤ 2*d)
    (gap : tol * (|a| + |b|) < |a-b|) (read : Reading → ℝ) :
    ¬ ((∀ p, admits e d x p → |read p - a| ≤ tol * |a|) ∧
       (∀ p, admits e d y p → |read p - b| ≤ tol * |b|)) := by
  rintro ⟨hx, hy'⟩
  obtain ⟨p, i, j⟩ := overlap_iff.mpr ⟨hy, hz⟩
  apply gap.not_ge
  rw [mul_add, abs_le]
  obtain ⟨u,v⟩ := abs_le.mp (hx p i)
  obtain ⟨w,t⟩ := abs_le.mp (hy' p j)
  constructor <;> linarith

/-- The supremum of compatible lower endpoints lies in every compatible
target interval. No finiteness or distributional assumption is needed. -/
theorem estimator_iff {ι : Type*} (obs : ι → Reading) (H r : ι → ℝ) (e d : ℝ) :
    (∃ read : Reading → ℝ, ∀ i p, admits e d (obs i) p → |read p - H i| ≤ r i) ↔
    ∀ i j, |(obs i).1 - (obs j).1| ≤ 2*e → |(obs i).2 - (obs j).2| ≤ 2*d →
      |H i - H j| ≤ r i + r j := by
  constructor
  · rintro ⟨read, ok⟩ i j hy hz
    obtain ⟨p, hi, hj⟩ := overlap_iff.mpr ⟨hy, hz⟩
    obtain ⟨u,v⟩ := abs_le.mp (ok i p hi)
    obtain ⟨w,t⟩ := abs_le.mp (ok j p hj)
    rw [abs_le]
    constructor <;> linarith
  · intro pairs
    let lows (p : Reading) := {l : ℝ | ∃ i, admits e d (obs i) p ∧ l = H i - r i}
    refine ⟨fun p => sSup (lows p), ?_⟩
    intro i p hi
    have mem : H i - r i ∈ lows p := ⟨i, hi, rfl⟩
    have ub : H i + r i ∈ upperBounds (lows p) := by
      rintro _ ⟨j,hj,rfl⟩
      obtain ⟨hy,hz⟩ := overlap_iff.mp ⟨p, hj, hi⟩
      linarith [(abs_le.mp (pairs j i hy hz)).2]
    have left := le_csSup (s := lows p) ⟨_, ub⟩ mem
    have right := csSup_le (s := lows p) ⟨_, mem⟩ ub
    rw [abs_le]
    constructor <;> linarith

/-- At constant tolerance the least achievable uniform error on a finite
panel is exactly half its largest overlapping target gap. -/
theorem uniform_iff {ι : Type*} (obs : ι → Reading) (H : ι → ℝ) (e d r : ℝ) :
    (∃ read : Reading → ℝ, ∀ i p, admits e d (obs i) p → |read p - H i| ≤ r) ↔
    ∀ i j, |(obs i).1 - (obs j).1| ≤ 2*e → |(obs i).2 - (obs j).2| ≤ 2*d →
      |H i - H j| / 2 ≤ r := by
  simpa only [div_le_iff₀ (by norm_num : (0:ℝ) < 2), mul_two] using
    estimator_iff obs H (fun _ => r) e d

/-- The bound separates the model residual, measurement errors and
amplification by a small rate. Only the two indicated rate values matter. -/
theorem normalized_error {f : ℝ → ℝ} {H r L m : ℝ}
    (noise : admits e d x y) (model : |x.1 - H * f x.2| ≤ r)
    (lip : |f x.2 - f y.2| ≤ L * |y.2 - x.2|) (hL : 0 ≤ L)
    (hm : 0 < m) (floorRate : m ≤ |f y.2|) :
    |y.1 / f y.2 - H| ≤ (e + r + |H| * (L*d)) / m := by
  have ne := abs_pos.mp (hm.trans_le floorRate)
  have ht : |H * (f x.2 - f y.2)| ≤ |H| * (L*d) := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (lip.trans (mul_le_mul_of_nonneg_left noise.2 hL)) (abs_nonneg _)
  apply (le_div_iff₀ hm).mpr
  apply (mul_le_mul_of_nonneg_left floorRate (abs_nonneg _)).trans
  rw [← abs_mul, sub_mul, div_mul_cancel₀ _ ne]
  calc
    |y.1 - H * f y.2| = |(y.1 - x.1 + (x.1 - H * f x.2)) + H * (f x.2 - f y.2)| := by
      congr 1
      ring
    _ ≤ _ := (abs_add_le _ _).trans (add_le_add
      ((abs_add_le _ _).trans (add_le_add noise.1 model)) ht)

#print axioms half_gap
#print axioms relative_obstruction
#print axioms estimator_iff
#print axioms uniform_iff
#print axioms normalized_error

end
end Platonic.OffsetBound
