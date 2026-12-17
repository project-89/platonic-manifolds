import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# What can a second probe settle?

A history has an exact pair of scalar responses. Either measurement can
vary anywhere in its closed error interval. The observer knows only the
pair received and whatever side information is common to all histories.
-/

namespace Platonic.SecondProbe

noncomputable section

abbrev Reading := ℝ × ℝ

/-- The reported pair p is compatible with the clean pair a. -/
def admits (e f : ℝ) (a p : Reading) : Prop :=
  |p.1 - a.1| ≤ e ∧ |p.2 - a.2| ≤ f

variable {e f x y : ℝ} {a b : Reading}

theorem midpoint (close : |x - y| ≤ 2*e) :
    |(x+y)/2 - x| ≤ e ∧ |(x+y)/2 - y| ≤ e := by
  obtain ⟨lo, hi⟩ := abs_le.mp close
  rw [abs_le, abs_le]
  constructor <;> constructor <;> linarith

theorem common_implies_close {z : ℝ} (hx : |z-x| ≤ e) (hy : |z-y| ≤ e) :
    |x-y| ≤ 2*e := by
  obtain ⟨a₁, a₂⟩ := abs_le.mp hx
  obtain ⟨b₁, b₂⟩ := abs_le.mp hy
  rw [abs_le]
  constructor <;> linarith

/-- A point on both boundaries counts as a shared observation. -/
theorem overlap_iff :
    (∃ p, admits e f a p ∧ admits e f b p) ↔
      |a.1-b.1| ≤ 2*e ∧ |a.2-b.2| ≤ 2*f := by
  constructor
  · rintro ⟨p, ha, hb⟩
    exact ⟨common_implies_close ha.1 hb.1, common_implies_close ha.2 hb.2⟩
  · rintro ⟨left, right⟩
    obtain ⟨xa, xb⟩ := midpoint left
    obtain ⟨ya, yb⟩ := midpoint right
    exact ⟨((a.1+b.1)/2, (a.2+b.2)/2), ⟨xa, ya⟩, ⟨xb, yb⟩⟩

/-- Equal precision on a repeat leaves exactly the scalar ambiguity. -/
theorem repeat_iff :
    (∃ p, admits e e (x,x) p ∧ admits e e (y,y) p) ↔ |x-y| ≤ 2*e := by
  rw [overlap_iff]
  exact and_self_iff

#print axioms midpoint
#print axioms common_implies_close
#print axioms overlap_iff
#print axioms repeat_iff

/-- The same impulse can be repeated arbitrarily many times.
The constant midpoint report is always allowed in the worst case. -/
theorem repeat_obstruction {Index Label : Type*} {i j : Label}
    (different : i ≠ j) (close : |x-y| ≤ 2*e) (read : (Index → ℝ) → Label) :
    ¬ ((∀ p, (∀ k, |p k - x| ≤ e) → read p = i) ∧
       (∀ p, (∀ k, |p k - y| ≤ e) → read p = j)) := by
  rintro ⟨hx, hy⟩
  obtain ⟨left, right⟩ := midpoint close
  exact different ((hx (fun _ => (x+y)/2) (fun _ => left)).symm.trans
    (hy (fun _ => (x+y)/2) (fun _ => right)))

/-- An exact criterion for existence of some deterministic reader given the
whole family of possible responses. The construction can choose any history
consistent with the reading, since all such histories must agree on the label. -/
theorem reader_iff {History Label : Type*} [Inhabited Label]
    (response : History → Reading) (label : History → Label) (e f : ℝ) :
    (∃ read : Reading → Label, ∀ i p, admits e f (response i) p → read p = label i) ↔
    ∀ i j, label i ≠ label j →
      2*e < |(response i).1 - (response j).1| ∨
      2*f < |(response i).2 - (response j).2| := by
  classical
  constructor
  · rintro ⟨read, correct⟩ i j distinct
    by_contra! h
    obtain ⟨p, hi, hj⟩ := (overlap_iff (a := response i) (b := response j)).mpr h
    exact distinct ((correct i p hi).symm.trans (correct j p hj))
  · intro separated
    refine ⟨fun p => if h : ∃ i, admits e f (response i) p then label h.choose else default, ?_⟩
    intro i p hi
    have h : ∃ j, admits e f (response j) p := ⟨i, hi⟩
    simp only [dif_pos h]
    by_contra different
    have close := overlap_iff.mp ⟨p, h.choose_spec, hi⟩
    rcases separated _ _ different with l | r
    · exact (not_lt.mpr close.1) l
    · exact (not_lt.mpr close.2) r

#print axioms repeat_obstruction
#print axioms reader_iff
/-- Orient the first reading by the true earlier sign for the robustness test. -/
def orient (positive : Bool) (y : ℝ) : ℝ := if positive then y else -y

/-- A zero reading and a tie at the cutoff both miss. -/
def correct (T : ℝ → ℝ) (positive same : Bool) (x z : ℝ) : Prop :=
  0 < orient positive x ∧ (if same then T z < |x| else |x| < T z)

theorem correct_iff (T : ℝ → ℝ) (positive same : Bool) (x z : ℝ) :
    correct T positive same x z ↔
      0 < orient positive x ∧
        (if same then T z < orient positive x else orient positive x < T z) := by
  unfold correct
  apply and_congr_right
  intro h
  have ha : |x| = orient positive x := by
    cases positive <;> simp [orient] at h ⊢
    · exact h.le
    · exact h.le
  rw [ha]

/-- Moving to the earlier sign's frame preserves the full closed error interval. -/
theorem orient_bounds (positive : Bool) (x y e : ℝ) :
    |x-y| ≤ e ↔ orient positive y - e ≤ orient positive x ∧
      orient positive x ≤ orient positive y + e := by
  rw [abs_le]
  cases positive <;> simp only [orient, Bool.false_eq_true, if_false, if_true] <;>
    constructor <;> intro h <;> constructor <;> linarith

def affineOn (T : ℝ → ℝ) (l r : ℝ) : Prop :=
  ∃ m b : ℝ, ∀ z, l ≤ z → z ≤ r → T z = m * z + b

variable {T : ℝ → ℝ} {l r : ℝ}

theorem affine_between (linear : affineOn T l r) {z : ℝ} (hz : l ≤ z) (hz' : z ≤ r) :
    min (T l) (T r) ≤ T z ∧ T z ≤ max (T l) (T r) := by
  obtain ⟨m, b, eqn⟩ := linear
  have h := hz.trans hz'
  rw [eqn l le_rfl h, eqn r h le_rfl, eqn z hz hz']
  rcases le_total 0 m with pos | neg
  · exact ⟨min_le_of_left_le (add_le_add_left (mul_le_mul_of_nonneg_left hz pos) _),
           le_max_of_le_right (add_le_add_left (mul_le_mul_of_nonneg_left hz' pos) _)⟩
  · exact ⟨min_le_of_right_le (add_le_add_left (mul_le_mul_of_nonpos_left hz' neg) _),
           le_max_of_le_left (add_le_add_left (mul_le_mul_of_nonpos_left hz neg) _)⟩

#print axioms correct_iff
#print axioms orient_bounds
#print axioms affine_between

/-- Sharp endpoint test on a single nonempty clipped cell. -/
def passes (T : ℝ → ℝ) (positive same : Bool) (y e l r : ℝ) : Prop :=
  e < orient positive y ∧
  (if same then max (T l) (T r) < orient positive y - e
    else orient positive y + e < min (T l) (T r))

theorem cell_iff (positive same : Bool) (he : 0 ≤ e) (hlr : l ≤ r)
    (linear : affineOn T l r) :
    (∀ x z, |x-y| ≤ e → l ≤ z → z ≤ r → correct T positive same x z) ↔
      passes T positive same y e l r := by
  simp_rw [orient_bounds positive, correct_iff]
  constructor
  · intro h
    let low := orient positive (orient positive y - e)
    let high := orient positive (orient positive y + e)
    have atLow : orient positive low = orient positive y - e := by
      cases positive <;> simp [low, orient, sub_eq_add_neg]
    have atHigh : orient positive high = orient positive y + e := by
      cases positive <;> simp [high, orient]
    have width : orient positive y - e ≤ orient positive y + e := by linarith
    have left := h low l ⟨atLow.ge, atLow.le.trans width⟩ le_rfl hlr
    have right := h low r ⟨atLow.ge, atLow.le.trans width⟩ hlr le_rfl
    have upperL := h high l ⟨width.trans atHigh.ge, atHigh.le⟩ le_rfl hlr
    have upperR := h high r ⟨width.trans atHigh.ge, atHigh.le⟩ hlr le_rfl
    rw [atLow] at left right
    rw [atHigh] at upperL upperR
    refine ⟨by linarith [left.1], ?_⟩
    cases same
    · exact lt_min upperL.2 upperR.2
    · exact max_lt left.2 right.2
  · rintro ⟨s, h⟩ x z ⟨lo, hi⟩ hz hz'
    have bounds := affine_between linear hz hz'
    refine ⟨by linarith, ?_⟩
    cases same
    · exact lt_of_le_of_lt hi (lt_of_lt_of_le h bounds.1)
    · exact lt_of_le_of_lt bounds.2 (lt_of_lt_of_le h lo)

/-- The clipped cells must cover exactly the possible second observations.
Checking each cell's endpoints then covers the complete closed rectangle. -/
theorem piecewise_iff {Cell : Type*} (positive same : Bool) (he : 0 ≤ e) (z f : ℝ)
    (left right : Cell → ℝ) (nonempty : ∀ i, left i ≤ right i)
    (cover : ∀ u, |u-z| ≤ f ↔ ∃ i, left i ≤ u ∧ u ≤ right i)
    (linear : ∀ i, affineOn T (left i) (right i)) :
    (∀ p, admits e f (y,z) p → correct T positive same p.1 p.2) ↔
      ∀ i, passes T positive same y e (left i) (right i) := by
  constructor
  · intro read i
    apply (cell_iff positive same he (nonempty i) (linear i)).mp
    intro x u hx lo hi
    exact read (x,u) ⟨hx, (cover u).mpr ⟨i, lo, hi⟩⟩
  · intro cells p hp
    obtain ⟨i, lo, hi⟩ := (cover p.2).mp hp.2
    exact (cell_iff positive same he (nonempty i) (linear i)).mpr (cells i) p.1 p.2 hp.1 lo hi

#print axioms cell_iff
#print axioms piecewise_iff

end
end Platonic.SecondProbe
