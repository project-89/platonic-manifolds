import Mathlib.Data.Real.Basic

/- M2D-L7. Each value is the sum of fixed weighted token contributions
from one part of a candidate. The actual tokenization is a runtime premise. -/
namespace Molecular2D

variable {V Q : Type*} [AddCommGroup V]

/-- In this template, "contains" and "lacks" exchange clause positions.
The first two arguments also include the invariant prefix and conjunction. -/
def halogenPool (fixed contains lacks present absent : V) (lacksFirst : Bool) : V :=
  if lacksFirst then fixed + lacks + absent + contains + present
  else fixed + contains + present + lacks + absent

/-- The score may depend arbitrarily on the molecule and the pooled candidate. -/
theorem halogen_pool_tie (s : Q → V → ℝ) (q : Q)
    (fixed contains lacks a b : V) (order other : Bool) :
    s q (halogenPool fixed contains lacks a b order) =
    s q (halogenPool fixed contains lacks b a other) := by
  apply congrArg (s q)
  cases order <;> cases other <;> simp only [halogenPool, Bool.false_eq_true,
    if_false, if_true] <;> ac_rfl

/-- Correct assignment minus crossed assignment for two molecular queries. -/
noncomputable def halogenMargin (s : Q → V → ℝ) (x y : Q) (u v : V) : ℝ :=
  (s x u - s x v) + (s y v - s y u)

theorem halogen_pool_margin (s : Q → V → ℝ) (x y : Q)
    (fixed contains lacks a b : V) (order other : Bool) :
    halogenMargin s x y (halogenPool fixed contains lacks a b order)
      (halogenPool fixed contains lacks b a other) = 0 := by
  unfold halogenMargin
  rw [halogen_pool_tie s x fixed contains lacks a b order other,
      halogen_pool_tie s y fixed contains lacks a b order other]
  simp

/-- The clause roles are supplied. The scores are free to be poor. -/
def halogenRoles (lacksFirst : Bool) (first second : V) : V :=
  if lacksFirst then second - first else first - second

theorem halogen_role_order (s : Q → V → ℝ) (x y : Q) (a b : V) :
    halogenMargin s x y (halogenRoles true b a) (halogenRoles true a b) =
    halogenMargin s x y (halogenRoles false a b) (halogenRoles false b a) := by
  rfl

/-- Blindly treating the first position as present swaps the two candidates. -/
theorem halogen_position_flip (s : Q → V → ℝ) (x y : Q) (a b : V) :
    halogenMargin s x y (b - a) (a - b) = -halogenMargin s x y (a - b) (b - a) := by
  unfold halogenMargin
  rw [neg_add, neg_sub, neg_sub]

end Molecular2D
