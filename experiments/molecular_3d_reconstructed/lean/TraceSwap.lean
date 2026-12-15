import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Two-channel matching and the choice of control

PROVEN (Lean 4) for squared distances in standardized coordinates.
The two non-memory costs include every field that stays fixed.
A permutation of an entire scalar column preserves its pooled scale.
This lemma treats that common scale as given. Floating-point drift and
solver behavior are outside the theorem.
-/

namespace Molecular3D.TraceSwap

noncomputable section

/-- Static costs i and j correspond to the identity and cross match. -/
def cost (i j a b x y : ℝ) : ℝ :=
  min (i + (a-x)^2 + (b-y)^2) (j + (a-y)^2 + (b-x)^2)

/-- Swapping both memories globally leaves both candidate costs unchanged. -/
theorem global_exchange (i j a b x y : ℝ) :
    cost i j b a y x = cost i j a b x y := by
  unfold cost
  congr 1 <;> ring

/-- A query-only swap need not preserve the minimizing cost. -/
theorem local_exchange_witness :
    cost 0 2 1 0 0 1 > cost 0 2 0 1 0 1 := by
  norm_num [cost, min_def]

end

#print axioms global_exchange
#print axioms local_exchange_witness

end Molecular3D.TraceSwap
