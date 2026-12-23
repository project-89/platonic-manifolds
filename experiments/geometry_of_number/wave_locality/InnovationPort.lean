/-
Prospective analytical accounting only. No efficacy or causal observer claim.
The measurement-dependent gate acts as an external input to the writer.
-/
import Foundation.Rung0_Substrate.JointCoherenceAscent
open Foundation.Rung0 Foundation.Rung0.JointCoherenceAscent

namespace InnovationPort
noncomputable section

def agreement (g c : ℝ) := 1 - g * (1 - c)

def externalDrift (η g c k : ℝ) := clrMobility η k * (1 - g) * (1 - c)

theorem decompose (η r g c k : ℝ) :
    clrDrift η r (agreement g c) k = clrDrift η r c k + externalDrift η g c k := by
  unfold agreement clrDrift externalDrift clrMobility
  ring

/-- Exact derivative of one capital term. The derivative of c supplies
the usual mechanical exchange. The final summand is external and signed. -/
theorem gated_port (η r g t w : ℝ) (c k : ℝ → ℝ)
    (hp : 0 < k t) (hr : r ≠ 0) (hc : HasDerivAt c w t)
    (hk : HasDerivAt k (clrDrift η r (agreement g (c t)) (k t)) t) :
    HasDerivAt (fun u => k u * c u - clrCost r (k u))
      (k t * w + clrMobility η (k t) * (clrCostSlope r (k t) - c t)^2 +
        (c t - clrCostSlope r (k t)) * externalDrift η g (c t) (k t)) t := by
  refine ((hk.mul hc).sub ((clrCost_hasDerivAt r (k t) hp).comp t hk)).congr_deriv ?_
  rw [decompose, clrDrift_eq_mobility_form η r _ _ hp hr]
  ring

/-- Returning to ordinary writing removes the external port. -/
theorem ordinary (η r c k : ℝ) :
    clrDrift η r (agreement 1 c) k = clrDrift η r c k ∧
    externalDrift η 1 c k = 0 := by
  simp [decompose, externalDrift]

/-- Even a bounded gate need not supply positive power. In particular,
if actual agreement falls below cost slope, suppressing softening
reduces the instantaneous capital gain from writing. -/
theorem sign (η r g c k : ℝ) (hk : 0 < k) (hη : 0 ≤ η)
    (hg : g ≤ 1) (hc : c ≤ 1) (hs : c ≤ clrCostSlope r k) :
    (c - clrCostSlope r k) * externalDrift η g c k ≤ 0 := by
  apply mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hs)
  exact mul_nonneg (mul_nonneg (clrMobility_nonneg η k hη hk) (sub_nonneg.mpr hg))
    (sub_nonneg.mpr hc)

end
end InnovationPort

#print axioms InnovationPort.decompose
#print axioms InnovationPort.gated_port
#print axioms InnovationPort.ordinary
#print axioms InnovationPort.sign
