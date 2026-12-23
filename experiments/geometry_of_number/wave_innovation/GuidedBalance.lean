/-
Extension of WaveBalance.driven_balance to a causal writer with an external
input. Pointwise continuous result only. Observation jumps are separate.
-/
import InnovationPort
import WaveBalance

open Foundation.Rung0 Foundation.Rung0.JointCoherenceAscent InnovationPort WaveBalance
namespace GuidedBalance
noncomputable section
variable {n m : ℕ}

def injection (g : BondGraph n m) (η r : ℝ) (φ : Fin n → ℝ) (k q : Fin m → ℝ)
    (e : Fin m) : ℝ :=
  let c := Real.cos (bondDiff g φ e)
  (c - clrCostSlope r (k e)) * externalDrift η (q e) c (k e)

/-- Same mechanical force as WaveBalance, with a signed measurement contribution. -/
theorem gated_balance (g : BondGraph n m) (η r t : ℝ) (hr : r ≠ 0) (q : Fin m → ℝ)
    (M γ u a : Fin n → ℝ) (φ v : ℝ → Fin n → ℝ) (k : ℝ → Fin m → ℝ)
    (hpos : ∀ e, 0 < k t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ s i) (v t i) t)
    (hv : ∀ i, HasDerivAt (fun s => v s i) (a i) t)
    (ha : ∀ i, M i * a i = -phaseGrad g (φ t) (k t) i - γ i * v t i + u i)
    (hk : ∀ e, HasDerivAt (fun s => k s e)
      (clrDrift η r (agreement (q e) (Real.cos (bondDiff g (φ t) e))) (k t e)) t) :
    HasDerivAt (fun s => score g r M (φ s) (v s) (k s))
      ((∑ i, γ i * (v t i)^2) + (∑ e, writing g η r (φ t) (k t) e) +
        (∑ e, injection g η r (φ t) (k t) q e) - ∑ i, u i * v t i) t := by
  let rot := fun e => k t e * Real.sin (bondDiff g (φ t) e) * (v t (g.src e) - v t (g.dst e))
  have hb : ∀ e, HasDerivAt
      (fun s => k s e * Real.cos (bondDiff g (φ s) e) - clrCost r (k s e))
      (writing g η r (φ t) (k t) e + injection g η r (φ t) (k t) q e - rot e) t := by
    intro e
    have hd : HasDerivAt (fun s => bondDiff g (φ s) e) (v t (g.src e) - v t (g.dst e)) t :=
      (hφ (g.src e)).sub (hφ (g.dst e))
    have hc := (Real.hasDerivAt_cos (bondDiff g (φ t) e)).comp t hd
    refine (gated_port η r (q e) t _ (fun s => Real.cos (bondDiff g (φ s) e))
      (fun s => k s e) (hpos e) hr hc (hk e)).congr_deriv ?_
    simp only [writing, rot, injection]
    ring
  have hf : HasDerivAt (fun s => freeCapital g r (φ s) (k s))
      (∑ e, (writing g η r (φ t) (k t) e + injection g η r (φ t) (k t) q e - rot e)) t := by
    convert HasDerivAt.sum (u := Finset.univ) (fun e _ => hb e) using 1
    funext s
    simp [freeCapital, Finset.sum_sub_distrib]
  have hi : ∀ i, HasDerivAt (fun s => M i * (v s i)^2 / 2)
      (-(v t i * phaseGrad g (φ t) (k t) i) - γ i*(v t i)^2 + u i*v t i) t := by
    intro i
    refine ((((hv i).pow 2).const_mul (M i)).div_const 2).congr_deriv ?_
    convert congrArg (fun x => v t i * x) (ha i) using 1 <;> ring
  have ht : HasDerivAt (fun s => ∑ i, M i * (v s i)^2 / 2)
      (∑ i, (-(v t i * phaseGrad g (φ t) (k t) i) - γ i*(v t i)^2 + u i*v t i)) t := by
    convert HasDerivAt.sum (u := Finset.univ) (fun i _ => hi i) using 1
    funext s
    simp
  refine (hf.sub ht).congr_deriv ?_
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib, rot]
  rw [sum_mul_phaseGrad]
  ring

/-- The scalar control matches total instantaneous suppression at that state. -/
theorem scalar_match (gain weight : Fin m → ℝ) (mean : ℝ)
    (hm : (∑ i, weight i) * mean = ∑ i, weight i * gain i) :
    (∑ i, weight i * (1 - mean)) = ∑ i, weight i * (1 - gain i) := by
  simp only [mul_sub, mul_one, Finset.sum_sub_distrib]
  rw [← Finset.sum_mul, hm]

/-- In whitened coordinates, the signed score is half the reduction in
squared error for a proposed observation displacement. -/
theorem directional_score (y z : Fin n → ℝ) :
    2 * (∑ i, (y i * z i - (z i)^2 / 2)) =
      ∑ i, ((y i)^2 - (y i-z i)^2) := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

end
end GuidedBalance

#print axioms GuidedBalance.gated_balance
#print axioms GuidedBalance.scalar_match
#print axioms GuidedBalance.directional_score
