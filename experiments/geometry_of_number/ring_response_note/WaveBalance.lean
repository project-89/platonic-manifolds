/-
Passive versus externally driven reciprocal waves with the actual CLR cost.
All claims are conditional on the specified differential equations.
No trajectory existence, spectral interpretation or runtime claim is made.
-/
import Foundation.Rung0_Substrate.JointCoherenceAscent

open Foundation.Rung0 Foundation.Rung0.JointCoherenceAscent Filter Topology

namespace WaveBalance
noncomputable section
variable {n m : ℕ}

def score (g : BondGraph n m) (r : ℝ) (M φ v : Fin n → ℝ) (k : Fin m → ℝ) : ℝ :=
  freeCapital g r φ k - ∑ i, M i * (v i)^2 / 2

def writing (g : BondGraph n m) (η r : ℝ) (φ : Fin n → ℝ) (k : Fin m → ℝ)
    (e : Fin m) : ℝ :=
  clrMobility η (k e) * (clrCostSlope r (k e) - Real.cos (bondDiff g φ e)) ^ 2

/-- A moving bond contributes strictly to the balance when mobility is
nonnegative. Uses the actual drift, including its maintenance term. -/
theorem positive_writing (η r c k : ℝ) (hη : 0 ≤ η) (hr : r ≠ 0) (hk : 0 < k)
    (h : clrDrift η r c k ≠ 0) :
    0 < clrMobility η k * (clrCostSlope r k - c)^2 := by
  rw [clrDrift_eq_mobility_form η r c k hk hr] at h
  have hm : clrMobility η k ≠ 0 := fun h0 => h (by rw [h0]; ring)
  have hg : clrCostSlope r k - c ≠ 0 := fun h0 => h (by rw [h0, mul_zero])
  exact mul_pos (lt_of_le_of_ne (clrMobility_nonneg η k hη hk) (Ne.symm hm))
    (sq_pos_of_ne_zero hg)

/-- Pointwise inertial balance for a finite reciprocal graph. The driver
acts by torque u, so its signed power is subtracted from F minus kinetic energy. -/
theorem driven_balance (g : BondGraph n m) (η r t : ℝ) (hr : r ≠ 0)
    (M γ u a : Fin n → ℝ) (φ v : ℝ → Fin n → ℝ) (k : ℝ → Fin m → ℝ)
    (hpos : ∀ e, 0 < k t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ s i) (v t i) t)
    (hv : ∀ i, HasDerivAt (fun s => v s i) (a i) t)
    (ha : ∀ i, M i * a i = -phaseGrad g (φ t) (k t) i - γ i * v t i + u i)
    (hk : ∀ e, HasDerivAt (fun s => k s e)
      (clrDrift η r (Real.cos (bondDiff g (φ t) e)) (k t e)) t) :
    HasDerivAt (fun s => score g r M (φ s) (v s) (k s))
      ((∑ i, γ i * (v t i)^2) + (∑ e, writing g η r (φ t) (k t) e) -
        ∑ i, u i * v t i) t := by
  let rot := fun e => k t e * Real.sin (bondDiff g (φ t) e) * (v t (g.src e) - v t (g.dst e))
  have hb : ∀ e, HasDerivAt
      (fun s => k s e * Real.cos (bondDiff g (φ s) e) - clrCost r (k s e))
      (writing g η r (φ t) (k t) e - rot e) t := by
    intro e
    have hd : HasDerivAt (fun s => bondDiff g (φ s) e) (v t (g.src e) - v t (g.dst e)) t :=
      (hφ (g.src e)).sub (hφ (g.dst e))
    have hc := (Real.hasDerivAt_cos (bondDiff g (φ t) e)).comp t hd
    have hu := (clrCost_hasDerivAt r (k t e) (hpos e)).comp t (hk e)
    refine (((hk e).mul hc).sub hu).congr_deriv ?_
    simp only [Function.comp_apply, writing, rot, clrDrift_eq_mobility_form η r _ _ (hpos e) hr]
    ring
  have hf : HasDerivAt (fun s => freeCapital g r (φ s) (k s))
      (∑ e, (writing g η r (φ t) (k t) e - rot e)) t := by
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

/-- If the score returns to its starting value, nonnegative losses and a
single positive loss in the interior require net positive supplied work.
For zero drive this excludes a periodic orbit with ongoing bond changes. -/
theorem return_requires_work (F W loss : ℝ → ℝ) (a b t : ℝ)
    (hin : t ∈ Set.Ioo a b) (hreturn : F b = F a)
    (hbal : ∀ x ∈ Set.Icc a b, HasDerivAt (F + W) (loss x) x)
    (hpass : ∀ x ∈ Set.Ioo a b, 0 ≤ loss x) (hactive : 0 < loss t) :
    W a < W b := by
  have hmono : MonotoneOn (F + W) (Set.Icc a b) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc a b)
      (fun x hx => (hbal x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hbal x (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    rw [(hbal x (interior_subset hx)).deriv]
    exact hpass x (by simpa only [interior_Icc] using hx)
  by_contra! hw
  have hab := (hin.1.trans hin.2).le
  have hflat : (fun _ : ℝ => (F + W) a) =ᶠ[𝓝 t] (F + W) := by
    filter_upwards [isOpen_Ioo.mem_nhds hin] with x hx
    have hx' := Set.Ioo_subset_Icc_self hx
    refine le_antisymm (hmono (Set.left_mem_Icc.mpr hab) hx' hx.1.le) ?_
    apply (hmono hx' (Set.right_mem_Icc.mpr hab) hx.2.le).trans
    simp only [Pi.add_apply, hreturn]
    exact add_le_add_right hw _
  have hz := (hbal t (Set.Ioo_subset_Icc_self hin)).congr_of_eventuallyEq hflat
  exact hactive.ne' (hz.unique (hasDerivAt_const t ((F + W) a)))

end
end WaveBalance

#print axioms WaveBalance.positive_writing
#print axioms WaveBalance.driven_balance
#print axioms WaveBalance.return_requires_work
