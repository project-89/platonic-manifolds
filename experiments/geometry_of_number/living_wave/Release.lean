/-
Supporting local facts for a matched intervention. The theorem assumes the
displayed release data. It grants no numerical or prediction result.
-/
import Foundation.Rung0_Substrate.CLR

open Foundation.Rung0
namespace WaveRelease
noncomputable section

/-- Right and left strains are both expressed as neighbour minus centre. -/
def accel (g : ℝ) (v right left kr kl : ℝ → ℝ) (s : ℝ) :=
  kr s * Real.sin (right s) + kl s * Real.sin (left s) - g * v s

/-- The live and release-frozen clones exert equal initial force. Their
acceleration derivatives can already differ. Here t belongs to smooth,
locally extended *quiet* trajectories on both sides of the fork. -/
theorem release_jerk (η r g t a vr vl : ℝ)
    (v w right left right₀ left₀ kr kl : ℝ → ℝ)
    (hv : v t = w t) (hr : right t = right₀ t) (hl : left t = left₀ t)
    (dv : HasDerivAt v a t) (dw : HasDerivAt w a t)
    (dr : HasDerivAt right vr t) (dr₀ : HasDerivAt right₀ vr t)
    (dl : HasDerivAt left vl t) (dl₀ : HasDerivAt left₀ vl t)
    (dkr : HasDerivAt kr (clrDrift η r (Real.cos (right t)) (kr t)) t)
    (dkl : HasDerivAt kl (clrDrift η r (Real.cos (left t)) (kl t)) t) :
    let live := accel g v right left kr kl
    let cut := accel g w right₀ left₀ (fun _ => kr t) (fun _ => kl t)
    live t = cut t ∧
    HasDerivAt (fun s => live s - cut s)
      (clrDrift η r (Real.cos (right t)) (kr t) * Real.sin (right t) +
       clrDrift η r (Real.cos (left t)) (kl t) * Real.sin (left t)) t := by
  dsimp only
  constructor
  · simp only [accel, hv, hr, hl]
  · have h := (((dkr.mul dr.sin).add (dkl.mul dl.sin)).sub (dv.const_mul g)).sub
       (((dr₀.sin.const_mul (kr t)).add (dl₀.sin.const_mul (kl t))).sub (dw.const_mul g))
    exact h.congr_deriv (by rw [hr, hl]; ring)

/-- A changing forecast helps exactly when it corrects enough of the
error of the cut clone to pay for the size of the change. -/
theorem forecast_gain {n : ℕ} (y cut change : Fin n → ℝ) :
    (∑ i, (y i - cut i)^2) - (∑ i, (y i - (cut i + change i))^2) =
    2 * (∑ i, (y i - cut i) * change i) - ∑ i, (change i)^2 := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

end
end WaveRelease

#print axioms WaveRelease.release_jerk
#print axioms WaveRelease.forecast_gain
