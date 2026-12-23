/-
Local comparison of the normalized tangent moduli used by R-J5c.
Forces are differentiated at fixed internal state. No forecast bound.
-/
import Foundation.Rung0_Substrate.CLR

namespace ProbeCurvature
noncomputable section

def native (a d : ℝ) := Real.cos (a*d)
def material (b d : ℝ) := 1 / Real.sqrt (1+b*d^2)^3

theorem native_slope (a d : ℝ) :
    HasDerivAt (native a) (-a * Real.sin (a*d)) d := by
  have h := (Real.hasDerivAt_cos (a*d)).comp d ((hasDerivAt_id' d).const_mul a)
  exact h.congr_deriv (by ring)

theorem native_curve (a : ℝ) :
    HasDerivAt (fun d => deriv (native a) d) (-(a^2)) 0 := by
  have eq : (fun d => deriv (native a) d) = fun d => -a * Real.sin (a*d) :=
    funext fun d => (native_slope a d).deriv
  rw [eq]
  have h := (Real.hasDerivAt_sin (a*0)).comp 0 ((hasDerivAt_id' (0:ℝ)).const_mul a)
  exact (h.const_mul (-a)).congr_deriv (by simp; ring)

theorem material_slope (b d : ℝ) (hb : 0 < b) :
    HasDerivAt (material b) ((-3*b*d) / Real.sqrt (1+b*d^2)^5) d := by
  have hp : 0 < 1+b*d^2 := by positivity
  have ht := Real.sqrt_pos.mpr hp
  have h := ((((hasDerivAt_id' d).pow 2).const_mul b).const_add 1).sqrt hp.ne'
  refine ((hasDerivAt_const d (1:ℝ)).div (h.pow 3) (by exact pow_ne_zero _ ht.ne')).congr_deriv ?_
  norm_num [Pi.pow_apply]
  field_simp

theorem material_curve (b : ℝ) (hb : 0 < b) :
    HasDerivAt (fun d => deriv (material b) d) (-3*b) 0 := by
  have eq : (fun d => deriv (material b) d) =
      fun d => (-3*b*d) / Real.sqrt (1+b*d^2)^5 :=
    funext fun d => (material_slope b d hb).deriv
  rw [eq]
  have h := ((((hasDerivAt_id' (0:ℝ)).pow 2).const_mul b).const_add 1).sqrt (by norm_num)
  refine (((hasDerivAt_id' (0:ℝ)).const_mul (-3*b)).div (h.pow 5)
    (by norm_num [Pi.pow_apply])).congr_deriv ?_
  norm_num [Pi.pow_apply]

/-- The ratio of the two fixed-state curvature magnitudes for the selected
angle scale lies strictly between six and eleven on the entire source range. -/
theorem curve_ratio (b : ℝ) (lo : 7/10 ≤ b) (hi : b ≤ 11/10) :
    6 < |deriv (fun d => deriv (material b) d) 0| /
        |deriv (fun d => deriv (native (11/20)) d) 0| ∧
    |deriv (fun d => deriv (material b) d) 0| /
        |deriv (fun d => deriv (native (11/20)) d) 0| < 11 := by
  rw [(material_curve b (by linarith)).deriv, (native_curve (11/20)).deriv,
      abs_of_neg (show -3*b < 0 by linarith), abs_of_neg (show -((11/20:ℝ)^2) < 0 by norm_num)]
  rw [neg_neg, lt_div_iff₀ (by norm_num : 0 < ((11/20:ℝ)^2)),
      div_lt_iff₀ (by norm_num : 0 < ((11/20:ℝ)^2))]
  constructor <;> linarith

end
end ProbeCurvature

#print axioms ProbeCurvature.native_slope
#print axioms ProbeCurvature.native_curve
#print axioms ProbeCurvature.material_slope
#print axioms ProbeCurvature.material_curve
#print axioms ProbeCurvature.curve_ratio
