/-
A local calibration constraint, independent of forecasts and statistical tests.
At pristine strength compare the fixed-state tangent modulus, normalized by
its unstrained value, with the initial fractional softening rate times the
small-perturbation recovery time. No trajectory or global risk bound.
-/
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.R0Monotone
import Foundation.Rung0_Substrate.SettledLattice

open Foundation.Bessel Foundation.Rung0 Filter Topology
namespace ResponseConstraint
noncomputable section

def leak (K : ℝ) := R0 K / K

def gap (K : ℝ) := leak K - (1 - R0 K ^ 2 - leak K)

def liveWrite (K x : ℝ) := leak K / gap K * (1 - Real.cos x)

def materialWrite (k c b t : ℝ) := k * (t - 1) / (c*b)

/-- The Bessel derivative fixes the recovery calibration at the rest strength. -/
theorem relaxation (K η : ℝ) (hK : 0 < K) :
    HasDerivAt (fun y => η * (R0 y - leak K * y)) (-η * gap K) K := by
  have h := ((hasDerivAt_R0 K hK.ne').sub
    ((hasDerivAt_id' K).const_mul (leak K))).const_mul η
  exact h.congr_deriv (by unfold gap leak; ring)

theorem gap_pos (K : ℝ) (hK : 0 < K) : 0 < gap K := by
  have h : 1 - R0 K ^ 2 < 2 * R0 K / K := by
    rw [lt_div_iff₀ hK]
    simpa only [mul_comm K] using scha_sharp K hK
  rw [mul_div_assoc] at h
  unfold gap leak
  linarith

/-- Start at strength K. Normalize the instantaneous decrease by K and
multiply by τ, with the same parameters as the live observer. -/
theorem live_rate (K τ x : ℝ) (hK : 0 < K) (ht : 0 < τ) :
    -τ * clrDrift (1 / (τ * gap K)) (2 / leak K) (Real.cos x) K / K =
    liveWrite K x := by
  have hg := gap_pos K hK
  have hr := JointCoherenceConvergence.R0_pos_of_pos K hK
  unfold clrDrift liveWrite leak
  field_simp
  ring

/-- Normalized force at fixed strength, allowing any common angle scale. -/
theorem live_tangent (a d : ℝ) (ha : a ≠ 0) :
    HasDerivAt (fun u => Real.sin (a*u)/a) (Real.cos (a*d)) d := by
  have h := (Real.hasDerivAt_sin (a*d)).comp d ((hasDerivAt_id' d).const_mul a)
  exact (h.div_const a).congr_deriv (by field_simp)

/-- Normalized source force at zero internal state. -/
theorem material_tangent (b d : ℝ) (hb : 0 < b) :
    HasDerivAt (fun u => u / Real.sqrt (1+b*u^2))
      (1 / (Real.sqrt (1+b*d^2))^3) d := by
  have hp : 0 < 1+b*d^2 := by positivity
  have ht := Real.sqrt_pos.mpr hp
  have h := ((((hasDerivAt_id' d).pow 2).const_mul b).const_add 1).sqrt hp.ne'
  refine ((hasDerivAt_id' d).div h ht.ne').congr_deriv ?_
  norm_num [Pi.pow_apply]
  field_simp
  nlinarith [Real.sq_sqrt hp.le]

/-- At pristine material state z=0, c τ dz/dt = W, so the rate of
1-exp(-z) times τ equals W/c. -/
theorem material_rate (k b c τ d t : ℝ) (z : ℝ → ℝ)
    (ht : 0 < τ) (hc : 0 < c) (hb : 0 < b) (h0 : z t = 0)
    (hz : HasDerivAt z (k * (Real.sqrt (1+b*d^2)-1) / b / (c*τ)) t) :
    HasDerivAt (fun u => τ * (1 - Real.exp (-z u)))
      (materialWrite k c b (Real.sqrt (1+b*d^2))) t := by
  refine ((hz.neg.exp.const_sub 1).const_mul τ).congr_deriv ?_
  simp only [Pi.neg_apply, h0, neg_zero, Real.exp_zero, materialWrite]
  field_simp

/-- A rational enclosure of the actual Bessel ratio on the relevant range.
At a positive maximum of the excess, the Riccati equation gives a negative
derivative, contrary to the left-hand slopes. -/
theorem ratio_bound (K : ℝ) (hK : 0 < K) (hhi : K ≤ 11/10) :
    (2 + 233/1000*K^2) * R0 K ≤ K := by
  let f := fun x : ℝ => (2 + 233/1000*x^2) * R0 x - x
  have cont : Continuous f := (Continuous.mul (by fun_prop) continuous_R0).sub continuous_id
  obtain ⟨x, hx, hm⟩ := isCompact_Icc.exists_isMaxOn
    (Set.nonempty_Icc.mpr hK.le) cont.continuousOn
  by_contra! he
  have hxpos : 0 < f x := lt_of_lt_of_le (show 0 < f K from sub_pos.mpr he)
    (hm (Set.right_mem_Icc.mpr hK.le))
  have xp : 0 < x := lt_of_le_of_ne hx.1 (by
    intro h
    rw [← h] at hxpos
    simp [f, R0_zero] at hxpos)
  let A := 2 + 233/1000*x^2
  have ha : 0 < A := by unfold A; positivity
  have more : x < A*R0 x := sub_pos.mp hxpos
  have rp := JointCoherenceConvergence.R0_pos_of_pos x xp
  have hd : HasDerivAt f
      (2*(233/1000)*x*R0 x + A*(1 - R0 x^2 - R0 x/x) - 1) x := by
    have dh := (((((hasDerivAt_id' x).pow 2).const_mul (233/1000 : ℝ)).const_add 2).mul
      (hasDerivAt_R0 x xp.ne')).sub (hasDerivAt_id' x)
    apply dh.congr_deriv
    unfold A
    simp only [Pi.pow_apply, Nat.cast_ofNat, Nat.reduceSub, pow_one]
    ring
  have nonneg : 0 ≤ 2*(233/1000)*x*R0 x + A*(1 - R0 x^2 - R0 x/x) - 1 := by
    apply ge_of_tendsto hd.tendsto_slope_zero_left
    filter_upwards [Ioo_mem_nhdsLT (show -x < 0 by linarith)] with u hu
    have incl : x+u ∈ Set.Icc (0:ℝ) K :=
      ⟨by linarith [hu.1], by linarith [hu.2,hx.2]⟩
    rw [smul_eq_mul]
    exact mul_nonneg_of_nonpos_of_nonpos (inv_nonpos.mpr hu.2.le) (sub_nonpos.mpr (hm incl))
  have upper : A ≤ 2 + 233/1000*(11/10)^2 := by
    unfold A
    exact add_le_add_right (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ xp.le (hx.2.trans hhi) 2) (by norm_num)) _
  have h1 : 1 < A*(R0 x/x) := by
    rw [← mul_div_assoc, lt_div_iff₀ xp, one_mul]
    exact more
  have h2 : x*R0 x < A*(R0 x)^2 := by linarith [mul_lt_mul_of_pos_right more rp]
  have h3 : 233/1000 * x < (1-2*(233/1000))*R0 x := by
    linarith [mul_le_mul_of_nonneg_right upper rp.le]
  have haeq : A = 2 + 233/1000*x^2 := rfl
  linarith only [h1, h2, mul_lt_mul_of_pos_right h3 xp, nonneg, haeq]

/-- Uniform lower bound on the slope tying softening to lost tangent stiffness. -/
theorem live_bound (K : ℝ) (hK : 0 < K) (hhi : K ≤ 11/10) :
    4 < leak K / gap K := by
  let A := 2 + 233/1000*K^2
  have ha : 0 < A := by unfold A; positivity
  have h := ratio_bound K hK hhi
  have h0 := JointCoherenceConvergence.R0_pos_of_pos K hK
  have hl : A * leak K ≤ 1 := by
    rw [leak, ← mul_div_assoc, div_le_iff₀ hK, one_mul]
    exact h
  have hs : (A * R0 K)^2 ≤ K^2 := pow_le_pow_left₀ (mul_pos ha h0).le h 2
  have ht : 7*A + 4*K^2 < 4*A^2 := by
    unfold A
    linarith only [sq_nonneg (K^2 - 121/100), pow_le_pow_left₀ hK.le hhi 2]
  have hq : A^2 * (7*leak K + 4*R0 K^2) < A^2 * 4 := by
    linarith only [mul_le_mul_of_nonneg_left hl ha.le, hs, ht]
  have hu := lt_of_mul_lt_mul_left hq (sq_nonneg A)
  rw [lt_div_iff₀ (gap_pos K hK)]
  unfold gap
  linarith

/-- The opposite bound holds throughout a finite nonzero strain interval. -/
theorem material_bound (k b c d : ℝ)
    (hk : k ≤ 11/10) (hb : 7/10 ≤ b) (hhi : b ≤ 11/10)
    (hc : 8/25 ≤ c) (h0 : d ≠ 0) (hd : d^2 ≤ 121/100) :
    let t := Real.sqrt (1+b*d^2)
    materialWrite k c b t < 4 * (1 - 1/t^3) := by
  let t := Real.sqrt (1+b*d^2)
  have bp : 0 < b := by linarith
  have cp : 0 < c := by linarith
  have td : t^2 = 1+b*d^2 := Real.sq_sqrt (by positivity)
  have tp : 0 < t := Real.sqrt_pos.mpr (by positivity)
  have t1 : 1 < t := by nlinarith [mul_pos bp (sq_pos_of_ne_zero h0)]
  have t2 : t ≤ 8/5 := by
    have h := mul_le_mul hhi hd (sq_nonneg d) (by norm_num)
    nlinarith
  have ha := mul_le_mul_of_nonneg_right hk (pow_pos tp 3).le
  have hl := mul_le_mul hc hb (by norm_num) cp.le
  have h3 : t^3 ≤ 4/5 * (t^2+t+1) := by
    linarith [mul_le_mul_of_nonneg_right t2 (sq_nonneg t),
      mul_le_mul_of_nonneg_right t2 tp.le]
  have ht : 0 < t^2+t+1 := by positivity
  have hs : k*t^3 < 4 * (c*b)*(t^2+t+1) := by
    linarith only [ha, h3, mul_le_mul_of_nonneg_right hl ht.le, ht]
  have h := mul_lt_mul_of_pos_right hs (sub_pos.mpr t1)
  change k * (t-1) / (c*b) < 4 * (1 - 1/t^3)
  field_simp
  linarith

/-- No single angle conversion can match both local responses. The write
rates are in each law's own linearized recovery units. -/
theorem incompatible (K k b c a d : ℝ) (hK : 0 < K) (hhi : K ≤ 11/10)
    (hk : k ≤ 11/10) (hb : 7/10 ≤ b) (hmax : b ≤ 11/10)
    (hc : 8/25 ≤ c) (h0 : d ≠ 0) (hd : d^2 ≤ 121/100)
    (matchModulus : Real.cos (a*d) = 1 / (Real.sqrt (1+b*d^2))^3) :
    materialWrite k c b (Real.sqrt (1+b*d^2)) < liveWrite K (a*d) := by
  have h := material_bound k b c d hk hb hmax hc h0 hd
  dsimp only at h
  rw [← matchModulus] at h
  exact h.trans_le (mul_le_mul_of_nonneg_right (live_bound K hK hhi).le
    (sub_nonneg.mpr (Real.cos_le_one _)))

end
end ResponseConstraint

#print axioms ResponseConstraint.relaxation
#print axioms ResponseConstraint.gap_pos
#print axioms ResponseConstraint.live_rate
#print axioms ResponseConstraint.live_tangent
#print axioms ResponseConstraint.material_tangent
#print axioms ResponseConstraint.material_rate
#print axioms ResponseConstraint.ratio_bound
#print axioms ResponseConstraint.live_bound
#print axioms ResponseConstraint.material_bound
#print axioms ResponseConstraint.incompatible
