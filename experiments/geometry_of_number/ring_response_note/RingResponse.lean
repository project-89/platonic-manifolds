/-
Two placements of the same four pairs of positive bonds on a reciprocal ring.
This is a local analytic calibration. The physical inputs are supplied.
The theorems concern instantaneous rates and a conditional short-time sign.
They make no claim about prediction on new data or numerical integration.
-/
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.R0Monotone
import Foundation.Rung0_Substrate.SettledLattice

open Foundation.Bessel Foundation.Rung0 Filter Topology

namespace RingResponse
noncomputable section

/-- Difference A minus B of a sum over all eight edges.
The arguments of f are agreement and strength. Each pair occurs twice. -/
def gap (f : ℝ → ℝ → ℝ) : ℝ :=
  2 * (f 0 (1/4) + f 1 (11/4) + f 0 (21/4) + f (1/3) (31/4)) -
  2 * (f 0 (11/4) + f 1 (21/4) + f 0 (31/4) + f (1/3) (1/4))

/-- A pair of edges 0 → u → 0 with the same initial strength. -/
def pair (f : ℝ → ℝ → ℝ) (u k : ℝ) : ℝ :=
  f (Real.cos u) k + f (Real.cos (-u)) k

def ringSum (f : ℝ → ℝ → ℝ) (a b c d : ℝ) : ℝ :=
  pair f (Real.pi/2) a + pair f 0 b + pair f (Real.pi/2) c +
    pair f (Real.arccos (1/3)) d

theorem phase_placement (f : ℝ → ℝ → ℝ) :
    ringSum f (1/4) (11/4) (21/4) (31/4) -
    ringSum f (11/4) (21/4) (31/4) (1/4) = gap f := by
  have hc : Real.cos (Real.arccos (1/3)) = 1/3 :=
    Real.cos_arccos (by norm_num) (by norm_num)
  simp only [ringSum, pair, Real.cos_neg, Real.cos_pi_div_two, Real.cos_zero, hc, gap]
  ring

/-- At one strength, the affine gain can reproduce the value and the
derivative of the living drift along every differentiable input path. -/
theorem tangent_match (η r t c' k' : ℝ) (c k : ℝ → ℝ)
    (hc : HasDerivAt c c' t) (hk : HasDerivAt k k' t) (hpos : 0 < k t) :
    let b := 1 - R0 (k t)^2 - R0 (k t) / k t
    let approx := fun s => η * (c s * (R0 (k t) + b * (k s - k t)) - 2*k s/r)
    clrDrift η r (c t) (k t) = approx t ∧
    HasDerivAt (fun s => clrDrift η r (c s) (k s) - approx s) 0 t := by
  dsimp only
  constructor
  · simp [clrDrift]
  · have hR := (hasDerivAt_R0 (k t) hpos.ne').comp t hk
    have hT := ((hk.sub_const (k t)).const_mul
      (1 - R0 (k t)^2 - R0 (k t) / k t)).const_add (R0 (k t))
    have hcost := (hk.const_mul 2).div_const r
    have h := (((hc.mul hR).sub hcost).const_mul η).sub
      (((hc.mul hT).sub hcost).const_mul η)
    convert h using 1
    simp

/-- Allows any separate response to agreement or strength and a quadratic
gain multiplying agreement. This includes the affine tangent gain. -/
theorem simple_gap (f g : ℝ → ℝ) (a b d : ℝ) :
    gap (fun c k => f c + g k + c * (a + b*k + d*k^2)) = 0 := by
  unfold gap
  ring

/-- The free capital and the jump from an aligned copy agree for every
bond cost. This does not equate the full histories of external work. -/
theorem equal_preparation (cost : ℝ → ℝ) :
    gap (fun c k => k*c - cost k) = 0 ∧
    gap (fun c k => k*(c-1)) = 0 := by
  constructor <;> unfold gap <;> ring

/-- Exact dependence of the measurement on the third finite difference. -/
theorem gain_gap (g : ℝ → ℝ) (η r : ℝ) :
    gap (fun c k => η * (c * g k - 2*k/r)) =
    (2*η/3) * (g (31/4) - 3*g (21/4) + 3*g (11/4) - g (1/4)) := by
  unfold gap
  ring

theorem clr_gap (η r : ℝ) :
    gap (clrDrift η r) =
    (2*η/3) * (R0 (31/4) - 3*R0 (21/4) + 3*R0 (11/4) - R0 (1/4)) :=
  gain_gap R0 η r

/-- Two different gains can agree at every sampled strength. -/
theorem grid_alias (g : ℝ → ℝ) (η r a : ℝ) :
    gap (fun c k => η * (c * (g k + a*(k-1/4)*(k-11/4)*(k-21/4)*(k-31/4)) - 2*k/r))
    = gap (fun c k => η * (c * g k - 2*k/r)) := by
  rw [gain_gap (fun k => g k + a*(k-1/4)*(k-11/4)*(k-21/4)*(k-31/4)), gain_gap g]
  norm_num

private theorem lower (k a : ℝ) (hk : 0 < k)
    (hl : 2*a < k*(1-a^2)) : a < R0 k := by
  have h0 : 0 < R0 k := by
    have h := R0_strictMonoOn (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hk.le) hk
    rwa [R0_zero] at h
  by_contra! h
  have hs : R0 k ^ 2 ≤ a ^ 2 := pow_le_pow_left₀ h0.le h 2
  have hm := mul_le_mul_of_nonneg_left (sub_le_sub_left hs 1) hk.le
  linarith [scha_sharp k hk]

/-- Strict rational certificate, with the Bessel inequalities imported
from Foundation. No floating point bounds or assumed concavity. -/
theorem bessel_difference :
    3/25 < R0 (31/4) - 3*R0 (21/4) + 3*R0 (11/4) - R0 (1/4) := by
  have h₀ := SettledLattice.R0_lt_half (k := 1/4) (by norm_num)
  have h₁ := lower (11/4) (7/10) (by norm_num) (by norm_num)
  have h₂ : R0 (21/4) < 91/100 := by
    have hd := R0_deriv_pos (21/4) (by norm_num)
    by_contra! h
    have hs := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 91/100) h 2
    linarith
  have h₃ := lower (31/4) (7/8) (by norm_num) (by norm_num)
  linarith

theorem positive_response (η r : ℝ) (hη : 0 < η) :
    2*η/25 < gap (clrDrift η r) := by
  rw [clr_gap]
  linarith [mul_lt_mul_of_pos_left bessel_difference hη]

/-- Same geometry, twice every strength. Only the physical input changes. -/
def twice (f : ℝ → ℝ → ℝ) : ℝ := gap fun c k => f c (2*k)

theorem cubic_scaling (f g : ℝ → ℝ) (a b d e : ℝ) :
    let rule := fun c k => f c + g k + c * (a + b*k + d*k^2 + e*k^3)
    twice rule = 8 * gap rule := by
  dsimp only [twice, gap]
  ring

theorem twice_bound (η r : ℝ) (hη : 0 < η) :
    twice (clrDrift η r) < 8*η/15 := by
  have hlo := lower (1/2) (1/5) (by norm_num) (by norm_num)
  have hmid : R0 (11/2) < R0 (21/2) :=
    R0_strictMonoOn (Set.mem_Ici.mpr (by norm_num)) (Set.mem_Ici.mpr (by norm_num))
      (by norm_num)
  have hhi := R0_lt_one (31/2)
  have h : R0 (31/2) - 3*R0 (21/2) + 3*R0 (11/2) - R0 (1/2) < 4/5 := by
    linarith
  have he : twice (clrDrift η r) =
      (2*η/3) * (R0 (31/2) - 3*R0 (21/2) + 3*R0 (11/2) - R0 (1/2)) := by
    unfold twice gap clrDrift
    ring_nf
  rw [he]
  linarith [mul_lt_mul_of_pos_left h hη]

/-- An interpolating cubic can tie on the first input. Every fixed
cubic gain misses the second input if it ties on the first. -/
theorem two_scale_separation (η r : ℝ) (hη : 0 < η) :
    8*η/75 < 8 * gap (clrDrift η r) - twice (clrDrift η r) := by
  linarith [positive_response η r hη, twice_bound η r hη]

/-- Every cosine moment is bounded above by the normalizer. -/
private theorem moment_cap (n : ℕ) (k : ℝ) : In n k ≤ I0 k := by
  unfold In I0
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  refine intervalIntegral.integral_mono_on Real.pi_pos.le ?_ ?_ ?_
  · exact (by fun_prop : Continuous fun x : ℝ =>
      Real.exp (k * Real.cos x) * Real.cos (n * x)).intervalIntegrable _ _
  · exact (by fun_prop : Continuous fun x : ℝ =>
      Real.exp (k * Real.cos x)).intervalIntegrable _ _
  · intro x _
    exact mul_le_of_le_one_right (Real.exp_pos _).le (Real.cos_le_one _)

/-- Use the actual integral recurrence to enclose the ratio at rational
arguments. After clearing I₀ the remaining inequalities are linear. -/
local macro "moment_bounds" k:term:max : tactic =>
  `(tactic| (
    have u := moment_cap 11 $k
    have v := moment_cap 10 $k
    have p := I0_pos $k
    have r0 := In_recurrence 0 $k
    have r1 := In_recurrence 1 $k
    have r2 := In_recurrence 2 $k
    have r3 := In_recurrence 3 $k
    have r4 := In_recurrence 4 $k
    have r5 := In_recurrence 5 $k
    have r6 := In_recurrence 6 $k
    have r7 := In_recurrence 7 $k
    have r8 := In_recurrence 8 $k
    have r9 := In_recurrence 9 $k
    norm_num [In_zero, In_one] at r0 r1 r2 r3 r4 r5 r6 r7 r8 r9
    linarith only [p, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, u, v]))

theorem quarter_difference :
    R0 (31/16) - 3*R0 (21/16) + 3*R0 (11/16) - R0 (1/16) < -(3/1000) := by
  have h₀ := lower (1/16) (31/1000) (by norm_num) (by norm_num)
  have h₁ : R0 (11/16) < 325/1000 := by
    apply (div_lt_iff₀ (I0_pos (11/16))).mpr
    moment_bounds (11/16)
  have h₂ : 545/1000 < R0 (21/16) := by
    apply (lt_div_iff₀ (I0_pos (21/16))).mpr
    moment_bounds (21/16)
  have h₃ : R0 (31/16) < 688/1000 := by
    apply (div_lt_iff₀ (I0_pos (31/16))).mpr
    moment_bounds (31/16)
  linarith

/-- Exploratory choice of scale. The opposite sign is an exact inequality. -/
theorem quarter_response (η r : ℝ) (hη : 0 < η) :
    gap (fun c k => clrDrift η r c (k/4)) < -(η/500) := by
  have he : gap (fun c k => clrDrift η r c (k/4)) =
      (2*η/3) * (R0 (31/16) - 3*R0 (21/16) + 3*R0 (11/16) - R0 (1/16)) := by
    unfold gap clrDrift
    ring_nf
  rw [he]
  linarith [mul_lt_mul_of_pos_left quarter_difference hη]

set_option maxHeartbeats 2000000 in
/-- Endpoint inequalities for the narrow bracket. The numerators below are
outward roundings. Each inequality is verified from the integral recurrence. -/
theorem endpoint_signs (η r : ℝ) (hη : 0 < η) :
    gap (fun c k => clrDrift η r c (2799/10000*k)) < 0 ∧
    0 < gap (fun c k => clrDrift η r c (7/25*k)) := by
  constructor
  · have h₀ : 349661/10000000 < R0 (2799/40000) := by
      apply (lt_div_iff₀ (I0_pos (2799/40000))).mpr
      moment_bounds (2799/40000)
    have h₁ : R0 (30789/40000) < 3589143/10000000 := by
      apply (div_lt_iff₀ (I0_pos (30789/40000))).mpr
      moment_bounds (30789/40000)
    have h₂ : 5884961/10000000 < R0 (58779/40000) := by
      apply (lt_div_iff₀ (I0_pos (58779/40000))).mpr
      moment_bounds (58779/40000)
    have h₃ : R0 (86769/40000) < 7236959/10000000 := by
      apply (div_lt_iff₀ (I0_pos (86769/40000))).mpr
      moment_bounds (86769/40000)
    have hs : R0 (86769/40000) - 3*R0 (58779/40000) + 3*R0 (30789/40000)
        - R0 (2799/40000) < 0 := by linarith
    have he : gap (fun c k => clrDrift η r c (2799/10000*k)) =
        (2*η/3) * (R0 (86769/40000) - 3*R0 (58779/40000) + 3*R0 (30789/40000)
        - R0 (2799/40000)) := by unfold gap clrDrift; ring_nf
    rw [he]
    exact mul_neg_of_pos_of_neg (by positivity) hs
  · have h₀ : R0 (7/100) < 349786/10000000 := by
      apply (div_lt_iff₀ (I0_pos (7/100))).mpr
      moment_bounds (7/100)
    have h₁ : 3590256/10000000 < R0 (77/100) := by
      apply (lt_div_iff₀ (I0_pos (77/100))).mpr
      moment_bounds (77/100)
    have h₂ : R0 (147/100) < 5886292/10000000 := by
      apply (div_lt_iff₀ (I0_pos (147/100))).mpr
      moment_bounds (147/100)
    have h₃ : 7238035/10000000 < R0 (217/100) := by
      apply (lt_div_iff₀ (I0_pos (217/100))).mpr
      moment_bounds (217/100)
    have hs : 0 < R0 (217/100) - 3*R0 (147/100) + 3*R0 (77/100)
        - R0 (7/100) := by linarith
    have he : gap (fun c k => clrDrift η r c (7/25*k)) =
        (2*η/3) * (R0 (217/100) - 3*R0 (147/100) + 3*R0 (77/100) - R0 (7/100)) := by
      unfold gap clrDrift
      ring_nf
    rw [he]
    exact mul_pos (by positivity) hs

/-- At least one instantaneous zero. There is no uniqueness claim. -/
theorem crossing (η r : ℝ) (hη : 0 < η) :
    ∃ s ∈ Set.Ioo (2799/10000:ℝ) (7/25), gap (fun c k => clrDrift η r c (s*k)) = 0 := by
  let f := fun s : ℝ => gap (fun c k => clrDrift η r c (s*k))
  have hc : Continuous f := by
    unfold f gap clrDrift
    have hR := continuous_R0
    fun_prop
  obtain ⟨hlo, hhi⟩ : f (2799/10000) < 0 ∧ 0 < f (7/25) := endpoint_signs η r hη
  obtain ⟨s, hs, he⟩ := intermediate_value_Icc (by norm_num : (2799/10000:ℝ) ≤ 7/25)
    hc.continuousOn (show (0:ℝ) ∈ Set.Icc (f (2799/10000)) (f (7/25)) from ⟨hlo.le, hhi.le⟩)
  exact ⟨s, ⟨lt_of_le_of_ne hs.1 (by rintro rfl; exact hlo.ne he),
             lt_of_le_of_ne hs.2 (by rintro rfl; exact hhi.ne he.symm)⟩, he⟩

/-- Every positive one-pole saturating gain has a positive contrast at
every positive scale, even when both its height and knee can vary. -/
theorem rational_positive (s η r a b : ℝ) (hs : 0 < s) (hη : 0 < η)
    (ha : 0 < a) (hb : 0 < b) :
    0 < gap (fun c k => η * (c * (a*(s*k)/(b+s*k)) - 2*(s*k)/r)) := by
  have he : gap (fun c k => η * (c * (a*(s*k)/(b+s*k)) - 2*(s*k)/r)) =
      (4*η*a*b*(5*s/2)^3) /
      ((b+s*(1/4))*(b+s*(11/4))*(b+s*(21/4))*(b+s*(31/4))) := by
    have hcancel : gap (fun c k => η * (c * (a*(s*k)/(b+s*k)) - 2*(s*k)/r)) =
        gap (fun c k => η * c * (a*(s*k)/(b+s*k))) := by
      unfold gap
      ring
    rw [hcancel]
    unfold gap
    field_simp
    ring
  rw [he]
  positivity

/-- D is the difference in total strengths. Conditional on its initial
value and derivative, a positive-rate signal persists for small delays. -/
theorem short_delay (η r : ℝ) (hη : 0 < η) (D : ℝ → ℝ)
    (hzero : D 0 = 0) (hd : HasDerivAt D (gap (clrDrift η r)) 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), 2*η/25 * t < D t := by
  have h := hd.tendsto_slope_zero_right.eventually
    (lt_mem_nhds (positive_response η r hη))
  filter_upwards [h, self_mem_nhdsWithin] with t ht htpos
  change 0 < t at htpos
  change 2*η/25 < t⁻¹ • (D (0+t) - D 0) at ht
  rw [zero_add, hzero, sub_zero, smul_eq_mul, ← div_eq_inv_mul] at ht
  exact (lt_div_iff₀ htpos).mp ht

/-- Conditional error budget for a finite read. The separate estimate
|D''| ≤ 676 for the dimensionless fixture is justified in the note. -/
theorem early_read (D V A : ℝ → ℝ)
    (hzero : D 0 = 0) (hinit : V 0 = gap (clrDrift 1 20))
    (hD : ∀ t ∈ Set.Icc (0:ℝ) (1/10000), HasDerivAt D (V t) t)
    (hV : ∀ t ∈ Set.Icc (0:ℝ) (1/10000), HasDerivAt V (A t) t)
    (hA : ∀ t ∈ Set.Ioo (0:ℝ) (1/10000), -676 ≤ A t) :
    1/1000000 < D (1/10000) := by
  have pos : (0:ℝ) < 1/10000 := by norm_num
  have hcont : ContinuousOn D (Set.Icc (0:ℝ) (1/10000)) :=
    fun t ht => (hD t ht).continuousAt.continuousWithinAt
  obtain ⟨s, hs, he⟩ := exists_hasDerivAt_eq_slope D V pos hcont
    (fun t ht => hD t (Set.Ioo_subset_Icc_self ht))
  have hsub : Set.Icc 0 s ⊆ Set.Icc (0:ℝ) (1/10000) :=
    fun _ ht => ⟨ht.1, ht.2.trans hs.2.le⟩
  have hc : ContinuousOn V (Set.Icc 0 s) :=
    fun t ht => (hV t (hsub ht)).continuousAt.continuousWithinAt
  obtain ⟨u, hu, hu'⟩ := exists_hasDerivAt_eq_slope V A hs.1 hc
    (fun t ht => hV t (hsub (Set.Ioo_subset_Icc_self ht)))
  have hb := mul_le_mul_of_nonneg_right (hA u ⟨hu.1, hu.2.trans hs.2⟩) hs.1.le
  rw [sub_zero, eq_div_iff hs.1.ne'] at hu'
  rw [hzero, sub_zero, sub_zero] at he
  linarith [positive_response 1 20 (by norm_num), hs.2]

/-- Reset phases on a *copy* to 0 on even sites and β on odd sites.
Summing the four even velocities reads each strength exactly once. -/
theorem phase_read (k₀ k₁ k₂ k₃ k₄ k₅ k₆ k₇ β : ℝ) :
    (k₀*Real.sin β - k₇*Real.sin (-β)) + (k₂*Real.sin β - k₁*Real.sin (-β)) +
    (k₄*Real.sin β - k₃*Real.sin (-β)) + (k₆*Real.sin β - k₅*Real.sin (-β)) =
    (k₀+k₁+k₂+k₃+k₄+k₅+k₆+k₇)*Real.sin β := by rw [Real.sin_neg]; ring

/-- The two incident strengths agree at the observation time. The two
phase forces need not have the same derivatives. Compare live motion to
the same local phase input with both strengths fixed at their initial value. -/
theorem feedback_derivative (p q left right : ℝ → ℝ) (t k d p' q' : ℝ)
    (hp : HasDerivAt p p' t) (hq : HasDerivAt q q' t)
    (hl : HasDerivAt left d t) (hr : HasDerivAt right d t)
    (hl0 : left t = k) (hr0 : right t = k) :
    HasDerivAt (fun u => left u * p u + right u * q u - k*(p u + q u))
      (d * (p t + q t)) t := by
  refine (((hl.mul hp).add (hr.mul hq)).sub ((hp.add hq).const_mul k)).congr_deriv ?_
  rw [hl0, hr0]
  ring

/-- Any common change of speed with matched initial velocity adds a
multiple of velocity to acceleration. Its normalized contrast vanishes. -/
theorem common_clock (a v w : ℝ) (hv : v ≠ 0) (hw : w ≠ 0) :
    a*v/v - a*w/w = 0 := by field_simp; ring

/-- The extra accelerations divided by the initial velocities are
the fractional rates of the incident bonds. Their difference is positive
between the pair at agreement 1/3 and the pair at agreement 0. -/
theorem feedback_contrast (η r k j : ℝ) (hη : 0 < η) (hk : 0 < k) (hj : 0 < j) :
    clrDrift η r (1/3) k / k - clrDrift η r 0 j / j = η * R0 k / (3*k) ∧
    0 < η * R0 k / (3*k) := by
  have hR : 0 < R0 k := by
    have h := R0_strictMonoOn (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hk.le) hk
    rwa [R0_zero] at h
  constructor
  · unfold clrDrift
    simp only [div_eq_mul_inv]
    field_simp
    ring
  · positivity

end
end RingResponse

#print axioms RingResponse.phase_placement
#print axioms RingResponse.tangent_match
#print axioms RingResponse.simple_gap
#print axioms RingResponse.equal_preparation
#print axioms RingResponse.gain_gap
#print axioms RingResponse.clr_gap
#print axioms RingResponse.grid_alias
#print axioms RingResponse.bessel_difference
#print axioms RingResponse.positive_response
#print axioms RingResponse.cubic_scaling
#print axioms RingResponse.twice_bound
#print axioms RingResponse.two_scale_separation
#print axioms RingResponse.quarter_difference
#print axioms RingResponse.quarter_response
#print axioms RingResponse.endpoint_signs
#print axioms RingResponse.crossing
#print axioms RingResponse.rational_positive
#print axioms RingResponse.short_delay
#print axioms RingResponse.early_read
#print axioms RingResponse.phase_read
#print axioms RingResponse.feedback_derivative
#print axioms RingResponse.common_clock
#print axioms RingResponse.feedback_contrast
