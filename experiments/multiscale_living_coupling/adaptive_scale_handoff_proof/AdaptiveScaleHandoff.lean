import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

namespace Platonic.AdaptiveScaleHandoff

open Foundation.Rung0
open Foundation.Rung0.Spine
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.FiniteStepAlternatingCoherenceAscent
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung0.LivingLLGGyrotropicCoherence
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.HankelRealizationEntanglement
open Foundation.Rung0.ContinuousThoughtAndOscillatorRoutingLaws
open Foundation.Rung0.CoherenceCapitalLohe
open Foundation.Rung0.MaxwellMetriplecticCore
open Foundation.Rung0.SpectralFreeCoherenceCapital
open Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open scoped BigOperators RealInnerProductSpace

noncomputable section

/-- Principal-branch angle wrap into `(-π, π]`. -/
def wrapAngle (θ : ℝ) : ℝ :=
  θ - (2 * Real.pi) * ↑(⌈(θ - Real.pi) / (2 * Real.pi)⌉ : ℤ)

lemma wrapAngle_eq_self {θ : ℝ} (hlo : -Real.pi < θ) (hhi : θ ≤ Real.pi) :
    wrapAngle θ = θ := by
  unfold wrapAngle
  have hpi : 0 < 2 * Real.pi := by positivity
  have h1 : -1 < (θ - Real.pi) / (2 * Real.pi) := by
    rw [lt_div_iff₀ hpi]; linarith
  have h2 : (θ - Real.pi) / (2 * Real.pi) ≤ 0 := by
    rw [div_le_iff₀ hpi]; linarith
  have hceil : (⌈(θ - Real.pi) / (2 * Real.pi)⌉ : ℤ) = 0 := by
    exact Int.ceil_eq_iff.mpr ⟨by simpa using h1, by simpa using h2⟩
  rw [hceil]
  simp

lemma wrapAngle_pi_plus_eps {ε : ℝ} (hε0 : 0 < ε) (hεpi : ε ≤ Real.pi) :
    wrapAngle (Real.pi + ε) = ε - Real.pi := by
  unfold wrapAngle
  have hpi : 0 < 2 * Real.pi := by positivity
  have h1 : (0 : ℝ) < ((Real.pi + ε) - Real.pi) / (2 * Real.pi) := by
    have : (Real.pi + ε) - Real.pi = ε := by ring
    rw [this]; exact div_pos hε0 hpi
  have h2 : ((Real.pi + ε) - Real.pi) / (2 * Real.pi) ≤ 1 := by
    have : (Real.pi + ε) - Real.pi = ε := by ring
    rw [this, div_le_iff₀ hpi]; linarith
  have hceil : (⌈((Real.pi + ε) - Real.pi) / (2 * Real.pi)⌉ : ℤ) = 1 := by
    exact Int.ceil_eq_iff.mpr ⟨by simpa using h1, by simpa using h2⟩
  rw [hceil]
  push_cast
  ring

/-- 1. Exact Kirchhoff Harmonic Lift Unique Minimizer & Rigid-Seam Shock Excess.
For any coarse phase drop `Δ` lifted across `b ≥ 2` fine sub-bonds of stiffness `K > 0`,
the uniform Kirchhoff harmonic lift `δ j = Δ / b` uniquely minimizes total harmonic energy,
while naive rigid (piecewise-constant) lifting injects an exact seam-shock excess
`((b - 1) / b) * (K / 2) * Δ² > 0` (`E_rigid = b * E_kirchhoff`). -/
theorem kirchhoff_harmonic_lift_unique_minimizer_and_rigid_seam_excess
    {b : ℕ} (hb : 2 ≤ b) {K Δ : ℝ} (hK : 0 < K) :
    let E : (Fin b → ℝ) → ℝ := fun δ => (K / 2) * ∑ j : Fin b, (δ j) ^ 2
    let δ_kirch : Fin b → ℝ := fun _ => Δ / (b : ℝ)
    let δ_rigid : Fin b → ℝ := fun j => if j.1 = 0 then Δ else 0
    (∑ j : Fin b, δ_kirch j = Δ) ∧
    (∑ j : Fin b, δ_rigid j = Δ) ∧
    (∀ δ : Fin b → ℝ, (∑ j : Fin b, δ j = Δ) →
      E δ = E δ_kirch + (K / 2) * ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 ∧
      E δ_kirch ≤ E δ ∧
      (E δ = E δ_kirch ↔ ∀ j : Fin b, δ j = Δ / (b : ℝ))) ∧
    E δ_kirch = (K / (2 * (b : ℝ))) * Δ ^ 2 ∧
    E δ_rigid = (b : ℝ) * E δ_kirch ∧
    E δ_rigid - E δ_kirch = (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 ∧
    (Δ ≠ 0 → E δ_kirch < E δ_rigid) := by
  intro E δ_kirch δ_rigid
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 0 < 2) hb)
  have hb_ne : (b : ℝ) ≠ 0 := hb_pos.ne'
  have hsum_k : ∑ j : Fin b, δ_kirch j = Δ := by
    simp only [δ_kirch, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hb_ne]
  have hsum_r : ∑ j : Fin b, δ_rigid j = Δ := by
    have h0 : (⟨0, lt_of_lt_of_le (by norm_num : 0 < 2) hb⟩ : Fin b) ∈ (Finset.univ : Finset (Fin b)) :=
      Finset.mem_univ _
    rw [Finset.sum_eq_single ⟨0, lt_of_lt_of_le (by norm_num : 0 < 2) hb⟩]
    · simp [δ_rigid]
    · intro j _ hj
      have hj0 : j.1 ≠ 0 := fun h => hj (Fin.ext h)
      simp [δ_rigid, hj0]
    · intro h; exact absurd h0 h
  have hEk : E δ_kirch = (K / (2 * (b : ℝ))) * Δ ^ 2 := by
    simp only [E, δ_kirch, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hb_ne]
  have hEr : E δ_rigid = (K / 2) * Δ ^ 2 := by
    have hsum_sq : ∑ j : Fin b, (δ_rigid j) ^ 2 = Δ ^ 2 := by
      have h0 : (⟨0, lt_of_lt_of_le (by norm_num : 0 < 2) hb⟩ : Fin b) ∈ (Finset.univ : Finset (Fin b)) :=
        Finset.mem_univ _
      rw [Finset.sum_eq_single ⟨0, lt_of_lt_of_le (by norm_num : 0 < 2) hb⟩]
      · simp [δ_rigid]
      · intro j _ hj
        have hj0 : j.1 ≠ 0 := fun h => hj (Fin.ext h)
        simp [δ_rigid, hj0]
      · intro h; exact absurd h0 h
    simp only [E, hsum_sq]
  refine ⟨hsum_k, hsum_r, ?_, hEk, ?_, ?_, ?_⟩
  · intro δ hδ
    have hpyth : ∑ j : Fin b, (δ j) ^ 2 =
        Δ ^ 2 / (b : ℝ) + ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 := by
      have hexp : ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 =
          (∑ j : Fin b, (δ j) ^ 2) - 2 * (Δ / (b : ℝ)) * (∑ j : Fin b, δ j) +
          ∑ _j : Fin b, (Δ / (b : ℝ)) ^ 2 := by
        calc ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2
            = ∑ j : Fin b, ((δ j) ^ 2 - 2 * (Δ / (b : ℝ)) * δ j + (Δ / (b : ℝ)) ^ 2) := by
                refine Finset.sum_congr rfl fun j _ => by ring
          _ = (∑ j : Fin b, (δ j) ^ 2) -
              (∑ j : Fin b, 2 * (Δ / (b : ℝ)) * δ j) +
              (∑ _j : Fin b, (Δ / (b : ℝ)) ^ 2) := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          _ = (∑ j : Fin b, (δ j) ^ 2) - 2 * (Δ / (b : ℝ)) * (∑ j : Fin b, δ j) +
              ∑ _j : Fin b, (Δ / (b : ℝ)) ^ 2 := by
                rw [← Finset.mul_sum]
      rw [hδ] at hexp
      have hconst : ∑ _j : Fin b, (Δ / (b : ℝ)) ^ 2 = Δ ^ 2 / (b : ℝ) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hb_ne]
      rw [hconst] at hexp
      have h2 : 2 * (Δ / (b : ℝ)) * Δ = 2 * (Δ ^ 2 / (b : ℝ)) := by ring
      linarith
    have hEeq : E δ = E δ_kirch + (K / 2) * ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 := by
      rw [hEk]
      simp only [E, hpyth]
      ring
    have hsq_nonneg : 0 ≤ ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 :=
      Finset.sum_nonneg fun j _ => sq_nonneg _
    refine ⟨hEeq, ?_, ?_⟩
    · nlinarith
    · constructor
      · intro hEq
        have hzero : (K / 2) * ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 = 0 := by linarith
        have hsum0 : ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 = 0 :=
          (mul_eq_zero.mp hzero).resolve_left (by positivity)
        intro j
        have hj0 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).mp hsum0 j (Finset.mem_univ j)
        linarith [sq_eq_zero_iff.mp hj0]
      · intro hall
        rw [hEeq]
        have h0 : ∑ j : Fin b, (δ j - Δ / (b : ℝ)) ^ 2 = 0 :=
          Finset.sum_eq_zero fun j _ => by simp [hall j]
        rw [h0]; ring
  · rw [hEr, hEk]; field_simp [hb_ne]
  · rw [hEr, hEk]; field_simp [hb_ne]
  · intro hΔ
    rw [hEr, hEk]
    have hb_gt : (1 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 1 < 2) hb)
    have hΔ2 : 0 < Δ ^ 2 := sq_pos_of_ne_zero hΔ
    have hdiff : (K / 2) * Δ ^ 2 - (K / (2 * (b : ℝ))) * Δ ^ 2 =
        (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 := by
      field_simp [hb_ne]
    have hpos : 0 < (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 := by
      have h1 : 0 < ((b : ℝ) - 1) / (b : ℝ) := div_pos (by linarith) hb_pos
      positivity
    linarith

/-- 2. Nonlinear XY Cosine Energy Law for Kirchhoff vs. Rigid Seam Lifting.
For every block width `b ≥ 2` and nonzero coarse phase drop `Δ ∈ [-π/2, π/2] \ {0}`,
the nonlinear XY energy of the uniform Kirchhoff lift `b * (1 - cos (Δ / b))` is strictly lower
than the rigid-seam lift energy `1 - cos Δ`. -/
theorem xy_cosine_kirchhoff_lift_strictly_beats_rigid_seam
    {b : ℕ} (hb : 2 ≤ b) {Δ : ℝ}
    (hlo : -(Real.pi / 2) ≤ Δ) (hhi : Δ ≤ Real.pi / 2) (hΔ : Δ ≠ 0) :
    (b : ℝ) * (1 - Real.cos (Δ / (b : ℝ))) < 1 - Real.cos Δ := by
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 0 < 2) hb)
  have hb_gt : (1 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 1 < 2) hb)
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := by
    constructor <;> linarith [Real.pi_pos]
  have hΔ_mem : Δ ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := ⟨hlo, hhi⟩
  have hw1 : 0 < ((b : ℝ) - 1) / (b : ℝ) := div_pos (by linarith) hb_pos
  have hw2 : 0 < (1 : ℝ) / (b : ℝ) := div_pos one_pos hb_pos
  have hw_sum : ((b : ℝ) - 1) / (b : ℝ) + (1 : ℝ) / (b : ℝ) = 1 := by
    field_simp [hb_pos.ne']; ring
  have hconv : StrictConvexOn ℝ (Set.Icc (-(Real.pi / 2)) (Real.pi / 2)) (fun x => 1 - Real.cos x) := by
    refine strictConvexOn_of_deriv2_pos (convex_Icc _ _) (by fun_prop) ?_
    intro x hx
    rw [interior_Icc] at hx
    have h1 : deriv (fun y => 1 - Real.cos y) = fun y => Real.sin y := by
      ext y
      have hd : HasDerivAt (fun y => 1 - Real.cos y) (Real.sin y) y := by
        simpa using (Real.hasDerivAt_cos y).const_sub (1 : ℝ)
      exact hd.deriv
    have h2 : deriv (deriv (fun y => 1 - Real.cos y)) x = Real.cos x := by
      rw [h1]; exact (Real.hasDerivAt_sin x).deriv
    change 0 < deriv (deriv (fun y => 1 - Real.cos y)) x
    rw [h2]
    exact Real.cos_pos_of_mem_Ioo hx
  have hsc := hconv.2 h0_mem hΔ_mem hΔ.symm hw1 hw2 hw_sum
  simp only [smul_eq_mul, Real.cos_zero, sub_self, mul_zero, zero_add] at hsc
  have harg : (1 : ℝ) / (b : ℝ) * Δ = Δ / (b : ℝ) := by ring
  rw [harg] at hsc
  have hmul := mul_lt_mul_of_pos_left hsc hb_pos
  have hlin : (b : ℝ) * ((1 : ℝ) / (b : ℝ) * (1 - Real.cos Δ)) = 1 - Real.cos Δ := by
    field_simp [hb_pos.ne']
  linarith

/-- 3. Exact Topological Winding Conservation & Vortex-Escape Angular Trigger.
Across a coarse plaquette of 4 sides each containing `b` fine edges, if every fine edge step
satisfies `|d s j| < π / b`, then no coarse side wraps across `±π`, so the coarse plaquette
winding equals the exact microscopic sum `w_coarse = w_fine`. Conversely, if a side crosses
`π + ε` (`0 < ε ≤ π`), `wrapAngle` drops by exact `-2π`, causing a discrete `-1` winding slip. -/
theorem topological_winding_conservation_and_escape_threshold
    {b : ℕ} (hb : 1 ≤ b) (d : Fin 4 → Fin b → ℝ)
    (hbound : ∀ s : Fin 4, ∀ j : Fin b, |d s j| < Real.pi / (b : ℝ)) :
    (∀ s : Fin 4,
      |∑ j : Fin b, d s j| < Real.pi ∧
      wrapAngle (∑ j : Fin b, d s j) = ∑ j : Fin b, d s j) ∧
    ((1 / (2 * Real.pi)) * ∑ s : Fin 4, wrapAngle (∑ j : Fin b, d s j) =
     (1 / (2 * Real.pi)) * ∑ s : Fin 4, ∑ j : Fin b, d s j) ∧
    (∀ ε : ℝ, 0 < ε → ε ≤ Real.pi →
      (1 / (2 * Real.pi)) * (wrapAngle (Real.pi + ε) - (Real.pi + ε)) = -1) := by
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hb)
  have hside : ∀ s : Fin 4,
      |∑ j : Fin b, d s j| < Real.pi ∧
      wrapAngle (∑ j : Fin b, d s j) = ∑ j : Fin b, d s j := by
    intro s
    have hlt : |∑ j : Fin b, d s j| < Real.pi := by
      calc |∑ j : Fin b, d s j|
          ≤ ∑ j : Fin b, |d s j| := Finset.abs_sum_le_sum_abs _ _
        _ < ∑ _j : Fin b, (Real.pi / (b : ℝ)) := by
            refine Finset.sum_lt_sum_of_nonempty ?_ fun j _ => hbound s j
            exact ⟨⟨0, lt_of_lt_of_le Nat.zero_lt_one hb⟩, Finset.mem_univ _⟩
        _ = Real.pi := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hb_pos.ne']
    have hpair := abs_lt.mp hlt
    exact ⟨hlt, wrapAngle_eq_self hpair.1 (le_of_lt hpair.2)⟩
  refine ⟨hside, ?_, ?_⟩
  · congr 1
    refine Finset.sum_congr rfl fun s _ => (hside s).2
  · intro ε hε0 hεpi
    rw [wrapAngle_pi_plus_eps hε0 hεpi]
    have hpi : (2 * Real.pi) ≠ 0 := by positivity
    field_simp [hpi]
    ring

/-- 4. Bidirectional Merge Internal-Energy Variance & Zero-Shock Re-Condensation Limit.
For any nonempty finite block `S` of unit planar rotors `u : ι → EuclideanSpace ℝ (Fin 2)`,
proves the exact pairwise internal energy defect `(1/|S|²) ∑_{i,j} (1 - ⟪u_i, u_j⟫) = 1 - R_S²`,
exact unit-rotor merge MSE `(1/|S|) ∑_i ‖u_i - U_S‖² = 2 (1 - R_S)`, and exact zero-shock
equilibrium collapse `R_S = 1 → ∀ i ∈ S, u_i = U_S`. -/
theorem bidirectional_merge_variance_and_zero_shock_limit
    {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (u : ι → EuclideanSpace ℝ (Fin 2)) (hu : ∀ i ∈ S, ‖u i‖ = 1) :
    let m : ℝ := (S.card : ℝ)
    let M : EuclideanSpace ℝ (Fin 2) := (1 / m) • ∑ i ∈ S, u i
    let R : ℝ := ‖M‖
    (0 ≤ R ∧ R ≤ 1) ∧
    ((1 / m ^ 2) * ∑ i ∈ S, ∑ j ∈ S, (1 - ⟪u i, u j⟫) = 1 - R ^ 2) ∧
    (0 < R →
      let U : EuclideanSpace ℝ (Fin 2) := (1 / R) • M
      ‖U‖ = 1 ∧
      (1 / m) * ∑ i ∈ S, ‖u i - U‖ ^ 2 = 2 * (1 - R) ∧
      (R = 1 → ∀ i ∈ S, u i = U)) := by
  intro m M R
  have hm_pos : 0 < m := by
    change (0 : ℝ) < (S.card : ℝ)
    exact_mod_cast hS.card_pos
  have hm_ne : m ≠ 0 := hm_pos.ne'
  have hR_nonneg : 0 ≤ R := norm_nonneg _
  have hR_le : R ≤ 1 := by
    calc R = ‖(1 / m) • ∑ i ∈ S, u i‖ := rfl
      _ = (1 / m) * ‖∑ i ∈ S, u i‖ := by
          rw [norm_smul, Real.norm_of_nonneg (by positivity)]
      _ ≤ (1 / m) * ∑ i ∈ S, ‖u i‖ :=
          mul_le_mul_of_nonneg_left (norm_sum_le S u) (by positivity)
      _ = (1 / m) * ∑ _i ∈ S, (1 : ℝ) := by
          congr 1; exact Finset.sum_congr rfl fun i hi => hu i hi
      _ = 1 := by
          simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
          exact one_div_mul_cancel hm_ne
  have hM_norm_sq : R ^ 2 = (1 / m ^ 2) * ∑ i ∈ S, ∑ j ∈ S, ⟪u i, u j⟫ := by
    have h1 : R ^ 2 = ⟪M, M⟫ := (real_inner_self_eq_norm_sq M).symm
    rw [h1]
    simp only [M, real_inner_smul_left, real_inner_smul_right, sum_inner, inner_sum]
    rw [← Finset.mul_sum, Finset.sum_comm]
    ring
  have hpair : (1 / m ^ 2) * ∑ i ∈ S, ∑ j ∈ S, (1 - ⟪u i, u j⟫) = 1 - R ^ 2 := by
    have hsub : ∑ i ∈ S, ∑ j ∈ S, (1 - ⟪u i, u j⟫) =
        m ^ 2 - ∑ i ∈ S, ∑ j ∈ S, ⟪u i, u j⟫ := by
      calc ∑ i ∈ S, ∑ j ∈ S, (1 - ⟪u i, u j⟫)
          = ∑ i ∈ S, ((∑ _j ∈ S, (1 : ℝ)) - ∑ j ∈ S, ⟪u i, u j⟫) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_sub_distrib _ _
        _ = (∑ _i ∈ S, ∑ _j ∈ S, (1 : ℝ)) - ∑ i ∈ S, ∑ j ∈ S, ⟪u i, u j⟫ :=
              Finset.sum_sub_distrib _ _
        _ = m ^ 2 - ∑ i ∈ S, ∑ j ∈ S, ⟪u i, u j⟫ := by
              simp only [Finset.sum_const, nsmul_eq_mul, mul_one, m]; ring
    rw [hsub, hM_norm_sq]
    field_simp [hm_ne]
  refine ⟨⟨hR_nonneg, hR_le⟩, hpair, ?_⟩
  intro hR_pos U
  have hU_norm : ‖U‖ = 1 := by
    simp only [U, norm_smul, Real.norm_of_nonneg (by positivity : 0 ≤ 1 / R)]
    exact one_div_mul_cancel hR_pos.ne'
  have hmse : (1 / m) * ∑ i ∈ S, ‖u i - U‖ ^ 2 = 2 * (1 - R) := by
    have hexp : ∑ i ∈ S, ‖u i - U‖ ^ 2 =
        ∑ i ∈ S, (2 - 2 * ⟪u i, U⟫) := by
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [norm_sub_sq_real, hu i hi, hU_norm]
      ring
    rw [hexp, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hsum_in : ∑ i ∈ S, ⟪u i, U⟫ = m * R := by
      rw [← sum_inner]
      have hsum_u : ∑ i ∈ S, u i = m • M := by
        simp only [M, smul_smul, mul_one_div_cancel hm_ne, one_smul]
      rw [hsum_u]
      simp only [U, real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq]
      change (1 / R) * (m * R ^ 2) = m * R
      field_simp [hR_pos.ne']
    rw [hsum_in]
    simp only [Finset.sum_const, nsmul_eq_mul, m]
    field_simp [hm_ne]
  refine ⟨hU_norm, hmse, ?_⟩
  intro hR1 i hi
  have hsum0 : ∑ j ∈ S, ‖u j - U‖ ^ 2 = 0 := by
    have h0 : (1 / m) * ∑ j ∈ S, ‖u j - U‖ ^ 2 = 0 := by rw [hmse, hR1]; ring
    exact (mul_eq_zero.mp h0).resolve_left (by positivity)
  have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hsum0 i hi
  exact sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hi0))

/-- 5. Coordinate-Blind Permutation Equivariance of Intrinsic CLR Clusters vs. Coordinate-Blocking Collapse.
Part (a): Under ANY vertex permutation `σ : Equiv.Perm (Fin N)`, permuting spins and couplings
jointly leaves total XY energy, every intrinsic block resultant norm `R_{σ(A)} = R_A`, and
every cross-block interface alignment strictly invariant.
Part (b): Explicitly constructs a 2-domain phase-locked lattice (`N = 4`, `R_dom = 1`) whose
interleaved coordinate permutation drives every contiguous 2-site coordinate block to exact
`R_coord = 0` while intrinsic clusters preserve exact `R_intrinsic = 1`. -/
theorem coordinate_blind_clr_permutation_equivariance_and_scramble_collapse
    {N : ℕ} (σ : Equiv.Perm (Fin N))
    (u : Fin N → EuclideanSpace ℝ (Fin 2)) (K : Fin N → Fin N → ℝ)
    (A B : Finset (Fin N)) :
    let u' : Fin N → EuclideanSpace ℝ (Fin 2) := fun i => u (σ.symm i)
    let K' : Fin N → Fin N → ℝ := fun i j => K (σ.symm i) (σ.symm j)
    let A' : Finset (Fin N) := A.map σ.toEmbedding
    let B' : Finset (Fin N) := B.map σ.toEmbedding
    (∑ i : Fin N, ∑ j : Fin N, K' i j * ⟪u' i, u' j⟫ =
     ∑ i : Fin N, ∑ j : Fin N, K i j * ⟪u i, u j⟫) ∧
    (‖((1 / (A'.card : ℝ)) • ∑ i ∈ A', u' i)‖ =
     ‖((1 / (A.card : ℝ)) • ∑ i ∈ A, u i)‖) ∧
    (∑ i ∈ A', ∑ j ∈ B', K' i j * ⟪u' i, u' j⟫ =
     ∑ i ∈ A, ∑ j ∈ B, K i j * ⟪u i, u j⟫) ∧
    (∃ (u0 : Fin 4 → EuclideanSpace ℝ (Fin 2)) (τ : Equiv.Perm (Fin 4)),
      (∀ i : Fin 4, ‖u0 i‖ = 1) ∧
      let D0 : Finset (Fin 4) := {0, 1}
      let D1 : Finset (Fin 4) := {2, 3}
      let u0' : Fin 4 → EuclideanSpace ℝ (Fin 2) := fun i => u0 (τ.symm i)
      ‖((1 / 2 : ℝ) • ∑ i ∈ D0.map τ.toEmbedding, u0' i)‖ = 1 ∧
      ‖((1 / 2 : ℝ) • ∑ i ∈ D1.map τ.toEmbedding, u0' i)‖ = 1 ∧
      ‖((1 / 2 : ℝ) • ∑ i ∈ D0, u0' i)‖ = 0 ∧
      ‖((1 / 2 : ℝ) • ∑ i ∈ D1, u0' i)‖ = 0) := by
  intro u' K' A' B'
  have hE : ∑ i : Fin N, ∑ j : Fin N, K' i j * ⟪u' i, u' j⟫ =
      ∑ i : Fin N, ∑ j : Fin N, K i j * ⟪u i, u j⟫ := by
    refine Fintype.sum_equiv σ.symm _ _ fun i => ?_
    exact Fintype.sum_equiv σ.symm _ _ fun j => rfl
  have hR : ‖((1 / (A'.card : ℝ)) • ∑ i ∈ A', u' i)‖ =
      ‖((1 / (A.card : ℝ)) • ∑ i ∈ A, u i)‖ := by
    have hcard : A'.card = A.card := Finset.card_map _
    have hsum : ∑ i ∈ A', u' i = ∑ i ∈ A, u i := by
      simp only [A', Finset.sum_map, Equiv.toEmbedding_apply, u', Equiv.symm_apply_apply]
    rw [hcard, hsum]
  have hAB : ∑ i ∈ A', ∑ j ∈ B', K' i j * ⟪u' i, u' j⟫ =
      ∑ i ∈ A, ∑ j ∈ B, K i j * ⟪u i, u j⟫ := by
    simp only [A', B', Finset.sum_map, Equiv.toEmbedding_apply, u', K', Equiv.symm_apply_apply]
  refine ⟨hE, hR, hAB, ?_⟩
  let e0 : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 (1 : ℝ)
  let u0 : Fin 4 → EuclideanSpace ℝ (Fin 2) := fun i => if i.1 < 2 then e0 else -e0
  let τ : Equiv.Perm (Fin 4) := Equiv.swap (1 : Fin 4) (2 : Fin 4)
  refine ⟨u0, τ, ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    have he0 : ‖e0‖ = 1 := by simp [e0]
    simp only [u0]
    split_ifs
    · exact he0
    · rw [norm_neg]; exact he0
  · have hsum : ∑ i ∈ ({0, 1} : Finset (Fin 4)).map τ.toEmbedding, u0 (τ.symm i) =
        ∑ i ∈ ({0, 1} : Finset (Fin 4)), u0 i := by
      simp only [Finset.sum_map, Equiv.toEmbedding_apply, Equiv.symm_apply_apply]
    rw [hsum]
    have h01 : ∑ i ∈ ({0, 1} : Finset (Fin 4)), u0 i = (2 : ℝ) • e0 := by
      rw [Finset.sum_pair (by decide : (0 : Fin 4) ≠ 1)]
      simp only [u0, Fin.val_zero, Fin.val_one, show (0 : ℕ) < 2 by norm_num,
        show (1 : ℕ) < 2 by norm_num, ↓reduceIte, two_smul]
    rw [h01, smul_smul]
    norm_num
    simp [e0]
  · have hsum : ∑ i ∈ ({2, 3} : Finset (Fin 4)).map τ.toEmbedding, u0 (τ.symm i) =
        ∑ i ∈ ({2, 3} : Finset (Fin 4)), u0 i := by
      simp only [Finset.sum_map, Equiv.toEmbedding_apply, Equiv.symm_apply_apply]
    rw [hsum]
    have h23 : ∑ i ∈ ({2, 3} : Finset (Fin 4)), u0 i = (2 : ℝ) • (-e0) := by
      rw [Finset.sum_pair (by decide : (2 : Fin 4) ≠ 3)]
      simp only [u0, show ¬((2 : Fin 4).1 < 2) by decide,
        show ¬((3 : Fin 4).1 < 2) by decide, ↓reduceIte, two_smul]
    rw [h23, smul_smul]
    norm_num
    simp [e0]
  · rw [Finset.sum_pair (by decide : (0 : Fin 4) ≠ 1)]
    have hτ0 : τ.symm 0 = 0 := by decide
    have hτ1 : τ.symm 1 = 2 := by decide
    rw [hτ0, hτ1]
    simp only [u0, Fin.val_zero, show (0 : ℕ) < 2 by norm_num,
      show ¬((2 : Fin 4).1 < 2) by decide, ↓reduceIte, add_neg_cancel, smul_zero, norm_zero]
  · rw [Finset.sum_pair (by decide : (2 : Fin 4) ≠ 3)]
    have hτ2 : τ.symm 2 = 1 := by decide
    have hτ3 : τ.symm 3 = 3 := by decide
    rw [hτ2, hτ3]
    simp only [u0, Fin.val_one, show (1 : ℕ) < 2 by norm_num,
      show ¬((3 : Fin 4).1 < 2) by decide, ↓reduceIte, add_neg_cancel, smul_zero, norm_zero]

/-- 6. Living `CliffordCLR` Adversarial Cross-Link Starvation & Intrinsic Domain Purification.
Directly invokes Module 92 (`closed_shell_exponential_decoupling_u1_su2`) and `Foundation`'s
unique supercritical equilibrium law (`alignedCliffordCLR_U1_existsUnique_iff`): true
intra-domain links (`c_in * rEff > 4`) ignite to a unique strictly positive equilibrium
`K_* > 0`, while frustrated adversarial cross-links (`0 ≤ c_out * rEff < 4`) self-sever
exponentially `K(T) ≤ K(0) * exp (-γ_sub * T)`. -/
theorem living_clr_adversarial_crosslink_purification
    {η rEff c_in c_out : ℝ}
    (hη : 0 < η) (hr : 0 < rEff) (hsuper : 4 < c_in * rEff)
    (hcout0 : 0 ≤ c_out) (hsub : c_out * rEff < 4) :
    (∃! Kstar : ℝ, 0 < Kstar ∧ alignedCliffordCLR_U1 η rEff c_in Kstar = 0) ∧
    (0 < subcriticalDecayRate η rEff c_out) ∧
    (∀ (K : ℝ → ℝ) (T : ℝ), 0 ≤ T →
      (∀ t ∈ Set.Icc 0 T, 0 < K t) →
      (∀ t ∈ Set.Icc 0 T, HasDerivAt K (alignedCliffordCLR_U1 η rEff c_out (K t)) t) →
      K T ≤ K 0 * Real.exp (-subcriticalDecayRate η rEff c_out * T) ∧
      (0 < T → K T < K 0)) := by
  have hcin_pos : 0 < c_in := by nlinarith
  have huniq : ∃! Kstar : ℝ, 0 < Kstar ∧ alignedCliffordCLR_U1 η rEff c_in Kstar = 0 :=
    (alignedCliffordCLR_U1_existsUnique_iff hη hr hcin_pos).mpr hsuper
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hr hcout0 hsub
  refine ⟨huniq, hdec.1, ?_⟩
  intro K T hT hKpos hderiv
  exact hdec.2.1 K T hT hKpos (fun t ht => Or.inl (hderiv t ht))

/-- 7. Small-World Rewiring Coherence Horizon & Guaranteed Zero-Silent-Failure Self-Diagnostic Law.
If a coarse block `S` of `m` unit rotors splits into a local phase-locked core `S_loc` aligned
along unit vector `U0` and a balanced nonlocally rewired subset `S_rew` (`∑_{i ∈ S_rew} u_i = 0`)
with rewiring fraction `p = |S_rew| / |S|`, then `R_S = 1 - p`, internal dispersion
`1 - R_S = p`, `1 - R_S² = 2p - p² ≥ p`, and whenever `p > ε_split`, the Module 92 alarm
`1 - R_S > ε_split` provably fires (zero silent invalid coarse-graining). -/
theorem small_world_rewiring_coherence_horizon_and_self_diagnostic
    {ι : Type*} [DecidableEq ι] (S_loc S_rew : Finset ι)
    (hdisj : Disjoint S_loc S_rew) (hnonempty : (S_loc ∪ S_rew).Nonempty)
    (u : ι → EuclideanSpace ℝ (Fin 2)) (U0 : EuclideanSpace ℝ (Fin 2))
    (hU0 : ‖U0‖ = 1)
    (hloc : ∀ i ∈ S_loc, u i = U0)
    (hrew_bal : ∑ i ∈ S_rew, u i = 0) :
    let S := S_loc ∪ S_rew
    let m : ℝ := (S.card : ℝ)
    let p : ℝ := (S_rew.card : ℝ) / m
    let R : ℝ := ‖((1 / m) • ∑ i ∈ S, u i)‖
    (0 ≤ p ∧ p ≤ 1) ∧
    R = 1 - p ∧
    1 - R = p ∧
    1 - R ^ 2 = 2 * p - p ^ 2 ∧
    p ≤ 1 - R ^ 2 ∧
    (∀ ε_split : ℝ, ε_split < p → ε_split < 1 - R) := by
  intro S m p R
  have hm_pos : 0 < m := by
    change (0 : ℝ) < (S.card : ℝ)
    exact_mod_cast hnonempty.card_pos
  have hm_ne : m ≠ 0 := hm_pos.ne'
  have hcard : (S.card : ℝ) = (S_loc.card : ℝ) + (S_rew.card : ℝ) := by
    exact_mod_cast Finset.card_union_of_disjoint hdisj
  have hp0 : 0 ≤ p := by positivity
  have hp1 : p ≤ 1 := by
    rw [div_le_one hm_pos]
    change (S_rew.card : ℝ) ≤ (S.card : ℝ)
    have hle : S_rew.card ≤ S.card := Finset.card_le_card Finset.subset_union_right
    exact_mod_cast hle
  have hsum : ∑ i ∈ S, u i = (S_loc.card : ℝ) • U0 := by
    rw [Finset.sum_union hdisj, hrew_bal, add_zero]
    calc ∑ i ∈ S_loc, u i = ∑ _i ∈ S_loc, U0 := Finset.sum_congr rfl fun i hi => hloc i hi
      _ = S_loc.card • U0 := by simp [Finset.sum_const]
      _ = (S_loc.card : ℝ) • U0 := (Nat.cast_smul_eq_nsmul ℝ S_loc.card U0).symm
  have hR_eq : R = 1 - p := by
    simp only [R, hsum, norm_smul, hU0, mul_one,
      Real.norm_of_nonneg (by positivity : 0 ≤ 1 / m),
      Real.norm_of_nonneg (Nat.cast_nonneg S_loc.card)]
    have hloc_eq : (S_loc.card : ℝ) = m - (S_rew.card : ℝ) := by
      change (S_loc.card : ℝ) = (S.card : ℝ) - (S_rew.card : ℝ)
      linarith
    rw [hloc_eq]
    simp only [p]
    field_simp [hm_ne]
  refine ⟨⟨hp0, hp1⟩, hR_eq, ?_, ?_, ?_, ?_⟩
  · linarith
  · rw [hR_eq]; ring
  · rw [hR_eq]; nlinarith
  · intro ε hε; linarith

/-- 8. Adaptive Split/Merge Hysteresis Zero-Chatter Dwell-Time Law.
For any scalar dispersion signal `D : ℝ → ℝ` that is `L_D`-Lipschitz (`L_D > 0`), separating
the merge and split thresholds (`ε_merge < ε_split`) enforces a strictly positive minimum
dwell time `(ε_split - ε_merge) / L_D > 0` between any split and subsequent merge (and vice
versa), ruling out infinite Zeno chatter. -/
theorem adaptive_hysteresis_zero_chatter_dwell_time
    {D : ℝ → ℝ} {L_D ε_merge ε_split : ℝ}
    (hL : 0 < L_D) (hhyst : ε_merge < ε_split)
    (hlip : ∀ t1 t2 : ℝ, |D t2 - D t1| ≤ L_D * |t2 - t1|) :
    let τ_min := (ε_split - ε_merge) / L_D
    (0 < τ_min) ∧
    (∀ t1 t2 : ℝ, t1 ≤ t2 →
      ((ε_split ≤ D t1 ∧ D t2 ≤ ε_merge) ∨ (D t1 ≤ ε_merge ∧ ε_split ≤ D t2)) →
      τ_min ≤ t2 - t1) := by
  intro τ_min
  have hτ : 0 < τ_min := div_pos (by linarith) hL
  refine ⟨hτ, ?_⟩
  intro t1 t2 hle htrans
  have habs_t : |t2 - t1| = t2 - t1 := abs_of_nonneg (by linarith)
  have hgap : ε_split - ε_merge ≤ |D t2 - D t1| := by
    rcases htrans with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · have : ε_split - ε_merge ≤ -(D t2 - D t1) := by linarith
      exact le_trans this (neg_le_abs _)
    · have : ε_split - ε_merge ≤ D t2 - D t1 := by linarith
      exact le_trans this (le_abs_self _)
  have hbound : ε_split - ε_merge ≤ L_D * (t2 - t1) := by
    calc ε_split - ε_merge ≤ |D t2 - D t1| := hgap
      _ ≤ L_D * |t2 - t1| := hlip t1 t2
      _ = L_D * (t2 - t1) := by rw [habs_t]
  exact (div_le_iff₀ hL).mpr (by linarith)

/-- 9. Direct `Foundation` Module 92 Kirchhoff Conductance, Intensive Drift Fidelity & Basin Shadowing Bridge.
Wires `MS-1`'s living `U(1)` meta-oscillator equations directly to `Foundation` Module 92's
certified Kirchhoff variational dispersion law, intensive 3-term `CliffordCLR` drift bound, and
uniform-in-time basin-retaining shadowing contract. -/
theorem kirchhoff_and_living_basin_shadowing_bridge_ms1
    {ι : Type*} (I : Finset ι) (w c K : ι → ℝ)
    {a b_lo η rEff cMacro K_int K_bar : ℝ} {b : ℕ}
    (hb : 2 ≤ b) (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (ha : 0 < a) (hη : 0 < η)
    (hw_nonneg : ∀ e ∈ I, 0 ≤ w e) (hw_sum : ∑ e ∈ I, w e = 1)
    (hK_mem : ∀ e ∈ I, K e ∈ Set.Icc a b_lo) :
    (0 < kirchhoffSeriesConductance K_int K_bar b ∧
     kirchhoffSeriesConductance K_int K_bar b < K_bar ∧
     kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ)) ∧
    (|(∑ e ∈ I, w e * alignedCliffordCLR_U1 η rEff (c e) (K e)) -
      alignedCliffordCLR_U1 η rEff cMacro (wMean I w K)| ≤
      η * ((1 / 2 : ℝ) * Real.sqrt (wVar I w c * wVar I w K) +
           (1 / 2 : ℝ) * |wMean I w c| * wVar I w K +
           |wMean I w c - cMacro| * R_U1 (wMean I w K))) ∧
    (∀ (c0 K_lo Δ : ℝ), 0 < c0 → 0 < K_lo → 0 ≤ Δ →
      0 < η * (2 / rEff - c0 * R_U1_deriv K_lo) →
      Δ < alignedCliffordCLR_U1 η rEff c0 K_lo →
      let μ := η * (2 / rEff - c0 * R_U1_deriv K_lo)
      ∀ (Kf Kc δ : ℝ → ℝ) (T : ℝ), 0 ≤ T →
        K_lo ≤ Kf 0 → K_lo ≤ Kc 0 →
        (∀ t ∈ Set.Icc 0 T, HasDerivAt Kf (alignedCliffordCLR_U1 η rEff c0 (Kf t) + δ t) t) →
        (∀ t ∈ Set.Icc 0 T, HasDerivAt Kc (alignedCliffordCLR_U1 η rEff c0 (Kc t)) t) →
        (∀ t ∈ Set.Icc 0 T, |δ t| ≤ Δ) →
        |Kf T - Kc T| ≤ max |Kf 0 - Kc 0| (Δ / μ)) := by
  have hb1 : 1 ≤ b := le_trans (by norm_num) hb
  have hkir := kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKi hKb
  have hfid := intensive_cliffordCLR_scaling_fidelity_u1_su2 (rEff := rEff) (cMacro := cMacro)
    I w c K ha hη hw_nonneg hw_sum hK_mem
  refine ⟨⟨hkir.1.1, hkir.1.2.2.2.2.1 hb, hkir.2.1.1⟩, hfid.1, ?_⟩
  intro c0 K_lo Δ hc0 hKlo hΔ hmu hmarg μ Kf Kc δ T hT hKf0 hKc0 hderivf hderivc hδ
  have hsh := (living_clr_basin_shadowing_u1_su2 (rEff := rEff) hη hc0 hKlo hΔ).1 hmu hmarg
    Kf Kc δ T hT hKf0 hKc0 hderivf hderivc hδ
  exact hsh.2.2

/-- 10. Component Metriplectic `J + M` Orthogonality, `r_c = 4` Threshold & Maxwell Scale-Stepping Bridge.
Directly invokes `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`
alongside component `J` norm/energy neutrality and `M` dissipative ascent (`r_c = 4`). -/
theorem metriplectic_and_maxwell_scale_bridge_ms1
    {m : ℕ} (H : Matrix (Fin m) (Fin m) ℂ) (hH : H.IsHermitian)
    (ψ : Fin m → ℂ)
    {K M : ℕ} (hK : 0 < K) (hM : 2 ≤ M)
    (r T_spec α η k_intra k_star : ℝ)
    (h u : Fin K → Fin 3 → ℝ) (hu : ∀ c, vecNormSq (u c) = 1)
    (k_macro : Fin (strictPairs K).card → ℝ)
    (hr : 4 < r) (hα : 0 < α) (hη : 0 < η)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    (Complex.re (star ψ ⬝ᵥ ((-Complex.I) • H.mulVec ψ)) = 0 ∧
     ((2 : ℝ) / r < 1 / 2 ↔ 4 < r)) ∧
    let hM_pos : 0 < M := by omega
    let x_lift : Fin (K * M) → Fin 3 → ℝ := fun i => u (blockOf hM_pos i)
    let hx_lift : ∀ i, vecNormSq (x_lift i) = 1 := fun i => hu (blockOf hM_pos i)
    let h_lift : Fin (K * M) → Fin 3 → ℝ := fun i => h (blockOf hM_pos i)
    let k_lift := liftedBlockK hM_pos k_intra k_macro
    let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
    let lam_bond : ℝ := η * (2 / r - R0')
    let lam_wall : ℝ := 2 * η / r
    let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
    let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
    let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
    participationRatio (gramMatrix x_lift) = participationRatio (gramMatrix u) ∧
    renyi2Entropy (gramDensity x_lift) = renyi2Entropy (gramDensity u) ∧
    s2SpectralFreeCap r0Profile (completeGraph (K * M)) r T_spec h_lift x_lift hx_lift k_lift =
      (∑ e : Fin (strictPairs K).card,
        ((M : ℝ) ^ 2) * (k_macro e * dotProduct (u ((completeGraph K).src e)) (u ((completeGraph K).dst e)) -
          profileCost0 r0Profile r (k_macro e))) +
      (∑ c : Fin K, dotProduct ((M : ℝ) • h c) (u c)) +
      T_spec * Real.log (participationRatio (gramMatrix u)) +
      ((K * (M * (M - 1) / 2) : ℕ) : ℝ) * (k_intra - profileCost0 r0Profile r k_intra) ∧
    (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
      lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hr_pos : 0 < r := by linarith
  have h1 : Complex.re (star ψ ⬝ᵥ ((-Complex.I) • H.mulVec ψ)) = 0 := by
    have hreal : Complex.im (star ψ ⬝ᵥ H.mulVec ψ) = 0 := by
      have hconj : star (star ψ ⬝ᵥ H.mulVec ψ) = star ψ ⬝ᵥ H.mulVec ψ := by
        simp only [dotProduct, Matrix.mulVec, star_sum, star_mul', Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        have hij : star (H j i) = H i j := congrFun (congrFun hH.eq i) j
        simp only [Pi.star_apply, star_star, hij]
        ring
      have him := congrArg Complex.im hconj
      simp at him
      linarith
    have hdot : star ψ ⬝ᵥ ((-Complex.I) • H.mulVec ψ) = (-Complex.I) * (star ψ ⬝ᵥ H.mulVec ψ) := by
      simp [dotProduct_smul]
    rw [hdot, Complex.mul_re]
    simp [hreal]
  have h2 : (2 : ℝ) / r < 1 / 2 ↔ 4 < r := by
    rw [div_lt_div_iff₀ hr_pos (by norm_num : (0 : ℝ) < 2)]
    constructor <;> intro h <;> linarith
  have hM_pos : 0 < M := by omega
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨⟨h1, h2⟩, hpart1.2.1, hpart1.2.2.1, hpart1.2.2.2.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.AdaptiveScaleHandoff
