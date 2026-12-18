import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.SpectralLoheNystromDuality
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-X12 Formal Proof Packet — Basin Annealing, Conformal Scale Cooling & Parity-Lifted Product-Bundle Fiber Spawning

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and proves
17 exact conditional analytical results supporting Experiment R-X12's two geometric mechanisms:

1. **Quadratic Fiber Perturbation Bound & Compact Basin-Annealing Open-System First Law:**
   - `edge_perturbation_quad_le_two_deg`: For `K_e ≥ 0` and orthogonal `R_a`, the twisted-Laplacian
     edge quadratic form `∑_e K_e ‖v_dst - R_op v_src‖²` is bounded above by `2 ∑_i D_i(K) ‖v_i‖²`.
   - `cluster_pairwise_diff_sq_sum`: For any zero-sum fiber vector `∑_{i ∈ C} v_i = 0`,
     `∑_{i,j ∈ C} ‖v_i - v_j‖² = 2 |C| ∑_{i ∈ C} ‖v_i‖²`.
   - `infonce_fiber_destabilization_curvature`: For any nonempty finite cluster `C` and zero-sum
     vector `∑_{i ∈ C} v_i = 0`, the quadratic form `(γ_d * p_C / |C|) * ∑_{i,j ∈ C} ‖v_i - v_j‖²`
     equals `2 γ_d p_C ∑_{i ∈ C} ‖v_i‖²`.
   - `quotient_shadow_instability_criterion`: Sufficient quadratic destabilization bound — whenever
     `∀ i, D_i(K) < γ_d * p_C` and `v` is nonzero, the difference
     `2 γ_d p_C ∑_i ‖v_i‖² - ∑_e K_e ‖v_dst - R_op v_src‖²` is strictly positive (`> 0`).
     Note: this is a sufficient bound on the supplied quadratic expression only; it does NOT assert
     a converse (stability when `γ_d p_C ≤ D_i(K)`) and does NOT expand the full constrained Hessian
     of `faithfulGaugeCapital`. Escape from empirical quotient shadows at finite annealing amplitudes
     is tested as an empirical hypothesis in R-X12.
   - `compact_annealing_first_law_pointwise` & `compact_annealing_interval_pos_and_post_cool_ascent`:
     Exact open-system first law `dF/dt = D_auto + Ẇ_gd` with `D_auto ≥ 0`, exact cooling work rate
     `Ẇ_gd = -(γ̇_d / β) ∑_i log P_i(Q)`, automatic `K_e(t) > 0` discharge on `[0, T]` under bounded
     nonnegative mobility schedules `0 ≤ η_K(t) ≤ η_max`, and nondecreasing capital (`MonotoneOn`)
     with zero explicit cooling work on `[T_cool, T]` where `γ_d(t)` is constant.

2. **Non-Compact Conformal `SL(2, ℝ)` Scale-Width Cooling & Long-Range Capture:**
   - `conformal_align_sigma_deriv`: Exact `HasDerivAt` of `c_e(σ) = (σ² - d²)/(σ² + d²)` in `σ > 0`
     equals `4 σ d² / (σ² + d²)² ≥ 0`.
   - `conformal_capture_force_broad_dominates`: For `0 < σ_cold < σ_hot` and every `d > 0` with
     `d² > σ_cold σ_hot`, broad conformal capture force strictly exceeds narrow capture force.
   - `conformal_scale_cooling_first_law_pointwise` & `conformal_scale_cooling_interval_pos_and_post_cool_ascent`:
     Exact open-system first law `dF_conf/dt = D_auto + Ẇ_σ` with `D_auto ≥ 0`, exact cooling work
     rate `Ẇ_σ = σ̇ ∑_e K_e (4 σ d_e² / (σ² + d_e²)²)`, automatic `K_e(t) > 0` on `[0, T]`, and
     nondecreasing capital (`MonotoneOn`) with zero explicit cooling work on `[T_cool, T]` where
     `σ(t) ≡ σ_cold` (even while `η_K(t) ≥ 0` may continue ramping).

3. **Explicit Parity-Lift Embedding (`O(4) ↪ SO(5)`) & Product-Bundle Fiber Spawning:**
   - `z5_doubling_matrix_orth_and_det_neg_one`: Explicit 4D real orthogonal matrix `M2_Z5` representing
     `x ↦ 2x (mod 5)` satisfies `M2_Z5ᵀ * M2_Z5 = 1` and `det M2_Z5 = -1`.
   - `block_direct_sum_det_obstruction_d8`: Any block-direct sum `R_old ⊕ U_new` with `det R_old = 1`
     and `det U_new = -1` has `det = -1 ≠ +1`, hence lies outside `SO(8)`.
   - `o4_parity_lift_embeds_in_so5` & `so4_times_o4_embeds_in_so9`: Every `U ∈ O(4)` embeds into
     `SO(5)` via `U ⊕ (det U)` with orthogonality and `det = +1`, and `R_old ⊕ (U ⊕ det U) ∈ SO(9)`
     for any `R_old ∈ SO(4), U ∈ O(4)`. These theorems establish the explicit matrix obstruction and
     algebraic embedding; they do not classify all faithful representations or prove ODE convergence.
   - `product_sphere_norm_invariance`, `product_bundle_site_and_gauge_dissipation_nonneg`, and
     `product_bundle_zero_work_handoff_unit_sphere`: Exact individual fiber squared-norm invariance
     along `productTangProj` trajectories, nonnegative projected site and block-gauge dissipation for
     `μ_old, μ_new, η_R ≥ 0`, and the exact unit-sphere embedding identity
     `oldNormSq q = 1/2 ∧ newNormSq q = 1/2 → normSq q = 1` (showing zero sphere-renormalization jump
     at release; numerical capital continuity at `T_rel` is audited separately in Gate 1).

## Honest Scope
- Continuous-time differential laws hold along smooth trajectories satisfying the stated ODEs;
  discrete RK2 integration error, capital handoff continuity, and work balance are audited numerically
  in Gate 1.
- Does NOT prove or claim PNT, RH, nontrivial zeta zeros, linear stability converses, or global
  convergence from arbitrary seeds.
-/

namespace Platonic.PrimeTowerAnneal

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Compact Quotient-Shadow Linear Instability & Basin-Annealing First Law -/

private def normSqLocal {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  ∑ d : Fin D, (v d) ^ 2

private lemma normSqLocal_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ normSqLocal v :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma normSqLocal_eq_normSq {D : ℕ} (v : Fin D → ℝ) : normSqLocal v = normSq v := by
  unfold normSqLocal normSq dot
  refine Finset.sum_congr rfl fun d _ => by ring

private lemma normSq_sub_le_two {D : ℕ} (a b : Fin D → ℝ) :
    normSqLocal (fun d => a d - b d) ≤ 2 * normSqLocal a + 2 * normSqLocal b := by
  unfold normSqLocal
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun d _ => ?_
  nlinarith [sq_nonneg (a d + b d)]

private lemma normSq_mulVec_orth {D : ℕ} (R : Matrix (Fin D) (Fin D) ℝ)
    (hR : Rᵀ * R = 1) (v : Fin D → ℝ) :
    normSqLocal (R *ᵥ v) = normSqLocal v := by
  rw [normSqLocal_eq_normSq, normSqLocal_eq_normSq]
  unfold normSq
  have h1 : dot (R *ᵥ v) (R *ᵥ v) = dot v (Rᵀ *ᵥ (R *ᵥ v)) := by
    unfold dot Matrix.mulVec
    simp only [dotProduct, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => by ring
  rw [h1, Matrix.mulVec_mulVec, hR, Matrix.one_mulVec]

private lemma abs_edgeAlign_le_one_local {N D M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (hunit : ∀ i, normSq (Q i) = 1) (horth : ∀ a, (R a)ᵀ * R a = 1) (e : Fin E) :
    |edgeAlign edges Q R e| ≤ 1 := by
  unfold edgeAlign
  set u := Q (edges e).dst
  set w := R (edges e).op *ᵥ Q (edges e).src
  have hu : normSq u = 1 := hunit (edges e).dst
  have hw : normSq w = 1 := by
    rw [← normSqLocal_eq_normSq, normSq_mulVec_orth (R (edges e).op) (horth (edges e).op),
        normSqLocal_eq_normSq]
    exact hunit (edges e).src
  have hsub : 0 ≤ ∑ d : Fin D, (u d - w d) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hadd : 0 ≤ ∑ d : Fin D, (u d + w d) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hs_exp : ∑ d : Fin D, (u d - w d) ^ 2 = normSq u - 2 * dot u w + normSq w := by
    unfold normSq dot
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => by ring
  have ha_exp : ∑ d : Fin D, (u d + w d) ^ 2 = normSq u + 2 * dot u w + normSq w := by
    unfold normSq dot
    simp only [← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => by ring
  rw [abs_le]
  constructor <;> linarith

/-- Weighted total incidence degree `D_i(K) = ∑_{e: dst=i} K_e + ∑_{e: src=i} K_e` of site `i`. -/
def siteWeightedDeg {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then K e else 0) +
  (∑ e : Fin E, if (edges e).src = i then K e else 0)

/-- **THEOREM 1 — TWISTED GRAPH LAPLACIAN UPPER BOUND BY WEIGHTED SITE DEGREE.**
For nonnegative couplings `K_e ≥ 0` and orthogonal operators `R_aᵀ R_a = 1`, the quadratic edge
restoring energy along any fiber perturbation `v` satisfies
`∑_e K_e ‖v_{dst(e)} - R_{op(e)} v_{src(e)}‖² ≤ 2 ∑_i D_i(K) ‖v_i‖²`. -/
theorem edge_perturbation_quad_le_two_deg {N D M_op E : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : Fin E → ℝ) (v : Fin N → Fin D → ℝ)
    (hK : ∀ e, 0 ≤ K e)
    (hR : ∀ a, (R a)ᵀ * R a = 1) :
    ∑ e : Fin E, K e * normSq (fun d => v (edges e).dst d - (R (edges e).op *ᵥ v (edges e).src) d) ≤
      2 * ∑ i : Fin N, siteWeightedDeg edges K i * normSq (v i) := by
  have hstep :
      ∑ e : Fin E, K e * normSq (fun d => v (edges e).dst d - (R (edges e).op *ᵥ v (edges e).src) d) ≤
      ∑ e : Fin E, (2 * K e * normSq (v (edges e).dst) + 2 * K e * normSq (v (edges e).src)) := by
    refine Finset.sum_le_sum fun e _ => ?_
    rw [← normSqLocal_eq_normSq]
    have h1 := normSq_sub_le_two (v (edges e).dst) (R (edges e).op *ᵥ v (edges e).src)
    rw [normSq_mulVec_orth (R (edges e).op) (hR (edges e).op)] at h1
    simp only [normSqLocal_eq_normSq] at h1
    rw [normSqLocal_eq_normSq]
    have h2 := mul_le_mul_of_nonneg_left h1 (hK e)
    linarith
  have hreidx :
      ∑ e : Fin E, (2 * K e * normSq (v (edges e).dst) + 2 * K e * normSq (v (edges e).src)) =
      2 * ∑ i : Fin N, siteWeightedDeg edges K i * normSq (v i) := by
    rw [Finset.sum_add_distrib]
    have hdst :
        ∑ e : Fin E, 2 * K e * normSq (v (edges e).dst) =
        2 * ∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then K e else 0) * normSq (v i) := by
      rw [Finset.mul_sum]
      simp_rw [Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hite :
          ∑ i : Fin N, 2 * ((if (edges e).dst = i then K e else 0) * normSq (v i)) =
          2 * (K e * normSq (v (edges e).dst)) := by
        rw [Finset.sum_eq_single (edges e).dst]
        · simp
        · intro i _ hi
          simp [hi.symm]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [hite]; ring
    have hsrc :
        ∑ e : Fin E, 2 * K e * normSq (v (edges e).src) =
        2 * ∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then K e else 0) * normSq (v i) := by
      rw [Finset.mul_sum]
      simp_rw [Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hite :
          ∑ i : Fin N, 2 * ((if (edges e).src = i then K e else 0) * normSq (v i)) =
          2 * (K e * normSq (v (edges e).src)) := by
        rw [Finset.sum_eq_single (edges e).src]
        · simp
        · intro i _ hi
          simp [hi.symm]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [hite]; ring
    rw [hdst, hsrc, ← mul_add, ← Finset.sum_add_distrib]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold siteWeightedDeg
    ring
  linarith

/-- **THEOREM 2 — EXACT PAIRWISE DISPERSION IDENTITY FOR ZERO-SUM FIBER MODES.**
For any finite cluster `C` and any zero-sum perturbation `∑_{i ∈ C} v_i = 0`,
`∑_{i ∈ C} ∑_{j ∈ C} ‖v_i - v_j‖² = 2 |C| ∑_{i ∈ C} ‖v_i‖²`. -/
theorem cluster_pairwise_diff_sq_sum {N D : ℕ} (C : Finset (Fin N))
    (v : Fin N → Fin D → ℝ)
    (hzero : ∀ d : Fin D, ∑ i ∈ C, v i d = 0) :
    ∑ i ∈ C, ∑ j ∈ C, normSq (fun d => v i d - v j d) =
      2 * (C.card : ℝ) * ∑ i ∈ C, normSq (v i) := by
  have h1' :
      ∑ i ∈ C, ∑ j ∈ C, normSq (fun d => v i d - v j d) =
      ∑ d : Fin D, ∑ i ∈ C, ∑ j ∈ C, ((v i d) ^ 2 - 2 * v i d * v j d + (v j d) ^ 2) := by
    have ha :
        ∑ i ∈ C, ∑ j ∈ C, normSq (fun d => v i d - v j d) =
        ∑ i ∈ C, ∑ d : Fin D, ∑ j ∈ C, ((v i d) ^ 2 - 2 * v i d * v j d + (v j d) ^ 2) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [normSq, dot]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun j _ => by ring
    rw [ha, Finset.sum_comm]
  rw [h1']
  have hper_d : ∀ d : Fin D,
      ∑ i ∈ C, ∑ j ∈ C, ((v i d) ^ 2 - 2 * v i d * v j d + (v j d) ^ 2) =
      2 * (C.card : ℝ) * ∑ i ∈ C, (v i d) ^ 2 := by
    intro d
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have ht1 : ∑ i ∈ C, ∑ _j ∈ C, (v i d) ^ 2 = (C.card : ℝ) * ∑ i ∈ C, (v i d) ^ 2 := by
      simp [Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
    have ht2 : ∑ i ∈ C, ∑ j ∈ C, 2 * v i d * v j d = 0 := by
      have hfactor : ∑ i ∈ C, ∑ j ∈ C, 2 * v i d * v j d =
          ∑ i ∈ C, (2 * v i d) * ∑ j ∈ C, v j d := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
      rw [hfactor, hzero d]
      simp
    have ht3 : ∑ _i ∈ C, ∑ j ∈ C, (v j d) ^ 2 = (C.card : ℝ) * ∑ i ∈ C, (v i d) ^ 2 := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [ht1, ht2, ht3]
    ring
  simp_rw [hper_d]
  rw [← Finset.mul_sum]
  congr 1
  simp only [normSq, dot]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun d _ => by ring

/-- **THEOREM 3 — EXACT INFONCE FIBER DESTABILIZATION CURVATURE (β-INDEPENDENT AT FIXED `p_C`).**
At a collapsed `m`-fold cluster `C` (`|C| = m > 0`) with intra-cluster Boltzmann weight `p_C`, the
InfoNCE destabilizing quadratic form `(γ_d * p_C / m) * ∑_{i,j ∈ C} ‖v_i - v_j‖²` along any
zero-sum fiber perturbation `∑_{i ∈ C} v_i = 0` equals exactly `2 * γ_d * p_C * ∑_{i ∈ C} ‖v_i‖²`. -/
theorem infonce_fiber_destabilization_curvature {N D : ℕ} (C : Finset (Fin N))
    (hC : C.Nonempty) (γ_d p_C : ℝ) (v : Fin N → Fin D → ℝ)
    (hzero : ∀ d : Fin D, ∑ i ∈ C, v i d = 0) :
    (γ_d * p_C / (C.card : ℝ)) * ∑ i ∈ C, ∑ j ∈ C, normSq (fun d => v i d - v j d) =
      2 * γ_d * p_C * ∑ i ∈ C, normSq (v i) := by
  have hm : (C.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hC)
  rw [cluster_pairwise_diff_sq_sum C v hzero]
  field_simp [hm]

/-- **THEOREM 4 — SUFFICIENT QUADRATIC FIBER DESTABILIZATION BOUND.**
For any nonnegative bond weights `K`, orthogonal operators `R`, and nonzero vector field `v`,
whenever `∀ i, siteWeightedDeg edges K i < γ_d * p_C`, the supplied quadratic form difference
`2 γ_d p_C ∑ ‖v_i‖² - ∑_e K_e ‖v_dst - R_op v_src‖²` is strictly positive (`> 0`). This proves a
sufficient bound on that quadratic expression only; it does not assert a stability converse when
`γ_d * p_C ≤ D_i(K)` or expand the full constrained Hessian of `faithfulGaugeCapital`. -/
theorem quotient_shadow_instability_criterion {N D M_op E : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : Fin E → ℝ) (v : Fin N → Fin D → ℝ)
    (γ_d p_C : ℝ)
    (hK : ∀ e, 0 ≤ K e)
    (hR : ∀ a, (R a)ᵀ * R a = 1)
    (hhot : ∀ i : Fin N, siteWeightedDeg edges K i < γ_d * p_C)
    (hv_nz : ∃ i : Fin N, 0 < normSq (v i)) :
    0 < 2 * γ_d * p_C * (∑ i : Fin N, normSq (v i)) -
        ∑ e : Fin E, K e * normSq (fun d => v (edges e).dst d - (R (edges e).op *ᵥ v (edges e).src) d) := by
  have hle := edge_perturbation_quad_le_two_deg edges R K v hK hR
  have hstrict :
      2 * ∑ i : Fin N, siteWeightedDeg edges K i * normSq (v i) <
      2 * γ_d * p_C * ∑ i : Fin N, normSq (v i) := by
    have hrewrite :
        2 * γ_d * p_C * ∑ i : Fin N, normSq (v i) =
        2 * ∑ i : Fin N, (γ_d * p_C) * normSq (v i) := by
      rw [← Finset.mul_sum]; ring
    rw [hrewrite]
    apply mul_lt_mul_of_pos_left _ (by norm_num)
    obtain ⟨i0, hi0⟩ := hv_nz
    refine Finset.sum_lt_sum ?_ ⟨i0, Finset.mem_univ i0, mul_lt_mul_of_pos_right (hhot i0) hi0⟩
    intro i _
    have hnn : 0 ≤ normSq (v i) := by rw [← normSqLocal_eq_normSq]; exact normSqLocal_nonneg _
    exact mul_le_mul_of_nonneg_right (le_of_lt (hhot i)) hnn
  linarith

/-- Instantaneous external annealing power `Ẇ_gd(t) = -(γ̇_d(t) / β) ∑_i log P_i(Q(t))` associated
with smooth time-dependent InfoNCE cooling `γ_d(t)`. -/
def compactAnnealWorkPower {N D : ℕ} (β γ_d_dot : ℝ) (Q : Fin N → Fin D → ℝ) : ℝ :=
  -(γ_d_dot / β) * ∑ i : Fin N, Real.log (infoncePartition β Q i)

/-- **THEOREM 5 — POINTWISE OPEN-SYSTEM FIRST LAW FOR COMPACT BASIN ANNEALING.**
Along smooth trajectories with time-dependent InfoNCE cooling `γ_d(t)` and nonnegative bond
mobility `η_K ≥ 0`, the time derivative of `faithfulGaugeCapital` decomposes exactly into
nonnegative autonomous living dissipation `D_auto ≥ 0` plus explicit external cooling power
`Ẇ_gd = -(γ̇_d(t) / β) ∑_i log P_i(Q(t))`. -/
theorem compact_annealing_first_law_pointwise {N D M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_R η_K γ₁ γ₂ β : ℝ)
    (hr : 0 < r) (hηR : 0 ≤ η_R) (hηK : 0 ≤ η_K) (hβ : β ≠ 0)
    (γ_d : ℝ → ℝ) (γ_d_dot : ℝ)
    (Q : ℝ → Fin N → Fin D → ℝ)
    (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hγd : HasDerivAt γ_d γ_d_dot t)
    (hunit : ∀ i, normSq (Q t i) = 1)
    (hKpos : ∀ e, 0 < K t e)
    (hQ : ∀ i d, HasDerivAt (fun s => Q s i d)
      (FaithfulGaugeCoherenceCapital.tangProj (Q t i) (siteGradFaithful edges γ₁ γ₂ (γ_d t) β (Q t) (R t) (K t) i) d) t)
    (hR : ∀ a i j, HasDerivAt (fun s => R s a i j)
      (((η_R • gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)) * R t a) i j) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t) :
    let vQ := fun i => FaithfulGaugeCoherenceCapital.tangProj (Q t i) (siteGradFaithful edges γ₁ γ₂ (γ_d t) β (Q t) (R t) (K t) i)
    let Ω := fun a => gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)
    let D_auto :=
      (∑ i : Fin N, normSq (vQ i)) +
      (∑ a : Fin M_op, η_R * frobSq (Ω a)) +
      (∑ e : Fin E, clrMobility η_K (K t e) * (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2)
    HasDerivAt (fun s => faithfulGaugeCapital edges r γ₁ γ₂ (γ_d s) β (Q s) (R s) (K s))
      (D_auto + compactAnnealWorkPower β γ_d_dot (Q t)) t ∧ 0 ≤ D_auto := by
  intro vQ Ω D_auto
  have hbase := faithful_gauge_clr_ascent_pointwise edges r η_R η_K γ₁ γ₂ (γ_d t) β
    hr hηR hηK hβ Q R K t hunit hKpos hQ hR hK
  -- Express F(γ_d(s)) = F(γ_d(t)) - ((γ_d(s) - γ_d(t)) / β) * ∑_i log P_i(Q(s))
  have hlog_diff : DifferentiableAt ℝ (fun s => ∑ i : Fin N, Real.log (infoncePartition β (Q s) i)) t := by
    have hP_pos : ∀ i : Fin N, 0 < infoncePartition β (Q t) i := by
      intro i
      unfold infoncePartition infonceSum
      apply div_pos
      · exact Finset.sum_pos (fun j _ => Real.exp_pos _) (Finset.univ_nonempty)
      · exact Nat.cast_pos.mpr (NeZero.pos N)
    have hQ_diff : ∀ i d, DifferentiableAt ℝ (fun s => Q s i d) t := fun i d => (hQ i d).differentiableAt
    refine DifferentiableAt.fun_sum fun i _ => ?_
    refine DifferentiableAt.log ?_ (ne_of_gt (hP_pos i))
    unfold infoncePartition infonceSum
    refine DifferentiableAt.div_const ?_ _
    refine DifferentiableAt.fun_sum fun j _ => ?_
    refine DifferentiableAt.exp ?_
    refine DifferentiableAt.const_mul ?_ β
    unfold dot
    exact DifferentiableAt.fun_sum fun d _ => (hQ_diff i d).mul (hQ_diff j d)
  have hsub_deriv :
      HasDerivAt (fun s => ((γ_d s - γ_d t) / β) * ∑ i : Fin N, Real.log (infoncePartition β (Q s) i))
        ((γ_d_dot / β) * ∑ i : Fin N, Real.log (infoncePartition β (Q t) i)) t := by
    have h1 : HasDerivAt (fun s => (γ_d s - γ_d t) / β) (γ_d_dot / β) t :=
      (hγd.sub_const (γ_d t)).div_const β
    convert h1.mul hlog_diff.hasDerivAt using 1
    simp [sub_self, zero_div, zero_mul, add_zero]
  have hcomb :
      HasDerivAt (fun s => faithfulGaugeCapital edges r γ₁ γ₂ (γ_d s) β (Q s) (R s) (K s))
        (D_auto + compactAnnealWorkPower β γ_d_dot (Q t)) t := by
    convert hbase.1.sub hsub_deriv using 1
    · funext s
      simp only [Pi.sub_apply]
      unfold faithfulGaugeCapital infoncePotential
      ring
    · unfold compactAnnealWorkPower
      ring
  exact ⟨hcomb, hbase.2⟩

/-- **THEOREM 6 — INTERVAL `[0, T]` POSITIVITY & POST-COOLING AUTONOMOUS ASCENT FOR COMPACT BASIN ANNEALING.**
Under any bounded nonnegative mobility schedule `0 ≤ η_K(t) ≤ η_max` and smooth cooling schedule
`γ_d(t)` that becomes constant `γ_d(t) = γ_d_cold` on `[T_cool, T]`, bond positivity `K_e(t) > 0`
holds unconditionally across the full interval `[0, T]` and `faithfulGaugeCapital` is
monotone nondecreasing (`MonotoneOn`) on `[T_cool, T]` with zero explicit cooling work. -/
theorem compact_annealing_interval_pos_and_post_cool_ascent {N D M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_R η_max γ₁ γ₂ γ_d_cold β T_cool T : ℝ)
    (hr : 0 < r) (hηR : 0 ≤ η_R) (hβ : β ≠ 0)
    (hT0 : 0 ≤ T_cool) (_hT1 : T_cool ≤ T)
    (η_K γ_d : ℝ → ℝ)
    (hη_bounds : ∀ s ∈ Set.Icc 0 T, 0 ≤ η_K s ∧ η_K s ≤ η_max)
    (hγ_const : ∀ s ∈ Set.Icc T_cool T, γ_d s = γ_d_cold)
    (Q : ℝ → Fin N → Fin D → ℝ)
    (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : ℝ → Fin E → ℝ)
    (h0 : ∀ e, 0 < K 0 e)
    (hunit : ∀ s ∈ Set.Icc 0 T, ∀ i, normSq (Q s i) = 1)
    (horth : ∀ s ∈ Set.Icc 0 T, ∀ a, (R s a)ᵀ * R s a = 1)
    (hQ : ∀ s ∈ Set.Icc 0 T, ∀ i d, HasDerivAt (fun s' => Q s' i d)
      (FaithfulGaugeCoherenceCapital.tangProj (Q s i) (siteGradFaithful edges γ₁ γ₂ (γ_d s) β (Q s) (R s) (K s) i) d) s)
    (hR : ∀ s ∈ Set.Icc 0 T, ∀ a i j, HasDerivAt (fun s' => R s' a i j)
      (((η_R • gaugeSkew (opCrossCov edges (Q s) (K s) a) (R s a)) * R s a) i j) s)
    (hK : ∀ s ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s' => K s' e)
      (clrDrift (η_K s) r (edgeAlign edges (Q s) (R s) e) (K s e)) s) :
    (∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e) ∧
    MonotoneOn (fun s => faithfulGaugeCapital edges r γ₁ γ₂ γ_d_cold β (Q s) (R s) (K s))
      (Set.Icc T_cool T) := by
  have h12r : 0 ≤ 1 + 2 / r := by positivity
  have hpos_full : ∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e := by
    intro t ht e
    have hlin : ∀ s ∈ Set.Icc 0 T, 0 < K s e →
        -(η_max * (1 + 2 / r)) * K s e ≤
          clrDrift (η_K s) r (edgeAlign edges (Q s) (R s) e) (K s e) := by
      intro s hs hks
      have hb := hη_bounds s hs
      have h1 := clrDrift_ge_neg_mul (η_K s) r (edgeAlign edges (Q s) (R s) e) (K s e)
        hb.1 (abs_edgeAlign_le_one_local edges (Q s) (R s) (hunit s hs) (horth s hs) e) hks
      have h2 : η_K s * (1 + 2 / r) ≤ η_max * (1 + 2 / r) :=
        mul_le_mul_of_nonneg_right hb.2 h12r
      nlinarith
    have hpos : ∀ s ∈ Set.Icc 0 T, 0 < K s e := fun s hs =>
      lt_of_lt_of_le (mul_pos (h0 e) (Real.exp_pos _))
        (pos_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
          (fun u hu => hK u hu e) hlin (h0 e) s hs)
    exact ⟨hpos t ht, lower_bound_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
      (fun u hu => hK u hu e) hpos hlin t ht⟩
  refine ⟨hpos_full, ?_⟩
  have hsub : Set.Icc T_cool T ⊆ Set.Icc 0 T := fun s hs => ⟨le_trans hT0 hs.1, hs.2⟩
  have hasc := fun t (ht : t ∈ Set.Icc T_cool T) =>
    faithful_gauge_clr_ascent_pointwise edges r η_R (η_K t) γ₁ γ₂ γ_d_cold β
      hr hηR (hη_bounds t (hsub ht)).1 hβ Q R K t
      (hunit t (hsub ht)) (fun e => (hpos_full t (hsub ht) e).1)
      (by simpa [hγ_const t ht] using hQ t (hsub ht))
      (hR t (hsub ht)) (hK t (hsub ht))
  refine monotoneOn_of_deriv_nonneg (convex_Icc T_cool T)
    (fun z hz => (hasc z hz).1.continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Icc]
    exact fun z hz => (hasc z (Set.Ioo_subset_Icc_self hz)).1.differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro z hz
    rw [(hasc z (Set.Ioo_subset_Icc_self hz)).1.deriv]
    exact (hasc z (Set.Ioo_subset_Icc_self hz)).2

/-! ## Section 2: Non-Compact Conformal `SL(2, ℝ)` Scale-Width Cooling & Long-Range Capture -/

/-- Exact conformal Lorentzian alignment kernel `c(σ, d²) = (σ² - d²) / (σ² + d²)`. -/
def confKernel (σ d2 : ℝ) : ℝ :=
  (σ ^ 2 - d2) / (σ ^ 2 + d2)

/-- Exact partial derivative `∂c/∂σ = 4 σ d² / (σ² + d²)²`. -/
def confKernelSigmaDeriv (σ d2 : ℝ) : ℝ :=
  4 * σ * d2 / (σ ^ 2 + d2) ^ 2

/-- **THEOREM 7 — EXACT SCALE-WIDTH DERIVATIVE AND MONOTONICITY OF CONFORMAL ALIGNMENT.**
For `σ > 0` and `d² ≥ 0`, `∂/∂σ ((σ² - d²)/(σ² + d²)) = 4 σ d² / (σ² + d²)² ≥ 0`. -/
theorem conformal_align_sigma_deriv (σ d2 : ℝ) (hσ : 0 < σ) (hd2 : 0 ≤ d2) :
    HasDerivAt (fun s => confKernel s d2) (confKernelSigmaDeriv σ d2) σ ∧
    0 ≤ confKernelSigmaDeriv σ d2 := by
  have hden_pos : 0 < σ ^ 2 + d2 := by positivity
  have hnum : HasDerivAt (fun s => s ^ 2 - d2) (2 * σ) σ := by
    simpa using (hasDerivAt_pow 2 σ).sub_const d2
  have hden : HasDerivAt (fun s => s ^ 2 + d2) (2 * σ) σ := by
    simpa using (hasDerivAt_pow 2 σ).add_const d2
  have hdiv := hnum.div hden (ne_of_gt hden_pos)
  have hsimp : (2 * σ * (σ ^ 2 + d2) - (σ ^ 2 - d2) * (2 * σ)) / (σ ^ 2 + d2) ^ 2 =
      confKernelSigmaDeriv σ d2 := by
    unfold confKernelSigmaDeriv
    ring
  rw [hsimp] at hdiv
  refine ⟨hdiv, ?_⟩
  unfold confKernelSigmaDeriv
  positivity

/-- Conformal radial capture force magnitude `F_cap(σ, d) = 4 σ² d / (σ² + d²)²`. -/
def confCaptureForce (σ d : ℝ) : ℝ :=
  4 * σ ^ 2 * d / (σ ^ 2 + d ^ 2) ^ 2

/-- **THEOREM 8 — LONG-RANGE CAPTURE DOMINANCE OF BROAD CONFORMAL SCALE `σ_hot > σ_cold`.**
For any `0 < σ_cold < σ_hot` and every residual distance `d > 0` beyond the geometric mean
`d² > σ_cold * σ_hot`, the broad conformal attractive force strictly exceeds the narrow force.
This explains why cooling `σ(t): σ_hot → σ_cold` rescues isolated boundary vertices from vanishing
`1/d³` tails before CLR cauterization engages. -/
theorem conformal_capture_force_broad_dominates (σ_cold σ_hot d : ℝ)
    (hc : 0 < σ_cold) (hlt : σ_cold < σ_hot) (hd : 0 < d) (hfar : σ_cold * σ_hot < d ^ 2) :
    confCaptureForce σ_cold d < confCaptureForce σ_hot d := by
  unfold confCaptureForce
  have hh : 0 < σ_hot := lt_trans hc hlt
  have hdc : 0 < (σ_cold ^ 2 + d ^ 2) ^ 2 := by positivity
  have hdh : 0 < (σ_hot ^ 2 + d ^ 2) ^ 2 := by positivity
  rw [div_lt_div_iff₀ hdc hdh]
  have hdiff :
      4 * σ_hot ^ 2 * d * (σ_cold ^ 2 + d ^ 2) ^ 2 -
      4 * σ_cold ^ 2 * d * (σ_hot ^ 2 + d ^ 2) ^ 2 =
      4 * d * (σ_hot - σ_cold) * (σ_hot + σ_cold) * (d ^ 2 - σ_cold * σ_hot) * (d ^ 2 + σ_cold * σ_hot) := by
    ring
  have hpos :
      0 < 4 * d * (σ_hot - σ_cold) * (σ_hot + σ_cold) *
          (d ^ 2 - σ_cold * σ_hot) * (d ^ 2 + σ_cold * σ_hot) := by
    have h1 : 0 < σ_hot - σ_cold := sub_pos.mpr hlt
    have h2 : 0 < σ_hot + σ_cold := add_pos hh hc
    have h3 : 0 < d ^ 2 - σ_cold * σ_hot := sub_pos.mpr hfar
    have h4 : 0 < d ^ 2 + σ_cold * σ_hot := by positivity
    positivity
  linarith

/-- Unimodular `SL(2, ℝ)` x-residual `e^{-λ/2} x_dst - e^{λ/2} x_src - b̃_op`. -/
def sl2Dx {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (x : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * x (edges e).dst -
  Real.exp (lam (edges e).op / 2) * x (edges e).src - bt (edges e).op

/-- Unimodular `SL(2, ℝ)` y-residual `e^{-λ/2} y_dst - e^{λ/2} y_src`. -/
def sl2Dy {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (y : Fin N → ℝ) (lam : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * y (edges e).dst -
  Real.exp (lam (edges e).op / 2) * y (edges e).src

/-- Squared 2D unimodular residual `d_e² = dx_e² + dy_e²`. -/
def sl2D2 {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  (sl2Dx edges x lam bt e) ^ 2 + (sl2Dy edges y lam e) ^ 2

/-- Conformal 2D unimodular edge alignment `c_e(σ) = (σ² - d_e²) / (σ² + d_e²)`. -/
def sl2Align {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  confKernel σ (sl2D2 edges x y lam bt e)

private lemma abs_sl2Align_le_one {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    {σ : ℝ} (hσ : 0 < σ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) :
    |sl2Align edges σ x y lam bt e| ≤ 1 := by
  unfold sl2Align confKernel sl2D2
  have hd : 0 ≤ (sl2Dx edges x lam bt e) ^ 2 + (sl2Dy edges y lam e) ^ 2 := by positivity
  have hden : 0 < σ ^ 2 + ((sl2Dx edges x lam bt e) ^ 2 + (sl2Dy edges y lam e) ^ 2) := by positivity
  rw [abs_le]
  constructor
  · rw [le_div_iff₀ hden]; linarith [sq_nonneg σ]
  · rw [div_le_iff₀ hden]; linarith

/-- Conformal alignment radial derivative factor `-4 σ² / (σ² + d_e²)²`. -/
def sl2AlignFac {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  -(4 * σ ^ 2) / (σ ^ 2 + sl2D2 edges x y lam bt e) ^ 2

/-- 2D Euclidean InfoNCE contrast weight `P_{ij} = exp(-β ‖(x_i-x_j, y_i-y_j)‖²) / Z_i`. -/
def sl2InfonceWeight {N : ℕ} (β : ℝ) (x y : Fin N → ℝ) (i j : Fin N) : ℝ :=
  Real.exp (-β * ((x i - x j) ^ 2 + (y i - y j) ^ 2)) /
    ∑ k : Fin N, Real.exp (-β * ((x i - x k) ^ 2 + (y i - y k) ^ 2))

/-- Exact 2D conformal Free Coherence Capital `F_conf(x, y, λ, b̃, K; σ)`. -/
def sl2FreeCapital {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (r σ γ₁ γ_v γ_y τ β : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, (K e * sl2Align edges σ x y lam bt e - clrCost r (K e))) -
  (γ₁ / 2) * (∑ i : Fin N, x i) ^ 2 -
  (γ_v / 4) * ((∑ i : Fin N, x i ^ 2) / (N : ℝ) - 1) ^ 2 -
  (γ_y / 2) * (∑ i : Fin N, y i ^ 2) -
  τ * ∑ i : Fin N, Real.log ((∑ j : Fin N, Real.exp (-β * ((x i - x j) ^ 2 + (y i - y j) ^ 2))) / (N : ℝ))

/-- Exact external cooling power `Ẇ_σ = σ̇ ∑_e K_e (4 σ d_e² / (σ² + d_e²)²)` during scale-width cooling. -/
def conformalCoolingWorkPower {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ σ_dot : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) : ℝ :=
  σ_dot * ∑ e : Fin E, K e * confKernelSigmaDeriv σ (sl2D2 edges x y lam bt e)

/-- Exact gradients of `sl2FreeCapital` in `x, y, lam, bt`. -/
def sl2GradX {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ γ₁ γ_v τ β : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then
    K e * sl2AlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e * Real.exp (-(lam (edges e).op / 2)) else 0) -
  (∑ e : Fin E, if (edges e).src = i then
    K e * sl2AlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e * Real.exp (lam (edges e).op / 2) else 0) -
  γ₁ * (∑ j : Fin N, x j) -
  (γ_v / (N : ℝ)) * ((∑ j : Fin N, x j ^ 2) / (N : ℝ) - 1) * x i +
  2 * (τ * β) * ∑ j : Fin N, (sl2InfonceWeight β x y i j + sl2InfonceWeight β x y j i) * (x i - x j)

def sl2GradY {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ γ_y τ β : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then
    K e * sl2AlignFac edges σ x y lam bt e * sl2Dy edges y lam e * Real.exp (-(lam (edges e).op / 2)) else 0) -
  (∑ e : Fin E, if (edges e).src = i then
    K e * sl2AlignFac edges σ x y lam bt e * sl2Dy edges y lam e * Real.exp (lam (edges e).op / 2) else 0) -
  γ_y * y i +
  2 * (τ * β) * ∑ j : Fin N, (sl2InfonceWeight β x y i j + sl2InfonceWeight β x y j i) * (y i - y j)

def sl2GradLam {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  -(1 / 2 : ℝ) * ∑ e : Fin E, if (edges e).op = a then
    K e * sl2AlignFac edges σ x y lam bt e *
      (sl2Dx edges x lam bt e *
        (Real.exp (-(lam a / 2)) * x (edges e).dst + Real.exp (lam a / 2) * x (edges e).src) +
       sl2Dy edges y lam e *
        (Real.exp (-(lam a / 2)) * y (edges e).dst + Real.exp (lam a / 2) * y (edges e).src)) else 0

def sl2GradBt {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  -(∑ e : Fin E, if (edges e).op = a then K e * sl2AlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e else 0)

private lemma sl2Align_hasDerivAt_with_sigma {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ → ℝ) (σ_dot : ℝ) (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ)
    (vx vy : Fin N → ℝ) (vl vb : Fin M_op → ℝ) (t : ℝ)
    (hσ_pos : 0 < σ t) (hσ : HasDerivAt σ σ_dot t)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (vx i) t)
    (hy : ∀ i, HasDerivAt (fun s => y s i) (vy i) t)
    (hlam : ∀ a, HasDerivAt (fun s => lam s a) (vl a) t)
    (hbt : ∀ a, HasDerivAt (fun s => bt s a) (vb a) t) (e : Fin E) :
    HasDerivAt (fun s => sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e)
      (sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
        (sl2Dx edges (x t) (lam t) (bt t) e *
          (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
           Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
           (1 / 2 : ℝ) * vl (edges e).op *
             (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
              Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
           vb (edges e).op) +
         sl2Dy edges (y t) (lam t) e *
          (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
           Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
           (1 / 2 : ℝ) * vl (edges e).op *
             (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
              Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) +
       σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e)) t := by
  let a := (edges e).op
  let s_i := (edges e).src
  let d_i := (edges e).dst
  have h1 : HasDerivAt (fun s => Real.exp (-(lam s a / 2)))
      (Real.exp (-(lam t a / 2)) * (-(vl a / 2))) t := ((hlam a).div_const 2).neg.exp
  have h2 : HasDerivAt (fun s => Real.exp (lam s a / 2))
      (Real.exp (lam t a / 2) * (vl a / 2)) t := ((hlam a).div_const 2).exp
  have hdx_raw := ((h1.mul (hx d_i)).sub (h2.mul (hx s_i))).sub (hbt a)
  let dx_dot := Real.exp (-(lam t a / 2)) * vx d_i - Real.exp (lam t a / 2) * vx s_i -
    (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t d_i + Real.exp (lam t a / 2) * x t s_i) - vb a
  have hdx : HasDerivAt (fun s => sl2Dx edges (x s) (lam s) (bt s) e) dx_dot t := by
    convert hdx_raw using 1
    simp only [dx_dot, a, s_i, d_i]; ring
  have hdy_raw := (h1.mul (hy d_i)).sub (h2.mul (hy s_i))
  let dy_dot := Real.exp (-(lam t a / 2)) * vy d_i - Real.exp (lam t a / 2) * vy s_i -
    (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t d_i + Real.exp (lam t a / 2) * y t s_i)
  have hdy : HasDerivAt (fun s => sl2Dy edges (y s) (lam s) e) dy_dot t := by
    convert hdy_raw using 1
    simp only [dy_dot, a, s_i, d_i]; ring
  have hd2 : HasDerivAt (fun s => sl2D2 edges (x s) (y s) (lam s) (bt s) e)
      (2 * sl2Dx edges (x t) (lam t) (bt t) e * dx_dot + 2 * sl2Dy edges (y t) (lam t) e * dy_dot) t := by
    convert (hdx.pow 2).add (hdy.pow 2) using 1
    ring
  have hσ2 : HasDerivAt (fun s => (σ s) ^ 2) (2 * σ t * σ_dot) t := by
    convert hσ.pow 2 using 1
    ring
  have hden_pos : 0 < (σ t) ^ 2 + sl2D2 edges (x t) (y t) (lam t) (bt t) e := by
    unfold sl2D2; positivity
  have hquot := (hσ2.sub hd2).div (hσ2.add hd2) (ne_of_gt hden_pos)
  convert hquot using 1
  unfold sl2AlignFac confKernelSigmaDeriv
  simp only [Pi.sub_apply, Pi.add_apply]
  have hne : ((σ t) ^ 2 + sl2D2 edges (x t) (y t) (lam t) (bt t) e) ≠ 0 := ne_of_gt hden_pos
  field_simp [hne]
  ring

private lemma sl2Infonce_hasDerivAt {N : ℕ} [NeZero N] (τ β : ℝ)
    (x y : ℝ → Fin N → ℝ) (vx vy : Fin N → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (vx i) t)
    (hy : ∀ i, HasDerivAt (fun s => y s i) (vy i) t) :
    HasDerivAt
      (fun s => τ * ∑ i : Fin N, Real.log ((∑ j : Fin N, Real.exp (-β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2))) / (N : ℝ)))
      (-(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) -
       (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i)) t := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (NeZero.pos N)
  have hlog_i : ∀ i : Fin N,
      HasDerivAt
        (fun s => Real.log ((∑ j : Fin N, Real.exp (-β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2))) / (N : ℝ)))
        (∑ j : Fin N, sl2InfonceWeight β (x t) (y t) i j *
          (-2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)))) t := by
    intro i
    have hsum_pos : 0 < ∑ j : Fin N, Real.exp (-β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2)) :=
      Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
    have hterm : ∀ j : Fin N,
        HasDerivAt (fun s => Real.exp (-β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2)))
          (Real.exp (-β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2)) *
            (-2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)))) t := by
      intro j
      have hdx : HasDerivAt (fun s => (x s i - x s j) ^ 2) (2 * (x t i - x t j) * (vx i - vx j)) t := by
        convert ((hx i).sub (hx j)).pow 2 using 1
        simp only [Pi.sub_apply]; ring
      have hdy : HasDerivAt (fun s => (y s i - y s j) ^ 2) (2 * (y t i - y t j) * (vy i - vy j)) t := by
        convert ((hy i).sub (hy j)).pow 2 using 1
        simp only [Pi.sub_apply]; ring
      have harg := (hdx.add hdy).const_mul (-β)
      have hexp := harg.exp
      convert hexp using 1
      simp only [Pi.add_apply]; ring
    have hZ : HasDerivAt (fun s => ∑ j : Fin N, Real.exp (-β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2)))
        (∑ j : Fin N, Real.exp (-β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2)) *
          (-2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)))) t :=
      HasDerivAt.fun_sum fun j _ => hterm j
    have hdiv := (hZ.div_const (N : ℝ)).log (ne_of_gt (div_pos hsum_pos hNpos))
    convert hdiv using 1
    unfold sl2InfonceWeight
    have hZne : (∑ j : Fin N, Real.exp (-β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2))) ≠ 0 := ne_of_gt hsum_pos
    have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
    simp_rw [div_mul_eq_mul_div]
    rw [← Finset.sum_div]
    field_simp [hZne, hNne]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hsum_log : HasDerivAt
      (fun s => ∑ i : Fin N, Real.log ((∑ j : Fin N, Real.exp (-β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2))) / (N : ℝ)))
      (∑ i : Fin N, ∑ j : Fin N, sl2InfonceWeight β (x t) (y t) i j *
        (-2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)))) t :=
    HasDerivAt.fun_sum fun i _ => hlog_i i
  have htot := hsum_log.const_mul τ
  convert htot using 1
  have hsym : ∀ (u v : Fin N → ℝ),
      -(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (u i - u j)) * v i) =
      τ * ∑ i : Fin N, ∑ j : Fin N, sl2InfonceWeight β (x t) (y t) i j * (-2 * β * ((u i - u j) * (v i - v j))) := by
    intro u v
    have hsplit :
        ∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (u i - u j)) * v i =
        (∑ i : Fin N, ∑ j : Fin N, 2 * τ * β * sl2InfonceWeight β (x t) (y t) i j * (u i - u j) * v i) +
        (∑ i : Fin N, ∑ j : Fin N, 2 * τ * β * sl2InfonceWeight β (x t) (y t) j i * (u i - u j) * v i) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit]
    have hswap :
        ∑ i : Fin N, ∑ j : Fin N, 2 * τ * β * sl2InfonceWeight β (x t) (y t) j i * (u i - u j) * v i =
        ∑ i : Fin N, ∑ j : Fin N, -(2 * τ * β * sl2InfonceWeight β (x t) (y t) i j * (u i - u j) * v j) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [hswap, ← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [sub_eq_add_neg, hsym (x t) vx, hsym (y t) vy, ← mul_add, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- **THEOREM 9 — POINTWISE OPEN-SYSTEM FIRST LAW FOR CONFORMAL `SL(2, ℝ)` SCALE-WIDTH COOLING.**
Along any smooth trajectory with time-dependent conformal width `σ(t) > 0` and nonnegative bond
mobility `η_K ≥ 0`, `dF_conf/dt = D_auto + Ẇ_σ` with `D_auto ≥ 0` and exact external cooling work
`Ẇ_σ = σ̇(t) ∑_e K_e (4 σ(t) d_e² / (σ(t)² + d_e²)²)`. -/
theorem conformal_scale_cooling_first_law_pointwise {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_u η_l η_b η_K γ₁ γ_v γ_y τ β : ℝ)
    (hr : 0 < r) (hηu : 0 ≤ η_u) (hηl : 0 ≤ η_l) (hηb : 0 ≤ η_b) (hηK : 0 ≤ η_K)
    (σ : ℝ → ℝ) (σ_dot : ℝ)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hσ_pos : 0 < σ t) (hσ : HasDerivAt σ σ_dot t)
    (hKpos : ∀ e, 0 < K t e)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (η_u * sl2GradX edges (σ t) γ₁ γ_v τ β (x t) (y t) (lam t) (bt t) (K t) i) t)
    (hy : ∀ i, HasDerivAt (fun s => y s i) (η_u * sl2GradY edges (σ t) γ_y τ β (x t) (y t) (lam t) (bt t) (K t) i) t)
    (hlam : ∀ a, HasDerivAt (fun s => lam s a) (η_l * sl2GradLam edges (σ t) (x t) (y t) (lam t) (bt t) (K t) a) t)
    (hbt : ∀ a, HasDerivAt (fun s => bt s a) (η_b * sl2GradBt edges (σ t) (x t) (y t) (lam t) (bt t) (K t) a) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e)) t) :
    let gx := sl2GradX edges (σ t) γ₁ γ_v τ β (x t) (y t) (lam t) (bt t) (K t)
    let gy := sl2GradY edges (σ t) γ_y τ β (x t) (y t) (lam t) (bt t) (K t)
    let gl := sl2GradLam edges (σ t) (x t) (y t) (lam t) (bt t) (K t)
    let gb := sl2GradBt edges (σ t) (x t) (y t) (lam t) (bt t) (K t)
    let D_auto :=
      (∑ i : Fin N, η_u * (gx i) ^ 2) +
      (∑ i : Fin N, η_u * (gy i) ^ 2) +
      (∑ a : Fin M_op, η_l * (gl a) ^ 2) +
      (∑ a : Fin M_op, η_b * (gb a) ^ 2) +
      (∑ e : Fin E, clrMobility η_K (K t e) *
        (clrCostSlope r (K t e) - sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) ^ 2)
    HasDerivAt (fun s => sl2FreeCapital edges r (σ s) γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s))
      (D_auto + conformalCoolingWorkPower edges (σ t) σ_dot (x t) (y t) (lam t) (bt t) (K t)) t ∧
    0 ≤ D_auto := by
  intro gx gy gl gb D_auto
  let vx := fun i => η_u * gx i
  let vy := fun i => η_u * gy i
  let vl := fun a => η_l * gl a
  let vb := fun a => η_b * gb a
  have hsum_ite_swap : ∀ {A : Type} [Fintype A] [DecidableEq A]
      (idx : Fin E → A) (w : Fin E → ℝ) (v : A → ℝ),
      ∑ e : Fin E, w e * v (idx e) = ∑ a : A, (∑ e : Fin E, if idx e = a then w e else 0) * v a := by
    intro A _ _ idx w v
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [Finset.sum_eq_single (idx e)]
    · simp
    · intro a _ ha; simp [ha.symm]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hE_align :
      HasDerivAt (fun s => ∑ e : Fin E, K s e * sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e)
        (∑ e : Fin E,
          (clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
              sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e +
            K t e *
              (sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
                (sl2Dx edges (x t) (lam t) (bt t) e *
                  (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
                   Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
                   (1 / 2 : ℝ) * vl (edges e).op *
                     (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                      Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
                   vb (edges e).op) +
                 sl2Dy edges (y t) (lam t) e *
                  (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
                   Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
                   (1 / 2 : ℝ) * vl (edges e).op *
                     (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                      Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) +
               σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e)))) t :=
    HasDerivAt.fun_sum fun e _ =>
      (hK e).mul (sl2Align_hasDerivAt_with_sigma edges σ σ_dot x y lam bt vx vy vl vb t hσ_pos hσ hx hy hlam hbt e)
  have hE_cost :
      HasDerivAt (fun s => ∑ e : Fin E, clrCost r (K s e))
        (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e)) t :=
    HasDerivAt.fun_sum fun e _ => by
      simpa [Function.comp_def] using (clrCost_hasDerivAt r (K t e) (hKpos e)).comp t (hK e)
  have hE_tot :
      HasDerivAt (fun s => ∑ e : Fin E, (K s e * sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K s e)))
        ((∑ e : Fin E,
          (clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
              sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e +
            K t e *
              (sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
                (sl2Dx edges (x t) (lam t) (bt t) e *
                  (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
                   Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
                   (1 / 2 : ℝ) * vl (edges e).op *
                     (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                      Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
                   vb (edges e).op) +
                 sl2Dy edges (y t) (lam t) e *
                  (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
                   Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
                   (1 / 2 : ℝ) * vl (edges e).op *
                     (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                      Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) +
               σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e)))) -
         (∑ e : Fin E, clrCostSlope r (K t e) *
           clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e))) t := by
    have hsub := hE_align.sub hE_cost
    convert hsub using 1
    funext s
    simp only [Pi.sub_apply]
    exact Finset.sum_sub_distrib _ _
  have hDip :
      HasDerivAt (fun s => (γ₁ / 2) * (∑ i : Fin N, x s i) ^ 2)
        (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) t := by
    have hs : HasDerivAt (fun s => ∑ i : Fin N, x s i) (∑ i : Fin N, vx i) t :=
      HasDerivAt.fun_sum fun i _ => hx i
    have hsq : HasDerivAt (fun s => (∑ i : Fin N, x s i) ^ 2)
        (2 * (∑ j : Fin N, x t j) * ∑ i : Fin N, vx i) t := by
      convert hs.pow 2 using 1
      ring
    convert hsq.const_mul (γ₁ / 2) using 1
    have hrew : (γ₁ / 2) * (2 * (∑ j : Fin N, x t j) * ∑ i : Fin N, vx i) =
        (γ₁ * ∑ j : Fin N, x t j) * ∑ i : Fin N, vx i := by ring
    rw [hrew, ← Finset.mul_sum]
  have hVar :
      HasDerivAt (fun s => (γ_v / 4) * ((∑ i : Fin N, x s i ^ 2) / (N : ℝ) - 1) ^ 2)
        (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) t := by
    have hsum2 : HasDerivAt (fun s => ∑ i : Fin N, x s i ^ 2) (∑ i : Fin N, 2 * x t i * vx i) t :=
      HasDerivAt.fun_sum fun i _ => by
        convert (hx i).pow 2 using 1
        ring
    have hmean := (hsum2.div_const (N : ℝ)).sub_const 1
    have hsq : HasDerivAt (fun s => ((∑ i : Fin N, x s i ^ 2) / (N : ℝ) - 1) ^ 2)
        (2 * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * ((∑ i : Fin N, 2 * x t i * vx i) / (N : ℝ))) t := by
      convert hmean.pow 2 using 1
      ring
    convert hsq.const_mul (γ_v / 4) using 1
    set A : ℝ := (∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1
    have hrew :
        (γ_v / 4) * (2 * A * ((∑ i : Fin N, 2 * x t i * vx i) / (N : ℝ))) =
        ((γ_v / 4) * 2 * A / (N : ℝ)) * ∑ i : Fin N, 2 * x t i * vx i := by
      ring
    rw [hrew, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hYpen :
      HasDerivAt (fun s => (γ_y / 2) * ∑ i : Fin N, y s i ^ 2)
        (∑ i : Fin N, (γ_y * y t i) * vy i) t := by
    have hsum2 : HasDerivAt (fun s => ∑ i : Fin N, y s i ^ 2) (∑ i : Fin N, 2 * y t i * vy i) t :=
      HasDerivAt.fun_sum fun i _ => by
        convert (hy i).pow 2 using 1
        ring
    convert hsum2.const_mul (γ_y / 2) using 1
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
  have hInf := sl2Infonce_hasDerivAt τ β x y vx vy t hx hy
  have hF := (((hE_tot.sub hDip).sub hVar).sub hYpen).sub hInf
  have hCLR_part :
      (∑ e : Fin E, clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
          sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) -
      (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e)) =
      ∑ e : Fin E, clrMobility η_K (K t e) *
        (clrCostSlope r (K t e) - sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) (hKpos e) hr.ne']
    ring
  have hXdst := hsum_ite_swap (fun e => (edges e).dst)
    (fun e => K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
      sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2))) vx
  have hXsrc := hsum_ite_swap (fun e => (edges e).src)
    (fun e => K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
      sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2)) vx
  have hYdst := hsum_ite_swap (fun e => (edges e).dst)
    (fun e => K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
      sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2))) vy
  have hYsrc := hsum_ite_swap (fun e => (edges e).src)
    (fun e => K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
      sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2)) vy
  have hLam_s := hsum_ite_swap (fun e => (edges e).op)
    (fun e => -(1 / 2 : ℝ) * (K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
      (sl2Dx edges (x t) (lam t) (bt t) e *
        (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
       sl2Dy edges (y t) (lam t) e *
        (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src)))) vl
  have hBt_s := hsum_ite_swap (fun e => (edges e).op)
    (fun e => -(K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e * sl2Dx edges (x t) (lam t) (bt t) e)) vb
  have hLam_eq :
      ∑ a : Fin M_op,
        (∑ e : Fin E, if (edges e).op = a then
          -(1 / 2 : ℝ) * (K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) else 0) * vl a =
      ∑ a : Fin M_op, η_l * (gl a) ^ 2 := by
    refine Finset.sum_congr rfl fun a _ => ?_
    have hinner :
        ∑ e : Fin E, (if (edges e).op = a then
          -(1 / 2 : ℝ) * (K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) else 0) =
        gl a := by
      unfold gl sl2GradLam
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun e _ => ?_
      by_cases h : (edges e).op = a <;> simp [h]
    rw [hinner]; simp only [vl]; ring
  have hBt_eq :
      ∑ a : Fin M_op,
        (∑ e : Fin E, if (edges e).op = a then
          -(K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e * sl2Dx edges (x t) (lam t) (bt t) e) else 0) * vb a =
      ∑ a : Fin M_op, η_b * (gb a) ^ 2 := by
    refine Finset.sum_congr rfl fun a _ => ?_
    have hinner :
        ∑ e : Fin E, (if (edges e).op = a then
          -(K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e * sl2Dx edges (x t) (lam t) (bt t) e) else 0) =
        gb a := by
      unfold gb sl2GradBt
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      by_cases h : (edges e).op = a <;> simp [h]
    rw [hinner]; simp only [vb]; ring
  have hX_tot :
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
          K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2)) else 0) * vx i) -
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
          K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2) else 0) * vx i) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) +
      (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
        (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) =
      ∑ i : Fin N, η_u * (gx i) ^ 2 := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [vx]; unfold gx sl2GradX; ring
  have hY_tot :
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
          K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2)) else 0) * vy i) -
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
          K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2) else 0) * vy i) -
      (∑ i : Fin N, (γ_y * y t i) * vy i) +
      (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
        (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i) =
      ∑ i : Fin N, η_u * (gy i) ^ 2 := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [vy]; unfold gy sl2GradY; ring
  have hW_eq :
      ∑ e : Fin E, K t e * (σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e)) =
      conformalCoolingWorkPower edges (σ t) σ_dot (x t) (y t) (lam t) (bt t) (K t) := by
    unfold conformalCoolingWorkPower
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun e _ => by ring
  have hsplit :
      ∑ e : Fin E,
        (clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
            sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e +
          K t e *
            (sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
              (sl2Dx edges (x t) (lam t) (bt t) e *
                (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
                 Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
                 (1 / 2 : ℝ) * vl (edges e).op *
                   (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                    Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
                 vb (edges e).op) +
               sl2Dy edges (y t) (lam t) e *
                (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
                 Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
                 (1 / 2 : ℝ) * vl (edges e).op *
                   (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                    Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) +
             σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e))) =
      (∑ e : Fin E, clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
          sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) +
      (∑ e : Fin E, K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst) -
      (∑ e : Fin E, K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2) * vx (edges e).src) +
      (∑ e : Fin E, K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst) -
      (∑ e : Fin E, K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2) * vy (edges e).src) +
      (∑ e : Fin E, -(1 / 2 : ℝ) * (K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          (sl2Dx edges (x t) (lam t) (bt t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
           sl2Dy edges (y t) (lam t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) * vl (edges e).op) +
      (∑ e : Fin E, -(K t e * sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e) * vb (edges e).op) +
      (∑ e : Fin E, K t e * (σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e))) := by
    simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => by ring
  have htotal :
      (((∑ e : Fin E,
        (clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e) *
            sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e +
          K t e *
            (sl2AlignFac edges (σ t) (x t) (y t) (lam t) (bt t) e *
              (sl2Dx edges (x t) (lam t) (bt t) e *
                (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
                 Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
                 (1 / 2 : ℝ) * vl (edges e).op *
                   (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                    Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
                 vb (edges e).op) +
               sl2Dy edges (y t) (lam t) e *
                (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
                 Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
                 (1 / 2 : ℝ) * vl (edges e).op *
                   (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                    Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) +
             σ_dot * confKernelSigmaDeriv (σ t) (sl2D2 edges (x t) (y t) (lam t) (bt t) e)))) -
       (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (sl2Align edges (σ t) (x t) (y t) (lam t) (bt t) e) (K t e))) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) -
      (∑ i : Fin N, (γ_y * y t i) * vy i) -
      (-(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) -
       (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (sl2InfonceWeight β (x t) (y t) i j + sl2InfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i))) =
      D_auto + conformalCoolingWorkPower edges (σ t) σ_dot (x t) (y t) (lam t) (bt t) (K t) := by
    rw [hsplit, hXdst, hXsrc, hYdst, hYsrc, hLam_s, hBt_s, hLam_eq, hBt_eq, hW_eq]
    linarith [hX_tot, hY_tot, hCLR_part]
  rw [htotal] at hF
  refine ⟨hF, ?_⟩
  apply add_nonneg
  · apply add_nonneg
    · apply add_nonneg
      · apply add_nonneg
        · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηu (sq_nonneg _)
        · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηu (sq_nonneg _)
      · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηl (sq_nonneg _)
    · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηb (sq_nonneg _)
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (clrMobility_nonneg η_K (K t e) hηK (hKpos e)) (sq_nonneg _)

/-- **THEOREM 10 — INTERVAL `[0, T]` POSITIVITY & POST-COOLING AUTONOMOUS ASCENT FOR CONFORMAL SCALE COOLING.** -/
theorem conformal_scale_cooling_interval_pos_and_post_cool_ascent {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_u η_l η_b η_max γ₁ γ_v γ_y τ β σ_cold T_cool T : ℝ)
    (hr : 0 < r) (hηu : 0 ≤ η_u) (hηl : 0 ≤ η_l) (hηb : 0 ≤ η_b) (hσc : 0 < σ_cold)
    (hT0 : 0 ≤ T_cool) (_hT1 : T_cool ≤ T)
    (η_K σ : ℝ → ℝ)
    (hη_bounds : ∀ s ∈ Set.Icc 0 T, 0 ≤ η_K s ∧ η_K s ≤ η_max)
    (hσ_pos : ∀ s ∈ Set.Icc 0 T, 0 < σ s)
    (hσ_const : ∀ s ∈ Set.Icc T_cool T, σ s = σ_cold)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ)
    (h0 : ∀ e, 0 < K 0 e)
    (hx : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => x s' i) (η_u * sl2GradX edges (σ s) γ₁ γ_v τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hy : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => y s' i) (η_u * sl2GradY edges (σ s) γ_y τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hlam : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => lam s' a) (η_l * sl2GradLam edges (σ s) (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hbt : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => bt s' a) (η_b * sl2GradBt edges (σ s) (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hK : ∀ s ∈ Set.Icc 0 T, ∀ e,
      HasDerivAt (fun s' => K s' e)
        (clrDrift (η_K s) r (sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e) (K s e)) s) :
    (∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e) ∧
    MonotoneOn (fun s => sl2FreeCapital edges r σ_cold γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s))
      (Set.Icc T_cool T) := by
  have h12r : 0 ≤ 1 + 2 / r := by positivity
  have hpos_full : ∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e := by
    intro t ht e
    have hlin : ∀ s ∈ Set.Icc 0 T, 0 < K s e →
        -(η_max * (1 + 2 / r)) * K s e ≤
          clrDrift (η_K s) r (sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e) (K s e) := by
      intro s hs hks
      have hb := hη_bounds s hs
      have h1 := clrDrift_ge_neg_mul (η_K s) r (sl2Align edges (σ s) (x s) (y s) (lam s) (bt s) e) (K s e)
        hb.1 (abs_sl2Align_le_one edges (hσ_pos s hs) (x s) (y s) (lam s) (bt s) e) hks
      have h2 : η_K s * (1 + 2 / r) ≤ η_max * (1 + 2 / r) :=
        mul_le_mul_of_nonneg_right hb.2 h12r
      nlinarith
    have hpos : ∀ s ∈ Set.Icc 0 T, 0 < K s e := fun s hs =>
      lt_of_lt_of_le (mul_pos (h0 e) (Real.exp_pos _))
        (pos_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
          (fun u hu => hK u hu e) hlin (h0 e) s hs)
    exact ⟨hpos t ht, lower_bound_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
      (fun u hu => hK u hu e) hpos hlin t ht⟩
  refine ⟨hpos_full, ?_⟩
  have hsub : Set.Icc T_cool T ⊆ Set.Icc 0 T := fun s hs => ⟨le_trans hT0 hs.1, hs.2⟩
  have hasc : ∀ t ∈ Set.Icc T_cool T,
      ∃ d, HasDerivAt (fun s => sl2FreeCapital edges r σ_cold γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s)) d t ∧ 0 ≤ d := by
    intro t ht
    have h0 := conformal_scale_cooling_first_law_pointwise edges r η_u η_l η_b (η_K t) γ₁ γ_v γ_y τ β
      hr hηu hηl hηb (hη_bounds t (hsub ht)).1 (fun _ => σ_cold) 0 x y lam bt K t
      hσc (hasDerivAt_const t σ_cold) (fun e => (hpos_full t (hsub ht) e).1)
      (by simpa [hσ_const t ht] using hx t (hsub ht))
      (by simpa [hσ_const t ht] using hy t (hsub ht))
      (by simpa [hσ_const t ht] using hlam t (hsub ht))
      (by simpa [hσ_const t ht] using hbt t (hsub ht))
      (by simpa [hσ_const t ht] using hK t (hsub ht))
    have hW0 : conformalCoolingWorkPower edges σ_cold 0 (x t) (y t) (lam t) (bt t) (K t) = 0 := by
      unfold conformalCoolingWorkPower; simp
    refine ⟨_, ?_, h0.2⟩
    simpa [hW0] using h0.1
  refine monotoneOn_of_deriv_nonneg (convex_Icc T_cool T) ?_ ?_ ?_
  · intro z hz
    obtain ⟨_, hd, _⟩ := hasc z hz
    exact hd.continuousAt.continuousWithinAt
  · rw [interior_Icc]
    intro z hz
    obtain ⟨_, hd, _⟩ := hasc z (Set.Ioo_subset_Icc_self hz)
    exact hd.differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro z hz
    obtain ⟨d, hd, hdnn⟩ := hasc z (Set.Ioo_subset_Icc_self hz)
    rw [hd.deriv]; exact hdnn

/-! ## Section 3: Parity-Lifted Connected Embedding (`O(4) ↪ SO(5)`) & Product-Bundle Fiber Spawning -/

/-- Explicit 4D real orthogonal matrix for `x ↦ 2x (mod 5)` on the faithful 4D real `ℤ/5ℤ`
representation `(cos 2πx/5, sin 2πx/5, cos 4πx/5, sin 4πx/5)` (`M2_Z5` swaps the two planes and
conjugates the second: `cos 8πx/5 = cos 2πx/5`, `sin 8πx/5 = -sin 2πx/5`). -/
def M2_Z5 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![0, 0, 1, 0;
     0, 0, 0, 1;
     1, 0, 0, 0;
     0, -1, 0, 0]

/-- **THEOREM 11 — EXACT NEGATIVE DETERMINANT OF `M_7 ≡ M_2 (mod 5)` ON THE 4D `ℤ/5ℤ` FIBER.**
`M2_Z5` is orthogonal (`M2_Z5ᵀ * M2_Z5 = 1`) and has `det M2_Z5 = -1`, placing it in `O⁻(4)`. -/
theorem z5_doubling_matrix_orth_and_det_neg_one :
    M2_Z5ᵀ * M2_Z5 = 1 ∧ Matrix.det M2_Z5 = -1 := by
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [M2_Z5, Matrix.mul_apply, Fin.sum_univ_four]
  · rw [Matrix.det_succ_row_zero]
    simp [M2_Z5, Fin.sum_univ_four, Fin.succAbove, Matrix.det_fin_three]

/-- Block-diagonal matrix embedding `A ⊕ B` on `Fin (m + n)`. -/
def blockDiagFin {m n : ℕ} (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ) :
    Matrix (Fin (m + n)) (Fin (m + n)) ℝ :=
  Matrix.reindex (finSumFinEquiv) (finSumFinEquiv) (Matrix.fromBlocks A 0 0 B)

private lemma blockDiagFin_orth {m n : ℕ} (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) :
    (blockDiagFin A B)ᵀ * blockDiagFin A B = 1 := by
  unfold blockDiagFin
  rw [Matrix.transpose_reindex]
  have hmul :
      Matrix.reindex finSumFinEquiv finSumFinEquiv (Matrix.fromBlocks A 0 0 B)ᵀ *
      Matrix.reindex finSumFinEquiv finSumFinEquiv (Matrix.fromBlocks A 0 0 B) =
      Matrix.reindex finSumFinEquiv finSumFinEquiv ((Matrix.fromBlocks A 0 0 B)ᵀ * Matrix.fromBlocks A 0 0 B) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.reindex_apply, Matrix.submatrix_apply]
    exact Equiv.sum_comp finSumFinEquiv.symm
      (fun k : Fin m ⊕ Fin n =>
        (Matrix.fromBlocks A 0 0 B)ᵀ (finSumFinEquiv.symm i) k *
        Matrix.fromBlocks A 0 0 B k (finSumFinEquiv.symm j))
  rw [hmul]
  have hfb : (Matrix.fromBlocks A 0 0 B)ᵀ * Matrix.fromBlocks A 0 0 B = 1 := by
    rw [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply]
    simp [hA, hB, Matrix.fromBlocks_one]
  rw [hfb]
  simp

private lemma blockDiagFin_det {m n : ℕ} (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ) :
    Matrix.det (blockDiagFin A B) = Matrix.det A * Matrix.det B := by
  unfold blockDiagFin
  rw [Matrix.det_reindex_self, Matrix.det_fromBlocks_zero₂₁]

/-- **THEOREM 12 — TOPOLOGICAL OBSTRUCTION OF BLOCK-PRESERVING `D = 4 → 8` SPAWNING IN `SO(8)`.**
Whenever the inherited 4D `ℤ/6ℤ` quotient operator `R_old` lies in `SO(4)` (`det = +1`, as for
`M_7 ≡ I_4 mod 6` on `Z_3 ⊕ Z_6_prim`) and the new 4D `ℤ/5ℤ` fiber operator `U_new` has
`det = -1` (as proved for `M2_Z5`), the block-diagonal `8×8` lift `R_old ⊕ U_new` has determinant
`-1 ≠ +1`, so it cannot belong to `SO(4) × SO(4) ⊂ SO(8)`. -/
theorem block_direct_sum_det_obstruction_d8
    (R_old U_new : Matrix (Fin 4) (Fin 4) ℝ)
    (hOld : Matrix.det R_old = 1) (hNew : Matrix.det U_new = -1) :
    Matrix.det (blockDiagFin R_old U_new) = -1 ∧ Matrix.det (blockDiagFin R_old U_new) ≠ 1 := by
  rw [blockDiagFin_det, hOld, hNew]
  norm_num

/-- Canonical parity lift `O(4) ↪ SO(5)` sending `U ↦ blockDiag(U, det U)`. -/
def parityLiftSO5 (U : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 5) (Fin 5) ℝ :=
  blockDiagFin U (Matrix.of fun (_ _ : Fin 1) => Matrix.det U)

/-- **THEOREM 13 — UNIVERSAL PARITY-LIFTED EMBEDDING `O(4) ↪ SO(5)` AND `SO(4) × O(4) ↪ SO(9)`.**
Every orthogonal `U ∈ O(4)` (both `det U = +1` AND `det U = -1`, including `M2_Z5`) embeds via
`parityLiftSO5 U` into `SO(5)` with exact orthogonality and `det = +1`. Consequently, spawning
`5 = (p - 1) + 1` dimensions (`D = 4 → 9`) embeds both parity components of `O(4)` inside the
single connected group `SO(4) × SO(5) ⊂ SO(9)` while preserving `R_old ∈ SO(4)` intact. -/
theorem o4_parity_lift_embeds_in_so5 (U : Matrix (Fin 4) (Fin 4) ℝ) (hU : Uᵀ * U = 1) :
    (parityLiftSO5 U)ᵀ * parityLiftSO5 U = 1 ∧ Matrix.det (parityLiftSO5 U) = 1 := by
  have hdet_sq : (Matrix.det U) ^ 2 = 1 := by
    have h1 : Matrix.det (Uᵀ * U) = 1 := by rw [hU, Matrix.det_one]
    rw [Matrix.det_mul, Matrix.det_transpose] at h1
    nlinarith
  have h1_orth : (Matrix.of fun (_ _ : Fin 1) => Matrix.det U)ᵀ *
      (Matrix.of fun (_ _ : Fin 1) => Matrix.det U) = 1 := by
    ext i j
    fin_cases i; fin_cases j
    simp [Matrix.mul_apply]
    nlinarith
  have h1_det : Matrix.det (Matrix.of fun (_ _ : Fin 1) => Matrix.det U) = Matrix.det U := by
    simp
  refine ⟨blockDiagFin_orth U _ hU h1_orth, ?_⟩
  unfold parityLiftSO5
  rw [blockDiagFin_det, h1_det]
  nlinarith

theorem so4_times_o4_embeds_in_so9
    (R_old U_new : Matrix (Fin 4) (Fin 4) ℝ)
    (hOld_orth : R_oldᵀ * R_old = 1) (hOld_det : Matrix.det R_old = 1)
    (hNew_orth : U_newᵀ * U_new = 1) :
    let R9 := blockDiagFin R_old (parityLiftSO5 U_new)
    R9ᵀ * R9 = 1 ∧ Matrix.det R9 = 1 := by
  have h5 := o4_parity_lift_embeds_in_so5 U_new hNew_orth
  refine ⟨blockDiagFin_orth R_old (parityLiftSO5 U_new) hOld_orth h5.1, ?_⟩
  rw [blockDiagFin_det, hOld_det, h5.2]
  ring

/-- Old-subspace squared norm `‖P_old q‖² = ∑_{d < D_old} q_d²` inside `ℝ^{D_old + D_new}`. -/
def oldNormSq {D_old D_new : ℕ} (q : Fin (D_old + D_new) → ℝ) : ℝ :=
  ∑ d : Fin D_old, (q (Fin.castAdd D_new d)) ^ 2

/-- New-subspace squared norm `‖P_new q‖² = ∑_{d < D_new} q_{D_old + d}²` inside `ℝ^{D_old + D_new}`. -/
def newNormSq {D_old D_new : ℕ} (q : Fin (D_old + D_new) → ℝ) : ℝ :=
  ∑ d : Fin D_new, (q (Fin.natAdd D_old d)) ^ 2

private lemma normSq_split {D_old D_new : ℕ} (q : Fin (D_old + D_new) → ℝ) :
    normSq q = oldNormSq q + newNormSq q := by
  unfold normSq dot oldNormSq newNormSq
  rw [Fin.sum_univ_add]
  congr 1 <;> refine Finset.sum_congr rfl fun d _ => by ring

/-- Exact tangent projection onto the product sphere `S^{D_old-1}(r_old) × S^{D_new-1}(r_new)`
with positive-definite subspace mobilities `(μ_old, μ_new)`. -/
def productTangProj {D_old D_new : ℕ} (μ_old μ_new : ℝ)
    (q g : Fin (D_old + D_new) → ℝ) : Fin (D_old + D_new) → ℝ :=
  Fin.addCases
    (fun d => μ_old * (g (Fin.castAdd D_new d) -
      ((∑ k : Fin D_old, q (Fin.castAdd D_new k) * g (Fin.castAdd D_new k)) / oldNormSq q) *
        q (Fin.castAdd D_new d)))
    (fun d => μ_new * (g (Fin.natAdd D_old d) -
      ((∑ k : Fin D_new, q (Fin.natAdd D_old k) * g (Fin.natAdd D_old k)) / newNormSq q) *
        q (Fin.natAdd D_old d)))

/-- Block-diagonal projection of an ambient skew-symmetric matrix onto `so(D_old) ⊕ so(D_new)`
with positive-definite subspace mobilities `(μ_old, μ_new)`. -/
def blockGaugeVelocity {D_old D_new : ℕ} (μ_old μ_new : ℝ)
    (Ω : Matrix (Fin (D_old + D_new)) (Fin (D_old + D_new)) ℝ) :
    Matrix (Fin (D_old + D_new)) (Fin (D_old + D_new)) ℝ :=
  Matrix.of fun i j =>
    if i.val < D_old ∧ j.val < D_old then μ_old * Ω i j
    else if D_old ≤ i.val ∧ D_old ≤ j.val then μ_new * Ω i j
    else 0

/-- **THEOREM 14 — EXACT FIBER NORM CONSERVATION ON THE PRODUCT BUNDLE (ZERO NORM DRAIN).**
Along any smooth curve `q(t) ∈ ℝ^{D_old + D_new}` following `productTangProj` with positive fiber
norms `oldNormSq(q(t)) > 0` and `newNormSq(q(t)) > 0`, the time derivatives of BOTH `oldNormSq(q(t))`
and `newNormSq(q(t))` vanish identically. Thus the already-settled `ℤ/6ℤ` subspace cannot drain
sphere norm out of the newly spawned prime fiber during nucleation. -/
theorem product_sphere_norm_invariance {D_old D_new : ℕ}
    (μ_old μ_new : ℝ) (q : ℝ → Fin (D_old + D_new) → ℝ) (g : Fin (D_old + D_new) → ℝ) (t : ℝ)
    (ho : 0 < oldNormSq (q t)) (hn : 0 < newNormSq (q t))
    (hq : ∀ d, HasDerivAt (fun s => q s d) (productTangProj μ_old μ_new (q t) g d) t) :
    HasDerivAt (fun s => oldNormSq (q s)) 0 t ∧ HasDerivAt (fun s => newNormSq (q s)) 0 t := by
  constructor
  · have hd : HasDerivAt (fun s => oldNormSq (q s))
        (∑ d : Fin D_old, 2 * q t (Fin.castAdd D_new d) * productTangProj μ_old μ_new (q t) g (Fin.castAdd D_new d)) t :=
      HasDerivAt.fun_sum fun d _ => by
        convert (hq (Fin.castAdd D_new d)).pow 2 using 1
        ring
    convert hd using 1
    have hzero :
        ∑ d : Fin D_old, 2 * q t (Fin.castAdd D_new d) * productTangProj μ_old μ_new (q t) g (Fin.castAdd D_new d) = 0 := by
      simp only [productTangProj, Fin.addCases_left]
      set S := ∑ k : Fin D_old, q t (Fin.castAdd D_new k) * g (Fin.castAdd D_new k)
      set N0 := oldNormSq (q t)
      have hN0 : N0 ≠ 0 := ne_of_gt ho
      have hrew :
          ∑ d : Fin D_old, 2 * q t (Fin.castAdd D_new d) *
            (μ_old * (g (Fin.castAdd D_new d) - S / N0 * q t (Fin.castAdd D_new d))) =
          2 * μ_old * (S - (S / N0) * N0) := by
        have ha :
            ∑ d : Fin D_old, 2 * q t (Fin.castAdd D_new d) *
              (μ_old * (g (Fin.castAdd D_new d) - S / N0 * q t (Fin.castAdd D_new d))) =
            2 * μ_old * (∑ d : Fin D_old, q t (Fin.castAdd D_new d) * g (Fin.castAdd D_new d)) -
            2 * μ_old * (S / N0) * (∑ d : Fin D_old, (q t (Fin.castAdd D_new d)) ^ 2) := by
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun d _ => by ring
        rw [ha]; simp only [S, N0, oldNormSq]; ring
      rw [hrew, div_mul_cancel₀ S hN0]; ring
    exact hzero.symm
  · have hd : HasDerivAt (fun s => newNormSq (q s))
        (∑ d : Fin D_new, 2 * q t (Fin.natAdd D_old d) * productTangProj μ_old μ_new (q t) g (Fin.natAdd D_old d)) t :=
      HasDerivAt.fun_sum fun d _ => by
        convert (hq (Fin.natAdd D_old d)).pow 2 using 1
        ring
    convert hd using 1
    have hzero :
        ∑ d : Fin D_new, 2 * q t (Fin.natAdd D_old d) * productTangProj μ_old μ_new (q t) g (Fin.natAdd D_old d) = 0 := by
      simp only [productTangProj, Fin.addCases_right]
      set S := ∑ k : Fin D_new, q t (Fin.natAdd D_old k) * g (Fin.natAdd D_old k)
      set N1 := newNormSq (q t)
      have hN1 : N1 ≠ 0 := ne_of_gt hn
      have hrew :
          ∑ d : Fin D_new, 2 * q t (Fin.natAdd D_old d) *
            (μ_new * (g (Fin.natAdd D_old d) - S / N1 * q t (Fin.natAdd D_old d))) =
          2 * μ_new * (S - (S / N1) * N1) := by
        have ha :
            ∑ d : Fin D_new, 2 * q t (Fin.natAdd D_old d) *
              (μ_new * (g (Fin.natAdd D_old d) - S / N1 * q t (Fin.natAdd D_old d))) =
            2 * μ_new * (∑ d : Fin D_new, q t (Fin.natAdd D_old d) * g (Fin.natAdd D_old d)) -
            2 * μ_new * (S / N1) * (∑ d : Fin D_new, (q t (Fin.natAdd D_old d)) ^ 2) := by
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun d _ => by ring
        rw [ha]; simp only [S, N1, newNormSq]; ring
      rw [hrew, div_mul_cancel₀ S hN1]; ring
    exact hzero.symm

/-- **THEOREM 15 — NONNEGATIVE DIRECTIONAL ASCENT OF PRODUCT-BUNDLE SITE & BLOCK-GAUGE VELOCITIES.**
For positive subspace mobilities `μ_old, μ_new ≥ 0` and positive fiber norms:
(a) `⟨g, productTangProj μ_old μ_new q g⟩ ≥ 0` (exact sum of weighted squared fiber tangent norms);
(b) `Tr(((η_R • blockGaugeVelocity μ_old μ_new Ω) * R)ᵀ * M) ≥ 0` for `Ω = gaugeSkew M R` and
`η_R ≥ 0` (exact sum of weighted squared old/new block Frobenius norms).
This establishes nonnegativity of the projected site and block-gauge dissipation terms separately;
the combined full-system work balance and handoff continuity are audited numerically in Gate 1. -/
theorem product_bundle_site_and_gauge_dissipation_nonneg {D_old D_new : ℕ}
    (μ_old μ_new η_R : ℝ) (hmo : 0 ≤ μ_old) (hmn : 0 ≤ μ_new) (hηR : 0 ≤ η_R)
    (q g : Fin (D_old + D_new) → ℝ)
    (ho : 0 < oldNormSq q) (hn : 0 < newNormSq q)
    (M R : Matrix (Fin (D_old + D_new)) (Fin (D_old + D_new)) ℝ) :
    0 ≤ dot g (productTangProj μ_old μ_new q g) ∧
    0 ≤ ∑ i : Fin (D_old + D_new), ∑ j : Fin (D_old + D_new),
      (((η_R • blockGaugeVelocity μ_old μ_new (gaugeSkew M R)) * R) i j) * M i j := by
  constructor
  · unfold dot
    rw [Fin.sum_univ_add]
    simp only [productTangProj, Fin.addCases_left, Fin.addCases_right]
    apply add_nonneg
    · set S := ∑ k : Fin D_old, q (Fin.castAdd D_new k) * g (Fin.castAdd D_new k)
      set N0 := oldNormSq q
      have hN0 : N0 ≠ 0 := ne_of_gt ho
      have heq :
          ∑ d : Fin D_old, g (Fin.castAdd D_new d) *
            (μ_old * (g (Fin.castAdd D_new d) - S / N0 * q (Fin.castAdd D_new d))) =
          μ_old * ∑ d : Fin D_old,
            (g (Fin.castAdd D_new d) - (S / N0) * q (Fin.castAdd D_new d)) ^ 2 := by
        have hexp :
            ∑ d : Fin D_old, (g (Fin.castAdd D_new d) - (S / N0) * q (Fin.castAdd D_new d)) ^ 2 =
            (∑ d : Fin D_old, (g (Fin.castAdd D_new d)) ^ 2) -
            2 * (S / N0) * S + (S / N0) ^ 2 * N0 := by
          have h1 :
              ∑ d : Fin D_old, (g (Fin.castAdd D_new d) - (S / N0) * q (Fin.castAdd D_new d)) ^ 2 =
              (∑ d : Fin D_old, (g (Fin.castAdd D_new d)) ^ 2) -
              (∑ d : Fin D_old, 2 * (S / N0) * (q (Fin.castAdd D_new d) * g (Fin.castAdd D_new d))) +
              (∑ d : Fin D_old, (S / N0) ^ 2 * (q (Fin.castAdd D_new d)) ^ 2) := by
            simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
          rw [h1, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
        have hlhs :
            ∑ d : Fin D_old, g (Fin.castAdd D_new d) *
              (μ_old * (g (Fin.castAdd D_new d) - S / N0 * q (Fin.castAdd D_new d))) =
            μ_old * ((∑ d : Fin D_old, (g (Fin.castAdd D_new d)) ^ 2) - (S / N0) * S) := by
          have h2 :
              ∑ d : Fin D_old, g (Fin.castAdd D_new d) *
                (μ_old * (g (Fin.castAdd D_new d) - S / N0 * q (Fin.castAdd D_new d))) =
              μ_old * (∑ d : Fin D_old, (g (Fin.castAdd D_new d)) ^ 2) -
              μ_old * (S / N0) * (∑ d : Fin D_old, q (Fin.castAdd D_new d) * g (Fin.castAdd D_new d)) := by
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
          rw [h2]; simp only [S]; ring
        rw [hlhs, hexp]
        have hsq : (S / N0) ^ 2 * N0 = (S / N0) * S := by field_simp [hN0]
        rw [hsq]; ring
      rw [heq]
      exact mul_nonneg hmo (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    · set S := ∑ k : Fin D_new, q (Fin.natAdd D_old k) * g (Fin.natAdd D_old k)
      set N1 := newNormSq q
      have hN1 : N1 ≠ 0 := ne_of_gt hn
      have heq :
          ∑ d : Fin D_new, g (Fin.natAdd D_old d) *
            (μ_new * (g (Fin.natAdd D_old d) - S / N1 * q (Fin.natAdd D_old d))) =
          μ_new * ∑ d : Fin D_new,
            (g (Fin.natAdd D_old d) - (S / N1) * q (Fin.natAdd D_old d)) ^ 2 := by
        have hexp :
            ∑ d : Fin D_new, (g (Fin.natAdd D_old d) - (S / N1) * q (Fin.natAdd D_old d)) ^ 2 =
            (∑ d : Fin D_new, (g (Fin.natAdd D_old d)) ^ 2) -
            2 * (S / N1) * S + (S / N1) ^ 2 * N1 := by
          have h1 :
              ∑ d : Fin D_new, (g (Fin.natAdd D_old d) - (S / N1) * q (Fin.natAdd D_old d)) ^ 2 =
              (∑ d : Fin D_new, (g (Fin.natAdd D_old d)) ^ 2) -
              (∑ d : Fin D_new, 2 * (S / N1) * (q (Fin.natAdd D_old d) * g (Fin.natAdd D_old d))) +
              (∑ d : Fin D_new, (S / N1) ^ 2 * (q (Fin.natAdd D_old d)) ^ 2) := by
            simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
          rw [h1, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
        have hlhs :
            ∑ d : Fin D_new, g (Fin.natAdd D_old d) *
              (μ_new * (g (Fin.natAdd D_old d) - S / N1 * q (Fin.natAdd D_old d))) =
            μ_new * ((∑ d : Fin D_new, (g (Fin.natAdd D_old d)) ^ 2) - (S / N1) * S) := by
          have h2 :
              ∑ d : Fin D_new, g (Fin.natAdd D_old d) *
                (μ_new * (g (Fin.natAdd D_old d) - S / N1 * q (Fin.natAdd D_old d))) =
              μ_new * (∑ d : Fin D_new, (g (Fin.natAdd D_old d)) ^ 2) -
              μ_new * (S / N1) * (∑ d : Fin D_new, q (Fin.natAdd D_old d) * g (Fin.natAdd D_old d)) := by
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
          rw [h2]; simp only [S]; ring
        rw [hlhs, hexp]
        have hsq : (S / N1) ^ 2 * N1 = (S / N1) * S := by field_simp [hN1]
        rw [hsq]; ring
      rw [heq]
      exact mul_nonneg hmn (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  · -- Gauge trace identity: ∑_{i,j} ((η_R B R) i j) M i j = η_R ∑_{i,k} B i k (M Rᵀ) i k = η_R ∑_{i,k} B i k Ω i k
    let Ω := gaugeSkew M R
    let B := blockGaugeVelocity μ_old μ_new Ω
    have hΩ_skew : ∀ i k, Ω k i = -Ω i k := by
      intro i k
      simp only [Ω, gaugeSkew, Matrix.smul_apply, Matrix.sub_apply, Matrix.mul_apply,
        Matrix.transpose_apply, smul_eq_mul]
      have hcomm :
          ∑ l, M k l * R i l - ∑ l, R k l * M i l = -(∑ l, M i l * R k l - ∑ l, R i l * M k l) := by
        have h1 : ∑ l, M k l * R i l = ∑ l, R i l * M k l := Finset.sum_congr rfl fun l _ => by ring
        have h2 : ∑ l, R k l * M i l = ∑ l, M i l * R k l := Finset.sum_congr rfl fun l _ => by ring
        linarith
      rw [hcomm]; ring
    have hB_skew : ∀ i k, B k i = -B i k := by
      intro i k
      simp only [B, blockGaugeVelocity, Matrix.of_apply]
      by_cases h1 : i.val < D_old ∧ k.val < D_old
      · simp [h1]
        rw [hΩ_skew i k]; ring
      · by_cases h2 : D_old ≤ i.val ∧ D_old ≤ k.val
        · have h1' : ¬(k.val < D_old ∧ i.val < D_old) := fun hc => not_lt.mpr h2.1 hc.2
          simp [h1, h1', h2]
          rw [hΩ_skew i k]; ring
        · have h1' : ¬(k.val < D_old ∧ i.val < D_old) := fun hc => h1 ⟨hc.2, hc.1⟩
          have h2' : ¬(D_old ≤ k.val ∧ D_old ≤ i.val) := fun hc => h2 ⟨hc.2, hc.1⟩
          simp [h1, h1', h2, h2']
    have htr :
        ∑ i : Fin (D_old + D_new), ∑ j : Fin (D_old + D_new),
          (((η_R • B) * R) i j) * M i j =
        η_R * ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * Ω i k := by
      have h1 :
          ∑ i : Fin (D_old + D_new), ∑ j : Fin (D_old + D_new), (((η_R • B) * R) i j) * M i j =
          η_R * ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.transpose_apply, smul_eq_mul,
          Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring
      rw [h1]
      congr 1
      have h2 :
          ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k =
          ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (-(R * Mᵀ) i k) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
        have hrm : (M * Rᵀ) k i = (R * Mᵀ) i k := by
          simp only [Matrix.mul_apply, Matrix.transpose_apply]
          exact Finset.sum_congr rfl fun l _ => by ring
        rw [hB_skew i k, hrm]; ring
      have havg :
          ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k =
          ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new),
            B i k * (((1 : ℝ) / 2) * ((M * Rᵀ) i k - (R * Mᵀ) i k)) := by
        have hsum :
            2 * ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k =
            (∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k) +
            (∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (-(R * Mᵀ) i k)) := by
          linarith
        have hrhs :
            (∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (M * Rᵀ) i k) +
            (∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new), B i k * (-(R * Mᵀ) i k)) =
            2 * ∑ i : Fin (D_old + D_new), ∑ k : Fin (D_old + D_new),
              B i k * (((1 : ℝ) / 2) * ((M * Rᵀ) i k - (R * Mᵀ) i k)) := by
          rw [Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun k _ => by ring
        linarith
      rw [havg]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
      simp only [Ω, gaugeSkew, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul]
    rw [htr]
    apply mul_nonneg hηR
    refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ => ?_
    simp only [B, blockGaugeVelocity, Matrix.of_apply]
    split_ifs
    · have : μ_old * Ω i k * Ω i k = μ_old * (Ω i k) ^ 2 := by ring
      rw [this]; exact mul_nonneg hmo (sq_nonneg _)
    · have : μ_new * Ω i k * Ω i k = μ_new * (Ω i k) ^ 2 := by ring
      rw [this]; exact mul_nonneg hmn (sq_nonneg _)
    · simp

/-- **THEOREM 16 — UNIT-SPHERE EMBEDDING IDENTITY AT PRODUCT-BUNDLE RELEASE.**
Every vector `q ∈ ℝ^{D_old + D_new}` on the product sphere
`S^{D_old-1}(1/√2) × S^{D_new-1}(1/√2)` (`oldNormSq q = 1/2` and `newNormSq q = 1/2`) automatically
satisfies `normSq q = 1`, requiring zero radial renormalization when released onto `S^{D-1}`.
(Numerical capital continuity across `T_rel` is audited separately in Gate 1.) -/
theorem product_bundle_zero_work_handoff_unit_sphere {D_old D_new : ℕ}
    (q : Fin (D_old + D_new) → ℝ)
    (ho : oldNormSq q = 1 / 2) (hn : newNormSq q = 1 / 2) :
    normSq q = 1 := by
  rw [normSq_split, ho, hn]; norm_num

end

end Platonic.PrimeTowerAnneal
