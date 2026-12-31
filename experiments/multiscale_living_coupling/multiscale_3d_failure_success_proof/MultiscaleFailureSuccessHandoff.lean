import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

namespace Platonic.MultiscaleFailureSuccessHandoff

open Foundation.Bessel
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open scoped BigOperators

noncomputable section

-- ============================================================================
-- Helper definitions for Verlet dynamics, adaptation rules, and light cones
-- ============================================================================

/-- One symplectic kick-drift-kick Velocity-Verlet step of size `h` for a harmonic mode
of frequency `ω`: `v_half = v - (h/2) ω² q`, `q' = q + h v_half`, `v' = v_half - (h/2) ω² q'`. -/
def verletStep (h ω : ℝ) (s : ℝ × ℝ) : ℝ × ℝ :=
  let vHalf := s.2 - (h * ω ^ 2 / 2) * s.1
  let qNext := s.1 + h * vHalf
  let vNext := vHalf - (h * ω ^ 2 / 2) * qNext
  (qNext, vNext)

/-- True continuous harmonic Hamiltonian `H(q, v) = (v² + ω² q²) / 2`. -/
def trueEnergy (ω : ℝ) (s : ℝ × ℝ) : ℝ :=
  (s.2 ^ 2 + ω ^ 2 * s.1 ^ 2) / 2

/-- Exact discrete modified (shadow) Hamiltonian conserved identically by Velocity-Verlet:
`H_tilde(q, v) = (v² + ω² (1 - h² ω² / 4) q²) / 2`. -/
def shadowEnergy (h ω : ℝ) (s : ℝ × ℝ) : ℝ :=
  (s.2 ^ 2 + ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) * s.1 ^ 2) / 2

/-- Adaptive octree split predicate for an `L1` coarse block (`level = 1`). -/
def canSplitL1 (level : β → ℕ) (grad bruise : β → ℝ) (gSplit bSplit : ℝ) (b : β) : Prop :=
  level b = 1 ∧ (gSplit ≤ grad b ∨ bSplit ≤ bruise b)

/-- Adaptive octree merge predicate for an unpinned `L0` fine block (`level = 0`). -/
def canMergeL0 (level : β → ℕ) (pinned : β → Prop) (grad bruise : β → ℝ)
    (gMerge bMerge : ℝ) (b : β) : Prop :=
  level b = 0 ∧ ¬ pinned b ∧ grad b ≤ gMerge ∧ bruise b ≤ bMerge

/-- Inductive graph neighborhood ball of radius `d` around center `x₀` for a symmetric
adjacency relation `nbr`. -/
def graphBall {P : Type*} (nbr : P → P → Prop) : ℕ → P → P → Prop
  | 0, x0, y => y = x0
  | d + 1, x0, y => graphBall nbr d x0 y ∨ ∃ z, graphBall nbr d x0 z ∧ nbr z y

/-- Symmetric nearest-neighbor adjacency on the periodic ring `ZMod L`. -/
def ringNbr {L : ℕ} (x y : ZMod L) : Prop :=
  y = x + 1 ∨ y = x - 1

/-- Parametric `D`-layer return pure-gauge potential `χ_D` on a periodic ring `ZMod L`:
`χ_D(x) = δ₀` on `1 ≤ x.val ≤ D`, and `0` elsewhere. -/
def returnPotential {L : ℕ} [NeZero L] (D : ℕ) (δ₀ : ℝ) (x : ZMod L) : ℝ :=
  if 1 ≤ x.val ∧ x.val ≤ D then δ₀ else 0

/-- Exact discrete exterior derivative `dχ` on `ZMod L`. -/
def ringPureGauge {L : ℕ} [NeZero L] (χ : ZMod L → ℝ) (x : ZMod L) : ℝ :=
  χ (x + 1) - χ x

/-- Flat non-trivial `H¹` cohomology Wilson sheet on `ZMod L`: `A(0) = δ₀` and `0` elsewhere. -/
def ringFlatWilson {L : ℕ} [NeZero L] (δ₀ : ℝ) (x : ZMod L) : ℝ :=
  if x = 0 then δ₀ else 0

/-- Exact active DOF fraction on a 3D octree of `N_B` coarse blocks of width `b`
when `m` blocks are refined to fine resolution (`b³` fine sites each) and `N_B - m` stay coarse. -/
def activeDofFrac (N_B m : ℕ) (b : ℕ) : ℝ :=
  ((m : ℝ) * (b : ℝ) ^ 3 + ((N_B : ℝ) - (m : ℝ))) / ((N_B : ℝ) * (b : ℝ) ^ 3)

private lemma R_U1_pos_of_pos {K : ℝ} (hK : 0 < K) : 0 < R_U1 K := by
  rw [R_U1_eq_R0]
  exact R0_pos_of_pos K hK

private lemma R_U1_lt_half_of_pos {K : ℝ} (hK : 0 < K) : R_U1 K < K / 2 := by
  rw [R_U1_eq_R0]
  exact R0_lt_half hK

private lemma I0_zero : I0 0 = 1 := by
  unfold I0
  simp [Real.pi_ne_zero]

private lemma shadowEnergy_step (h ω : ℝ) (s : ℝ × ℝ) :
    shadowEnergy h ω (verletStep h ω s) = shadowEnergy h ω s := by
  unfold shadowEnergy verletStep
  dsimp only
  ring

private lemma shadowEnergy_iterate (h ω : ℝ) (s : ℝ × ℝ) (n : ℕ) :
    shadowEnergy h ω ((verletStep h ω)^[n] s) = shadowEnergy h ω s := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', shadowEnergy_step, ih]

private lemma trueEnergy_sub_shadowEnergy (h ω : ℝ) (s : ℝ × ℝ) :
    trueEnergy ω s - shadowEnergy h ω s = (h ^ 2 * ω ^ 4 / 8) * s.1 ^ 2 := by
  unfold trueEnergy shadowEnergy
  ring

private lemma log_I0_le_sq_div_four {K : ℝ} (hK : 0 ≤ K) :
    Real.log (I0 K) ≤ K ^ 2 / 4 := by
  rcases eq_or_lt_of_le hK with rfl | hKpos
  · simp [I0_zero]
  · let g : ℝ → ℝ := fun x => x ^ 2 / 4 - Real.log (I0 x)
    have hderiv : ∀ x : ℝ, HasDerivAt g (x / 2 - R0 x) x := fun x => by
      have h1 : HasDerivAt (fun u : ℝ => u ^ 2 / 4) (x / 2) x := by
        have hp : HasDerivAt (fun u : ℝ => u ^ 2) (2 * x ^ (2 - 1)) x := hasDerivAt_pow 2 x
        convert hp.div_const 4 using 1
        ring
      exact h1.sub (hasDerivAt_log_I0 x)
    have hcont : ContinuousOn g (Set.Icc 0 K) :=
      (fun x _ => (hderiv x).continuousAt.continuousWithinAt)
    have hdiff : DifferentiableOn ℝ g (interior (Set.Icc 0 K)) :=
      fun x _ => (hderiv x).differentiableAt.differentiableWithinAt
    have hmono : MonotoneOn g (Set.Icc 0 K) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 K) hcont hdiff ?_
      intro x hx
      rw [interior_Icc] at hx
      rw [(hderiv x).deriv]
      have hlt : R0 x < x / 2 := R0_lt_half hx.1
      linarith
    have h0le : g 0 ≤ g K :=
      hmono (Set.left_mem_Icc.mpr hK) (Set.right_mem_Icc.mpr hK) hK
    have hg0 : g 0 = 0 := by simp [g, I0_zero]
    dsimp only [g] at h0le hg0
    linarith

private lemma log_I0_lt_sq_div_four_of_pos {K : ℝ} (hK : 0 < K) :
    Real.log (I0 K) < K ^ 2 / 4 := by
  let g : ℝ → ℝ := fun x => x ^ 2 / 4 - Real.log (I0 x)
  have hderiv : ∀ x : ℝ, HasDerivAt g (x / 2 - R0 x) x := fun x => by
    have h1 : HasDerivAt (fun u : ℝ => u ^ 2 / 4) (x / 2) x := by
      have hp : HasDerivAt (fun u : ℝ => u ^ 2) (2 * x ^ (2 - 1)) x := hasDerivAt_pow 2 x
      convert hp.div_const 4 using 1
      ring
    exact h1.sub (hasDerivAt_log_I0 x)
  have hcont : ContinuousOn g (Set.Icc 0 K) :=
    fun x _ => (hderiv x).continuousAt.continuousWithinAt
  have hdiff : DifferentiableOn ℝ g (interior (Set.Icc 0 K)) :=
    fun x _ => (hderiv x).differentiableAt.differentiableWithinAt
  have hsmono : StrictMonoOn g (Set.Icc 0 K) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc 0 K) hcont ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(hderiv x).deriv]
    have hlt : R0 x < x / 2 := R0_lt_half hx.1
    linarith
  have h0lt : g 0 < g K :=
    hsmono (Set.left_mem_Icc.mpr hK.le) (Set.right_mem_Icc.mpr hK.le) hK
  have hg0 : g 0 = 0 := by simp [g, I0_zero]
  dsimp only [g] at h0lt hg0
  linarith

-- ============================================================================
-- 1. FAILURE THEOREM 1: Velocity-Verlet Unnormalized Energy-Drift Obstruction
--    (Explains MS-4B Gate 1 Fail on unseen Hamiltonian seed g1_ode3axis_6400102)
-- ============================================================================

/-- 1. **Failure Theorem 1 — Harmonic Velocity-Verlet Unnormalized Absolute-Drift Obstruction.**
Analytical single-mode harmonic mechanism (`H = (v² + ω² q²) / 2`; distinct from nonlinear
multi-mass sine-force rollouts, which require separate empirical verification).
Under exact symplectic Velocity-Verlet with step size `h > 0` and mode frequency `ω > 0`
(`h * ω < 2`):
(a) The modified (shadow) Hamiltonian `shadowEnergy h ω` is conserved identically for ALL `n : ℕ`;
(b) The true energy departure equals `(h² ω⁴ / 8) * (q_n² - q_0²)` identically for ALL `n : ℕ`; and
(c) **Unnormalized Failure No-Go:** For ANY fixed step size `h > 0`, ANY mode frequency `ω > 0`
with `h * ω < 2`, and ANY fixed absolute drift ceiling `ε > 0`, there exists an initial state
`s₀ = (q₀, 0)` whose true-energy drift EXCEEDS `ε` after just a single Velocity-Verlet step —
demonstrating analytically why an unnormalized absolute energy ceiling cannot hold uniformly
across high-energy initial states. -/
theorem verlet_unnormalized_energy_drift_obstruction
    {h ω ε : ℝ} (hh : 0 < h) (hω : 0 < ω) (hstab : h * ω < 2) (hε : 0 < ε) :
    (∀ (s : ℝ × ℝ) (n : ℕ), shadowEnergy h ω ((verletStep h ω)^[n] s) = shadowEnergy h ω s) ∧
    (∀ (s : ℝ × ℝ) (n : ℕ),
      trueEnergy ω ((verletStep h ω)^[n] s) - trueEnergy ω s =
        (h ^ 2 * ω ^ 4 / 8) * (((verletStep h ω)^[n] s).1 ^ 2 - s.1 ^ 2)) ∧
    (∃ q₀ : ℝ, ε < |trueEnergy ω (verletStep h ω (q₀, 0)) - trueEnergy ω (q₀, 0)|) := by
  refine ⟨shadowEnergy_iterate h ω, ?_, ?_⟩
  · intro s n
    have hsh := shadowEnergy_iterate h ω s n
    have h1 := trueEnergy_sub_shadowEnergy h ω ((verletStep h ω)^[n] s)
    have h0 := trueEnergy_sub_shadowEnergy h ω s
    linarith
  · have hhw_pos : 0 < h * ω := mul_pos hh hω
    have hfac_pos : 0 < 1 - h ^ 2 * ω ^ 2 / 4 := by
      have hsq : h ^ 2 * ω ^ 2 < 4 := by
        have : (h * ω) ^ 2 < 2 ^ 2 := sq_lt_sq' (by linarith) hstab
        linarith
      linarith
    have hc_pos : 0 < (h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4) := by positivity
    let q₀ : ℝ := Real.sqrt (2 * ε / ((h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4)))
    refine ⟨q₀, ?_⟩
    have hstep_diff :
        trueEnergy ω (verletStep h ω (q₀, 0)) - trueEnergy ω (q₀, 0) =
          -((h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4)) * q₀ ^ 2 := by
      unfold trueEnergy verletStep
      dsimp only
      ring
    have hq0_sq : q₀ ^ 2 = 2 * ε / ((h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4)) := by
      dsimp only [q₀]
      exact Real.sq_sqrt (div_nonneg (by linarith) hc_pos.le)
    rw [hstep_diff, hq0_sq]
    have hcancel :
        -((h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4)) *
            (2 * ε / ((h ^ 4 * ω ^ 6 / 8) * (1 - h ^ 2 * ω ^ 2 / 4))) = -(2 * ε) := by
      rw [neg_mul, mul_div_cancel₀ _ hc_pos.ne']
    rw [hcancel, abs_neg, abs_of_pos (by linarith)]
    linarith

-- ============================================================================
-- 2. SUCCESS THEOREM 1: Uniform All-Time Relative Energy Bound & Step Law
--    (Exact Design Prescription for MS-5 Gate 1)
-- ============================================================================

/-- 2. **Success Theorem 1 — Harmonic Uniform All-Time Relative Energy Bound & Step-Size Law.**
Exact single-mode harmonic counterpart to Theorem 1 (motivating relative-energy tolerances for
nonlinear multi-mass empirical rollouts). For ANY step size `h > 0`, mode frequency `ω > 0`
with `h * ω < 2`, and ANY non-zero initial state `s₀` (`trueEnergy ω s₀ > 0`):
(a) For EVERY step `n : ℕ`, the **relative** true-energy excursion obeys the uniform all-time
bound `|H(s_n) - H(s_0)| / H(s_0) ≤ h² ω² / (4 - h² ω²)`;
(b) For ANY desired relative tolerance `ε_rel > 0`, choosing `h` with
`h² ω² ≤ 4 * ε_rel / (1 + ε_rel)` (which automatically enforces `h * ω < 2`) guarantees
`|H(s_n) - H(s_0)| / H(s_0) ≤ ε_rel` for ALL `n : ℕ`; and
(c) Halving `h → h / 2` strictly contracts the leading `O(h²)` factor by `1 / 4`. -/
theorem verlet_relative_energy_bound_and_success_step_law
    {h ω ε_rel : ℝ} {s₀ : ℝ × ℝ}
    (hh : 0 < h) (hω : 0 < ω) (hE0 : 0 < trueEnergy ω s₀) (hε : 0 < ε_rel) :
    (h * ω < 2 → ∀ n : ℕ,
      |trueEnergy ω ((verletStep h ω)^[n] s₀) - trueEnergy ω s₀| / trueEnergy ω s₀ ≤
        (h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) ∧
    (h ^ 2 * ω ^ 2 ≤ 4 * ε_rel / (1 + ε_rel) →
      h * ω < 2 ∧ ∀ n : ℕ,
        |trueEnergy ω ((verletStep h ω)^[n] s₀) - trueEnergy ω s₀| / trueEnergy ω s₀ ≤ ε_rel) ∧
    (((h / 2) ^ 2 * ω ^ 2) / (h ^ 2 * ω ^ 2) = 1 / 4) := by
  have hrel :
      h * ω < 2 → ∀ n : ℕ,
        |trueEnergy ω ((verletStep h ω)^[n] s₀) - trueEnergy ω s₀| / trueEnergy ω s₀ ≤
          (h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2) := by
    intro hstab n
    have hhw : 0 < h * ω := mul_pos hh hω
    have hden : 0 < 4 - h ^ 2 * ω ^ 2 := by
      have : (h * ω) ^ 2 < 2 ^ 2 := sq_lt_sq' (by linarith) hstab
      linarith
    have hfac : 0 < 1 - h ^ 2 * ω ^ 2 / 4 := by linarith
    let sn := (verletStep h ω)^[n] s₀
    have hsh : shadowEnergy h ω sn = shadowEnergy h ω s₀ := shadowEnergy_iterate h ω s₀ n
    have hdiff : trueEnergy ω sn - trueEnergy ω s₀ = (h ^ 2 * ω ^ 4 / 8) * (sn.1 ^ 2 - s₀.1 ^ 2) := by
      have h1 := trueEnergy_sub_shadowEnergy h ω sn
      have h0 := trueEnergy_sub_shadowEnergy h ω s₀
      linarith
    have hsh0_le : shadowEnergy h ω s₀ ≤ trueEnergy ω s₀ := by
      have h0 := trueEnergy_sub_shadowEnergy h ω s₀
      have hnn : 0 ≤ (h ^ 2 * ω ^ 4 / 8) * s₀.1 ^ 2 := by positivity
      linarith
    have hqn_bound : (ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) / 2) * sn.1 ^ 2 ≤ trueEnergy ω s₀ := by
      have hv_nn : 0 ≤ sn.2 ^ 2 / 2 := by positivity
      have hsh_def : shadowEnergy h ω sn = sn.2 ^ 2 / 2 + (ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) / 2) * sn.1 ^ 2 := by
        unfold shadowEnergy; ring
      linarith
    have hq0_bound : (ω ^ 2 / 2) * s₀.1 ^ 2 ≤ trueEnergy ω s₀ := by
      have hv_nn : 0 ≤ s₀.2 ^ 2 / 2 := by positivity
      have hE_def : trueEnergy ω s₀ = s₀.2 ^ 2 / 2 + (ω ^ 2 / 2) * s₀.1 ^ 2 := by
        unfold trueEnergy; ring
      linarith
    have hup : trueEnergy ω sn - trueEnergy ω s₀ ≤
        ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * trueEnergy ω s₀ := by
      have hstep1 : trueEnergy ω sn - trueEnergy ω s₀ ≤ (h ^ 2 * ω ^ 4 / 8) * sn.1 ^ 2 := by
        have hnn : 0 ≤ (h ^ 2 * ω ^ 4 / 8) * s₀.1 ^ 2 := by positivity
        linarith
      have hcoeff : h ^ 2 * ω ^ 4 / 8 =
          ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * (ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) / 2) := by
        field_simp [hden.ne']
        ring
      have hmul :
          ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * ((ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) / 2) * sn.1 ^ 2) ≤
            ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * trueEnergy ω s₀ :=
        mul_le_mul_of_nonneg_left hqn_bound (by positivity)
      calc trueEnergy ω sn - trueEnergy ω s₀
          ≤ (h ^ 2 * ω ^ 4 / 8) * sn.1 ^ 2 := hstep1
        _ = ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * ((ω ^ 2 * (1 - h ^ 2 * ω ^ 2 / 4) / 2) * sn.1 ^ 2) := by
              rw [hcoeff]; ring
        _ ≤ ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * trueEnergy ω s₀ := hmul
    have hlo : -(trueEnergy ω sn - trueEnergy ω s₀) ≤
        ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * trueEnergy ω s₀ := by
      have hstep1 : -(trueEnergy ω sn - trueEnergy ω s₀) ≤ (h ^ 2 * ω ^ 4 / 8) * s₀.1 ^ 2 := by
        have hnn : 0 ≤ (h ^ 2 * ω ^ 4 / 8) * sn.1 ^ 2 := by positivity
        linarith
      have hstep2 : (h ^ 2 * ω ^ 4 / 8) * s₀.1 ^ 2 ≤ (h ^ 2 * ω ^ 2 / 4) * trueEnergy ω s₀ := by
        have heq : (h ^ 2 * ω ^ 4 / 8) * s₀.1 ^ 2 = (h ^ 2 * ω ^ 2 / 4) * ((ω ^ 2 / 2) * s₀.1 ^ 2) := by ring
        rw [heq]
        exact mul_le_mul_of_nonneg_left hq0_bound (by positivity)
      have hstep3 : h ^ 2 * ω ^ 2 / 4 ≤ (h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2) := by
        rw [div_le_div_iff₀ (by norm_num) hden]
        have hnn : 0 ≤ (h ^ 2 * ω ^ 2) ^ 2 := sq_nonneg _
        nlinarith
      have hstep4 : (h ^ 2 * ω ^ 2 / 4) * trueEnergy ω s₀ ≤
          ((h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2)) * trueEnergy ω s₀ :=
        mul_le_mul_of_nonneg_right hstep3 hE0.le
      linarith
    rw [div_le_iff₀ hE0]
    exact abs_le.mpr ⟨by linarith, hup⟩
  refine ⟨hrel, ?_, ?_⟩
  · intro hstep
    have h1pe : 0 < 1 + ε_rel := by linarith
    have hsq_lt : h ^ 2 * ω ^ 2 < 4 := by
      have hlt : 4 * ε_rel / (1 + ε_rel) < 4 := by
        rw [div_lt_iff₀ h1pe]
        linarith
      linarith
    have hstab : h * ω < 2 := by
      have hpos : 0 < h * ω := mul_pos hh hω
      nlinarith
    refine ⟨hstab, fun n => ?_⟩
    have hden : 0 < 4 - h ^ 2 * ω ^ 2 := by linarith
    have hbound : (h ^ 2 * ω ^ 2) / (4 - h ^ 2 * ω ^ 2) ≤ ε_rel := by
      rw [div_le_iff₀ hden]
      have hmul : h ^ 2 * ω ^ 2 * (1 + ε_rel) ≤ 4 * ε_rel := by
        exact (le_div_iff₀ h1pe).mp hstep
      linarith
    exact le_trans (hrel hstab n) hbound
  · field_simp [hh.ne', hω.ne']
    ring

-- ============================================================================
-- 3. FAILURE THEOREM 2: Sparse Adaptation Silence Under Pinned Quiet Bulk
--    (Explains MS-4B Audit P2-2: 1,712 adaptation calls -> 0 mesh changes)
-- ============================================================================

/-- 3. **Failure Theorem 2 — `L1`/`L0` Adaptation Predicate Exclusion & Elastic Gradient Ceiling.**
Scope note: Part (a) proves exact exclusion of the `canSplitL1` and `canMergeL0` predicates
under stated hypotheses; Part (b) proves an independent per-bond quadratic-energy gradient
ceiling. Full 3D simulator adaptation (including `L2 → L1` splitting and `L1 → L2` merging)
is verified separately by empirical rollouts and regression tests.
(a) On any block partition where every `L0` block is permanently pinned and every `L1` block
satisfies `grad b < gSplit` and `bruise b < bSplit`, NO block satisfies `canSplitL1` or
`canMergeL0`; and
(b) On any finite bond set `E` with `J_min > 0`, if `(J_min / 2) * ∑ e, (Δθ e t)²` stays below
`(J_min / 2) * gSplit²` for all `t ≥ 0`, then EVERY individual bond satisfies `|Δθ e t| < gSplit`
for all `t ≥ 0`. -/
theorem sparse_adaptation_silence_under_pinned_quiet_bulk
    {β E : Type*} [Fintype E]
    (level : β → ℕ) (pinned : β → Prop) (grad bruise : β → ℝ)
    {gSplit bSplit gMerge bMerge J_min : ℝ}
    (hg : 0 < gSplit) (hJ : 0 < J_min)
    (hpinned : ∀ b, level b = 0 → pinned b)
    (hquiet : ∀ b, level b = 1 → grad b < gSplit ∧ bruise b < bSplit)
    (Δθ : E → ℝ → ℝ)
    (hE0 : (J_min / 2) * (∑ e : E, (Δθ e 0) ^ 2) < (J_min / 2) * gSplit ^ 2)
    (hdecay : ∀ t ≥ 0, (J_min / 2) * (∑ e : E, (Δθ e t) ^ 2) ≤ (J_min / 2) * (∑ e : E, (Δθ e 0) ^ 2)) :
    (∀ b : β, ¬ canSplitL1 level grad bruise gSplit bSplit b ∧
              ¬ canMergeL0 level pinned grad bruise gMerge bMerge b) ∧
    (∀ t ≥ 0, ∀ e : E, |Δθ e t| < gSplit) := by
  refine ⟨?_, ?_⟩
  · intro b
    constructor
    · rintro ⟨hl1, htrig⟩
      have hq := hquiet b hl1
      rcases htrig with h1 | h2
      · linarith [hq.1]
      · linarith [hq.2]
    · rintro ⟨hl0, hnp, _, _⟩
      exact hnp (hpinned b hl0)
  · intro t ht e
    have hEt : (J_min / 2) * (∑ u : E, (Δθ u t) ^ 2) < (J_min / 2) * gSplit ^ 2 :=
      lt_of_le_of_lt (hdecay t ht) hE0
    have hsum_lt : (∑ u : E, (Δθ u t) ^ 2) < gSplit ^ 2 := by
      have hpos : 0 < J_min / 2 := by positivity
      exact lt_of_mul_lt_mul_left hEt hpos.le
    have hsingle_le : (Δθ e t) ^ 2 ≤ ∑ u : E, (Δθ u t) ^ 2 :=
      Finset.single_le_sum (fun u _ => sq_nonneg (Δθ u t)) (Finset.mem_univ e)
    have hsq_lt : (Δθ e t) ^ 2 < gSplit ^ 2 := lt_of_le_of_lt hsingle_le hsum_lt
    have habs_sq : |Δθ e t| ^ 2 < gSplit ^ 2 := by simpa [sq_abs] using hsq_lt
    nlinarith [abs_nonneg (Δθ e t)]

-- ============================================================================
-- 4. SUCCESS THEOREM 2: Dynamic Remeshing Activation & Merge Energy Dissipation
--    (Exact Design Law for MS-5 Gate 2 Live L2 <-> L1 <-> L0 Remeshing)
-- ============================================================================

/-- 4. **Success Theorem 2 — Discrete Slope Crossing, Momentum Conservation, and Exact
Merge Variance-Dissipation Identity.**
Scope note: Part (a) proves an exact 1D unwrapped discrete-slope threshold crossing (separate
from wrapped-phase 3D octree mesh-eligibility rules, which are verified empirically); Part (b)
proves exact momentum conservation and kinetic-energy dissipation for mean-velocity coarsening.
(a) **Discrete Pigeonhole Slope Crossing:** If `f : Fin (m + 1) → ℝ` (`m ≥ 1`, `w > 0`) spans
total drop `f (Fin.last m) - f 0 ≥ m * w * gSplit`, then there exists at least one interface
`k : Fin m` with discrete slope `(f k.succ - f k.castSucc) / w ≥ gSplit`;
(b) **Exact Momentum Conservation & Kinetic-Energy Dissipation on Merge:** When a fine block
of `N ≥ 1` sites with velocities `v : Fin N → ℝ` coarsens to its mean velocity
`v_bar = (∑ i, v i) / N`:
  1. Total momentum is conserved identically: `∑ i : Fin N, v_bar = ∑ i : Fin N, v i`;
  2. Kinetic energy decreases by the exact unresolved within-block variance:
     `(1/2) ∑ i, (v i)² - (1/2) ∑ i, v_bar² = (1/2) ∑ i, (v i - v_bar)² ≥ 0`; and
  3. The dissipation is strictly positive whenever any two sites in the block differ (`v i ≠ v j`). -/
theorem dynamic_remeshing_activation_and_merge_energy_dissipation
    {m N : ℕ} (hm : 1 ≤ m) (hN : 1 ≤ N)
    {w gSplit : ℝ} (hw : 0 < w)
    (f : Fin (m + 1) → ℝ)
    (hjump : (m : ℝ) * w * gSplit ≤ f (Fin.last m) - f 0)
    (v : Fin N → ℝ) :
    (∃ k : Fin m, gSplit ≤ (f k.succ - f k.castSucc) / w) ∧
    (let v_bar : ℝ := (∑ i : Fin N, v i) / (N : ℝ)
     (∑ _i : Fin N, v_bar) = (∑ i : Fin N, v i) ∧
     (1 / 2 : ℝ) * (∑ i : Fin N, (v i) ^ 2) - (1 / 2 : ℝ) * (∑ _i : Fin N, v_bar ^ 2) =
       (1 / 2 : ℝ) * (∑ i : Fin N, (v i - v_bar) ^ 2) ∧
     0 ≤ (1 / 2 : ℝ) * (∑ i : Fin N, (v i - v_bar) ^ 2) ∧
     ((∃ i j : Fin N, v i ≠ v j) → 0 < (1 / 2 : ℝ) * (∑ i : Fin N, (v i - v_bar) ^ 2))) := by
  have hact : ∃ k : Fin m, gSplit ≤ (f k.succ - f k.castSucc) / w := by
    by_contra hno
    push Not at hno
    have htele_all : ∀ (n : ℕ) (g : Fin (n + 1) → ℝ),
        ∑ k : Fin n, (g k.succ - g k.castSucc) = g (Fin.last n) - g 0 := by
      intro n
      induction n with
      | zero => intro g; simp
      | succ n ih =>
        intro g
        rw [Fin.sum_univ_castSucc]
        have hstep := ih (fun i => g i.castSucc)
        have hcast :
            (∑ k : Fin n, (g k.castSucc.succ - g k.castSucc.castSucc)) =
              ∑ k : Fin n, (g k.succ.castSucc - g k.castSucc.castSucc) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Fin.succ_castSucc]
        have hlast_eq : (Fin.last n).succ = Fin.last (n + 1) := by
          ext; simp
        have h0_eq : (0 : Fin (n + 1)).castSucc = (0 : Fin (n + 2)) := rfl
        rw [hcast, hstep, hlast_eq, h0_eq]
        ring
    have htele : ∑ k : Fin m, (f k.succ - f k.castSucc) = f (Fin.last m) - f 0 :=
      htele_all m f
    have hlt_each : ∀ k : Fin m, f k.succ - f k.castSucc < w * gSplit := fun k => by
      have hk := (div_lt_iff₀ hw).mp (hno k)
      linarith
    have hne : (Finset.univ : Finset (Fin m)).Nonempty := by
      refine ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
    have hsum_lt : ∑ k : Fin m, (f k.succ - f k.castSucc) < ∑ _k : Fin m, (w * gSplit) :=
      Finset.sum_lt_sum_of_nonempty hne fun k _ => hlt_each k
    have hconst : ∑ _k : Fin m, (w * gSplit) = (m : ℝ) * w * gSplit := by
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      ring
    linarith
  refine ⟨hact, ?_⟩
  intro v_bar
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hmom : (∑ _i : Fin N, v_bar) = ∑ i : Fin N, v i := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp only [v_bar]
    field_simp [hNpos.ne']
  have hvar :
      (∑ i : Fin N, (v i - v_bar) ^ 2) =
        (∑ i : Fin N, (v i) ^ 2) - (∑ _i : Fin N, v_bar ^ 2) := by
    have hexp :
        ∑ i : Fin N, (v i - v_bar) ^ 2 =
          (∑ i : Fin N, (v i) ^ 2) - 2 * v_bar * (∑ i : Fin N, v i) + (∑ _i : Fin N, v_bar ^ 2) := by
      have h1 : ∀ i : Fin N, (v i - v_bar) ^ 2 = (v i) ^ 2 - 2 * v_bar * v i + v_bar ^ 2 :=
        fun i => by ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hcross : 2 * v_bar * (∑ i : Fin N, v i) = 2 * (∑ _i : Fin N, v_bar ^ 2) := by
      rw [← hmom]
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      ring
    linarith
  have hke :
      (1 / 2 : ℝ) * (∑ i : Fin N, (v i) ^ 2) - (1 / 2 : ℝ) * (∑ _i : Fin N, v_bar ^ 2) =
        (1 / 2 : ℝ) * (∑ i : Fin N, (v i - v_bar) ^ 2) := by
    linarith
  have hnn : 0 ≤ (1 / 2 : ℝ) * (∑ i : Fin N, (v i - v_bar) ^ 2) :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => sq_nonneg _)
  refine ⟨hmom, hke, hnn, ?_⟩
  rintro ⟨i, j, hij⟩
  have hnz : v i ≠ v_bar ∨ v j ≠ v_bar := by
    by_contra hboth
    push Not at hboth
    exact hij (hboth.1.trans hboth.2.symm)
  rcases hnz with hne | hne
  · have hpos_i : 0 < (v i - v_bar) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    have hle : (v i - v_bar) ^ 2 ≤ ∑ k : Fin N, (v k - v_bar) ^ 2 :=
      Finset.single_le_sum (f := fun k : Fin N => (v k - v_bar) ^ 2)
        (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    linarith
  · have hpos_j : 0 < (v j - v_bar) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    have hle : (v j - v_bar) ^ 2 ≤ ∑ k : Fin N, (v k - v_bar) ^ 2 :=
      Finset.single_le_sum (f := fun k : Fin N => (v k - v_bar) ^ 2)
        (fun k _ => sq_nonneg _) (Finset.mem_univ j)
    linarith

-- ============================================================================
-- 5. FAILURE THEOREM 3: Finite-Horizon Healing Impossibility & Fast-Plasticity
--    Exponential Stiffness Collapse (Explains MS-4 Gate 4A & MS-4B Gate 4A!)
-- ============================================================================

/-- 5. **Failure Theorem 3 — Finite-Horizon Healing Impossibility & Fast-Plasticity
Exponential Self-Pinning Collapse (Anchored to `Foundation.Bessel.I0`).**
(a) **Finite-Horizon Healing Impossibility (`MS-4` Gate 4A Miss):** If `K : ℝ → ℝ` has
`K(0) = K₀ < K_inf` and obeys `K'(t) ≤ μ_max * (K_inf - K(t))` (`μ_max > 0`) on `[0, T]`, then
`K_inf - K(T) ≥ (K_inf - K₀) * exp(-μ_max * T)`. Consequently, for EVERY target
`K_tgt ∈ (K₀, K_inf)` and EVERY horizon `T < (1 / μ_max) * log((K_inf - K₀) / (K_inf - K_tgt))`,
strictly `K(T) < K_tgt` — making early-horizon success impossible;
(b) **Exact `Foundation` Stiffness Bound:** Directly from `Foundation.Bessel.hasDerivAt_log_I0`
and `R0_lt_half`, `log(I₀(K)) ≤ K² / 4` for all `K ≥ 0` (strict for `K > 0`); and
(c) **Fast-Plasticity Self-Pinning Collapse (`MS-4B` Gate 4A Paradox):** While a seam stays
misaligned (`c(t) ≤ 0`) under live CLR `K'(t) = η * (c(t) * R_U1(K(t)) - 2 K(t) / r)` on
`[0, τ]` (`K(t) > 0`), coupling decays at least exponentially `K(τ) ≤ K₀ * exp(-(2 η / r) τ)`
and restoring wave stiffness collapses at DOUBLE that exponential rate:
`log(I₀(K(τ))) ≤ (K₀² / 4) * exp(-(4 η / r) τ)`. Thus cranking up `η` past
`(r / (4 τ)) * log(K₀² / (4 J_pin))` mathematically forces stiffness collapse `< J_pin`. -/
theorem clr_finite_horizon_impossibility_and_fast_plasticity_collapse
    {K K' : ℝ → ℝ} {K₀ K_inf K_tgt μ_max T : ℝ}
    (hK0 : K 0 = K₀) (hμ : 0 < μ_max) (hT : 0 ≤ T)
    (hderiv : ∀ t ∈ Set.Icc 0 T, HasDerivAt K (K' t) t)
    (hub : ∀ t ∈ Set.Icc 0 T, K' t ≤ μ_max * (K_inf - K t))
    {Ks Ks' c : ℝ → ℝ} {Ks0 η r τ J_pin : ℝ}
    (hKs0 : Ks 0 = Ks0) (hKs0_pos : 0 < Ks0) (hη : 0 < η) (hr : 0 < r) (hτ : 0 < τ)
    (hKs_pos : ∀ t ∈ Set.Icc 0 τ, 0 < Ks t)
    (hKs_deriv : ∀ t ∈ Set.Icc 0 τ, HasDerivAt Ks (Ks' t) t)
    (hc_nonpos : ∀ t ∈ Set.Icc 0 τ, c t ≤ 0)
    (hclr : ∀ t ∈ Set.Icc 0 τ, Ks' t = η * (c t * R_U1 (Ks t) - 2 * Ks t / r))
    (hJpin : 0 < J_pin) :
    ((K_inf - K₀) * Real.exp (-μ_max * T) ≤ K_inf - K T ∧
     (K₀ < K_tgt → K_tgt < K_inf →
       T < (1 / μ_max) * Real.log ((K_inf - K₀) / (K_inf - K_tgt)) → K T < K_tgt)) ∧
    (∀ x ≥ 0, Real.log (I0 x) ≤ x ^ 2 / 4) ∧
    (Ks τ ≤ Ks0 * Real.exp (-(2 * η / r) * τ) ∧
     Real.log (I0 (Ks τ)) ≤ (Ks0 ^ 2 / 4) * Real.exp (-(4 * η / r) * τ) ∧
     ((r / (4 * τ)) * Real.log (Ks0 ^ 2 / (4 * J_pin)) < η → Real.log (I0 (Ks τ)) < J_pin)) := by
  -- Part (a): Gronwall lower bound on gap (K_inf - K t)
  have hgap : (K_inf - K₀) * Real.exp (-μ_max * T) ≤ K_inf - K T := by
    let ψ : ℝ → ℝ := fun t => (K_inf - K t) * Real.exp (μ_max * t)
    have hψ_deriv : ∀ t ∈ Set.Icc 0 T,
        HasDerivAt ψ (((-K' t) + μ_max * (K_inf - K t)) * Real.exp (μ_max * t)) t := by
      intro t ht
      have h1 : HasDerivAt (fun u => K_inf - K u) (-K' t) t :=
        (hderiv t ht).const_sub K_inf
      have h2 : HasDerivAt (fun u => Real.exp (μ_max * u)) (Real.exp (μ_max * t) * μ_max) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul μ_max).exp
      convert h1.mul h2 using 1
      ring
    have hcont : ContinuousOn ψ (Set.Icc 0 T) :=
      fun t ht => (hψ_deriv t ht).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ ψ (interior (Set.Icc 0 T)) :=
      fun t ht => (hψ_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
    have hmono : MonotoneOn ψ (Set.Icc 0 T) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hcont hdiff ?_
      intro t ht
      have htI : t ∈ Set.Icc 0 T := interior_subset ht
      rw [(hψ_deriv t htI).deriv]
      exact mul_nonneg (by linarith [hub t htI]) (Real.exp_pos _).le
    have h0le : ψ 0 ≤ ψ T :=
      hmono (Set.left_mem_Icc.mpr hT) (Set.right_mem_Icc.mpr hT) hT
    dsimp only [ψ] at h0le
    rw [hK0, mul_zero, Real.exp_zero, mul_one] at h0le
    have hexp_pos : 0 < Real.exp (-μ_max * T) := Real.exp_pos _
    have hmul := mul_le_mul_of_nonneg_right h0le hexp_pos.le
    have hcancel : (K_inf - K T) * Real.exp (μ_max * T) * Real.exp (-μ_max * T) = K_inf - K T := by
      rw [mul_assoc, ← Real.exp_add]
      have : μ_max * T + -μ_max * T = 0 := by ring
      rw [this, Real.exp_zero, mul_one]
    linarith
  have himp : K₀ < K_tgt → K_tgt < K_inf →
      T < (1 / μ_max) * Real.log ((K_inf - K₀) / (K_inf - K_tgt)) → K T < K_tgt := by
    intro _ hlt_inf hTlt
    have hnum : 0 < K_inf - K₀ := by linarith
    have hden : 0 < K_inf - K_tgt := by linarith
    have hμT : μ_max * T < Real.log ((K_inf - K₀) / (K_inf - K_tgt)) := by
      have h1 := mul_lt_mul_of_pos_left hTlt hμ
      have h2 : μ_max * (1 / μ_max * Real.log ((K_inf - K₀) / (K_inf - K_tgt))) =
          Real.log ((K_inf - K₀) / (K_inf - K_tgt)) := by
        field_simp [hμ.ne']
      linarith
    have hexp : Real.exp (μ_max * T) < (K_inf - K₀) / (K_inf - K_tgt) := by
      calc Real.exp (μ_max * T)
          < Real.exp (Real.log ((K_inf - K₀) / (K_inf - K_tgt))) := Real.exp_lt_exp.mpr hμT
        _ = (K_inf - K₀) / (K_inf - K_tgt) := Real.exp_log (div_pos hnum hden)
    have hgt : K_inf - K_tgt < (K_inf - K₀) * Real.exp (-μ_max * T) := by
      have hmul := (lt_div_iff₀ hden).mp hexp
      have hpos_e : 0 < Real.exp (-μ_max * T) := Real.exp_pos _
      have h2 := mul_lt_mul_of_pos_right hmul hpos_e
      have hcan : Real.exp (μ_max * T) * (K_inf - K_tgt) * Real.exp (-μ_max * T) = K_inf - K_tgt := by
        have : Real.exp (μ_max * T) * (K_inf - K_tgt) * Real.exp (-μ_max * T) =
            (K_inf - K_tgt) * (Real.exp (μ_max * T) * Real.exp (-μ_max * T)) := by ring
        rw [this, ← Real.exp_add]
        have : μ_max * T + -μ_max * T = 0 := by ring
        rw [this, Real.exp_zero, mul_one]
      linarith
    linarith
  -- Part (c): Gronwall decay of Ks(τ) when c(t) ≤ 0 and double-rate stiffness collapse
  have hKs_le : Ks τ ≤ Ks0 * Real.exp (-(2 * η / r) * τ) := by
    let α : ℝ := 2 * η / r
    let φ : ℝ → ℝ := fun t => Ks t * Real.exp (α * t)
    have hφ_deriv : ∀ t ∈ Set.Icc 0 τ,
        HasDerivAt φ ((Ks' t + α * Ks t) * Real.exp (α * t)) t := by
      intro t ht
      have h2 : HasDerivAt (fun u => Real.exp (α * u)) (Real.exp (α * t) * α) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul α).exp
      convert (hKs_deriv t ht).mul h2 using 1
      ring
    have hcont : ContinuousOn φ (Set.Icc 0 τ) :=
      fun t ht => (hφ_deriv t ht).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ φ (interior (Set.Icc 0 τ)) :=
      fun t ht => (hφ_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
    have hanti : AntitoneOn φ (Set.Icc 0 τ) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 τ) hcont hdiff ?_
      intro t ht
      have htI : t ∈ Set.Icc 0 τ := interior_subset ht
      rw [(hφ_deriv t htI).deriv]
      have hRpos : 0 < R_U1 (Ks t) := R_U1_pos_of_pos (hKs_pos t htI)
      have hcR : c t * R_U1 (Ks t) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (hc_nonpos t htI) hRpos.le
      have hsum_eq : Ks' t + α * Ks t = η * (c t * R_U1 (Ks t)) := by
        rw [hclr t htI]
        dsimp only [α]
        ring
      rw [hsum_eq]
      exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hη.le hcR) (Real.exp_pos _).le
    have hle : φ τ ≤ φ 0 :=
      hanti (Set.left_mem_Icc.mpr hτ.le) (Set.right_mem_Icc.mpr hτ.le) hτ.le
    dsimp only [φ] at hle
    rw [hKs0, mul_zero, Real.exp_zero, mul_one] at hle
    have hexp_pos : 0 < Real.exp (-α * τ) := Real.exp_pos _
    have hmul := mul_le_mul_of_nonneg_right hle hexp_pos.le
    have hcan : Ks τ * Real.exp (α * τ) * Real.exp (-α * τ) = Ks τ := by
      rw [mul_assoc, ← Real.exp_add]
      have : α * τ + -α * τ = 0 := by ring
      rw [this, Real.exp_zero, mul_one]
    dsimp only [α] at hmul hcan
    linarith
  have hKsτ_pos : 0 < Ks τ := hKs_pos τ (Set.right_mem_Icc.mpr hτ.le)
  have hJ_le : Real.log (I0 (Ks τ)) ≤ (Ks0 ^ 2 / 4) * Real.exp (-(4 * η / r) * τ) := by
    have h1 : Real.log (I0 (Ks τ)) ≤ (Ks τ) ^ 2 / 4 := log_I0_le_sq_div_four hKsτ_pos.le
    have hsq : (Ks τ) ^ 2 ≤ (Ks0 * Real.exp (-(2 * η / r) * τ)) ^ 2 := by
      nlinarith [hKsτ_pos, Real.exp_pos (-(2 * η / r) * τ)]
    have hexp2 : (Ks0 * Real.exp (-(2 * η / r) * τ)) ^ 2 / 4 =
        (Ks0 ^ 2 / 4) * Real.exp (-(4 * η / r) * τ) := by
      have hmul : Real.exp (-(2 * η / r) * τ) ^ 2 = Real.exp (-(4 * η / r) * τ) := by
        rw [sq, ← Real.exp_add]
        congr 1
        ring
      calc (Ks0 * Real.exp (-(2 * η / r) * τ)) ^ 2 / 4
          = (Ks0 ^ 2 / 4) * Real.exp (-(2 * η / r) * τ) ^ 2 := by ring
        _ = (Ks0 ^ 2 / 4) * Real.exp (-(4 * η / r) * τ) := by rw [hmul]
    linarith
  have hJ_collapse : (r / (4 * τ)) * Real.log (Ks0 ^ 2 / (4 * J_pin)) < η →
      Real.log (I0 (Ks τ)) < J_pin := by
    intro hηgt
    have h4τ : 0 < 4 * τ := by positivity
    have hrat_pos : 0 < Ks0 ^ 2 / (4 * J_pin) := by positivity
    have hlog_lt : Real.log (Ks0 ^ 2 / (4 * J_pin)) < (4 * η / r) * τ := by
      have h1 : (4 * τ / r) * ((r / (4 * τ)) * Real.log (Ks0 ^ 2 / (4 * J_pin))) <
          (4 * τ / r) * η := mul_lt_mul_of_pos_left hηgt (by positivity)
      have hl : (4 * τ / r) * ((r / (4 * τ)) * Real.log (Ks0 ^ 2 / (4 * J_pin))) =
          Real.log (Ks0 ^ 2 / (4 * J_pin)) := by
        field_simp [h4τ.ne', hr.ne']
      have hr' : (4 * τ / r) * η = (4 * η / r) * τ := by ring
      linarith
    have hexp_lt : Ks0 ^ 2 / (4 * J_pin) < Real.exp ((4 * η / r) * τ) := by
      calc Ks0 ^ 2 / (4 * J_pin)
          = Real.exp (Real.log (Ks0 ^ 2 / (4 * J_pin))) := (Real.exp_log hrat_pos).symm
        _ < Real.exp ((4 * η / r) * τ) := Real.exp_lt_exp.mpr hlog_lt
    have hbound_lt : (Ks0 ^ 2 / 4) * Real.exp (-(4 * η / r) * τ) < J_pin := by
      have hmul := (div_lt_iff₀ (by positivity : 0 < 4 * J_pin)).mp hexp_lt
      have hpos_e : 0 < Real.exp (-(4 * η / r) * τ) := Real.exp_pos _
      have h2 := mul_lt_mul_of_pos_right hmul hpos_e
      have hcan : Real.exp ((4 * η / r) * τ) * (4 * J_pin) * Real.exp (-(4 * η / r) * τ) = 4 * J_pin := by
        have : Real.exp ((4 * η / r) * τ) * (4 * J_pin) * Real.exp (-(4 * η / r) * τ) =
            (4 * J_pin) * (Real.exp ((4 * η / r) * τ) * Real.exp (-(4 * η / r) * τ)) := by ring
        rw [this, ← Real.exp_add]
        have : (4 * η / r) * τ + -(4 * η / r) * τ = 0 := by ring
        rw [this, Real.exp_zero, mul_one]
      linarith
    exact lt_of_le_of_lt hJ_le hbound_lt
  exact ⟨⟨hgap, himp⟩, fun x hx => log_I0_le_sq_div_four hx, ⟨hKs_le, hJ_le, hJ_collapse⟩⟩

-- ============================================================================
-- 6. SUCCESS THEOREM 3: Exact Two-Sided Goldilocks Living-Plasticity Window
--    (Exact Design Law for MS-5 Gate 3 Inverted-U Plasticity Band)
-- ============================================================================

/-- 6. **Success Theorem 3 — Sufficient Two-Sided Admissible Living-Plasticity Window.**
Scope note: Establishes a concrete *sufficient* (not necessarily maximal) open interval
`(η_min, η_max)` under the assumed two-phase differential inequalities; full coupled 3D PDE
trajectories require separate empirical verification.
Given unwinding time `τ_u > 0`, observation horizon `T > τ_u`, initial bruised coupling `K₀`,
self-pinning floor `0 < K_pin < K₀`, healing target `K_pin < K_tgt < K_inf`, tearing rate
coefficient `β_tear > 0`, and post-unwinding healing coefficient `α_heal > 0`, define:
- `η_min := (1 / (α_heal * (T - τ_u))) * log((K_inf - K_pin) / (K_inf - K_tgt))`
- `η_max := (1 / (β_tear * τ_u)) * log(K₀ / K_pin)`
Then:
(a) `0 < η_min` and `0 < η_max`, and the sufficient band `(η_min, η_max)` is strictly
non-empty whenever `β_tear * τ_u * log((K_inf - K_pin) / (K_inf - K_tgt)) < α_heal * (T - τ_u) * log(K₀ / K_pin)`;
(b) For EVERY `η ∈ (η_min, η_max)` and any `C¹` trajectory obeying
`K'(t) ≥ -η * β_tear * K(t)` on `[0, τ_u]` (`K(0) = K₀`) and
`K'(t) ≥ η * α_heal * (K_inf - K(t))` on `[τ_u, T]`, BOTH success criteria hold strictly:
  1. **Survives Unwinding Without Self-Pinning:** `K(τ_u) > K_pin`; AND
  2. **Clears Healing Target by Horizon `T`:** `K(T) > K_tgt`. -/
theorem admissible_living_plasticity_goldilocks_window
    {K K' : ℝ → ℝ} {K₀ K_pin K_tgt K_inf β_tear α_heal τ_u T η : ℝ}
    (hKpin_pos : 0 < K_pin) (hKpin_lt : K_pin < K₀) (hKtgt_lo : K_pin < K_tgt)
    (hKtgt_hi : K_tgt < K_inf)
    (hβ : 0 < β_tear) (hα : 0 < α_heal) (hτ : 0 < τ_u) (hT : τ_u < T)
    (hK0 : K 0 = K₀)
    (hderiv : ∀ t ∈ Set.Icc 0 T, HasDerivAt K (K' t) t)
    (htear : ∀ t ∈ Set.Icc 0 τ_u, -η * β_tear * K t ≤ K' t)
    (hheal : ∀ t ∈ Set.Icc τ_u T, η * α_heal * (K_inf - K t) ≤ K' t) :
    let η_min : ℝ := (1 / (α_heal * (T - τ_u))) * Real.log ((K_inf - K_pin) / (K_inf - K_tgt))
    let η_max : ℝ := (1 / (β_tear * τ_u)) * Real.log (K₀ / K_pin)
    0 < η_min ∧ 0 < η_max ∧
    (β_tear * τ_u * Real.log ((K_inf - K_pin) / (K_inf - K_tgt)) <
      α_heal * (T - τ_u) * Real.log (K₀ / K_pin) → η_min < η_max) ∧
    (η_min < η → η < η_max → K_pin < K τ_u ∧ K_tgt < K T) := by
  intro η_min η_max
  have hTmτ : 0 < T - τ_u := by linarith
  have hαT : 0 < α_heal * (T - τ_u) := mul_pos hα hTmτ
  have hβτ : 0 < β_tear * τ_u := mul_pos hβ hτ
  have hlog1_pos : 0 < Real.log ((K_inf - K_pin) / (K_inf - K_tgt)) := by
    apply Real.log_pos
    rw [one_lt_div (by linarith)]
    linarith
  have hlog2_pos : 0 < Real.log (K₀ / K_pin) := by
    apply Real.log_pos
    rw [one_lt_div hKpin_pos]
    exact hKpin_lt
  have hηmin_pos : 0 < η_min := mul_pos (one_div_pos.mpr hαT) hlog1_pos
  have hηmax_pos : 0 < η_max := mul_pos (one_div_pos.mpr hβτ) hlog2_pos
  have hnonempty :
      β_tear * τ_u * Real.log ((K_inf - K_pin) / (K_inf - K_tgt)) <
        α_heal * (T - τ_u) * Real.log (K₀ / K_pin) → η_min < η_max := by
    intro hcond
    dsimp only [η_min, η_max]
    rw [one_div_mul_eq_div, one_div_mul_eq_div, div_lt_div_iff₀ hαT hβτ]
    linarith
  refine ⟨hηmin_pos, hηmax_pos, hnonempty, ?_⟩
  intro hgt hlt
  -- 1. Lower bound K(τ_u) > K_pin via Gronwall on [0, τ_u]
  have hKτ_gt : K_pin < K τ_u := by
    let φ : ℝ → ℝ := fun t => K t * Real.exp (η * β_tear * t)
    have hφ_deriv : ∀ t ∈ Set.Icc 0 τ_u,
        HasDerivAt φ ((K' t + η * β_tear * K t) * Real.exp (η * β_tear * t)) t := by
      intro t ht
      have h2 : HasDerivAt (fun u => Real.exp (η * β_tear * u))
          (Real.exp (η * β_tear * t) * (η * β_tear)) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul (η * β_tear)).exp
      convert (hderiv t ⟨ht.1, le_trans ht.2 hT.le⟩).mul h2 using 1
      ring
    have hmono : MonotoneOn φ (Set.Icc 0 τ_u) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 τ_u)
        (fun t ht => (hφ_deriv t ht).continuousAt.continuousWithinAt)
        (fun t ht => (hφ_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt) ?_
      intro t ht
      have htI : t ∈ Set.Icc 0 τ_u := interior_subset ht
      rw [(hφ_deriv t htI).deriv]
      exact mul_nonneg (by linarith [htear t htI]) (Real.exp_pos _).le
    have h0le : φ 0 ≤ φ τ_u :=
      hmono (Set.left_mem_Icc.mpr hτ.le) (Set.right_mem_Icc.mpr hτ.le) hτ.le
    dsimp only [φ] at h0le
    rw [hK0, mul_zero, Real.exp_zero, mul_one] at h0le
    have hηβτ_lt : η * β_tear * τ_u < Real.log (K₀ / K_pin) := by
      have h1 : η * (β_tear * τ_u) < η_max * (β_tear * τ_u) := mul_lt_mul_of_pos_right hlt hβτ
      have h2 : η_max * (β_tear * τ_u) = Real.log (K₀ / K_pin) := by
        dsimp only [η_max]
        field_simp [hβτ.ne']
      linarith
    have hexp_lt : Real.exp (η * β_tear * τ_u) < K₀ / K_pin := by
      calc Real.exp (η * β_tear * τ_u)
          < Real.exp (Real.log (K₀ / K_pin)) := Real.exp_lt_exp.mpr hηβτ_lt
        _ = K₀ / K_pin := Real.exp_log (div_pos (by linarith) hKpin_pos)
    have hmul := (lt_div_iff₀ hKpin_pos).mp hexp_lt
    have hlt_prod : K_pin * Real.exp (η * β_tear * τ_u) < K τ_u * Real.exp (η * β_tear * τ_u) := by
      linarith
    exact lt_of_mul_lt_mul_right hlt_prod (Real.exp_pos _).le
  -- 2. Upper bound K_inf - K(T) < K_inf - K_tgt via Gronwall on [τ_u, T]
  have hKT_gt : K_tgt < K T := by
    let ψ : ℝ → ℝ := fun t => (K_inf - K t) * Real.exp (η * α_heal * (t - τ_u))
    have hψ_deriv : ∀ t ∈ Set.Icc τ_u T,
        HasDerivAt ψ (((-K' t) + η * α_heal * (K_inf - K t)) * Real.exp (η * α_heal * (t - τ_u))) t := by
      intro t ht
      have h1 : HasDerivAt (fun u => K_inf - K u) (-K' t) t :=
        (hderiv t ⟨le_trans hτ.le ht.1, ht.2⟩).const_sub K_inf
      have hlin : HasDerivAt (fun u => η * α_heal * (u - τ_u)) (η * α_heal) t := by
        simpa [mul_one] using ((hasDerivAt_id t).sub_const τ_u).const_mul (η * α_heal)
      have h2 : HasDerivAt (fun u => Real.exp (η * α_heal * (u - τ_u)))
          (Real.exp (η * α_heal * (t - τ_u)) * (η * α_heal)) t := hlin.exp
      convert h1.mul h2 using 1
      ring
    have hanti : AntitoneOn ψ (Set.Icc τ_u T) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc τ_u T)
        (fun t ht => (hψ_deriv t ht).continuousAt.continuousWithinAt)
        (fun t ht => (hψ_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt) ?_
      intro t ht
      have htI : t ∈ Set.Icc τ_u T := interior_subset ht
      rw [(hψ_deriv t htI).deriv]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith [hheal t htI]) (Real.exp_pos _).le
    have hle : ψ T ≤ ψ τ_u :=
      hanti (Set.left_mem_Icc.mpr hT.le) (Set.right_mem_Icc.mpr hT.le) hT.le
    dsimp only [ψ] at hle
    rw [sub_self, mul_zero, Real.exp_zero, mul_one] at hle
    have hηα_gt : Real.log ((K_inf - K_pin) / (K_inf - K_tgt)) < η * α_heal * (T - τ_u) := by
      have h1 : η_min * (α_heal * (T - τ_u)) < η * (α_heal * (T - τ_u)) :=
        mul_lt_mul_of_pos_right hgt hαT
      have h2 : η_min * (α_heal * (T - τ_u)) = Real.log ((K_inf - K_pin) / (K_inf - K_tgt)) := by
        dsimp only [η_min]
        field_simp [hαT.ne']
      linarith
    have hexp_gt : (K_inf - K_pin) / (K_inf - K_tgt) < Real.exp (η * α_heal * (T - τ_u)) := by
      calc (K_inf - K_pin) / (K_inf - K_tgt)
          = Real.exp (Real.log ((K_inf - K_pin) / (K_inf - K_tgt))) :=
              (Real.exp_log (div_pos (by linarith) (by linarith))).symm
        _ < Real.exp (η * α_heal * (T - τ_u)) := Real.exp_lt_exp.mpr hηα_gt
    have hmul := (div_lt_iff₀ (by linarith : 0 < K_inf - K_tgt)).mp hexp_gt
    have hlt_prod :
        (K_inf - K T) * Real.exp (η * α_heal * (T - τ_u)) <
          (K_inf - K_tgt) * Real.exp (η * α_heal * (T - τ_u)) := by
      linarith
    have hlt_gap : K_inf - K T < K_inf - K_tgt :=
      lt_of_mul_lt_mul_right hlt_prod (Real.exp_pos _).le
    linarith
  exact ⟨hKτ_gt, hKT_gt⟩

-- ============================================================================
-- 7. FAILURE THEOREM 4: Discrete Causal Light-Cone Indistinguishability
--    (Explains MS-4B Guardrails #7 & #9: HalfPeriodPG vs FlatWilson at t = 0)
-- ============================================================================

/-- 7. **Failure Theorem 4 — Exact Sub-Light-Cone Topological Indistinguishability.**
For ANY explicit nearest-neighbor lattice update `step : (P → ℝ) → (P → S) → (P → S)`
whose updated value at site `x` depends ONLY on the field and state at `x` and its immediate
graph neighbors `{y | nbr x y}`:
If two gauge configurations `A₁, A₂` and two initial states `s₁, s₂` agree identically on the
graph ball `graphBall nbr D x₀` of radius `D` around a seam site `x₀`, then for EVERY step
`m ≤ D`, the `m`-step evolved states `(step A₁)^[m] s₁` and `(step A₂)^[m] s₂` agree
**IDENTICALLY** on `graphBall nbr (D - m) x₀` — and in particular at `x₀` itself for ALL
`m ≤ D`. Thus NO local seam observable can distinguish a trivial pure gauge from a non-trivial
`H¹(T³)` Wilson sheet before a causal wave crosses the `D`-layer separation. -/
theorem matched_local_gauge_discrete_lightcone_indistinguishability
    {P S : Type*} (nbr : P → P → Prop)
    (step : (P → ℝ) → (P → S) → (P → S))
    (hlocal : ∀ (A₁ A₂ : P → ℝ) (s₁ s₂ : P → S) (x : P),
      A₁ x = A₂ x → s₁ x = s₂ x →
      (∀ y, nbr x y → A₁ y = A₂ y ∧ s₁ y = s₂ y) →
      step A₁ s₁ x = step A₂ s₂ x)
    (A₁ A₂ : P → ℝ) (s₁ s₂ : P → S) (x₀ : P) (D : ℕ)
    (hA : ∀ y, graphBall nbr D x₀ y → A₁ y = A₂ y)
    (hs : ∀ y, graphBall nbr D x₀ y → s₁ y = s₂ y) :
    (∀ m ≤ D, ∀ y, graphBall nbr (D - m) x₀ y →
      (step A₁)^[m] s₁ y = (step A₂)^[m] s₂ y) ∧
    (∀ m ≤ D, (step A₁)^[m] s₁ x₀ = (step A₂)^[m] s₂ x₀) := by
  have hball_mono : ∀ {r₁ r₂ : ℕ} {y : P}, r₁ ≤ r₂ → graphBall nbr r₁ x₀ y → graphBall nbr r₂ x₀ y := by
    intro r₁ r₂ y hle
    induction hle with
    | refl => exact id
    | @step k _ ih => exact fun h => Or.inl (ih h)
  have hmain : ∀ m ≤ D, ∀ y, graphBall nbr (D - m) x₀ y →
      (step A₁)^[m] s₁ y = (step A₂)^[m] s₂ y := by
    intro m
    induction m with
    | zero =>
      intro _ y hy
      simpa using hs y hy
    | succ k ih =>
      intro hkD y hy
      have hk_le : k ≤ D := Nat.le_of_succ_le hkD
      have hsucc_eq : D - k = (D - (k + 1)) + 1 := by omega
      have hy_in_Dk : graphBall nbr (D - k) x₀ y := by
        rw [hsucc_eq]
        exact Or.inl hy
      have hy_in_D : graphBall nbr D x₀ y := hball_mono (Nat.sub_le D k) hy_in_Dk
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      apply hlocal A₁ A₂ ((step A₁)^[k] s₁) ((step A₂)^[k] s₂) y
      · exact hA y hy_in_D
      · exact ih hk_le y hy_in_Dk
      · intro z hnbr
        have hz_in_Dk : graphBall nbr (D - k) x₀ z := by
          rw [hsucc_eq]
          exact Or.inr ⟨y, hy, hnbr⟩
        have hz_in_D : graphBall nbr D x₀ z := hball_mono (Nat.sub_le D k) hz_in_Dk
        exact ⟨hA z hz_in_D, ih hk_le z hz_in_Dk⟩
  refine ⟨hmain, fun m hm => hmain m hm x₀ ?_⟩
  exact hball_mono (Nat.zero_le (D - m)) rfl

-- ============================================================================
-- 8. SUCCESS THEOREM 4: Parametric Return-Distance Ring Agreement & Earliest
--    Possible Causal Influence Bound (Bridges Theorem 7 to ZMod L!)
-- ============================================================================

/-- 8. **Success Theorem 4 — Parametric `D`-Layer Pure-Gauge Return Field vs. Flat Wilson
Sheet: Exact Radius-`(D - 1)` Neighborhood Agreement & Earliest Possible Influence Bound.**
Scope note: Establishes additive ring-holonomy separation (`δ₀ ≠ 0`; for physical `U(1)`
phase nontriviality, additionally choose `δ₀ ∉ 2πℤ`), exact agreement on the symmetric
nearest-neighbor graph ball `graphBall ringNbr (D - 1) 0` (when `2 * D < L`), and via
Theorem 7 the resulting exact earliest *possible* causal influence bound (`m ≤ D - 1` steps
must agree identically at `0`). Actual empirical divergence-time ordering for a specific
wave PDE remains an empirical hypothesis tested separately in `MS-5`.
On a periodic ring `ZMod L` with `1 ≤ D`, `2 * D < L`, and `δ₀ ≠ 0`:
(a) `A_D` has identically ZERO additive Wilson loop (`∑ x, A_D x = 0`), whereas `W` has
additive Wilson loop `= δ₀ ≠ 0`;
(b) `A_D` and `W` agree identically at `0`, on every strictly interior layer `1 ≤ x.val < D`,
and across the ENTIRE symmetric ring ball `graphBall ringNbr (D - 1) 0` (in fact at EVERY
site `x ≠ (D : ZMod L)`);
(c) `A_D` and `W` differ uniquely at `x = (D : ZMod L)` (`A_D D = -δ₀ ≠ 0 = W D`); and
(d) For ANY nearest-neighbor local update `step` on `ZMod L` and identical initial state `s`,
`(step A_D)^[m] s 0 = (step W)^[m] s 0` for ALL `m ≤ D - 1` — proving that no local update
can produce any seam discrepancy in fewer than `D` steps. -/
theorem causal_return_distance_separates_cohomology_horizon
    {L D : ℕ} [NeZero L] {δ₀ : ℝ}
    (hD1 : 1 ≤ D) (h2DL : 2 * D < L) (hδ : δ₀ ≠ 0)
    {S : Type*} (step : (ZMod L → ℝ) → (ZMod L → S) → (ZMod L → S))
    (hlocal : ∀ (A₁ A₂ : ZMod L → ℝ) (s₁ s₂ : ZMod L → S) (x : ZMod L),
      A₁ x = A₂ x → s₁ x = s₂ x →
      (∀ y, ringNbr x y → A₁ y = A₂ y ∧ s₁ y = s₂ y) →
      step A₁ s₁ x = step A₂ s₂ x)
    (s : ZMod L → S) :
    let AD : ZMod L → ℝ := ringPureGauge (returnPotential D δ₀)
    let W : ZMod L → ℝ := ringFlatWilson δ₀
    (∑ x : ZMod L, AD x = 0) ∧
    (∑ x : ZMod L, W x = δ₀) ∧
    (AD 0 = δ₀ ∧ W 0 = δ₀) ∧
    (∀ x : ZMod L, 1 ≤ x.val → x.val < D → AD x = 0 ∧ W x = 0) ∧
    (AD (D : ZMod L) = -δ₀ ∧ W (D : ZMod L) = 0 ∧ AD (D : ZMod L) ≠ W (D : ZMod L)) ∧
    (∀ y : ZMod L, graphBall ringNbr (D - 1) 0 y → AD y = W y) ∧
    (∀ m ≤ D - 1, (step AD)^[m] s 0 = (step W)^[m] s 0) := by
  intro AD W
  have hDL : D + 1 < L := by omega
  have hsum_AD : ∑ x : ZMod L, AD x = 0 := by
    dsimp only [AD, ringPureGauge]
    rw [Finset.sum_sub_distrib]
    have hshift : (∑ x : ZMod L, returnPotential D δ₀ (x + 1)) = ∑ x : ZMod L, returnPotential D δ₀ x := by
      simpa using Equiv.sum_comp (Equiv.addRight (1 : ZMod L)) (returnPotential D δ₀)
    rw [hshift, sub_self]
  have hsum_W : ∑ x : ZMod L, W x = δ₀ := by
    dsimp only [W, ringFlatWilson]
    simp
  have h0_AD : AD 0 = δ₀ := by
    dsimp only [AD, ringPureGauge, returnPotential]
    have hv0 : (0 : ZMod L).val = 0 := ZMod.val_zero
    have hv1 : ((0 : ZMod L) + 1).val = 1 := by
      rw [zero_add]
      have h1lt : 1 < L := by omega
      simpa using (ZMod.val_natCast_of_lt h1lt)
    rw [hv0, hv1]
    have hc1 : 1 ≤ (1 : ℕ) ∧ (1 : ℕ) ≤ D := ⟨le_rfl, hD1⟩
    simp [hc1]
  have h0_W : W 0 = δ₀ := by simp [W, ringFlatWilson]
  have hint : ∀ x : ZMod L, 1 ≤ x.val → x.val < D → AD x = 0 ∧ W x = 0 := by
    intro x hx1 hxD
    have hx_ne : x ≠ 0 := by
      intro h0
      rw [h0, ZMod.val_zero] at hx1
      omega
    have hxp1_val : (x + 1).val = x.val + 1 := by
      have hlt : x.val + 1 < L := by omega
      calc (x + 1).val
          = ((x.val : ZMod L) + (1 : ZMod L)).val := by rw [ZMod.natCast_zmod_val]
        _ = ((x.val + 1 : ℕ) : ZMod L).val := by push_cast; rfl
        _ = x.val + 1 := ZMod.val_natCast_of_lt hlt
    have hADx : AD x = 0 := by
      dsimp only [AD, ringPureGauge, returnPotential]
      rw [hxp1_val]
      have c1 : 1 ≤ x.val + 1 ∧ x.val + 1 ≤ D := by omega
      have c2 : 1 ≤ x.val ∧ x.val ≤ D := by omega
      simp [c1, c2]
    have hWx : W x = 0 := by simp [W, ringFlatWilson, hx_ne]
    exact ⟨hADx, hWx⟩
  have hD_val : (D : ZMod L).val = D := ZMod.val_natCast_of_lt (by omega)
  have hDp1_val : ((D : ZMod L) + 1).val = D + 1 := by
    calc ((D : ZMod L) + 1).val
        = ((D + 1 : ℕ) : ZMod L).val := by push_cast; rfl
      _ = D + 1 := ZMod.val_natCast_of_lt hDL
  have hD_ne : (D : ZMod L) ≠ 0 := by
    intro h0
    have := congrArg ZMod.val h0
    rw [hD_val, ZMod.val_zero] at this
    omega
  have hADD : AD (D : ZMod L) = -δ₀ := by
    dsimp only [AD, ringPureGauge, returnPotential]
    rw [hD_val, hDp1_val]
    have c2 : 1 ≤ D ∧ D ≤ D := ⟨hD1, le_rfl⟩
    simp [c2]
  have hWD : W (D : ZMod L) = 0 := by simp [W, ringFlatWilson, hD_ne]
  have hneq : AD (D : ZMod L) ≠ W (D : ZMod L) := by
    rw [hADD, hWD]
    exact neg_ne_zero.mpr hδ
  -- Show AD y = W y for every y != (D : ZMod L), and every y in graphBall ringNbr (D - 1) 0 avoids D!
  have hagree_neD : ∀ y : ZMod L, y ≠ (D : ZMod L) → AD y = W y := by
    intro y hyD
    by_cases hy0 : y = 0
    · rw [hy0, h0_AD, h0_W]
    · have hy_pos : 1 ≤ y.val := by
        have hnz : y.val ≠ 0 := fun h0 => hy0 ((ZMod.val_eq_zero y).mp h0)
        omega
      have hy_neD : y.val ≠ D := fun hEq => hyD (by rw [← hEq, ZMod.natCast_zmod_val])
      rcases lt_or_gt_of_ne hy_neD with hlt | hgt
      · have hpair := hint y hy_pos hlt
        rw [hpair.1, hpair.2]
      · have hy_ltL : y.val < L := ZMod.val_lt y
        have hWy : W y = 0 := by simp [W, ringFlatWilson, hy0]
        have hχy : returnPotential D δ₀ y = 0 := by
          unfold returnPotential
          have : ¬ (1 ≤ y.val ∧ y.val ≤ D) := by omega
          simp [this]
        have hχyp1 : returnPotential D δ₀ (y + 1) = 0 := by
          unfold returnPotential
          by_cases hlast : y.val + 1 = L
          · have hyp1_0 : y + 1 = 0 := by
              rw [← ZMod.natCast_zmod_val y]
              have : ((y.val : ZMod L) + 1) = ((y.val + 1 : ℕ) : ZMod L) := by push_cast; rfl
              rw [this, hlast, ZMod.natCast_self]
            rw [hyp1_0, ZMod.val_zero]
            simp
          · have hlt_next : y.val + 1 < L := by omega
            have hval_next : (y + 1).val = y.val + 1 := by
              calc (y + 1).val
                  = ((y.val : ZMod L) + (1 : ZMod L)).val := by rw [ZMod.natCast_zmod_val]
                _ = ((y.val + 1 : ℕ) : ZMod L).val := by push_cast; rfl
                _ = y.val + 1 := ZMod.val_natCast_of_lt hlt_next
            rw [hval_next]
            have hnot : ¬ (1 ≤ y.val + 1 ∧ y.val + 1 ≤ D) := by omega
            exact if_neg hnot
        have hADy : AD y = 0 := by
          dsimp only [AD, ringPureGauge]
          rw [hχyp1, hχy, sub_self]
        rw [hADy, hWy]
  have hball_bounds : ∀ (r : ℕ) (y : ZMod L),
      graphBall ringNbr r 0 y → y.val ≤ r ∨ L ≤ y.val + r := by
    intro r
    induction r with
    | zero =>
      intro y hy
      have h0 : y = 0 := hy
      left; rw [h0, ZMod.val_zero]
    | succ k ih =>
      intro y hy
      rcases hy with hy_in | ⟨z, hz, hnbr⟩
      · rcases ih y hy_in with h1 | h2
        · left; omega
        · right; omega
      · have hz_lt : z.val < L := ZMod.val_lt z
        rcases ih z hz with hz_lo | hz_hi
        · rcases hnbr with rfl | rfl
          · by_cases hwrap : z.val + 1 < L
            · have hv : (z + 1).val = z.val + 1 := by
                calc (z + 1).val
                    = ((z.val : ZMod L) + (1 : ZMod L)).val := by rw [ZMod.natCast_zmod_val]
                  _ = ((z.val + 1 : ℕ) : ZMod L).val := by push_cast; rfl
                  _ = z.val + 1 := ZMod.val_natCast_of_lt hwrap
              left; omega
            · have hv0 : (z + 1) = 0 := by
                rw [← ZMod.natCast_zmod_val z]
                have : ((z.val : ZMod L) + 1) = ((z.val + 1 : ℕ) : ZMod L) := by push_cast; rfl
                rw [this, show z.val + 1 = L by omega, ZMod.natCast_self]
              left; rw [hv0, ZMod.val_zero]; omega
          · by_cases hz0 : z.val = 0
            · have hz_eq0 : z = 0 := (ZMod.val_eq_zero z).mp hz0
              have hm1 : ((0 : ZMod L) - 1).val = L - 1 := by
                have hcast : ((L - 1 : ℕ) : ZMod L) = (0 : ZMod L) - 1 := by
                  have hadd : ((L - 1 : ℕ) : ZMod L) + 1 = 0 := by
                    have : ((L - 1 : ℕ) : ZMod L) + (1 : ZMod L) = ((L - 1 + 1 : ℕ) : ZMod L) := by push_cast; rfl
                    rw [this, show L - 1 + 1 = L by omega, ZMod.natCast_self]
                  exact eq_sub_of_add_eq hadd
                rw [← hcast]
                exact ZMod.val_natCast_of_lt (by omega)
              right; rw [hz_eq0, hm1]; omega
            · have hv : (z - 1).val = z.val - 1 := by
                have hcast : ((z.val - 1 : ℕ) : ZMod L) = z - 1 := by
                  have hadd : ((z.val - 1 : ℕ) : ZMod L) + 1 = z := by
                    have : ((z.val - 1 : ℕ) : ZMod L) + (1 : ZMod L) = ((z.val - 1 + 1 : ℕ) : ZMod L) := by push_cast; rfl
                    rw [this, show z.val - 1 + 1 = z.val by omega, ZMod.natCast_zmod_val]
                  exact eq_sub_of_add_eq hadd
                rw [← hcast]
                exact ZMod.val_natCast_of_lt (by omega)
              left; omega
        · rcases hnbr with rfl | rfl
          · by_cases hwrap : z.val + 1 < L
            · have hv : (z + 1).val = z.val + 1 := by
                calc (z + 1).val
                    = ((z.val : ZMod L) + (1 : ZMod L)).val := by rw [ZMod.natCast_zmod_val]
                  _ = ((z.val + 1 : ℕ) : ZMod L).val := by push_cast; rfl
                  _ = z.val + 1 := ZMod.val_natCast_of_lt hwrap
              right; omega
            · have hv0 : (z + 1) = 0 := by
                rw [← ZMod.natCast_zmod_val z]
                have : ((z.val : ZMod L) + 1) = ((z.val + 1 : ℕ) : ZMod L) := by push_cast; rfl
                rw [this, show z.val + 1 = L by omega, ZMod.natCast_self]
              left; rw [hv0, ZMod.val_zero]; omega
          · by_cases hz0 : z.val = 0
            · have hz_eq0 : z = 0 := (ZMod.val_eq_zero z).mp hz0
              have hm1 : ((0 : ZMod L) - 1).val = L - 1 := by
                have hcast : ((L - 1 : ℕ) : ZMod L) = (0 : ZMod L) - 1 := by
                  have hadd : ((L - 1 : ℕ) : ZMod L) + 1 = 0 := by
                    have : ((L - 1 : ℕ) : ZMod L) + (1 : ZMod L) = ((L - 1 + 1 : ℕ) : ZMod L) := by push_cast; rfl
                    rw [this, show L - 1 + 1 = L by omega, ZMod.natCast_self]
                  exact eq_sub_of_add_eq hadd
                rw [← hcast]
                exact ZMod.val_natCast_of_lt (by omega)
              right; rw [hz_eq0, hm1]; omega
            · have hv : (z - 1).val = z.val - 1 := by
                have hcast : ((z.val - 1 : ℕ) : ZMod L) = z - 1 := by
                  have hadd : ((z.val - 1 : ℕ) : ZMod L) + 1 = z := by
                    have : ((z.val - 1 : ℕ) : ZMod L) + (1 : ZMod L) = ((z.val - 1 + 1 : ℕ) : ZMod L) := by push_cast; rfl
                    rw [this, show z.val - 1 + 1 = z.val by omega, ZMod.natCast_zmod_val]
                  exact eq_sub_of_add_eq hadd
                rw [← hcast]
                exact ZMod.val_natCast_of_lt (by omega)
              right; omega
  have hball_agree : ∀ y : ZMod L, graphBall ringNbr (D - 1) 0 y → AD y = W y := by
    intro y hy
    apply hagree_neD y
    intro hyD
    have hvalD : y.val = D := by rw [hyD, hD_val]
    rcases hball_bounds (D - 1) y hy with hlo | hhi
    · omega
    · omega
  have hcone :=
    (matched_local_gauge_discrete_lightcone_indistinguishability
      ringNbr step hlocal AD W s s 0 (D - 1) hball_agree (fun _ _ => rfl)).2
  exact ⟨hsum_AD, hsum_W, ⟨h0_AD, h0_W⟩, hint, ⟨hADD, hWD, hneq⟩, hball_agree, hcone⟩

-- ============================================================================
-- 9. FAILURE THEOREM 5: Refined-Block Spatial Compression Lower Bound
--    (Exact Counting Identity & Cap Inversion for Active L0 Block Counts)
-- ============================================================================

/-- 9. **Failure Theorem 5 — Refined-Block Active-DOF Accounting & Compression Ceiling.**
Scope note: Here `m` denotes the exact number of coarse blocks refined to fine `L0` resolution
(`0 ≤ m ≤ N_B`) on an octree of `N_B ≥ 1` blocks of width `b ≥ 2`. The empirical mapping from
nonlocal rewiring probability `p` to refined-block count `m(p)` under a gradient/velocity
adaptation estimator is measured separately in experiments (`MS-4` / `MS-4B` Gate 4B).
(a) Exact identity: `activeDofFrac N_B m₁ b = (m₁ / N_B) + (1 - m₁ / N_B) / b³`;
(b) **Strict Monotonicity:** Refining even one additional block (`m₁ < m₂`) strictly
increases active DOF: `activeDofFrac N_B m₁ b < activeDofFrac N_B m₂ b`;
(c) **Compression Ceiling:** `m₁ / N_B ≤ activeDofFrac N_B m₁ b ≤ 1`, full refinement collapses
compression completely (`activeDofFrac N_B N_B b = 1`), and achieving active DOF `≤ θ_cap`
requires `m₁ / N_B ≤ (θ_cap - 1 / b³) / (1 - 1 / b³)`. -/
theorem nonlocal_rewiring_compression_lower_bound
    {N_B m₁ m₂ b : ℕ} {θ_cap : ℝ}
    (hNB : 1 ≤ N_B) (hb : 2 ≤ b) (hm1 : m₁ ≤ N_B) :
    (activeDofFrac N_B m₁ b =
      (m₁ : ℝ) / (N_B : ℝ) + (1 - (m₁ : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3) ∧
    (m₁ < m₂ → activeDofFrac N_B m₁ b < activeDofFrac N_B m₂ b) ∧
    ((m₁ : ℝ) / (N_B : ℝ) ≤ activeDofFrac N_B m₁ b ∧ activeDofFrac N_B m₁ b ≤ 1) ∧
    (activeDofFrac N_B N_B b = 1) ∧
    (activeDofFrac N_B m₁ b ≤ θ_cap →
      (m₁ : ℝ) / (N_B : ℝ) ≤ (θ_cap - 1 / (b : ℝ) ^ 3) / (1 - 1 / (b : ℝ) ^ 3)) := by
  have hNBpos : (0 : ℝ) < (N_B : ℝ) := Nat.cast_pos.mpr (by omega)
  have hbpos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr (by omega)
  have hb3pos : (0 : ℝ) < (b : ℝ) ^ 3 := pow_pos hbpos 3
  have hb3gt1 : (1 : ℝ) < (b : ℝ) ^ 3 := by
    have h2 : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
    have hsq : (4 : ℝ) ≤ (b : ℝ) ^ 2 := by nlinarith
    have hcub : (8 : ℝ) ≤ (b : ℝ) ^ 3 := by
      have : (b : ℝ) ^ 3 = (b : ℝ) * (b : ℝ) ^ 2 := by ring
      nlinarith
    linarith
  have hid : ∀ m : ℕ, activeDofFrac N_B m b =
      (m : ℝ) / (N_B : ℝ) + (1 - (m : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3 := fun m => by
    unfold activeDofFrac
    field_simp [hNBpos.ne', hb3pos.ne']
  have hmono : m₁ < m₂ → activeDofFrac N_B m₁ b < activeDofFrac N_B m₂ b := by
    intro hlt
    rw [hid m₁, hid m₂]
    have hm_lt : (m₁ : ℝ) / (N_B : ℝ) < (m₂ : ℝ) / (N_B : ℝ) :=
      div_lt_div_of_pos_right (Nat.cast_lt.mpr hlt) hNBpos
    have hfactor : 0 < 1 - 1 / (b : ℝ) ^ 3 := by
      have : 1 / (b : ℝ) ^ 3 < 1 := (div_lt_one hb3pos).mpr hb3gt1
      linarith
    have hr1 : (m₁ : ℝ) / (N_B : ℝ) + (1 - (m₁ : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3 =
        1 / (b : ℝ) ^ 3 + ((m₁ : ℝ) / (N_B : ℝ)) * (1 - 1 / (b : ℝ) ^ 3) := by ring
    have hr2 : (m₂ : ℝ) / (N_B : ℝ) + (1 - (m₂ : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3 =
        1 / (b : ℝ) ^ 3 + ((m₂ : ℝ) / (N_B : ℝ)) * (1 - 1 / (b : ℝ) ^ 3) := by ring
    rw [hr1, hr2]
    nlinarith
  have hbounds : (m₁ : ℝ) / (N_B : ℝ) ≤ activeDofFrac N_B m₁ b ∧ activeDofFrac N_B m₁ b ≤ 1 := by
    rw [hid m₁]
    have hle1 : (m₁ : ℝ) / (N_B : ℝ) ≤ 1 := (div_le_one hNBpos).mpr (Nat.cast_le.mpr hm1)
    have h1m_nn : 0 ≤ 1 - (m₁ : ℝ) / (N_B : ℝ) := by linarith
    have hdiv_le : (1 - (m₁ : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3 ≤ 1 - (m₁ : ℝ) / (N_B : ℝ) := by
      rw [div_le_iff₀ hb3pos]
      nlinarith
    exact ⟨by linarith [div_nonneg h1m_nn hb3pos.le], by linarith⟩
  have hfull : activeDofFrac N_B N_B b = 1 := by
    unfold activeDofFrac
    field_simp [hNBpos.ne', hb3pos.ne']
    ring
  have hcap : activeDofFrac N_B m₁ b ≤ θ_cap →
      (m₁ : ℝ) / (N_B : ℝ) ≤ (θ_cap - 1 / (b : ℝ) ^ 3) / (1 - 1 / (b : ℝ) ^ 3) := by
    intro hle
    rw [hid m₁] at hle
    have hfactor : 0 < 1 - 1 / (b : ℝ) ^ 3 := by
      have : 1 / (b : ℝ) ^ 3 < 1 := (div_lt_one hb3pos).mpr hb3gt1
      linarith
    rw [le_div_iff₀ hfactor]
    have hr : (m₁ : ℝ) / (N_B : ℝ) + (1 - (m₁ : ℝ) / (N_B : ℝ)) / (b : ℝ) ^ 3 =
        1 / (b : ℝ) ^ 3 + ((m₁ : ℝ) / (N_B : ℝ)) * (1 - 1 / (b : ℝ) ^ 3) := by ring
    linarith
  exact ⟨hid m₁, hmono, hbounds, hfull, hcap⟩

-- ============================================================================
-- 10. FOUNDATION BRIDGE: CLR Survival Wall, Strict Quadratic Bessel Stiffness
--     Collapse, & Module 92 Kirchhoff Anchor for MS-5
-- ============================================================================

/-- 10. **Direct `Foundation` Bridge for Failure/Success Theorems & `MS-5`.**
Anchors the analytical failure/success spine directly to `Foundation.Rung0` (`Bessel.I0`,
`clrDrift`) and `Foundation.Rung2` (`alignedCliffordCLR_U1_existsUnique_iff`,
`kirchhoffSeriesConductance`):
(a) `alignedCliffordCLR_U1 η r c K = clrDrift η r c K` identically;
(b) `0 < K → log(I₀(K)) < K² / 4` (strictly tightening the restoring stiffness collapse law);
(c) For `r > 4`, positive equilibrium exists iff `4 < c * r` (for `c > 0`), and every
sub-critical alignment `c ≤ 4 / r` forces strictly negative tearing drift; and
(d) Explicit definition unfolding of Module 92 `kirchhoffSeriesConductance` for `b ≥ 1`. -/
theorem foundation_clr_survival_wall_and_ms5_bridge
    {η r c K J_eq eps : ℝ} {b : ℕ}
    (hη : 0 < η) (hr : 4 < r) (hK : 0 < K) (hb : 1 ≤ b) :
    alignedCliffordCLR_U1 η r c K = clrDrift η r c K ∧
    Real.log (I0 K) < K ^ 2 / 4 ∧
    (0 < c → ((∃! K_eq, 0 < K_eq ∧ alignedCliffordCLR_U1 η r c K_eq = 0) ↔ 4 < c * r)) ∧
    (c ≤ 4 / r → alignedCliffordCLR_U1 η r c K < 0) ∧
    kirchhoffSeriesConductance J_eq (eps * J_eq) b =
      (((b : ℝ) - 1) / J_eq + 1 / (eps * J_eq))⁻¹ := by
  have hr_pos : 0 < r := by linarith
  refine ⟨alignedCliffordCLR_U1_eq_clrDrift η r c K, log_I0_lt_sq_div_four_of_pos hK,
    fun hc => alignedCliffordCLR_U1_existsUnique_iff hη hr_pos hc, ?_, ?_⟩
  · intro hcle
    unfold alignedCliffordCLR_U1
    have hR_pos : 0 < R_U1 K := R_U1_pos_of_pos hK
    have hR_lt : R_U1 K < K / 2 := R_U1_lt_half_of_pos hK
    have hle1 : c * R_U1 K ≤ (4 / r) * R_U1 K := mul_le_mul_of_nonneg_right hcle hR_pos.le
    have hlt2 : (4 / r) * R_U1 K < (4 / r) * (K / 2) :=
      mul_lt_mul_of_pos_left hR_lt (div_pos (by norm_num) hr_pos)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · unfold kirchhoffSeriesConductance
    rw [Nat.cast_sub hb, Nat.cast_one]

end
end Platonic.MultiscaleFailureSuccessHandoff
