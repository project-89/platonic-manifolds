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

namespace Platonic.InertialWaveHandoff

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

/-- Helper: closed-form centered coordinate sum of squares on `Fin b`:
`∑ j : Fin b, ((j : ℝ) - ((b : ℝ) - 1) / 2)^2 = b * (b^2 - 1) / 12`. -/
lemma centered_fin_sum_sq (b : ℕ) :
    ∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2) ^ 2 =
      (b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12 := by
  induction b with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc]
    have hshift :
        ∑ i : Fin n, ((i.1 : ℝ) - (((n + 1 : ℕ) : ℝ) - 1) / 2) ^ 2 =
        (∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) ^ 2) -
        (∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2)) +
        (n : ℝ) / 4 := by
      have hexp :
          ∀ i : Fin n,
            ((i.1 : ℝ) - (((n + 1 : ℕ) : ℝ) - 1) / 2) ^ 2 =
            ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) ^ 2 -
            ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) + (1 / 4 : ℝ) := by
        intro i
        push_cast
        ring
      calc
        ∑ i : Fin n, ((i.1 : ℝ) - (((n + 1 : ℕ) : ℝ) - 1) / 2) ^ 2
            = ∑ i : Fin n, (((i.1 : ℝ) - ((n : ℝ) - 1) / 2) ^ 2 -
                ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) + (1 / 4 : ℝ)) :=
              Finset.sum_congr rfl fun i _ => hexp i
        _ = (∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) ^ 2) -
            (∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2)) +
            (∑ _i : Fin n, (1 / 4 : ℝ)) := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
        _ = _ := by
              simp [Finset.sum_const, nsmul_eq_mul]
              ring
    have hmean0 : ∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) = 0 := by
      have hpair : 2 * ∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) = 0 := by
        have hrev :
            ∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2) =
            ∑ i : Fin n, (((Fin.rev i).1 : ℝ) - ((n : ℝ) - 1) / 2) :=
          (Equiv.sum_comp (Fin.revPerm (n := n)) (fun i : Fin n => ((i.1 : ℝ) - ((n : ℝ) - 1) / 2))).symm
        calc
          2 * ∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2)
              = (∑ i : Fin n, ((i.1 : ℝ) - ((n : ℝ) - 1) / 2)) +
                (∑ i : Fin n, (((Fin.rev i).1 : ℝ) - ((n : ℝ) - 1) / 2)) := by
                  rw [two_mul, ← hrev]
          _ = ∑ i : Fin n, (((i.1 : ℝ) - ((n : ℝ) - 1) / 2) +
                (((Fin.rev i).1 : ℝ) - ((n : ℝ) - 1) / 2)) := (Finset.sum_add_distrib).symm
          _ = ∑ _i : Fin n, (0 : ℝ) := by
                refine Finset.sum_congr rfl fun i _ => ?_
                have hri : ((Fin.rev i).1 : ℝ) = (n : ℝ) - 1 - (i.1 : ℝ) := by
                  have hlt : i.1 < n := i.2
                  have hnat : (Fin.rev i).1 + i.1 + 1 = n := by
                    simp [Fin.val_rev]; omega
                  have hcast : ((Fin.rev i).1 : ℝ) + (i.1 : ℝ) + 1 = (n : ℝ) := by
                    exact_mod_cast hnat
                  linarith
                rw [hri]; ring
          _ = 0 := by simp
      linarith
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [hshift, ih, hmean0]
    push_cast
    ring

/-- Helper: centered coordinates on `Fin b` have exact zero sum. -/
lemma centered_fin_sum_zero (b : ℕ) :
    ∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2) = 0 := by
  have hpair : 2 * ∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2) = 0 := by
    have hrev :
        ∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2) =
        ∑ j : Fin b, (((Fin.rev j).1 : ℝ) - ((b : ℝ) - 1) / 2) :=
      (Equiv.sum_comp (Fin.revPerm (n := b)) (fun j : Fin b => ((j.1 : ℝ) - ((b : ℝ) - 1) / 2))).symm
    calc
      2 * ∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2)
          = (∑ j : Fin b, ((j.1 : ℝ) - ((b : ℝ) - 1) / 2)) +
            (∑ j : Fin b, (((Fin.rev j).1 : ℝ) - ((b : ℝ) - 1) / 2)) := by
              rw [two_mul, ← hrev]
      _ = ∑ j : Fin b, (((j.1 : ℝ) - ((b : ℝ) - 1) / 2) +
            (((Fin.rev j).1 : ℝ) - ((b : ℝ) - 1) / 2)) := (Finset.sum_add_distrib).symm
      _ = ∑ _j : Fin b, (0 : ℝ) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            have hnat : (Fin.rev j).1 + j.1 + 1 = b := by
              have := j.2
              simp [Fin.val_rev]; omega
            have hcast : ((Fin.rev j).1 : ℝ) + (j.1 : ℝ) + 1 = (b : ℝ) := by
              exact_mod_cast hnat
            linarith
      _ = 0 := by simp
  linarith

/-- 1. Exact Inertial Living Free-Capital Lyapunov Balance & Undamped Hamiltonian Limit.
On any finite oscillator graph `(V, E)` with edge potential `J` (`J' = R`), mass `m > 0`,
damping `γ ≥ 0`, CLR rate `η ≥ 0`, and coordination `r > 0`, the coupled autonomous inertial
living dynamics `(θ, v, K)` satisfy exact elastic cancellation in the inertial free-capital
functional `L(t) = F(θ(t), K(t)) - (m/2) ∑ v_i(t)^2`:
`L'(t) = γ ∑ v_i(t)^2 + η ∑ (R(K_e) cos Δθ_e - 2 K_e / r)^2 ≥ 0`,
reducing to exact total energy conservation `L'(t) = 0` when `γ = 0` and `η = 0`. -/
theorem inertial_living_lyapunov_free_capital_balance
    {V E : Type*} [Fintype V] [Fintype E] [DecidableEq V]
    (src dst : E → V)
    (J R : ℝ → ℝ) (hJ : ∀ x, HasDerivAt J (R x) x)
    {m γ η r t : ℝ} (hm : 0 < m) (hγ : 0 ≤ γ) (hη : 0 ≤ η)
    (θ v : V → ℝ → ℝ) (K : E → ℝ → ℝ)
    (hθ : ∀ i, HasDerivAt (θ i) (v i t) t)
    (hv : ∀ i, HasDerivAt (v i)
      (((∑ e : E, if src e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        (∑ e : E, if dst e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        γ * v i t) / m) t)
    (hK : ∀ e, HasDerivAt (K e)
      (η * (R (K e t) * Real.cos (θ (dst e) t - θ (src e) t) - 2 * K e t / r)) t) :
    let F : ℝ → ℝ := fun s =>
      ∑ e : E, (J (K e s) * Real.cos (θ (dst e) s - θ (src e) s) - (K e s) ^ 2 / r)
    let Tkin : ℝ → ℝ := fun s => (m / 2) * ∑ i : V, (v i s) ^ 2
    let L : ℝ → ℝ := fun s => F s - Tkin s
    let g_clr : E → ℝ := fun e => R (K e t) * Real.cos (θ (dst e) t - θ (src e) t) - 2 * K e t / r
    let diss : ℝ := γ * (∑ i : V, (v i t) ^ 2) + η * (∑ e : E, (g_clr e) ^ 2)
    HasDerivAt L diss t ∧
    0 ≤ diss ∧
    (γ = 0 → η = 0 → HasDerivAt L 0 t) := by
  intro F Tkin L g_clr diss
  have hm_ne : m ≠ 0 := hm.ne'
  -- Derivative of F
  have hF_edge : ∀ e : E, HasDerivAt
      (fun s => J (K e s) * Real.cos (θ (dst e) s - θ (src e) s) - (K e s) ^ 2 / r)
      (η * (g_clr e) ^ 2 -
        J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) t := by
    intro e
    have hJK : HasDerivAt (fun s => J (K e s)) (R (K e t) * (η * g_clr e)) t :=
      (hJ (K e t)).comp t (hK e)
    have hdiff : HasDerivAt (fun s => θ (dst e) s - θ (src e) s) (v (dst e) t - v (src e) t) t :=
      (hθ (dst e)).sub (hθ (src e))
    have hcos : HasDerivAt (fun s => Real.cos (θ (dst e) s - θ (src e) s))
        (-Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) t :=
      (Real.hasDerivAt_cos _).comp t hdiff
    have hprod := hJK.mul hcos
    have hsq : HasDerivAt (fun s => (K e s) ^ 2 / r)
        ((2 * (K e t) ^ (2 - 1) * (η * g_clr e)) / r) t :=
      ((hK e).pow 2).div_const r
    have hsub := hprod.sub hsq
    convert hsub using 1
    simp only [g_clr]
    ring
  have hF : HasDerivAt F
      ((∑ e : E, η * (g_clr e) ^ 2) -
       (∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t))) t := by
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun e _ => hF_edge e
    simpa [F, Finset.sum_sub_distrib] using hsum
  -- Derivative of Tkin
  have hT_site : ∀ i : V, HasDerivAt (fun s => (v i s) ^ 2)
      (2 * v i t * (((∑ e : E, if src e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        (∑ e : E, if dst e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        γ * v i t) / m)) t := by
    intro i
    have hp := (hv i).pow 2
    convert hp using 1
    ring
  have hT : HasDerivAt Tkin
      ((∑ i : V, v i t * (∑ e : E, if src e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) -
       (∑ i : V, v i t * (∑ e : E, if dst e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) -
       γ * (∑ i : V, (v i t) ^ 2)) t := by
    have hsum := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hT_site i).const_mul (m / 2)
    convert hsum using 1
    rw [Finset.mul_sum (a := γ), ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    field_simp [hm_ne]
  -- Exact graph incidence identity: elastic power cancels identically!
  have hinc_src :
      (∑ i : V, v i t * (∑ e : E, if src e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) =
      ∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t := by
    calc
      ∑ i : V, v i t * (∑ e : E, if src e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)
          = ∑ i : V, ∑ e : E, if src e = i then v i t * (J (K e t) * Real.sin (θ (dst e) t - θ (src e) t)) else 0 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
      _ = ∑ e : E, ∑ i : V, if src e = i then v i t * (J (K e t) * Real.sin (θ (dst e) t - θ (src e) t)) else 0 :=
            Finset.sum_comm
      _ = ∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t := by
            refine Finset.sum_congr rfl fun e _ => ?_
            simp [mul_comm]
  have hinc_dst :
      (∑ i : V, v i t * (∑ e : E, if dst e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) =
      ∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t := by
    calc
      ∑ i : V, v i t * (∑ e : E, if dst e = i then J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)
          = ∑ i : V, ∑ e : E, if dst e = i then v i t * (J (K e t) * Real.sin (θ (dst e) t - θ (src e) t)) else 0 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
      _ = ∑ e : E, ∑ i : V, if dst e = i then v i t * (J (K e t) * Real.sin (θ (dst e) t - θ (src e) t)) else 0 :=
            Finset.sum_comm
      _ = ∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t := by
            refine Finset.sum_congr rfl fun e _ => ?_
            simp [mul_comm]
  have hL : HasDerivAt L diss t := by
    have hsub := hF.sub hT
    convert hsub using 1
    rw [hinc_src, hinc_dst]
    have hcomb :
        (∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) =
        (∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t) -
        (∑ e : E, J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => by ring
    rw [hcomb, ← Finset.mul_sum]
    simp only [diss]
    ring
  have hdiss_nonneg : 0 ≤ diss := by
    have hv2 : 0 ≤ ∑ i : V, (v i t) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    have hg2 : 0 ≤ ∑ e : E, (g_clr e) ^ 2 := Finset.sum_nonneg fun e _ => sq_nonneg _
    exact add_nonneg (mul_nonneg hγ hv2) (mul_nonneg hη hg2)
  refine ⟨hL, hdiss_nonneg, ?_⟩
  intro hγ0 hη0
  have hd0 : diss = 0 := by simp [diss, hγ0, hη0]
  rwa [hd0] at hL

/-- 2. Exact Block Momentum Conservation & Orthogonal Kinetic Energy Pythagorean Decomposition.
For any nonempty block `S` of equal-mass oscillators (`m > 0`) with mean velocity `V_S`,
total block momentum equals `(|S| m) V_S` and total kinetic energy decomposes orthogonally
into macro-kinetic energy plus strictly nonnegative internal wave kinetic energy. -/
theorem block_momentum_conservation_and_kinetic_pythagorean
    {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {m : ℝ} (hm : 0 < m) (v : ι → ℝ) :
    let n : ℝ := (S.card : ℝ)
    let V_S : ℝ := (1 / n) * ∑ i ∈ S, v i
    (∑ i ∈ S, m * v i = (n * m) * V_S) ∧
    ((m / 2) * ∑ i ∈ S, (v i) ^ 2 =
      ((n * m) / 2) * V_S ^ 2 + (m / 2) * ∑ i ∈ S, (v i - V_S) ^ 2) ∧
    (((n * m) / 2) * V_S ^ 2 ≤ (m / 2) * ∑ i ∈ S, (v i) ^ 2) ∧
    (((m / 2) * ∑ i ∈ S, (v i) ^ 2 = ((n * m) / 2) * V_S ^ 2) ↔ ∀ i ∈ S, v i = V_S) := by
  intro n V_S
  have hn_pos : 0 < n := by
    change (0 : ℝ) < (S.card : ℝ)
    exact_mod_cast hS.card_pos
  have hn_ne : n ≠ 0 := hn_pos.ne'
  have hsum_v : ∑ i ∈ S, v i = n * V_S := by
    simp only [V_S]
    field_simp [hn_ne]
  have hmom : ∑ i ∈ S, m * v i = (n * m) * V_S := by
    rw [← Finset.mul_sum, hsum_v]; ring
  have hpyth : ∑ i ∈ S, (v i) ^ 2 = n * V_S ^ 2 + ∑ i ∈ S, (v i - V_S) ^ 2 := by
    have hexp : ∑ i ∈ S, (v i - V_S) ^ 2 =
        (∑ i ∈ S, (v i) ^ 2) - 2 * V_S * (∑ i ∈ S, v i) + n * V_S ^ 2 := by
      calc
        ∑ i ∈ S, (v i - V_S) ^ 2
            = ∑ i ∈ S, ((v i) ^ 2 - 2 * V_S * v i + V_S ^ 2) :=
              Finset.sum_congr rfl fun i _ => by ring
        _ = (∑ i ∈ S, (v i) ^ 2) - (∑ i ∈ S, 2 * V_S * v i) + (∑ _i ∈ S, V_S ^ 2) := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
        _ = (∑ i ∈ S, (v i) ^ 2) - 2 * V_S * (∑ i ∈ S, v i) + n * V_S ^ 2 := by
              rw [← Finset.mul_sum]
              simp [n, Finset.sum_const, nsmul_eq_mul]
    rw [hsum_v] at hexp
    linarith
  have hkin : (m / 2) * ∑ i ∈ S, (v i) ^ 2 =
      ((n * m) / 2) * V_S ^ 2 + (m / 2) * ∑ i ∈ S, (v i - V_S) ^ 2 := by
    rw [hpyth]; ring
  have hvar_nonneg : 0 ≤ ∑ i ∈ S, (v i - V_S) ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg _
  refine ⟨hmom, hkin, by nlinarith, ?_⟩
  constructor
  · intro heq
    have hzero : (m / 2) * ∑ i ∈ S, (v i - V_S) ^ 2 = 0 := by linarith
    have hsum0 : ∑ i ∈ S, (v i - V_S) ^ 2 = 0 :=
      (mul_eq_zero.mp hzero).resolve_left (by positivity)
    intro i hi
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hsum0 i hi
    linarith [sq_eq_zero_iff.mp hi0]
  · intro hall
    rw [hkin]
    have h0 : ∑ i ∈ S, (v i - V_S) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i hi => by simp [hall i hi]
    rw [h0]; ring

/-- 3. Linear Travelling-Wave Ramp Exact Discrete Harmonic BVP Recovery & 3-Way Error Hierarchy.
For any block width `b ≥ 2`, stiffness `K > 0`, mass `m > 0`, coarse state `(Θ₀, V₀)`, phase
slope `g`, and velocity slope `s`, proves that ANY discrete field `u : Fin b → ℝ` satisfying the
1D discrete harmonic interior + boundary-value equations with exterior boundary data
`L_bdry = Θ₀ - g * ((b + 1) / 2)` and `R_bdry = Θ₀ + g * ((b + 1) / 2)` uniquely recovers the
exact true ramp `u = θ_true` (and identically `w = v_true` for harmonic velocity reconstruction),
conserves exact block means `(Θ₀, V₀)`, and achieves the strict 3-way mismatch energy hierarchy
`0 = E_err u w < E_err u (fun _ => V₀) < E_err (fun _ => Θ₀) (fun _ => V₀)` when `g ≠ 0, s ≠ 0`. -/
theorem linear_wave_ramp_exact_kirchhoff_recovery_and_rigid_excess
    {b : ℕ} (hb : 2 ≤ b) {K m Θ₀ V₀ g s : ℝ} (hK : 0 < K) (hm : 0 < m)
    (u w : Fin b → ℝ)
    (hu_l : 2 * u ⟨0, by omega⟩ - (Θ₀ - g * (((b : ℝ) + 1) / 2)) - u ⟨1, by omega⟩ = 0)
    (hu_int : ∀ j : Fin b, 0 < j.1 → ∀ h1 : j.1 + 1 < b,
      2 * u j - u ⟨j.1 - 1, by have := j.2; omega⟩ - u ⟨j.1 + 1, h1⟩ = 0)
    (hu_r : 2 * u ⟨b - 1, by omega⟩ - u ⟨b - 2, by omega⟩ - (Θ₀ + g * (((b : ℝ) + 1) / 2)) = 0)
    (hw_l : 2 * w ⟨0, by omega⟩ - (V₀ - s * (((b : ℝ) + 1) / 2)) - w ⟨1, by omega⟩ = 0)
    (hw_int : ∀ j : Fin b, 0 < j.1 → ∀ h1 : j.1 + 1 < b,
      2 * w j - w ⟨j.1 - 1, by have := j.2; omega⟩ - w ⟨j.1 + 1, h1⟩ = 0)
    (hw_r : 2 * w ⟨b - 1, by omega⟩ - w ⟨b - 2, by omega⟩ - (V₀ + s * (((b : ℝ) + 1) / 2)) = 0) :
    let x : Fin b → ℝ := fun j => (j.1 : ℝ) - ((b : ℝ) - 1) / 2
    let θ_true : Fin b → ℝ := fun j => Θ₀ + g * x j
    let v_true : Fin b → ℝ := fun j => V₀ + s * x j
    let E_err : (Fin b → ℝ) → (Fin b → ℝ) → ℝ := fun θ_l v_l =>
      (K / 2) * (∑ j : Fin (b - 1),
        (((θ_l ⟨j.1 + 1, by have := j.2; omega⟩ - θ_true ⟨j.1 + 1, by have := j.2; omega⟩) -
          (θ_l ⟨j.1, by have := j.2; omega⟩ - θ_true ⟨j.1, by have := j.2; omega⟩)) ^ 2)) +
      (m / 2) * (∑ j : Fin b, (v_l j - v_true j) ^ 2)
    (∀ j : Fin b, u j = θ_true j) ∧
    (∀ j : Fin b, w j = v_true j) ∧
    ((1 / (b : ℝ)) * ∑ j : Fin b, u j = Θ₀) ∧
    ((1 / (b : ℝ)) * ∑ j : Fin b, w j = V₀) ∧
    E_err u w = 0 ∧
    E_err u (fun _ => V₀) = (m / 2) * s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) ∧
    E_err (fun _ => Θ₀) (fun _ => V₀) =
      (K / 2) * (((b : ℝ) - 1) * g ^ 2) +
      (m / 2) * s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) ∧
    (g ≠ 0 → s ≠ 0 →
      E_err u w < E_err u (fun _ => V₀) ∧
      E_err u (fun _ => V₀) < E_err (fun _ => Θ₀) (fun _ => V₀)) := by
  intro x θ_true v_true E_err
  -- Discrete 1D harmonic BVP uniqueness helper: constant first differences force exact linear ramp
  have hbvp : ∀ (f : Fin b → ℝ) (c0 sl : ℝ),
      (2 * f ⟨0, by omega⟩ - (c0 - sl * (((b : ℝ) + 1) / 2)) - f ⟨1, by omega⟩ = 0) →
      (∀ j : Fin b, 0 < j.1 → ∀ h1 : j.1 + 1 < b,
        2 * f j - f ⟨j.1 - 1, by have := j.2; omega⟩ - f ⟨j.1 + 1, h1⟩ = 0) →
      (2 * f ⟨b - 1, by omega⟩ - f ⟨b - 2, by omega⟩ - (c0 + sl * (((b : ℝ) + 1) / 2)) = 0) →
      ∀ j : Fin b, f j = c0 + sl * x j := by
    intro f c0 sl hfl hfint hfr
    set L := c0 - sl * (((b : ℝ) + 1) / 2)
    set R := c0 + sl * (((b : ℝ) + 1) / 2)
    set d := f ⟨0, by omega⟩ - L
    have hstep : ∀ k : ℕ, (hk : k < b) → f ⟨k, hk⟩ = L + ((k : ℝ) + 1) * d := by
      intro k
      induction k using Nat.strong_induction_on with
      | _ k ih =>
        intro hk
        match k with
        | 0 =>
          dsimp [d]
          ring
        | 1 =>
          dsimp [d]
          push_cast
          linarith [hfl]
        | n + 2 =>
          have h1 := ih (n + 1) (by omega) (by omega)
          have h0 := ih n (by omega) (by omega)
          have hpos : 0 < (⟨n + 1, by omega⟩ : Fin b).1 := Nat.succ_pos n
          have hlt : (⟨n + 1, by omega⟩ : Fin b).1 + 1 < b := hk
          have hint := hfint ⟨n + 1, by omega⟩ hpos hlt
          have heq1 : (⟨(⟨n + 1, by omega⟩ : Fin b).1 - 1, by omega⟩ : Fin b) = ⟨n, by omega⟩ := by
            ext; simp
          rw [heq1] at hint
          push_cast at h1 h0 ⊢
          linarith
    have hb1 : f ⟨b - 1, by omega⟩ = L + (b : ℝ) * d := by
      have h := hstep (b - 1) (by omega)
      have hc : ((b - 1 : ℕ) : ℝ) = (b : ℝ) - 1 := by
        rw [Nat.cast_sub (le_trans (by norm_num) hb)]; simp
      rw [hc] at h
      linarith
    have hb2 : f ⟨b - 2, by omega⟩ = L + ((b : ℝ) - 1) * d := by
      have h := hstep (b - 2) (by omega)
      have hc : ((b - 2 : ℕ) : ℝ) = (b : ℝ) - 2 := by
        rw [Nat.cast_sub hb]; simp
      rw [hc] at h
      linarith
    have hd_eq : d = sl := by
      have hbp1 : (0 : ℝ) < (b : ℝ) + 1 := by
        have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
        linarith
      have hmul : ((b : ℝ) + 1) * (d - sl) = 0 := by
        dsimp [L, R] at hb1 hb2 hfr
        linarith
      have hzero : d - sl = 0 := (mul_eq_zero.mp hmul).resolve_left hbp1.ne'
      linarith
    intro j
    have hj := hstep j.1 j.2
    rw [hd_eq] at hj
    dsimp [L, x] at hj ⊢
    linarith
  have hu_eq : ∀ j : Fin b, u j = θ_true j := hbvp u Θ₀ g hu_l hu_int hu_r
  have hw_eq : ∀ j : Fin b, w j = v_true j := hbvp w V₀ s hw_l hw_int hw_r
  have hu_fun : u = θ_true := funext hu_eq
  have hw_fun : w = v_true := funext hw_eq
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 0 < 2) hb)
  have hb_ne : (b : ℝ) ≠ 0 := hb_pos.ne'
  have hmean_θ : (1 / (b : ℝ)) * ∑ j : Fin b, θ_true j = Θ₀ := by
    have hsum : ∑ j : Fin b, θ_true j = (b : ℝ) * Θ₀ := by
      simp only [θ_true, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, x, centered_fin_sum_zero, mul_zero,
        add_zero]
    rw [hsum]; field_simp [hb_ne]
  have hmean_v : (1 / (b : ℝ)) * ∑ j : Fin b, v_true j = V₀ := by
    have hsum : ∑ j : Fin b, v_true j = (b : ℝ) * V₀ := by
      simp only [v_true, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, x, centered_fin_sum_zero, mul_zero,
        add_zero]
    rw [hsum]; field_simp [hb_ne]
  have hE0 : E_err θ_true v_true = 0 := by
    simp [E_err]
  have hkin_sum : ∑ j : Fin b, (V₀ - v_true j) ^ 2 =
      s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) := by
    have hrew : ∀ j : Fin b, (V₀ - v_true j) ^ 2 = s ^ 2 * (x j) ^ 2 := by
      intro j; simp only [v_true]; ring
    calc
      ∑ j : Fin b, (V₀ - v_true j) ^ 2 = ∑ j : Fin b, s ^ 2 * (x j) ^ 2 :=
        Finset.sum_congr rfl fun j _ => hrew j
      _ = s ^ 2 * ∑ j : Fin b, (x j) ^ 2 := (Finset.mul_sum _ _ _).symm
      _ = s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) := by rw [centered_fin_sum_sq b]
  have hEpos : E_err θ_true (fun _ => V₀) =
      (m / 2) * s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) := by
    simp only [E_err, sub_self, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero, mul_zero,
      zero_add, hkin_sum]
    ring
  have hel_sum :
      ∑ j : Fin (b - 1),
        (((Θ₀ - θ_true ⟨j.1 + 1, by have := j.2; omega⟩) - (Θ₀ - θ_true ⟨j.1, by have := j.2; omega⟩)) ^ 2) =
      ((b : ℝ) - 1) * g ^ 2 := by
    have hstep : ∀ j : Fin (b - 1),
        ((Θ₀ - θ_true ⟨j.1 + 1, by have := j.2; omega⟩) - (Θ₀ - θ_true ⟨j.1, by have := j.2; omega⟩)) ^ 2 = g ^ 2 := by
      intro j
      simp only [θ_true, x]
      push_cast
      ring
    calc
      ∑ j : Fin (b - 1),
          (((Θ₀ - θ_true ⟨j.1 + 1, by have := j.2; omega⟩) - (Θ₀ - θ_true ⟨j.1, by have := j.2; omega⟩)) ^ 2)
          = ∑ _j : Fin (b - 1), g ^ 2 := Finset.sum_congr rfl fun j _ => hstep j
      _ = ((b - 1 : ℕ) : ℝ) * g ^ 2 := by
            simp [Finset.sum_const, nsmul_eq_mul]
      _ = ((b : ℝ) - 1) * g ^ 2 := by
            rw [Nat.cast_sub (le_trans (by norm_num) hb)]; simp
  have hErig : E_err (fun _ => Θ₀) (fun _ => V₀) =
      (K / 2) * (((b : ℝ) - 1) * g ^ 2) +
      (m / 2) * s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) := by
    simp only [E_err, hel_sum, hkin_sum]
    ring
  rw [hu_fun, hw_fun]
  refine ⟨fun _ => rfl, fun _ => rfl, hmean_θ, hmean_v, hE0, hEpos, hErig, ?_⟩
  intro hg hs
  have hb_ge2 : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
  have hb_term : 0 < (b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12 := by nlinarith
  have hg2 : 0 < g ^ 2 := sq_pos_of_ne_zero hg
  have hs2 : 0 < s ^ 2 := sq_pos_of_ne_zero hs
  have hpos_kin : 0 < (m / 2) * s ^ 2 * ((b : ℝ) * ((b : ℝ) ^ 2 - 1) / 12) := by positivity
  have hpos_el : 0 < (K / 2) * (((b : ℝ) - 1) * g ^ 2) := by
    have : 0 < (b : ℝ) - 1 := by linarith
    positivity
  rw [hE0, hEpos, hErig]
  exact ⟨hpos_kin, by linarith⟩

/-- 4. Exact Underdamped Wave-Mode Solution, Energy Balance & `κ`-Independent Envelope Persistence.
For any mass `m > 0`, mode stiffness `κ > 0`, and underdamped friction `0 ≤ γ` (`γ^2 < 4 m κ`),
proves the exact closed-form trajectory of `m q'' + γ q' + κ q = 0`, exact mode energy dissipation
`E'(t) = -γ v(t)^2 ≤ 0` (exact conservation when `γ = 0`), and exact `κ`-independent half-period
envelope retention `|q(n π / Ω)| = exp(-α (n π / Ω)) |q₀|` (`α = γ / (2 m)`). -/
theorem underdamped_mode_exact_solution_energy_and_envelope
    {m κ γ q₀ v₀ : ℝ} (hm : 0 < m) (hκ : 0 < κ) (hγ : 0 ≤ γ) (hunder : γ ^ 2 < 4 * m * κ) :
    let α : ℝ := γ / (2 * m)
    let Ω : ℝ := Real.sqrt (κ / m - α ^ 2)
    let A : ℝ := q₀
    let B : ℝ := (v₀ + α * q₀) / Ω
    let q : ℝ → ℝ := fun t => Real.exp (-α * t) * (A * Real.cos (Ω * t) + B * Real.sin (Ω * t))
    let v : ℝ → ℝ := fun t =>
      Real.exp (-α * t) * ((Ω * B - α * A) * Real.cos (Ω * t) - (Ω * A + α * B) * Real.sin (Ω * t))
    let E : ℝ → ℝ := fun t => (m / 2) * (v t) ^ 2 + (κ / 2) * (q t) ^ 2
    0 < Ω ∧
    q 0 = q₀ ∧
    v 0 = v₀ ∧
    (∀ t, HasDerivAt q (v t) t) ∧
    (∀ t, HasDerivAt v (-(γ * v t + κ * q t) / m) t) ∧
    (∀ t, HasDerivAt E (-γ * (v t) ^ 2) t ∧ -γ * (v t) ^ 2 ≤ 0 ∧ 0 ≤ E t) ∧
    (γ = 0 → ∀ t, E t = E 0) ∧
    (v₀ = 0 → ∀ n : ℕ, |q ((n : ℝ) * Real.pi / Ω)| =
      Real.exp (-α * ((n : ℝ) * Real.pi / Ω)) * |q₀|) := by
  intro α Ω A B q v E
  have hm_ne : m ≠ 0 := hm.ne'
  have hdisc : 0 < κ / m - α ^ 2 := by
    have h4m2 : 0 < 4 * m ^ 2 := by positivity
    have hrew : κ / m - α ^ 2 = (4 * m * κ - γ ^ 2) / (4 * m ^ 2) := by
      simp only [α]; field_simp [hm_ne]; ring
    rw [hrew]
    exact div_pos (by linarith) h4m2
  have hΩ_pos : 0 < Ω := Real.sqrt_pos.mpr hdisc
  have hΩ_ne : Ω ≠ 0 := hΩ_pos.ne'
  have hΩ_sq : Ω ^ 2 = κ / m - α ^ 2 := Real.sq_sqrt (le_of_lt hdisc)
  have hq0 : q 0 = q₀ := by simp [q, A]
  have hv0 : v 0 = v₀ := by
    simp only [v, A, B, mul_zero, Real.exp_zero, Real.cos_zero, Real.sin_zero]
    field_simp [hΩ_ne]
    ring
  have hq_deriv : ∀ t, HasDerivAt q (v t) t := by
    intro t
    have hexp : HasDerivAt (fun s => Real.exp (-α * s)) (Real.exp (-α * t) * (-α)) t := by
      have hlin : HasDerivAt (fun s : ℝ => (-α) * s) (-α) t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul (-α)
      exact hlin.exp
    have hcos : HasDerivAt (fun s => Real.cos (Ω * s)) (-Real.sin (Ω * t) * Ω) t := by
      have hlin : HasDerivAt (fun s : ℝ => Ω * s) Ω t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul Ω
      exact hlin.cos
    have hsin : HasDerivAt (fun s => Real.sin (Ω * s)) (Real.cos (Ω * t) * Ω) t := by
      have hlin : HasDerivAt (fun s : ℝ => Ω * s) Ω t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul Ω
      exact hlin.sin
    have hlin := (hcos.const_mul A).add (hsin.const_mul B)
    have hprod := hexp.mul hlin
    convert hprod using 1
    simp only [v, Pi.add_apply]
    ring
  have hv_deriv : ∀ t, HasDerivAt v (-(γ * v t + κ * q t) / m) t := by
    intro t
    have hexp : HasDerivAt (fun s => Real.exp (-α * s)) (Real.exp (-α * t) * (-α)) t := by
      have hlin : HasDerivAt (fun s : ℝ => (-α) * s) (-α) t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul (-α)
      exact hlin.exp
    have hcos : HasDerivAt (fun s => Real.cos (Ω * s)) (-Real.sin (Ω * t) * Ω) t := by
      have hlin : HasDerivAt (fun s : ℝ => Ω * s) Ω t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul Ω
      exact hlin.cos
    have hsin : HasDerivAt (fun s => Real.sin (Ω * s)) (Real.cos (Ω * t) * Ω) t := by
      have hlin : HasDerivAt (fun s : ℝ => Ω * s) Ω t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul Ω
      exact hlin.sin
    have hlin := (hcos.const_mul (Ω * B - α * A)).sub (hsin.const_mul (Ω * A + α * B))
    have hprod := hexp.mul hlin
    convert hprod using 1
    simp only [q, v, Pi.sub_apply]
    have hkm : κ / m = Ω ^ 2 + α ^ 2 := by linarith
    have hgm : γ / m = 2 * α := by simp only [α]; field_simp [hm_ne]
    have htarget : -(γ * (Real.exp (-α * t) *
        ((Ω * B - α * A) * Real.cos (Ω * t) - (Ω * A + α * B) * Real.sin (Ω * t))) +
        κ * (Real.exp (-α * t) * (A * Real.cos (Ω * t) + B * Real.sin (Ω * t)))) / m =
      -(γ / m) * (Real.exp (-α * t) *
        ((Ω * B - α * A) * Real.cos (Ω * t) - (Ω * A + α * B) * Real.sin (Ω * t))) -
      (κ / m) * (Real.exp (-α * t) * (A * Real.cos (Ω * t) + B * Real.sin (Ω * t))) := by
      field_simp [hm_ne]; ring
    rw [htarget, hgm, hkm]
    ring
  have hE_deriv : ∀ t, HasDerivAt E (-γ * (v t) ^ 2) t := by
    intro t
    have h1 := ((hv_deriv t).pow 2).const_mul (m / 2)
    have h2 := ((hq_deriv t).pow 2).const_mul (κ / 2)
    have hadd := h1.add h2
    convert hadd using 1
    field_simp [hm_ne]
    ring
  have hcons : γ = 0 → ∀ t, E t = E 0 := by
    intro hγ0 t
    have hd0 : ∀ s, deriv E s = 0 := by
      intro s
      have h := hE_deriv s
      rw [hγ0, neg_zero, zero_mul] at h
      exact h.deriv
    exact is_const_of_deriv_eq_zero (fun s => (hE_deriv s).differentiableAt) hd0 t 0
  have henv : v₀ = 0 → ∀ n : ℕ, |q ((n : ℝ) * Real.pi / Ω)| =
      Real.exp (-α * ((n : ℝ) * Real.pi / Ω)) * |q₀| := by
    intro hv0_zero n
    have harg : Ω * ((n : ℝ) * Real.pi / Ω) = (n : ℝ) * Real.pi := by field_simp [hΩ_ne]
    simp only [q, A, harg, Real.sin_nat_mul_pi, mul_zero, add_zero]
    rw [abs_mul, abs_mul, abs_of_pos (Real.exp_pos _), Real.cos_nat_mul_pi, abs_pow,
      abs_neg, abs_one, one_pow, mul_one]
  have hE_full : ∀ t, HasDerivAt E (-γ * (v t) ^ 2) t ∧ -γ * (v t) ^ 2 ≤ 0 ∧ 0 ≤ E t := by
    intro t
    refine ⟨hE_deriv t, ?_, ?_⟩
    · have hv2 : 0 ≤ (v t) ^ 2 := sq_nonneg _
      nlinarith
    · have hv2 : 0 ≤ (v t) ^ 2 := sq_nonneg _
      have hq2 : 0 ≤ (q t) ^ 2 := sq_nonneg _
      dsimp only [E]
      nlinarith
  exact ⟨hΩ_pos, hq0, hv0, hq_deriv, hv_deriv, hE_full, hcons, henv⟩

/-- 5. Parabolic High-`k` Selective Erasure vs. Underdamped Uniform-Envelope Persistence.
For any slow physical mode `κ_slow` and higher-wavenumber stair-step shock mode `κ_stair > κ_slow`,
overdamped parabolic diffusion selectively erases the stair-step ratio exponentially as
`exp(-(κ_stair - κ_slow) t / γ) < 1`, whereas underdamped wave dynamics (`γ^2 < 4 m κ_slow`)
assign BOTH modes the identical decay rate `α = γ / (2 m)`, keeping the envelope ratio `1`. -/
theorem parabolic_high_k_erasure_vs_underdamped_equal_envelope
    {m γ κ_slow κ_stair : ℝ} (hm : 0 < m) (hγ : 0 < γ)
    (hκ_pos : 0 < κ_slow) (hκ_lt : κ_slow < κ_stair)
    (hunder_slow : γ ^ 2 < 4 * m * κ_slow) :
    let amp_para : ℝ → ℝ → ℝ := fun κ t => Real.exp (-(κ / γ) * t)
    let amp_under : ℝ → ℝ → ℝ := fun _κ t => Real.exp (-(γ / (2 * m)) * t)
    (0 < κ_stair ∧ γ ^ 2 < 4 * m * κ_stair) ∧
    (∀ t : ℝ, 0 < t →
      amp_para κ_stair t / amp_para κ_slow t = Real.exp (-((κ_stair - κ_slow) / γ) * t) ∧
      amp_para κ_stair t / amp_para κ_slow t < 1) ∧
    (∀ t : ℝ, amp_under κ_stair t / amp_under κ_slow t = 1) := by
  intro amp_para amp_under
  have hκ_stair_pos : 0 < κ_stair := lt_trans hκ_pos hκ_lt
  have hunder_stair : γ ^ 2 < 4 * m * κ_stair := by nlinarith
  refine ⟨⟨hκ_stair_pos, hunder_stair⟩, ?_, ?_⟩
  · intro t ht
    have hrat : amp_para κ_stair t / amp_para κ_slow t =
        Real.exp (-((κ_stair - κ_slow) / γ) * t) := by
      simp only [amp_para, ← Real.exp_sub]
      congr 1
      field_simp [hγ.ne']
      ring
    refine ⟨hrat, ?_⟩
    rw [hrat]
    have hneg : -((κ_stair - κ_slow) / γ) * t < 0 := by
      have hpos : 0 < ((κ_stair - κ_slow) / γ) * t :=
        mul_pos (div_pos (by linarith) hγ) ht
      linarith
    exact Real.exp_lt_one_iff.mpr hneg
  · intro t
    simp only [amp_under]
    exact div_self (Real.exp_pos _).ne'

/-- 6. Living `CliffordCLR` Ripple Bond-Bruising Law.
At any positive aligned `CliffordCLR` equilibrium `K_* > 0`, any nonzero ripple phase
misalignment `0 < |δ| ≤ π` makes the living bond drift strictly negative with quadratic lower
bound `-(2 η / π^2) δ^2 R_U1(K_*) < 0`, physically softening ("bruising") calm bonds along the
radiated ripple path — an effect strictly absent on frozen textbook lattices (`η = 0`). -/
theorem living_clr_ripple_bond_bruising_law
    {η rEff K_star δ : ℝ} (hη : 0 < η) (hr : 0 < rEff) (hK : 0 < K_star)
    (heq : alignedCliffordCLR_U1 η rEff 1 K_star = 0)
    (hδ0 : δ ≠ 0) (hδpi : |δ| ≤ Real.pi) :
    0 < R_U1 K_star ∧
    alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star = -η * (1 - Real.cos δ) * R_U1 K_star ∧
    alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star ≤
      -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K_star ∧
    alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star < 0 ∧
    alignedCliffordCLR_U1 0 rEff (Real.cos δ) K_star = 0 := by
  have hbalance : R_U1 K_star = 2 * K_star / rEff := by
    unfold alignedCliffordCLR_U1 at heq
    have hzero : 1 * R_U1 K_star - 2 * K_star / rEff = 0 :=
      (mul_eq_zero.mp heq).resolve_left hη.ne'
    linarith
  have hRpos : 0 < R_U1 K_star := by
    rw [hbalance]; positivity
  have hdrift : alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star =
      -η * (1 - Real.cos δ) * R_U1 K_star := by
    unfold alignedCliffordCLR_U1
    rw [← hbalance]
    ring
  -- Exact quadratic lower bound: 1 - cos δ = 2 sin(δ/2)^2 ≥ (2 / π^2) δ^2 on |δ| ≤ π
  have hcos_lb : (2 / Real.pi ^ 2) * δ ^ 2 ≤ 1 - Real.cos δ := by
    have hhalf : 1 - Real.cos δ = 2 * Real.sin (δ / 2) ^ 2 := by
      have h := Real.cos_two_mul (δ / 2)
      have h2 : 2 * (δ / 2) = δ := by ring
      rw [h2] at h
      have hsc := Real.sin_sq_add_cos_sq (δ / 2)
      linarith
    have habs_half_nonneg : 0 ≤ |δ| / 2 := by positivity
    have habs_half_le : |δ| / 2 ≤ Real.pi / 2 := by linarith
    have hsin_lb : (2 / Real.pi) * (|δ| / 2) ≤ Real.sin (|δ| / 2) :=
      Real.mul_le_sin habs_half_nonneg habs_half_le
    have hsin_sq : ((2 / Real.pi) * (|δ| / 2)) ^ 2 ≤ Real.sin (δ / 2) ^ 2 := by
      have hsin_abs : Real.sin (|δ| / 2) ^ 2 = Real.sin (δ / 2) ^ 2 := by
        rcases le_or_gt 0 δ with hge | hlt
        · rw [abs_of_nonneg hge]
        · rw [abs_of_neg hlt, neg_div, Real.sin_neg, neg_sq]
      rw [← hsin_abs]
      exact pow_le_pow_left₀ (by positivity) hsin_lb 2
    have hsq_eq : 2 * ((2 / Real.pi) * (|δ| / 2)) ^ 2 = (2 / Real.pi ^ 2) * δ ^ 2 := by
      have hpi_ne : Real.pi ≠ 0 := Real.pi_pos.ne'
      rw [mul_pow, div_pow, div_pow, sq_abs]
      field_simp [hpi_ne]
    linarith
  have hle : alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star ≤
      -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K_star := by
    rw [hdrift]
    have hprod : η * R_U1 K_star * ((2 / Real.pi ^ 2) * δ ^ 2) ≤
        η * R_U1 K_star * (1 - Real.cos δ) :=
      mul_le_mul_of_nonneg_left hcos_lb (by positivity)
    have hlhs : -η * (1 - Real.cos δ) * R_U1 K_star = -(η * R_U1 K_star * (1 - Real.cos δ)) := by ring
    have hrhs : -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K_star =
        -(η * R_U1 K_star * ((2 / Real.pi ^ 2) * δ ^ 2)) := by ring
    linarith
  have hneg : alignedCliffordCLR_U1 η rEff (Real.cos δ) K_star < 0 := by
    have hδ2 : 0 < δ ^ 2 := sq_pos_of_ne_zero hδ0
    have hpi2 : 0 < Real.pi ^ 2 := sq_pos_of_ne_zero Real.pi_pos.ne'
    have hpos : 0 < (2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K_star := by positivity
    linarith
  have hfrozen : alignedCliffordCLR_U1 0 rEff (Real.cos δ) K_star = 0 := by
    simp [alignedCliffordCLR_U1]
  exact ⟨hRpos, hdrift, hle, hneg, hfrozen⟩

/-- 7. Exact Symplectic Coarse/Fine Interface Newton's 3rd Law Momentum Conservation.
Across any mixed scale seam coupling a coarse block of mass `M_c = m * b^2` to `b` fine boundary
oscillators of mass `m` via equal-and-opposite Kirchhoff forces `F j`, total interface momentum
`P(t) = M_c V_c(t) + ∑ j, m v_j(t)` is conserved identically (`P'(t) = 0`, `P(t) = P(0)`). -/
theorem symplectic_coarse_fine_interface_momentum_balance
    {b : ℕ} {m : ℝ} (hm : 0 < m)
    (F : Fin b → ℝ → ℝ) (Vc : ℝ → ℝ) (vf : Fin b → ℝ → ℝ)
    (hVc : ∀ t, HasDerivAt Vc ((∑ j : Fin b, F j t) / (m * (b : ℝ) ^ 2)) t)
    (hvf : ∀ j t, HasDerivAt (vf j) (-(F j t) / m) t)
    (hb : 1 ≤ b) :
    let P : ℝ → ℝ := fun t => (m * (b : ℝ) ^ 2) * Vc t + ∑ j : Fin b, m * vf j t
    (∀ t, HasDerivAt P 0 t) ∧ (∀ t, P t = P 0) := by
  intro P
  have hm_ne : m ≠ 0 := hm.ne'
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hb)
  have hMc_ne : m * (b : ℝ) ^ 2 ≠ 0 := by positivity
  have hP_deriv : ∀ t, HasDerivAt P 0 t := by
    intro t
    have h1 := (hVc t).const_mul (m * (b : ℝ) ^ 2)
    have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hvf j t).const_mul m
    have hadd := h1.add h2
    convert hadd using 1
    have hc1 : m * (b : ℝ) ^ 2 * ((∑ j : Fin b, F j t) / (m * (b : ℝ) ^ 2)) =
        ∑ j : Fin b, F j t := mul_div_cancel₀ _ hMc_ne
    have hc2 : ∑ j : Fin b, m * (-(F j t) / m) = -(∑ j : Fin b, F j t) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      field_simp [hm_ne]
    linarith
  refine ⟨hP_deriv, ?_⟩
  intro t
  exact is_const_of_deriv_eq_zero (fun s => (hP_deriv s).differentiableAt)
    (fun s => (hP_deriv s).deriv) t 0

/-- 8. Inertial Joint Phase-and-Velocity Merge Defect & Zero-Shock Re-Condensation Criterion.
For any nonempty block `S` of unit planar rotors `u` (`‖u_i‖ = 1`) and velocities `v`,
the combined internal phase-plus-kinetic merge defect
`D_tot = K (1 - R_S) + (m / 2) * ((1 / |S|) ∑ (v_i - V_S)^2)` is nonnegative and vanishes
if and only if BOTH every rotor aligns with the coarse resultant `U_S` AND every velocity equals
the coarse block velocity `V_S`. -/
theorem inertial_merge_phase_and_velocity_defect_law
    {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (u : ι → EuclideanSpace ℝ (Fin 2)) (hu : ∀ i ∈ S, ‖u i‖ = 1)
    (v : ι → ℝ) {K m : ℝ} (hK : 0 < K) (hm : 0 < m) :
    let n : ℝ := (S.card : ℝ)
    let M : EuclideanSpace ℝ (Fin 2) := (1 / n) • ∑ i ∈ S, u i
    let R : ℝ := ‖M‖
    let V_S : ℝ := (1 / n) * ∑ i ∈ S, v i
    let σv2 : ℝ := (1 / n) * ∑ i ∈ S, (v i - V_S) ^ 2
    let D_tot : ℝ := K * (1 - R) + (m / 2) * σv2
    (0 ≤ R ∧ R ≤ 1) ∧
    0 ≤ σv2 ∧
    0 ≤ D_tot ∧
    (0 < R →
      let U : EuclideanSpace ℝ (Fin 2) := (1 / R) • M
      (D_tot = 0 ↔ ∀ i ∈ S, u i = U ∧ v i = V_S)) := by
  intro n M R V_S σv2 D_tot
  have hn_pos : 0 < n := by
    change (0 : ℝ) < (S.card : ℝ)
    exact_mod_cast hS.card_pos
  have hn_ne : n ≠ 0 := hn_pos.ne'
  have hR0 : 0 ≤ R := norm_nonneg _
  have hR1 : R ≤ 1 := by
    calc R = ‖(1 / n) • ∑ i ∈ S, u i‖ := rfl
      _ = (1 / n) * ‖∑ i ∈ S, u i‖ := by
          rw [norm_smul, Real.norm_of_nonneg (by positivity)]
      _ ≤ (1 / n) * ∑ i ∈ S, ‖u i‖ :=
          mul_le_mul_of_nonneg_left (norm_sum_le S u) (by positivity)
      _ = (1 / n) * ∑ _i ∈ S, (1 : ℝ) := by
          congr 1; exact Finset.sum_congr rfl fun i hi => hu i hi
      _ = 1 := by
          simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
          exact one_div_mul_cancel hn_ne
  have hσ0 : 0 ≤ σv2 :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hD0 : 0 ≤ D_tot := add_nonneg (mul_nonneg hK.le (by linarith)) (mul_nonneg (by positivity) hσ0)
  refine ⟨⟨hR0, hR1⟩, hσ0, hD0, ?_⟩
  intro hRpos U
  have hU_norm : ‖U‖ = 1 := by
    change ‖(1 / R) • M‖ = 1
    rw [norm_smul, Real.norm_of_nonneg (by positivity)]
    exact one_div_mul_cancel hRpos.ne'
  have hmse_u : (1 / n) * ∑ i ∈ S, ‖u i - U‖ ^ 2 = 2 * (1 - R) := by
    have hcross : ∑ i ∈ S, ⟪u i, U⟫ = n * R := by
      have hMU : ⟪M, U⟫ = R := by
        simp only [U, real_inner_smul_right, real_inner_self_eq_norm_sq, R]
        field_simp [hRpos.ne']
      calc
        ∑ i ∈ S, ⟪u i, U⟫ = ⟪∑ i ∈ S, u i, U⟫ := (sum_inner S u U).symm
        _ = n * ⟪M, U⟫ := by
            simp only [M, real_inner_smul_left]
            field_simp [hn_ne]
        _ = n * R := by rw [hMU]
    have hexp : ∑ i ∈ S, ‖u i - U‖ ^ 2 = 2 * n - 2 * ∑ i ∈ S, ⟪u i, U⟫ := by
      calc
        ∑ i ∈ S, ‖u i - U‖ ^ 2
            = ∑ i ∈ S, (‖u i‖ ^ 2 - 2 * ⟪u i, U⟫ + ‖U‖ ^ 2) :=
              Finset.sum_congr rfl fun i _ => norm_sub_sq_real (u i) U
        _ = ∑ i ∈ S, ((2 : ℝ) - 2 * ⟪u i, U⟫) := by
              refine Finset.sum_congr rfl fun i hi => ?_
              rw [hu i hi, hU_norm]; ring
        _ = (∑ _i ∈ S, (2 : ℝ)) - ∑ i ∈ S, 2 * ⟪u i, U⟫ := Finset.sum_sub_distrib _ _
        _ = 2 * n - 2 * ∑ i ∈ S, ⟪u i, U⟫ := by
              rw [← Finset.mul_sum]; simp [n, Finset.sum_const, nsmul_eq_mul]; ring
    rw [hexp, hcross]
    field_simp [hn_ne]
  constructor
  · intro hD_eq
    dsimp only [D_tot] at hD_eq
    have hterm1 : 0 ≤ K * (1 - R) := mul_nonneg hK.le (by linarith)
    have hterm2 : 0 ≤ (m / 2) * σv2 := mul_nonneg (by positivity) hσ0
    have hK0 : K * (1 - R) = 0 := by linarith
    have hm0 : (m / 2) * σv2 = 0 := by linarith
    have hR_eq1 : R = 1 := by
      have : 1 - R = 0 := (mul_eq_zero.mp hK0).resolve_left hK.ne'
      linarith
    have hσ_eq0 : σv2 = 0 := (mul_eq_zero.mp hm0).resolve_left (by positivity)
    have hu_sum0 : ∑ i ∈ S, ‖u i - U‖ ^ 2 = 0 := by
      rw [hR_eq1, sub_self, mul_zero] at hmse_u
      exact (mul_eq_zero.mp hmse_u).resolve_left (by positivity)
    have hv_sum0 : ∑ i ∈ S, (v i - V_S) ^ 2 = 0 :=
      (mul_eq_zero.mp hσ_eq0).resolve_left (by positivity)
    intro i hi
    have hui0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hu_sum0 i hi
    have hvi0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hv_sum0 i hi
    exact ⟨sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hui0)),
           sub_eq_zero.mp (sq_eq_zero_iff.mp hvi0)⟩
  · intro hall
    have hu_sum0 : ∑ i ∈ S, ‖u i - U‖ ^ 2 = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [(hall i hi).1, sub_self, norm_zero, sq, mul_zero]
    have hv_sum0 : ∑ i ∈ S, (v i - V_S) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [(hall i hi).2, sub_self, sq, mul_zero]
    have h1mR : 1 - R = 0 := by
      rw [hu_sum0, mul_zero] at hmse_u
      linarith
    have hσ0_eq : σv2 = 0 := by simp [σv2, hv_sum0]
    simp [D_tot, h1mR, hσ0_eq]

/-- 9. Kirchhoff Harmonic Lift Strict Quadratic & Nonlinear XY Initial Radiation Reservoir.
For any block width `b ≥ 2`, stiffness `K > 0`, and nonzero coarse drop `0 < |Δ| ≤ π/2`,
naive rigid lifting injects strictly positive quadratic excess `((b-1)/b) * (K/2) * Δ^2 > 0`
AND strictly positive nonlinear XY cosine excess `(1 - cos Δ) - b (1 - cos (Δ/b)) > 0` into
the inertial wave bath. -/
theorem kirchhoff_harmonic_lift_strict_dirichlet_and_xy_energy_gap
    {b : ℕ} (hb : 2 ≤ b) {K Δ : ℝ} (hK : 0 < K)
    (hlo : -(Real.pi / 2) ≤ Δ) (hhi : Δ ≤ Real.pi / 2) (hΔ : Δ ≠ 0) :
    0 < (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 ∧
    (K / 2) * Δ ^ 2 - (K / (2 * (b : ℝ))) * Δ ^ 2 =
      (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 ∧
    (b : ℝ) * (1 - Real.cos (Δ / (b : ℝ))) < 1 - Real.cos Δ := by
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 0 < 2) hb)
  have hb_gt : (1 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 1 < 2) hb)
  have hΔ2 : 0 < Δ ^ 2 := sq_pos_of_ne_zero hΔ
  have hpos_q : 0 < (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 := by
    have h1 : 0 < ((b : ℝ) - 1) / (b : ℝ) := div_pos (by linarith) hb_pos
    positivity
  have hdiff_q : (K / 2) * Δ ^ 2 - (K / (2 * (b : ℝ))) * Δ ^ 2 =
      (((b : ℝ) - 1) / (b : ℝ)) * (K / 2) * Δ ^ 2 := by
    field_simp [hb_pos.ne']
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := by
    constructor <;> linarith [Real.pi_pos]
  have hΔ_mem : Δ ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := ⟨hlo, hhi⟩
  have hw1 : 0 < ((b : ℝ) - 1) / (b : ℝ) := div_pos (by linarith) hb_pos
  have hw2 : 0 < (1 : ℝ) / (b : ℝ) := div_pos one_pos hb_pos
  have hw_sum : ((b : ℝ) - 1) / (b : ℝ) + (1 : ℝ) / (b : ℝ) = 1 := by
    field_simp [hb_pos.ne']; ring
  have hconv : StrictConvexOn ℝ (Set.Icc (-(Real.pi / 2)) (Real.pi / 2))
      (fun x => 1 - Real.cos x) := by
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
  exact ⟨hpos_q, hdiff_q, by linarith⟩

/-- 10. Direct `Foundation` Module 92 Kirchhoff Conductance, Intensive Drift Fidelity & Maxwell Scale Bridge.
Wires `MS-2` directly into `Foundation`'s certified Module 92 Kirchhoff series conductance,
intensive 3-term `CliffordCLR` drift fidelity, and Rung-0 Maxwell equal-block coarse-graining
timescale hierarchy. -/
theorem foundation_module92_and_maxwell_inertial_bridge_ms2
    {ι : Type*} (I : Finset ι) (w c K : ι → ℝ)
    {a b_lo η rEff cMacro K_int K_bar : ℝ} {b : ℕ}
    (hb : 2 ≤ b) (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (ha : 0 < a) (hη : 0 < η)
    (hw_nonneg : ∀ e ∈ I, 0 ≤ w e) (hw_sum : ∑ e ∈ I, w e = 1)
    (hK_mem : ∀ e ∈ I, K e ∈ Set.Icc a b_lo)
    {Kblk Mblk : ℕ} (hKblk : 0 < Kblk) (hMblk : 2 ≤ Mblk)
    (r T_spec α η_m k_intra k_star : ℝ)
    (h u : Fin Kblk → Fin 3 → ℝ) (hu : ∀ j, vecNormSq (u j) = 1)
    (k_macro : Fin (strictPairs Kblk).card → ℝ)
    (hr : 4 < r) (hα : 0 < α) (hηm : 0 < η_m)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((Kblk * Mblk : ℕ) : ℝ) < (Mblk : ℝ) * k_star)
    (hwall_lt : 2 * η_m / r < 8 * α * T_spec / ((Kblk * Mblk : ℕ) : ℝ)) :
    (0 < kirchhoffSeriesConductance K_int K_bar b ∧
     kirchhoffSeriesConductance K_int K_bar b < K_bar ∧
     kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ)) ∧
    (|(∑ e ∈ I, w e * alignedCliffordCLR_U1 η rEff (c e) (K e)) -
      alignedCliffordCLR_U1 η rEff cMacro (wMean I w K)| ≤
      η * ((1 / 2 : ℝ) * Real.sqrt (wVar I w c * wVar I w K) +
           (1 / 2 : ℝ) * |wMean I w c| * wVar I w K +
           |wMean I w c - cMacro| * R_U1 (wMean I w K))) ∧
    (let hM_pos : 0 < Mblk := by omega
     let x_lift : Fin (Kblk * Mblk) → Fin 3 → ℝ := fun i => u (blockOf hM_pos i)
     let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
     let lam_bond : ℝ := η_m * (2 / r - R0')
     let lam_wall : ℝ := 2 * η_m / r
     let lam_angle : ℝ := 8 * α * T_spec / ((Kblk * Mblk : ℕ) : ℝ)
     let lam_intra_unused : ℝ := α * ((Mblk : ℝ) * k_star - 4 * T_spec / ((Kblk * Mblk : ℕ) : ℝ))
     let lam_intra_sat : ℝ := α * ((Mblk : ℝ) * k_star)
     participationRatio (gramMatrix x_lift) = participationRatio (gramMatrix u) ∧
     (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
       lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat)) := by
  have hb1 : 1 ≤ b := le_trans (by norm_num) hb
  have hkir := kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKi hKb
  have hfid := intensive_cliffordCLR_scaling_fidelity_u1_su2 (rEff := rEff) (cMacro := cMacro)
    I w c K ha hη hw_nonneg hw_sum hK_mem
  have hr_pos : 0 < r := by linarith
  have hM_pos : 0 < Mblk := by omega
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hKblk hM_pos r T_spec η_m k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hKblk hMblk r T_spec α η_m k_star hr hα hηm hk_star hclr_eq
  exact ⟨⟨hkir.1.1, hkir.1.2.2.2.2.1 hb, hkir.2.1.1⟩, hfid.1,
    ⟨hpart1.2.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩⟩

end

end Platonic.InertialWaveHandoff
