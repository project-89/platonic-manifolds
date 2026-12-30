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

namespace Platonic.RecursiveMultilevelHandoff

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

/-- Generalized recursive multi-level heterogeneous Kirchhoff series conductance per parallel
strand connecting a Level-`p` cell of width `s_p` (internal stiffness `J_p`) to a Level-`q`
cell of width `s_q` (internal stiffness `J_q`) across seam bond stiffness `J_seam`. -/
def multilevelConductance (s_p s_q J_p J_seam J_q : ℝ) : ℝ :=
  ((s_p - 1) / (2 * J_p) + 1 / J_seam + (s_q - 1) / (2 * J_q))⁻¹

/-- Boundary-extended 1D profile on `0 .. b + 1` mapping `0 ↦ uL`, `1..b ↦ u (k-1)`, `b+1 ↦ uR`. -/
def extVal {b : ℕ} (uL uR : ℝ) (u : Fin b → ℝ) (k : ℕ) : ℝ :=
  if h0 : k = 0 then uL
  else if hle : k ≤ b then u ⟨k - 1, by omega⟩
  else uR

/-- Weighted heterogeneous discrete quadratic Dirichlet energy on a 1D block of `b` interior
sites and `b + 1` bonds with positive stiffnesses `J : Fin (b + 1) → ℝ`. -/
def weightedDirichletEnergy {b : ℕ} (J : Fin (b + 1) → ℝ) (uL uR : ℝ) (u : Fin b → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ k : Fin (b + 1),
    J k * (extVal uL uR u (k.1 + 1) - extVal uL uR u k.1) ^ 2

/-- Helper: exact discrete summation-by-parts for a zero-boundary perturbation `δ : Fin b → ℝ`
and arbitrary bond flux `F : Fin (b + 1) → ℝ`. -/
lemma discrete_summation_by_parts {b : ℕ} (F : Fin (b + 1) → ℝ) (δ : Fin b → ℝ) :
    ∑ k : Fin (b + 1), F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) =
    ∑ i : Fin b, δ i * (F ⟨i.1, by omega⟩ - F ⟨i.1 + 1, by omega⟩) := by
  have hsplit :
      ∑ k : Fin (b + 1), F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) =
      (∑ k : Fin (b + 1), F k * extVal (0 : ℝ) 0 δ (k.1 + 1)) -
      (∑ k : Fin (b + 1), F k * extVal (0 : ℝ) 0 δ k.1) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => by ring
  have h1 :
      ∑ k : Fin (b + 1), F k * extVal (0 : ℝ) 0 δ (k.1 + 1) =
      ∑ i : Fin b, F ⟨i.1, by omega⟩ * δ i := by
    rw [Fin.sum_univ_castSucc]
    have hlast : extVal (0 : ℝ) 0 δ ((Fin.last b).1 + 1) = 0 := by
      simp [extVal, Fin.val_last]
    rw [hlast, mul_zero, add_zero]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hi : i.1 + 1 ≤ b := by omega
    have hne : i.1 + 1 ≠ 0 := by omega
    have hext : extVal (0 : ℝ) 0 δ (i.1 + 1) = δ i := by
      simp only [extVal, hne, ↓reduceDIte, hi]
      congr 1
    simp only [Fin.val_castSucc]
    rw [hext]
    rfl
  have h2 :
      ∑ k : Fin (b + 1), F k * extVal (0 : ℝ) 0 δ k.1 =
      ∑ i : Fin b, F ⟨i.1 + 1, by omega⟩ * δ i := by
    rw [Fin.sum_univ_succ]
    have hzero : extVal (0 : ℝ) 0 δ 0 = 0 := by simp [extVal]
    simp only [Fin.val_zero, hzero, mul_zero, zero_add, Fin.val_succ]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hi : i.1 + 1 ≤ b := by omega
    have hne : i.1 + 1 ≠ 0 := by omega
    have hext : extVal (0 : ℝ) 0 δ (i.1 + 1) = δ i := by
      simp only [extVal, hne, ↓reduceDIte, hi]
      congr 1
    rw [hext]
    rfl
  rw [hsplit, h1, h2, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Helper: zero homogeneous Dirichlet energy implies identically zero interior perturbation. -/
lemma zero_weighted_energy_implies_zero {b : ℕ} {J : Fin (b + 1) → ℝ} (hJ : ∀ k, 0 < J k)
    {δ : Fin b → ℝ} (hE : weightedDirichletEnergy J 0 0 δ = 0) :
    ∀ i : Fin b, δ i = 0 := by
  have hsum0 : ∑ k : Fin (b + 1), J k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) ^ 2 = 0 := by
    unfold weightedDirichletEnergy at hE
    linarith
  have hstep : ∀ k : Fin (b + 1), extVal (0 : ℝ) 0 δ (k.1 + 1) = extVal 0 0 δ k.1 := by
    intro k
    have hterm := (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
      mul_nonneg (hJ j).le (sq_nonneg _)).mp hsum0 k (Finset.mem_univ k)
    have hsq : (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) ^ 2 = 0 :=
      (mul_eq_zero.mp hterm).resolve_left (hJ k).ne'
    linarith [sq_eq_zero_iff.mp hsq]
  have hall : ∀ n : ℕ, n ≤ b + 1 → extVal (0 : ℝ) 0 δ n = 0 := by
    intro n
    induction n with
    | zero => intro _; simp [extVal]
    | succ m ih =>
      intro hm
      have hm_lt : m < b + 1 := by omega
      have hprev := ih (by omega)
      have hs := hstep ⟨m, hm_lt⟩
      simpa [hprev] using hs
  intro i
  have hi_le : i.1 + 1 ≤ b := by omega
  have hi_ne : i.1 + 1 ≠ 0 := by omega
  have hval := hall (i.1 + 1) (by omega)
  simp only [extVal, hi_ne, ↓reduceDIte, hi_le] at hval
  exact hval

/-- 1. Multi-Level Heterogeneous Kirchhoff Series Conductance & Exact Ramp-Flux Invariance.
For any cell widths `s_p, s_q ≥ 1` and positive stiffnesses `J_p, J_seam, J_q > 0`:
(a) `multilevelConductance s_p s_q J_p J_seam J_q > 0`;
(b) On any uniform medium `J_p = J_seam = J_q = J`, flux across ANY `L0/L1/L2` seam satisfies
`g_eff * ((s_p + s_q)/2) = J` identically (zero spurious reflection on linear ramps);
(c) At `L0-L0` (`s_p = s_q = 1`), `g_eff = J_seam`; and
(d) On heterogeneous interfaces (`J_p ≠ J_q`), series flux continuity fixes the exact interface
potential `θ_m` and reproduces exact harmonic-mean flux `g_eff * (θ_q - θ_p)`. -/
theorem multilevel_series_conductance_exact_ramp_flux
    {s_p s_q J_p J_seam J_q J θ_p θ_q : ℝ}
    (hsp : 1 ≤ s_p) (hsq : 1 ≤ s_q)
    (hJp : 0 < J_p) (hJs : 0 < J_seam) (hJq : 0 < J_q) (hJ : 0 < J) :
    0 < multilevelConductance s_p s_q J_p J_seam J_q ∧
    multilevelConductance s_p s_q J J J * ((s_p + s_q) / 2) = J ∧
    multilevelConductance 1 1 J_p J_seam J_q = J_seam ∧
    (let R_A : ℝ := (s_p - 1) / (2 * J_p) + 1 / (2 * J_seam)
     let R_B : ℝ := 1 / (2 * J_seam) + (s_q - 1) / (2 * J_q)
     let θ_m : ℝ := (R_B * θ_p + R_A * θ_q) / (R_A + R_B)
     (θ_m - θ_p) / R_A = (θ_q - θ_m) / R_B ∧
     (θ_m - θ_p) / R_A = multilevelConductance s_p s_q J_p J_seam J_q * (θ_q - θ_p)) := by
  have h1 : 0 ≤ (s_p - 1) / (2 * J_p) := div_nonneg (by linarith) (by positivity)
  have h2 : 0 < 1 / J_seam := div_pos one_pos hJs
  have h3 : 0 ≤ (s_q - 1) / (2 * J_q) := div_nonneg (by linarith) (by positivity)
  have hden_pos : 0 < (s_p - 1) / (2 * J_p) + 1 / J_seam + (s_q - 1) / (2 * J_q) := by linarith
  have hpos : 0 < multilevelConductance s_p s_q J_p J_seam J_q := inv_pos.mpr hden_pos
  have hspq_pos : 0 < s_p + s_q := by linarith
  have hramp : multilevelConductance s_p s_q J J J * ((s_p + s_q) / 2) = J := by
    unfold multilevelConductance
    have hden_eq : (s_p - 1) / (2 * J) + 1 / J + (s_q - 1) / (2 * J) = (s_p + s_q) / (2 * J) := by
      field_simp [hJ.ne']; ring
    rw [hden_eq]
    field_simp [hJ.ne', hspq_pos.ne']
  have hmicro : multilevelConductance 1 1 J_p J_seam J_q = J_seam := by
    simp [multilevelConductance]
  refine ⟨hpos, hramp, hmicro, ?_⟩
  dsimp only
  set R_A : ℝ := (s_p - 1) / (2 * J_p) + 1 / (2 * J_seam)
  set R_B : ℝ := 1 / (2 * J_seam) + (s_q - 1) / (2 * J_q)
  have hRA : 0 < R_A := by
    have : 0 < 1 / (2 * J_seam) := div_pos one_pos (by positivity)
    linarith
  have hRB : 0 < R_B := by
    have : 0 < 1 / (2 * J_seam) := div_pos one_pos (by positivity)
    linarith
  have hRAB : R_A + R_B = (s_p - 1) / (2 * J_p) + 1 / J_seam + (s_q - 1) / (2 * J_q) := by
    dsimp only [R_A, R_B]
    field_simp [hJp.ne', hJs.ne', hJq.ne']
    ring
  have hRAB_pos : 0 < R_A + R_B := by linarith
  constructor
  · field_simp [hRA.ne', hRB.ne', hRAB_pos.ne']
    ring
  · unfold multilevelConductance
    rw [← hRAB]
    field_simp [hRA.ne', hRAB_pos.ne']
    ring

/-- 2. Exact Multi-Level Adaptive Tree Newton's 3rd Law Momentum Conservation.
On any arbitrary multi-level partition tree `C` with cell masses `m c > 0` and arbitrary
inter-cell edges `E` connecting any levels (`L0-L0`, `L0-L1`, `L1-L1`, `L1-L2`, `L2-L2`),
equal-and-opposite Kirchhoff strand forces conserve total tree momentum identically. -/
theorem multilevel_tree_newton_third_law_momentum_conservation
    {C E : Type*} [Fintype C] [Fintype E] [DecidableEq C]
    (src dst : E → C) (m : C → ℝ) (w_g : E → ℝ) (θ a : C → ℝ)
    (hforce : ∀ c : C, m c * a c =
      (∑ e : E, if src e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) -
      (∑ e : E, if dst e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0)) :
    ∑ c : C, m c * a c = 0 := by
  calc
    ∑ c : C, m c * a c
        = ∑ c : C,
            ((∑ e : E, if src e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) -
             (∑ e : E, if dst e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0)) :=
          Finset.sum_congr rfl fun c _ => hforce c
    _ = (∑ c : C, ∑ e : E, if src e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) -
        (∑ c : C, ∑ e : E, if dst e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) :=
          Finset.sum_sub_distrib _ _
    _ = (∑ e : E, ∑ c : C, if src e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) -
        (∑ e : E, ∑ c : C, if dst e = c then w_g e * Real.sin (θ (dst e) - θ (src e)) else 0) := by
          congr 1 <;> exact Finset.sum_comm
    _ = (∑ e : E, w_g e * Real.sin (θ (dst e) - θ (src e))) -
        (∑ e : E, w_g e * Real.sin (θ (dst e) - θ (src e))) := by
          simp [Finset.sum_ite_eq]
    _ = 0 := sub_self _

/-- 3. Recursive 2-Stage Momentum Conservation & Compounding Kinetic-Injection Pythagorean Ladder.
Under a 2-stage recursive split (`L2 -> L1 -> L0`, splitting 1 `L2` super-block into `b1` `L1`
medium blocks and each `L1` block into `b0` `L0` fine sites), exact momentum conservation holds
at every stage and kinetic energy obeys the exact 3-term orthogonal decomposition
`T_L0 = T_L2 + ΔT_{L2→L1} + ΔT_{L1→L0}`. Recursive kinetic-neutral lifting preserves `T_L0 = T_L2`
identically, whereas harmonic velocity lifting at both levels strictly compounds kinetic injection:
`T_L2 < T_L1 < T_L0`. -/
theorem recursive_momentum_and_compounding_kinetic_injection
    {b1 b0 : ℕ} (hb1 : 0 < b1) (hb0 : 0 < b0)
    {m0 V2 : ℝ} (hm0 : 0 < m0)
    (V1 : Fin b1 → ℝ) (v0 : Fin b1 → Fin b0 → ℝ)
    (hmean1 : ∑ c : Fin b1, V1 c = (b1 : ℝ) * V2)
    (hmean0 : ∀ c : Fin b1, ∑ i : Fin b0, v0 c i = (b0 : ℝ) * V1 c) :
    let M1 : ℝ := (b0 : ℝ) * m0
    let M2 : ℝ := (b1 : ℝ) * (b0 : ℝ) * m0
    let T2 : ℝ := (M2 / 2) * V2 ^ 2
    let T1 : ℝ := (M1 / 2) * ∑ c : Fin b1, (V1 c) ^ 2
    let T0 : ℝ := (m0 / 2) * ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i) ^ 2
    let dT21 : ℝ := (M1 / 2) * ∑ c : Fin b1, (V1 c - V2) ^ 2
    let dT10 : ℝ := (m0 / 2) * ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i - V1 c) ^ 2
    ((∑ c : Fin b1, ∑ i : Fin b0, m0 * v0 c i = ∑ c : Fin b1, M1 * V1 c) ∧
     (∑ c : Fin b1, M1 * V1 c = M2 * V2)) ∧
    (T1 = T2 + dT21 ∧ T0 = T1 + dT10 ∧ T0 = T2 + dT21 + dT10) ∧
    (0 ≤ dT21 ∧ 0 ≤ dT10) ∧
    ((∀ c i, v0 c i = V2) → T0 = T2) ∧
    ((∃ c, V1 c ≠ V2) → (∃ c i, v0 c i ≠ V1 c) → T2 < T1 ∧ T1 < T0) := by
  intro M1 M2 T2 T1 T0 dT21 dT10
  have hb1_pos : (0 : ℝ) < (b1 : ℝ) := by exact_mod_cast hb1
  have hb0_pos : (0 : ℝ) < (b0 : ℝ) := by exact_mod_cast hb0
  have hM1_pos : 0 < M1 := by positivity
  have hmom01 : ∑ c : Fin b1, ∑ i : Fin b0, m0 * v0 c i = ∑ c : Fin b1, M1 * V1 c := by
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← Finset.mul_sum, hmean0 c]
    dsimp only [M1]
    ring
  have hmom12 : ∑ c : Fin b1, M1 * V1 c = M2 * V2 := by
    rw [← Finset.mul_sum, hmean1]
    dsimp only [M1, M2]
    ring
  have hpyth21 : T1 = T2 + dT21 := by
    have hsum : ∑ c : Fin b1, (V1 c - V2) ^ 2 = (∑ c : Fin b1, (V1 c) ^ 2) - (b1 : ℝ) * V2 ^ 2 := by
      have hexp : ∑ c : Fin b1, (V1 c - V2) ^ 2 =
          (∑ c : Fin b1, (V1 c) ^ 2) - 2 * V2 * (∑ c : Fin b1, V1 c) + ∑ _c : Fin b1, V2 ^ 2 := by
        calc
          ∑ c : Fin b1, (V1 c - V2) ^ 2
              = ∑ c : Fin b1, ((V1 c) ^ 2 - 2 * V2 * V1 c + V2 ^ 2) :=
                Finset.sum_congr rfl fun c _ => by ring
          _ = (∑ c : Fin b1, (V1 c) ^ 2) - (∑ c : Fin b1, 2 * V2 * V1 c) + ∑ _c : Fin b1, V2 ^ 2 := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          _ = _ := by rw [← Finset.mul_sum]
      rw [hexp, hmean1]
      simp [Finset.sum_const, nsmul_eq_mul]
      ring
    dsimp only [T1, T2, dT21, M1, M2]
    rw [hsum]
    ring
  have hpyth10 : T0 = T1 + dT10 := by
    have hinner : ∀ c : Fin b1,
        ∑ i : Fin b0, (v0 c i - V1 c) ^ 2 = (∑ i : Fin b0, (v0 c i) ^ 2) - (b0 : ℝ) * (V1 c) ^ 2 := by
      intro c
      have hexp : ∑ i : Fin b0, (v0 c i - V1 c) ^ 2 =
          (∑ i : Fin b0, (v0 c i) ^ 2) - 2 * V1 c * (∑ i : Fin b0, v0 c i) + ∑ _i : Fin b0, (V1 c) ^ 2 := by
        calc
          ∑ i : Fin b0, (v0 c i - V1 c) ^ 2
              = ∑ i : Fin b0, ((v0 c i) ^ 2 - 2 * V1 c * v0 c i + (V1 c) ^ 2) :=
                Finset.sum_congr rfl fun i _ => by ring
          _ = (∑ i : Fin b0, (v0 c i) ^ 2) - (∑ i : Fin b0, 2 * V1 c * v0 c i) +
                ∑ _i : Fin b0, (V1 c) ^ 2 := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          _ = _ := by rw [← Finset.mul_sum]
      rw [hexp, hmean0 c]
      simp [Finset.sum_const, nsmul_eq_mul]
      ring
    have hsum : ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i - V1 c) ^ 2 =
        (∑ c : Fin b1, ∑ i : Fin b0, (v0 c i) ^ 2) - (b0 : ℝ) * ∑ c : Fin b1, (V1 c) ^ 2 := by
      calc
        ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i - V1 c) ^ 2
            = ∑ c : Fin b1, ((∑ i : Fin b0, (v0 c i) ^ 2) - (b0 : ℝ) * (V1 c) ^ 2) :=
              Finset.sum_congr rfl fun c _ => hinner c
        _ = (∑ c : Fin b1, ∑ i : Fin b0, (v0 c i) ^ 2) - ∑ c : Fin b1, (b0 : ℝ) * (V1 c) ^ 2 :=
              Finset.sum_sub_distrib _ _
        _ = _ := by rw [← Finset.mul_sum]
    dsimp only [T0, T1, dT10, M1]
    rw [hsum]
    ring
  have hd21 : 0 ≤ dT21 := mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hd10 : 0 ≤ dT10 := mul_nonneg (by positivity)
    (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  refine ⟨⟨hmom01, hmom12⟩, ⟨hpyth21, hpyth10, by linarith⟩, ⟨hd21, hd10⟩, ?_, ?_⟩
  · intro hall
    dsimp only [T0, T2, M2]
    have h0 : ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i) ^ 2 = (b1 : ℝ) * (b0 : ℝ) * V2 ^ 2 := by
      have : ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i) ^ 2 = ∑ _c : Fin b1, ∑ _i : Fin b0, V2 ^ 2 :=
        Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun i _ => by rw [hall c i]
      rw [this]
      simp [Finset.sum_const, nsmul_eq_mul]
      ring
    rw [h0]
    ring
  · intro ⟨c1, hc1⟩ ⟨c2, i2, hc2⟩
    have hs1 : 0 < ∑ c : Fin b1, (V1 c - V2) ^ 2 :=
      Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨c1, Finset.mem_univ c1, sq_pos_of_ne_zero (sub_ne_zero.mpr hc1)⟩
    have hs2_in : 0 < ∑ i : Fin b0, (v0 c2 i - V1 c2) ^ 2 :=
      Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨i2, Finset.mem_univ i2, sq_pos_of_ne_zero (sub_ne_zero.mpr hc2)⟩
    have hs2 : 0 < ∑ c : Fin b1, ∑ i : Fin b0, (v0 c i - V1 c) ^ 2 :=
      Finset.sum_pos' (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) ⟨c2, Finset.mem_univ c2, hs2_in⟩
    have hd21_pos : 0 < dT21 := mul_pos (by positivity) hs1
    have hd10_pos : 0 < dT10 := mul_pos (by positivity) hs2
    exact ⟨by linarith, by linarith⟩

/-- 4. Weighted Heterogeneous Kirchhoff Variational Uniqueness & Global Optimality.
On a 1D block `Fin b` with arbitrary positive spatially varying bond stiffnesses `J : Fin (b+1) → ℝ`,
any solution `u_star` of the mean-constrained discrete weighted harmonic KKT equation
`J_i (u*_i - u*_{i-1}) - J_{i+1} (u*_{i+1} - u*_i) = λ` satisfies the exact quadratic Pythagorean
identity `E_J(u) = E_J(u*) + E_J^(0)(u - u*)` for every competing lift `u` with equal block mean,
and is therefore the UNIQUE global minimizer of heterogeneous elastic energy `E_J`. -/
theorem weighted_heterogeneous_kirchhoff_variational_uniqueness
    {b : ℕ} (J : Fin (b + 1) → ℝ) (hJ : ∀ k, 0 < J k)
    (uL uR lam : ℝ) (u_star u : Fin b → ℝ)
    (hkkt : ∀ i : Fin b,
      J ⟨i.1, by omega⟩ * (extVal uL uR u_star (i.1 + 1) - extVal uL uR u_star i.1) -
      J ⟨i.1 + 1, by omega⟩ * (extVal uL uR u_star (i.1 + 2) - extVal uL uR u_star (i.1 + 1)) = lam)
    (hmean : ∑ i : Fin b, u i = ∑ i : Fin b, u_star i) :
    let δ : Fin b → ℝ := fun i => u i - u_star i
    weightedDirichletEnergy J uL uR u =
      weightedDirichletEnergy J uL uR u_star + weightedDirichletEnergy J 0 0 δ ∧
    weightedDirichletEnergy J uL uR u_star ≤ weightedDirichletEnergy J uL uR u ∧
    (u ≠ u_star → weightedDirichletEnergy J uL uR u_star < weightedDirichletEnergy J uL uR u) := by
  intro δ
  have hext_add : ∀ k : ℕ, extVal uL uR u k = extVal uL uR u_star k + extVal (0 : ℝ) 0 δ k := by
    intro k
    unfold extVal
    split_ifs <;> simp [δ]
  let F : Fin (b + 1) → ℝ := fun k => J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1)
  have hcross : ∑ k : Fin (b + 1), F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) = 0 := by
    rw [discrete_summation_by_parts F δ]
    calc
      ∑ i : Fin b, δ i * (F ⟨i.1, by omega⟩ - F ⟨i.1 + 1, by omega⟩)
          = ∑ i : Fin b, δ i * lam := Finset.sum_congr rfl fun i _ => by rw [hkkt i]
      _ = (∑ i : Fin b, δ i) * lam := (Finset.sum_mul _ _ _).symm
      _ = 0 * lam := by
            congr 1
            have : ∑ i : Fin b, δ i = (∑ i : Fin b, u i) - ∑ i : Fin b, u_star i :=
              Finset.sum_sub_distrib _ _
            linarith
      _ = 0 := zero_mul lam
  have hpyth : weightedDirichletEnergy J uL uR u =
      weightedDirichletEnergy J uL uR u_star + weightedDirichletEnergy J 0 0 δ := by
    unfold weightedDirichletEnergy
    have hsum :
        ∑ k : Fin (b + 1), J k * (extVal uL uR u (k.1 + 1) - extVal uL uR u k.1) ^ 2 =
        (∑ k : Fin (b + 1), J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2) +
        2 * (∑ k : Fin (b + 1), F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1)) +
        (∑ k : Fin (b + 1), J k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) ^ 2) := by
      calc
        ∑ k : Fin (b + 1), J k * (extVal uL uR u (k.1 + 1) - extVal uL uR u k.1) ^ 2
            = ∑ k : Fin (b + 1),
                (J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2 +
                 2 * (F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1)) +
                 J k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) ^ 2) := by
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [hext_add (k.1 + 1), hext_add k.1]
              dsimp only [F]
              ring
        _ = (∑ k : Fin (b + 1), J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2) +
            (∑ k : Fin (b + 1), 2 * (F k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1))) +
            (∑ k : Fin (b + 1), J k * (extVal (0 : ℝ) 0 δ (k.1 + 1) - extVal 0 0 δ k.1) ^ 2) := by
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
        _ = _ := by rw [← Finset.mul_sum]
    rw [hsum, hcross]
    ring
  have hE0_nonneg : 0 ≤ weightedDirichletEnergy J 0 0 δ := by
    unfold weightedDirichletEnergy
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun k _ => mul_nonneg (hJ k).le (sq_nonneg _))
  refine ⟨hpyth, by linarith, ?_⟩
  intro hne
  have hE0_pos : 0 < weightedDirichletEnergy J 0 0 δ := by
    rcases eq_or_lt_of_le hE0_nonneg with hzero | hpos
    · exfalso
      have hδ0 := zero_weighted_energy_implies_zero hJ hzero.symm
      apply hne
      funext i
      have := hδ0 i
      dsimp only [δ] at this
      linarith
    · exact hpos
  linarith

/-- 5. Exact Heterogeneous Piecewise-Linear Refracted Wave Recovery & Strict Unweighted Excess.
Across a 2-medium interface with `m = m_s + 1` left bonds of stiffness `J_A > 0` and `n = n_s + 1`
right bonds of stiffness `J_B > 0` (total interior sites `b = m_s + n_s + 1`, total bonds `m + n`),
the weighted Kirchhoff BVP recovers the exact constant-flux refracted piecewise-linear profile `u*`
with zero divergence everywhere, whereas the unweighted uniform harmonic lift `u_unif` incurs the
exact closed-form positive heterogeneous elastic energy penalty
`E_J(u_unif) - E_J(u*) = (m * n * (J_A - J_B)^2) / (2 * (m + n)^2 * (m * J_B + n * J_A)) * Δ^2 > 0`. -/
theorem heterogeneous_kirchhoff_exact_piecewise_linear_recovery
    (m_s n_s : ℕ) {J_A J_B uL uR : ℝ}
    (hJA : 0 < J_A) (hJB : 0 < J_B) :
    let m : ℕ := m_s + 1
    let n : ℕ := n_s + 1
    let b : ℕ := m_s + n_s + 1
    let Δ : ℝ := uR - uL
    let Φ : ℝ := Δ / ((m : ℝ) / J_A + (n : ℝ) / J_B)
    let J : Fin (b + 1) → ℝ := fun k => if k.1 < m then J_A else J_B
    let u_star : Fin b → ℝ := fun i =>
      if i.1 + 1 ≤ m then uL + ((i.1 + 1 : ℕ) : ℝ) * (Φ / J_A)
      else uL + (m : ℝ) * (Φ / J_A) + (((i.1 + 1 - m : ℕ) : ℝ)) * (Φ / J_B)
    let u_unif : Fin b → ℝ := fun i => uL + ((i.1 + 1 : ℕ) : ℝ) * (Δ / ((m + n : ℕ) : ℝ))
    (∀ i : Fin b,
      J ⟨i.1, by omega⟩ * (extVal uL uR u_star (i.1 + 1) - extVal uL uR u_star i.1) -
      J ⟨i.1 + 1, by omega⟩ * (extVal uL uR u_star (i.1 + 2) - extVal uL uR u_star (i.1 + 1)) = 0) ∧
    weightedDirichletEnergy J uL uR u_star =
      (1 / 2 : ℝ) * J_A * J_B * Δ ^ 2 / ((m : ℝ) * J_B + (n : ℝ) * J_A) ∧
    weightedDirichletEnergy J uL uR u_unif - weightedDirichletEnergy J uL uR u_star =
      ((m : ℝ) * (n : ℝ) * (J_A - J_B) ^ 2) /
        (2 * ((m : ℝ) + (n : ℝ)) ^ 2 * ((m : ℝ) * J_B + (n : ℝ) * J_A)) * Δ ^ 2 ∧
    (J_A ≠ J_B → Δ ≠ 0 →
      weightedDirichletEnergy J uL uR u_star < weightedDirichletEnergy J uL uR u_unif) := by
  intro m n b Δ Φ J u_star u_unif
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (Nat.succ_pos m_s)
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (Nat.succ_pos n_s)
  have hmn_pos : (0 : ℝ) < (m : ℝ) + (n : ℝ) := by linarith
  have hR_pos : 0 < (m : ℝ) / J_A + (n : ℝ) / J_B := by positivity
  have hden_pos : 0 < (m : ℝ) * J_B + (n : ℝ) * J_A := by positivity
  have hΦ_end : uL + (m : ℝ) * (Φ / J_A) + (n : ℝ) * (Φ / J_B) = uR := by
    have hmul : (m : ℝ) * (Φ / J_A) + (n : ℝ) * (Φ / J_B) = Φ * ((m : ℝ) / J_A + (n : ℝ) / J_B) := by ring
    rw [add_assoc, hmul]
    dsimp only [Φ, Δ]
    field_simp [hR_pos.ne']
    ring
  have hext_star : ∀ k : ℕ, k ≤ b + 1 →
      extVal uL uR u_star k =
        if k ≤ m then uL + (k : ℝ) * (Φ / J_A)
        else uL + (m : ℝ) * (Φ / J_A) + ((k - m : ℕ) : ℝ) * (Φ / J_B) := by
    intro k hk
    by_cases h0 : k = 0
    · subst h0; simp [extVal, m]
    · by_cases hle : k ≤ b
      · have hsub : k - 1 + 1 = k := by omega
        simp only [extVal, h0, ↓reduceDIte, hle, u_star, hsub]
      · have hk_eq : k = m + n := by omega
        have hnot : ¬ (m + n ≤ m) := by omega
        have hkm : m + n - m = n := by omega
        simp only [extVal, h0, ↓reduceDIte, hle]
        rw [hk_eq]
        simp only [hnot, ↓reduceIte, hkm]
        exact hΦ_end.symm
  have hflux : ∀ k : Fin (b + 1),
      J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) = Φ := by
    intro k
    rw [hext_star (k.1 + 1) (by omega), hext_star k.1 (by omega)]
    by_cases hlt : k.1 < m
    · have hle1 : k.1 + 1 ≤ m := by omega
      have hle0 : k.1 ≤ m := by omega
      simp only [J, hlt, ↓reduceIte, hle1, hle0]
      push_cast
      field_simp [hJA.ne']
      ring
    · have hnot1 : ¬ (k.1 + 1 ≤ m) := by omega
      by_cases heq : k.1 = m
      · have hle0 : k.1 ≤ m := by omega
        have h1m : k.1 + 1 - m = 1 := by omega
        simp only [J, hlt, ↓reduceIte, hnot1, hle0, h1m]
        rw [heq]
        push_cast
        field_simp [hJB.ne']
        ring
      · have hnot0 : ¬ (k.1 ≤ m) := by omega
        have hstep_nat : k.1 + 1 - m = (k.1 - m) + 1 := by omega
        simp only [J, hlt, ↓reduceIte, hnot1, hnot0, hstep_nat]
        push_cast
        field_simp [hJB.ne']
        ring
  have hkkt : ∀ i : Fin b,
      J ⟨i.1, by omega⟩ * (extVal uL uR u_star (i.1 + 1) - extVal uL uR u_star i.1) -
      J ⟨i.1 + 1, by omega⟩ * (extVal uL uR u_star (i.1 + 2) - extVal uL uR u_star (i.1 + 1)) = 0 := by
    intro i
    have h1 := hflux ⟨i.1, by omega⟩
    have h2 := hflux ⟨i.1 + 1, by omega⟩
    dsimp only at h1 h2
    linarith
  have hcard_lt : (Finset.univ.filter fun k : Fin (b + 1) => k.1 < m).card = m := by
    have hbij : (Finset.univ.filter fun k : Fin (b + 1) => k.1 < m).card = (Finset.univ : Finset (Fin m)).card := by
      refine Finset.card_bij (fun k hk => ⟨k.1, (Finset.mem_filter.mp hk).2⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro a _ b' _ h; exact Fin.ext (congrArg (fun x : Fin m => x.1) h)
      · intro j _; exact ⟨⟨j.1, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, by ext; rfl⟩
    simpa using hbij
  have hcard_ge : (Finset.univ.filter fun k : Fin (b + 1) => ¬ k.1 < m).card = n := by
    have htot := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin (b + 1))))
      (p := fun k : Fin (b + 1) => k.1 < m)
    rw [hcard_lt, Finset.card_univ, Fintype.card_fin] at htot
    omega
  have hE_star : weightedDirichletEnergy J uL uR u_star =
      (1 / 2 : ℝ) * J_A * J_B * Δ ^ 2 / ((m : ℝ) * J_B + (n : ℝ) * J_A) := by
    unfold weightedDirichletEnergy
    have hterm : ∀ k : Fin (b + 1),
        J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2 =
        if k.1 < m then Φ ^ 2 / J_A else Φ ^ 2 / J_B := by
      intro k
      have hf := hflux k
      have hJk_pos : 0 < J k := by dsimp only [J]; split_ifs <;> assumption
      have hdiff : extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1 = Φ / J k := by
        field_simp [hJk_pos.ne']
        linarith
      rw [hdiff]
      dsimp only [J]
      split_ifs
      · field_simp [hJA.ne']
      · field_simp [hJB.ne']
    have hsum : ∑ k : Fin (b + 1), J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2 =
        (m : ℝ) * (Φ ^ 2 / J_A) + (n : ℝ) * (Φ ^ 2 / J_B) := by
      calc
        ∑ k : Fin (b + 1), J k * (extVal uL uR u_star (k.1 + 1) - extVal uL uR u_star k.1) ^ 2
            = ∑ k : Fin (b + 1), if k.1 < m then Φ ^ 2 / J_A else Φ ^ 2 / J_B :=
              Finset.sum_congr rfl fun k _ => hterm k
        _ = (∑ _k ∈ Finset.univ.filter (fun k : Fin (b + 1) => k.1 < m), Φ ^ 2 / J_A) +
            (∑ _k ∈ Finset.univ.filter (fun k : Fin (b + 1) => ¬ k.1 < m), Φ ^ 2 / J_B) :=
              Finset.sum_ite _ _
        _ = (m : ℝ) * (Φ ^ 2 / J_A) + (n : ℝ) * (Φ ^ 2 / J_B) := by
              rw [Finset.sum_const, Finset.sum_const, hcard_lt, hcard_ge]
              simp [nsmul_eq_mul]
    rw [hsum]
    dsimp only [Φ]
    have hR_eq : (m : ℝ) / J_A + (n : ℝ) / J_B = ((m : ℝ) * J_B + (n : ℝ) * J_A) / (J_A * J_B) := by
      field_simp [hJA.ne', hJB.ne']
    rw [hR_eq]
    field_simp [hJA.ne', hJB.ne', hden_pos.ne']
  have hext_unif : ∀ k : ℕ, k ≤ b + 1 →
      extVal uL uR u_unif k = uL + (k : ℝ) * (Δ / ((m + n : ℕ) : ℝ)) := by
    intro k hk
    by_cases h0 : k = 0
    · subst h0; simp [extVal]
    · by_cases hle : k ≤ b
      · have hsub : k - 1 + 1 = k := by omega
        simp only [extVal, h0, ↓reduceDIte, hle, u_unif, hsub]
      · have hk_eq : k = m + n := by omega
        simp only [extVal, h0, ↓reduceDIte, hle]
        rw [hk_eq]
        have hmn_nat_pos : (0 : ℝ) < ((m + n : ℕ) : ℝ) := by exact_mod_cast (show 0 < m + n by omega)
        dsimp only [Δ]
        field_simp [hmn_nat_pos.ne']
        ring
  have hE_unif : weightedDirichletEnergy J uL uR u_unif =
      (1 / 2 : ℝ) * ((m : ℝ) * J_A + (n : ℝ) * J_B) * (Δ / ((m : ℝ) + (n : ℝ))) ^ 2 := by
    unfold weightedDirichletEnergy
    have hstep_u : ∀ k : Fin (b + 1),
        extVal uL uR u_unif (k.1 + 1) - extVal uL uR u_unif k.1 = Δ / ((m : ℝ) + (n : ℝ)) := by
      intro k
      rw [hext_unif (k.1 + 1) (by omega), hext_unif k.1 (by omega)]
      push_cast
      ring
    have hsum : ∑ k : Fin (b + 1), J k * (extVal uL uR u_unif (k.1 + 1) - extVal uL uR u_unif k.1) ^ 2 =
        ((m : ℝ) * J_A + (n : ℝ) * J_B) * (Δ / ((m : ℝ) + (n : ℝ))) ^ 2 := by
      calc
        ∑ k : Fin (b + 1), J k * (extVal uL uR u_unif (k.1 + 1) - extVal uL uR u_unif k.1) ^ 2
            = ∑ k : Fin (b + 1), J k * (Δ / ((m : ℝ) + (n : ℝ))) ^ 2 :=
              Finset.sum_congr rfl fun k _ => by rw [hstep_u k]
        _ = (∑ k : Fin (b + 1), J k) * (Δ / ((m : ℝ) + (n : ℝ))) ^ 2 := (Finset.sum_mul _ _ _).symm
        _ = ((m : ℝ) * J_A + (n : ℝ) * J_B) * (Δ / ((m : ℝ) + (n : ℝ))) ^ 2 := by
              congr 1
              calc
                ∑ k : Fin (b + 1), J k
                    = (∑ _k ∈ Finset.univ.filter (fun k : Fin (b + 1) => k.1 < m), J_A) +
                      (∑ _k ∈ Finset.univ.filter (fun k : Fin (b + 1) => ¬ k.1 < m), J_B) :=
                        Finset.sum_ite _ _
                _ = (m : ℝ) * J_A + (n : ℝ) * J_B := by
                      rw [Finset.sum_const, Finset.sum_const, hcard_lt, hcard_ge]
                      simp [nsmul_eq_mul]
    rw [hsum]
    ring
  have hgap : weightedDirichletEnergy J uL uR u_unif - weightedDirichletEnergy J uL uR u_star =
      ((m : ℝ) * (n : ℝ) * (J_A - J_B) ^ 2) /
        (2 * ((m : ℝ) + (n : ℝ)) ^ 2 * ((m : ℝ) * J_B + (n : ℝ) * J_A)) * Δ ^ 2 := by
    rw [hE_unif, hE_star]
    field_simp [hmn_pos.ne', hden_pos.ne']
    ring
  refine ⟨hkkt, hE_star, hgap, ?_⟩
  intro hne hΔ
  have hsqJ : 0 < (J_A - J_B) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have hsqΔ : 0 < Δ ^ 2 := sq_pos_of_ne_zero hΔ
  have hpos : 0 < ((m : ℝ) * (n : ℝ) * (J_A - J_B) ^ 2) /
      (2 * ((m : ℝ) + (n : ℝ)) ^ 2 * ((m : ℝ) * J_B + (n : ℝ) * J_A)) * Δ ^ 2 := by positivity
  linarith

/-- 6. Heterogeneous Living Medium Wave-Speed Contrast, Snell Refraction & Fresnel Energy Conservation.
For a fast medium (`J_A`) meeting a slower medium (`J_B`, `0 < J_B < J_A`) with uniform oscillator
mass `m > 0`, wave speeds satisfy `c_A > c_B > 0`, refractive index `n_BA = c_A / c_B > 1`,
Snell refraction bends oblique rays strictly toward the normal (`0 < s_t < s_i`), and the
Fresnel reflection/transmission coefficients obey exact energy-flux conservation
`R^2 + (Z_B / Z_A) * T^2 = 1` with strictly nonzero reflection `0 < R < 1`. -/
theorem heterogeneous_living_clr_wave_speed_and_snell_fresnel_law
    {J_A J_B m s_i : ℝ} (hJB : 0 < J_B) (hJBA : J_B < J_A) (hm : 0 < m)
    (hsi0 : 0 < s_i) (hsi1 : s_i < 1) :
    let c_A : ℝ := Real.sqrt (J_A / m)
    let c_B : ℝ := Real.sqrt (J_B / m)
    let n_BA : ℝ := c_A / c_B
    let s_t : ℝ := s_i / n_BA
    let Z_A : ℝ := Real.sqrt (m * J_A)
    let Z_B : ℝ := Real.sqrt (m * J_B)
    let R_amp : ℝ := (Z_A - Z_B) / (Z_A + Z_B)
    let T_amp : ℝ := 2 * Z_A / (Z_A + Z_B)
    (0 < c_B ∧ c_B < c_A ∧ 1 < n_BA) ∧
    (0 < s_t ∧ s_t < s_i ∧ s_t < 1) ∧
    (0 < R_amp ∧ R_amp < 1 ∧ 0 < T_amp ∧ R_amp ^ 2 + (Z_B / Z_A) * T_amp ^ 2 = 1) := by
  intro c_A c_B n_BA s_t Z_A Z_B R_amp T_amp
  have hJA : 0 < J_A := lt_trans hJB hJBA
  have hcB : 0 < c_B := Real.sqrt_pos.mpr (div_pos hJB hm)
  have hcBA : c_B < c_A := Real.sqrt_lt_sqrt (div_nonneg hJB.le hm.le) (div_lt_div_of_pos_right hJBA hm)
  have hn1 : 1 < n_BA := (one_lt_div hcB).mpr hcBA
  have hn0 : 0 < n_BA := lt_trans zero_lt_one hn1
  have hst0 : 0 < s_t := div_pos hsi0 hn0
  have hst_lt : s_t < s_i := (div_lt_iff₀ hn0).mpr (by nlinarith)
  have hZB : 0 < Z_B := Real.sqrt_pos.mpr (mul_pos hm hJB)
  have hZA : 0 < Z_A := Real.sqrt_pos.mpr (mul_pos hm hJA)
  have hZBA : Z_B < Z_A := Real.sqrt_lt_sqrt (mul_nonneg hm.le hJB.le) (mul_lt_mul_of_pos_left hJBA hm)
  have hZsum : 0 < Z_A + Z_B := by linarith
  have hR0 : 0 < R_amp := div_pos (by linarith) hZsum
  have hR1 : R_amp < 1 := (div_lt_one hZsum).mpr (by linarith)
  have hT0 : 0 < T_amp := div_pos (by linarith) hZsum
  have hcons : R_amp ^ 2 + (Z_B / Z_A) * T_amp ^ 2 = 1 := by
    dsimp only [R_amp, T_amp]
    field_simp [hZA.ne', hZsum.ne']
    ring
  exact ⟨⟨hcB, hcBA, hn1⟩, ⟨hst0, hst_lt, lt_trans hst_lt hsi1⟩, ⟨hR0, hR1, hT0, hcons⟩⟩

/-- 7. Multi-Level Heterogeneous Living Free-Capital Lyapunov Balance & Undamped Hamiltonian Limit.
On an arbitrary multi-level adaptive living tree `(C, E)` with distinct cell masses `m c > 0`,
distinct strand weights `w e > 0`, spatially varying local coordinations `r e > 0`, scale-invariant
per-mass damping `γ ≥ 0`, and living CLR rate `η ≥ 0`, the inertial free-capital Lyapunov
functional `L(t) = ∑_e w_e (J(K_e) cos Δθ_e - K_e^2 / r_e) - ∑_c (m_c / 2) v_c^2` obeys exact
monotonic ascent `L'(t) = γ ∑_c m_c v_c^2 + η ∑_e w_e g_clr(e)^2 ≥ 0` (and exact conservation
`L'(t) = 0` in the undamped frozen limit `γ = 0, η = 0`). -/
theorem recursive_multilevel_living_lyapunov_balance
    {C E : Type*} [Fintype C] [Fintype E] [DecidableEq C]
    (src dst : E → C)
    (J R : ℝ → ℝ) (hJ : ∀ x, HasDerivAt J (R x) x)
    (m : C → ℝ) (hm : ∀ c, 0 < m c)
    (w : E → ℝ) (hw : ∀ e, 0 < w e)
    (r : E → ℝ)
    {γ η t : ℝ} (hγ : 0 ≤ γ) (hη : 0 ≤ η)
    (θ v : C → ℝ → ℝ) (K : E → ℝ → ℝ)
    (hθ : ∀ c, HasDerivAt (θ c) (v c t) t)
    (hv : ∀ c, HasDerivAt (v c)
      (((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
        γ * m c * v c t) / m c) t)
    (hK : ∀ e, HasDerivAt (K e)
      (η * (R (K e t) * Real.cos (θ (dst e) t - θ (src e) t) - 2 * K e t / r e)) t) :
    let F : ℝ → ℝ := fun s =>
      ∑ e : E, w e * (J (K e s) * Real.cos (θ (dst e) s - θ (src e) s) - (K e s) ^ 2 / r e)
    let Tkin : ℝ → ℝ := fun s => ∑ c : C, (m c / 2) * (v c s) ^ 2
    let L : ℝ → ℝ := fun s => F s - Tkin s
    let g_clr : E → ℝ := fun e => R (K e t) * Real.cos (θ (dst e) t - θ (src e) t) - 2 * K e t / r e
    let diss : ℝ := γ * (∑ c : C, m c * (v c t) ^ 2) + η * (∑ e : E, w e * (g_clr e) ^ 2)
    HasDerivAt L diss t ∧
    0 ≤ diss ∧
    (γ = 0 → η = 0 → HasDerivAt L 0 t) := by
  intro F Tkin L g_clr diss
  have hF_edge : ∀ e : E, HasDerivAt
      (fun s => w e * (J (K e s) * Real.cos (θ (dst e) s - θ (src e) s) - (K e s) ^ 2 / r e))
      (η * w e * (g_clr e) ^ 2 -
        w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) t := by
    intro e
    have hJK : HasDerivAt (fun s => J (K e s)) (R (K e t) * (η * g_clr e)) t :=
      (hJ (K e t)).comp t (hK e)
    have hdiff : HasDerivAt (fun s => θ (dst e) s - θ (src e) s) (v (dst e) t - v (src e) t) t :=
      (hθ (dst e)).sub (hθ (src e))
    have hcos : HasDerivAt (fun s => Real.cos (θ (dst e) s - θ (src e) s))
        (-Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) t :=
      (Real.hasDerivAt_cos _).comp t hdiff
    have hprod := hJK.mul hcos
    have hsq : HasDerivAt (fun s => (K e s) ^ 2 / r e)
        ((2 * (K e t) ^ (2 - 1) * (η * g_clr e)) / r e) t :=
      ((hK e).pow 2).div_const (r e)
    have hsub := (hprod.sub hsq).const_mul (w e)
    convert hsub using 1
    simp only [g_clr]
    ring
  have hF : HasDerivAt F
      ((∑ e : E, η * w e * (g_clr e) ^ 2) -
       (∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t))) t := by
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun e _ => hF_edge e
    convert hsum using 1
    rw [Finset.sum_sub_distrib]
  have hT_cell : ∀ c : C, HasDerivAt
      (fun s => (m c / 2) * (v c s) ^ 2)
      (v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) -
       γ * m c * (v c t) ^ 2) t := by
    intro c
    have hmc_ne : m c ≠ 0 := (hm c).ne'
    have hsq := ((hv c).pow 2).const_mul (m c / 2)
    convert hsq using 1
    field_simp [hmc_ne]
    ring
  have hT : HasDerivAt Tkin
      ((∑ c : C, v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0))) -
       (∑ c : C, γ * m c * (v c t) ^ 2)) t := by
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun c _ => hT_cell c
    convert hsum using 1
    rw [Finset.sum_sub_distrib]
  have helastic :
      (∑ c : C, v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0))) =
      -(∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) := by
    have h1 :
        ∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) =
        ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t := by
      calc
        ∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)
            = ∑ c : C, ∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v c t else 0 := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
        _ = ∑ e : E, ∑ c : C, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v c t else 0 :=
              Finset.sum_comm
        _ = ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t := by
              simp [Finset.sum_ite_eq]
    have h2 :
        ∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) =
        ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t := by
      calc
        ∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)
            = ∑ c : C, ∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v c t else 0 := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
        _ = ∑ e : E, ∑ c : C, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v c t else 0 :=
              Finset.sum_comm
        _ = ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t := by
              simp [Finset.sum_ite_eq]
    calc
      ∑ c : C, v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0))
          = (∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) -
            (∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) else 0)) := by
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun c _ => by ring
      _ = (∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (src e) t) -
          (∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * v (dst e) t) := by rw [h1, h2]
      _ = -(∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t) * (v (dst e) t - v (src e) t)) := by
            rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun e _ => by ring
  have hL : HasDerivAt L diss t := by
    have hsub := hF.sub hT
    convert hsub using 1
    rw [helastic]
    have h_eta : ∑ e : E, η * w e * (g_clr e) ^ 2 = η * ∑ e : E, w e * (g_clr e) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun e _ => by ring
    have h_gam : ∑ c : C, γ * m c * (v c t) ^ 2 = γ * ∑ c : C, m c * (v c t) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => by ring
    dsimp only [diss]
    rw [h_eta, h_gam]
    ring
  have hdiss_nonneg : 0 ≤ diss := by
    dsimp only [diss]
    refine add_nonneg ?_ ?_
    · exact mul_nonneg hγ (Finset.sum_nonneg fun c _ => mul_nonneg (hm c).le (sq_nonneg _))
    · exact mul_nonneg hη (Finset.sum_nonneg fun e _ => mul_nonneg (hw e).le (sq_nonneg _))
  refine ⟨hL, hdiss_nonneg, ?_⟩
  intro hγ0 hη0
  have hd0 : diss = 0 := by simp [diss, hγ0, hη0]
  simpa [hd0] using hL

/-- 8. 3-Level Adaptive Tree Exact Mass Conservation & Super-Block Compression Bound.
For any 3-level partition of an `L × L` lattice (`L ≥ 1`) with coarsening factor `b ≥ 2` per level
(`L0: 1×1`, `L1: b×b`, `L2: b²×b²`) covering `n0 + b² n1 + b⁴ n2 = L²`, total mass is conserved
identically, active DOF fraction lies strictly in `[1/b⁴, 1]` (`[1/256, 1]` for `b = 4`), and
merging `b²` quiet `L1` blocks into `1` `L2` super-block preserves total area while strictly
reducing active cell count by `b² - 1 ≥ 3`. -/
theorem three_level_graded_tree_mass_conservation_and_dof_compression
    {b L n0 n1 n2 : ℕ} (hb : 2 ≤ b) (hL : 0 < L)
    (hcov : n0 + b ^ 2 * n1 + b ^ 4 * n2 = L ^ 2)
    {m0 : ℝ} :
    ((n0 : ℝ) * m0 + (n1 : ℝ) * ((b : ℝ) ^ 2 * m0) + (n2 : ℝ) * ((b : ℝ) ^ 4 * m0) =
      (L : ℝ) ^ 2 * m0) ∧
    (1 / (b : ℝ) ^ 4 ≤ ((n0 + n1 + n2 : ℕ) : ℝ) / (L : ℝ) ^ 2 ∧
     ((n0 + n1 + n2 : ℕ) : ℝ) / (L : ℝ) ^ 2 ≤ 1) ∧
    (b ^ 2 ≤ n1 →
      n0 + b ^ 2 * (n1 - b ^ 2) + b ^ 4 * (n2 + 1) = L ^ 2 ∧
      (n0 + (n1 - b ^ 2) + (n2 + 1)) + (b ^ 2 - 1) = n0 + n1 + n2 ∧
      3 ≤ b ^ 2 - 1) := by
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 0 < 2) hb)
  have hL2_pos : (0 : ℝ) < (L : ℝ) ^ 2 := by
    have : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
    positivity
  have hcov_r : (n0 : ℝ) + (b : ℝ) ^ 2 * (n1 : ℝ) + (b : ℝ) ^ 4 * (n2 : ℝ) = (L : ℝ) ^ 2 := by
    exact_mod_cast hcov
  have hmass : (n0 : ℝ) * m0 + (n1 : ℝ) * ((b : ℝ) ^ 2 * m0) + (n2 : ℝ) * ((b : ℝ) ^ 4 * m0) =
      (L : ℝ) ^ 2 * m0 := by
    rw [← hcov_r]; ring
  have hb2_ge : (1 : ℝ) ≤ (b : ℝ) ^ 2 := by
    have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
    nlinarith
  have hb4_ge_b2 : (b : ℝ) ^ 2 ≤ (b : ℝ) ^ 4 := by nlinarith
  have hb4_ge_1 : (1 : ℝ) ≤ (b : ℝ) ^ 4 := by linarith
  have hlo_mul : (L : ℝ) ^ 2 ≤ (b : ℝ) ^ 4 * ((n0 + n1 + n2 : ℕ) : ℝ) := by
    rw [← hcov_r]
    push_cast
    have hn0 : (0 : ℝ) ≤ (n0 : ℝ) := Nat.cast_nonneg n0
    have hn1 : (0 : ℝ) ≤ (n1 : ℝ) := Nat.cast_nonneg n1
    nlinarith
  have hhi_mul : ((n0 + n1 + n2 : ℕ) : ℝ) ≤ (L : ℝ) ^ 2 := by
    rw [← hcov_r]
    push_cast
    have hn1 : (0 : ℝ) ≤ (n1 : ℝ) := Nat.cast_nonneg n1
    have hn2 : (0 : ℝ) ≤ (n2 : ℝ) := Nat.cast_nonneg n2
    nlinarith
  have hlo : 1 / (b : ℝ) ^ 4 ≤ ((n0 + n1 + n2 : ℕ) : ℝ) / (L : ℝ) ^ 2 := by
    rw [div_le_div_iff₀ (by positivity) hL2_pos]
    linarith
  have hhi : ((n0 + n1 + n2 : ℕ) : ℝ) / (L : ℝ) ^ 2 ≤ 1 := (div_le_one hL2_pos).mpr hhi_mul
  refine ⟨hmass, ⟨hlo, hhi⟩, ?_⟩
  intro hge
  have hb2_ge4 : 4 ≤ b ^ 2 := by nlinarith
  have hpow4 : b ^ 4 = b ^ 2 * b ^ 2 := by ring
  refine ⟨?_, ?_, by omega⟩
  · zify [hge] at hcov ⊢
    linarith
  · omega

/-- 9. Heterogeneous Living `CliffordCLR` Interface Bond-Bruising Law.
At a heterogeneous living interface with equilibrium couplings `K_A > 0` (`r_A > 0`) on the fast
side and `K_B > 0` (`r_B > 0`) on the slow side, any nonzero refracted wave gradients
`0 < |δ_A| ≤ π` and `0 < |δ_B| ≤ π` produce strictly negative quadratic living bond-bruising drift
on BOTH sides (`≤ -(2 η / π²) δ² R_U1(K_*) < 0`), while frozen bonds (`η = 0`) have zero drift. -/
theorem heterogeneous_living_interface_bond_bruising_law
    {η r_A r_B K_A K_B δ_A δ_B : ℝ}
    (hη : 0 < η) (hrA : 0 < r_A) (hrB : 0 < r_B)
    (hKA : 0 < K_A) (hKB : 0 < K_B)
    (hbalA : R_U1 K_A = 2 * K_A / r_A) (hbalB : R_U1 K_B = 2 * K_B / r_B)
    (hδA0 : δ_A ≠ 0) (hδA_le : |δ_A| ≤ Real.pi)
    (hδB0 : δ_B ≠ 0) (hδB_le : |δ_B| ≤ Real.pi) :
    alignedCliffordCLR_U1 η r_A (Real.cos δ_A) K_A ≤
      -(2 * η / Real.pi ^ 2) * δ_A ^ 2 * R_U1 K_A ∧
    alignedCliffordCLR_U1 η r_A (Real.cos δ_A) K_A < 0 ∧
    alignedCliffordCLR_U1 η r_B (Real.cos δ_B) K_B ≤
      -(2 * η / Real.pi ^ 2) * δ_B ^ 2 * R_U1 K_B ∧
    alignedCliffordCLR_U1 η r_B (Real.cos δ_B) K_B < 0 ∧
    alignedCliffordCLR_U1 0 r_A (Real.cos δ_A) K_A = 0 ∧
    alignedCliffordCLR_U1 0 r_B (Real.cos δ_B) K_B = 0 := by
  have hbruise : ∀ {r K δ : ℝ}, 0 < r → 0 < K → R_U1 K = 2 * K / r → δ ≠ 0 → |δ| ≤ Real.pi →
      alignedCliffordCLR_U1 η r (Real.cos δ) K ≤ -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K ∧
      alignedCliffordCLR_U1 η r (Real.cos δ) K < 0 := by
    intro r K δ hr hK hbal hδ0 hδle
    have hRpos : 0 < R_U1 K := by rw [hbal]; positivity
    have hsin_sq : 1 - Real.cos δ = 2 * (Real.sin (δ / 2)) ^ 2 := by
      have hc := Real.cos_two_mul (δ / 2)
      have h2 : 2 * (δ / 2) = δ := by ring
      rw [h2] at hc
      nlinarith [Real.sin_sq_add_cos_sq (δ / 2)]
    have hsin_lb : (2 / Real.pi) * |δ / 2| ≤ Real.sin |δ / 2| := by
      have habs : |δ / 2| ≤ Real.pi / 2 := by
        rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        linarith
      exact Real.mul_le_sin (abs_nonneg (δ / 2)) habs
    have hsin_sq_abs : Real.sin |δ / 2| ^ 2 = Real.sin (δ / 2) ^ 2 := by
      rcases le_total 0 (δ / 2) with h | h
      · rw [abs_of_nonneg h]
      · rw [abs_of_nonpos h, Real.sin_neg, neg_sq]
    have hcos_ub : 2 / Real.pi ^ 2 * δ ^ 2 ≤ 1 - Real.cos δ := by
      have hsq : ((2 / Real.pi) * |δ / 2|) ^ 2 ≤ Real.sin |δ / 2| ^ 2 :=
        pow_le_pow_left₀ (by positivity) hsin_lb 2
      rw [hsin_sq_abs] at hsq
      have hlhs : ((2 / Real.pi) * |δ / 2|) ^ 2 = δ ^ 2 / Real.pi ^ 2 := by
        rw [mul_pow, sq_abs]; ring
      rw [hlhs] at hsq
      have h2eq : 2 / Real.pi ^ 2 * δ ^ 2 = 2 * (δ ^ 2 / Real.pi ^ 2) := by ring
      linarith
    have hdrift : alignedCliffordCLR_U1 η r (Real.cos δ) K = -η * (1 - Real.cos δ) * R_U1 K := by
      unfold alignedCliffordCLR_U1
      rw [hbal]
      ring
    have hub : alignedCliffordCLR_U1 η r (Real.cos δ) K ≤ -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K := by
      rw [hdrift]
      have hmul := mul_le_mul_of_nonneg_left hcos_ub (mul_nonneg hη.le hRpos.le)
      have hscale : η * R_U1 K * (2 / Real.pi ^ 2 * δ ^ 2) = (2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K := by ring
      have hrhs : η * R_U1 K * (1 - Real.cos δ) = η * (1 - Real.cos δ) * R_U1 K := by ring
      linarith
    have hneg : -(2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K < 0 := by
      have hδ2 : 0 < δ ^ 2 := sq_pos_of_ne_zero hδ0
      have hpos : 0 < (2 * η / Real.pi ^ 2) * δ ^ 2 * R_U1 K := by positivity
      linarith
    exact ⟨hub, lt_of_le_of_lt hub hneg⟩
  have hA := hbruise hrA hKA hbalA hδA0 hδA_le
  have hB := hbruise hrB hKB hbalB hδB0 hδB_le
  refine ⟨hA.1, hA.2, hB.1, hB.2, ?_, ?_⟩ <;> simp [alignedCliffordCLR_U1]

/-- 10. Direct `Foundation` Module 92 Recursive Conductance Match, Intensive Drift Fidelity & Maxwell Scale Bridge.
Proves exact equality between `MS-3`'s generalized `multilevelConductance` at equal-level interfaces
(`s_p = s_q = b`) and `Foundation` Module 92's certified `kirchhoffSeriesConductance`, and wires
`MS-3` directly into `Foundation`'s intensive 3-term `CliffordCLR` fidelity and Rung-0 Maxwell
timescale hierarchy. -/
theorem foundation_module92_and_maxwell_recursive_bridge_ms3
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
    multilevelConductance (b : ℝ) (b : ℝ) K_int K_bar K_int =
      kirchhoffSeriesConductance K_int K_bar b ∧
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
  have hmatch : multilevelConductance (b : ℝ) (b : ℝ) K_int K_bar K_int =
      kirchhoffSeriesConductance K_int K_bar b := by
    unfold multilevelConductance kirchhoffSeriesConductance
    have hb_cast : ((b - 1 : ℕ) : ℝ) = (b : ℝ) - 1 := by
      simpa using Nat.cast_sub (R := ℝ) hb1
    rw [hb_cast, one_div]
    congr 1
    ring
  have hkir := kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKi hKb
  have hfid := intensive_cliffordCLR_scaling_fidelity_u1_su2 (rEff := rEff) (cMacro := cMacro)
    I w c K ha hη hw_nonneg hw_sum hK_mem
  have hr_pos : 0 < r := by linarith
  have hM_pos : 0 < Mblk := by omega
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hKblk hM_pos r T_spec η_m k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hKblk hMblk r T_spec α η_m k_star hr hα hηm hk_star hclr_eq
  exact ⟨hmatch, ⟨hkir.1.1, hkir.1.2.2.2.2.1 hb, hkir.2.1.1⟩, hfid.1,
    ⟨hpart1.2.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩⟩

end

end Platonic.RecursiveMultilevelHandoff
