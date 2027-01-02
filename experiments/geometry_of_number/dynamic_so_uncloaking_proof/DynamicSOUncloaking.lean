import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

/-!
# Lean 4 Formal Companion — Experiment `R-J23` (`DynamicSOUncloaking.lean`)

Directly imports `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) and proves 6
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) establishing the mathematical foundations of
Experiment `R-J23` (*Zero-Knob Equilibrium Reset (`K ← K*`), Girth-8 Symplectic Uncloaking,
Quenched High-Noise Holonomy Breakdown, & Non-Stationary Crack Tracking*):

1. **`zero_knob_equilibrium_reset_pendant_escape`:**
   (a) **Exact Single-Site Clutter-Pendant Escape Margin & Noise-Tolerance Threshold:**
       Consider a single atom captured by `1` rogue clutter bond while surrounded by `d_s` aligned
       crystal neighbors (effective alignment `q ∈ (0, 1]`). Under `R-J22`'s floor pulse
       `K_e ← max(K_e, β K*)` (`0 < β < 1`), the rogue clutter bond stays at `1.00 K*` while dead
       crystal bonds lift only to `β K*`, yielding antipodal restoring stiffness `(d_s β q - 1) K*`
       and requiring `q > 1 / (d_s β)` (for `(111)` diamond rim `d_s = 3, β = 7/20`, `q > 20/21`!).
       Under the **zero-knob uniform bond-equilibrium reset** `K_e ← K*` (preserving relaxed frames
       `U`), both rogue and crystal bonds start at `K*`, strictly lifting the stiffness margin by
       `d_s (1 - β) q K* > 0` to `(d_s q - 1) K*` and slashing the escape threshold all the way
       down to `q > 1 / d_s` (`1/3` on `Dia111` rim, `1/5` on `3D` cubic rim, `1/2` on `(100)`!);
   (b) **Riemannian `O(D)` Second-Variation Instability:** Along any nontrivial smooth curve
       `U(τ) ∈ O(D)` through the antipodal clutter-locked state `U(0) = -I_D` (`U'(0) ≠ 0`),
       under `K_e ← K*` with `d_s * q > 1`, the local alignment objective has strictly positive
       second derivative `((d_s * q - 1) * K* / D) ‖U'(0)‖_F² > 0` (flipping the pendant strictly
       unstable for every `d_s ≥ 2` and `q > 1 / d_s`).
2. **`symplectic_generalized_quadrangle_exact_girth_eight`:**
   For **EVERY field `F`** (including `𝔽_4` for `2 × W(4)` and prime `𝔽_5` for `W(5)`), proves
   that the Levi (point-line incidence) graph of the symplectic generalized quadrangle `W(F)` in
   `F⁴` with standard non-degenerate alternating form
   `ω(x, y) = x₀ y₁ - x₁ y₀ + x₂ y₃ - x₃ y₂` has **exact girth ≥ 8 (`n_3 = n_4 = n_5 = n_6 = n_7 = 0`)**:
   - Bipartite (`n_3 = n_5 = n_7 = 0`, zero odd cycles);
   - Zero 4-cycles (`n_4 = 0`, two distinct points determine a unique line);
   - Zero 6-cycles (`n_6 = 0`, any totally isotropic subspace `W ⊆ F⁴` has `dim(W) ≤ 2`, so no
     three distinct points and three distinct totally isotropic lines can form a triangle of lines).
   Therefore ALL one-pass short-cycle holonomy baselines (`tri3`, `sq4`, AND `hex6`) have literally
   ZERO structural buried loops on `W(5)` and on cracked disjoint-union `2 × W(4)`.
3. **`quenched_holonomy_exponential_cycle_attenuation_and_clr_threshold`:**
   (a) **Exact Multiplicative `ℓ`-Cycle Attenuation vs. Single-Edge Alignment:** For any
       `q ∈ (0, 1)`, single-edge alignment `q` strictly dominates every `ℓ`-cycle holonomy `q^ℓ`
       (`ℓ ≥ 2`), with exact separation `q > q⁴ > q⁶ > 0` and relative decay `q^(ℓ - 1) < 1`;
   (b) **Exact `Foundation.CLR` Quenched-Noise Survival Threshold `c_crit = 4 / r`:** For all
       `K > 0`, whenever `c ≤ 4 / r`, `Foundation.CLR` drift `η (c R₀(K) - 2 K / r)` is strictly
       negative (`< 0`), forcing `r = 5` (`c_crit = 4/5 = 0.80`) to evaporate high-noise crystal
       bonds (`q < 0.80`), whereas raising `r` to `r = 7` (`c_crit = 4/7`) admits a positive
       ascent band whenever `c > 4 / r` while still killing random clutter (`|c_clut| < 4/7`).
4. **`nonstationary_dead_bond_obstruction_and_blind_reset_rehealing`:**
   (a) **Dead-Bond Obstruction Without Reset:** Even after a severed crack heals (`c(s) ≤ 1`),
       any bond starting at `0 < K(0) ≤ ε` obeys `K(t) ≤ ε * exp(η (1/2 - 2/r) t)` — so at
       `r = 5, η = 3/10, T = 180`, `K(180) ≤ ε * exp(27/5)` (`< 250 ε`), trapping unpulsed
       `10⁻¹²` bonds near zero across the entire horizon;
   (b) **Simultaneous Blind-Reset Re-Healing & New-Crack Uncloaking:** After `K_e(0⁺) = K*`,
       aligned healed Crack A (`c_A = 1`) is an exact positive equilibrium (`clrDrift = 0`), while
       newly opened subcritical Crack B (`c_B ≤ c_max < 4/r`) decays exponentially as
       `K_B(t) ≤ K* exp(-γ t)` (`γ = η (2/r - max(c_max, 0)/2) > 0`).
5. **`post_reset_free_capital_ascent_and_subcritical_decay`:**
   Exact autonomous post-reset `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR`
   Free-Capital ascent `dF_mat / dt ≥ 0` (zero permanent floor) paired with the exact subcritical
   exponential decay envelope from `K(0) ≤ K*`.
6. **`foundation_clifford_clr_anchor_rj23`:**
   Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) anchor bundling `Bessel.R0_lt_half`,
   `U(1)` `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`,
   `CliffordMotherPrimitive` (`U(1)` + `SU(2)`), and Rung-2 Module 92.
-/

namespace Platonic.DynamicSOUncloaking

open scoped BigOperators Function Matrix
open Foundation.Bessel
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

noncomputable section

/-- Real Frobenius inner product `∑ a b, A a b * B a b = (Aᵀ * B).trace`. -/
def frobInner {D : ℕ} (A B : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ a : Fin D, ∑ b : Fin D, A a b * B a b

/-- Squared Frobenius norm `‖A‖_F² = ∑ a b, (A a b)²`. -/
def frobNormSq {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  frobInner A A

/-- Real `SO(D)` `CliffordMotherPrimitive` Free Coherence Capital. -/
def matFreeCapital {n m D : ℕ} (g : BondGraph n m) (r : ℝ)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (U : Fin n → Matrix (Fin D) (Fin D) ℝ) (k : Fin m → ℝ) : ℝ :=
  ∑ e : Fin m, (k e * (((U (g.src e))ᵀ * R e * U (g.dst e)).trace / (D : ℝ)) - clrCost r (k e))

/-- Local field matrix `G_i = ∑_{e touching i} (k_e / D) (R_e U_j or R_eᵀ U_j)`. -/
def matLocalField {n m D : ℕ} (g : BondGraph n m)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (U : Fin n → Matrix (Fin D) (Fin D) ℝ) (k : Fin m → ℝ) (i : Fin n) :
    Matrix (Fin D) (Fin D) ℝ :=
  ∑ e : Fin m,
    ((if g.src e = i then (k e / (D : ℝ)) • (R e * U (g.dst e)) else 0) +
     (if g.dst e = i then (k e / (D : ℝ)) • ((R e)ᵀ * U (g.src e)) else 0))

/-- Skew-symmetric part `(M - Mᵀ) / 2`. -/
def skewPart {D : ℕ} (M : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  (1 / 2 : ℝ) • (M - Mᵀ)

private lemma frobInner_eq_trace {D : ℕ} (A B : Matrix (Fin D) (Fin D) ℝ) :
    frobInner A B = (Aᵀ * B).trace := by
  unfold frobInner
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

private lemma frobNormSq_nonneg {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) :
    0 ≤ frobNormSq A := by
  unfold frobNormSq frobInner
  exact Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => mul_self_nonneg (A a b)

private lemma frobNormSq_pos_of_ne_zero {D : ℕ} {A : Matrix (Fin D) (Fin D) ℝ} (hA : A ≠ 0) :
    0 < frobNormSq A := by
  have hex : ∃ a b : Fin D, A a b ≠ 0 := by
    by_contra hall
    push Not at hall
    apply hA
    ext a b
    exact hall a b
  obtain ⟨a0, b0, hab0⟩ := hex
  unfold frobNormSq frobInner
  have hsq : 0 < A a0 b0 * A a0 b0 := mul_self_pos.mpr hab0
  have hrow : 0 < ∑ b : Fin D, A a0 b * A a0 b :=
    Finset.sum_pos' (fun b _ => mul_self_nonneg _) ⟨b0, Finset.mem_univ b0, hsq⟩
  exact Finset.sum_pos' (fun a _ => Finset.sum_nonneg fun b _ => mul_self_nonneg _)
    ⟨a0, Finset.mem_univ a0, hrow⟩

private lemma orth_curve_first_second_trace {D : ℕ}
    (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ)
    (hU_orth : ∀ τ, (U τ)ᵀ * U τ = 1)
    (hderU : ∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ)
    (hderU' : ∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) :
    ((U' 0)ᵀ * U 0).trace = 0 ∧ (U''0ᵀ * U 0).trace = -frobNormSq (U' 0) := by
  have htr_eq : ∀ (M : Matrix (Fin D) (Fin D) ℝ),
      (Mᵀ * U 0).trace = ∑ a : Fin D, ∑ b : Fin D, M b a * U 0 b a := by
    intro M
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have hcol_norm : ∀ (a : Fin D) (τ : ℝ), ∑ c : Fin D, U τ c a * U τ c a = 1 := by
    intro a τ
    have h1 := congrFun (congrFun (hU_orth τ) a) a
    simpa [Matrix.mul_apply, Matrix.transpose_apply] using h1
  have hcol_d1 : ∀ (a : Fin D) (τ : ℝ),
      ∑ c : Fin D, (U' τ c a * U τ c a + U τ c a * U' τ c a) = 0 := by
    intro a τ
    have hd_g : HasDerivAt (fun s => ∑ c : Fin D, U s c a * U s c a)
        (∑ c : Fin D, (U' τ c a * U τ c a + U τ c a * U' τ c a)) τ :=
      HasDerivAt.fun_sum fun c _ => (hderU τ c a).mul (hderU τ c a)
    have hd_c : HasDerivAt (fun s => ∑ c : Fin D, U s c a * U s c a) 0 τ := by
      have hfun : (fun s => ∑ c : Fin D, U s c a * U s c a) = fun _ => (1 : ℝ) :=
        funext (hcol_norm a)
      rw [hfun]; exact hasDerivAt_const τ (1 : ℝ)
    exact hd_g.unique hd_c
  have hcol_d2 : ∀ (a : Fin D),
      ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) = 0 := by
    intro a
    have hd_g : HasDerivAt (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a))
        (∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a))) 0 := by
      refine HasDerivAt.fun_sum fun c _ => ?_
      have h1 := (hderU' c a).mul (hderU 0 c a)
      have h2 := (hderU 0 c a).mul (hderU' c a)
      convert h1.add h2 using 1; ring
    have hd_c : HasDerivAt (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a)) 0 0 := by
      have hfun : (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a)) =
          fun _ => (0 : ℝ) := funext (hcol_d1 a)
      rw [hfun]; exact hasDerivAt_const 0 (0 : ℝ)
    exact hd_g.unique hd_c
  have htr1 : ((U' 0)ᵀ * U 0).trace = 0 := by
    have hsum0 : ∑ a : Fin D, ∑ c : Fin D, (U' 0 c a * U 0 c a + U 0 c a * U' 0 c a) = 0 :=
      Finset.sum_eq_zero fun a _ => hcol_d1 a 0
    have h2tr : ∑ a : Fin D, ∑ c : Fin D, (U' 0 c a * U 0 c a + U 0 c a * U' 0 c a) =
        2 * ((U' 0)ᵀ * U 0).trace := by
      rw [htr_eq]
      have hpt : ∀ a c : Fin D, U' 0 c a * U 0 c a + U 0 c a * U' 0 c a =
          2 * (U' 0 c a * U 0 c a) := fun a c => by ring
      simp_rw [hpt, ← Finset.mul_sum]
    linarith
  have htr2 : (U''0ᵀ * U 0).trace = -frobNormSq (U' 0) := by
    have hsum0 : ∑ a : Fin D, ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) = 0 :=
      Finset.sum_eq_zero fun a _ => hcol_d2 a
    have hsplit : ∑ a : Fin D, ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) =
        2 * (U''0ᵀ * U 0).trace + 2 * frobNormSq (U' 0) := by
      rw [htr_eq]
      unfold frobNormSq frobInner
      simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun a c => U' 0 c a * U' 0 c a)]
    linarith
  exact ⟨htr1, htr2⟩

private lemma trace_linear_hasDerivAt {D : ℕ} (c : ℝ) (M : Matrix (Fin D) (Fin D) ℝ)
    (f : ℝ → Matrix (Fin D) (Fin D) ℝ) (f0' : Matrix (Fin D) (Fin D) ℝ)
    (hder : ∀ a b, HasDerivAt (fun τ => f τ a b) (f0' a b) 0) :
    HasDerivAt (fun τ => c * ((f τ)ᵀ * M).trace) (c * (f0'ᵀ * M).trace) 0 := by
  have htr_eq : ∀ (X : Matrix (Fin D) (Fin D) ℝ),
      (Xᵀ * M).trace = ∑ a : Fin D, ∑ b : Fin D, X b a * M b a := by
    intro X
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have hsum : HasDerivAt (fun τ => ∑ a : Fin D, ∑ b : Fin D, f τ b a * M b a)
      (∑ a : Fin D, ∑ b : Fin D, f0' b a * M b a) 0 := by
    refine HasDerivAt.fun_sum fun a _ => HasDerivAt.fun_sum fun b _ => ?_
    simpa using (hder b a).mul_const (M b a)
  have hmul := hsum.const_mul c
  simpa only [← htr_eq] using hmul

/-! ### Theorem 1: Zero-Knob Equilibrium Reset (`K ← K*`) Single-Site Clutter-Pendant Escape -/

/-- Theorem 1: Zero-Knob Equilibrium Reset (`K ← K*`) Single-Site Clutter-Pendant Escape &
Noise-Tolerance Advantage over Floor Pulse `β ∈ (0, 1)`.
(1) Algebraic margin and threshold expansion: resetting all bonds uniformly to `K*` strictly
    increases the antipodal escape stiffness over a floor pulse `β ∈ (0, 1)` by
    `d_s (1 - β) q K* > 0` and lowers the required effective crystal alignment threshold from
    `1 / (d_s β)` down to `1 / d_s` (instantiated at `Dia111` rim `d_s = 3, β = 7/20`:
    `20/21 → 1/3`, and at `3D` rim `d_s = 5, β = 7/20`: `4/7 → 1/5`);
(2) Exact Riemannian `O(D)` second-variation instability: along every nontrivial curve
    `U(τ) ∈ O(D)` through the antipodal clutter-locked pendant `U(0) = -I_D` (`U'(0) ≠ 0`),
    under `K ← K*` with `1 < d_s * q`, the local alignment objective has strictly positive
    second derivative `((d_s * q - 1) * K* / D) ‖U'(0)‖_F² > 0`. -/
theorem zero_knob_equilibrium_reset_pendant_escape :
    -- (1) Strict stiffness gain & noise-threshold relaxation over floor pulse β ∈ (0, 1)
    (∀ {d_s q β K_star : ℝ}, 0 < d_s → 0 < q → 0 < β → β < 1 → 0 < K_star →
      ((d_s * q - 1) * K_star) - ((d_s * β * q - 1) * K_star) = d_s * (1 - β) * q * K_star ∧
      0 < d_s * (1 - β) * q * K_star ∧
      1 / d_s < 1 / (d_s * β)) ∧
    -- Concrete Dia111 rim (d_s=3, β=7/20) and 3D rim (d_s=5, β=7/20) threshold contrast
    ((1 : ℝ) / 3 < 1 / ((3 : ℝ) * (7 / 20 : ℝ)) ∧
     1 / ((3 : ℝ) * (7 / 20 : ℝ)) = 20 / 21 ∧
     (1 : ℝ) / 5 < 1 / ((5 : ℝ) * (7 / 20 : ℝ)) ∧
     1 / ((5 : ℝ) * (7 / 20 : ℝ)) = 4 / 7) ∧
    -- (2) Exact Riemannian O(D) second-variation instability of antipodal clutter pendant under K ← K*
    (∀ {D : ℕ}, 0 < D → ∀ {d_s q K_star : ℝ}, 0 < K_star → 1 < d_s * q →
      ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_reset' := fun τ =>
        (K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (d_s * q * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      HasDerivAt F_reset' (((d_s * q - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      0 < ((d_s * q - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro d_s q β K_star hd hq hβ0 hβ1 hKs
    have hdiff : ((d_s * q - 1) * K_star) - ((d_s * β * q - 1) * K_star) =
        d_s * (1 - β) * q * K_star := by ring
    have hgain : 0 < d_s * (1 - β) * q * K_star := by
      have h1mβ : 0 < 1 - β := by linarith
      exact mul_pos (mul_pos (mul_pos hd h1mβ) hq) hKs
    have hthr : 1 / d_s < 1 / (d_s * β) := by
      have hdb_pos : 0 < d_s * β := mul_pos hd hβ0
      have hdb_lt : d_s * β < d_s := by nlinarith
      exact one_div_lt_one_div_of_lt hdb_pos hdb_lt
    exact ⟨hdiff, hgain, hthr⟩
  · refine ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩
  · intro D hD d_s q K_star hKs hgt U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_reset'
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    obtain ⟨_, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
    rw [hU0] at htr2
    have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
      have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hd2 : HasDerivAt F_reset' (((d_s * q - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U' U''0 hderU'
      have hb := trace_linear_hasDerivAt (d_s * q * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U' U''0 hderU'
      have hsum := ha.add hb
      rw [htr2, hI_d2] at hsum
      convert hsum using 1; ring
    have hpos : 0 < ((d_s * q - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0) :=
      mul_pos (div_pos (mul_pos (by linarith) hKs) hD_pos) (frobNormSq_pos_of_ne_zero hU'ne)
    exact ⟨hd2, hpos⟩

/-! ### Theorem 2: Symplectic Generalized Quadrangle `W(F)` Exact Girth `≥ 8` (All Fields `F`) -/

/-- Standard non-degenerate alternating symplectic form on `F⁴`:
`ω(x, y) = x₀ y₁ - x₁ y₀ + x₂ y₃ - x₃ y₂`. -/
def sympForm {F : Type*} [Field F] (x y : Fin 4 → F) : F :=
  x 0 * y 1 - x 1 * y 0 + x 2 * y 3 - x 3 * y 2

/-- Standard symplectic linear map `J : F⁴ → F⁴` satisfying `ω(x, y) = ∑ j, x j * (J y) j`. -/
def sympJ {F : Type*} [Field F] : (Fin 4 → F) →ₗ[F] (Fin 4 → F) where
  toFun y := ![y 1, -y 0, y 3, -y 2]
  map_add' x y := by
    ext i; fin_cases i <;> simp [Pi.add_apply, add_comm]
  map_smul' c x := by
    ext i; fin_cases i <;> simp [Pi.smul_apply]

private lemma sympJ_injective {F : Type*} [Field F] : Function.Injective (@sympJ F _) := by
  intro x y hxy
  ext i
  have h0 := congrFun hxy 0
  have h1 := congrFun hxy 1
  have h2 := congrFun hxy 2
  have h3 := congrFun hxy 3
  simp [sympJ] at h0 h1 h2 h3
  fin_cases i
  · exact h1
  · exact h0
  · exact h3
  · exact h2

private lemma sympForm_eq_dot_sympJ {F : Type*} [Field F] (x y : Fin 4 → F) :
    sympForm x y = ∑ j : Fin 4, x j * sympJ y j := by
  unfold sympForm
  rw [Fin.sum_univ_four]
  simp [sympJ]
  ring

private lemma sympForm_self {F : Type*} [Field F] (x : Fin 4 → F) :
    sympForm x x = 0 := by
  unfold sympForm; ring

private lemma sympForm_skew {F : Type*} [Field F] (x y : Fin 4 → F) :
    sympForm x y = -sympForm y x := by
  unfold sympForm; ring

/-- Key isotropic rank bound in `F⁴`: any three pairwise symplectic-orthogonal vectors in `F⁴`
are linearly dependent over `F` (so every totally isotropic subspace has dimension `≤ 2`). -/
private lemma isotropic_triple_not_linearIndependent {F : Type*} [Field F]
    (v : Fin 3 → (Fin 4 → F))
    (hiso : ∀ i j : Fin 3, sympForm (v i) (v j) = 0) :
    ¬ LinearIndependent F v := by
  intro hli
  -- Linear evaluation map Φ(x) = (ω(x, v 0), ω(x, v 1), ω(x, v 2))
  let Φ : (Fin 4 → F) →ₗ[F] (Fin 3 → F) :=
    { toFun := fun x k => sympForm x (v k)
      map_add' := fun x y => by
        ext k; simp only [sympForm, Pi.add_apply]; ring
      map_smul' := fun c x => by
        ext k; simp only [sympForm, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; ring }
  -- Every v_i lies in ker Φ
  have hsub : Submodule.span F (Set.range v) ≤ LinearMap.ker Φ := by
    rw [Submodule.span_le]
    rintro _ ⟨i, rfl⟩
    change v i ∈ LinearMap.ker Φ
    rw [LinearMap.mem_ker]
    ext k
    exact hiso i k
  -- Hence finrank (ker Φ) ≥ 3
  have hspan_rk : Module.finrank F (Submodule.span F (Set.range v)) = 3 := by
    rw [finrank_span_eq_card hli, Fintype.card_fin]
  have hker_ge : 3 ≤ Module.finrank F (LinearMap.ker Φ) := by
    have hle := Submodule.finrank_mono hsub
    omega
  -- Rank-nullity: finrank (range Φ) + finrank (ker Φ) = 4, so finrank (range Φ) ≤ 1
  have hrn := LinearMap.finrank_range_add_finrank_ker Φ
  have hdim4 : Module.finrank F (Fin 4 → F) = 4 := Module.finrank_fin_fun F
  rw [hdim4] at hrn
  have hrng_le : Module.finrank F (LinearMap.range Φ) ≤ 1 := by omega
  -- Every vector in range Φ is a scalar multiple of a single vector u0 : Fin 3 → F
  have hex_gen : ∃ u0 : Fin 3 → F, ∀ y ∈ LinearMap.range Φ, ∃ a : F, y = a • u0 := by
    by_cases h0 : Module.finrank F (LinearMap.range Φ) = 0
    · refine ⟨0, fun y hy => ⟨0, ?_⟩⟩
      have hbot : LinearMap.range Φ = ⊥ := Submodule.finrank_eq_zero.mp h0
      rw [hbot, Submodule.mem_bot] at hy
      simp [hy]
    · have h1 : Module.finrank F (LinearMap.range Φ) = 1 := by omega
      have hne_bot : LinearMap.range Φ ≠ ⊥ := fun h => h0 (by rw [h]; exact finrank_bot F _)
      obtain ⟨u0, hu0_mem, hu0_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hne_bot
      have hspan_le : Submodule.span F ({u0} : Set (Fin 3 → F)) ≤ LinearMap.range Φ := by
        rw [Submodule.span_singleton_le_iff_mem]; exact hu0_mem
      have hspan_rk1 : Module.finrank F (Submodule.span F ({u0} : Set (Fin 3 → F))) = 1 :=
        finrank_span_singleton hu0_ne
      have hspan_eq : Submodule.span F ({u0} : Set (Fin 3 → F)) = LinearMap.range Φ :=
        Submodule.eq_of_le_of_finrank_eq hspan_le (by omega)
      refine ⟨u0, fun y hy => ?_⟩
      rw [← hspan_eq, Submodule.mem_span_singleton] at hy
      obtain ⟨a, rfl⟩ := hy
      exact ⟨a, rfl⟩
  obtain ⟨u0, hu0⟩ := hex_gen
  -- Construct explicit nonzero c : Fin 3 → F orthogonal to u0
  have hex_c : ∃ c : Fin 3 → F, c ≠ 0 ∧ ∑ k : Fin 3, c k * u0 k = 0 := by
    by_cases hz : u0 0 = 0
    · refine ⟨![1, 0, 0], ?_, ?_⟩
      · intro h; have := congrFun h 0; simp at this
      · rw [Fin.sum_univ_three]; simp [hz]
    · refine ⟨![-u0 1, u0 0, 0], ?_, ?_⟩
      · intro h; have := congrFun h 1; simp at this; exact hz this
      · rw [Fin.sum_univ_three]; simp; ring
  obtain ⟨c, hc_ne, hc_orth⟩ := hex_c
  -- For every standard basis vector e_j, ∑ k, c k * (J (v k)) j = 0
  have hJ_zero : sympJ (∑ k : Fin 3, c k • v k) = 0 := by
    ext j
    have hmap : sympJ (∑ k : Fin 3, c k • v k) j = ∑ k : Fin 3, c k * sympJ (v k) j := by
      rw [map_sum]
      simp [Finset.sum_apply, map_smul, Pi.smul_apply, smul_eq_mul]
    rw [hmap, Pi.zero_apply]
    let ej : Fin 4 → F := Pi.single j (1 : F)
    have hej_eval : ∀ k : Fin 3, Φ ej k = sympJ (v k) j := by
      intro k
      change sympForm ej (v k) = sympJ (v k) j
      rw [sympForm_eq_dot_sympJ]
      rw [Finset.sum_eq_single j]
      · simp [ej]
      · intro b _ hbj; simp [ej, Pi.single_eq_of_ne hbj]
      · intro h; exact absurd (Finset.mem_univ j) h
    obtain ⟨a, ha⟩ := hu0 (Φ ej) ⟨ej, rfl⟩
    have hpt : ∀ k : Fin 3, c k * sympJ (v k) j = a * (c k * u0 k) := by
      intro k
      rw [← hej_eval k]
      have hk := congrFun ha k
      simp only [Pi.smul_apply, smul_eq_mul] at hk
      rw [hk]; ring
    simp_rw [hpt, ← Finset.mul_sum, hc_orth, mul_zero]
  have hsum_zero : ∑ k : Fin 3, c k • v k = 0 :=
    sympJ_injective (by rw [hJ_zero, map_zero])
  have hc_all_zero : ∀ k : Fin 3, c k = 0 :=
    Fintype.linearIndependent_iff.mp hli c hsum_zero
  exact hc_ne (funext hc_all_zero)

/-- Vertex of the Levi incidence graph of the symplectic generalized quadrangle `W(F)`:
either a 1D point `Sum.inl p` or a 2D totally isotropic line `Sum.inr L` in `F⁴`. -/
structure SympPoint (F : Type*) [Field F] where
  sub : Submodule F (Fin 4 → F)
  dim_eq : Module.finrank F sub = 1

/-- Totally isotropic 2D line in `(F⁴, ω)`. -/
structure SympLine (F : Type*) [Field F] where
  sub : Submodule F (Fin 4 → F)
  dim_eq : Module.finrank F sub = 2
  isotropic : ∀ x ∈ sub, ∀ y ∈ sub, sympForm x y = 0

/-- Bipartite incidence edge of the Levi graph `W(F)`: point `p` lies on totally isotropic line `L`. -/
def isSympEdge {F : Type*} [Field F] :
    (SympPoint F ⊕ SympLine F) → (SympPoint F ⊕ SympLine F) → Prop
  | Sum.inl p, Sum.inr L => p.sub ≤ L.sub
  | Sum.inr L, Sum.inl p => p.sub ≤ L.sub
  | _, _ => False

private lemma sympPoint_exists_nonzero {F : Type*} [Field F] (p : SympPoint F) :
    ∃ v : Fin 4 → F, v ∈ p.sub ∧ v ≠ 0 := by
  have hne : p.sub ≠ ⊥ := by
    intro h
    have := p.dim_eq
    rw [h, finrank_bot] at this
    omega
  exact Submodule.exists_mem_ne_zero_of_ne_bot hne

private lemma sympLine_eq_span_of_two_distinct_points {F : Type*} [Field F]
    {p1 p2 : SympPoint F} {L : SympLine F}
    (hne : p1 ≠ p2) (h1 : p1.sub ≤ L.sub) (h2 : p2.sub ≤ L.sub) :
    p1.sub ⊔ p2.sub = L.sub := by
  have hsub_ne : p1.sub ≠ p2.sub := fun h => hne (by cases p1; cases p2; simp_all)
  have hinf : p1.sub ⊓ p2.sub = ⊥ := by
    by_contra hnb
    obtain ⟨w, hw_mem, hw_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hnb
    have hpos : 1 ≤ Module.finrank F (p1.sub ⊓ p2.sub : Submodule F (Fin 4 → F)) := by
      have h1 := Submodule.finrank_mono
        ((Submodule.span_singleton_le_iff_mem w (p1.sub ⊓ p2.sub)).mpr hw_mem)
      rw [finrank_span_singleton hw_ne] at h1
      exact h1
    have hle1 : Module.finrank F (p1.sub ⊓ p2.sub : Submodule F (Fin 4 → F)) ≤ 1 := by
      have := Submodule.finrank_mono (inf_le_left : p1.sub ⊓ p2.sub ≤ p1.sub)
      rw [p1.dim_eq] at this; exact this
    have heq1 : Module.finrank F (p1.sub ⊓ p2.sub : Submodule F (Fin 4 → F)) = 1 := by omega
    have h1eq : p1.sub ⊓ p2.sub = p1.sub :=
      Submodule.eq_of_le_of_finrank_eq inf_le_left (by rw [heq1, p1.dim_eq])
    have h2eq : p1.sub ⊓ p2.sub = p2.sub :=
      Submodule.eq_of_le_of_finrank_eq inf_le_right (by rw [heq1, p2.dim_eq])
    exact hsub_ne (h1eq.symm.trans h2eq)
  have hsup_rk : Module.finrank F (p1.sub ⊔ p2.sub : Submodule F (Fin 4 → F)) = 2 := by
    have hadd := Submodule.finrank_sup_add_finrank_inf_eq p1.sub p2.sub
    rw [p1.dim_eq, p2.dim_eq, hinf, finrank_bot] at hadd
    omega
  exact Submodule.eq_of_le_of_finrank_eq (sup_le h1 h2) (by rw [hsup_rk, L.dim_eq])

private lemma symp_no_four_cycle {F : Type*} [Field F]
    {p1 p2 : SympPoint F} {L1 L2 : SympLine F}
    (hp : p1 ≠ p2) (hL : L1 ≠ L2)
    (h11 : p1.sub ≤ L1.sub) (h21 : p2.sub ≤ L1.sub)
    (h12 : p1.sub ≤ L2.sub) (h22 : p2.sub ≤ L2.sub) : False := by
  have e1 := sympLine_eq_span_of_two_distinct_points hp h11 h21
  have e2 := sympLine_eq_span_of_two_distinct_points hp h12 h22
  have hsub : L1.sub = L2.sub := e1.symm.trans e2
  exact hL (by cases L1; cases L2; simp_all)

private lemma symp_no_six_cycle {F : Type*} [Field F]
    {p1 p2 p3 : SympPoint F} {L1 L2 L3 : SympLine F}
    (hp12 : p1 ≠ p2) (hp23 : p2 ≠ p3) (hp31 : p3 ≠ p1)
    (hL12 : L1 ≠ L2)
    (h11 : p1.sub ≤ L1.sub) (h21 : p2.sub ≤ L1.sub)
    (h22 : p2.sub ≤ L2.sub) (h32 : p3.sub ≤ L2.sub)
    (h33 : p3.sub ≤ L3.sub) (h13 : p1.sub ≤ L3.sub) : False := by
  obtain ⟨v1, hv1_mem, hv1_ne⟩ := sympPoint_exists_nonzero p1
  obtain ⟨v2, hv2_mem, hv2_ne⟩ := sympPoint_exists_nonzero p2
  obtain ⟨v3, hv3_mem, hv3_ne⟩ := sympPoint_exists_nonzero p3
  have hp1_eq : Submodule.span F ({v1} : Set (Fin 4 → F)) = p1.sub :=
    Submodule.eq_of_le_of_finrank_eq
      ((Submodule.span_singleton_le_iff_mem _ _).mpr hv1_mem)
      (by rw [finrank_span_singleton hv1_ne, p1.dim_eq])
  have hp2_eq : Submodule.span F ({v2} : Set (Fin 4 → F)) = p2.sub :=
    Submodule.eq_of_le_of_finrank_eq
      ((Submodule.span_singleton_le_iff_mem _ _).mpr hv2_mem)
      (by rw [finrank_span_singleton hv2_ne, p2.dim_eq])
  have hp3_eq : Submodule.span F ({v3} : Set (Fin 4 → F)) = p3.sub :=
    Submodule.eq_of_le_of_finrank_eq
      ((Submodule.span_singleton_le_iff_mem _ _).mpr hv3_mem)
      (by rw [finrank_span_singleton hv3_ne, p3.dim_eq])
  let vs : Fin 3 → (Fin 4 → F) := ![v1, v2, v3]
  have hiso : ∀ i j : Fin 3, sympForm (vs i) (vs j) = 0 := by
    intro i j
    fin_cases i <;> fin_cases j
    · exact sympForm_self v1
    · exact L1.isotropic v1 (h11 hv1_mem) v2 (h21 hv2_mem)
    · exact L3.isotropic v1 (h13 hv1_mem) v3 (h33 hv3_mem)
    · exact L1.isotropic v2 (h21 hv2_mem) v1 (h11 hv1_mem)
    · exact sympForm_self v2
    · exact L2.isotropic v2 (h22 hv2_mem) v3 (h32 hv3_mem)
    · exact L3.isotropic v3 (h33 hv3_mem) v1 (h13 hv1_mem)
    · exact L2.isotropic v3 (h32 hv3_mem) v2 (h22 hv2_mem)
    · exact sympForm_self v3
  have hnot_li : ¬ LinearIndependent F vs := isotropic_triple_not_linearIndependent vs hiso
  -- Hence there exist c0, c1, c2 not all zero with c0 v1 + c1 v2 + c2 v3 = 0
  rw [Fintype.linearIndependent_iff] at hnot_li
  push Not at hnot_li
  obtain ⟨c, hcsum, k0, hk0⟩ := hnot_li
  rw [Fin.sum_univ_three] at hcsum
  simp only [vs, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two] at hcsum
  -- Show c 2 ≠ 0 (otherwise c 0 v1 + c 1 v2 = 0 contradicts p1 ≠ p2)
  have hc2_ne : c 2 ≠ 0 := by
    intro hc2
    rw [hc2, zero_smul, add_zero] at hcsum
    have hc1_ne : c 1 ≠ 0 := by
      intro hc1
      rw [hc1, zero_smul, add_zero] at hcsum
      have hc0_eq : c 0 = 0 := (smul_eq_zero.mp hcsum).resolve_right hv1_ne
      fin_cases k0
      · exact hk0 hc0_eq
      · exact hk0 hc1
      · exact hk0 hc2
    have hv2_eq : v2 = (-(c 1)⁻¹ * c 0) • v1 := by
      have h1 : c 1 • v2 = (-c 0) • v1 := by
        rw [neg_smul]
        exact eq_neg_of_add_eq_zero_right hcsum
      calc v2 = (c 1)⁻¹ • (c 1 • v2) := by rw [inv_smul_smul₀ hc1_ne]
        _ = (c 1)⁻¹ • ((-c 0) • v1) := by rw [h1]
        _ = (-(c 1)⁻¹ * c 0) • v1 := by rw [smul_smul]; ring_nf
    have hv2_in_p1 : v2 ∈ p1.sub := by
      rw [hv2_eq]; exact p1.sub.smul_mem _ hv1_mem
    have hp2_le_p1 : p2.sub ≤ p1.sub := by
      rw [← hp2_eq, Submodule.span_singleton_le_iff_mem]; exact hv2_in_p1
    have hp_eq : p2.sub = p1.sub :=
      Submodule.eq_of_le_of_finrank_eq hp2_le_p1 (by rw [p2.dim_eq, p1.dim_eq])
    exact hp12 (by cases p1; cases p2; simp_all)
  -- Since c 2 ≠ 0, v3 ∈ L1.sub, hence p3.sub ≤ L1.sub, forcing L2 = L1!
  have hv3_eq : v3 = (-(c 2)⁻¹ * c 0) • v1 + (-(c 2)⁻¹ * c 1) • v2 := by
    have h1 : c 2 • v3 = (-(c 0 • v1 + c 1 • v2)) := eq_neg_of_add_eq_zero_right hcsum
    calc v3 = (c 2)⁻¹ • (c 2 • v3) := by rw [inv_smul_smul₀ hc2_ne]
      _ = (c 2)⁻¹ • (-(c 0 • v1 + c 1 • v2)) := by rw [h1]
      _ = (-(c 2)⁻¹ * c 0) • v1 + (-(c 2)⁻¹ * c 1) • v2 := by
          rw [smul_neg, smul_add, neg_add, smul_smul, smul_smul]
          simp [neg_smul]
  have hv3_in_L1 : v3 ∈ L1.sub := by
    rw [hv3_eq]
    exact L1.sub.add_mem (L1.sub.smul_mem _ (h11 hv1_mem)) (L1.sub.smul_mem _ (h21 hv2_mem))
  have hp3_le_L1 : p3.sub ≤ L1.sub := by
    rw [← hp3_eq, Submodule.span_singleton_le_iff_mem]; exact hv3_in_L1
  exact symp_no_four_cycle hp23 hL12 h21 hp3_le_L1 h22 h32

/-- Theorem 2: Exact Girth `≥ 8` (`n_3 = n_4 = n_5 = n_6 = n_7 = 0`) on the Symplectic
Generalized Quadrangle `W(F)` for EVERY field `F` (including `𝔽_4` for `2 × W(4)` and prime
`𝔽_5` for `W(5)`). Proves zero odd cycles (`3, 5, 7`), zero simple 4-cycles, and zero simple
6-cycles — establishing that `tri3`, `sq4`, AND `hex6` all have literally ZERO structural buried
loops in `W(F)` and in any vertex-disjoint union of copies of `W(F)`. -/
theorem symplectic_generalized_quadrangle_exact_girth_eight (F : Type*) [Field F] :
    -- (1) Bipartite: every edge flips vertex side (implies zero 3-, 5-, and 7-cycles)
    (∀ u v : SympPoint F ⊕ SympLine F, isSympEdge u v → Sum.isLeft u ≠ Sum.isLeft v) ∧
    (∀ v1 v2 v3 : SympPoint F ⊕ SympLine F,
      ¬ (isSympEdge v1 v2 ∧ isSympEdge v2 v3 ∧ isSympEdge v3 v1)) ∧
    -- (2) Zero simple 4-cycles (n_4 = 0)
    (∀ v1 v2 v3 v4 : SympPoint F ⊕ SympLine F,
      v1 ≠ v3 → v2 ≠ v4 →
      ¬ (isSympEdge v1 v2 ∧ isSympEdge v2 v3 ∧ isSympEdge v3 v4 ∧ isSympEdge v4 v1)) ∧
    -- (3) Zero 5-cycles (n_5 = 0)
    (∀ v1 v2 v3 v4 v5 : SympPoint F ⊕ SympLine F,
      ¬ (isSympEdge v1 v2 ∧ isSympEdge v2 v3 ∧ isSympEdge v3 v4 ∧ isSympEdge v4 v5 ∧ isSympEdge v5 v1)) ∧
    -- (4) Zero simple 6-cycles (n_6 = 0)
    (∀ v1 v2 v3 v4 v5 v6 : SympPoint F ⊕ SympLine F,
      v1 ≠ v3 → v3 ≠ v5 → v5 ≠ v1 → v2 ≠ v4 → v4 ≠ v6 → v6 ≠ v2 →
      ¬ (isSympEdge v1 v2 ∧ isSympEdge v2 v3 ∧ isSympEdge v3 v4 ∧
         isSympEdge v4 v5 ∧ isSympEdge v5 v6 ∧ isSympEdge v6 v1)) ∧
    -- (5) Zero 7-cycles (n_7 = 0)
    (∀ v1 v2 v3 v4 v5 v6 v7 : SympPoint F ⊕ SympLine F,
      ¬ (isSympEdge v1 v2 ∧ isSympEdge v2 v3 ∧ isSympEdge v3 v4 ∧ isSympEdge v4 v5 ∧
         isSympEdge v5 v6 ∧ isSympEdge v6 v7 ∧ isSympEdge v7 v1)) := by
  have hflip : ∀ u v : SympPoint F ⊕ SympLine F, isSympEdge u v → Sum.isLeft v = !Sum.isLeft u := by
    intro u v huv
    cases u <;> cases v <;> simp [isSympEdge] at huv ⊢
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro u v huv
    have hf := hflip u v huv
    cases hu : Sum.isLeft u <;> rw [hu] at hf <;> simp [hf]
  · intro v1 v2 v3 ⟨h1, h2, h3⟩
    have e2 := hflip v1 v2 h1
    have e3 := hflip v2 v3 h2
    have e1 := hflip v3 v1 h3
    rw [e2] at e3; rw [e3] at e1
    cases hb : Sum.isLeft v1 <;> rw [hb] at e1 <;> exact Bool.noConfusion e1
  · intro v1 v2 v3 v4 h13 h24 ⟨h12, h23, h34, h41⟩
    cases v1 with
    | inl p1 =>
      cases v2 with
      | inl _ => exact h12
      | inr L1 =>
        cases v3 with
        | inr _ => exact h23
        | inl p2 =>
          cases v4 with
          | inl _ => exact h34
          | inr L2 =>
            exact symp_no_four_cycle (fun h => h13 (congrArg Sum.inl h))
              (fun h => h24 (congrArg Sum.inr h)) h12 h23 h41 h34
    | inr L1 =>
      cases v2 with
      | inr _ => exact h12
      | inl p1 =>
        cases v3 with
        | inl _ => exact h23
        | inr L2 =>
          cases v4 with
          | inr _ => exact h34
          | inl p2 =>
            exact symp_no_four_cycle (fun h => h24 (congrArg Sum.inl h))
              (fun h => h13 (congrArg Sum.inr h)) h12 h41 h23 h34
  · intro v1 v2 v3 v4 v5 ⟨h1, h2, h3, h4, h5⟩
    have e2 := hflip v1 v2 h1; have e3 := hflip v2 v3 h2
    have e4 := hflip v3 v4 h3; have e5 := hflip v4 v5 h4; have e1 := hflip v5 v1 h5
    rw [e2] at e3; rw [e3] at e4; rw [e4] at e5; rw [e5] at e1
    cases hb : Sum.isLeft v1 <;> rw [hb] at e1 <;> exact Bool.noConfusion e1
  · intro v1 v2 v3 v4 v5 v6 h13 h35 h51 h24 h46 h62 ⟨h12, h23, h34, h45, h56, h61⟩
    cases v1 with
    | inl p1 =>
      cases v2 with
      | inl _ => exact h12
      | inr L1 =>
        cases v3 with
        | inr _ => exact h23
        | inl p2 =>
          cases v4 with
          | inl _ => exact h34
          | inr L2 =>
            cases v5 with
            | inr _ => exact h45
            | inl p3 =>
              cases v6 with
              | inl _ => exact h56
              | inr L3 =>
                exact symp_no_six_cycle
                  (fun h => h13 (congrArg Sum.inl h))
                  (fun h => h35 (congrArg Sum.inl h))
                  (fun h => h51 (congrArg Sum.inl h))
                  (fun h => h24 (congrArg Sum.inr h))
                  h12 h23 h34 h45 h56 h61
    | inr L1 =>
      cases v2 with
      | inr _ => exact h12
      | inl p1 =>
        cases v3 with
        | inl _ => exact h23
        | inr L2 =>
          cases v4 with
          | inr _ => exact h34
          | inl p2 =>
            cases v5 with
            | inl _ => exact h45
            | inr L3 =>
              cases v6 with
              | inr _ => exact h56
              | inl p3 =>
                exact symp_no_six_cycle
                  (fun h => h24 (congrArg Sum.inl h))
                  (fun h => h46 (congrArg Sum.inl h))
                  (fun h => h62 (congrArg Sum.inl h))
                  (fun h => h35 (congrArg Sum.inr h))
                  h23 h34 h45 h56 h61 h12
  · intro v1 v2 v3 v4 v5 v6 v7 ⟨h1, h2, h3, h4, h5, h6, h7⟩
    have e2 := hflip v1 v2 h1; have e3 := hflip v2 v3 h2; have e4 := hflip v3 v4 h3
    have e5 := hflip v4 v5 h4; have e6 := hflip v5 v6 h5; have e7 := hflip v6 v7 h6
    have e1 := hflip v7 v1 h7
    rw [e2] at e3; rw [e3] at e4; rw [e4] at e5; rw [e5] at e6; rw [e6] at e7; rw [e7] at e1
    cases hb : Sum.isLeft v1 <;> rw [hb] at e1 <;> exact Bool.noConfusion e1

/-! ### Theorem 3: Quenched Holonomy `q^ℓ` Attenuation & `Foundation.CLR` Survival Threshold `4 / r` -/

/-- Theorem 3: Exact Exponential `ℓ`-Cycle Holonomy Attenuation (`q` vs `q⁴` vs `q⁶`) &
`Foundation.CLR` Quenched-Noise Critical Alignment Threshold `c_crit = 4 / r`.
(1) For every `q ∈ (0, 1)`, single-edge collective alignment strictly dominates `4`-cycle and
    `6`-cycle holonomies (`0 < q⁶ < q⁴ < q`), and for every `ℓ ≥ 2`, `q ^ ℓ < q` with strict
    monotone decay in cycle length `ℓ`;
(2) Exact `Foundation.CLR` subcritical evaporation threshold: for every `r > 0`, `η > 0`,
    and `K > 0`, whenever `c ≤ 4 / r`, `clrDrift η r c K < 0` strictly (proving `r = 5`,
    `c_crit = 4/5 = 0.80` analytically evaporates quenched-noise crystal bonds with `q < 4/5`,
    whereas `r = 7` lowers `c_crit = 4/7 < 4/5` and keeps `q = 0.68 > 4/7` strictly supercritical). -/
theorem quenched_holonomy_exponential_cycle_attenuation_and_clr_threshold :
    -- (1) Exact exponential ℓ-cycle attenuation q > q^4 > q^6 > 0
    (∀ {q : ℝ}, 0 < q → q < 1 →
      0 < q ^ 6 ∧ q ^ 6 < q ^ 4 ∧ q ^ 4 < q ∧
      ∀ {ℓ : ℕ}, 2 ≤ ℓ → q ^ ℓ < q) ∧
    -- (2) Exact Foundation.CLR survival cutoff c_crit = 4 / r (strict decay for all c ≤ 4/r, K > 0)
    (∀ {r η c K : ℝ}, 0 < r → 0 < η → 0 < K → c ≤ 4 / r →
      clrDrift η r c K < 0) ∧
    -- Concrete r = 5 vs r = 7 threshold window for high-noise σ = 0.85 (q ≈ 0.68 ∈ (4/7, 4/5))
    ((4 : ℝ) / 7 < 68 / 100 ∧ (68 : ℝ) / 100 < 4 / 5) := by
  refine ⟨?_, ?_, ?_⟩
  · intro q hq0 hq1
    have hq6_pos : 0 < q ^ 6 := pow_pos hq0 6
    have h64 : q ^ 6 < q ^ 4 := pow_lt_pow_right_of_lt_one₀ hq0 hq1 (by norm_num)
    have h41 : q ^ 4 < q := by
      simpa using pow_lt_pow_right_of_lt_one₀ hq0 hq1 (show (1 : ℕ) < 4 by norm_num)
    refine ⟨hq6_pos, h64, h41, ?_⟩
    intro ℓ hℓ
    simpa using pow_lt_pow_right_of_lt_one₀ hq0 hq1 (show 1 < ℓ by omega)
  · intro r η c K hr hη hK hc
    unfold clrDrift
    have hR0_pos : 0 < R0 K := div_pos (I1_pos K hK) (I0_pos K)
    have hR0_half : R0 K < K / 2 := R0_lt_half hK
    have h4r_pos : 0 < 4 / r := div_pos (by norm_num) hr
    have hlt : c * R0 K < 2 * K / r := by
      calc c * R0 K ≤ (4 / r) * R0 K := mul_le_mul_of_nonneg_right hc hR0_pos.le
        _ < (4 / r) * (K / 2) := mul_lt_mul_of_pos_left hR0_half h4r_pos
        _ = 2 * K / r := by ring
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · exact ⟨by norm_num, by norm_num⟩

/-! ### Theorem 4: Non-Stationary Dead-Bond Obstruction & Blind-Reset Re-Healing -/

private lemma clr_subcritical_decay {r η c_max T : ℝ}
    (hr : 4 < r) (hη : 0 < η) (hc : c_max < 4 / r) (hT : 0 ≤ T)
    (K c : ℝ → ℝ) (hK_pos : ∀ s ∈ Set.Icc 0 T, 0 < K s)
    (hc_le : ∀ s ∈ Set.Icc 0 T, c s ≤ c_max)
    (hODE : ∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) :
    let γ_ext := η * (2 / r - max c_max 0 / 2)
    0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ K 0 * Real.exp (-γ_ext * t) := by
  intro γ_ext
  have hr_pos : 0 < r := by linarith
  have hγ_pos : 0 < γ_ext := by
    dsimp only [γ_ext]
    have hmax : max c_max 0 < 4 / r := max_lt hc (div_pos (by norm_num) hr_pos)
    have hhalf : (4 / r) / 2 = 2 / r := by ring
    exact mul_pos hη (by linarith)
  refine ⟨hγ_pos, ?_⟩
  intro t ht
  let g : ℝ → ℝ := fun s => K s * Real.exp (γ_ext * s)
  have hderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt g
      ((clrDrift η r (c s) (K s) + γ_ext * K s) * Real.exp (γ_ext * s)) s := by
    intro s hs
    have h1 := hODE s hs
    have h2 : HasDerivAt (fun x => Real.exp (γ_ext * x)) (γ_ext * Real.exp (γ_ext * s)) s := by
      have hm : HasDerivAt (fun x => γ_ext * x) γ_ext s := by
        simpa using (hasDerivAt_id s).const_mul γ_ext
      convert (Real.hasDerivAt_exp (γ_ext * s)).comp s hm using 1; ring
    convert h1.mul h2 using 1; ring
  have hnonpos : ∀ s ∈ Set.Icc 0 T,
      (clrDrift η r (c s) (K s) + γ_ext * K s) * Real.exp (γ_ext * s) ≤ 0 := by
    intro s hs
    have hKs : 0 < K s := hK_pos s hs
    have hR0_pos : 0 < R0 (K s) := div_pos (I1_pos (K s) hKs) (I0_pos (K s))
    have hR0_half : R0 (K s) < K s / 2 := R0_lt_half hKs
    have hterm : c s * R0 (K s) ≤ max c_max 0 * (K s / 2) :=
      le_trans (mul_le_mul_of_nonneg_right (le_trans (hc_le s hs) (le_max_left _ _)) hR0_pos.le)
        (mul_le_mul_of_nonneg_left hR0_half.le (le_max_right _ _))
    have hdrift : clrDrift η r (c s) (K s) + γ_ext * K s ≤ 0 := by
      unfold clrDrift; dsimp only [γ_ext]
      have halg : c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s =
          c s * R0 (K s) - max c_max 0 * (K s / 2) := by ring
      have h1 : c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s ≤ 0 := by
        rw [halg]; linarith
      have h2 : η * (c s * R0 (K s) - 2 * K s / r) + η * (2 / r - max c_max 0 / 2) * K s =
          η * (c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s) := by ring
      rw [h2]; exact mul_nonpos_of_nonneg_of_nonpos hη.le h1
    exact mul_nonpos_of_nonpos_of_nonneg hdrift (Real.exp_pos _).le
  have hcont : ContinuousOn g (Set.Icc 0 T) :=
    fun s hs => (hderiv s hs).continuousAt.continuousWithinAt
  have hanti : AntitoneOn g (Set.Icc 0 T) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hcont
      (fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt)
      (fun s hs => by rw [(hderiv s (interior_subset hs)).deriv]; exact hnonpos s (interior_subset hs))
  have hgt_le : g t ≤ g 0 := hanti (Set.left_mem_Icc.mpr hT) ht ht.1
  dsimp only [g] at hgt_le
  rw [mul_zero, Real.exp_zero, mul_one] at hgt_le
  calc K t = (K t * Real.exp (γ_ext * t)) * Real.exp (-γ_ext * t) := by
        rw [mul_assoc, ← Real.exp_add]
        have : γ_ext * t + -γ_ext * t = 0 := by ring
        rw [this, Real.exp_zero, mul_one]
    _ ≤ K 0 * Real.exp (-γ_ext * t) := mul_le_mul_of_nonneg_right hgt_le (Real.exp_pos _).le

/-- Theorem 4: Non-Stationary Dead-Bond Obstruction & Simultaneous Blind-Reset Re-Healing.
(1) Dead-bond obstruction without reset: even after Crack A heals (`c(s) ≤ 1`), any bond starting
    at `0 < K(0) ≤ ε` obeys the Grönwall upper bound `K(t) ≤ ε * exp(η (1/2 - 2/r) t)` — so at
    `r = 5, η = 3/10, T = 180`, the maximum amplification exponent is `η (1/2 - 2/r) T = 27/5`,
    trapping unpulsed `10⁻¹²` dead bonds exponentially far below `K*`;
(2) Simultaneous blind-reset re-healing & new-crack uncloaking: after a single blind uniform reset
    `K_e(0⁺) = K*` (where `R₀(K*) = 2 K* / r`), an aligned healed Crack A bond (`c_A = 1`) is an
    exact positive equilibrium (`clrDrift η r 1 K* = 0`), while every newly opened subcritical
    Crack B bond (`c_B(s) ≤ c_max < 4/r`) decays exponentially as `K_B(t) ≤ K* exp(-γ t)`. -/
theorem nonstationary_dead_bond_obstruction_and_blind_reset_rehealing :
    -- (1) Exact Grönwall dead-bond upper bound without reset (even under maximal alignment c ≤ 1)
    (∀ {r η T ε : ℝ}, 4 < r → 0 < η → 0 ≤ T →
      ∀ (K c : ℝ → ℝ),
      K 0 ≤ ε →
      (∀ s ∈ Set.Icc 0 T, 0 < K s) →
      (∀ s ∈ Set.Icc 0 T, c s ≤ 1) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) →
      let α_max := η * (1 / 2 - 2 / r)
      0 < α_max ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ ε * Real.exp (α_max * t)) ∧
    -- Concrete exponent at R-J23 parameters (r = 5, η = 3/10, T = 180): α_max * T = 27 / 5 = 5.4
    ((3 / 10 : ℝ) * (1 / 2 - 2 / 5) * 180 = 27 / 5) ∧
    -- (2) Simultaneous blind-reset exact re-healing equilibrium (Crack A) & exponential decay (Crack B)
    (∀ {r η K_star c_max T : ℝ}, 4 < r → 0 < η → c_max < 4 / r → 0 ≤ T →
      R0 K_star = 2 * K_star / r →
      clrDrift η r 1 K_star = 0 ∧
      ∀ (K_B c_B : ℝ → ℝ),
      K_B 0 ≤ K_star →
      (∀ s ∈ Set.Icc 0 T, 0 < K_B s) →
      (∀ s ∈ Set.Icc 0 T, c_B s ≤ c_max) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K_B (clrDrift η r (c_B s) (K_B s)) s) →
      let γ_ext := η * (2 / r - max c_max 0 / 2)
      0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K_B t ≤ K_star * Real.exp (-γ_ext * t)) := by
  refine ⟨?_, by norm_num, ?_⟩
  · intro r η T ε hr hη hT K c hK0 hK_pos hc_le hODE α_max
    have hr_pos : 0 < r := by linarith
    have hα_pos : 0 < α_max := by
      dsimp only [α_max]
      have h2r : 2 / r < 1 / 2 := by
        rw [div_lt_div_iff₀ hr_pos (by norm_num : (0 : ℝ) < 2)]
        linarith
      exact mul_pos hη (by linarith)
    refine ⟨hα_pos, ?_⟩
    intro t ht
    let g : ℝ → ℝ := fun s => K s * Real.exp (-α_max * s)
    have hderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt g
        ((clrDrift η r (c s) (K s) - α_max * K s) * Real.exp (-α_max * s)) s := by
      intro s hs
      have h1 := hODE s hs
      have h2 : HasDerivAt (fun x => Real.exp (-α_max * x)) (-α_max * Real.exp (-α_max * s)) s := by
        have hm : HasDerivAt (fun x => -α_max * x) (-α_max) s := by
          simpa using (hasDerivAt_id s).const_mul (-α_max)
        convert (Real.hasDerivAt_exp (-α_max * s)).comp s hm using 1; ring
      convert h1.mul h2 using 1; ring
    have hnonpos : ∀ s ∈ Set.Icc 0 T,
        (clrDrift η r (c s) (K s) - α_max * K s) * Real.exp (-α_max * s) ≤ 0 := by
      intro s hs
      have hKs : 0 < K s := hK_pos s hs
      have hR0_pos : 0 < R0 (K s) := div_pos (I1_pos (K s) hKs) (I0_pos (K s))
      have hR0_half : R0 (K s) < K s / 2 := R0_lt_half hKs
      have hterm : c s * R0 (K s) ≤ K s / 2 := by
        calc c s * R0 (K s) ≤ 1 * R0 (K s) := mul_le_mul_of_nonneg_right (hc_le s hs) hR0_pos.le
          _ = R0 (K s) := one_mul _
          _ ≤ K s / 2 := hR0_half.le
      have hdrift : clrDrift η r (c s) (K s) - α_max * K s ≤ 0 := by
        unfold clrDrift; dsimp only [α_max]
        have halg : η * (c s * R0 (K s) - 2 * K s / r) - η * (1 / 2 - 2 / r) * K s =
            η * (c s * R0 (K s) - K s / 2) := by ring
        rw [halg]
        exact mul_nonpos_of_nonneg_of_nonpos hη.le (by linarith)
      exact mul_nonpos_of_nonpos_of_nonneg hdrift (Real.exp_pos _).le
    have hcont : ContinuousOn g (Set.Icc 0 T) :=
      fun s hs => (hderiv s hs).continuousAt.continuousWithinAt
    have hanti : AntitoneOn g (Set.Icc 0 T) :=
      antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hcont
        (fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt)
        (fun s hs => by rw [(hderiv s (interior_subset hs)).deriv]; exact hnonpos s (interior_subset hs))
    have hgt_le : g t ≤ g 0 := hanti (Set.left_mem_Icc.mpr hT) ht ht.1
    dsimp only [g] at hgt_le
    rw [mul_zero, Real.exp_zero, mul_one] at hgt_le
    have hKt : K t ≤ K 0 * Real.exp (α_max * t) := by
      calc K t = (K t * Real.exp (-α_max * t)) * Real.exp (α_max * t) := by
            rw [mul_assoc, ← Real.exp_add]
            have : -α_max * t + α_max * t = 0 := by ring
            rw [this, Real.exp_zero, mul_one]
        _ ≤ K 0 * Real.exp (α_max * t) := mul_le_mul_of_nonneg_right hgt_le (Real.exp_pos _).le
    exact le_trans hKt (mul_le_mul_of_nonneg_right hK0 (Real.exp_pos _).le)
  · intro r η K_star c_max T hr hη hc hT heq
    refine ⟨?_, ?_⟩
    · unfold clrDrift
      rw [one_mul, heq, sub_self, mul_zero]
    · intro K_B c_B hKB0 hKB_pos hcB_le hODEB γ_ext
      obtain ⟨hγ, hdec⟩ := clr_subcritical_decay hr hη hc hT K_B c_B hKB_pos hcB_le hODEB
      refine ⟨hγ, fun t ht => le_trans (hdec t ht) (mul_le_mul_of_nonneg_right hKB0 (Real.exp_pos _).le)⟩

/-! ### Theorem 5: Post-Reset Autonomous `SO(D) + Foundation.CLR` Free-Capital Ascent & Decay -/

/-- Theorem 5: Post-Reset Autonomous `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR`
Free-Capital Ascent (`dF_mat / dt ≥ 0`, zero permanent floor) & Subcritical Decay from `K*`. -/
theorem post_reset_free_capital_ascent_and_subcritical_decay :
    -- (1) Exact autonomous SO(D) + Foundation.CLR Free-Capital ascent (zero floor)
    (∀ {n m D : ℕ}, 0 < D → ∀ (g : BondGraph n m) (r η_U η_K : ℝ),
      0 < r → 0 ≤ η_U → 0 ≤ η_K →
      ∀ (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
        (U_t : ℝ → Fin n → Matrix (Fin D) (Fin D) ℝ)
        (k_t : ℝ → Fin m → ℝ) (t : ℝ),
      (∀ e, 0 < k_t t e) →
      (∀ i a b, HasDerivAt (fun s => U_t s i a b)
        (η_U * (U_t t i * skewPart ((U_t t i)ᵀ * matLocalField g R (U_t t) (k_t t) i)) a b) t) →
      (∀ e, HasDerivAt (fun s => k_t s e)
        (clrDrift η_K r ((((U_t t (g.src e))ᵀ * R e * U_t t (g.dst e)).trace) / (D : ℝ)) (k_t t e)) t) →
      let F_s := fun s => matFreeCapital g r R (U_t s) (k_t s)
      let c_e := fun e => (((U_t t (g.src e))ᵀ * R e * U_t t (g.dst e)).trace) / (D : ℝ)
      let Ω_i := fun i => skewPart ((U_t t i)ᵀ * matLocalField g R (U_t t) (k_t t) i)
      let dF := η_U * ∑ i : Fin n, frobNormSq (Ω_i i) +
        ∑ e : Fin m, clrMobility η_K (k_t t e) * (clrCostSlope r (k_t t e) - c_e e) ^ 2
      HasDerivAt F_s dF t ∧ 0 ≤ dF) ∧
    -- (2) Post-reset subcritical clutter/seam evaporation bound from K(0) ≤ K*
    (∀ {r η c_max T K_star : ℝ}, 4 < r → 0 < η → c_max < 4 / r → 0 ≤ T →
      ∀ (K c : ℝ → ℝ),
      K 0 ≤ K_star →
      (∀ s ∈ Set.Icc 0 T, 0 < K s) →
      (∀ s ∈ Set.Icc 0 T, c s ≤ c_max) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) →
      let γ_ext := η * (2 / r - max c_max 0 / 2)
      0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ K_star * Real.exp (-γ_ext * t)) := by
  refine ⟨?_, ?_⟩
  · intro n m D hD g r η_U η_K hr hηU hηK R U_t k_t t hk_pos hU_der hk_der F_s c_e Ω_i dF
    let U0 := U_t t
    let k0 := k_t t
    let dU : Fin n → Matrix (Fin D) (Fin D) ℝ := fun i => η_U • (U0 i * Ω_i i)
    have hedge_c_der : ∀ e : Fin m,
        HasDerivAt (fun s => (((U_t s (g.src e))ᵀ * R e * U_t s (g.dst e)).trace) / (D : ℝ))
          ((((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace) / (D : ℝ)) t := by
      intro e
      have htr_exp : ∀ (A B : Matrix (Fin D) (Fin D) ℝ),
          (Aᵀ * R e * B).trace = ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, A b a * (R e b c * B c a) := by
        intro A B
        simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
          Finset.mul_sum, mul_assoc]
      have htr_s : HasDerivAt (fun s => ((U_t s (g.src e))ᵀ * R e * U_t s (g.dst e)).trace)
          (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
           ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace) t := by
        have hsum : HasDerivAt
            (fun s => ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D,
              U_t s (g.src e) b a * (R e b c * U_t s (g.dst e) c a))
            (∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D,
              (dU (g.src e) b a * (R e b c * U0 (g.dst e) c a) +
               U0 (g.src e) b a * (R e b c * dU (g.dst e) c a))) t := by
          refine HasDerivAt.fun_sum fun a _ => HasDerivAt.fun_sum fun b _ =>
            HasDerivAt.fun_sum fun c _ => ?_
          have h1 : HasDerivAt (fun s => U_t s (g.src e) b a) (dU (g.src e) b a) t := by
            simpa [dU, U0, Ω_i, Matrix.smul_apply, smul_eq_mul] using hU_der (g.src e) b a
          have h2 : HasDerivAt (fun s => R e b c * U_t s (g.dst e) c a)
              (R e b c * dU (g.dst e) c a) t := by
            have h2' : HasDerivAt (fun s => U_t s (g.dst e) c a) (dU (g.dst e) c a) t := by
              simpa [dU, U0, Ω_i, Matrix.smul_apply, smul_eq_mul] using hU_der (g.dst e) c a
            exact h2'.const_mul (R e b c)
          exact h1.mul h2
        have hfun : (fun s => ((U_t s (g.src e))ᵀ * R e * U_t s (g.dst e)).trace) =
            (fun s => ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D,
              U_t s (g.src e) b a * (R e b c * U_t s (g.dst e) c a)) :=
          funext fun s => htr_exp (U_t s (g.src e)) (U_t s (g.dst e))
        have hval : (∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D,
              (dU (g.src e) b a * (R e b c * U0 (g.dst e) c a) +
               U0 (g.src e) b a * (R e b c * dU (g.dst e) c a))) =
            ((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace := by
          simp_rw [Finset.sum_add_distrib]
          congr 1
          · simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
              Finset.mul_sum]
          · simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
              Finset.mul_sum]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun b _ => by ring
        rw [hfun, ← hval]; exact hsum
      exact htr_s.div_const (D : ℝ)
    have hedge_der : ∀ e : Fin m,
        HasDerivAt (fun s => k_t s e * ((((U_t s (g.src e))ᵀ * R e * U_t s (g.dst e)).trace) / (D : ℝ)) -
          clrCost r (k_t s e))
          ((k0 e / (D : ℝ)) * (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace) +
           clrMobility η_K (k0 e) * (clrCostSlope r (k0 e) - c_e e) ^ 2) t := by
      intro e
      have hcost : HasDerivAt (fun s => clrCost r (k_t s e))
          (clrCostSlope r (k0 e) * clrDrift η_K r (c_e e) (k0 e)) t := by
        simpa [Function.comp_def, k0, c_e] using (clrCost_hasDerivAt r (k0 e) (hk_pos e)).comp t (hk_der e)
      have hsub := ((hk_der e).mul (hedge_c_der e)).sub hcost
      convert hsub using 1
      have hmob := clrDrift_eq_mobility_form η_K r (c_e e) (k0 e) (hk_pos e) hr.ne'
      rw [hmob]; ring
    have htotal_der : HasDerivAt F_s
        (∑ e : Fin m,
          ((k0 e / (D : ℝ)) * (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace) +
           clrMobility η_K (k0 e) * (clrCostSlope r (k0 e) - c_e e) ^ 2)) t :=
      HasDerivAt.fun_sum fun e _ => hedge_der e
    have hU_regroup :
        (∑ e : Fin m, (k0 e / (D : ℝ)) * (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
          ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace)) =
        η_U * ∑ i : Fin n, frobNormSq (Ω_i i) := by
      have hby_v :
          (∑ e : Fin m, (k0 e / (D : ℝ)) * (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace)) =
          ∑ i : Fin n, ((dU i)ᵀ * matLocalField g R U0 k0 i).trace := by
        have hstep : ∀ i : Fin n,
            ((dU i)ᵀ * matLocalField g R U0 k0 i).trace =
            ∑ e : Fin m,
              ((if g.src e = i then (k0 e / (D : ℝ)) * ((dU i)ᵀ * (R e * U0 (g.dst e))).trace else 0) +
               (if g.dst e = i then (k0 e / (D : ℝ)) * ((dU i)ᵀ * ((R e)ᵀ * U0 (g.src e))).trace else 0)) := by
          intro i; unfold matLocalField
          rw [Matrix.mul_sum, Matrix.trace_sum]
          refine Finset.sum_congr rfl fun e _ => ?_
          rw [Matrix.mul_add, Matrix.trace_add]
          congr 1
          · by_cases hs : g.src e = i <;> simp [hs, Matrix.trace_smul, smul_eq_mul]
          · by_cases hd : g.dst e = i <;> simp [hd, Matrix.trace_smul, smul_eq_mul]
        simp_rw [hstep]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun e _ => ?_
        rw [Finset.sum_add_distrib]
        have hs : (∑ i : Fin n, if g.src e = i then (k0 e / (D : ℝ)) * ((dU i)ᵀ * (R e * U0 (g.dst e))).trace else 0) =
            (k0 e / (D : ℝ)) * ((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace := by
          rw [Finset.sum_eq_single (g.src e)]
          · simp
          · intro b _ hb; simp [hb.symm]
          · intro h; exact absurd (Finset.mem_univ _) h
        have hd : (∑ i : Fin n, if g.dst e = i then (k0 e / (D : ℝ)) * ((dU i)ᵀ * ((R e)ᵀ * U0 (g.src e))).trace else 0) =
            (k0 e / (D : ℝ)) * ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace := by
          rw [Finset.sum_eq_single (g.dst e)]
          · simp
          · intro b _ hb; simp [hb.symm]
          · intro h; exact absurd (Finset.mem_univ _) h
        rw [hs, hd]; ring
      rw [hby_v, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      let M := (U0 i)ᵀ * matLocalField g R U0 k0 i
      have hskew_id : ((skewPart M)ᵀ * M).trace = frobNormSq (skewPart M) := by
        rw [frobNormSq, frobInner_eq_trace]; unfold skewPart
        have hM : M = (1 / 2 : ℝ) • (M - Mᵀ) + (1 / 2 : ℝ) • (M + Mᵀ) := by
          ext a b; simp [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]; ring
        have htr_orth : (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace = 0 := by
          have h1 : (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace =
              -((((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace) := by
            calc (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace
                = ((((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ)))ᵀ).trace :=
                  (Matrix.trace_transpose _).symm
              _ = (((1 / 2 : ℝ) • (M + Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ))).trace := by
                  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
              _ = (((1 / 2 : ℝ) • (M - Mᵀ)) * ((1 / 2 : ℝ) • (M + Mᵀ))ᵀ).trace :=
                  Matrix.trace_mul_comm _ _
              _ = -((((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace) := by
                  have hsk : ((1 / 2 : ℝ) • (M - Mᵀ))ᵀ = -((1 / 2 : ℝ) • (M - Mᵀ)) := by
                    ext a b; simp [Matrix.transpose_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]; ring
                  have hsy : ((1 / 2 : ℝ) • (M + Mᵀ))ᵀ = (1 / 2 : ℝ) • (M + Mᵀ) := by
                    ext a b; simp [Matrix.transpose_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]; ring
                  rw [hsk, hsy, Matrix.neg_mul, Matrix.trace_neg, neg_neg]
          linarith
        calc (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * M).trace
            = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ) + (1 / 2 : ℝ) • (M + Mᵀ))).trace := by congr 2
          _ = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ))).trace +
              (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace := by rw [Matrix.mul_add, Matrix.trace_add]
          _ = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ))).trace := by rw [htr_orth, add_zero]
      have hterm : ((dU i)ᵀ * matLocalField g R U0 k0 i).trace = η_U * ((skewPart M)ᵀ * M).trace := by
        dsimp only [dU, Ω_i, M]
        rw [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.smul_mul, Matrix.mul_assoc,
          Matrix.trace_smul, smul_eq_mul]
      rw [hterm, hskew_id]
    have hdF_eq :
        (∑ e : Fin m,
          ((k0 e / (D : ℝ)) * (((dU (g.src e))ᵀ * (R e * U0 (g.dst e))).trace +
            ((dU (g.dst e))ᵀ * ((R e)ᵀ * U0 (g.src e))).trace) +
           clrMobility η_K (k0 e) * (clrCostSlope r (k0 e) - c_e e) ^ 2)) = dF := by
      rw [Finset.sum_add_distrib, hU_regroup]
    rw [hdF_eq] at htotal_der
    have hdF_nn : 0 ≤ dF := by
      dsimp only [dF]
      refine add_nonneg (mul_nonneg hηU (Finset.sum_nonneg fun i _ => frobNormSq_nonneg _))
        (Finset.sum_nonneg fun e _ => mul_nonneg ?_ (sq_nonneg _))
      unfold clrMobility
      exact mul_nonneg hηK (div_pos (I1_pos _ (hk_pos e)) (I0_pos _)).le
    exact ⟨htotal_der, hdF_nn⟩
  · intro r η c_max T K_star hr hη hc hT K c hK0 hKp hcle hODE γ_ext
    obtain ⟨hγ, hdec⟩ := clr_subcritical_decay hr hη hc hT K c hKp hcle hODE
    refine ⟨hγ, fun t ht => le_trans (hdec t ht) (mul_le_mul_of_nonneg_right hK0 (Real.exp_pos _).le)⟩

/-! ### Theorem 6: Direct `Foundation` (`73607b2f`) Anchor -/

/-- Theorem 6: Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) Anchor bundling
`Bessel.R0_lt_half`, `U(1)` `JointCoherenceAscent`, `SettledLattice`,
`MaxwellOrganogenesisAndScaleLaws`, `CliffordMotherPrimitive` (`U(1)` + `SU(2)`),
and Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`). -/
theorem foundation_clifford_clr_anchor_rj23
    {b K M n m : ℕ} (hb : 1 ≤ b) (hK : 0 < K) (hM : 2 ≤ M)
    {K_int K_bar η rEff c : ℝ}
    (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (hη : 0 < η) (hrEff : 0 < rEff) (hc0 : 0 ≤ c) (hsub : c * rEff < 4)
    (g : BondGraph n m) (φ_t : ℝ → Fin n → ℝ) (k_t : ℝ → Fin m → ℝ) (t : ℝ)
    (hpos : ∀ e, 0 < k_t t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ_t s i) (-phaseGrad g (φ_t t) (k_t t) i) t)
    (hk : ∀ e, HasDerivAt (fun s => k_t s e) (clrDrift η rEff (Real.cos (bondDiff g (φ_t t) e)) (k_t t e)) t)
    (r T_spec α k_star : ℝ)
    (hr : 4 < r) (hα : 0 < α)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    Foundation.Bessel.R0 k_star < k_star / 2 ∧
    0 ≤ deriv (fun s => freeCapital g rEff (φ_t s) (k_t s)) t ∧
    kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ) ∧
    0 < subcriticalDecayRate η rEff c ∧
    cliffordCLR_U1 η r⁻¹ k_star = Spine.clr η r⁻¹ 0 k_star ∧
    (∃! k_su2, 0 < k_su2 ∧ cliffordCLR_SU2 η (1 / r) k_su2 = 0) ∧
    (let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
     let lam_bond : ℝ := η * (2 / r - R0')
     let lam_wall : ℝ := 2 * η / r
     let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
     let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
     let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
     0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
       lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hr_pos : 0 < r := by linarith
  have hasc := joint_coherence_ascent g η rEff hη.le hrEff.ne' φ_t k_t t hpos hφ hk
  have hkirch := kirchhoff_series_conductance_variational_and_dispersion_law hb hKi hKb
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
  have hcl_u1 := cliffordCLR_U1_eq_spine_clr η r⁻¹ k_star
  have hcl_su2 := (cliffordCLR_SU2_existsUnique_iff hη hr_pos).mpr hr
  have hmax := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart2 := hmax.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨R0_lt_half hk_star, hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end
