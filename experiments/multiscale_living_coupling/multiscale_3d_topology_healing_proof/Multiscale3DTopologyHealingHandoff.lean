import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

namespace Platonic.Multiscale3DTopologyHealingHandoff

open Foundation.Rung0
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open scoped BigOperators

noncomputable section

/-- Oriented elementary plaquette holonomy (discrete lattice curl) in the `(a, b)` plane
at lattice site `p` with shifts `sa, sb : P → P` and directed link 1-forms `Aa, Ab : P → ℝ`. -/
def plaquetteHolonomy {P : Type*} (Aa Ab : P → ℝ) (sa sb : P → P) (p : P) : ℝ :=
  Aa p + Ab (sa p) - Aa (sb p) - Ab p

/-- Exact discrete exterior derivative `dχ` along a shift `s : P → P`. -/
def pureGaugeLink {P : Type*} (χ : P → ℝ) (s : P → P) (p : P) : ℝ :=
  χ (s p) - χ p

/-- Helper: strict positivity of `R_U1 K` for `K > 0`. -/
private lemma R_U1_pos_of_pos {K : ℝ} (hK : 0 < K) : 0 < R_U1 K := by
  rw [R_U1_eq_R0]
  exact R0_pos_of_pos K hK

/-- Helper: strict upper bound `R_U1 K < K / 2` for `K > 0`. -/
private lemma R_U1_lt_half_of_pos {K : ℝ} (hK : 0 < K) : R_U1 K < K / 2 := by
  rw [R_U1_eq_R0]
  exact R0_lt_half hK

/-- 1. Discrete 3D Poincaré Lemma (`d² = 0`), Cyclic Wilson-Loop Cancellation, and Exact
Gauge-Covariant Dynamical Equivalence.
On any 3D periodic grid `P` with pairwise commuting shifts `sx, sy, sz : P → P` and ANY
scalar potential `χ : P → ℝ` (including discontinuous sharp steps with arbitrarily large local
bond jumps `|χ(sx p) - χ p| = δ₀`):
(a) Every elementary `xy`, `yz`, and `zx` plaquette holonomy of `A = dχ` vanishes identically;
(b) On any periodic cycle `ZMod (n + 1)`, the global Wilson loop `∑ i, (f (i + 1) - f i)` of
any periodic potential `f` vanishes identically; and
(c) Under the static gauge shift `φ(p) := θ(p) - χ(p)`, every gauge-covariant link difference
`(θ q - θ p) - (χ q - χ p)` equals `φ q - φ p` identically, preserving elastic torque
`J sin(Δ_cov θ)`, CLR alignment `cos(Δ_cov θ)`, and bond cosine energy `J cos(Δ_cov θ)`. -/
theorem three_d_discrete_gauge_invariance_and_plaquette_curl_vanishing
    {P : Type*} (sx sy sz : P → P)
    (hsxy : ∀ p, sx (sy p) = sy (sx p))
    (hsyz : ∀ p, sy (sz p) = sz (sy p))
    (hszx : ∀ p, sz (sx p) = sx (sz p))
    (χ θ : P → ℝ) (p q : P) (J : ℝ)
    {n : ℕ} (f : ZMod (n + 1) → ℝ) :
    (plaquetteHolonomy (pureGaugeLink χ sx) (pureGaugeLink χ sy) sx sy p = 0 ∧
     plaquetteHolonomy (pureGaugeLink χ sy) (pureGaugeLink χ sz) sy sz p = 0 ∧
     plaquetteHolonomy (pureGaugeLink χ sz) (pureGaugeLink χ sx) sz sx p = 0) ∧
    (∑ i : ZMod (n + 1), (f (i + 1) - f i) = 0) ∧
    (let φ : P → ℝ := fun u => θ u - χ u
     (θ q - θ p) - (χ q - χ p) = φ q - φ p ∧
     J * Real.sin ((θ q - θ p) - (χ q - χ p)) = J * Real.sin (φ q - φ p) ∧
     Real.cos ((θ q - θ p) - (χ q - χ p)) = Real.cos (φ q - φ p) ∧
     J * Real.cos ((θ q - θ p) - (χ q - χ p)) = J * Real.cos (φ q - φ p)) := by
  have hxy : plaquetteHolonomy (pureGaugeLink χ sx) (pureGaugeLink χ sy) sx sy p = 0 := by
    unfold plaquetteHolonomy pureGaugeLink
    rw [hsxy p]
    ring
  have hyz : plaquetteHolonomy (pureGaugeLink χ sy) (pureGaugeLink χ sz) sy sz p = 0 := by
    unfold plaquetteHolonomy pureGaugeLink
    rw [hsyz p]
    ring
  have hzx : plaquetteHolonomy (pureGaugeLink χ sz) (pureGaugeLink χ sx) sz sx p = 0 := by
    unfold plaquetteHolonomy pureGaugeLink
    rw [hszx p]
    ring
  have hcyc : ∑ i : ZMod (n + 1), (f (i + 1) - f i) = 0 := by
    rw [Finset.sum_sub_distrib]
    have hshift : (∑ i : ZMod (n + 1), f (i + 1)) = ∑ i : ZMod (n + 1), f i := by
      simpa using Equiv.sum_comp (Equiv.addRight (1 : ZMod (n + 1))) f
    rw [hshift, sub_self]
  refine ⟨⟨hxy, hyz, hzx⟩, hcyc, ?_⟩
  intro φ
  have hdiff : (θ q - θ p) - (χ q - χ p) = φ q - φ p := by
    dsimp only [φ]
    ring
  rw [hdiff]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- 2. Open-Membrane Dislocation-Loop Holonomy Obstruction, 4-Edge Plaquette Dirichlet Lower
Bound, and Non-Trivial Flat-Torus Cohomology (`H¹(T³)`).
(a) For an open 2D fault membrane `M ⊆ P` carrying `A_x = δ₀ · 1_M` (`A_y = 0`), every
`xy`-plaquette straddling `∂M` (`p ∈ M`, `sy p ∉ M`) carries exact holonomy `Φ_xy(p) = δ₀`
(and `-δ₀` on the opposite boundary), proving that whenever `δ₀ ≠ 0`, `A` is NOT exact `dχ`
for ANY scalar potential `χ : P → ℝ`;
(b) On ANY 4-edge plaquette whose oriented covariant mismatches satisfy `d₁ + d₂ + d₃ + d₄ = δ₀`,
the discrete plaquette Dirichlet sum obeys `δ₀² / 4 ≤ d₁² + d₂² + d₃² + d₄²` (strictly `> 0`
for `δ₀ ≠ 0`); and
(c) On a periodic 3-torus `T³ = (ZMod (n + 1))³`, a full-slice flat Wilson sheet
`A_x(x, y, z) = if x = x₀ then δ₀ else 0`, `A_y = A_z = 0` has identically ZERO curvature on
every elementary `xy`, `yz`, and `zx` plaquette, YET non-zero global `x`-cycle Wilson loop
`∑ x, A_x(x, y, z) = δ₀` (hence NOT exact `dχ` for any periodic `χ` when `δ₀ ≠ 0`), while
uniform spiral relaxation across `L > 0` sites lowers per-bond loss to
`1 - cos(δ₀ / L) ≤ δ₀² / (2 L²)` (strictly above `4 / r` whenever `δ₀² / (2 L²) < 1 - 4 / r`). -/
theorem open_membrane_dislocation_loop_plaquette_holonomy_obstruction
    {P : Type*} [DecidableEq P] (sx sy : P → P)
    (hsxy : ∀ p, sx (sy p) = sy (sx p))
    (M : P → Prop) [DecidablePred M]
    {δ₀ d1 d2 d3 d4 L r : ℝ} (hδ : δ₀ ≠ 0) (hsum : d1 + d2 + d3 + d4 = δ₀)
    (hL : 0 < L)
    (p_pos p_neg : P) (hp_in : M p_pos) (hp_out : ¬ M (sy p_pos))
    (hn_out : ¬ M p_neg) (hn_in : M (sy p_neg))
    {n : ℕ} (x0 x y z : ZMod (n + 1)) :
    (let Ax : P → ℝ := fun u => if M u then δ₀ else 0
     let Ay : P → ℝ := fun _ => 0
     plaquetteHolonomy Ax Ay sx sy p_pos = δ₀ ∧
     plaquetteHolonomy Ax Ay sx sy p_neg = -δ₀ ∧
     ¬ ∃ χ : P → ℝ, (∀ u, Ax u = pureGaugeLink χ sx u) ∧ (∀ u, Ay u = pureGaugeLink χ sy u)) ∧
    (δ₀ ^ 2 / 4 ≤ d1 ^ 2 + d2 ^ 2 + d3 ^ 2 + d4 ^ 2 ∧
     0 < d1 ^ 2 + d2 ^ 2 + d3 ^ 2 + d4 ^ 2) ∧
    (let AxT : ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) → ℝ :=
       fun u => if u.1 = x0 then δ₀ else 0
     let Azero : ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) → ℝ := fun _ => 0
     let sX : ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) → ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) :=
       fun u => (u.1 + 1, u.2.1, u.2.2)
     let sY : ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) → ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) :=
       fun u => (u.1, u.2.1 + 1, u.2.2)
     let sZ : ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) → ZMod (n + 1) × ZMod (n + 1) × ZMod (n + 1) :=
       fun u => (u.1, u.2.1, u.2.2 + 1)
     plaquetteHolonomy AxT Azero sX sY (x, y, z) = 0 ∧
     plaquetteHolonomy Azero Azero sY sZ (x, y, z) = 0 ∧
     plaquetteHolonomy Azero AxT sZ sX (x, y, z) = 0 ∧
     (∑ ix : ZMod (n + 1), AxT (ix, y, z)) = δ₀ ∧
     (¬ ∃ f : ZMod (n + 1) → ℝ, ∀ ix, AxT (ix, y, z) = f (ix + 1) - f ix) ∧
     1 - Real.cos (δ₀ / L) ≤ δ₀ ^ 2 / (2 * L ^ 2) ∧
     (δ₀ ^ 2 / (2 * L ^ 2) < 1 - 4 / r → 4 / r < Real.cos (δ₀ / L))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro Ax Ay
    have h1 : plaquetteHolonomy Ax Ay sx sy p_pos = δ₀ := by
      unfold plaquetteHolonomy
      simp [Ax, Ay, hp_in, hp_out]
    have h2 : plaquetteHolonomy Ax Ay sx sy p_neg = -δ₀ := by
      unfold plaquetteHolonomy
      simp [Ax, Ay, hn_out, hn_in]
    have hno : ¬ ∃ χ : P → ℝ, (∀ u, Ax u = pureGaugeLink χ sx u) ∧ (∀ u, Ay u = pureGaugeLink χ sy u) := by
      rintro ⟨χ, hAx, hAy⟩
      have h0 := hAx p_pos
      have h1' := hAy (sx p_pos)
      have h2' := hAx (sy p_pos)
      have h3' := hAy p_pos
      dsimp only [pureGaugeLink] at h0 h1' h2' h3'
      rw [hsxy p_pos] at h2'
      have hzero : plaquetteHolonomy Ax Ay sx sy p_pos = 0 := by
        unfold plaquetteHolonomy
        linarith
      exact hδ (h1.symm.trans hzero)
    exact ⟨h1, h2, hno⟩
  · have hcs : δ₀ ^ 2 / 4 ≤ d1 ^ 2 + d2 ^ 2 + d3 ^ 2 + d4 ^ 2 := by
      rw [← hsum]
      nlinarith [sq_nonneg (d1 - d2), sq_nonneg (d1 - d3), sq_nonneg (d1 - d4),
                 sq_nonneg (d2 - d3), sq_nonneg (d2 - d4), sq_nonneg (d3 - d4)]
    have hpos : 0 < d1 ^ 2 + d2 ^ 2 + d3 ^ 2 + d4 ^ 2 := by
      have hsq : 0 < δ₀ ^ 2 / 4 := by positivity
      linarith
    exact ⟨hcs, hpos⟩
  · intro AxT Azero sX sY sZ
    have hxy : plaquetteHolonomy AxT Azero sX sY (x, y, z) = 0 := by
      unfold plaquetteHolonomy
      dsimp only [AxT, Azero, sX, sY]
      split_ifs <;> ring
    have hyz : plaquetteHolonomy Azero Azero sY sZ (x, y, z) = 0 := by
      unfold plaquetteHolonomy
      dsimp only [Azero]
      ring
    have hzx : plaquetteHolonomy Azero AxT sZ sX (x, y, z) = 0 := by
      unfold plaquetteHolonomy
      dsimp only [AxT, Azero, sZ, sX]
      split_ifs <;> ring
    have hloop : (∑ ix : ZMod (n + 1), AxT (ix, y, z)) = δ₀ := by
      dsimp only [AxT]
      simp
    have hno_exact : ¬ ∃ f : ZMod (n + 1) → ℝ, ∀ ix, AxT (ix, y, z) = f (ix + 1) - f ix := by
      rintro ⟨f, hf⟩
      have hsum_zero : (∑ ix : ZMod (n + 1), AxT (ix, y, z)) = 0 := by
        calc
          (∑ ix : ZMod (n + 1), AxT (ix, y, z))
              = ∑ ix : ZMod (n + 1), (f (ix + 1) - f ix) := by
                refine Finset.sum_congr rfl fun ix _ => hf ix
          _ = 0 := by
                rw [Finset.sum_sub_distrib]
                have hshift : (∑ ix : ZMod (n + 1), f (ix + 1)) = ∑ ix : ZMod (n + 1), f ix := by
                  simpa using Equiv.sum_comp (Equiv.addRight (1 : ZMod (n + 1))) f
                rw [hshift, sub_self]
      exact hδ (hloop.symm.trans hsum_zero)
    have hcos_quad : 1 - Real.cos (δ₀ / L) ≤ δ₀ ^ 2 / (2 * L ^ 2) := by
      set u := δ₀ / L
      have hsin_id : 1 - Real.cos u = 2 * Real.sin (u / 2) ^ 2 := by
        have hc := Real.cos_two_mul (u / 2)
        have h2 : 2 * (u / 2) = u := by ring
        rw [h2] at hc
        nlinarith [Real.sin_sq_add_cos_sq (u / 2)]
      have hsin_ub : |Real.sin (u / 2)| ≤ |u / 2| := Real.abs_sin_le_abs
      have hsq_ub : Real.sin (u / 2) ^ 2 ≤ (u / 2) ^ 2 := by
        have h := pow_le_pow_left₀ (abs_nonneg _) hsin_ub 2
        simpa [sq_abs] using h
      have halg : 2 * (u / 2) ^ 2 = δ₀ ^ 2 / (2 * L ^ 2) := by
        dsimp only [u]
        field_simp [hL.ne']
      linarith
    have hsurv : δ₀ ^ 2 / (2 * L ^ 2) < 1 - 4 / r → 4 / r < Real.cos (δ₀ / L) := by
      intro hlt; linarith
    exact ⟨hxy, hyz, hzx, hloop, hno_exact, hcos_quad, hsurv⟩

/-- 3. Exact Exponential CLR Healing Horizon, Finite-Time Crossing Guarantee, and
Alignment-Lag Healing Penalty (Directly Formalizing the MS-4 → MS-4B Extended Horizon).
(a) Grönwall exponential gap decay: for any differentiable trajectory `K : ℝ → ℝ` on `[0, T]`
(`T ≥ 0`) obeying `K'(t) ≥ λ (K_inf - K(t))` (`λ > 0`), the remaining healing deficit shrinks
at least exponentially: `K_inf - K(T) ≤ (K_inf - K(0)) * exp(-λ T)`;
(b) Exact finite-horizon crossing time: whenever `0 < K_inf`, `K(0) < K_inf`, `0 < ε`, and
`T > (1 / λ) * log((K_inf - K(0)) / (ε * K_inf))`, the bond strictly crosses the target healing
threshold `(1 - ε) * K_inf < K(T)`; and
(c) Strict alignment-lag penalty: for any `η > 0, K > 0`, and residual alignment `c < 1`,
the instantaneous living CLR healing drift satisfies
`alignedCliffordCLR_U1 η r 1 K - alignedCliffordCLR_U1 η r c K = (1 - c) * η * R_U1 K > 0`. -/
theorem exact_clr_exponential_healing_horizon_and_monotone_rebound
    {K K' : ℝ → ℝ} {lam K_inf T eps η r c K_cur : ℝ}
    (hlam : 0 < lam) (hT : 0 ≤ T)
    (hderiv : ∀ t ∈ Set.Icc (0 : ℝ) T, HasDerivAt K (K' t) t)
    (hbound : ∀ t ∈ Set.Icc (0 : ℝ) T, lam * (K_inf - K t) ≤ K' t)
    (hKinf : 0 < K_inf) (hK0 : K 0 < K_inf) (heps : 0 < eps)
    (hη : 0 < η) (hKcur : 0 < K_cur) (hc : c < 1) :
    (K_inf - K T ≤ (K_inf - K 0) * Real.exp (-lam * T)) ∧
    ((Real.log ((K_inf - K 0) / (eps * K_inf)) / lam < T) → (1 - eps) * K_inf < K T) ∧
    (alignedCliffordCLR_U1 η r 1 K_cur - alignedCliffordCLR_U1 η r c K_cur =
       (1 - c) * η * R_U1 K_cur ∧
     alignedCliffordCLR_U1 η r c K_cur < alignedCliffordCLR_U1 η r 1 K_cur) := by
  -- Define negated Grönwall envelope h(t) = -exp(lam * t) * (K_inf - K t), show h'(t) ≥ 0 on [0, T]
  let h : ℝ → ℝ := fun t => -(Real.exp (lam * t) * (K_inf - K t))
  have hh_deriv : ∀ t ∈ Set.Icc (0 : ℝ) T,
      HasDerivAt h (Real.exp (lam * t) * (K' t - lam * (K_inf - K t))) t := by
    intro t ht
    have hexp : HasDerivAt (fun τ => Real.exp (lam * τ)) (Real.exp (lam * t) * lam) t := by
      have hmul : HasDerivAt (fun τ => lam * τ) lam t := by
        simpa using (hasDerivAt_id t).const_mul lam
      simpa [mul_comm] using hmul.exp
    have hgap : HasDerivAt (fun τ => K_inf - K τ) (-(K' t)) t := by
      simpa [sub_eq_add_neg] using (hderiv t ht).neg.const_add K_inf
    have hprod := (hexp.mul hgap).neg
    convert hprod using 1
    ring
  have hh_mono : MonotoneOn h (Set.Icc (0 : ℝ) T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    · intro t ht
      exact (hh_deriv t ht).continuousAt.continuousWithinAt
    · intro t ht
      exact (hh_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · intro t ht
      have ht_icc : t ∈ Set.Icc (0 : ℝ) T := interior_subset ht
      rw [(hh_deriv t ht_icc).deriv]
      have h1 : 0 ≤ Real.exp (lam * t) := (Real.exp_pos _).le
      have h2 : 0 ≤ K' t - lam * (K_inf - K t) := sub_nonneg.mpr (hbound t ht_icc)
      exact mul_nonneg h1 h2
  have hle0 : h 0 ≤ h T := hh_mono ⟨le_refl 0, hT⟩ ⟨hT, le_refl T⟩ hT
  have hgron : K_inf - K T ≤ (K_inf - K 0) * Real.exp (-lam * T) := by
    have hraw : Real.exp (lam * T) * (K_inf - K T) ≤ K_inf - K 0 := by
      dsimp only [h] at hle0
      simp only [mul_zero, Real.exp_zero, one_mul] at hle0
      linarith
    have hexp_neg : 0 < Real.exp (-lam * T) := Real.exp_pos _
    have hmul := mul_le_mul_of_nonneg_right hraw hexp_neg.le
    have hcancel : Real.exp (lam * T) * (K_inf - K T) * Real.exp (-lam * T) = K_inf - K T := by
      calc
        Real.exp (lam * T) * (K_inf - K T) * Real.exp (-lam * T)
            = (Real.exp (lam * T) * Real.exp (-lam * T)) * (K_inf - K T) := by ring
        _ = Real.exp (lam * T + -lam * T) * (K_inf - K T) := by rw [← Real.exp_add]
        _ = K_inf - K T := by simp
    linarith
  have hcross : (Real.log ((K_inf - K 0) / (eps * K_inf)) / lam < T) → (1 - eps) * K_inf < K T := by
    intro hTgt
    have hgap0_pos : 0 < K_inf - K 0 := sub_pos.mpr hK0
    have heK_pos : 0 < eps * K_inf := mul_pos heps hKinf
    have hratio_pos : 0 < (K_inf - K 0) / (eps * K_inf) := div_pos hgap0_pos heK_pos
    have hlamT : Real.log ((K_inf - K 0) / (eps * K_inf)) < lam * T := by
      rw [div_lt_iff₀ hlam] at hTgt
      linarith
    have hexp_lt : (K_inf - K 0) / (eps * K_inf) < Real.exp (lam * T) := by
      calc
        (K_inf - K 0) / (eps * K_inf) = Real.exp (Real.log ((K_inf - K 0) / (eps * K_inf))) :=
          (Real.exp_log hratio_pos).symm
        _ < Real.exp (lam * T) := Real.exp_lt_exp.mpr hlamT
    have hprod_lt : (K_inf - K 0) * Real.exp (-lam * T) < eps * K_inf := by
      have h1 : K_inf - K 0 < Real.exp (lam * T) * (eps * K_inf) := (div_lt_iff₀ heK_pos).mp hexp_lt
      have h2 := mul_lt_mul_of_pos_right h1 (Real.exp_pos (-lam * T))
      have hc2 : Real.exp (lam * T) * (eps * K_inf) * Real.exp (-lam * T) = eps * K_inf := by
        calc
          Real.exp (lam * T) * (eps * K_inf) * Real.exp (-lam * T)
              = (Real.exp (lam * T) * Real.exp (-lam * T)) * (eps * K_inf) := by ring
          _ = Real.exp (lam * T + -lam * T) * (eps * K_inf) := by rw [← Real.exp_add]
          _ = eps * K_inf := by simp
      linarith
    linarith
  have hlag_eq :
      alignedCliffordCLR_U1 η r 1 K_cur - alignedCliffordCLR_U1 η r c K_cur =
        (1 - c) * η * R_U1 K_cur := by
    unfold alignedCliffordCLR_U1
    ring
  have hlag_lt : alignedCliffordCLR_U1 η r c K_cur < alignedCliffordCLR_U1 η r 1 K_cur := by
    have hRpos : 0 < R_U1 K_cur := R_U1_pos_of_pos hKcur
    have h1mc : 0 < 1 - c := sub_pos.mpr hc
    have hpos : 0 < (1 - c) * η * R_U1 K_cur := by positivity
    linarith
  exact ⟨hgron, hcross, hlag_eq, hlag_lt⟩

/-- 4. Living CLR Tearing vs. Unwinding & Dynamical Self-Pinning Dichotomy.
Under unified `alignedCliffordCLR_U1 η r c K` (`η > 0, r > 4, K₀ > 0`):
(a) Shared initial negative tearing drift: for EVERY sub-critical mismatch `cos δ₀ ≤ 4 / r`
(covering ALL negative-cosine angles `cos δ₀ ≤ 0` and all `0 < cos δ₀ ≤ 4 / r`), the initial
living CLR drift is strictly negative (`alignedCliffordCLR_U1 η r (cos δ₀) K₀ < 0`) — proving
BOTH a topological fault and a matched-mismatch pure-gauge decoy initially dip below `K₀`;
(b) Exact `δ₀ = π` dynamical self-pinning limit: at `δ₀ = π`, the elastic unwinding torque
vanishes identically (`J * sin π = 0`) while living CLR tears strictly (`-η (R_U1 K₀ + 2 K₀ / r) < 0`),
a purely living-lattice effect that vanishes on a frozen lattice (`η = 0`); and
(c) Dip-and-rebound sign flip: whenever phase unwinding reduces the covariant mismatch to `δ₁`
inside the survival cone `2 * K_t / r < cos δ₁ * R_U1 K_t`, CLR drift flips strictly positive
(`0 < alignedCliffordCLR_U1 η r (cos δ₁) K_t`), driving rebound back toward `K*`. -/
theorem living_clr_tearing_vs_unwinding_self_pinning_dichotomy
    {η r K₀ K_t J δ₀ δ₁ : ℝ}
    (hη : 0 < η) (hr : 4 < r) (hK₀ : 0 < K₀)
    (hsub : Real.cos δ₀ ≤ 4 / r)
    (hcone : 2 * K_t / r < Real.cos δ₁ * R_U1 K_t) :
    alignedCliffordCLR_U1 η r (Real.cos δ₀) K₀ < 0 ∧
    (J * Real.sin Real.pi = 0 ∧
     alignedCliffordCLR_U1 η r (Real.cos Real.pi) K₀ = -(η * (R_U1 K₀ + 2 * K₀ / r)) ∧
     alignedCliffordCLR_U1 η r (Real.cos Real.pi) K₀ < 0 ∧
     alignedCliffordCLR_U1 0 r (Real.cos Real.pi) K₀ = 0) ∧
    0 < alignedCliffordCLR_U1 η r (Real.cos δ₁) K_t := by
  have hr_pos : 0 < r := by linarith
  have hR_pos : 0 < R_U1 K₀ := R_U1_pos_of_pos hK₀
  have hR_lt : R_U1 K₀ < K₀ / 2 := R_U1_lt_half_of_pos hK₀
  have htear : alignedCliffordCLR_U1 η r (Real.cos δ₀) K₀ < 0 := by
    unfold alignedCliffordCLR_U1
    have h1 : Real.cos δ₀ * R_U1 K₀ ≤ (4 / r) * R_U1 K₀ :=
      mul_le_mul_of_nonneg_right hsub hR_pos.le
    have h2 : (4 / r) * R_U1 K₀ < (4 / r) * (K₀ / 2) :=
      mul_lt_mul_of_pos_left hR_lt (div_pos (by norm_num) hr_pos)
    have h3 : (4 / r) * (K₀ / 2) = 2 * K₀ / r := by ring
    have hneg : Real.cos δ₀ * R_U1 K₀ - 2 * K₀ / r < 0 := by linarith
    exact mul_neg_of_pos_of_neg hη hneg
  have hsin_pi : J * Real.sin Real.pi = 0 := by simp [Real.sin_pi]
  have hpi_eq : alignedCliffordCLR_U1 η r (Real.cos Real.pi) K₀ = -(η * (R_U1 K₀ + 2 * K₀ / r)) := by
    unfold alignedCliffordCLR_U1
    rw [Real.cos_pi]
    ring
  have hpi_neg : alignedCliffordCLR_U1 η r (Real.cos Real.pi) K₀ < 0 := by
    rw [hpi_eq]
    have hpos : 0 < η * (R_U1 K₀ + 2 * K₀ / r) := by positivity
    linarith
  have hpi_frz : alignedCliffordCLR_U1 0 r (Real.cos Real.pi) K₀ = 0 := by
    simp [alignedCliffordCLR_U1]
  have hrebound : 0 < alignedCliffordCLR_U1 η r (Real.cos δ₁) K_t := by
    unfold alignedCliffordCLR_U1
    exact mul_pos hη (sub_pos.mpr hcone)
  exact ⟨htear, ⟨hsin_pi, hpi_eq, hpi_neg, hpi_frz⟩, hrebound⟩

/-- 5. Exact Matched-Local-Mismatch Pure-Gauge Ground Energy Zero vs. Non-Trivial Plaquette
Topological Positivity.
(a) At `t = 0` (`θ ≡ 0`), when a fault and pure-gauge decoy share identical local bond gauge `δ₀`
and identical pre-bruised stiffness `K₀`, their local bond energy and initial CLR drift are
identically equal;
(b) Globally, any pure-gauge lattice `A_e = χ(dst e) - χ(src e)` achieves identically ZERO
phase-alignment energy at `θ = χ`; whereas
(c) On ANY 4-bond plaquette with non-trivial holonomy `d₁ + d₂ + d₃ + d₄ = δ₀` where
`0 < δ₀ < 2π`, NO phase configuration can simultaneously satisfy `cos d_i = 1` on all four edges,
forcing strictly positive alignment frustration energy `0 < ∑_{i=1}^4 (1 - cos d_i)` at every
fixed positive bond stiffness `J > 0`. -/
theorem matched_local_mismatch_pure_gauge_energy_zero_vs_fault_positivity
    {V E : Type*} [Fintype E] (src dst : E → V)
    (χ : V → ℝ) (J_e : E → ℝ)
    {J η r K₀ δ₀ d1 d2 d3 d4 : ℝ}
    (hJ : 0 < J) (hδ_pos : 0 < δ₀) (hδ_lt : δ₀ < 2 * Real.pi)
    (hsum : d1 + d2 + d3 + d4 = δ₀) :
    (J * (1 - Real.cos ((0 - 0) - δ₀)) = J * (1 - Real.cos δ₀) ∧
     alignedCliffordCLR_U1 η r (Real.cos ((0 - 0) - δ₀)) K₀ =
       alignedCliffordCLR_U1 η r (Real.cos δ₀) K₀) ∧
    (∑ e : E, J_e e * (1 - Real.cos ((χ (dst e) - χ (src e)) - (χ (dst e) - χ (src e)))) = 0) ∧
    (¬ (Real.cos d1 = 1 ∧ Real.cos d2 = 1 ∧ Real.cos d3 = 1 ∧ Real.cos d4 = 1) ∧
     0 < J * ((1 - Real.cos d1) + (1 - Real.cos d2) + (1 - Real.cos d3) + (1 - Real.cos d4))) := by
  have hmatch_e : J * (1 - Real.cos ((0 - 0) - δ₀)) = J * (1 - Real.cos δ₀) := by
    simp [Real.cos_neg]
  have hmatch_clr :
      alignedCliffordCLR_U1 η r (Real.cos ((0 - 0) - δ₀)) K₀ =
        alignedCliffordCLR_U1 η r (Real.cos δ₀) K₀ := by
    simp [Real.cos_neg]
  have hzero :
      (∑ e : E, J_e e * (1 - Real.cos ((χ (dst e) - χ (src e)) - (χ (dst e) - χ (src e))))) = 0 := by
    simp
  have hcos_eq_one_int : ∀ x : ℝ, Real.cos x = 1 → ∃ k : ℤ, (k : ℝ) * (2 * Real.pi) = x := by
    intro x hcx
    have hsin_sq : 1 - Real.cos x = 2 * Real.sin (x / 2) ^ 2 := by
      have hc := Real.cos_two_mul (x / 2)
      have h2 : 2 * (x / 2) = x := by ring
      rw [h2] at hc
      nlinarith [Real.sin_sq_add_cos_sq (x / 2)]
    have hsin0 : Real.sin (x / 2) = 0 := by
      have hsq0 : Real.sin (x / 2) ^ 2 = 0 := by linarith
      exact sq_eq_zero_iff.mp hsq0
    rcases Real.sin_eq_zero_iff.mp hsin0 with ⟨k, hk⟩
    exact ⟨k, by linarith⟩
  have hno_all_one : ¬ (Real.cos d1 = 1 ∧ Real.cos d2 = 1 ∧ Real.cos d3 = 1 ∧ Real.cos d4 = 1) := by
    rintro ⟨h1, h2, h3, h4⟩
    rcases hcos_eq_one_int d1 h1 with ⟨k1, hk1⟩
    rcases hcos_eq_one_int d2 h2 with ⟨k2, hk2⟩
    rcases hcos_eq_one_int d3 h3 with ⟨k3, hk3⟩
    rcases hcos_eq_one_int d4 h4 with ⟨k4, hk4⟩
    have hpi_pos : 0 < 2 * Real.pi := by positivity
    set k : ℤ := k1 + k2 + k3 + k4
    have hk_eq : (k : ℝ) * (2 * Real.pi) = δ₀ := by
      have : ((k1 + k2 + k3 + k4 : ℤ) : ℝ) * (2 * Real.pi) = d1 + d2 + d3 + d4 := by
        push_cast
        linarith
      simpa [k, hsum] using this
    rcases le_or_gt k 0 with hk_le | hk_gt
    · have hk_r : (k : ℝ) ≤ 0 := by exact_mod_cast hk_le
      have hprod_le : (k : ℝ) * (2 * Real.pi) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg hk_r hpi_pos.le
      linarith
    · have hk_ge1 : (1 : ℤ) ≤ k := hk_gt
      have hk_r : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk_ge1
      have hprod_ge : 2 * Real.pi ≤ (k : ℝ) * (2 * Real.pi) := by nlinarith
      linarith
  have hsum_pos :
      0 < (1 - Real.cos d1) + (1 - Real.cos d2) + (1 - Real.cos d3) + (1 - Real.cos d4) := by
    have h1 : 0 ≤ 1 - Real.cos d1 := sub_nonneg.mpr (Real.cos_le_one d1)
    have h2 : 0 ≤ 1 - Real.cos d2 := sub_nonneg.mpr (Real.cos_le_one d2)
    have h3 : 0 ≤ 1 - Real.cos d3 := sub_nonneg.mpr (Real.cos_le_one d3)
    have h4 : 0 ≤ 1 - Real.cos d4 := sub_nonneg.mpr (Real.cos_le_one d4)
    have hne : (1 - Real.cos d1) + (1 - Real.cos d2) + (1 - Real.cos d3) + (1 - Real.cos d4) ≠ 0 := by
      intro hz
      have hc1 : Real.cos d1 = 1 := by linarith
      have hc2 : Real.cos d2 = 1 := by linarith
      have hc3 : Real.cos d3 = 1 := by linarith
      have hc4 : Real.cos d4 = 1 := by linarith
      exact hno_all_one ⟨hc1, hc2, hc3, hc4⟩
    exact lt_of_le_of_ne (by linarith) hne.symm
  exact ⟨⟨hmatch_e, hmatch_clr⟩, hzero, hno_all_one, mul_pos hJ hsum_pos⟩

/-- 6. Full 3-Axis Static-Gauge Living Inertial Lyapunov Balance & Undamped Hamiltonian Limit.
On ANY finite 3D grid or mixed-level octree `(C, E)` equipped with an arbitrary static edge gauge
field `A : E → ℝ` (covering full `(A_x, A_y, A_z)` pure-gauge bubbles, domes, flat Wilson sheets,
and open-membrane faults), positive cell masses `m c > 0`, nonnegative face weights `w e ≥ 0`,
smooth `J'(K) = R_G(K)`, `U_e'(K) = 2 K / r_e`, damping `γ ≥ 0`, and plasticity `η ≥ 0`:
the gauge-covariant living inertial Lyapunov functional `L_A(t) = F_A(t) - T_kin(t)` satisfies
exact monotonic balance `L_A'(t) = γ ∑ m_c v_c² + η ∑ w_e g_clr(A, e)² ≥ 0`, reducing to exact
energy conservation `L_A'(t) = 0` when `γ = η = 0`. -/
theorem living_3d_gauge_lyapunov_balance_full_3axis
    {C E : Type*} [Fintype C] [DecidableEq C] [Fintype E]
    (src dst : E → C) (A : E → ℝ)
    (m : C → ℝ) (hm : ∀ c, 0 < m c)
    (w : E → ℝ) (hw : ∀ e, 0 ≤ w e)
    (r_e : E → ℝ)
    (J R_G : ℝ → ℝ) (hJ : ∀ k, HasDerivAt J (R_G k) k)
    (U_e : E → ℝ → ℝ) (hUe : ∀ e k, HasDerivAt (U_e e) (2 * k / r_e e) k)
    (γ η : ℝ) (hγ : 0 ≤ γ) (hη : 0 ≤ η)
    (θ v : C → ℝ → ℝ) (K : E → ℝ → ℝ) (t : ℝ)
    (hθ : ∀ c, HasDerivAt (θ c) (v c t) t)
    (hv : ∀ c, HasDerivAt (v c)
      ((((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)) -
        γ * m c * v c t) / m c) t)
    (hK : ∀ e, HasDerivAt (K e)
      (η * (R_G (K e t) * Real.cos (θ (dst e) t - θ (src e) t - A e) - 2 * K e t / r_e e)) t) :
    let F_A : ℝ → ℝ := fun τ =>
      ∑ e : E, w e * (J (K e τ) * Real.cos (θ (dst e) τ - θ (src e) τ - A e) - U_e e (K e τ))
    let Tkin : ℝ → ℝ := fun τ =>
      ∑ c : C, (m c / 2) * (v c τ) ^ 2
    let L_A : ℝ → ℝ := fun τ => F_A τ - Tkin τ
    let g_clr : E → ℝ := fun e =>
      R_G (K e t) * Real.cos (θ (dst e) t - θ (src e) t - A e) - 2 * K e t / r_e e
    let diss : ℝ :=
      γ * (∑ c : C, m c * (v c t) ^ 2) + η * (∑ e : E, w e * (g_clr e) ^ 2)
    HasDerivAt L_A diss t ∧ 0 ≤ diss ∧ (γ = 0 → η = 0 → HasDerivAt L_A 0 t) := by
  intro F_A Tkin L_A g_clr diss
  have hF_edge : ∀ e : E, HasDerivAt
      (fun τ => w e * (J (K e τ) * Real.cos (θ (dst e) τ - θ (src e) τ - A e) - U_e e (K e τ)))
      (η * w e * (g_clr e) ^ 2 -
       w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * (v (dst e) t - v (src e) t)) t := by
    intro e
    have hJK : HasDerivAt (fun τ => J (K e τ)) (R_G (K e t) * (η * g_clr e)) t :=
      (hJ (K e t)).comp t (hK e)
    have hdiff : HasDerivAt (fun τ => θ (dst e) τ - θ (src e) τ - A e) (v (dst e) t - v (src e) t) t := by
      have h1 := ((hθ (dst e)).fun_sub (hθ (src e))).sub_const (A e)
      convert h1 using 1
    have hcos : HasDerivAt (fun τ => Real.cos (θ (dst e) τ - θ (src e) τ - A e))
        (-Real.sin (θ (dst e) t - θ (src e) t - A e) * (v (dst e) t - v (src e) t)) t :=
      (Real.hasDerivAt_cos _).comp t hdiff
    have hprod := hJK.mul hcos
    have hUK : HasDerivAt (fun τ => U_e e (K e τ)) ((2 * K e t / r_e e) * (η * g_clr e)) t :=
      (hUe e (K e t)).comp t (hK e)
    have hsub := (hprod.sub hUK).const_mul (w e)
    convert hsub using 1
    dsimp only [g_clr]
    ring
  have hF : HasDerivAt F_A
      ((∑ e : E, η * w e * (g_clr e) ^ 2) -
       (∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * (v (dst e) t - v (src e) t))) t := by
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun e _ => hF_edge e
    convert hsum using 1
    rw [Finset.sum_sub_distrib]
  have hT_cell : ∀ c : C, HasDerivAt (fun τ => (m c / 2) * (v c τ) ^ 2)
      (v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)) -
       γ * m c * (v c t) ^ 2) t := by
    intro c
    have hmc_ne : m c ≠ 0 := (hm c).ne'
    have hsq := ((hv c).pow 2).const_mul (m c / 2)
    convert hsq using 1
    field_simp [hmc_ne]
    ring
  have hT : HasDerivAt Tkin
      ((∑ c : C, v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0))) -
       (∑ c : C, γ * m c * (v c t) ^ 2)) t := by
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun c _ => hT_cell c
    convert hsum using 1
    rw [Finset.sum_sub_distrib]
  have helastic :
      (∑ c : C, v c t *
        ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) -
         (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0))) =
      -(∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * (v (dst e) t - v (src e) t)) := by
    have h1 :
        ∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) =
        ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v (src e) t := by
      calc
        ∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)
            = ∑ c : C, ∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v c t else 0 := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
        _ = ∑ e : E, ∑ c : C, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v c t else 0 :=
              Finset.sum_comm
        _ = ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v (src e) t := by
              simp [Finset.sum_ite_eq]
    have h2 :
        ∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) =
        ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v (dst e) t := by
      calc
        ∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)
            = ∑ c : C, ∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v c t else 0 := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
        _ = ∑ e : E, ∑ c : C, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v c t else 0 :=
              Finset.sum_comm
        _ = ∑ e : E, w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) * v (dst e) t := by
              simp [Finset.sum_ite_eq]
    have hsplit :
        (∑ c : C, v c t *
          ((∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0) -
           (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0))) =
        (∑ c : C, v c t * (∑ e : E, if src e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)) -
        (∑ c : C, v c t * (∑ e : E, if dst e = c then w e * J (K e t) * Real.sin (θ (dst e) t - θ (src e) t - A e) else 0)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => by ring
    rw [hsplit, h1, h2, ← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun e _ => by ring
  have hL : HasDerivAt L_A diss t := by
    have hsub := hF.sub hT
    convert hsub using 1
    rw [helastic]
    dsimp only [diss]
    have hg1 : (∑ e : E, η * w e * (g_clr e) ^ 2) = η * (∑ e : E, w e * (g_clr e) ^ 2) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun e _ => by ring
    have hg2 : (∑ c : C, γ * m c * (v c t) ^ 2) = γ * (∑ c : C, m c * (v c t) ^ 2) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => by ring
    rw [hg1, hg2]
    ring
  have hdiss_nn : 0 ≤ diss := by
    dsimp only [diss]
    have h1 : 0 ≤ ∑ c : C, m c * (v c t) ^ 2 :=
      Finset.sum_nonneg fun c _ => mul_nonneg (hm c).le (sq_nonneg _)
    have h2 : 0 ≤ ∑ e : E, w e * (g_clr e) ^ 2 :=
      Finset.sum_nonneg fun e _ => mul_nonneg (hw e) (sq_nonneg _)
    exact add_nonneg (mul_nonneg hγ h1) (mul_nonneg hη h2)
  refine ⟨hL, hdiss_nn, ?_⟩
  intro hγ0 hη0
  have hd0 : diss = 0 := by
    dsimp only [diss]
    simp [hγ0, hη0]
  rwa [hd0] at hL

/-- 7. Exact Schur Series vs. Naive Rigid-Averaging Conductance Drop Ratio Across a Torn 3D Seam.
Across an `N`-bond 3D strand (`N ≥ 2`) with `N - 1` intact bulk bonds of stiffness `J_eq > 0`
and one torn seam bond of stiffness `ε * J_eq` (`0 < ε < 1`):
(a) The exact Schur series conductance drop equals `(1 - ε) / (ε * (N - 1) + 1)`;
(b) The naive rigid-averaging drop equals `(1 - ε) / N`; and
(c) Their exact separation ratio is `D_schur / D_rigid = N / (ε * (N - 1) + 1)`, which lies
strictly in `(1, N)` (approaching `N = 16` for MS-4 / MS-4B 16-bond strands as `ε → 0`). -/
theorem schur_vs_rigid_conductance_separation_for_torn_3d_fault
    {N J_eq eps : ℝ} (hN : 2 ≤ N) (hJ : 0 < J_eq) (heps0 : 0 < eps) (heps1 : eps < 1) :
    let G_schur : ℝ := ((N - 1) / J_eq + 1 / (eps * J_eq))⁻¹
    let G_hom : ℝ := J_eq / N
    let D_schur : ℝ := 1 - G_schur / G_hom
    let D_rigid : ℝ := 1 - ((N - 1) * J_eq + eps * J_eq) / (N * J_eq)
    D_schur = (1 - eps) / (eps * (N - 1) + 1) ∧
    D_rigid = (1 - eps) / N ∧
    D_schur / D_rigid = N / (eps * (N - 1) + 1) ∧
    1 < D_schur / D_rigid ∧
    D_schur / D_rigid < N := by
  intro G_schur G_hom D_schur D_rigid
  have hNpos : 0 < N := by linarith
  have hNm1 : 0 < N - 1 := by linarith
  have h1me : 0 < 1 - eps := by linarith
  have hden : 0 < eps * (N - 1) + 1 := by positivity
  have hDs : D_schur = (1 - eps) / (eps * (N - 1) + 1) := by
    dsimp only [D_schur, G_schur, G_hom]
    have hsum_eq : (N - 1) / J_eq + 1 / (eps * J_eq) = (eps * (N - 1) + 1) / (eps * J_eq) := by
      field_simp [hJ.ne', heps0.ne']
    rw [hsum_eq]
    field_simp [hJ.ne', heps0.ne', hNpos.ne', hden.ne']
    ring
  have hDr : D_rigid = (1 - eps) / N := by
    dsimp only [D_rigid]
    field_simp [hJ.ne', hNpos.ne']
    ring
  have hratio : D_schur / D_rigid = N / (eps * (N - 1) + 1) := by
    rw [hDs, hDr]
    field_simp [h1me.ne', hNpos.ne', hden.ne']
  have hgt1 : 1 < D_schur / D_rigid := by
    rw [hratio, one_lt_div hden]
    nlinarith
  have hltN : D_schur / D_rigid < N := by
    rw [hratio, div_lt_iff₀ hden]
    have hpos : 0 < N * eps * (N - 1) := by positivity
    nlinarith
  exact ⟨hDs, hDr, hratio, hgt1, hltN⟩

/-- 8. Direct `Foundation` Bridge: `U(1)` CLR Survival Wall `4 / r`, Universal Sub-Critical
Tearing, and Exact Module 92 Kirchhoff Series Conductance Anchor.
Anchors `MS-4B` directly to `Foundation.Rung0` (`clrDrift`) and `Foundation.Rung2`
(`alignedCliffordCLR_U1_existsUnique_iff`, `kirchhoffSeriesConductance`):
(a) `alignedCliffordCLR_U1 η r c K = clrDrift η r c K` identically;
(b) For `r > 4`, the critical alignment threshold `4 / r` satisfies `0 < 4 / r < 1`
(equaling `8 / 13` at `r = 6.5`), positive equilibrium exists iff `4 < c * r` (for `c > 0`),
and EVERY sub-critical alignment `c ≤ 4 / r` forces strict negative tearing drift for ALL `K > 0`;
(c) For any `b ≥ 1`, `kirchhoffSeriesConductance J_eq (eps * J_eq) b` matches the torn-seam
`b`-bond Schur series conductance `(((b - 1 : ℝ) / J_eq) + 1 / (eps * J_eq))⁻¹` identically. -/
theorem foundation_clr_survival_wall_and_ms4b_bridge
    {η r c K J_eq eps : ℝ} {b : ℕ}
    (hη : 0 < η) (hr : 4 < r) (hK : 0 < K)
    (hb : 1 ≤ b) :
    alignedCliffordCLR_U1 η r c K = clrDrift η r c K ∧
    (0 < 4 / r ∧ 4 / r < 1 ∧ (4 : ℝ) / (13 / 2) = 8 / 13) ∧
    (0 < c → ((∃! K_eq, 0 < K_eq ∧ alignedCliffordCLR_U1 η r c K_eq = 0) ↔ 4 < c * r)) ∧
    (c ≤ 4 / r → alignedCliffordCLR_U1 η r c K < 0) ∧
    kirchhoffSeriesConductance J_eq (eps * J_eq) b =
      (((b : ℝ) - 1) / J_eq + 1 / (eps * J_eq))⁻¹ := by
  have hr_pos : 0 < r := by linarith
  have h1 : alignedCliffordCLR_U1 η r c K = clrDrift η r c K :=
    alignedCliffordCLR_U1_eq_clrDrift η r c K
  have hwall : 0 < 4 / r ∧ 4 / r < 1 ∧ (4 : ℝ) / (13 / 2) = 8 / 13 := by
    refine ⟨div_pos (by norm_num) hr_pos, (div_lt_one hr_pos).mpr hr, by norm_num⟩
  have hiff : 0 < c → ((∃! K_eq, 0 < K_eq ∧ alignedCliffordCLR_U1 η r c K_eq = 0) ↔ 4 < c * r) :=
    fun hc => alignedCliffordCLR_U1_existsUnique_iff hη hr_pos hc
  have hsub : c ≤ 4 / r → alignedCliffordCLR_U1 η r c K < 0 := by
    intro hcle
    unfold alignedCliffordCLR_U1
    have hR_pos : 0 < R_U1 K := R_U1_pos_of_pos hK
    have hR_lt : R_U1 K < K / 2 := R_U1_lt_half_of_pos hK
    have hle1 : c * R_U1 K ≤ (4 / r) * R_U1 K := mul_le_mul_of_nonneg_right hcle hR_pos.le
    have hlt2 : (4 / r) * R_U1 K < (4 / r) * (K / 2) :=
      mul_lt_mul_of_pos_left hR_lt (div_pos (by norm_num) hr_pos)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    exact mul_neg_of_pos_of_neg hη (by linarith)
  have hkir : kirchhoffSeriesConductance J_eq (eps * J_eq) b =
      (((b : ℝ) - 1) / J_eq + 1 / (eps * J_eq))⁻¹ := by
    unfold kirchhoffSeriesConductance
    rw [Nat.cast_sub hb, Nat.cast_one]
  exact ⟨h1, hwall, hiff, hsub, hkir⟩

end
end Platonic.Multiscale3DTopologyHealingHandoff
