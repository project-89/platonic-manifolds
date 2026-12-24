import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-J7 Formal Proof Packet — Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference (`WaveCrystalLogSieve.lean`)

Directly imports `Foundation` (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`) and proves 15
machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the mathematical laws tested across Gates 1–4 of Experiment R-J7:

1. **Door 1 — Closed-Loop `Wave ↔ Crystal` Projective-Warp Collapse, Monomodal Origin Pinning & Direct Wave-Phase Ruler:**
   - `sl2_additive_projective_warp_and_wave_collapse`: Pure `SL(2, ℝ)` additive shift graphs admit
     an exact continuous projective/exponential warp `x(n) = c₀ - c₁ e^{-ε n}` with dilated steps
     `λ_k = -ε k` (`dx_e ≡ 0` for all `ε, n, k`), whereas enforcing uniform monochromatic wave-crest
     spacing across two consecutive steps (`x(1) - x(0) = x(2) - x(1)`, `c₁ ≠ 0`) collapses `ε = 0`.
   - `muGate_zero_and_bounds`: Smooth `C^∞` dilation gate `μ(λ) = sinh²(λ/2) / (lg² + sinh²(λ/2))`
     vanishes at `λ = 0` (`μ(0) = 0`), is even, satisfies `0 ≤ μ(λ) < 1` everywhere, and strictly
     activates (`0 < μ(λ)`) for every non-additive scaling operator `λ ≠ 0`.
   - `conformal_wave_origin_and_direct_phase_ruler`: On any affine-embedded integer lattice
     `x(n) = u₀ + s n` (`s > 0`, `k_w = 2 π / s`), multiplicative scaling balance
     `(e^{-λ/2} - e^{λ/2}) u_w - b̃ = 0` (`λ ≠ 0`) uniquely pins `u_w = u₀`, every integer site sits
     at constructive optical-lattice resonance `cos(k_w (x(n) - u₀)) = 1`, and the direct wave-phase
     readout `k_w (x(n) - u₀) / (2 π) = n` recovers exact coordinates with zero post-hoc Schur solver.
   - `tomlinson_monomodal_origin_uniqueness`: Frenkel–Kontorova / Tomlinson phase-slip elimination —
     whenever multiplicative origin stiffness satisfies `κ₀ > A k_w²` (`A ≥ 0, k_w > 0`),
     `A k_w sin(k_w (u₀ - u_w)) - κ₀ (u_w - u₀) = 0 ↔ u_w = u₀` (zero false integer-shifted troughs).
   - `closed_loop_two_family_wave_crystal_autonomous_ascent`: Unified continuous-time autonomous
     `MonotoneOn` free-capital ascent (`dF_wc / dt ≥ 0`) across both living crystal edge bonds
     `K_edge` and living optical-lattice wave-site bonds `K_wave` simultaneously.

2. **Door 2 — Logarithmic Scale Isomorphism, Prime-Power Single-Cavity Law & `χ^(2)` Sum-Frequency Prime Silence:**
   - `log_ruler_multiplicative_to_additive_bridge`: Exact logarithmic isomorphism
     `log(a * b) = log a + log b` (`a, b > 0`) and `log(p^k) = k * log p`.
   - `log_cavity_prime_power_resonance_iff`: In logarithmic scale `u_n = log n`, a single cavity of
     pitch `log p` (`p` prime) hits peak resonance `cos(2 π log n / log p) = 1` (`n ≥ 2`) iff `n` is a
     pure prime power `n = p^k` (`k ≥ 1`) — proving why mixed composites `p * q` (`p ≠ q`) require
     nonlinear sum-frequency / multi-bounce wave mixing in logarithmic coordinates.
   - `log_chi2_sum_frequency_prime_silence_iff`: Exact `χ^(2)` logarithmic sum-frequency primality law:
     `Nat.Prime n ↔ 2 ≤ n ∧ ∀ a b ≥ 2, log a + log b ≠ log n`.

3. **Door 2 — Order-Free `σ = 2` Multi-Bounce Contraction, Euler-Product Cross-Echo & `D_max`-Smoothness Horizon:**
   - `dirichlet_sigma2_order_free_contraction`: Exact permutation order-invariance of unordered
     resonator sums (`∑ i, f (σ i) = ∑ i, f i`) and strict `σ = 2` contraction
     `∑_{k=0}^{K-1} 1 / (k + 2)² ≤ 1 - 1 / (K + 1) < 1`, guaranteeing `|Ψ_K(2 + i γ)| < 1`.
   - `multi_bounce_neumann_and_two_prime_euler_echo`: For `‖z‖ < 1` in `ℂ`, `1 - z ≠ 0`,
     `z² / (1 - z) = (1 - z)⁻¹ - 1 - z`, and two-prime Euler factor multiplication explicitly
     generates both prime-power self-bounces and the cross-prime semiprime sum-frequency term
     `z_p z_q / ((1 - z_p)(1 - z_q))`.
   - `dmax_smooth_multi_bounce_horizon_iff` & `dmax_53_horizon_witnesses`: Multi-bounce logarithmic
     sums from `{log p : p ≤ D_max, Prime p}` hit `log n` (`n ≥ 2`) iff `n` is composite and
     `D_max`-smooth (`∀ p ∈ n.primeFactorsList, p ≤ D_max`), with machine-checked `D_max = 53`
     witnesses `2491 = 47 * 53` (caught unseen 4-digit hard semiprime) vs `118 = 2 * 59` (honest
     non-smooth horizon witness outside `D_max = 53`).
   - `sign_test_holm_rank1_bounds_rj7`: Exact `Nat.choose` conservative `n = 24` Holm bounds.
-/

namespace Platonic.WaveCrystalLogSieve

open scoped Matrix BigOperators
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Closed-Loop `Wave ↔ Crystal` Projective-Warp Collapse, Gate, Origin & Ascent -/

/-- Projective/exponentially warped lattice curve `x(n) = c₀ - c₁ e^{-ε n}`. -/
def xWarp (c₀ c₁ ε n : ℝ) : ℝ :=
  c₀ - c₁ * Real.exp (-ε * n)

/-- Exact `SL(2, ℝ)` Additive Projective-Warp Gauge Degeneracy & Monochromatic Wave Collapse:
(1) Along `xWarp c₀ c₁ ε n = c₀ - c₁ e^{-ε n}`, EVERY additive translation `n ↦ n + k` satisfies
    exact zero `SL(2, ℝ)` conformal residual under `λ_k = -ε k` and `b̃_k = c₀ (e^{ε k / 2} - e^{-ε k / 2})`,
    explaining why an open-loop conformal crystal without Euclidean wave back-action exhibits
    exponential pitch taper `λ_{+k} = -ε k`.
(2) Coupling to a uniform-pitch monochromatic standing wave (`x(1) - x(0) = x(2) - x(1)`, `c₁ ≠ 0`)
    uniquely forces `c₁ (1 - e^{-ε})² = 0`, collapsing the projective warp to `ε = 0`. -/
theorem sl2_additive_projective_warp_and_wave_collapse (c₀ c₁ ε : ℝ) :
    (∀ n k : ℝ,
      let lam_k : ℝ := -ε * k
      let bt_k : ℝ := c₀ * (Real.exp (ε * k / 2) - Real.exp (-(ε * k / 2)))
      Real.exp (-(lam_k / 2)) * xWarp c₀ c₁ ε (n + k) -
        Real.exp (lam_k / 2) * xWarp c₀ c₁ ε n - bt_k = 0) ∧
    (c₁ ≠ 0 →
      (xWarp c₀ c₁ ε 1 - xWarp c₀ c₁ ε 0 = xWarp c₀ c₁ ε 2 - xWarp c₀ c₁ ε 1 ↔ ε = 0)) := by
  refine ⟨?_, ?_⟩
  · intro n k
    unfold xWarp
    dsimp only
    have hexp1 : Real.exp (-(-ε * k / 2)) * Real.exp (-ε * (n + k)) =
        Real.exp (-(ε * k / 2) - ε * n) := by
      rw [← Real.exp_add]
      congr 1
      ring
    have hexp2 : Real.exp (-ε * k / 2) * Real.exp (-ε * n) =
        Real.exp (-(ε * k / 2) - ε * n) := by
      rw [← Real.exp_add]
      congr 1
      ring
    have hsign : Real.exp (-(-ε * k / 2)) = Real.exp (ε * k / 2) := by
      congr 1
      ring
    have hsign2 : Real.exp (-ε * k / 2) = Real.exp (-(ε * k / 2)) := by
      congr 1
      ring
    calc
      Real.exp (-(-ε * k / 2)) * (c₀ - c₁ * Real.exp (-ε * (n + k))) -
          Real.exp (-ε * k / 2) * (c₀ - c₁ * Real.exp (-ε * n)) -
          c₀ * (Real.exp (ε * k / 2) - Real.exp (-(ε * k / 2)))
        = c₀ * (Real.exp (-(-ε * k / 2)) - Real.exp (-ε * k / 2) -
            (Real.exp (ε * k / 2) - Real.exp (-(ε * k / 2)))) -
          c₁ * (Real.exp (-(-ε * k / 2)) * Real.exp (-ε * (n + k)) -
            Real.exp (-ε * k / 2) * Real.exp (-ε * n)) := by ring
      _ = 0 := by
        rw [hexp1, hexp2, hsign, hsign2]
        ring
  · intro hc1
    constructor
    · intro heq
      unfold xWarp at heq
      have hexp2 : Real.exp (-ε * 2) = Real.exp (-ε) ^ 2 := by
        rw [sq, ← Real.exp_add]
        congr 1
        ring
      simp only [mul_zero, Real.exp_zero, mul_one] at heq
      rw [hexp2] at heq
      have hsq : c₁ * (1 - Real.exp (-ε)) ^ 2 = 0 := by linarith
      have h1 : (1 - Real.exp (-ε)) ^ 2 = 0 := (mul_eq_zero.mp hsq).resolve_left hc1
      have h2 : 1 - Real.exp (-ε) = 0 := sq_eq_zero_iff.mp h1
      have h3 : Real.exp (-ε) = Real.exp 0 := by
        rw [Real.exp_zero]
        linarith
      have h4 : -ε = 0 := Real.exp_injective h3
      linarith
    · intro h0
      subst h0
      unfold xWarp
      simp

/-- Smooth `C^∞` dilation gate `μ(λ) = sinh²(λ / 2) / (lg² + sinh²(λ / 2))` separating additive
channels (`λ = 0 ↦ μ = 0`) from multiplicative scaling channels (`λ ≠ 0 ↦ 0 < μ < 1`). -/
def muGate (lg lam : ℝ) : ℝ :=
  Real.sinh (lam / 2) ^ 2 / (lg ^ 2 + Real.sinh (lam / 2) ^ 2)

/-- Exact zero-transparency, evenness, unit interval bounds, and strict non-additive activation of `muGate`. -/
theorem muGate_zero_and_bounds (lg lam : ℝ) (hg : lg ≠ 0) :
    muGate lg 0 = 0 ∧
    muGate lg (-lam) = muGate lg lam ∧
    0 ≤ muGate lg lam ∧
    muGate lg lam < 1 ∧
    (lam ≠ 0 → 0 < muGate lg lam) := by
  have hg2 : 0 < lg ^ 2 := sq_pos_of_ne_zero hg
  have hden : 0 < lg ^ 2 + Real.sinh (lam / 2) ^ 2 := by
    linarith [sq_nonneg (Real.sinh (lam / 2))]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold muGate
    simp
  · unfold muGate
    have hneg : -lam / 2 = -(lam / 2) := by ring
    rw [hneg, Real.sinh_neg, neg_sq]
  · unfold muGate
    exact div_nonneg (sq_nonneg _) hden.le
  · unfold muGate
    rw [div_lt_one hden]
    linarith
  · intro hlam
    unfold muGate
    have hhalf : lam / 2 ≠ 0 := div_ne_zero hlam two_ne_zero
    have hsh : Real.sinh (lam / 2) ≠ 0 := by
      intro h0
      exact hhalf (Real.sinh_eq_zero.mp h0)
    exact div_pos (sq_pos_of_ne_zero hsh) hden

/-- Direct Closed-Loop Wave-Phase Ruler Soundness:
On an affine integer crystal `x(n) = u₀ + s * n` (`s > 0`, carrier wavenumber `kw = 2 π / s`),
any active multiplicative channel (`lam ≠ 0`) with true origin balance `bt = (e^{-lam/2} - e^{lam/2}) u₀`
uniquely pins `u_w = u₀`, puts every integer site at peak standing-wave alignment `+1`, and recovers
`kw * (x(n) - u₀) / (2 π) = n` directly from the live wave phase with zero post-hoc matrix solver. -/
theorem conformal_wave_origin_and_direct_phase_ruler
    (u₀ s lam : ℝ) (hs : 0 < s) (hlam : lam ≠ 0) :
    let x : ℝ → ℝ := fun n => u₀ + s * n
    let kw : ℝ := 2 * Real.pi / s
    let bt : ℝ := (Real.exp (-(lam / 2)) - Real.exp (lam / 2)) * u₀
    (∀ u_w : ℝ, (Real.exp (-(lam / 2)) - Real.exp (lam / 2)) * u_w - bt = 0 ↔ u_w = u₀) ∧
    (∀ m : ℤ, Real.cos (kw * (x (m : ℝ) - u₀)) = 1) ∧
    (∀ n : ℝ, kw * (x n - u₀) / (2 * Real.pi) = n) := by
  intro x kw bt
  have hpi : 2 * Real.pi ≠ 0 := by positivity
  have hdiff_ne : Real.exp (-(lam / 2)) - Real.exp (lam / 2) ≠ 0 := by
    intro heq
    have hexp := Real.exp_injective (sub_eq_zero.mp heq)
    have hzero : lam = 0 := by linarith
    exact hlam hzero
  refine ⟨?_, ?_, ?_⟩
  · intro u_w
    dsimp only [bt]
    have hrew : (Real.exp (-(lam / 2)) - Real.exp (lam / 2)) * u_w -
        (Real.exp (-(lam / 2)) - Real.exp (lam / 2)) * u₀ =
        (Real.exp (-(lam / 2)) - Real.exp (lam / 2)) * (u_w - u₀) := by ring
    rw [hrew, mul_eq_zero, or_iff_right hdiff_ne, sub_eq_zero]
  · intro m
    dsimp only [x, kw]
    have harg : 2 * Real.pi / s * (u₀ + s * (m : ℝ) - u₀) = (m : ℝ) * (2 * Real.pi) := by
      field_simp [hs.ne']
      ring
    rw [harg]
    exact Real.cos_int_mul_two_pi m
  · intro n
    dsimp only [x, kw]
    field_simp [hs.ne', hpi]
    ring

/-- Frenkel–Kontorova / Tomlinson Monomodal Origin-Pinning Theorem:
Whenever multiplicative zero-origin stiffness `κ₀` exceeds the optical-lattice washboard curvature
`A * kw ^ 2` (`A ≥ 0, kw > 0`), all integer-shifted washboard traps disappear and `u_w = u₀` is the
unique stationary point of the combined origin + optical-lattice gradient on `ℝ`. -/
theorem tomlinson_monomodal_origin_uniqueness
    (A kw κ₀ u₀ u_w : ℝ) (hA : 0 ≤ A) (hkw : 0 < kw) (hκ : A * kw ^ 2 < κ₀) :
    A * kw * Real.sin (kw * (u₀ - u_w)) - κ₀ * (u_w - u₀) = 0 ↔ u_w = u₀ := by
  constructor
  · intro hgrad
    by_contra hne
    have hpos : 0 < |u_w - u₀| := abs_pos.mpr (sub_ne_zero.mpr hne)
    have hsin_le : |Real.sin (kw * (u₀ - u_w))| ≤ |kw * (u₀ - u_w)| :=
      Real.abs_sin_le_abs
    have habs_arg : |kw * (u₀ - u_w)| = kw * |u_w - u₀| := by
      rw [abs_mul, abs_of_pos hkw, abs_sub_comm]
    have h1 : |A * kw * Real.sin (kw * (u₀ - u_w))| ≤ A * kw ^ 2 * |u_w - u₀| := by
      rw [abs_mul, abs_mul, abs_of_nonneg hA, abs_of_pos hkw]
      have hmul := mul_le_mul_of_nonneg_left hsin_le (mul_nonneg hA hkw.le)
      rw [habs_arg] at hmul
      linarith
    have hκ_pos : 0 < κ₀ := lt_of_le_of_lt (by positivity) hκ
    have h2 : A * kw ^ 2 * |u_w - u₀| < |κ₀ * (u_w - u₀)| := by
      rw [abs_mul, abs_of_pos hκ_pos]
      exact mul_lt_mul_of_pos_right hκ hpos
    have heq_abs : |A * kw * Real.sin (kw * (u₀ - u_w))| = |κ₀ * (u_w - u₀)| := by
      rw [sub_eq_zero.mp hgrad]
    linarith
  · intro hu
    subst hu
    simp

/-- Shifted-nucleation Foundation CLR drift `K̇ = η (R₀(K + k_obs) c - 2 K / r)`. -/
def shiftedClrDrift (η r k_obs c K : ℝ) : ℝ :=
  η * (Foundation.Bessel.R0 (K + k_obs) * c - 2 * K / r)

/-- Shifted-nucleation CLR cost slope `2 K / (r R₀(K + k_obs))`. -/
def shiftedClrSlope (r k_obs K : ℝ) : ℝ :=
  2 * K / (r * Foundation.Bessel.R0 (K + k_obs))

/-- Unified Two-Family Closed-Loop `Wave ↔ Crystal` Autonomous Free-Capital Ascent:
On any post-cooling, post-ramp zero-external-work interval `[T_auto, T_end]` where crystal edge bonds
`K_e > 0` (`r_e > 0`) and optical-lattice wave-site bonds `K_w > 0` (`r_w > 0, g_sw ≥ 0`) co-evolve
with geometric dissipation `D_geom t ≥ 0` across `(x, y, λ, b̃, k_w, u_w)`, unified Free Coherence
Capital `F_wc` is nondecreasing (`MonotoneOn F_wc (Set.Icc T_auto T_end)`). -/
theorem closed_loop_two_family_wave_crystal_autonomous_ascent {E W : ℕ}
    (r_e r_w η_e η_w g_sw k_obs T_auto T_end : ℝ)
    (hre : 0 < r_e) (hrw : 0 < r_w) (hηe : 0 ≤ η_e) (hηw : 0 ≤ η_w)
    (hgsw : 0 ≤ g_sw) (hk_obs : 0 ≤ k_obs)
    (F_wc D_geom : ℝ → ℝ)
    (c_e K_e : ℝ → Fin E → ℝ)
    (c_w K_w : ℝ → Fin W → ℝ)
    (hD_geom : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_geom t)
    (hKe_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_e t e)
    (hKw_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ i, 0 < K_w t i)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_wc
      (D_geom t +
        (∑ e : Fin E,
          (c_e t e - shiftedClrSlope r_e k_obs (K_e t e)) *
            shiftedClrDrift η_e r_e k_obs (c_e t e) (K_e t e)) +
        g_sw * (∑ i : Fin W,
          (c_w t i - shiftedClrSlope r_w k_obs (K_w t i)) *
            shiftedClrDrift η_w r_w k_obs (c_w t i) (K_w t i))) t) :
    MonotoneOn F_wc (Set.Icc T_auto T_end) := by
  have hcont : ContinuousOn F_wc (Set.Icc T_auto T_end) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc T_auto T_end), 0 ≤ deriv F_wc t := by
    intro t ht
    have hmem : t ∈ Set.Icc T_auto T_end := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 := hD_geom t hmem
    have h_edge : 0 ≤ ∑ e : Fin E,
        (c_e t e - shiftedClrSlope r_e k_obs (K_e t e)) *
          shiftedClrDrift η_e r_e k_obs (c_e t e) (K_e t e) := by
      refine Finset.sum_nonneg fun e _ => ?_
      have hKt : 0 < K_e t e + k_obs := by linarith [hKe_pos t hmem e]
      have hR : 0 < Foundation.Bessel.R0 (K_e t e + k_obs) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hKt
      unfold shiftedClrDrift shiftedClrSlope
      have hrew : (c_e t e - 2 * K_e t e / (r_e * Foundation.Bessel.R0 (K_e t e + k_obs))) *
          (η_e * (Foundation.Bessel.R0 (K_e t e + k_obs) * c_e t e - 2 * K_e t e / r_e)) =
          η_e * Foundation.Bessel.R0 (K_e t e + k_obs) *
            (c_e t e - 2 * K_e t e / (r_e * Foundation.Bessel.R0 (K_e t e + k_obs))) ^ 2 := by
        field_simp [hre.ne', hR.ne']
      rw [hrew]
      positivity
    have h_wave : 0 ≤ ∑ i : Fin W,
        (c_w t i - shiftedClrSlope r_w k_obs (K_w t i)) *
          shiftedClrDrift η_w r_w k_obs (c_w t i) (K_w t i) := by
      refine Finset.sum_nonneg fun i _ => ?_
      have hKt : 0 < K_w t i + k_obs := by linarith [hKw_pos t hmem i]
      have hR : 0 < Foundation.Bessel.R0 (K_w t i + k_obs) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hKt
      unfold shiftedClrDrift shiftedClrSlope
      have hrew : (c_w t i - 2 * K_w t i / (r_w * Foundation.Bessel.R0 (K_w t i + k_obs))) *
          (η_w * (Foundation.Bessel.R0 (K_w t i + k_obs) * c_w t i - 2 * K_w t i / r_w)) =
          η_w * Foundation.Bessel.R0 (K_w t i + k_obs) *
            (c_w t i - 2 * K_w t i / (r_w * Foundation.Bessel.R0 (K_w t i + k_obs))) ^ 2 := by
        field_simp [hrw.ne', hR.ne']
      rw [hrew]
      positivity
    nlinarith [mul_nonneg hgsw h_wave]
  exact monotoneOn_of_deriv_nonneg (convex_Icc T_auto T_end) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

/-! ## Section 2: Logarithmic Scale Isomorphism, Prime-Power Single-Cavity Law & `χ^(2)` Sum-Frequency -/

/-- Exact Logarithmic Multiplicative-to-Additive Scale Ruler Isomorphism. -/
theorem log_ruler_multiplicative_to_additive_bridge
    (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (k : ℕ) :
    Real.log (a * b) = Real.log a + Real.log b ∧
    Real.log (a ^ k) = (k : ℝ) * Real.log a := by
  exact ⟨Real.log_mul ha.ne' hb.ne', Real.log_pow a k⟩

/-- Single Logarithmic Cavity Prime-Power Resonance Law:
Unlike a linear spatial tube of length `p` (which resonates at all multiples `m * p`), a logarithmic
cavity of pitch `log p` (`p` prime) hits peak harmonic resonance `cos(2 π log n / log p) = 1` on
`n ≥ 2` if and only if `n` is a pure prime power `n = p ^ k` (`k ≥ 1`). Consequently, catching mixed
composites `p * q` (`p ≠ q`) in logarithmic space requires sum-frequency / multi-bounce wave mixing! -/
theorem log_cavity_prime_power_resonance_iff
    (p n : ℕ) (hp : Nat.Prime p) (hn : 2 ≤ n) :
    Real.cos (2 * Real.pi * (Real.log (n : ℝ) / Real.log (p : ℝ))) = 1 ↔
      ∃ k : ℕ, 1 ≤ k ∧ n = p ^ k := by
  have hp_gt1 : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hp.one_lt
  have hn_gt1 : (1 : ℝ) < (n : ℝ) := by
    have : 1 < n := by omega
    exact_mod_cast this
  have hlog_p : 0 < Real.log (p : ℝ) := Real.log_pos hp_gt1
  have hlog_n : 0 < Real.log (n : ℝ) := Real.log_pos hn_gt1
  have hpi : 2 * Real.pi ≠ 0 := by positivity
  rw [Real.cos_eq_one_iff]
  constructor
  · rintro ⟨m, hm⟩
    have hm_eq : (m : ℝ) * Real.log (p : ℝ) = Real.log (n : ℝ) := by
      have hdiv : (m : ℝ) = Real.log (n : ℝ) / Real.log (p : ℝ) := by
        apply mul_right_cancel₀ hpi
        linarith
      exact (eq_div_iff hlog_p.ne').mp hdiv
    have hm_pos_r : (0 : ℝ) < (m : ℝ) := by
      by_contra hle
      have hle' : (m : ℝ) ≤ 0 := le_of_not_gt hle
      have : (m : ℝ) * Real.log (p : ℝ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hle' hlog_p.le
      linarith
    have hm_pos : 0 < m := by exact_mod_cast hm_pos_r
    lift m to ℕ using hm_pos.le
    have hk1 : 1 ≤ m := by exact_mod_cast hm_pos
    refine ⟨m, hk1, ?_⟩
    have hlog_pow : Real.log ((p : ℝ) ^ m) = Real.log (n : ℝ) := by
      rw [Real.log_pow]
      exact hm_eq
    have hp_pos : (0 : ℝ) < (p : ℝ) := by linarith
    have hpow_pos : (0 : ℝ) < (p : ℝ) ^ m := pow_pos hp_pos m
    have hn_pos : (0 : ℝ) < (n : ℝ) := by linarith
    have heq_r : (p : ℝ) ^ m = (n : ℝ) :=
      Real.log_injOn_pos (Set.mem_Ioi.mpr hpow_pos) (Set.mem_Ioi.mpr hn_pos) hlog_pow
    exact_mod_cast heq_r.symm
  · rintro ⟨k, _, rfl⟩
    refine ⟨(k : ℤ), ?_⟩
    rw [Nat.cast_pow, Real.log_pow]
    field_simp [hlog_p.ne']
    push_cast
    ring

/-- Exact `χ^(2)` Logarithmic Sum-Frequency Prime Silence Equivalence:
An integer `n` is prime if and only if `n ≥ 2` and no two integers `a, b ≥ 2` produce a second-harmonic
logarithmic sum-frequency echo `log a + log b = log n`! -/
theorem log_chi2_sum_frequency_prime_silence_iff (n : ℕ) :
    Nat.Prime n ↔
      (2 ≤ n ∧ ∀ a b : ℕ, 2 ≤ a → 2 ≤ b → Real.log (a : ℝ) + Real.log (b : ℝ) ≠ Real.log (n : ℝ)) := by
  constructor
  · intro hp
    refine ⟨hp.two_le, ?_⟩
    intro a b ha hb hsum
    have ha_pos : (0 : ℝ) < (a : ℝ) := by positivity
    have hb_pos : (0 : ℝ) < (b : ℝ) := by positivity
    have hn_pos : (0 : ℝ) < (n : ℝ) := by
      have : 0 < n := lt_of_lt_of_le (by decide) hp.two_le
      exact_mod_cast this
    rw [← Real.log_mul ha_pos.ne' hb_pos.ne'] at hsum
    have hab_pos : (0 : ℝ) < (a : ℝ) * (b : ℝ) := mul_pos ha_pos hb_pos
    have hmul_r : (a : ℝ) * (b : ℝ) = (n : ℝ) :=
      Real.log_injOn_pos (Set.mem_Ioi.mpr hab_pos) (Set.mem_Ioi.mpr hn_pos) hsum
    have hmul : a * b = n := by exact_mod_cast hmul_r
    rcases hp.eq_one_or_self_of_dvd a ⟨b, hmul.symm⟩ with rfl | rfl
    · omega
    · have : b = 1 := by nlinarith
      omega
  · rintro ⟨hn2, hsil⟩
    rw [Nat.prime_def_lt]
    refine ⟨hn2, fun a ha_lt ha_dvd => ?_⟩
    by_cases ha0 : a = 0
    · subst ha0
      simp at ha_dvd
      omega
    · by_cases ha1 : a = 1
      · exact ha1
      · have ha2 : 2 ≤ a := by omega
        rcases ha_dvd with ⟨b, rfl⟩
        have hb2 : 2 ≤ b := by
          by_contra hlt
          have hb_cases : b = 0 ∨ b = 1 := by omega
          rcases hb_cases with rfl | rfl
          · omega
          · simp at ha_lt
        have ha_pos : (0 : ℝ) < (a : ℝ) := by positivity
        have hb_pos : (0 : ℝ) < (b : ℝ) := by positivity
        have hlog : Real.log (a : ℝ) + Real.log (b : ℝ) = Real.log ((a * b : ℕ) : ℝ) := by
          rw [Nat.cast_mul]
          exact (Real.log_mul ha_pos.ne' hb_pos.ne').symm
        exact (hsil a b ha2 hb2 hlog).elim

/-! ## Section 3: Order-Free `σ = 2` Contraction, Multi-Bounce Euler Echo & `D_max`-Smoothness Horizon -/

/-- Order-Free `σ = 2` Dirichlet Cavity Contraction Law:
(1) Any unordered resonator sum is strictly invariant under arbitrary permutations `σ_perm : Equiv.Perm (Fin K)`.
(2) On integers `2 .. K + 1`, `∑_{k=0}^{K-1} 1 / (k + 2)² ≤ 1 - 1 / (K + 1) < 1`, so any weighted
    logarithmic Dirichlet wave with `|w_k| ≤ 1` satisfies `|∑ w_k / (k + 2)²| < 1` unconditionally. -/
theorem dirichlet_sigma2_order_free_contraction (K : ℕ) :
    (∀ (f : Fin K → ℝ) (σ_perm : Equiv.Perm (Fin K)),
      (∑ i : Fin K, f (σ_perm i)) = ∑ i : Fin K, f i) ∧
    ((∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) ≤ 1 - 1 / ((K : ℝ) + 1)) ∧
    ((∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) < 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro f σ_perm
    exact Equiv.sum_comp σ_perm f
  · induction K with
    | zero =>
        simp
    | succ m ih =>
        rw [Finset.sum_range_succ]
        have hm1 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
        have hm2 : (0 : ℝ) < (m : ℝ) + 2 := by positivity
        have hstep : (1 : ℝ) / ((m : ℝ) + 2) ^ 2 ≤ 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) := by
          have hsub : 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) =
              1 / (((m : ℝ) + 1) * ((m : ℝ) + 2)) := by
            field_simp [hm1.ne', hm2.ne']
            ring
          rw [hsub]
          apply one_div_le_one_div_of_le (mul_pos hm1 hm2)
          nlinarith
        push_cast
        have hgoal : (1 : ℝ) - 1 / ((m : ℝ) + 1 + 1) = (1 - 1 / ((m : ℝ) + 1)) +
            (1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2)) := by
          have heq2 : (m : ℝ) + 1 + 1 = (m : ℝ) + 2 := by ring
          rw [heq2]
          ring
        linarith
  · have hle : (∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) ≤ 1 - 1 / ((K : ℝ) + 1) := by
      -- reuse induction result via second conjunct logic
      induction K with
      | zero => simp
      | succ m ih =>
          rw [Finset.sum_range_succ]
          have hm1 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
          have hm2 : (0 : ℝ) < (m : ℝ) + 2 := by positivity
          have hstep : (1 : ℝ) / ((m : ℝ) + 2) ^ 2 ≤ 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) := by
            have hsub : 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) =
                1 / (((m : ℝ) + 1) * ((m : ℝ) + 2)) := by
              field_simp [hm1.ne', hm2.ne']
              ring
            rw [hsub]
            apply one_div_le_one_div_of_le (mul_pos hm1 hm2)
            nlinarith
          push_cast
          have heq2 : (m : ℝ) + 1 + 1 = (m : ℝ) + 2 := by ring
          rw [heq2]
          linarith
    have hpos : (0 : ℝ) < 1 / ((K : ℝ) + 1) := one_div_pos.mpr (by positivity)
    linarith

/-- Complex Fabry–Pérot Multi-Bounce Composite Echo & Two-Prime Euler-Product Cross-Term Identity:
For contractive complex wave amplitudes `‖z‖ < 1`, `1 - z ≠ 0`, the multi-bounce composite echo
`z² / (1 - z)` equals `(1 - z)⁻¹ - 1 - z`, and multiplying two Euler factors `(1 - z_p)⁻¹ (1 - z_q)⁻¹`
explicitly synthesizes both prime-power self-bounces and the cross-prime semiprime sum-frequency wave! -/
theorem multi_bounce_neumann_and_two_prime_euler_echo
    (z z_p z_q : ℂ) (hz : ‖z‖ < 1) (hzp : ‖z_p‖ < 1) (hzq : ‖z_q‖ < 1) :
    1 - z ≠ 0 ∧
    z ^ 2 / (1 - z) = (1 - z)⁻¹ - 1 - z ∧
    (1 - z_p)⁻¹ * (1 - z_q)⁻¹ - 1 - z_p - z_q =
      z_p ^ 2 / (1 - z_p) + z_q ^ 2 / (1 - z_q) + z_p * z_q / ((1 - z_p) * (1 - z_q)) := by
  have h1z : 1 - z ≠ 0 := by
    intro h0
    have heq : z = 1 := (sub_eq_zero.mp h0).symm
    rw [heq, norm_one] at hz
    exact lt_irrefl 1 hz
  have h1zp : 1 - z_p ≠ 0 := by
    intro h0
    have heq : z_p = 1 := (sub_eq_zero.mp h0).symm
    rw [heq, norm_one] at hzp
    exact lt_irrefl 1 hzp
  have h1zq : 1 - z_q ≠ 0 := by
    intro h0
    have heq : z_q = 1 := (sub_eq_zero.mp h0).symm
    rw [heq, norm_one] at hzq
    exact lt_irrefl 1 hzq
  refine ⟨h1z, ?_, ?_⟩
  · field_simp [h1z]
    ring
  · field_simp [h1zp, h1zq]
    ring

/-- Helper lemma: the sum of logarithms of positive natural numbers equals the logarithm of their product. -/
lemma sum_log_eq_log_prod (M : List ℕ) (hM_pos : ∀ p ∈ M, 0 < p) :
    (M.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log ((M.prod : ℕ) : ℝ) := by
  induction M with
  | nil =>
      simp
  | cons a tl ih =>
      have ha_pos : 0 < a := hM_pos a (by simp)
      have htl_pos : ∀ p ∈ tl, 0 < p := fun p hp => hM_pos p (by simp [hp])
      have htl_prod_pos : 0 < tl.prod := List.prod_pos htl_pos
      simp only [List.map_cons, List.sum_cons, List.prod_cons]
      rw [ih htl_pos]
      have ha_r : (0 : ℝ) < (a : ℝ) := by exact_mod_cast ha_pos
      have htl_r : (0 : ℝ) < ((tl.prod : ℕ) : ℝ) := by exact_mod_cast htl_prod_pos
      rw [Nat.cast_mul]
      exact (Real.log_mul ha_r.ne' htl_r.ne').symm

/-- Helper lemma: exponentiating the sum of logarithms of a positive natural list recovers the cast product. -/
lemma prod_eq_of_sum_log_eq (L : List ℕ) (n : ℕ)
    (hL_pos : ∀ p ∈ L, 0 < p) (hn_pos : 0 < n)
    (hsum : (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) :
    L.prod = n := by
  have hprod_pos : 0 < L.prod := List.prod_pos hL_pos
  rw [sum_log_eq_log_prod L hL_pos] at hsum
  have h1 : (0 : ℝ) < ((L.prod : ℕ) : ℝ) := by exact_mod_cast hprod_pos
  have h2 : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have heq_r : ((L.prod : ℕ) : ℝ) = (n : ℝ) :=
    Real.log_injOn_pos (Set.mem_Ioi.mpr h1) (Set.mem_Ioi.mpr h2) hsum
  exact_mod_cast heq_r

/-- Exact `D_max`-Smoothness Horizon Theorem for Multi-Bounce Logarithmic Dirichlet Cavities:
For any prime basis cutoff `D_max : ℕ` and integer `n ≥ 2`, `log n` is generated by a multi-bounce
(`length ≥ 2`) logarithmic sum of primes `p ≤ D_max` if and only if `n` is composite AND every prime
factor of `n` satisfies `p ≤ D_max` (`D_max`-smoothness). -/
theorem dmax_smooth_multi_bounce_horizon_iff (D_max n : ℕ) (hn2 : 2 ≤ n) :
    (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D_max) ∧
      (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) ↔
    (¬ Nat.Prime n ∧ ∀ p : ℕ, Nat.Prime p → p ∣ n → p ≤ D_max) := by
  have hn_pos : 0 < n := by omega
  constructor
  · rintro ⟨L, hlen, hL_pr, hsum⟩
    have hL_pos : ∀ p ∈ L, 0 < p := fun p hp => (hL_pr p hp).1.pos
    have hprod : L.prod = n := prod_eq_of_sum_log_eq L n hL_pos hn_pos hsum
    refine ⟨?_, ?_⟩
    · intro hprime
      rcases L with _ | ⟨a, _ | ⟨b, tl⟩⟩
      · simp at hlen
      · simp at hlen
      · simp only [List.prod_cons] at hprod
        have ha_pr : Nat.Prime a := (hL_pr a (by simp)).1
        have hb_pr : Nat.Prime b := (hL_pr b (by simp)).1
        have htl_pos : 0 < tl.prod := List.prod_pos (fun q hq => hL_pos q (by simp [hq]))
        have ha_dvd : a ∣ n := ⟨b * tl.prod, hprod.symm⟩
        rcases hprime.eq_one_or_self_of_dvd a ha_dvd with rfl | rfl
        · exact ha_pr.ne_one rfl
        · have hb_gt1 : 1 < b * tl.prod := by
            have hb2 := hb_pr.two_le
            nlinarith
          nlinarith [ha_pr.pos]
    · intro p hp hdvd
      rw [← hprod] at hdvd
      rcases hp.prime.dvd_prod_iff.mp hdvd with ⟨q, hq_mem, hp_dvd_q⟩
      have hq_pr : Nat.Prime q := (hL_pr q hq_mem).1
      have hq_le : q ≤ D_max := (hL_pr q hq_mem).2
      rcases hq_pr.eq_one_or_self_of_dvd p hp_dvd_q with rfl | h_eq
      · exact (hp.ne_one rfl).elim
      · omega
  · rintro ⟨hnot_pr, hsmooth⟩
    refine ⟨n.primeFactorsList, ?_, ?_, ?_⟩
    · have hne_nil : n.primeFactorsList ≠ [] := by
        intro hnil
        have : n = 0 ∨ n = 1 := (Nat.primeFactorsList_eq_nil n).mp hnil
        omega
      rcases hlist : n.primeFactorsList with _ | ⟨a, _ | ⟨b, tl⟩⟩
      · exact (hne_nil hlist).elim
      · have hprod := Nat.prod_primeFactorsList (by omega : n ≠ 0)
        rw [hlist] at hprod
        simp at hprod
        have ha_mem : a ∈ n.primeFactorsList := by simp [hlist]
        have ha_pr : Nat.Prime a := Nat.prime_of_mem_primeFactorsList ha_mem
        rw [hprod] at ha_pr
        exact (hnot_pr ha_pr).elim
      · simp
    · intro p hp_mem
      have hp_pr : Nat.Prime p := Nat.prime_of_mem_primeFactorsList hp_mem
      have hp_dvd : p ∣ n := Nat.dvd_of_mem_primeFactorsList hp_mem
      exact ⟨hp_pr, hsmooth p hp_pr hp_dvd⟩
    · have hprod : n.primeFactorsList.prod = n := Nat.prod_primeFactorsList (by omega)
      have hpos_list : ∀ p ∈ n.primeFactorsList, 0 < p :=
        fun p hp => (Nat.prime_of_mem_primeFactorsList hp).pos
      -- Show sum of logs of primeFactorsList equals log(prod) = log n
      have hlog_eq : ∀ M : List ℕ, (∀ p ∈ M, 0 < p) →
          (M.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log ((M.prod : ℕ) : ℝ) := by
        intro M
        induction M with
        | nil => intro _; simp
        | cons q tl ih =>
            intro hM
            have hq : 0 < q := hM q (by simp)
            have htl : ∀ p ∈ tl, 0 < p := fun p hp => hM p (by simp [hp])
            have htl_prod : 0 < tl.prod := List.prod_pos htl
            simp only [List.map_cons, List.sum_cons, List.prod_cons]
            rw [ih htl]
            have hqr : (0 : ℝ) < (q : ℝ) := by exact_mod_cast hq
            have htlr : (0 : ℝ) < ((tl.prod : ℕ) : ℝ) := by exact_mod_cast htl_prod
            rw [Nat.cast_mul]
            exact (Real.log_mul hqr.ne' htlr.ne').symm
      rw [hlog_eq n.primeFactorsList hpos_list, hprod]

/-- Concrete Machine-Checked `D_max = 53` Smoothness Horizon Witnesses:
(1) Unseen 4-digit hard semiprime `2491 = 47 * 53` lies strictly inside the `D_max = 53` logarithmic
    sum-frequency horizon (`Real.log 47 + Real.log 53 = Real.log 2491`, `¬ Nat.Prime 2491`).
(2) Non-smooth composite `118 = 2 * 59` is composite (`¬ Nat.Prime 118`), yet NO multi-bounce sum of
    primes `p ≤ 53` can ever equal `Real.log 118` because `59 ∣ 118` and `59 > 53`. -/
theorem dmax_53_horizon_witnesses :
    (¬ Nat.Prime 2491 ∧ Nat.Prime 47 ∧ Nat.Prime 53 ∧
      Real.log (47 : ℝ) + Real.log (53 : ℝ) = Real.log (2491 : ℝ)) ∧
    (¬ Nat.Prime 118 ∧
      ¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 53) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (118 : ℝ)) := by
  have hnp2491 : ¬ Nat.Prime 2491 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 47 ⟨53, by norm_num⟩ with h | h <;> omega
  have hnp118 : ¬ Nat.Prime 118 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 2 ⟨59, by norm_num⟩ with h | h <;> omega
  refine ⟨⟨hnp2491, by decide, by decide, ?_⟩, ⟨hnp118, ?_⟩⟩
  · have h47 : (47 : ℝ) ≠ 0 := by norm_num
    have h53 : (53 : ℝ) ≠ 0 := by norm_num
    rw [← Real.log_mul h47 h53]
    norm_num
  · intro hex
    have hsmooth := ((dmax_smooth_multi_bounce_horizon_iff 53 118 (by decide)).mp hex).2
    have h59 : 59 ≤ 53 := hsmooth 59 (by decide) (by decide)
    omega

/-- Exact Combinatorial Conservative Rank-1 Null Holm Sign-Test Bounds (`n = 24`, no ties) for R-J7. -/
theorem sign_test_holm_rank1_bounds_rj7 :
    (6 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 200 < 2 ^ 24) ∧
    (6 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (3 * (Nat.choose 24 18 + Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) := by
  decide

end
end Platonic.WaveCrystalLogSieve
