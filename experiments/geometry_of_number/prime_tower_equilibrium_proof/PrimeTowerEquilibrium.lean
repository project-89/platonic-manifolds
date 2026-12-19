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
# R-X13 Formal Proof Packet — The Degree-Scaled Autonomous Equilibrium Law & Coupled Adelic First Law

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` and
`Foundation.Rung0_Substrate.SettledLattice` (`18f6765b3`) and proves exact conditional
analytical laws governing Experiment R-X13:

1. **Exact CLR Equilibrium Surplus & Self-Reinforcing InfoNCE–CLR Lie Cauterization:**
   - `clr_fixed_point_exists_unique`: For `r > 4`, there is a unique positive CLR resting
     bond `k* > 0` at full alignment (`clrCostSlope r k* = 1`).
   - `clr_edge_capital_global_max_at_rest`: For `r > 4` and `clrCostSlope r k* = 1`, every
     `k > 0` and `c ≤ 1` satisfies `k * c - clrCost r k ≤ k* - clrCost r k*`.
   - `clr_edge_capital_strict_antitone_below_threshold`: For `r > 0`, `c ≤ 4/r`, and
     `0 < k₁ < k₂`, `k₂ * c - clrCost r k₂ < k₁ * c - clrCost r k₁`.
   - `clr_resting_surplus_closed_form_bound`: Exact closed-form zero-integral upper bound
     `(k * c - clrCost r k) - (ε * c_lie - clrCost r ε) ≤ (1 - 4/r) * k* + ε * (4/r + 1)`
     for any `0 < ε ≤ k*`, `|c_lie| ≤ 1`, `k > 0`, `c ≤ 1`.
   - `faithful_lie_cauterization_from_separation`: Whenever a faithful crystal aligns true
     edges (`R a *ᵥ Q s = Q d_true`) and separates distinct sites (`dot (Q i) (Q j) ≤ c_sep < 4/r`),
     every planted lie (`d_lie ≠ d_true`) has strictly negative CLR drift (`clrDrift η r c_e K_e < 0`).

2. **Exact N-Invariant Degree-Scaled Global Quotient-Dominance Theorem:**
   - `degree_scaled_global_quotient_dominance`: Directly on `Foundation.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital`,
     for any `m`-to-`1` collapsed quotient shadow (`m ≥ 2`) on a graph with `N` vertices,
     average degree `d_bar = 2 * E / N`, lie fraction `ρ_lie = |E_lie| / E`, and CLR resting
     surplus bound `s_bound = (1 - 4/r) * k* + ε * (4/r + 1)`, whenever
     `γ_d > (β * ρ_lie * s_bound / (2 * Δ_log)) * d_bar` (note `N` cancels identically!),
     the faithful crystal strictly dominates EVERY `m`-to-`1` collapsed quotient shadow in
     full `faithfulGaugeCapital` even if all lies align inside the quotient cosets.
   - `autonomous_degree_scaled_compact_ascent_on_interval`: At constant autonomous degree-scaled
     repulsion `γ_d = α * d_bar * k* > 0`, zero external work is injected (`Ẇ ≡ 0`), all
     living bonds remain strictly positive (`K_e(t) > 0`), and `faithfulGaugeCapital` is
     nondecreasing (`MonotoneOn`) across the ENTIRE interval `[0, T]` (no cooling window).

3. **Sharp Minimax Primorial Geometry (`Z_30 ⊂ SO(8)`) & Constructive `Z_42 ⊂ SO(10)` Witness:**
   - `primorial30_minimax_cosine_29_div_59`: Explicit 7D minimax-weighted `Z_30 = Z_2 × Z_3 × Z_5`
     embedding in `S^7 ⊂ ℝ^8` (`w2² = 15/59, w3² = 20/59, w5² = 24/59`) achieves unit norms,
     exact `SO(8)` transport, and `dot (Q30m x) (Q30m y) ≤ 29/59 < 4/5` for all distinct `x ≠ y`.
   - `z42_so10_orth_and_det_one`, `z42_multipliers_commute_and_clash`, and
     `z42_unit_and_exact_transport`: Explicit constructive faithful `SO(10)` witness for
     `Z_42 = Z_2 × Z_3 × Z_7` (`1D + 2D + 6D` Fourier simplex + `1D` parity witness `e_10`)
     proving orthogonality, `det = +1`, commuting `M_5, M_11`, non-Abelian affine twist clashes
     with `S`, and exact unit-sphere transport.

4. **Exact Coupled Adelic First Law (`Aff+(ℝ) × SO(D)` with Shared Living Bonds `K_sh`):**
   - `adelic_coupled_first_law_pointwise` & `adelic_coupled_interval_pos_and_post_cool_ascent`:
     Exact coupled first law for `F_adelic = F_ar(x, y, λ, b̃, K_sh, K_ar; σ(t)) + F_fi(Q, R, K_sh, K_fi; γ_d_eq)`
     with autonomous constant `γ_d_eq` (`Ẇ_fi ≡ 0`), smooth conformal cooling `σ(t)` (`Ẇ_σ`),
     and shared living bonds `K̇_sh = η_K(t) [R₀(K_sh) · ((c_ar + c_fi)/2) - 2 K_sh / r]`:
     exact derivative `dF_adelic/dt = D_ar + D_fi + 2 ∑_{sh} η_K R₀(K_sh)(c_sh - Φ'_r(K_sh))² + Ẇ_σ ≥ Ẇ_σ`,
     automatic `[0, T]` positivity `K_sh, K_ar, K_fi > 0`, and strictly nondecreasing (`MonotoneOn`)
     zero-work autonomous ascent on `[T_cool, T]`.
-/

namespace Platonic.PrimeTowerEquilibrium

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: CLR Equilibrium Surplus & Self-Reinforcing Lie Cauterization -/

/-- **THEOREM 1 — EXISTENCE AND UNIQUENESS OF THE ALIGNED CLR RESTING BOND `k* > 0`.**
For any coordination parameter `r > 4`, there is a unique `k* > 0` satisfying `clrCostSlope r k* = 1`. -/
theorem clr_fixed_point_exists_unique {r : ℝ} (hr4 : 4 < r) :
    ∃! k_star : ℝ, 0 < k_star ∧ clrCostSlope r k_star = 1 := by
  have hr : 0 < r := by linarith
  have hc : 4 / r < (1 : ℝ) := (div_lt_one hr).mpr hr4
  have h1 : (0 : ℝ) < 1 := by norm_num
  obtain ⟨k_star, ⟨hk, hrest⟩, huniq⟩ := (clr_resting_existsUnique_iff (η := 1) (c := 1) h1 hr).mpr hc
  refine ⟨k_star, ⟨hk, (clrDrift_eq_zero_iff (by norm_num) hr.ne' hk).mp hrest⟩, ?_⟩
  intro k ⟨hk', hslope⟩
  exact huniq k ⟨hk', (clrDrift_eq_zero_iff (by norm_num) hr.ne' hk').mpr hslope⟩

/-- **THEOREM 2 — GLOBAL MAXIMALITY OF EDGE FREE CAPITAL AT THE ALIGNED CLR RESTING BOND.**
For `r > 4` and `k* > 0` with `clrCostSlope r k* = 1`, every positive coupling `k > 0` and
alignment `c ≤ 1` satisfies `k * c - clrCost r k ≤ k* - clrCost r k*`. -/
theorem clr_edge_capital_global_max_at_rest {r k_star k c : ℝ}
    (hr : 0 < r) (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hk : 0 < k) (hc : c ≤ 1) :
    k * c - clrCost r k ≤ k_star - clrCost r k_star := by
  have h1 : k * c - clrCost r k ≤ k - clrCost r k := by
    have : k * c ≤ k * 1 := mul_le_mul_of_nonneg_left hc hk.le
    linarith
  have h2 : k - clrCost r k ≤ k_star - clrCost r k_star := by
    rcases lt_trichotomy k k_star with hlt | heq | hgt
    · -- k < k_star: by MVT on [k, k_star], slope of (s ↦ s - clrCost r s) is 1 - clrCostSlope r s > 0
      have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k k_star) := by
        intro s hs
        have hs_pos : 0 < s := lt_of_lt_of_le hk hs.1
        exact ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s hs_pos)).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo k k_star,
          HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
        (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk hs.1))
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
        (fun s => 1 - clrCostSlope r s) hlt hcont hdiff
      have hξ_pos : 0 < ξ := lt_trans hk hξ.1
      have hmono : clrCostSlope r ξ < clrCostSlope r k_star :=
        clrCostSlope_strictMonoOn hr hξ_pos hk_star hξ.2
      have hpos : 0 < 1 - clrCostSlope r ξ := by linarith
      have hdiv_pos : 0 < ((k_star - clrCost r k_star) - (k - clrCost r k)) / (k_star - k) := by
        rw [← hslope]; exact hpos
      have hnum : 0 < (k_star - clrCost r k_star) - (k - clrCost r k) :=
        (div_pos_iff_of_pos_right (sub_pos.mpr hlt)).mp hdiv_pos
      linarith
    · rw [heq]
    · -- k_star < k: on (k_star, k), 1 - clrCostSlope r s < 0
      have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k_star k) := by
        intro s hs
        have hs_pos : 0 < s := lt_of_lt_of_le hk_star hs.1
        exact ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s hs_pos)).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo k_star k,
          HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
        (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk_star hs.1))
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
        (fun s => 1 - clrCostSlope r s) hgt hcont hdiff
      have hξ_pos : 0 < ξ := lt_trans hk_star hξ.1
      have hmono : clrCostSlope r k_star < clrCostSlope r ξ :=
        clrCostSlope_strictMonoOn hr hk_star hξ_pos hξ.1
      have hneg : 1 - clrCostSlope r ξ < 0 := by linarith
      have hdiv_neg : ((k - clrCost r k) - (k_star - clrCost r k_star)) / (k - k_star) < 0 := by
        rw [← hslope]; exact hneg
      have hnum : (k - clrCost r k) - (k_star - clrCost r k_star) < 0 :=
        ((div_neg_iff.mp hdiv_neg).resolve_left (fun h => by linarith [h.2])).1
      linarith
  linarith

/-- **THEOREM 3 — STRICT ANTITONICITY OF EDGE FREE CAPITAL BELOW THE `4/r` DEATH LINE.**
Whenever `c ≤ 4/r`, increasing `k` strictly decreases `k * c - clrCost r k`. -/
theorem clr_edge_capital_strict_antitone_below_threshold {r c k₁ k₂ : ℝ}
    (hr : 0 < r) (hc : c ≤ 4 / r) (hk₁ : 0 < k₁) (hlt : k₁ < k₂) :
    k₂ * c - clrCost r k₂ < k₁ * c - clrCost r k₁ := by
  have hcont : ContinuousOn (fun s => s * c - clrCost r s) (Set.Icc k₁ k₂) := by
    intro s hs
    have hs_pos : 0 < s := lt_of_lt_of_le hk₁ hs.1
    exact (((hasDerivAt_id s).mul_const c).sub (clrCost_hasDerivAt r s hs_pos)).continuousAt.continuousWithinAt
  have hdiff : ∀ s ∈ Set.Ioo k₁ k₂,
      HasDerivAt (fun x => x * c - clrCost r x) (1 * c - clrCostSlope r s) s := fun s hs =>
    ((hasDerivAt_id s).mul_const c).sub (clrCost_hasDerivAt r s (lt_trans hk₁ hs.1))
  obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s * c - clrCost r s)
    (fun s => 1 * c - clrCostSlope r s) hlt hcont hdiff
  have hξ_pos : 0 < ξ := lt_trans hk₁ hξ.1
  have hgt : 4 / r < clrCostSlope r ξ := four_div_lt_clrCostSlope hr hξ_pos
  have hneg : 1 * c - clrCostSlope r ξ < 0 := by linarith
  have hdiv_neg : ((k₂ * c - clrCost r k₂) - (k₁ * c - clrCost r k₁)) / (k₂ - k₁) < 0 := by
    rw [← hslope]; exact hneg
  have hnum : (k₂ * c - clrCost r k₂) - (k₁ * c - clrCost r k₁) < 0 :=
    ((div_neg_iff.mp hdiv_neg).resolve_left (fun h => by linarith [h.2])).1
  linarith

/-- **THEOREM 4 — CLOSED-FORM ZERO-INTEGRAL CLR RESTING SURPLUS BOUND.**
Relative to any starved lie bond `0 < ε ≤ k*` with `|c_lie| ≤ 1`, any aligned or misaligned bond
`(k, c)` (`k > 0, c ≤ 1`) can earn at most `(1 - 4/r) * k* + ε * (4/r + 1)` extra free capital. -/
theorem clr_resting_surplus_closed_form_bound {r k_star ε k c c_lie : ℝ}
    (hr : 0 < r) (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hε_pos : 0 < ε) (hε_le : ε ≤ k_star) (hk : 0 < k) (hc : c ≤ 1) (hcl : |c_lie| ≤ 1) :
    (k * c - clrCost r k) - (ε * c_lie - clrCost r ε) ≤
      (1 - 4 / r) * k_star + ε * (4 / r + 1) := by
  have hmax := clr_edge_capital_global_max_at_rest hr hk_star hrest hk hc
  have hcost_diff : (4 / r) * (k_star - ε) ≤ clrCost r k_star - clrCost r ε := by
    rcases eq_or_lt_of_le hε_le with rfl | hlt
    · simp
    · have hcont : ContinuousOn (clrCost r) (Set.Icc ε k_star) := fun s hs =>
        (clrCost_hasDerivAt r s (lt_of_lt_of_le hε_pos hs.1)).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo ε k_star, HasDerivAt (clrCost r) (clrCostSlope r s) s :=
        fun s hs => clrCost_hasDerivAt r s (lt_trans hε_pos hs.1)
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hlt hcont hdiff
      have hgt : 4 / r < clrCostSlope r ξ := four_div_lt_clrCostSlope hr (lt_trans hε_pos hξ.1)
      have hdiv : 4 / r < (clrCost r k_star - clrCost r ε) / (k_star - ε) := by
        rw [← hslope]; exact hgt
      have hmul := (lt_div_iff₀ (sub_pos.mpr hlt)).mp hdiv
      linarith
  have hcl_lo : -1 ≤ c_lie := (abs_le.mp hcl).1
  have hεc : -ε ≤ ε * c_lie := by nlinarith
  linarith

/-- **THEOREM 5 — SELF-REINFORCING InfoNCE–CLR LIE CAUTERIZATION FROM SITE SEPARATION.**
Whenever a faithful crystal transports true edges accurately (`R a *ᵥ Q s = Q d_true`) and
separates distinct sites (`∀ i ≠ j, dot (Q i) (Q j) ≤ c_sep < 4/r`), every planted lie edge
`(s, d_lie, a)` with `d_lie ≠ d_true` has alignment `≤ c_sep < 4/r` and strictly negative
Foundation CLR drift (`clrDrift η r c_e K_e < 0`) at every positive bond strength `K_e > 0`. -/
theorem faithful_lie_cauterization_from_separation {N D M_op E : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (r η c_sep : ℝ) (hr : 0 < r) (hη : 0 < η) (hsep_thr : c_sep < 4 / r)
    (hsep : ∀ i j : Fin N, i ≠ j → dot (Q i) (Q j) ≤ c_sep)
    (e : Fin E) (d_true : Fin N)
    (htrue : R (edges e).op *ᵥ Q (edges e).src = Q d_true)
    (hlie : (edges e).dst ≠ d_true)
    (K_e : ℝ) (hK : 0 < K_e) :
    edgeAlign edges Q R e ≤ c_sep ∧
    clrDrift η r (edgeAlign edges Q R e) K_e < 0 := by
  have halign : edgeAlign edges Q R e ≤ c_sep := by
    unfold edgeAlign
    rw [htrue]
    exact hsep (edges e).dst d_true hlie
  exact ⟨halign, clrDrift_neg_of_le_four_div hη hr (le_trans halign hsep_thr.le) hK⟩

/-! ## Section 2: N-Invariant Degree-Scaled Global Quotient-Dominance & Autonomous Ascent -/

private lemma edgeAlign_le_one_of_unit_ortho {N D M_op E : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (hunit : ∀ i, normSq (Q i) = 1) (hR : ∀ a, (R a)ᵀ * R a = 1) (e : Fin E) :
    |edgeAlign edges Q R e| ≤ 1 := by
  have hRq_unit : normSq (R (edges e).op *ᵥ Q (edges e).src) = 1 := by
    have h1 : dot (R (edges e).op *ᵥ Q (edges e).src) (R (edges e).op *ᵥ Q (edges e).src) =
        dot (Q (edges e).src) (((R (edges e).op)ᵀ * (R (edges e).op)) *ᵥ Q (edges e).src) := by
      simp only [dot, Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
      calc
        ∑ d : Fin D, (∑ l : Fin D, R (edges e).op d l * Q (edges e).src l) *
            (∑ m : Fin D, R (edges e).op d m * Q (edges e).src m)
          = ∑ d : Fin D, ∑ l : Fin D, ∑ m : Fin D,
              Q (edges e).src l * (R (edges e).op d l * R (edges e).op d m * Q (edges e).src m) := by
            refine Finset.sum_congr rfl fun d _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun m _ => by ring
        _ = ∑ l : Fin D, ∑ d : Fin D, ∑ m : Fin D,
              Q (edges e).src l * (R (edges e).op d l * R (edges e).op d m * Q (edges e).src m) :=
            Finset.sum_comm
        _ = ∑ l : Fin D, Q (edges e).src l *
              (∑ m : Fin D, (∑ d : Fin D, R (edges e).op d l * R (edges e).op d m) * Q (edges e).src m) := by
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun m _ => ?_
            rw [Finset.sum_mul, Finset.mul_sum]
    unfold normSq
    rw [h1, hR (edges e).op, Matrix.one_mulVec]
    exact hunit (edges e).src
  have hcs := dot_sq_le_normSq_mul_normSq (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)
  rw [hunit, hRq_unit, mul_one] at hcs
  unfold edgeAlign
  nlinarith [sq_abs (dot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)),
             abs_nonneg (dot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src))]

/-- **THEOREM 6 — EXACT N-INVARIANT DEGREE-SCALED GLOBAL QUOTIENT-DOMINANCE LAW.**
Consider a graph on `N > 0` sites with `E > 0` edges (average degree `d_bar = 2 E / N`), split into
true edges and a subset `E_lie ⊆ Fin E` of planted lies (fraction `ρ_lie = |E_lie| / E`), with
coordination `r > 4`, aligned CLR resting bond `k* > 0`, and starved faithful-lie residual `0 < ε ≤ k*`.
Let `s_bound = (1 - 4/r) * k* + ε * (4/r + 1)` and `Δ_log = log m - log (1 + (N - 1) exp(β(c_sep - 1))) > 0`.
Suppose `(Q_sep, R_sep, K_sep)` is a well-separated faithful crystal (true edges aligned at `k*`,
lie edges at `ε`, mean/nematic penalty no worse than the shadow) and `(Q_sh, R_sh, K_sh)` is ANY
`m`-to-`1` collapsed quotient shadow (`m ≥ 2`, arbitrary orthogonal `R_sh`, arbitrary positive `K_sh`).
Whenever
  `γ_d > (β * ρ_lie * s_bound / (2 * Δ_log)) * d_bar`
(note `N` cancels identically!), the faithful crystal strictly beats the collapsed quotient shadow
in full `Foundation.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital`. -/
theorem degree_scaled_global_quotient_dominance {N D M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op) (E_lie : Finset (Fin E))
    (hE_pos : 0 < E) (m : ℕ) (hm : 2 ≤ m)
    (r γ₁ γ₂ γ_d β k_star ε c_sep : ℝ)
    (hr4 : 4 < r) (hγd : 0 < γ_d) (hβ : 0 < β)
    (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hε_pos : 0 < ε) (hε_le : ε ≤ k_star)
    (Q_sep Q_sh : Fin N → Fin D → ℝ)
    (R_sep R_sh : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K_sep K_sh : Fin E → ℝ)
    (hunit_sep : ∀ i, normSq (Q_sep i) = 1)
    (hunit_sh : ∀ i, normSq (Q_sh i) = 1)
    (hR_sep : ∀ a, (R_sep a)ᵀ * R_sep a = 1)
    (hR_sh : ∀ a, (R_sh a)ᵀ * R_sh a = 1)
    (hK_sh_pos : ∀ e, 0 < K_sh e)
    (hsep : ∀ i j : Fin N, j ≠ i → dot (Q_sep i) (Q_sep j) ≤ c_sep)
    (hsh : ∀ i : Fin N, ∃ S : Finset (Fin N), m ≤ S.card ∧ ∀ j ∈ S, dot (Q_sh i) (Q_sh j) = 1)
    (htrue_sep : ∀ e : Fin E, e ∉ E_lie → edgeAlign edges Q_sep R_sep e = 1 ∧ K_sep e = k_star)
    (hlie_sep : ∀ e : Fin E, e ∈ E_lie → K_sep e = ε)
    (hbulk : (γ₁ / 2) * (∑ d : Fin D, (∑ i : Fin N, Q_sep i d) ^ 2) +
             (γ₂ / 4) * (∑ i : Fin N, ∑ j : Fin N, dot (Q_sep i) (Q_sep j) ^ 2) ≤
             (γ₁ / 2) * (∑ d : Fin D, (∑ i : Fin N, Q_sh i d) ^ 2) +
             (γ₂ / 4) * (∑ i : Fin N, ∑ j : Fin N, dot (Q_sh i) (Q_sh j) ^ 2))
    (hΔ_pos : 0 < Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c_sep - 1))))
    (hγ_thr :
      let d_bar : ℝ := 2 * (E : ℝ) / (N : ℝ)
      let ρ_lie : ℝ := (E_lie.card : ℝ) / (E : ℝ)
      let s_bound : ℝ := (1 - 4 / r) * k_star + ε * (4 / r + 1)
      let Δ_log : ℝ := Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c_sep - 1)))
      (β * ρ_lie * s_bound / (2 * Δ_log)) * d_bar < γ_d) :
    faithfulGaugeCapital edges r γ₁ γ₂ γ_d β Q_sh R_sh K_sh <
      faithfulGaugeCapital edges r γ₁ γ₂ γ_d β Q_sep R_sep K_sep := by
  have hr : 0 < r := by linarith
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hE_rpos : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr hE_pos
  set d_bar : ℝ := 2 * (E : ℝ) / (N : ℝ)
  set ρ_lie : ℝ := (E_lie.card : ℝ) / (E : ℝ)
  set s_bound : ℝ := (1 - 4 / r) * k_star + ε * (4 / r + 1)
  set Δ_log : ℝ := Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c_sep - 1)))
  -- Step 1: Edge capital excess of shadow over faithful is at most |E_lie| * s_bound
  have hedge_diff :
      (∑ e : Fin E, (K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e))) -
      (∑ e : Fin E, (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
      (E_lie.card : ℝ) * s_bound := by
    rw [← Finset.sum_sub_distrib]
    have hsplit :
        ∑ e : Fin E, ((K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e)) -
          (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
        ∑ e : Fin E, (if e ∈ E_lie then s_bound else 0) := by
      refine Finset.sum_le_sum fun e _ => ?_
      have hc_sh : edgeAlign edges Q_sh R_sh e ≤ 1 :=
        (abs_le.mp (edgeAlign_le_one_of_unit_ortho edges Q_sh R_sh hunit_sh hR_sh e)).2
      by_cases he : e ∈ E_lie
      · rw [if_pos he, hlie_sep e he]
        have hc_sep_abs := edgeAlign_le_one_of_unit_ortho edges Q_sep R_sep hunit_sep hR_sep e
        exact clr_resting_surplus_closed_form_bound hr hk_star hrest hε_pos hε_le (hK_sh_pos e) hc_sh hc_sep_abs
      · rw [if_neg he]
        obtain ⟨halign_one, hK_star_e⟩ := htrue_sep e he
        rw [halign_one, hK_star_e, mul_one]
        have hle := clr_edge_capital_global_max_at_rest hr hk_star hrest (hK_sh_pos e) hc_sh
        linarith
    have hsum_ite : (∑ e : Fin E, if e ∈ E_lie then s_bound else 0) = (E_lie.card : ℝ) * s_bound := by
      simp [Finset.univ_inter]
    linarith
  -- Step 2: InfoNCE penalty gap from Foundation Theorem 4
  have hm_pos : 0 < m := by omega
  have hinfo_gap :
      (N : ℝ) * (γ_d / β) * Δ_log ≤ infoncePotential γ_d β Q_sh - infoncePotential γ_d β Q_sep :=
    (infonce_shadow_gap_and_log_factor_erasure_law hγd hβ m hm_pos Q_sep Q_sh hunit_sep hsep hsh).2.2.2.1
  -- Step 3: Exact N-cancellation identity: |E_lie| = (1/2) * N * ρ_lie * d_bar
  have hL_eq : (E_lie.card : ℝ) = (N : ℝ) * ρ_lie * d_bar / 2 := by
    simp only [ρ_lie, d_bar]
    field_simp [hN_pos.ne', hE_rpos.ne']
  -- Step 4: Combine threshold inequality with N-cancellation
  have hstrict_gap : (E_lie.card : ℝ) * s_bound < (N : ℝ) * (γ_d / β) * Δ_log := by
    rw [hL_eq]
    have hmul : (β * ρ_lie * s_bound / (2 * Δ_log)) * d_bar * ((N : ℝ) * Δ_log / β) <
        γ_d * ((N : ℝ) * Δ_log / β) := by
      apply mul_lt_mul_of_pos_right hγ_thr
      exact div_pos (mul_pos hN_pos hΔ_pos) hβ
    have hlhs : (β * ρ_lie * s_bound / (2 * Δ_log)) * d_bar * ((N : ℝ) * Δ_log / β) =
        (N : ℝ) * ρ_lie * d_bar / 2 * s_bound := by
      field_simp [hβ.ne', hΔ_pos.ne']
    have hrhs : γ_d * ((N : ℝ) * Δ_log / β) = (N : ℝ) * (γ_d / β) * Δ_log := by
      field_simp [hβ.ne']
    linarith
  unfold faithfulGaugeCapital
  linarith

/-- **THEOREM 7 — STRICTLY AUTONOMOUS ZERO-WORK COMPACT ASCENT ON ALL OF `[0, T]`.**
At constant degree-scaled equilibrium repulsion `γ_d = α * d_bar * k* > 0`, no external cooling
work is injected (`Ẇ ≡ 0`), all living bonds stay strictly positive on `[0, T]` with zero clamps,
and `faithfulGaugeCapital` is nondecreasing (`MonotoneOn`) across the ENTIRE interval `[0, T]`. -/
theorem autonomous_degree_scaled_compact_ascent_on_interval {N D M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_R η_K γ₁ γ₂ α k_star β T : ℝ)
    (hr : 0 < r) (hηR : 0 ≤ η_R) (hηK : 0 ≤ η_K) (hβ : β ≠ 0)
    (hα : 0 < α) (hk_star : 0 < k_star) (hE_pos : 0 < E)
    (Q : ℝ → Fin N → Fin D → ℝ)
    (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : ℝ → Fin E → ℝ)
    (hK0 : ∀ e, 0 < K 0 e)
    (hunit : ∀ t ∈ Set.Icc 0 T, ∀ i, normSq (Q t i) = 1)
    (hRortho : ∀ t ∈ Set.Icc 0 T, ∀ a, (R t a)ᵀ * R t a = 1)
    (hQ : ∀ t ∈ Set.Icc 0 T, ∀ i d, HasDerivAt (fun s => Q s i d)
      (FaithfulGaugeCoherenceCapital.tangProj (Q t i)
        (siteGradFaithful edges γ₁ γ₂ (α * (2 * (E : ℝ) / (N : ℝ)) * k_star) β (Q t) (R t) (K t) i) d) t)
    (hR : ∀ t ∈ Set.Icc 0 T, ∀ a i j, HasDerivAt (fun s => R s a i j)
      (((η_R • gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)) * R t a) i j) t)
    (hK : ∀ t ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t) :
    let γ_d_eq := α * (2 * (E : ℝ) / (N : ℝ)) * k_star
    0 < γ_d_eq ∧
    (∀ t ∈ Set.Icc 0 T, ∀ e, 0 < K t e) ∧
    MonotoneOn (fun t => faithfulGaugeCapital edges r γ₁ γ₂ γ_d_eq β (Q t) (R t) (K t)) (Set.Icc 0 T) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hE_rpos : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr hE_pos
  have hγd_pos : 0 < α * (2 * (E : ℝ) / (N : ℝ)) * k_star := by positivity
  have hbase := faithful_gauge_clr_ascent_on_interval edges r η_R η_K γ₁ γ₂
    (α * (2 * (E : ℝ) / (N : ℝ)) * k_star) β T hr hηR hηK hβ Q R K hK0 hunit hRortho hQ hR hK
  exact ⟨hγd_pos, fun t ht e => (hbase.1 t ht e).1, hbase.2⟩

/-! ## Section 3: Sharp Minimax Primorial Geometry (`Z_30 ⊂ SO(8)`) & `Z_42 ⊂ SO(10)` Witness -/

/-- Exact 4D regular simplex embedding of `Z_5` via orthogonal harmonics `k = 1, 2`
with uniform off-diagonal cosine `-1/4`. -/
noncomputable def Q30Minimax (x : ℕ) : Fin 8 → ℝ :=
  let s2 : ℝ := Real.sqrt (15 / 59)
  let s3 : ℝ := Real.sqrt (20 / 59)
  let s5 : ℝ := Real.sqrt (12 / 59)
  let t3 : ℝ := 2 * Real.pi * (x : ℝ) / 3
  let t5 : ℝ := 2 * Real.pi * (x : ℝ) / 5
  fun i => match i.1 with
    | 0 => s2 * ((-1 : ℝ) ^ x)
    | 1 => s3 * Real.cos t3
    | 2 => s3 * Real.sin t3
    | 3 => s5 * Real.cos t5
    | 4 => s5 * Real.sin t5
    | 5 => s5 * Real.cos (2 * t5)
    | 6 => s5 * Real.sin (2 * t5)
    | _ => 0

private lemma cos_z3_val (d : ℕ) (hd : d % 3 ≠ 0) :
    Real.cos (2 * Real.pi * (d : ℝ) / 3) = -(1 / 2 : ℝ) := by
  have hmod : d % 3 = 1 ∨ d % 3 = 2 := by omega
  have hd_eq : (d : ℝ) = (d % 3 : ℕ) + 3 * (d / 3 : ℕ) := by
    have h := Nat.mod_add_div d 3
    exact_mod_cast h.symm
  have hper : 2 * Real.pi * (d : ℝ) / 3 =
      2 * Real.pi * ((d % 3 : ℕ) : ℝ) / 3 + ((d / 3 : ℕ) : ℝ) * (2 * Real.pi) := by
    rw [hd_eq]; ring
  rw [hper, Real.cos_add_nat_mul_two_pi]
  rcases hmod with h1 | h2
  · rw [h1]; push_cast
    have h : 2 * Real.pi * 1 / 3 = Real.pi - Real.pi / 3 := by ring
    rw [h, Real.cos_pi_sub, Real.cos_pi_div_three]
  · rw [h2]; push_cast
    have h : 2 * Real.pi * 2 / 3 = Real.pi / 3 + Real.pi := by ring
    rw [h, Real.cos_add_pi, Real.cos_pi_div_three]

private lemma cos_z5_sum (d : ℕ) (hd : d % 5 ≠ 0) :
    Real.cos (2 * Real.pi * (d : ℝ) / 5) + Real.cos (4 * Real.pi * (d : ℝ) / 5) = -(1 / 2 : ℝ) := by
  set θ : ℝ := 2 * Real.pi * (d : ℝ) / 5
  have h5θ : 5 * θ = (d : ℝ) * (2 * Real.pi) := by simp [θ]; ring
  have hsin_ne : Real.sin (θ / 2) ≠ 0 := by
    intro h0
    rw [Real.sin_eq_zero_iff] at h0
    obtain ⟨k, hk⟩ := h0
    have hdk : (d : ℝ) = 5 * (k : ℝ) := by
      have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
      have hth : θ / 2 = (d : ℝ) * Real.pi / 5 := by simp [θ]; ring
      rw [hth] at hk
      have hmul : (d : ℝ) * Real.pi = 5 * (k : ℝ) * Real.pi := by linarith
      exact mul_right_cancel₀ hpi hmul
    have hdk_int : (d : ℤ) = 5 * k := by exact_mod_cast hdk
    have : d % 5 = 0 := by omega
    exact hd this
  -- Exact Dirichlet telescope: 2 sin(θ/2) (1/2 + cos θ + cos 2θ) = sin(5θ/2) = sin(d π) = 0
  have htel :
      2 * Real.sin (θ / 2) * ((1 / 2 : ℝ) + Real.cos θ + Real.cos (2 * θ)) =
      Real.sin (5 * θ / 2) := by
    have h1 : 2 * Real.sin (θ / 2) * Real.cos θ = Real.sin (3 * θ / 2) - Real.sin (θ / 2) := by
      have ha : θ / 2 + θ = 3 * θ / 2 := by ring
      have hb : θ / 2 - θ = -(θ / 2) := by ring
      have hadd := Real.sin_add (θ / 2) θ
      have hsub := Real.sin_sub (θ / 2) θ
      rw [ha] at hadd; rw [hb, Real.sin_neg] at hsub
      linarith
    have h2 : 2 * Real.sin (θ / 2) * Real.cos (2 * θ) =
        Real.sin (5 * θ / 2) - Real.sin (3 * θ / 2) := by
      have ha : θ / 2 + 2 * θ = 5 * θ / 2 := by ring
      have hb : θ / 2 - 2 * θ = -(3 * θ / 2) := by ring
      have hadd := Real.sin_add (θ / 2) (2 * θ)
      have hsub := Real.sin_sub (θ / 2) (2 * θ)
      rw [ha] at hadd; rw [hb, Real.sin_neg] at hsub
      linarith
    linarith
  have hsin5 : Real.sin (5 * θ / 2) = 0 := by
    have : 5 * θ / 2 = (d : ℝ) * Real.pi := by rw [h5θ]; ring
    rw [this, Real.sin_nat_mul_pi]
  have hzero : 2 * Real.sin (θ / 2) * ((1 / 2 : ℝ) + Real.cos θ + Real.cos (2 * θ)) = 0 := by
    rw [htel, hsin5]
  have hsum := (mul_eq_zero.mp hzero).resolve_left (mul_ne_zero (by norm_num) hsin_ne)
  have h2θ : 2 * θ = 4 * Real.pi * (d : ℝ) / 5 := by simp [θ]; ring
  rw [← h2θ]
  linarith

/-- **THEOREM 8 — SHARP MINIMAX SEPARATION `29/59 < 1/2 < 4/5` OF `Z_30` IN `S^7 ⊂ ℝ^8`.**
With minimax squared weights `(15/59, 20/59, 24/59)`, every site of `Q30Minimax` has unit norm,
and every distinct pair `x ≠ y` in `Fin 30` has inner product `≤ 29 / 59 < 4 / 5` (directly
satisfying Theorem 5's lie-cauterization condition for `r = 5`!). -/
theorem primorial30_minimax_cosine_29_div_59 :
    (∀ x : Fin 30, normSq (Q30Minimax x.1) = 1) ∧
    (∀ x y : Fin 30, x ≠ y → dot (Q30Minimax x.1) (Q30Minimax y.1) ≤ 29 / 59) ∧
    ((29 : ℝ) / 59 < 4 / 5) := by
  have hs2 : Real.sqrt (15 / 59) ^ 2 = 15 / 59 := Real.sq_sqrt (by norm_num)
  have hs3 : Real.sqrt (20 / 59) ^ 2 = 20 / 59 := Real.sq_sqrt (by norm_num)
  have hs5 : Real.sqrt (12 / 59) ^ 2 = 12 / 59 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_, by norm_num⟩
  · intro x
    simp only [normSq, dot, Fin.sum_univ_eight, Q30Minimax, Fin.val_zero, Fin.val_one, Fin.val_two]
    dsimp
    have hp : ((-1 : ℝ) ^ x.1) * ((-1 : ℝ) ^ x.1) = 1 := by
      rw [← mul_pow]; norm_num
    have hsc3 := Real.cos_sq_add_sin_sq (2 * Real.pi * (x.1 : ℝ) / 3)
    have hsc5a := Real.cos_sq_add_sin_sq (2 * Real.pi * (x.1 : ℝ) / 5)
    have hsc5b := Real.cos_sq_add_sin_sq (2 * (2 * Real.pi * (x.1 : ℝ) / 5))
    calc
      Real.sqrt (15 / 59) * (-1) ^ x.1 * (Real.sqrt (15 / 59) * (-1) ^ x.1) +
      Real.sqrt (20 / 59) * Real.cos (2 * Real.pi * (x.1 : ℝ) / 3) *
        (Real.sqrt (20 / 59) * Real.cos (2 * Real.pi * (x.1 : ℝ) / 3)) +
      Real.sqrt (20 / 59) * Real.sin (2 * Real.pi * (x.1 : ℝ) / 3) *
        (Real.sqrt (20 / 59) * Real.sin (2 * Real.pi * (x.1 : ℝ) / 3)) +
      Real.sqrt (12 / 59) * Real.cos (2 * Real.pi * (x.1 : ℝ) / 5) *
        (Real.sqrt (12 / 59) * Real.cos (2 * Real.pi * (x.1 : ℝ) / 5)) +
      Real.sqrt (12 / 59) * Real.sin (2 * Real.pi * (x.1 : ℝ) / 5) *
        (Real.sqrt (12 / 59) * Real.sin (2 * Real.pi * (x.1 : ℝ) / 5)) +
      Real.sqrt (12 / 59) * Real.cos (2 * (2 * Real.pi * (x.1 : ℝ) / 5)) *
        (Real.sqrt (12 / 59) * Real.cos (2 * (2 * Real.pi * (x.1 : ℝ) / 5))) +
      Real.sqrt (12 / 59) * Real.sin (2 * (2 * Real.pi * (x.1 : ℝ) / 5)) *
        (Real.sqrt (12 / 59) * Real.sin (2 * (2 * Real.pi * (x.1 : ℝ) / 5))) + 0 * 0
        = Real.sqrt (15 / 59) ^ 2 * ((-1) ^ x.1 * (-1) ^ x.1) +
          Real.sqrt (20 / 59) ^ 2 * (Real.cos (2 * Real.pi * (x.1 : ℝ) / 3) ^ 2 +
            Real.sin (2 * Real.pi * (x.1 : ℝ) / 3) ^ 2) +
          Real.sqrt (12 / 59) ^ 2 * (Real.cos (2 * Real.pi * (x.1 : ℝ) / 5) ^ 2 +
            Real.sin (2 * Real.pi * (x.1 : ℝ) / 5) ^ 2) +
          Real.sqrt (12 / 59) ^ 2 * (Real.cos (2 * (2 * Real.pi * (x.1 : ℝ) / 5)) ^ 2 +
            Real.sin (2 * (2 * Real.pi * (x.1 : ℝ) / 5)) ^ 2) := by ring
      _ = 1 := by rw [hs2, hs3, hs5, hp, hsc3, hsc5a, hsc5b]; norm_num
  · intro x y hxy
    -- Assume WLOG x.1 ≤ y.1 by dot symmetry
    suffices hle : ∀ a b : Fin 30, a.1 < b.1 → dot (Q30Minimax a.1) (Q30Minimax b.1) ≤ 29 / 59 by
      rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hxy) with hlt | hgt
      · exact hle x y hlt
      · have hsym : dot (Q30Minimax x.1) (Q30Minimax y.1) = dot (Q30Minimax y.1) (Q30Minimax x.1) := by
          simp only [dot]; exact Finset.sum_congr rfl fun i _ => mul_comm _ _
        rw [hsym]; exact hle y x hgt
    intro a b hab
    set d : ℕ := b.1 - a.1
    have hd_pos : 0 < d := Nat.sub_pos_of_lt hab
    have hd_lt : d < 30 := by omega
    have hb_eq : (b.1 : ℝ) = (a.1 : ℝ) + (d : ℝ) := by
      have : b.1 = a.1 + d := by omega
      exact_mod_cast this
    have hdot_eq : dot (Q30Minimax a.1) (Q30Minimax b.1) =
        (15 / 59 : ℝ) * ((-1 : ℝ) ^ d) +
        (20 / 59 : ℝ) * Real.cos (2 * Real.pi * (d : ℝ) / 3) +
        (12 / 59 : ℝ) * (Real.cos (2 * Real.pi * (d : ℝ) / 5) +
                         Real.cos (4 * Real.pi * (d : ℝ) / 5)) := by
      simp only [dot, Fin.sum_univ_eight, Q30Minimax, Fin.val_zero, Fin.val_one, Fin.val_two]
      dsimp
      have hp : ((-1 : ℝ) ^ a.1) * ((-1 : ℝ) ^ b.1) = (-1 : ℝ) ^ d := by
        have hb' : b.1 = a.1 + d := by omega
        rw [hb', pow_add, ← mul_assoc, ← mul_pow]; norm_num
      have hc3 : Real.cos (2 * Real.pi * (a.1 : ℝ) / 3) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 3) +
          Real.sin (2 * Real.pi * (a.1 : ℝ) / 3) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 3) =
          Real.cos (2 * Real.pi * (d : ℝ) / 3) := by
        rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; rw [hb_eq]; ring
      have hc5a : Real.cos (2 * Real.pi * (a.1 : ℝ) / 5) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 5) +
          Real.sin (2 * Real.pi * (a.1 : ℝ) / 5) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 5) =
          Real.cos (2 * Real.pi * (d : ℝ) / 5) := by
        rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; rw [hb_eq]; ring
      have hc5b : Real.cos (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) * Real.cos (2 * (2 * Real.pi * (b.1 : ℝ) / 5)) +
          Real.sin (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) * Real.sin (2 * (2 * Real.pi * (b.1 : ℝ) / 5)) =
          Real.cos (4 * Real.pi * (d : ℝ) / 5) := by
        rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; rw [hb_eq]; ring
      calc
        Real.sqrt (15 / 59) * (-1) ^ a.1 * (Real.sqrt (15 / 59) * (-1) ^ b.1) +
        Real.sqrt (20 / 59) * Real.cos (2 * Real.pi * (a.1 : ℝ) / 3) *
          (Real.sqrt (20 / 59) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 3)) +
        Real.sqrt (20 / 59) * Real.sin (2 * Real.pi * (a.1 : ℝ) / 3) *
          (Real.sqrt (20 / 59) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 3)) +
        Real.sqrt (12 / 59) * Real.cos (2 * Real.pi * (a.1 : ℝ) / 5) *
          (Real.sqrt (12 / 59) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 5)) +
        Real.sqrt (12 / 59) * Real.sin (2 * Real.pi * (a.1 : ℝ) / 5) *
          (Real.sqrt (12 / 59) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 5)) +
        Real.sqrt (12 / 59) * Real.cos (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) *
          (Real.sqrt (12 / 59) * Real.cos (2 * (2 * Real.pi * (b.1 : ℝ) / 5))) +
        Real.sqrt (12 / 59) * Real.sin (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) *
          (Real.sqrt (12 / 59) * Real.sin (2 * (2 * Real.pi * (b.1 : ℝ) / 5))) + 0 * 0
          = Real.sqrt (15 / 59) ^ 2 * ((-1) ^ a.1 * (-1) ^ b.1) +
            Real.sqrt (20 / 59) ^ 2 * (Real.cos (2 * Real.pi * (a.1 : ℝ) / 3) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 3) +
              Real.sin (2 * Real.pi * (a.1 : ℝ) / 3) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 3)) +
            Real.sqrt (12 / 59) ^ 2 * (
              (Real.cos (2 * Real.pi * (a.1 : ℝ) / 5) * Real.cos (2 * Real.pi * (b.1 : ℝ) / 5) +
               Real.sin (2 * Real.pi * (a.1 : ℝ) / 5) * Real.sin (2 * Real.pi * (b.1 : ℝ) / 5)) +
              (Real.cos (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) * Real.cos (2 * (2 * Real.pi * (b.1 : ℝ) / 5)) +
               Real.sin (2 * (2 * Real.pi * (a.1 : ℝ) / 5)) * Real.sin (2 * (2 * Real.pi * (b.1 : ℝ) / 5)))) := by ring
        _ = _ := by rw [hs2, hs3, hs5, hp, hc3, hc5a, hc5b]
    rw [hdot_eq]
    have h2_le : (-1 : ℝ) ^ d ≤ 1 := by
      rcases Nat.even_or_odd d with ⟨k, hk⟩ | ⟨k, hk⟩
      · rw [hk, ← two_mul, pow_mul]; norm_num
      · rw [hk, pow_add, pow_mul]; norm_num
    have h3_le : Real.cos (2 * Real.pi * (d : ℝ) / 3) ≤ 1 := Real.cos_le_one _
    have h5_le : Real.cos (2 * Real.pi * (d : ℝ) / 5) + Real.cos (4 * Real.pi * (d : ℝ) / 5) ≤ 2 := by
      linarith [Real.cos_le_one (2 * Real.pi * (d : ℝ) / 5), Real.cos_le_one (4 * Real.pi * (d : ℝ) / 5)]
    -- Since 0 < d < 30, at least one of d % 2, d % 3, d % 5 is nonzero!
    by_cases h2 : d % 2 ≠ 0
    · have hodd : (-1 : ℝ) ^ d = -1 := by
        obtain ⟨k, hk⟩ : Odd d := Nat.odd_iff.mpr (by omega)
        rw [hk, pow_add, pow_mul]; norm_num
      rw [hodd]; linarith
    · by_cases h3 : d % 3 ≠ 0
      · rw [cos_z3_val d h3]; linarith
      · have h5 : d % 5 ≠ 0 := by omega
        rw [cos_z5_sum d h5]; linarith

/-! ### Constructive Faithful `SO(10)` Witness for `Z_42 = Z_2 × Z_3 × Z_7` (`M_5, M_11` & `+1`) -/

noncomputable def th3_42 : ℝ := 2 * Real.pi / 3
noncomputable def th7_42 : ℝ := 2 * Real.pi / 7

/-- Exact `SO(10)` additive step `RAdd42 k` on `Z_2(1D) ⊕ Z_3(2D) ⊕ Z_7(6D) ⊕ parity(1D)`. -/
noncomputable def RAdd42 (k : ℕ) : Matrix (Fin 10) (Fin 10) ℝ :=
  Matrix.of fun i j =>
    match i.1, j.1 with
    | 0, 0 => (-1 : ℝ) ^ k
    | 1, 1 => Real.cos ((k : ℝ) * th3_42)
    | 1, 2 => -Real.sin ((k : ℝ) * th3_42)
    | 2, 1 => Real.sin ((k : ℝ) * th3_42)
    | 2, 2 => Real.cos ((k : ℝ) * th3_42)
    | 3, 3 => Real.cos ((k : ℝ) * th7_42)
    | 3, 4 => -Real.sin ((k : ℝ) * th7_42)
    | 4, 3 => Real.sin ((k : ℝ) * th7_42)
    | 4, 4 => Real.cos ((k : ℝ) * th7_42)
    | 5, 5 => Real.cos (2 * (k : ℝ) * th7_42)
    | 5, 6 => -Real.sin (2 * (k : ℝ) * th7_42)
    | 6, 5 => Real.sin (2 * (k : ℝ) * th7_42)
    | 6, 6 => Real.cos (2 * (k : ℝ) * th7_42)
    | 7, 7 => Real.cos (3 * (k : ℝ) * th7_42)
    | 7, 8 => -Real.sin (3 * (k : ℝ) * th7_42)
    | 8, 7 => Real.sin (3 * (k : ℝ) * th7_42)
    | 8, 8 => Real.cos (3 * (k : ℝ) * th7_42)
    | 9, 9 => (-1 : ℝ) ^ k
    | _, _ => 0

/-- Exact `SO(10)` multiplier `M_5` on `Z_42` (`5 ≡ 1 mod 2`, `5 ≡ -1 mod 3`, `5 ≡ -2 mod 7`:
cycles `Z_7` harmonic planes `1 → -2 → -3 → -1` with 1 reflection, plus `Z_3` reflection ⇒ `det = +1`!). -/
def RMul5_42 : Matrix (Fin 10) (Fin 10) ℝ :=
  Matrix.of fun i j =>
    match i.1, j.1 with
    | 0, 0 => 1
    | 1, 1 => 1
    | 2, 2 => -1
    -- q'(5x) on plane 1 (k=1) = (cos(10πx/7), sin(10πx/7)) = (cos(-4πx/7), sin(-4πx/7)) = (cos 2, -sin 2)
    | 3, 5 => 1
    | 4, 6 => -1
    -- q'(5x) on plane 2 (k=2) = (cos(20πx/7), sin(20πx/7)) = (cos(6πx/7), sin(6πx/7)) = (cos 3, sin 3)
    | 5, 7 => 1
    | 6, 8 => 1
    -- q'(5x) on plane 3 (k=3) = (cos(30πx/7), sin(30πx/7)) = (cos(2πx/7), sin(2πx/7)) = (cos 1, sin 1)
    | 7, 3 => 1
    | 8, 4 => 1
    | 9, 9 => 1
    | _, _ => 0

/-- Exact `SO(10)` multiplier `M_11` on `Z_42` (`11 ≡ 1 mod 2`, `11 ≡ -1 mod 3`, `11 ≡ 4 ≡ -3 mod 7`:
cycles `Z_7` harmonic planes with 2 reflections ⇒ `+1`, times `Z_3` reflection `-1`, times parity `e_9 = -1` ⇒ `det = +1`!). -/
def RMul11_42 : Matrix (Fin 10) (Fin 10) ℝ :=
  Matrix.of fun i j =>
    match i.1, j.1 with
    | 0, 0 => 1
    | 1, 1 => 1
    | 2, 2 => -1
    -- q'(11x) on plane 1 (k=1): 11 ≡ -3 mod 7 ⇒ (cos 3, -sin 3)
    | 3, 7 => 1
    | 4, 8 => -1
    -- q'(11x) on plane 2 (k=2): 22 ≡ +1 mod 7 ⇒ (cos 1, sin 1)
    | 5, 3 => 1
    | 6, 4 => 1
    -- q'(11x) on plane 3 (k=3): 33 ≡ -2 mod 7 ⇒ (cos 2, -sin 2)
    | 7, 5 => 1
    | 8, 6 => -1
    | 9, 9 => -1
    | _, _ => 0

/-- Minimax unit-sphere vertex embedding of `Z_42 = Z_2 × Z_3 × Z_7` in `S^9 ⊂ ℝ^{10}`
with squared weights `(21/85, 28/85, 36/85)` (3 orthogonal `Z_7` planes of `12/85` each, parity `e_9 = 0`). -/
noncomputable def Q42 (x : ℕ) : Fin 10 → ℝ :=
  let s2 : ℝ := Real.sqrt (21 / 85)
  let s3 : ℝ := Real.sqrt (28 / 85)
  let s7 : ℝ := Real.sqrt (12 / 85)
  fun i => match i.1 with
    | 0 => s2 * ((-1 : ℝ) ^ x)
    | 1 => s3 * Real.cos ((x : ℝ) * th3_42)
    | 2 => s3 * Real.sin ((x : ℝ) * th3_42)
    | 3 => s7 * Real.cos ((x : ℝ) * th7_42)
    | 4 => s7 * Real.sin ((x : ℝ) * th7_42)
    | 5 => s7 * Real.cos (2 * (x : ℝ) * th7_42)
    | 6 => s7 * Real.sin (2 * (x : ℝ) * th7_42)
    | 7 => s7 * Real.cos (3 * (x : ℝ) * th7_42)
    | 8 => s7 * Real.sin (3 * (x : ℝ) * th7_42)
    | _ => 0

private lemma fin10_sum {α : Type*} [AddCommMonoid α] (f : Fin 10 → α) :
    ∑ i : Fin 10, f i =
      f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ + f ⟨3, by omega⟩ + f ⟨4, by omega⟩ +
      f ⟨5, by omega⟩ + f ⟨6, by omega⟩ + f ⟨7, by omega⟩ + f ⟨8, by omega⟩ + f ⟨9, by omega⟩ := by
  simp [Fin.sum_univ_succ, add_assoc]

private lemma matrix_eq_of_mulVec {n : Type*} [Fintype n] [DecidableEq n]
    {A B : Matrix n n ℝ} (h : ∀ v : n → ℝ, A *ᵥ v = B *ᵥ v) : A = B := by
  ext i j
  have hv := congrFun (h (Pi.single j 1)) i
  simpa [Matrix.mulVec_single] using hv

private lemma RAdd42_mulVec (k : ℕ) (v : Fin 10 → ℝ) :
    RAdd42 k *ᵥ v = fun i => match i.1 with
      | 0 => (-1 : ℝ) ^ k * v ⟨0, by omega⟩
      | 1 => Real.cos ((k : ℝ) * th3_42) * v ⟨1, by omega⟩ - Real.sin ((k : ℝ) * th3_42) * v ⟨2, by omega⟩
      | 2 => Real.sin ((k : ℝ) * th3_42) * v ⟨1, by omega⟩ + Real.cos ((k : ℝ) * th3_42) * v ⟨2, by omega⟩
      | 3 => Real.cos ((k : ℝ) * th7_42) * v ⟨3, by omega⟩ - Real.sin ((k : ℝ) * th7_42) * v ⟨4, by omega⟩
      | 4 => Real.sin ((k : ℝ) * th7_42) * v ⟨3, by omega⟩ + Real.cos ((k : ℝ) * th7_42) * v ⟨4, by omega⟩
      | 5 => Real.cos (2 * (k : ℝ) * th7_42) * v ⟨5, by omega⟩ - Real.sin (2 * (k : ℝ) * th7_42) * v ⟨6, by omega⟩
      | 6 => Real.sin (2 * (k : ℝ) * th7_42) * v ⟨5, by omega⟩ + Real.cos (2 * (k : ℝ) * th7_42) * v ⟨6, by omega⟩
      | 7 => Real.cos (3 * (k : ℝ) * th7_42) * v ⟨7, by omega⟩ - Real.sin (3 * (k : ℝ) * th7_42) * v ⟨8, by omega⟩
      | 8 => Real.sin (3 * (k : ℝ) * th7_42) * v ⟨7, by omega⟩ + Real.cos (3 * (k : ℝ) * th7_42) * v ⟨8, by omega⟩
      | _ => (-1 : ℝ) ^ k * v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RAdd42, Matrix.of_apply, zero_mul, add_zero, zero_add, neg_mul] <;>
    try ring

private lemma RAdd42_transpose_mulVec (k : ℕ) (v : Fin 10 → ℝ) :
    (RAdd42 k)ᵀ *ᵥ v = fun i => match i.1 with
      | 0 => (-1 : ℝ) ^ k * v ⟨0, by omega⟩
      | 1 => Real.cos ((k : ℝ) * th3_42) * v ⟨1, by omega⟩ + Real.sin ((k : ℝ) * th3_42) * v ⟨2, by omega⟩
      | 2 => -Real.sin ((k : ℝ) * th3_42) * v ⟨1, by omega⟩ + Real.cos ((k : ℝ) * th3_42) * v ⟨2, by omega⟩
      | 3 => Real.cos ((k : ℝ) * th7_42) * v ⟨3, by omega⟩ + Real.sin ((k : ℝ) * th7_42) * v ⟨4, by omega⟩
      | 4 => -Real.sin ((k : ℝ) * th7_42) * v ⟨3, by omega⟩ + Real.cos ((k : ℝ) * th7_42) * v ⟨4, by omega⟩
      | 5 => Real.cos (2 * (k : ℝ) * th7_42) * v ⟨5, by omega⟩ + Real.sin (2 * (k : ℝ) * th7_42) * v ⟨6, by omega⟩
      | 6 => -Real.sin (2 * (k : ℝ) * th7_42) * v ⟨5, by omega⟩ + Real.cos (2 * (k : ℝ) * th7_42) * v ⟨6, by omega⟩
      | 7 => Real.cos (3 * (k : ℝ) * th7_42) * v ⟨7, by omega⟩ + Real.sin (3 * (k : ℝ) * th7_42) * v ⟨8, by omega⟩
      | 8 => -Real.sin (3 * (k : ℝ) * th7_42) * v ⟨7, by omega⟩ + Real.cos (3 * (k : ℝ) * th7_42) * v ⟨8, by omega⟩
      | _ => (-1 : ℝ) ^ k * v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RAdd42, Matrix.transpose_apply, Matrix.of_apply, zero_mul, add_zero, zero_add, neg_mul]

private lemma RMul5_42_mulVec (v : Fin 10 → ℝ) :
    RMul5_42 *ᵥ v = fun i => match i.1 with
      | 0 => v ⟨0, by omega⟩
      | 1 => v ⟨1, by omega⟩
      | 2 => -v ⟨2, by omega⟩
      | 3 => v ⟨5, by omega⟩
      | 4 => -v ⟨6, by omega⟩
      | 5 => v ⟨7, by omega⟩
      | 6 => v ⟨8, by omega⟩
      | 7 => v ⟨3, by omega⟩
      | 8 => v ⟨4, by omega⟩
      | _ => v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RMul5_42, Matrix.of_apply, zero_mul, one_mul, neg_mul, add_zero, zero_add]

private lemma RMul5_42_transpose_mulVec (v : Fin 10 → ℝ) :
    RMul5_42ᵀ *ᵥ v = fun i => match i.1 with
      | 0 => v ⟨0, by omega⟩
      | 1 => v ⟨1, by omega⟩
      | 2 => -v ⟨2, by omega⟩
      | 3 => v ⟨7, by omega⟩
      | 4 => v ⟨8, by omega⟩
      | 5 => v ⟨3, by omega⟩
      | 6 => -v ⟨4, by omega⟩
      | 7 => v ⟨5, by omega⟩
      | 8 => v ⟨6, by omega⟩
      | _ => v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RMul5_42, Matrix.transpose_apply, Matrix.of_apply, zero_mul, one_mul, neg_mul, add_zero, zero_add]

private lemma RMul11_42_mulVec (v : Fin 10 → ℝ) :
    RMul11_42 *ᵥ v = fun i => match i.1 with
      | 0 => v ⟨0, by omega⟩
      | 1 => v ⟨1, by omega⟩
      | 2 => -v ⟨2, by omega⟩
      | 3 => v ⟨7, by omega⟩
      | 4 => -v ⟨8, by omega⟩
      | 5 => v ⟨3, by omega⟩
      | 6 => v ⟨4, by omega⟩
      | 7 => v ⟨5, by omega⟩
      | 8 => -v ⟨6, by omega⟩
      | _ => -v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RMul11_42, Matrix.of_apply, zero_mul, one_mul, neg_mul, add_zero, zero_add]

private lemma RMul11_42_transpose_mulVec (v : Fin 10 → ℝ) :
    RMul11_42ᵀ *ᵥ v = fun i => match i.1 with
      | 0 => v ⟨0, by omega⟩
      | 1 => v ⟨1, by omega⟩
      | 2 => -v ⟨2, by omega⟩
      | 3 => v ⟨5, by omega⟩
      | 4 => v ⟨6, by omega⟩
      | 5 => v ⟨7, by omega⟩
      | 6 => -v ⟨8, by omega⟩
      | 7 => v ⟨3, by omega⟩
      | 8 => -v ⟨4, by omega⟩
      | _ => -v ⟨9, by omega⟩ := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  rw [fin10_sum]
  fin_cases i <;>
    simp only [RMul11_42, Matrix.transpose_apply, Matrix.of_apply, zero_mul, one_mul, neg_mul, add_zero, zero_add]

private noncomputable def givens10 (a b : Fin 10) (θ : ℝ) : Matrix (Fin 10) (Fin 10) ℝ :=
  Matrix.of fun i j =>
    if i = a ∧ j = a then Real.cos θ
    else if i = a ∧ j = b then -Real.sin θ
    else if i = b ∧ j = a then Real.sin θ
    else if i = b ∧ j = b then Real.cos θ
    else if i = j then 1 else 0

private lemma det_givens10 (a b : Fin 10) (hab : a ≠ b) (θ : ℝ) :
    (givens10 a b θ).det = 1 := by
  rw [Matrix.det_apply']
  have hsupport : ∀ σ : Equiv.Perm (Fin 10),
      (∏ i : Fin 10, givens10 a b θ (σ i) i) ≠ 0 →
      σ = 1 ∨ σ = Equiv.swap a b := by
    intro σ hne
    have hfix : ∀ i : Fin 10, i ≠ a → i ≠ b → σ i = i := by
      intro i hia hib
      have hi : givens10 a b θ (σ i) i ≠ 0 :=
        fun hz => hne (Finset.prod_eq_zero (Finset.mem_univ i) hz)
      by_contra hneq
      apply hi
      simp [givens10, hia, hib, hneq]
    have ha_mem : σ a = a ∨ σ a = b := by
      have ha : givens10 a b θ (σ a) a ≠ 0 :=
        fun hz => hne (Finset.prod_eq_zero (Finset.mem_univ a) hz)
      by_contra hnor
      push Not at hnor
      apply ha
      simp [givens10, hnor.1, hnor.2, hab]
    have hb_mem : σ b = a ∨ σ b = b := by
      have hb : givens10 a b θ (σ b) b ≠ 0 :=
        fun hz => hne (Finset.prod_eq_zero (Finset.mem_univ b) hz)
      by_contra hnor
      push Not at hnor
      apply hb
      simp [givens10, hnor.1, hnor.2, hab.symm]
    rcases ha_mem with haa | hab'
    · left
      have hbb : σ b = b := hb_mem.resolve_left (fun h => hab (σ.injective (haa.trans h.symm)))
      ext i
      by_cases h1 : i = a
      · subst h1; simp [haa]
      · by_cases h2 : i = b
        · subst h2; simp [hbb]
        · simp [hfix i h1 h2]
    · right
      have hba : σ b = a := hb_mem.resolve_right (fun h => hab (σ.injective (hab'.trans h.symm)))
      ext i
      by_cases h1 : i = a
      · subst h1; simp [hab', Equiv.swap_apply_left]
      · by_cases h2 : i = b
        · subst h2; simp [hba, Equiv.swap_apply_right]
        · simp [hfix i h1 h2, Equiv.swap_apply_of_ne_of_ne h1 h2]
  have h1_ne_swap : (1 : Equiv.Perm (Fin 10)) ≠ Equiv.swap a b := by
    intro h
    have := Equiv.congr_fun h a
    simp [Equiv.swap_apply_left, hab] at this
  have hsum_sub :
      ∑ σ : Equiv.Perm (Fin 10), (Equiv.Perm.sign σ : ℝ) * ∏ i : Fin 10, givens10 a b θ (σ i) i =
      ∑ σ ∈ ({1, Equiv.swap a b} : Finset (Equiv.Perm (Fin 10))),
        (Equiv.Perm.sign σ : ℝ) * ∏ i : Fin 10, givens10 a b θ (σ i) i := by
    symm
    apply Finset.sum_subset (Finset.subset_univ _)
    intro σ _ hnot
    have hz : (∏ i : Fin 10, givens10 a b θ (σ i) i) = 0 := by
      by_contra hne
      rcases hsupport σ hne with rfl | rfl <;> simp at hnot
    simp [hz]
  rw [hsum_sub, Finset.sum_pair h1_ne_swap]
  have hprod1 : (∏ i : Fin 10, givens10 a b θ i i) = Real.cos θ * Real.cos θ := by
    have hsplit : (Finset.univ : Finset (Fin 10)) = {a, b} ∪ (Finset.univ \ {a, b}) := by
      ext i; simp
    rw [hsplit, Finset.prod_union (Finset.disjoint_sdiff)]
    have hrest : (∏ i ∈ (Finset.univ \ {a, b}), givens10 a b θ i i) = 1 := by
      apply Finset.prod_eq_one
      intro i hi
      simp only [Finset.mem_sdiff, Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_and, not_or] at hi
      simp [givens10, hi.1, hi.2]
    rw [hrest, mul_one, Finset.prod_pair hab]
    simp [givens10, hab.symm]
  have hprod2 : (∏ i : Fin 10, givens10 a b θ (Equiv.swap a b i) i) = -(Real.sin θ * Real.sin θ) := by
    have hsplit : (Finset.univ : Finset (Fin 10)) = {a, b} ∪ (Finset.univ \ {a, b}) := by
      ext i; simp
    rw [hsplit, Finset.prod_union (Finset.disjoint_sdiff)]
    have hrest : (∏ i ∈ (Finset.univ \ {a, b}), givens10 a b θ (Equiv.swap a b i) i) = 1 := by
      apply Finset.prod_eq_one
      intro i hi
      simp only [Finset.mem_sdiff, Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_and, not_or] at hi
      rw [Equiv.swap_apply_of_ne_of_ne hi.1 hi.2]
      simp [givens10, hi.1, hi.2]
    rw [hrest, mul_one, Finset.prod_pair hab]
    rw [Equiv.swap_apply_left, Equiv.swap_apply_right]
    simp [givens10, hab, hab.symm]
  rw [map_one, Equiv.Perm.sign_swap hab]
  simp only [Units.val_one, Int.cast_one, one_mul, Units.val_neg, Int.cast_neg, Equiv.Perm.coe_one, id_eq]
  rw [hprod1, hprod2]
  have hcs := Real.cos_sq_add_sin_sq θ
  nlinarith

private lemma givens10_mulVec (a b : Fin 10) (hab : a ≠ b) (θ : ℝ) (v : Fin 10 → ℝ) :
    givens10 a b θ *ᵥ v = fun i =>
      if i = a then Real.cos θ * v a - Real.sin θ * v b
      else if i = b then Real.sin θ * v a + Real.cos θ * v b
      else v i := by
  ext i
  simp only [Matrix.mulVec, dotProduct]
  by_cases hia : i = a
  · subst hia
    have hsum : ∑ j : Fin 10, givens10 i b θ i j * v j =
        ∑ j ∈ ({i, b} : Finset (Fin 10)), givens10 i b θ i j * v j := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro j _ hj
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
      have hne1 : i ≠ j := Ne.symm hj.1
      simp [givens10, hj.1, hj.2, hne1, hab]
    rw [hsum, Finset.sum_pair hab]
    simp [givens10, hab.symm]; ring
  · by_cases hib : i = b
    · subst hib
      have hsum : ∑ j : Fin 10, givens10 a i θ i j * v j =
          ∑ j ∈ ({a, i} : Finset (Fin 10)), givens10 a i θ i j * v j := by
        symm
        apply Finset.sum_subset (Finset.subset_univ _)
        intro j _ hj
        simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
        have hne2 : i ≠ j := Ne.symm hj.2
        simp [givens10, hj.1, hj.2, hne2, hab.symm]
      rw [hsum, Finset.sum_pair hab]
      simp [givens10, hab, hab.symm]
    · rw [Finset.sum_eq_single i]
      · simp [givens10, hia, hib]
      · intro j _ hji
        simp [givens10, hia, hib, Ne.symm hji]
      · intro h; exact absurd (Finset.mem_univ i) h

private def diag09 (s : ℝ) : Matrix (Fin 10) (Fin 10) ℝ :=
  Matrix.diagonal fun i : Fin 10 => if i.1 = 0 ∨ i.1 = 9 then s else 1

private lemma det_diag09_sign (k : ℕ) : (diag09 ((-1 : ℝ) ^ k)).det = 1 := by
  rw [diag09, Matrix.det_diagonal]
  simp [Fin.prod_univ_succ]
  rw [← mul_pow]; norm_num

private lemma RAdd42_eq_prod (k : ℕ) :
    RAdd42 k =
      diag09 ((-1 : ℝ) ^ k) *
      givens10 ⟨1, by omega⟩ ⟨2, by omega⟩ ((k : ℝ) * th3_42) *
      givens10 ⟨3, by omega⟩ ⟨4, by omega⟩ ((k : ℝ) * th7_42) *
      givens10 ⟨5, by omega⟩ ⟨6, by omega⟩ (2 * (k : ℝ) * th7_42) *
      givens10 ⟨7, by omega⟩ ⟨8, by omega⟩ (3 * (k : ℝ) * th7_42) := by
  apply matrix_eq_of_mulVec
  intro v
  rw [RAdd42_mulVec]
  simp only [← Matrix.mulVec_mulVec, diag09,
             givens10_mulVec ⟨7, by omega⟩ ⟨8, by omega⟩ (by decide),
             givens10_mulVec ⟨5, by omega⟩ ⟨6, by omega⟩ (by decide),
             givens10_mulVec ⟨3, by omega⟩ ⟨4, by omega⟩ (by decide),
             givens10_mulVec ⟨1, by omega⟩ ⟨2, by omega⟩ (by decide)]
  ext i
  fin_cases i <;> simp [Matrix.mulVec_diagonal]

private def permMul5 : Equiv.Perm (Fin 10) where
  toFun i := match i.1 with
    | 0 => ⟨0, by omega⟩ | 1 => ⟨1, by omega⟩ | 2 => ⟨2, by omega⟩
    | 3 => ⟨7, by omega⟩ | 4 => ⟨8, by omega⟩ | 5 => ⟨3, by omega⟩
    | 6 => ⟨4, by omega⟩ | 7 => ⟨5, by omega⟩ | 8 => ⟨6, by omega⟩
    | _ => ⟨9, by omega⟩
  invFun i := match i.1 with
    | 0 => ⟨0, by omega⟩ | 1 => ⟨1, by omega⟩ | 2 => ⟨2, by omega⟩
    | 3 => ⟨5, by omega⟩ | 4 => ⟨6, by omega⟩ | 5 => ⟨7, by omega⟩
    | 6 => ⟨8, by omega⟩ | 7 => ⟨3, by omega⟩ | 8 => ⟨4, by omega⟩
    | _ => ⟨9, by omega⟩
  left_inv := by intro i; fin_cases i <;> rfl
  right_inv := by intro i; fin_cases i <;> rfl

private def permMul11 : Equiv.Perm (Fin 10) := permMul5.symm

private lemma det_RMul5_42 : RMul5_42.det = 1 := by
  rw [Matrix.det_apply']
  have hperm : ∀ σ : Equiv.Perm (Fin 10),
      (∏ i : Fin 10, RMul5_42 (σ i) i) ≠ 0 → σ = permMul5 := by
    intro σ hne
    have h0 : RMul5_42 (σ 0) 0 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 0) h)
    have h1 : RMul5_42 (σ 1) 1 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 1) h)
    have h2 : RMul5_42 (σ 2) 2 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 2) h)
    have h3 : RMul5_42 (σ 3) 3 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 3) h)
    have h4 : RMul5_42 (σ 4) 4 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 4) h)
    have h5 : RMul5_42 (σ 5) 5 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 5) h)
    have h6 : RMul5_42 (σ 6) 6 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 6) h)
    have h7 : RMul5_42 (σ 7) 7 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 7) h)
    have h8 : RMul5_42 (σ 8) 8 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 8) h)
    have h9 : RMul5_42 (σ 9) 9 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 9) h)
    have s0 : σ 0 = 0 := by revert h0; generalize σ 0 = x; fin_cases x <;> simp [RMul5_42]
    have s1 : σ 1 = 1 := by revert h1; generalize σ 1 = x; fin_cases x <;> simp [RMul5_42]
    have s2 : σ 2 = 2 := by revert h2; generalize σ 2 = x; fin_cases x <;> simp [RMul5_42]
    have s3 : σ 3 = 7 := by revert h3; generalize σ 3 = x; fin_cases x <;> simp [RMul5_42]
    have s4 : σ 4 = 8 := by revert h4; generalize σ 4 = x; fin_cases x <;> simp [RMul5_42]
    have s5 : σ 5 = 3 := by revert h5; generalize σ 5 = x; fin_cases x <;> simp [RMul5_42]
    have s6 : σ 6 = 4 := by revert h6; generalize σ 6 = x; fin_cases x <;> simp [RMul5_42]
    have s7 : σ 7 = 5 := by revert h7; generalize σ 7 = x; fin_cases x <;> simp [RMul5_42]
    have s8 : σ 8 = 6 := by revert h8; generalize σ 8 = x; fin_cases x <;> simp [RMul5_42]
    have s9 : σ 9 = 9 := by revert h9; generalize σ 9 = x; fin_cases x <;> simp [RMul5_42]
    ext i; fin_cases i <;> simp [permMul5, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9]
  rw [Finset.sum_eq_single permMul5]
  · have hsign : Equiv.Perm.sign permMul5 = 1 := by decide
    rw [hsign]; simp [permMul5, RMul5_42, Fin.prod_univ_succ]
  · intro σ _ hne_σ
    have hz : (∏ i : Fin 10, RMul5_42 (σ i) i) = 0 := by
      by_contra hnz; exact hne_σ (hperm σ hnz)
    simp [hz]
  · intro h; exact absurd (Finset.mem_univ permMul5) h

private lemma det_RMul11_42 : RMul11_42.det = 1 := by
  rw [Matrix.det_apply']
  have hperm : ∀ σ : Equiv.Perm (Fin 10),
      (∏ i : Fin 10, RMul11_42 (σ i) i) ≠ 0 → σ = permMul11 := by
    intro σ hne
    have h0 : RMul11_42 (σ 0) 0 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 0) h)
    have h1 : RMul11_42 (σ 1) 1 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 1) h)
    have h2 : RMul11_42 (σ 2) 2 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 2) h)
    have h3 : RMul11_42 (σ 3) 3 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 3) h)
    have h4 : RMul11_42 (σ 4) 4 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 4) h)
    have h5 : RMul11_42 (σ 5) 5 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 5) h)
    have h6 : RMul11_42 (σ 6) 6 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 6) h)
    have h7 : RMul11_42 (σ 7) 7 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 7) h)
    have h8 : RMul11_42 (σ 8) 8 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 8) h)
    have h9 : RMul11_42 (σ 9) 9 ≠ 0 := fun h => hne (Finset.prod_eq_zero (Finset.mem_univ 9) h)
    have s0 : σ 0 = 0 := by revert h0; generalize σ 0 = x; fin_cases x <;> simp [RMul11_42]
    have s1 : σ 1 = 1 := by revert h1; generalize σ 1 = x; fin_cases x <;> simp [RMul11_42]
    have s2 : σ 2 = 2 := by revert h2; generalize σ 2 = x; fin_cases x <;> simp [RMul11_42]
    have s3 : σ 3 = 5 := by revert h3; generalize σ 3 = x; fin_cases x <;> simp [RMul11_42]
    have s4 : σ 4 = 6 := by revert h4; generalize σ 4 = x; fin_cases x <;> simp [RMul11_42]
    have s5 : σ 5 = 7 := by revert h5; generalize σ 5 = x; fin_cases x <;> simp [RMul11_42]
    have s6 : σ 6 = 8 := by revert h6; generalize σ 6 = x; fin_cases x <;> simp [RMul11_42]
    have s7 : σ 7 = 3 := by revert h7; generalize σ 7 = x; fin_cases x <;> simp [RMul11_42]
    have s8 : σ 8 = 4 := by revert h8; generalize σ 8 = x; fin_cases x <;> simp [RMul11_42]
    have s9 : σ 9 = 9 := by revert h9; generalize σ 9 = x; fin_cases x <;> simp [RMul11_42]
    ext i; fin_cases i <;> simp [permMul11, permMul5, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9]
  rw [Finset.sum_eq_single permMul11]
  · have hsign : Equiv.Perm.sign permMul11 = 1 := by decide
    rw [hsign]; simp [permMul11, permMul5, RMul11_42, Fin.prod_univ_succ]
  · intro σ _ hne_σ
    have hz : (∏ i : Fin 10, RMul11_42 (σ i) i) = 0 := by
      by_contra hnz; exact hne_σ (hperm σ hnz)
    simp [hz]
  · intro h; exact absurd (Finset.mem_univ permMul11) h

/-- **THEOREM 9 — `Z_42` OPERATORS ARE ORTHOGONAL WITH `det = +1` (ALL THREE LIVE IN `SO(10)`).** -/
theorem z42_so10_orth_and_det_one (k : ℕ) :
    (RAdd42 k)ᵀ * RAdd42 k = 1 ∧
    RMul5_42ᵀ * RMul5_42 = 1 ∧
    RMul11_42ᵀ * RMul11_42 = 1 ∧
    (RAdd42 k).det = 1 ∧
    RMul5_42.det = 1 ∧
    RMul11_42.det = 1 := by
  have hp2 : ((-1 : ℝ) ^ k) * ((-1 : ℝ) ^ k) = 1 := by rw [← mul_pow]; norm_num
  have hcs3 := Real.cos_sq_add_sin_sq ((k : ℝ) * th3_42)
  have hcs71 := Real.cos_sq_add_sin_sq ((k : ℝ) * th7_42)
  have hcs72 := Real.cos_sq_add_sin_sq (2 * (k : ℝ) * th7_42)
  have hcs73 := Real.cos_sq_add_sin_sq (3 * (k : ℝ) * th7_42)
  refine ⟨?_, ?_, ?_, ?_, det_RMul5_42, det_RMul11_42⟩
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, RAdd42_mulVec, RAdd42_transpose_mulVec, Matrix.one_mulVec]
    have hrot1 (a b c s : ℝ) : c * (c * a - s * b) + s * (s * a + c * b) = (c ^ 2 + s ^ 2) * a := by ring
    have hrot2 (a b c s : ℝ) : -s * (c * a - s * b) + c * (s * a + c * b) = (c ^ 2 + s ^ 2) * b := by ring
    ext i
    fin_cases i
    · simp only []; rw [← mul_assoc, hp2, one_mul]
    · simp only []; rw [hrot1, hcs3, one_mul]
    · simp only []; rw [hrot2, hcs3, one_mul]
    · simp only []; rw [hrot1, hcs71, one_mul]
    · simp only []; rw [hrot2, hcs71, one_mul]
    · simp only []; rw [hrot1, hcs72, one_mul]
    · simp only []; rw [hrot2, hcs72, one_mul]
    · simp only []; rw [hrot1, hcs73, one_mul]
    · simp only []; rw [hrot2, hcs73, one_mul]
    · simp only []; rw [← mul_assoc, hp2, one_mul]
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, RMul5_42_mulVec, RMul5_42_transpose_mulVec, Matrix.one_mulVec]
    ext i; fin_cases i <;> simp
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, RMul11_42_mulVec, RMul11_42_transpose_mulVec, Matrix.one_mulVec]
    ext i; fin_cases i <;> simp
  · rw [RAdd42_eq_prod]
    simp only [Matrix.det_mul, det_diag09_sign,
               det_givens10 ⟨1, by omega⟩ ⟨2, by omega⟩ (by decide),
               det_givens10 ⟨3, by omega⟩ ⟨4, by omega⟩ (by decide),
               det_givens10 ⟨5, by omega⟩ ⟨6, by omega⟩ (by decide),
               det_givens10 ⟨7, by omega⟩ ⟨8, by omega⟩ (by decide), mul_one]

/-- **THEOREM 10 — `Z_42` MULTIPLIERS COMMUTE AND SATISFY EXACT NON-ABELIAN AFFINE TWISTS.** -/
theorem z42_multipliers_commute_and_clash :
    RMul5_42 * RMul11_42 = RMul11_42 * RMul5_42 ∧
    RMul5_42 * RAdd42 1 = RAdd42 5 * RMul5_42 ∧
    RMul11_42 * RAdd42 1 = RAdd42 11 * RMul11_42 := by
  have hcos_5_3 : Real.cos (5 * th3_42) = Real.cos th3_42 := by
    have : 5 * th3_42 = -th3_42 + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th3_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  have hsin_5_3 : Real.sin (5 * th3_42) = -Real.sin th3_42 := by
    have : 5 * th3_42 = -th3_42 + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th3_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]
  have hcos_11_3 : Real.cos (11 * th3_42) = Real.cos th3_42 := by
    have : 11 * th3_42 = -th3_42 + ((4 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th3_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  have hsin_11_3 : Real.sin (11 * th3_42) = -Real.sin th3_42 := by
    have : 11 * th3_42 = -th3_42 + ((4 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th3_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]
  have hc5_1 : Real.cos (5 * th7_42) = Real.cos (2 * th7_42) := by
    have : 5 * th7_42 = -(2 * th7_42) + ((1 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  have hs5_1 : Real.sin (5 * th7_42) = -Real.sin (2 * th7_42) := by
    have : 5 * th7_42 = -(2 * th7_42) + ((1 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]
  have hc5_2 : Real.cos (2 * 5 * th7_42) = Real.cos (3 * th7_42) := by
    have : 2 * 5 * th7_42 = 3 * th7_42 + ((1 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi]
  have hs5_2 : Real.sin (2 * 5 * th7_42) = Real.sin (3 * th7_42) := by
    have : 2 * 5 * th7_42 = 3 * th7_42 + ((1 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi]
  have hc5_3 : Real.cos (3 * 5 * th7_42) = Real.cos th7_42 := by
    have : 3 * 5 * th7_42 = th7_42 + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi]
  have hs5_3 : Real.sin (3 * 5 * th7_42) = Real.sin th7_42 := by
    have : 3 * 5 * th7_42 = th7_42 + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi]
  have hc11_1 : Real.cos (11 * th7_42) = Real.cos (3 * th7_42) := by
    have : 11 * th7_42 = -(3 * th7_42) + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  have hs11_1 : Real.sin (11 * th7_42) = -Real.sin (3 * th7_42) := by
    have : 11 * th7_42 = -(3 * th7_42) + ((2 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]
  have hc11_2 : Real.cos (2 * 11 * th7_42) = Real.cos th7_42 := by
    have : 2 * 11 * th7_42 = th7_42 + ((3 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi]
  have hs11_2 : Real.sin (2 * 11 * th7_42) = Real.sin th7_42 := by
    have : 2 * 11 * th7_42 = th7_42 + ((3 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi]
  have hc11_3 : Real.cos (3 * 11 * th7_42) = Real.cos (2 * th7_42) := by
    have : 3 * 11 * th7_42 = -(2 * th7_42) + ((5 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  have hs11_3 : Real.sin (3 * 11 * th7_42) = -Real.sin (2 * th7_42) := by
    have : 3 * 11 * th7_42 = -(2 * th7_42) + ((5 : ℕ) : ℝ) * (2 * Real.pi) := by simp [th7_42]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]
  refine ⟨?_, ?_, ?_⟩
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
        RMul11_42_mulVec, RMul5_42_mulVec, RMul5_42_mulVec, RMul11_42_mulVec]
    ext i; fin_cases i <;> simp
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
        RAdd42_mulVec, RMul5_42_mulVec, RMul5_42_mulVec, RAdd42_mulVec]
    ext i
    fin_cases i <;>
      simp only [Nat.cast_one, Nat.cast_ofNat, one_mul, mul_one,
                 hcos_5_3, hsin_5_3, hc5_1, hs5_1, hc5_2, hs5_2, hc5_3, hs5_3] <;>
      ring
  · apply matrix_eq_of_mulVec; intro v
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
        RAdd42_mulVec, RMul11_42_mulVec, RMul11_42_mulVec, RAdd42_mulVec]
    ext i
    fin_cases i <;>
      simp only [Nat.cast_one, Nat.cast_ofNat, one_mul, mul_one,
                 hcos_11_3, hsin_11_3, hc11_1, hs11_1, hc11_2, hs11_2, hc11_3, hs11_3] <;>
      ring

private lemma cos_z7_sum (d : ℕ) (hd : d % 7 ≠ 0) :
    Real.cos (2 * Real.pi * (d : ℝ) / 7) +
    Real.cos (4 * Real.pi * (d : ℝ) / 7) +
    Real.cos (6 * Real.pi * (d : ℝ) / 7) = -(1 / 2 : ℝ) := by
  set θ : ℝ := 2 * Real.pi * (d : ℝ) / 7
  have h7θ : 7 * θ = 2 * Real.pi * (d : ℝ) := by simp [θ]; ring
  have hsin_ne : Real.sin (θ / 2) ≠ 0 := by
    intro h0
    rw [Real.sin_eq_zero_iff] at h0
    rcases h0 with ⟨k, hk⟩
    have hpi : 0 < Real.pi := Real.pi_pos
    have hkd : (k : ℝ) * 7 = (d : ℝ) := by
      have : (k : ℝ) * Real.pi = (d : ℝ) * Real.pi / 7 := by
        calc (k : ℝ) * Real.pi = θ / 2 := hk
          _ = (d : ℝ) * Real.pi / 7 := by simp [θ]; ring
      nlinarith
    have hk_nn : 0 ≤ k := by
      have : (0 : ℝ) ≤ (k : ℝ) * 7 := by rw [hkd]; exact Nat.cast_nonneg d
      have : (0 : ℝ) ≤ (k : ℝ) := by linarith
      exact_mod_cast this
    lift k to ℕ using hk_nn
    have hnat : k * 7 = d := by exact_mod_cast hkd
    have : d % 7 = 0 := by rw [← hnat]; exact Nat.mul_mod_left k 7
    exact hd this
  have htel : 2 * Real.sin (θ / 2) * ((1 / 2 : ℝ) + Real.cos θ + Real.cos (2 * θ) + Real.cos (3 * θ)) =
      Real.sin (7 * θ / 2) := by
    have h1 : 2 * Real.sin (θ / 2) * Real.cos θ =
        Real.sin (3 * θ / 2) - Real.sin (θ / 2) := by
      have ha : θ / 2 + θ = 3 * θ / 2 := by ring
      have hb : θ / 2 - θ = -(θ / 2) := by ring
      have hadd := Real.sin_add (θ / 2) θ
      have hsub := Real.sin_sub (θ / 2) θ
      rw [ha] at hadd; rw [hb, Real.sin_neg] at hsub
      linarith
    have h2 : 2 * Real.sin (θ / 2) * Real.cos (2 * θ) =
        Real.sin (5 * θ / 2) - Real.sin (3 * θ / 2) := by
      have ha : θ / 2 + 2 * θ = 5 * θ / 2 := by ring
      have hb : θ / 2 - 2 * θ = -(3 * θ / 2) := by ring
      have hadd := Real.sin_add (θ / 2) (2 * θ)
      have hsub := Real.sin_sub (θ / 2) (2 * θ)
      rw [ha] at hadd; rw [hb, Real.sin_neg] at hsub
      linarith
    have h3 : 2 * Real.sin (θ / 2) * Real.cos (3 * θ) =
        Real.sin (7 * θ / 2) - Real.sin (5 * θ / 2) := by
      have ha : θ / 2 + 3 * θ = 7 * θ / 2 := by ring
      have hb : θ / 2 - 3 * θ = -(5 * θ / 2) := by ring
      have hadd := Real.sin_add (θ / 2) (3 * θ)
      have hsub := Real.sin_sub (θ / 2) (3 * θ)
      rw [ha] at hadd; rw [hb, Real.sin_neg] at hsub
      linarith
    linarith
  have hsin7 : Real.sin (7 * θ / 2) = 0 := by
    have : 7 * θ / 2 = (d : ℝ) * Real.pi := by rw [h7θ]; ring
    rw [this, Real.sin_nat_mul_pi]
  have hzero : 2 * Real.sin (θ / 2) * ((1 / 2 : ℝ) + Real.cos θ + Real.cos (2 * θ) + Real.cos (3 * θ)) = 0 := by
    rw [htel, hsin7]
  have hsum := (mul_eq_zero.mp hzero).resolve_left (mul_ne_zero (by norm_num) hsin_ne)
  have h2θ : 2 * θ = 4 * Real.pi * (d : ℝ) / 7 := by simp [θ]; ring
  have h3θ : 3 * θ = 6 * Real.pi * (d : ℝ) / 7 := by simp [θ]; ring
  rw [← h2θ, ← h3θ]
  linarith

/-- **THEOREM 11b — SHARP MINIMAX SEPARATION `43/85 < 4/5` OF `Z_42` IN `S^9 ⊂ ℝ^{10}`.**
Every distinct pair `x ≠ y` in `Fin 42` has inner product `≤ 43 / 85 < 4 / 5` under `Q42`,
placing every planted `Z_42` lie strictly inside Theorem 5's CLR cauterization zone (`r = 5`). -/
theorem primorial42_minimax_cosine_43_div_85 :
    (∀ x y : Fin 42, x ≠ y → dot (Q42 x.1) (Q42 y.1) ≤ 43 / 85) ∧
    ((43 : ℝ) / 85 < 4 / 5) := by
  refine ⟨?_, by norm_num⟩
  have hs2 : Real.sqrt (21 / 85) ^ 2 = 21 / 85 := Real.sq_sqrt (by norm_num)
  have hs3 : Real.sqrt (28 / 85) ^ 2 = 28 / 85 := Real.sq_sqrt (by norm_num)
  have hs7 : Real.sqrt (12 / 85) ^ 2 = 12 / 85 := Real.sq_sqrt (by norm_num)
  intro x y hxy
  suffices hle : ∀ a b : Fin 42, a.1 < b.1 → dot (Q42 a.1) (Q42 b.1) ≤ 43 / 85 by
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hxy) with hlt | hgt
    · exact hle x y hlt
    · have hsym : dot (Q42 x.1) (Q42 y.1) = dot (Q42 y.1) (Q42 x.1) := by
        simp only [dot]; exact Finset.sum_congr rfl fun i _ => mul_comm _ _
      rw [hsym]; exact hle y x hgt
  intro a b hab
  set d : ℕ := b.1 - a.1
  have hd_pos : 0 < d := Nat.sub_pos_of_lt hab
  have hd_lt : d < 42 := by omega
  have hb_eq : (b.1 : ℝ) = (a.1 : ℝ) + (d : ℝ) := by
    have : b.1 = a.1 + d := by omega
    exact_mod_cast this
  have hdot_eq : dot (Q42 a.1) (Q42 b.1) =
      (21 / 85 : ℝ) * ((-1 : ℝ) ^ d) +
      (28 / 85 : ℝ) * Real.cos (2 * Real.pi * (d : ℝ) / 3) +
      (12 / 85 : ℝ) * (Real.cos (2 * Real.pi * (d : ℝ) / 7) +
                       Real.cos (4 * Real.pi * (d : ℝ) / 7) +
                       Real.cos (6 * Real.pi * (d : ℝ) / 7)) := by
    unfold dot
    rw [fin10_sum]
    simp only [Q42]
    have hp : ((-1 : ℝ) ^ a.1) * ((-1 : ℝ) ^ b.1) = (-1 : ℝ) ^ d := by
      have hb' : b.1 = a.1 + d := by omega
      rw [hb', pow_add, ← mul_assoc, ← mul_pow]; norm_num
    have hc3 : Real.cos ((a.1 : ℝ) * th3_42) * Real.cos ((b.1 : ℝ) * th3_42) +
        Real.sin ((a.1 : ℝ) * th3_42) * Real.sin ((b.1 : ℝ) * th3_42) =
        Real.cos (2 * Real.pi * (d : ℝ) / 3) := by
      rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; simp [th3_42, hb_eq]; ring
    have hc71 : Real.cos ((a.1 : ℝ) * th7_42) * Real.cos ((b.1 : ℝ) * th7_42) +
        Real.sin ((a.1 : ℝ) * th7_42) * Real.sin ((b.1 : ℝ) * th7_42) =
        Real.cos (2 * Real.pi * (d : ℝ) / 7) := by
      rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; simp [th7_42, hb_eq]; ring
    have hc72 : Real.cos (2 * (a.1 : ℝ) * th7_42) * Real.cos (2 * (b.1 : ℝ) * th7_42) +
        Real.sin (2 * (a.1 : ℝ) * th7_42) * Real.sin (2 * (b.1 : ℝ) * th7_42) =
        Real.cos (4 * Real.pi * (d : ℝ) / 7) := by
      rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; simp [th7_42, hb_eq]; ring
    have hc73 : Real.cos (3 * (a.1 : ℝ) * th7_42) * Real.cos (3 * (b.1 : ℝ) * th7_42) +
        Real.sin (3 * (a.1 : ℝ) * th7_42) * Real.sin (3 * (b.1 : ℝ) * th7_42) =
        Real.cos (6 * Real.pi * (d : ℝ) / 7) := by
      rw [← Real.cos_sub, ← Real.cos_neg]; congr 1; simp [th7_42, hb_eq]; ring
    calc
      Real.sqrt (21 / 85) * (-1) ^ a.1 * (Real.sqrt (21 / 85) * (-1) ^ b.1) +
      Real.sqrt (28 / 85) * Real.cos ((a.1 : ℝ) * th3_42) * (Real.sqrt (28 / 85) * Real.cos ((b.1 : ℝ) * th3_42)) +
      Real.sqrt (28 / 85) * Real.sin ((a.1 : ℝ) * th3_42) * (Real.sqrt (28 / 85) * Real.sin ((b.1 : ℝ) * th3_42)) +
      Real.sqrt (12 / 85) * Real.cos ((a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos ((b.1 : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin ((a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin ((b.1 : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.cos (2 * (a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos (2 * (b.1 : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin (2 * (a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin (2 * (b.1 : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.cos (3 * (a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos (3 * (b.1 : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin (3 * (a.1 : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin (3 * (b.1 : ℝ) * th7_42)) +
      0 * 0
        = Real.sqrt (21 / 85) ^ 2 * ((-1) ^ a.1 * (-1) ^ b.1) +
          Real.sqrt (28 / 85) ^ 2 * (Real.cos ((a.1 : ℝ) * th3_42) * Real.cos ((b.1 : ℝ) * th3_42) +
            Real.sin ((a.1 : ℝ) * th3_42) * Real.sin ((b.1 : ℝ) * th3_42)) +
          Real.sqrt (12 / 85) ^ 2 * (
            (Real.cos ((a.1 : ℝ) * th7_42) * Real.cos ((b.1 : ℝ) * th7_42) +
             Real.sin ((a.1 : ℝ) * th7_42) * Real.sin ((b.1 : ℝ) * th7_42)) +
            (Real.cos (2 * (a.1 : ℝ) * th7_42) * Real.cos (2 * (b.1 : ℝ) * th7_42) +
             Real.sin (2 * (a.1 : ℝ) * th7_42) * Real.sin (2 * (b.1 : ℝ) * th7_42)) +
            (Real.cos (3 * (a.1 : ℝ) * th7_42) * Real.cos (3 * (b.1 : ℝ) * th7_42) +
             Real.sin (3 * (a.1 : ℝ) * th7_42) * Real.sin (3 * (b.1 : ℝ) * th7_42))) := by ring
      _ = _ := by rw [hs2, hs3, hs7, hp, hc3, hc71, hc72, hc73]
  rw [hdot_eq]
  have h2_le : (-1 : ℝ) ^ d ≤ 1 := by
    rcases Nat.even_or_odd d with ⟨k, hk⟩ | ⟨k, hk⟩
    · rw [hk, ← two_mul, pow_mul]; norm_num
    · rw [hk, pow_add, pow_mul]; norm_num
  have h3_le : Real.cos (2 * Real.pi * (d : ℝ) / 3) ≤ 1 := Real.cos_le_one _
  have h7_le : Real.cos (2 * Real.pi * (d : ℝ) / 7) +
      Real.cos (4 * Real.pi * (d : ℝ) / 7) +
      Real.cos (6 * Real.pi * (d : ℝ) / 7) ≤ 3 := by
    linarith [Real.cos_le_one (2 * Real.pi * (d : ℝ) / 7),
              Real.cos_le_one (4 * Real.pi * (d : ℝ) / 7),
              Real.cos_le_one (6 * Real.pi * (d : ℝ) / 7)]
  by_cases h2 : d % 2 ≠ 0
  · have hodd : (-1 : ℝ) ^ d = -1 := by
      obtain ⟨k, hk⟩ : Odd d := Nat.odd_iff.mpr (by omega)
      rw [hk, pow_add, pow_mul]; norm_num
    rw [hodd]; linarith
  · by_cases h3 : d % 3 ≠ 0
    · rw [cos_z3_val d h3]; linarith
    · have h7 : d % 7 ≠ 0 := by omega
      rw [cos_z7_sum d h7]; linarith

set_option maxHeartbeats 800000 in
/-- **THEOREM 11 — EXACT UNIT-SPHERE TRANSPORT OF `Q42` UNDER `RAdd42`, `RMul5_42`, `RMul11_42`.** -/
theorem z42_unit_and_exact_transport (x k : ℕ) :
    normSq (Q42 x) = 1 ∧
    RAdd42 k *ᵥ Q42 x = Q42 (x + k) ∧
    RMul5_42 *ᵥ Q42 x = Q42 (5 * x) ∧
    RMul11_42 *ᵥ Q42 x = Q42 (11 * x) := by
  have hs2 : Real.sqrt (21 / 85) ^ 2 = 21 / 85 := Real.sq_sqrt (by norm_num)
  have hs3 : Real.sqrt (28 / 85) ^ 2 = 28 / 85 := Real.sq_sqrt (by norm_num)
  have hs7 : Real.sqrt (12 / 85) ^ 2 = 12 / 85 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold normSq dot
    rw [fin10_sum]
    simp only [Q42]
    have hp : ((-1 : ℝ) ^ x) * ((-1 : ℝ) ^ x) = 1 := by rw [← mul_pow]; norm_num
    have h1 := Real.cos_sq_add_sin_sq ((x : ℝ) * th3_42)
    have h2 := Real.cos_sq_add_sin_sq ((x : ℝ) * th7_42)
    have h3 := Real.cos_sq_add_sin_sq (2 * (x : ℝ) * th7_42)
    have h4 := Real.cos_sq_add_sin_sq (3 * (x : ℝ) * th7_42)
    calc
      Real.sqrt (21 / 85) * (-1) ^ x * (Real.sqrt (21 / 85) * (-1) ^ x) +
      Real.sqrt (28 / 85) * Real.cos ((x : ℝ) * th3_42) * (Real.sqrt (28 / 85) * Real.cos ((x : ℝ) * th3_42)) +
      Real.sqrt (28 / 85) * Real.sin ((x : ℝ) * th3_42) * (Real.sqrt (28 / 85) * Real.sin ((x : ℝ) * th3_42)) +
      Real.sqrt (12 / 85) * Real.cos ((x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos ((x : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin ((x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin ((x : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.cos (2 * (x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos (2 * (x : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin (2 * (x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin (2 * (x : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.cos (3 * (x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.cos (3 * (x : ℝ) * th7_42)) +
      Real.sqrt (12 / 85) * Real.sin (3 * (x : ℝ) * th7_42) * (Real.sqrt (12 / 85) * Real.sin (3 * (x : ℝ) * th7_42)) +
      0 * 0
        = Real.sqrt (21 / 85) ^ 2 * ((-1) ^ x * (-1) ^ x) +
          Real.sqrt (28 / 85) ^ 2 * (Real.cos ((x : ℝ) * th3_42) ^ 2 + Real.sin ((x : ℝ) * th3_42) ^ 2) +
          Real.sqrt (12 / 85) ^ 2 * (Real.cos ((x : ℝ) * th7_42) ^ 2 + Real.sin ((x : ℝ) * th7_42) ^ 2) +
          Real.sqrt (12 / 85) ^ 2 * (Real.cos (2 * (x : ℝ) * th7_42) ^ 2 + Real.sin (2 * (x : ℝ) * th7_42) ^ 2) +
          Real.sqrt (12 / 85) ^ 2 * (Real.cos (3 * (x : ℝ) * th7_42) ^ 2 + Real.sin (3 * (x : ℝ) * th7_42) ^ 2) := by ring
      _ = 1 := by rw [hs2, hs3, hs7, hp, h1, h2, h3, h4]; norm_num
  · ext i
    simp only [Matrix.mulVec, dotProduct]
    rw [fin10_sum]
    fin_cases i <;>
      simp only [RAdd42, Q42, Matrix.of_apply, zero_mul, mul_zero, add_zero, zero_add,
                 Nat.cast_add, pow_add]
    · ring
    · have : ((x : ℝ) + (k : ℝ)) * th3_42 = (k : ℝ) * th3_42 + (x : ℝ) * th3_42 := by ring
      rw [this, Real.cos_add]; ring
    · have : ((x : ℝ) + (k : ℝ)) * th3_42 = (k : ℝ) * th3_42 + (x : ℝ) * th3_42 := by ring
      rw [this, Real.sin_add]; ring
    · have : ((x : ℝ) + (k : ℝ)) * th7_42 = (k : ℝ) * th7_42 + (x : ℝ) * th7_42 := by ring
      rw [this, Real.cos_add]; ring
    · have : ((x : ℝ) + (k : ℝ)) * th7_42 = (k : ℝ) * th7_42 + (x : ℝ) * th7_42 := by ring
      rw [this, Real.sin_add]; ring
    · have : 2 * ((x : ℝ) + (k : ℝ)) * th7_42 = 2 * (k : ℝ) * th7_42 + 2 * (x : ℝ) * th7_42 := by ring
      rw [this, Real.cos_add]; ring
    · have : 2 * ((x : ℝ) + (k : ℝ)) * th7_42 = 2 * (k : ℝ) * th7_42 + 2 * (x : ℝ) * th7_42 := by ring
      rw [this, Real.sin_add]; ring
    · have : 3 * ((x : ℝ) + (k : ℝ)) * th7_42 = 3 * (k : ℝ) * th7_42 + 3 * (x : ℝ) * th7_42 := by ring
      rw [this, Real.cos_add]; ring
    · have : 3 * ((x : ℝ) + (k : ℝ)) * th7_42 = 3 * (k : ℝ) * th7_42 + 3 * (x : ℝ) * th7_42 := by ring
      rw [this, Real.sin_add]; ring
  · ext i
    simp only [Matrix.mulVec, dotProduct]
    rw [fin10_sum]
    fin_cases i <;>
      simp only [RMul5_42, Q42, Matrix.of_apply, zero_mul, mul_zero, add_zero, zero_add,
                 one_mul, neg_mul, Nat.cast_mul, Nat.cast_ofNat]
    · rw [pow_mul]; norm_num
    · have : 5 * (x : ℝ) * th3_42 = -((x : ℝ) * th3_42) + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th3_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
    · have : 5 * (x : ℝ) * th3_42 = -((x : ℝ) * th3_42) + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th3_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]; ring
    · have : 5 * (x : ℝ) * th7_42 = -(2 * (x : ℝ) * th7_42) + (x : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
    · have : 5 * (x : ℝ) * th7_42 = -(2 * (x : ℝ) * th7_42) + (x : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]; ring
    · have : 2 * (5 * (x : ℝ)) * th7_42 = 3 * (x : ℝ) * th7_42 + (x : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi]
    · have : 2 * (5 * (x : ℝ)) * th7_42 = 3 * (x : ℝ) * th7_42 + (x : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi]
    · have : 3 * (5 * (x : ℝ)) * th7_42 = (x : ℝ) * th7_42 + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi]
    · have : 3 * (5 * (x : ℝ)) * th7_42 = (x : ℝ) * th7_42 + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi]
  · ext i
    simp only [Matrix.mulVec, dotProduct]
    rw [fin10_sum]
    fin_cases i <;>
      simp only [RMul11_42, Q42, Matrix.of_apply, zero_mul, mul_zero, add_zero, zero_add,
                 one_mul, neg_mul, Nat.cast_mul, Nat.cast_ofNat]
    · rw [pow_mul]; norm_num
    · have : 11 * (x : ℝ) * th3_42 = -((x : ℝ) * th3_42) + ((4 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th3_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
    · have : 11 * (x : ℝ) * th3_42 = -((x : ℝ) * th3_42) + ((4 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th3_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]; ring
    · have : 11 * (x : ℝ) * th7_42 = -(3 * (x : ℝ) * th7_42) + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
    · have : 11 * (x : ℝ) * th7_42 = -(3 * (x : ℝ) * th7_42) + ((2 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]; ring
    · have : 2 * (11 * (x : ℝ)) * th7_42 = (x : ℝ) * th7_42 + ((3 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi]
    · have : 2 * (11 * (x : ℝ)) * th7_42 = (x : ℝ) * th7_42 + ((3 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi]
    · have : 3 * (11 * (x : ℝ)) * th7_42 = -(2 * (x : ℝ) * th7_42) + ((5 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
    · have : 3 * (11 * (x : ℝ)) * th7_42 = -(2 * (x : ℝ) * th7_42) + ((5 * x : ℕ) : ℝ) * (2 * Real.pi) := by
        simp [th7_42]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_neg]; ring

/-! ## Section 4: Exact Coupled Adelic First Law (`Aff+(ℝ) × SO(D)` with Shared Living Bonds) -/

/-- Exact conformal kernel `c(σ, d²) = (σ² - d²) / (σ² + d²)`. -/
def confKernel (σ d2 : ℝ) : ℝ := (σ ^ 2 - d2) / (σ ^ 2 + d2)

def confKernelSigmaDeriv (σ d2 : ℝ) : ℝ := 4 * σ * d2 / (σ ^ 2 + d2) ^ 2

def sl2Dx {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (x : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * x (edges e).dst -
  Real.exp (lam (edges e).op / 2) * x (edges e).src - bt (edges e).op

def sl2Dy {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (y : Fin N → ℝ) (lam : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * y (edges e).dst -
  Real.exp (lam (edges e).op / 2) * y (edges e).src

def sl2D2 {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  (sl2Dx edges x lam bt e) ^ 2 + (sl2Dy edges y lam e) ^ 2

def sl2Align {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  confKernel σ (sl2D2 edges x y lam bt e)

def sl2FreeCapital {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (r σ γ₁ γ_v γ_y τ β : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, (K e * sl2Align edges σ x y lam bt e - clrCost r (K e))) -
  (γ₁ / 2) * (∑ i : Fin N, x i) ^ 2 -
  (γ_v / 4) * ((∑ i : Fin N, x i ^ 2) / (N : ℝ) - 1) ^ 2 -
  (γ_y / 2) * (∑ i : Fin N, y i ^ 2) -
  τ * ∑ i : Fin N, Real.log ((∑ j : Fin N, Real.exp (-β * ((x i - x j) ^ 2 + (y i - y j) ^ 2))) / (N : ℝ))

/-- Coupled Adelic Free Coherence Capital `F_adelic = F_ar(σ) + F_fi(γ_d_eq)` sharing living bonds `K_sh`
across `sh_edges` (`Fin E_sh`) while carrying place-specific bonds `K_ar` and `K_fi`. -/
def adelicFreeCapital {N D M_ar M_fi E_sh E_ar E_fi : ℕ}
    (sh_ar : Fin E_sh → RelEdge N M_ar) (ar_only : Fin E_ar → RelEdge N M_ar)
    (sh_fi : Fin E_sh → RelEdge N M_fi) (fi_only : Fin E_fi → RelEdge N M_fi)
    (r σ γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_ar → ℝ)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_fi → Matrix (Fin D) (Fin D) ℝ)
    (K_sh : Fin E_sh → ℝ) (K_ar : Fin E_ar → ℝ) (K_fi : Fin E_fi → ℝ) : ℝ :=
  sl2FreeCapital (Fin.append sh_ar ar_only) r σ γ₁_a γ_v γ_y τ_a β_a x y lam bt (Fin.append K_sh K_ar) +
  faithfulGaugeCapital (Fin.append sh_fi fi_only) r γ₁_f γ₂_f γ_d_eq β_f Q R (Fin.append K_sh K_fi)

/-- Exact shared-bond alignment average `c_sh = (c_ar + c_fi) / 2` satisfies `|c_sh| ≤ 1`. -/
theorem adelic_shared_align_abs_le_one {c_ar c_fi : ℝ} (ha : |c_ar| ≤ 1) (hf : |c_fi| ≤ 1) :
    |(c_ar + c_fi) / 2| ≤ 1 := by
  rw [abs_le] at ha hf ⊢
  constructor <;> linarith

/-- **THEOREM 12 — EXACT COUPLED ADELIC FIRST LAW (POINTWISE WITH SHARED LIVING BONDS `K_sh`).**
Given the exact geometric derivatives of the Archimedean sector (`D_ar + Ẇ_σ`) and finite-place
sector (`D_fi`, with zero compact work `Ẇ_fi ≡ 0` at constant autonomous `γ_d_eq`) at fixed `K`,
driving shared bonds by `K̇_sh = η_K [R₀(K_sh) · ((c_ar + c_fi)/2) - 2 K_sh / r]` and place-specific
bonds by their respective CLR drifts yields the exact coupled first law:
  `dF_adelic/dt = D_ar + D_fi + 2 ∑_{sh} η_K R₀(K_sh)(Φ'_r(K_sh) - c_sh)² + D_ar_K + D_fi_K + Ẇ_σ ≥ Ẇ_σ`. -/
theorem adelic_coupled_first_law_pointwise {N D M_ar M_fi E_sh E_ar E_fi : ℕ}
    (sh_ar : Fin E_sh → RelEdge N M_ar) (ar_only : Fin E_ar → RelEdge N M_ar)
    (sh_fi : Fin E_sh → RelEdge N M_fi) (fi_only : Fin E_fi → RelEdge N M_fi)
    (r η_K γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f : ℝ)
    (hr : 0 < r) (hηK : 0 ≤ η_K)
    (σ : ℝ → ℝ) (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_ar → ℝ)
    (Q : ℝ → Fin N → Fin D → ℝ) (R : ℝ → Fin M_fi → Matrix (Fin D) (Fin D) ℝ)
    (K_sh : ℝ → Fin E_sh → ℝ) (K_ar : ℝ → Fin E_ar → ℝ) (K_fi : ℝ → Fin E_fi → ℝ)
    (D_ar D_fi W_sigma : ℝ) (t : ℝ)
    (hDar : 0 ≤ D_ar) (hDfi : 0 ≤ D_fi)
    (hKsh_pos : ∀ e, 0 < K_sh t e) (hKar_pos : ∀ e, 0 < K_ar t e) (hKfi_pos : ∀ e, 0 < K_fi t e)
    (hF_ar_fixed : HasDerivAt
      (fun s => sl2FreeCapital (Fin.append sh_ar ar_only) r (σ s) γ₁_a γ_v γ_y τ_a β_a
        (x s) (y s) (lam s) (bt s) (Fin.append (K_sh t) (K_ar t)))
      (D_ar + W_sigma) t)
    (hF_fi_fixed : HasDerivAt
      (fun s => faithfulGaugeCapital (Fin.append sh_fi fi_only) r γ₁_f γ₂_f γ_d_eq β_f
        (Q s) (R s) (Fin.append (K_sh t) (K_fi t)))
      D_fi t)
    (hc_ar_sh_cont : ∀ e, ContinuousAt (fun s => sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e) t)
    (hc_ar_cont : ∀ e, ContinuousAt (fun s => sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e) t)
    (hc_fi_sh_cont : ∀ e, ContinuousAt (fun s => edgeAlign sh_fi (Q s) (R s) e) t)
    (hc_fi_cont : ∀ e, ContinuousAt (fun s => edgeAlign fi_only (Q s) (R s) e) t)
    (hKsh : ∀ e, HasDerivAt (fun s => K_sh s e)
      (clrDrift η_K r ((sl2Align sh_ar (σ t) (x t) (y t) (lam t) (bt t) e +
                        edgeAlign sh_fi (Q t) (R t) e) / 2) (K_sh t e)) t)
    (hKar : ∀ e, HasDerivAt (fun s => K_ar s e)
      (clrDrift η_K r (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e) (K_ar t e)) t)
    (hKfi : ∀ e, HasDerivAt (fun s => K_fi s e)
      (clrDrift η_K r (edgeAlign fi_only (Q t) (R t) e) (K_fi t e)) t) :
    let c_sh := fun e => (sl2Align sh_ar (σ t) (x t) (y t) (lam t) (bt t) e + edgeAlign sh_fi (Q t) (R t) e) / 2
    let D_sh := 2 * ∑ e : Fin E_sh, clrMobility η_K (K_sh t e) * (clrCostSlope r (K_sh t e) - c_sh e) ^ 2
    let D_arK := ∑ e : Fin E_ar, clrMobility η_K (K_ar t e) *
      (clrCostSlope r (K_ar t e) - sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e) ^ 2
    let D_fiK := ∑ e : Fin E_fi, clrMobility η_K (K_fi t e) *
      (clrCostSlope r (K_fi t e) - edgeAlign fi_only (Q t) (R t) e) ^ 2
    HasDerivAt (fun s => adelicFreeCapital sh_ar ar_only sh_fi fi_only
      r (σ s) γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f
      (x s) (y s) (lam s) (bt s) (Q s) (R s) (K_sh s) (K_ar s) (K_fi s))
      (D_ar + D_fi + D_sh + D_arK + D_fiK + W_sigma) t ∧
    W_sigma ≤ D_ar + D_fi + D_sh + D_arK + D_fiK + W_sigma := by
  intro c_sh D_sh D_arK D_fiK
  -- Helper: derivative of (K(s) - K(t)) * c(s) - (clrCost r (K(s)) - clrCost r (K(t))) at t
  have hterm : ∀ (Kf cf : ℝ → ℝ) (dK : ℝ),
      0 < Kf t → ContinuousAt cf t → HasDerivAt Kf dK t →
      HasDerivAt (fun s => (Kf s - Kf t) * cf s - (clrCost r (Kf s) - clrCost r (Kf t)))
        (dK * (cf t - clrCostSlope r (Kf t))) t := by
    intro Kf cf dK hKp hcc hKd
    have h1 : HasDerivAt (fun s => (Kf s - Kf t) * cf s) (dK * cf t) t := by
      rw [hasDerivAt_iff_tendsto_slope_zero]
      have hslope_K := hasDerivAt_iff_tendsto_slope_zero.mp hKd
      have h0 : (Kf t - Kf t) * cf t = 0 := by simp
      have hlim : Filter.Tendsto (fun h : ℝ => (h⁻¹ • (Kf (t + h) - Kf t)) * cf (t + h))
          (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds (dK * cf t)) := by
        refine hslope_K.mul ?_
        have hshift : Filter.Tendsto (fun h : ℝ => t + h) (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds t) := by
          have : Filter.Tendsto (fun h : ℝ => t + h) (nhds 0) (nhds (t + 0)) :=
            tendsto_const_nhds.add Filter.tendsto_id
          rw [add_zero] at this
          exact this.mono_left nhdsWithin_le_nhds
        exact hcc.tendsto.comp hshift
      refine hlim.congr' (Filter.Eventually.of_forall fun h => ?_)
      simp only [smul_eq_mul, h0, sub_zero]
      ring
    have h2 : HasDerivAt (fun s => clrCost r (Kf s) - clrCost r (Kf t))
        (clrCostSlope r (Kf t) * dK) t := by
      have hc := (clrCost_hasDerivAt r (Kf t) hKp).comp t hKd
      exact hc.sub_const _
    convert h1.sub h2 using 1
    ring
  -- Express F_adelic(s) = F_ar_fixed(s) + F_fi_fixed(s) + bond_diffs(s)
  have hdiff_sh_ar : HasDerivAt
      (fun s => ∑ e : Fin E_sh,
        ((K_sh s e - K_sh t e) * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e -
         (clrCost r (K_sh s e) - clrCost r (K_sh t e))))
      (∑ e : Fin E_sh, clrDrift η_K r (c_sh e) (K_sh t e) *
        (sl2Align sh_ar (σ t) (x t) (y t) (lam t) (bt t) e - clrCostSlope r (K_sh t e))) t :=
    HasDerivAt.fun_sum fun e _ => hterm _ _ _ (hKsh_pos e) (hc_ar_sh_cont e) (hKsh e)
  have hdiff_sh_fi : HasDerivAt
      (fun s => ∑ e : Fin E_sh,
        ((K_sh s e - K_sh t e) * edgeAlign sh_fi (Q s) (R s) e -
         (clrCost r (K_sh s e) - clrCost r (K_sh t e))))
      (∑ e : Fin E_sh, clrDrift η_K r (c_sh e) (K_sh t e) *
        (edgeAlign sh_fi (Q t) (R t) e - clrCostSlope r (K_sh t e))) t :=
    HasDerivAt.fun_sum fun e _ => hterm _ _ _ (hKsh_pos e) (hc_fi_sh_cont e) (hKsh e)
  have hdiff_ar : HasDerivAt
      (fun s => ∑ e : Fin E_ar,
        ((K_ar s e - K_ar t e) * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e -
         (clrCost r (K_ar s e) - clrCost r (K_ar t e))))
      (∑ e : Fin E_ar, clrDrift η_K r (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e) (K_ar t e) *
        (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e - clrCostSlope r (K_ar t e))) t :=
    HasDerivAt.fun_sum fun e _ => hterm _ _ _ (hKar_pos e) (hc_ar_cont e) (hKar e)
  have hdiff_fi : HasDerivAt
      (fun s => ∑ e : Fin E_fi,
        ((K_fi s e - K_fi t e) * edgeAlign fi_only (Q s) (R s) e -
         (clrCost r (K_fi s e) - clrCost r (K_fi t e))))
      (∑ e : Fin E_fi, clrDrift η_K r (edgeAlign fi_only (Q t) (R t) e) (K_fi t e) *
        (edgeAlign fi_only (Q t) (R t) e - clrCostSlope r (K_fi t e))) t :=
    HasDerivAt.fun_sum fun e _ => hterm _ _ _ (hKfi_pos e) (hc_fi_cont e) (hKfi e)
  have hsum_all := (((hF_ar_fixed.add hF_fi_fixed).add (hdiff_sh_ar.add hdiff_sh_fi)).add (hdiff_ar.add hdiff_fi))
  -- Identify the function with adelicFreeCapital
  have hfun_eq : (fun s =>
      (sl2FreeCapital (Fin.append sh_ar ar_only) r (σ s) γ₁_a γ_v γ_y τ_a β_a
        (x s) (y s) (lam s) (bt s) (Fin.append (K_sh t) (K_ar t)) +
       faithfulGaugeCapital (Fin.append sh_fi fi_only) r γ₁_f γ₂_f γ_d_eq β_f
        (Q s) (R s) (Fin.append (K_sh t) (K_fi t))) +
      ((∑ e : Fin E_sh,
          ((K_sh s e - K_sh t e) * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e -
           (clrCost r (K_sh s e) - clrCost r (K_sh t e)))) +
       (∑ e : Fin E_sh,
          ((K_sh s e - K_sh t e) * edgeAlign sh_fi (Q s) (R s) e -
           (clrCost r (K_sh s e) - clrCost r (K_sh t e))))) +
      ((∑ e : Fin E_ar,
          ((K_ar s e - K_ar t e) * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e -
           (clrCost r (K_ar s e) - clrCost r (K_ar t e)))) +
       (∑ e : Fin E_fi,
          ((K_fi s e - K_fi t e) * edgeAlign fi_only (Q s) (R s) e -
           (clrCost r (K_fi s e) - clrCost r (K_fi t e)))))) =
      (fun s => adelicFreeCapital sh_ar ar_only sh_fi fi_only
        r (σ s) γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f
        (x s) (y s) (lam s) (bt s) (Q s) (R s) (K_sh s) (K_ar s) (K_fi s)) := by
    ext s
    unfold adelicFreeCapital sl2FreeCapital faithfulGaugeCapital
    have hsp_ar : ∀ (K1 : Fin E_sh → ℝ) (K2 : Fin E_ar → ℝ),
        (∑ e : Fin (E_sh + E_ar),
          (Fin.append K1 K2 e * sl2Align (Fin.append sh_ar ar_only) (σ s) (x s) (y s) (lam s) (bt s) e -
           clrCost r (Fin.append K1 K2 e))) =
        (∑ e : Fin E_sh, (K1 e * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K1 e))) +
        (∑ e : Fin E_ar, (K2 e * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K2 e))) := by
      intro K1 K2
      rw [Fin.sum_univ_add]
      congr 1 <;> refine Finset.sum_congr rfl fun e _ => ?_
      · simp [Fin.append_left, sl2Align, sl2D2, sl2Dx, sl2Dy]
      · simp [Fin.append_right, sl2Align, sl2D2, sl2Dx, sl2Dy]
    have hsp_fi : ∀ (K1 : Fin E_sh → ℝ) (K2 : Fin E_fi → ℝ),
        (∑ e : Fin (E_sh + E_fi),
          (Fin.append K1 K2 e * edgeAlign (Fin.append sh_fi fi_only) (Q s) (R s) e -
           clrCost r (Fin.append K1 K2 e))) =
        (∑ e : Fin E_sh, (K1 e * edgeAlign sh_fi (Q s) (R s) e - clrCost r (K1 e))) +
        (∑ e : Fin E_fi, (K2 e * edgeAlign fi_only (Q s) (R s) e - clrCost r (K2 e))) := by
      intro K1 K2
      rw [Fin.sum_univ_add]
      congr 1 <;> refine Finset.sum_congr rfl fun e _ => ?_
      · simp [Fin.append_left, edgeAlign]
      · simp [Fin.append_right, edgeAlign]
    rw [hsp_ar (K_sh t) (K_ar t), hsp_ar (K_sh s) (K_ar s),
        hsp_fi (K_sh t) (K_fi t), hsp_fi (K_sh s) (K_fi s)]
    have hsh1 : (∑ e : Fin E_sh, (K_sh t e * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K_sh t e))) +
        (∑ e : Fin E_sh, ((K_sh s e - K_sh t e) * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e -
          (clrCost r (K_sh s e) - clrCost r (K_sh t e)))) =
        ∑ e : Fin E_sh, (K_sh s e * sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K_sh s e)) := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun e _ => by ring
    have hsh2 : (∑ e : Fin E_sh, (K_sh t e * edgeAlign sh_fi (Q s) (R s) e - clrCost r (K_sh t e))) +
        (∑ e : Fin E_sh, ((K_sh s e - K_sh t e) * edgeAlign sh_fi (Q s) (R s) e -
          (clrCost r (K_sh s e) - clrCost r (K_sh t e)))) =
        ∑ e : Fin E_sh, (K_sh s e * edgeAlign sh_fi (Q s) (R s) e - clrCost r (K_sh s e)) := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun e _ => by ring
    have har1 : (∑ e : Fin E_ar, (K_ar t e * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K_ar t e))) +
        (∑ e : Fin E_ar, ((K_ar s e - K_ar t e) * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e -
          (clrCost r (K_ar s e) - clrCost r (K_ar t e)))) =
        ∑ e : Fin E_ar, (K_ar s e * sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e - clrCost r (K_ar s e)) := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun e _ => by ring
    have hfi1 : (∑ e : Fin E_fi, (K_fi t e * edgeAlign fi_only (Q s) (R s) e - clrCost r (K_fi t e))) +
        (∑ e : Fin E_fi, ((K_fi s e - K_fi t e) * edgeAlign fi_only (Q s) (R s) e -
          (clrCost r (K_fi s e) - clrCost r (K_fi t e)))) =
        ∑ e : Fin E_fi, (K_fi s e * edgeAlign fi_only (Q s) (R s) e - clrCost r (K_fi s e)) := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun e _ => by ring
    linarith
  -- Identify the derivative value with D_ar + D_fi + D_sh + D_arK + D_fiK + W_sigma
  have hsh_deriv :
      (∑ e : Fin E_sh, clrDrift η_K r (c_sh e) (K_sh t e) *
        (sl2Align sh_ar (σ t) (x t) (y t) (lam t) (bt t) e - clrCostSlope r (K_sh t e))) +
      (∑ e : Fin E_sh, clrDrift η_K r (c_sh e) (K_sh t e) *
        (edgeAlign sh_fi (Q t) (R t) e - clrCostSlope r (K_sh t e))) = D_sh := by
    rw [← Finset.sum_add_distrib]
    simp only [D_sh, Finset.mul_sum]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (c_sh e) (K_sh t e) (hKsh_pos e) hr.ne']
    simp only [c_sh]
    ring
  have har_deriv :
      (∑ e : Fin E_ar, clrDrift η_K r (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e) (K_ar t e) *
        (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e - clrCostSlope r (K_ar t e))) = D_arK := by
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r _ (K_ar t e) (hKar_pos e) hr.ne']
    ring
  have hfi_deriv :
      (∑ e : Fin E_fi, clrDrift η_K r (edgeAlign fi_only (Q t) (R t) e) (K_fi t e) *
        (edgeAlign fi_only (Q t) (R t) e - clrCostSlope r (K_fi t e))) = D_fiK := by
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r _ (K_fi t e) (hKfi_pos e) hr.ne']
    ring
  have hderiv_final : HasDerivAt
      (fun s => adelicFreeCapital sh_ar ar_only sh_fi fi_only
        r (σ s) γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f
        (x s) (y s) (lam s) (bt s) (Q s) (R s) (K_sh s) (K_ar s) (K_fi s))
      (D_ar + D_fi + D_sh + D_arK + D_fiK + W_sigma) t := by
    rw [← hfun_eq]
    convert hsum_all using 1
    rw [hsh_deriv, har_deriv, hfi_deriv]
    ring
  have hDsh_nn : 0 ≤ D_sh := by
    refine mul_nonneg (by norm_num) (Finset.sum_nonneg fun e _ => ?_)
    exact mul_nonneg (clrMobility_nonneg η_K (K_sh t e) hηK (hKsh_pos e)) (sq_nonneg _)
  have hDarK_nn : 0 ≤ D_arK := Finset.sum_nonneg fun e _ =>
    mul_nonneg (clrMobility_nonneg η_K (K_ar t e) hηK (hKar_pos e)) (sq_nonneg _)
  have hDfiK_nn : 0 ≤ D_fiK := Finset.sum_nonneg fun e _ =>
    mul_nonneg (clrMobility_nonneg η_K (K_fi t e) hηK (hKfi_pos e)) (sq_nonneg _)
  exact ⟨hderiv_final, by linarith⟩

/-- **THEOREM 13 — ADELIC INTERVAL BOND POSITIVITY & POST-COOLING AUTONOMOUS ASCENT.**
Under bounded nonnegative mobility schedule `0 ≤ η_K(t) ≤ η_max`, all three bond sectors
`K_sh, K_ar, K_fi` remain strictly positive across `[0, T]` with zero clamps (because `|c_sh| ≤ 1`,
`|c_ar| ≤ 1`, `|c_fi| ≤ 1`), and once `σ(t)` settles (`W_sigma = 0` on `[T_cool, T]`), the entire
coupled Adelic free capital `F_adelic` is nondecreasing (`MonotoneOn`) on `[T_cool, T]`. -/
theorem adelic_coupled_interval_pos_and_post_cool_ascent {N D M_ar M_fi E_sh E_ar E_fi : ℕ}
    (sh_ar : Fin E_sh → RelEdge N M_ar) (ar_only : Fin E_ar → RelEdge N M_ar)
    (sh_fi : Fin E_sh → RelEdge N M_fi) (fi_only : Fin E_fi → RelEdge N M_fi)
    (r η_max γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f T_cool T : ℝ)
    (hr : 0 < r) (hTc0 : 0 ≤ T_cool) (hTcT : T_cool ≤ T)
    (η_K σ : ℝ → ℝ)
    (hη_bounds : ∀ t ∈ Set.Icc 0 T, 0 ≤ η_K t ∧ η_K t ≤ η_max)
    (hσ_pos : ∀ t ∈ Set.Icc 0 T, 0 < σ t)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_ar → ℝ)
    (Q : ℝ → Fin N → Fin D → ℝ) (R : ℝ → Fin M_fi → Matrix (Fin D) (Fin D) ℝ)
    (K_sh : ℝ → Fin E_sh → ℝ) (K_ar : ℝ → Fin E_ar → ℝ) (K_fi : ℝ → Fin E_fi → ℝ)
    (hKsh0 : ∀ e, 0 < K_sh 0 e) (hKar0 : ∀ e, 0 < K_ar 0 e) (hKfi0 : ∀ e, 0 < K_fi 0 e)
    (hunit : ∀ t ∈ Set.Icc 0 T, ∀ i, normSq (Q t i) = 1)
    (hRortho : ∀ t ∈ Set.Icc 0 T, ∀ a, (R t a)ᵀ * R t a = 1)
    (hKsh : ∀ t ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s => K_sh s e)
      (clrDrift (η_K t) r ((sl2Align sh_ar (σ t) (x t) (y t) (lam t) (bt t) e +
                            edgeAlign sh_fi (Q t) (R t) e) / 2) (K_sh t e)) t)
    (hKar : ∀ t ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s => K_ar s e)
      (clrDrift (η_K t) r (sl2Align ar_only (σ t) (x t) (y t) (lam t) (bt t) e) (K_ar t e)) t)
    (hKfi : ∀ t ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s => K_fi s e)
      (clrDrift (η_K t) r (edgeAlign fi_only (Q t) (R t) e) (K_fi t e)) t)
    (hF_post : ∀ t ∈ Set.Icc T_cool T, ∃ D_tot : ℝ, 0 ≤ D_tot ∧
      HasDerivAt (fun s => adelicFreeCapital sh_ar ar_only sh_fi fi_only
        r (σ s) γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f
        (x s) (y s) (lam s) (bt s) (Q s) (R s) (K_sh s) (K_ar s) (K_fi s)) D_tot t) :
    (∀ t ∈ Set.Icc 0 T, (∀ e, 0 < K_sh t e) ∧ (∀ e, 0 < K_ar t e) ∧ (∀ e, 0 < K_fi t e)) ∧
    MonotoneOn (fun s => adelicFreeCapital sh_ar ar_only sh_fi fi_only
      r (σ s) γ₁_a γ_v γ_y τ_a β_a γ₁_f γ₂_f γ_d_eq β_f
      (x s) (y s) (lam s) (bt s) (Q s) (R s) (K_sh s) (K_ar s) (K_fi s)) (Set.Icc T_cool T) := by
  have hT0 : 0 ≤ T := le_trans hTc0 hTcT
  have hpos_of_abs : ∀ (Kf cf : ℝ → ℝ),
      0 < Kf 0 →
      (∀ t ∈ Set.Icc 0 T, |cf t| ≤ 1) →
      (∀ t ∈ Set.Icc 0 T, HasDerivAt Kf (clrDrift (η_K t) r (cf t) (Kf t)) t) →
      ∀ t ∈ Set.Icc 0 T, 0 < Kf t := by
    intro Kf cf hK0 hcf hKd t ht
    have hlb := pos_of_linear_barrier (η_max * (1 + 2 / r)) T Kf (fun s => clrDrift (η_K s) r (cf s) (Kf s))
      (fun s hs => hKd s hs) (by
        intro s hs hk_pos
        have hη_lo := (hη_bounds s hs).1
        have hη_hi := (hη_bounds s hs).2
        have h1 := clrDrift_ge_neg_mul (η_K s) r (cf s) (Kf s) hη_lo (hcf s hs) hk_pos
        have hfac_nn : 0 ≤ (1 + 2 / r) * Kf s := mul_nonneg (by positivity) hk_pos.le
        have h2 : -(η_max * (1 + 2 / r)) * Kf s ≤ -(η_K s * (1 + 2 / r)) * Kf s := by
          have : η_K s * ((1 + 2 / r) * Kf s) ≤ η_max * ((1 + 2 / r) * Kf s) :=
            mul_le_mul_of_nonneg_right hη_hi hfac_nn
          linarith
        linarith) hK0 t ht
    exact lt_of_lt_of_le (mul_pos hK0 (Real.exp_pos _)) hlb
  have hsl2_le1 : ∀ {M E : ℕ} (ed : Fin E → RelEdge N M) (σv : ℝ) (xv yv : Fin N → ℝ)
      (lv bv : Fin M → ℝ) (e : Fin E), 0 < σv → |sl2Align ed σv xv yv lv bv e| ≤ 1 := by
    intro M E ed σv xv yv lv bv e hσv
    unfold sl2Align confKernel sl2D2
    have hd : 0 ≤ (sl2Dx ed xv lv bv e) ^ 2 + (sl2Dy ed yv lv e) ^ 2 := by positivity
    have hden : 0 < σv ^ 2 + ((sl2Dx ed xv lv bv e) ^ 2 + (sl2Dy ed yv lv e) ^ 2) := by positivity
    rw [abs_le]; constructor
    · rw [le_div_iff₀ hden]; linarith [sq_nonneg σv]
    · rw [div_le_iff₀ hden]; linarith
  have hKsh_all : ∀ e, ∀ t ∈ Set.Icc 0 T, 0 < K_sh t e := fun e =>
    hpos_of_abs (fun s => K_sh s e)
      (fun s => (sl2Align sh_ar (σ s) (x s) (y s) (lam s) (bt s) e + edgeAlign sh_fi (Q s) (R s) e) / 2)
      (hKsh0 e)
      (fun t ht => adelic_shared_align_abs_le_one
        (hsl2_le1 sh_ar _ _ _ _ _ e (hσ_pos t ht))
        (edgeAlign_le_one_of_unit_ortho sh_fi (Q t) (R t) (hunit t ht) (hRortho t ht) e))
      (fun t ht => hKsh t ht e)
  have hKar_all : ∀ e, ∀ t ∈ Set.Icc 0 T, 0 < K_ar t e := fun e =>
    hpos_of_abs (fun s => K_ar s e)
      (fun s => sl2Align ar_only (σ s) (x s) (y s) (lam s) (bt s) e)
      (hKar0 e)
      (fun t ht => hsl2_le1 ar_only _ _ _ _ _ e (hσ_pos t ht))
      (fun t ht => hKar t ht e)
  have hKfi_all : ∀ e, ∀ t ∈ Set.Icc 0 T, 0 < K_fi t e := fun e =>
    hpos_of_abs (fun s => K_fi s e)
      (fun s => edgeAlign fi_only (Q s) (R s) e)
      (hKfi0 e)
      (fun t ht => edgeAlign_le_one_of_unit_ortho fi_only (Q t) (R t) (hunit t ht) (hRortho t ht) e)
      (fun t ht => hKfi t ht e)
  refine ⟨fun t ht => ⟨fun e => hKsh_all e t ht, fun e => hKar_all e t ht, fun e => hKfi_all e t ht⟩, ?_⟩
  apply monotoneOn_of_deriv_nonneg (convex_Icc T_cool T)
  · intro t ht
    obtain ⟨D_tot, _, hD⟩ := hF_post t ht
    exact hD.continuousAt.continuousWithinAt
  · intro t ht
    obtain ⟨D_tot, _, hD⟩ := hF_post t (interior_subset ht)
    exact hD.differentiableAt.differentiableWithinAt
  · intro t ht
    obtain ⟨D_tot, hD_nn, hD⟩ := hF_post t (interior_subset ht)
    rw [hD.deriv]
    exact hD_nn

end
end Platonic.PrimeTowerEquilibrium
