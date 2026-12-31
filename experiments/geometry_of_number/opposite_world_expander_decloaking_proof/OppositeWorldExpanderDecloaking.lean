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
# The Opposite World: Breaking the Dense Merger Wall & Non-Abelian Expander De-Cloaking
# (`OppositeWorldExpanderDecloaking.lean`, Experiment `R-J20`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) — unifying
`CliffordMotherPrimitive`, `JointCoherenceAscent`, `SettledLattice`,
`MaxwellOrganogenesisAndScaleLaws`, and Rung-2 Module 92
(`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) — and proves 10 machine-checked
declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only):

1. **`unrepelled_clr_global_synchronized_maximum`:**
   On ANY finite `BondGraph n m` with `r > 4`, unrepelled `Foundation` `freeCapital g r φ k`
   is globally maximized by uniform synchronization (`φ ≡ 0`, `k ≡ K*`), with strict inequality
   whenever any bond has `cos(Δφ_e) < 1` or `k_e ≠ K*` — explaining why unrepelled attractive
   `U(1)` `CLR` (`R-J19`) favors global merging on dense communities (`mod_wall`) and dense sheets.
2. **`degree_balanced_free_capital_joint_ascent`:**
   Augmenting `freeCapital` with the autonomous degree-weighted global balance penalty
   `-(γ / (2 * vol)) * ((∑ d_i cos φ_i)² + (∑ d_i sin φ_i)²)` (`d_i > 0` fixed positive weights;
   taken as topological vertex degrees in the experiment) leaves the `Foundation.CLR` bond ODE
   `k̇_e = clrDrift η_K r (cos Δφ_e) k_e` 100% unchanged and yields exact autonomous monotone
   ascent (`dF_bal/dt ≥ 0`, zero work).
3. **`degree_balanced_hessian_normalized_laplacian_identity`:**
   At uniform synchronization (`φ_i = ε v_i`, fixed `k_e ≡ K*`), for ANY positive weights `d_i`
   and `d`-orthogonal perturbation `∑ d_i v_i = 0`, proves exact first derivative `0` and exact
   second variation `γ * (∑ d_i v_i²) - K* * (∑_e (v_{src e} - v_{dst e})²)` — which, when `d_i`
   equals the graph degrees, is governed strictly by the normalized Laplacian `L_sym` (immune to
   degree-heterogeneity traps where unnormalized `L` degrades), giving positive second variation
   for `R_sym(v) < γ / K*` (dense communities) and negative second variation when
   `λ₂(L_sym) > γ / K*` (matched random expanders).
4. **`living_vs_frozen_pruning_energy_advantage`:**
   From `Foundation.Rung0.SettledLattice.four_div_lt_clrCostSlope` (`clrCostSlope r s > 4 / r`),
   proves that severing an aligned bond to `0 < ε < K*` costs strictly less than
   `(1 - 4/r) * K* + (1 + 4/r) * ε` in living Free Capital, versus `2 * K*` for a frozen
   antipodal flip — giving an exact `> 9×` advantage at `r = 5, ε ≤ K* / 100` (asymptotically
   `≥ 2r/(r-4) = 10×`, numerically `~15.04×` at `ε = K* / 1000`, limiting to `~15.25×`) and a
   conditional balanced-cut threshold comparison corollary.
5. **`matrix_mother_primitive_gauge_invariance_and_joint_ascent`:**
   For real orthogonal frames `U_i ∈ O(D)` and link connections `R_e ∈ O(D)` (`D ≥ 1`) with
   normalized Mother-Primitive alignment `c_e = (1/D) Tr(U_{src e}ᵀ R_e U_{dst e})`, proves:
   (a) exact Cauchy–Schwarz bound `-1 ≤ c_e ≤ 1` with `c_e = 1` on flat transport;
   (b) exact local vertex gauge invariance under `U'_i = g_i U_i, R'_e = g_{src e} R_e g_{dst e}ᵀ`;
   and (c) exact joint Riemannian `SO(D)` + `Foundation.CLR` autonomous ascent `dF_mat/dt ≥ 0`.
6. **`abelian_u1_clutter_survival_floor`:**
   At `r = 5` (`c_crit = 4 / 5`), proves via `cos(π/6) = √3 / 2 > 4 / 5` that every `U(1)` bond
   with phase mismatch in `[-π/6, π/6]` (analytically `1/6` of the uniform circle, exact survival
   band `arccos(4/5)/π ≈ 20.5%`) possesses a unique strictly positive resting coupling `K* > 0`
   and positive healing drift, preventing Abelian `U(1)` from evaporating a dense random-holonomy
   expander bath.
7. **`nonabelian_sod_trace_concentration_chebyshev`:**
   Proves (a) for ANY abstract probability law `W` on `D × D` real matrices satisfying the
   isotropy premise `E[W_{aa} W_{bb}] = (1/D) δ_{ab}` (analytically satisfied by Haar `SO(D)`
   for `D ≥ 3`), `E[((1/D) Tr W)²] = 1 / D²` and Chebyshev survival bound
   `μ.real {|c(W)| ≥ c_crit} ≤ 1 / (c_crit² D²)` (`< 1 / 40` at `c_crit = 4/5, D = 8`); and
   (b) an explicit zero-assumption finite orthogonal group witness (`B_D ⊂ O(D)`, signed
   permutations of order `2^D D!`) whose elements are orthogonal and satisfy exact average `1 / D²`.
8. **`expander_evaporation_buried_seam_uncloaking_and_frozen_bypass`:**
   Variational Dirichlet bounds on any graph split into `buried_healthy`, `buried_seam`, and
   `clutter`: (a) when buried seam bonds `≤ ε_s` and evaporated expander clutter `≤ ε_c`,
   step-potential Dirichlet energy is `≤ |seam| ε_s + |clutter| ε_c`; (b) conversely, even with
   the seam completely severed (`k_seam = 0`), `M_cross` frozen cross-seam bypasses at `≥ K*`
   force Dirichlet energy `≥ M_cross K*` for every potential with unit drop (`|v(src) - v(dst)| = 1`)
   across each bypass edge (covering step potentials and direct pin-to-pin bypasses, NOT a
   general lower bound on relaxed effective conductance through multi-hop series paths, which
   is solved numerically via exact sparse linear systems).
9. **`pure_frustrated_expander_zero_hallucination`:**
   For ANY `C¹` positive bond trajectory obeying `Foundation.CLR` under strictly subcritical
   alignment `c(s) ≤ c_max < 4 / r` on `[0, T]`, proves uniform non-asymptotic exponential
   extinction `K(t) ≤ K(0) * exp(-η * (2/r - max c_max 0 / 2) * t)` (zero hallucinated bonds
   on pure frustrated expanders).
10. **`foundation_clifford_mother_and_module92_bridge_rj20`:**
    Direct joint invocation of `Foundation.Rung0.CliffordMotherPrimitive`, `JointCoherenceAscent`,
    `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, and Rung-2 Module 92
    (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) for Experiment `R-J20`.
-/

namespace Platonic.OppositeWorldExpanderDecloaking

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

/-! ### Part I: Unrepelled Merger Wall & Degree-Balanced Living `CliffordCLR` -/

/-- Theorem 1: On ANY finite bond graph with `r > 4`, unrepelled `Foundation` `freeCapital`
is globally maximized by uniform synchronization (`φ ≡ 0`, `k ≡ K*`), with strict inequality
whenever any bond has `cos(Δφ_e) < 1` or `k_e ≠ K*`. -/
theorem unrepelled_clr_global_synchronized_maximum
    {n m : ℕ} (g : BondGraph n m) {r K_star : ℝ}
    (hr : 4 < r) (hKs : 0 < K_star) (hrest : clrCostSlope r K_star = 1)
    (φ : Fin n → ℝ) (k : Fin m → ℝ) (hk : ∀ e, 0 < k e) :
    freeCapital g r φ k ≤ freeCapital g r (fun _ => 0) (fun _ => K_star) ∧
      ((∃ e, Real.cos (bondDiff g φ e) < 1 ∨ k e ≠ K_star) →
        freeCapital g r φ k < freeCapital g r (fun _ => 0) (fun _ => K_star)) := by
  have hr_pos : 0 < r := by linarith
  have hU : ∀ x, 0 < x → HasDerivAt (clrCost r) (clrCostSlope r x) x :=
    fun x hx => clrCost_hasDerivAt r x hx
  have hs : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr_pos
  have hterm_le : ∀ e : Fin m,
      k e * Real.cos (bondDiff g φ e) - clrCost r (k e) ≤
        K_star * Real.cos (bondDiff g (fun _ => 0) e) - clrCost r K_star := by
    intro e
    have hzero : bondDiff g (fun _ => 0) e = 0 := by simp [bondDiff]
    rw [hzero, Real.cos_zero, mul_one]
    have hcos : k e * Real.cos (bondDiff g φ e) ≤ k e * 1 :=
      mul_le_mul_of_nonneg_left (Real.cos_le_one _) (hk e).le
    have hmin := bondEnergy_le hU hs hKs (hk e) hrest
    unfold bondEnergy at hmin
    linarith
  have hterm_lt : ∀ e : Fin m,
      (Real.cos (bondDiff g φ e) < 1 ∨ k e ≠ K_star) →
      k e * Real.cos (bondDiff g φ e) - clrCost r (k e) <
        K_star * Real.cos (bondDiff g (fun _ => 0) e) - clrCost r K_star := by
    intro e hne
    have hzero : bondDiff g (fun _ => 0) e = 0 := by simp [bondDiff]
    rw [hzero, Real.cos_zero, mul_one]
    rcases hne with hcos_lt | hk_ne
    · have h1 : k e * Real.cos (bondDiff g φ e) < k e * 1 :=
        mul_lt_mul_of_pos_left hcos_lt (hk e)
      have hmin := bondEnergy_le hU hs hKs (hk e) hrest
      unfold bondEnergy at hmin
      linarith
    · have h1 : k e * Real.cos (bondDiff g φ e) ≤ k e * 1 :=
        mul_le_mul_of_nonneg_left (Real.cos_le_one _) (hk e).le
      have hmin := bondEnergy_lt_of_ne hU hs hKs (hk e) hrest hk_ne
      unfold bondEnergy at hmin
      linarith
  have hrew : ∀ (φ' : Fin n → ℝ) (k' : Fin m → ℝ),
      freeCapital g r φ' k' = ∑ e, (k' e * Real.cos (bondDiff g φ' e) - clrCost r (k' e)) := by
    intro φ' k'; unfold freeCapital; rw [Finset.sum_sub_distrib]
  refine ⟨?_, ?_⟩
  · rw [hrew, hrew]
    exact Finset.sum_le_sum fun e _ => hterm_le e
  · rintro ⟨e0, he0⟩
    rw [hrew, hrew]
    exact Finset.sum_lt_sum (fun e _ => hterm_le e) ⟨e0, Finset.mem_univ e0, hterm_lt e0 he0⟩

/-- Degree-weighted global balance penalty `(γ / (2 * vol)) * ‖∑ d_i u(φ_i)‖²` on `S¹`. -/
def degBalancePenalty {n : ℕ} (d : Fin n → ℝ) (γ : ℝ) (φ : Fin n → ℝ) : ℝ :=
  let vol := ∑ i, d i
  let sx := ∑ i, d i * Real.cos (φ i)
  let sy := ∑ i, d i * Real.sin (φ i)
  (γ / (2 * vol)) * (sx ^ 2 + sy ^ 2)

/-- Degree-Balanced Free Coherence Capital `F_bal(φ, k) = freeCapital(φ, k) - degBalancePenalty(φ)`. -/
def degBalancedFreeCapital {n m : ℕ} (g : BondGraph n m) (r : ℝ)
    (d : Fin n → ℝ) (γ : ℝ) (φ : Fin n → ℝ) (k : Fin m → ℝ) : ℝ :=
  freeCapital g r φ k - degBalancePenalty d γ φ

/-- Exact phase gradient `∂(-F_bal)/∂φ_i` for the Degree-Balanced Free Coherence Capital. -/
def degBalancedPhaseGrad {n m : ℕ} (g : BondGraph n m)
    (d : Fin n → ℝ) (γ : ℝ) (φ : Fin n → ℝ) (k : Fin m → ℝ) (i : Fin n) : ℝ :=
  let vol := ∑ j, d j
  let sx := ∑ j, d j * Real.cos (φ j)
  let sy := ∑ j, d j * Real.sin (φ j)
  phaseGrad g φ k i + (γ / vol) * d i * (Real.cos (φ i) * sy - Real.sin (φ i) * sx)

/-- Theorem 2: Exact autonomous joint Free-Capital ascent for Degree-Balanced Living `CliffordCLR`.
Adding the fixed-degree global balance penalty leaves `Foundation.CLR` `k̇_e` 100% unchanged and
guarantees `d/dt degBalancedFreeCapital ≥ 0` with zero external work. -/
theorem degree_balanced_free_capital_joint_ascent
    {n m : ℕ} (g : BondGraph n m) (d : Fin n → ℝ)
    {η_θ η_K r γ : ℝ} (hηθ : 0 < η_θ) (hηK : 0 ≤ η_K) (hr : 0 < r)
    (hvol : ∑ i, d i ≠ 0)
    (φ : ℝ → Fin n → ℝ) (k : ℝ → Fin m → ℝ) (t : ℝ)
    (hpos : ∀ e, 0 < k t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ s i)
      (-η_θ * degBalancedPhaseGrad g d γ (φ t) (k t) i) t)
    (hk : ∀ e, HasDerivAt (fun s => k s e)
      (clrDrift η_K r (Real.cos (bondDiff g (φ t) e)) (k t e)) t) :
    HasDerivAt (fun s => degBalancedFreeCapital g r d γ (φ s) (k s))
      (η_θ * ∑ i, degBalancedPhaseGrad g d γ (φ t) (k t) i ^ 2 +
        ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2) t ∧
      0 ≤ deriv (fun s => degBalancedFreeCapital g r d γ (φ s) (k s)) t := by
  set vol : ℝ := ∑ i, d i
  set sx : ℝ := ∑ i, d i * Real.cos (φ t i)
  set sy : ℝ := ∑ i, d i * Real.sin (φ t i)
  set φd : Fin n → ℝ := fun i => -η_θ * degBalancedPhaseGrad g d γ (φ t) (k t) i
  set kd : Fin m → ℝ := fun e => clrDrift η_K r (Real.cos (bondDiff g (φ t) e)) (k t e)
  -- Derivative of freeCapital along arbitrary (φd, kd)
  have hbond : ∀ e, HasDerivAt (fun s => k s e * Real.cos (bondDiff g (φ s) e))
      (kd e * Real.cos (bondDiff g (φ t) e) +
        k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e)))) t := by
    intro e
    have hd : HasDerivAt (fun s => bondDiff g (φ s) e) (φd (g.src e) - φd (g.dst e)) t :=
      (hφ (g.src e)).sub (hφ (g.dst e))
    have hc : HasDerivAt (fun s => Real.cos (bondDiff g (φ s) e))
        (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))) t := by
      simpa [Function.comp_def] using (Real.hasDerivAt_cos (bondDiff g (φ t) e)).comp t hd
    exact (hk e).mul hc
  have hsum_kc : HasDerivAt (fun s => ∑ e, k s e * Real.cos (bondDiff g (φ s) e))
      (∑ e, (kd e * Real.cos (bondDiff g (φ t) e) +
        k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))))) t := by
    have := HasDerivAt.sum (u := Finset.univ) (fun e _ => hbond e)
    convert this using 1
    funext s; simp
  have hsum_U : HasDerivAt (fun s => ∑ e, clrCost r (k s e))
      (∑ e, clrCostSlope r (k t e) * kd e) t := by
    have := HasDerivAt.sum (u := Finset.univ) (fun e _ => (clrCost_hasDerivAt r (k t e) (hpos e)).comp t (hk e))
    convert this using 1
    funext s; simp
  have hF0 : HasDerivAt (fun s => freeCapital g r (φ s) (k s))
      ((∑ e, (kd e * Real.cos (bondDiff g (φ t) e) +
        k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))))) -
        ∑ e, clrCostSlope r (k t e) * kd e) t := by
    unfold freeCapital
    exact hsum_kc.sub hsum_U
  -- Derivative of degBalancePenalty
  have hsx : HasDerivAt (fun s => ∑ i, d i * Real.cos (φ s i))
      (∑ i, d i * (-Real.sin (φ t i) * φd i)) t := by
    have := HasDerivAt.sum (u := Finset.univ)
      (fun i _ => ((Real.hasDerivAt_cos (φ t i)).comp t (hφ i)).const_mul (d i))
    convert this using 1
    funext s; simp
  have hsy : HasDerivAt (fun s => ∑ i, d i * Real.sin (φ s i))
      (∑ i, d i * (Real.cos (φ t i) * φd i)) t := by
    have := HasDerivAt.sum (u := Finset.univ)
      (fun i _ => ((Real.hasDerivAt_sin (φ t i)).comp t (hφ i)).const_mul (d i))
    convert this using 1
    funext s; simp
  have hsq : HasDerivAt
      (fun s => (∑ i, d i * Real.cos (φ s i)) ^ 2 + (∑ i, d i * Real.sin (φ s i)) ^ 2)
      (2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) +
        2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i))) t := by
    have h1 := (hasDerivAt_pow 2 sx).comp t hsx
    have h2 := (hasDerivAt_pow 2 sy).comp t hsy
    convert h1.add h2 using 1
    simp only [Nat.cast_ofNat]
    ring
  have hpen : HasDerivAt (fun s => degBalancePenalty d γ (φ s))
      ((γ / (2 * vol)) *
        (2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) +
          2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i)))) t := by
    unfold degBalancePenalty
    exact hsq.const_mul (γ / (2 * vol))
  have htot : HasDerivAt (fun s => degBalancedFreeCapital g r d γ (φ s) (k s))
      (((∑ e, (kd e * Real.cos (bondDiff g (φ t) e) +
        k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))))) -
        ∑ e, clrCostSlope r (k t e) * kd e) -
        (γ / (2 * vol)) *
          (2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) +
            2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i)))) t := by
    unfold degBalancedFreeCapital
    exact hF0.sub hpen
  have hderiv_eq :
      (((∑ e, (kd e * Real.cos (bondDiff g (φ t) e) +
        k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))))) -
        ∑ e, clrCostSlope r (k t e) * kd e) -
        (γ / (2 * vol)) *
          (2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) +
            2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i)))) =
      η_θ * ∑ i, degBalancedPhaseGrad g d γ (φ t) (k t) i ^ 2 +
        ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2 := by
    have hswap := sum_mul_phaseGrad g (φ t) φd (k t)
    have hphase_part :
        ∑ e, k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))) =
        -∑ i, φd i * phaseGrad g (φ t) (k t) i := by
      rw [hswap, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun e _ => by ring
    have hcoup_part :
        ∑ e, (kd e * Real.cos (bondDiff g (φ t) e) - clrCostSlope r (k t e) * kd e) =
        ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2 := by
      refine Finset.sum_congr rfl fun e _ => ?_
      have hkd_mob : kd e = -(clrMobility η_K (k t e)) *
          (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) :=
        clrDrift_eq_mobility_form η_K r _ _ (hpos e) hr.ne'
      rw [hkd_mob]; ring
    have hsplit_e :
        (∑ e, (kd e * Real.cos (bondDiff g (φ t) e) +
          k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))))) -
          ∑ e, clrCostSlope r (k t e) * kd e =
        ∑ e, (kd e * Real.cos (bondDiff g (φ t) e) - clrCostSlope r (k t e) * kd e) +
          ∑ e, k t e * (-Real.sin (bondDiff g (φ t) e) * (φd (g.src e) - φd (g.dst e))) := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      ring
    have hpen_part :
        (γ / (2 * vol)) *
          (2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) +
            2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i))) =
        ∑ i, φd i * ((γ / vol) * d i * (Real.cos (φ t i) * sy - Real.sin (φ t i) * sx)) := by
      have ha : 2 * sx * (∑ i, d i * (-Real.sin (φ t i) * φd i)) =
          ∑ i, 2 * sx * (d i * (-Real.sin (φ t i) * φd i)) := Finset.mul_sum ..
      have hb : 2 * sy * (∑ i, d i * (Real.cos (φ t i) * φd i)) =
          ∑ i, 2 * sy * (d i * (Real.cos (φ t i) * φd i)) := Finset.mul_sum ..
      rw [ha, hb, ← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hv : vol ≠ 0 := hvol
      field_simp [hv]
      ring
    have hcomb_i :
        (-∑ i, φd i * phaseGrad g (φ t) (k t) i) -
          ∑ i, φd i * ((γ / vol) * d i * (Real.cos (φ t i) * sy - Real.sin (φ t i) * sx)) =
        η_θ * ∑ i, degBalancedPhaseGrad g d γ (φ t) (k t) i ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [φd, degBalancedPhaseGrad, vol, sx, sy]
      ring
    rw [hsplit_e, hcoup_part, hphase_part, hpen_part]
    linarith [hcomb_i]
  have hmain := htot.congr_deriv hderiv_eq
  refine ⟨hmain, ?_⟩
  rw [hmain.deriv]
  have h1 : 0 ≤ η_θ * ∑ i, degBalancedPhaseGrad g d γ (φ t) (k t) i ^ 2 :=
    mul_nonneg hηθ.le (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have h2 : 0 ≤ ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2 :=
    Finset.sum_nonneg fun e _ => mul_nonneg (clrMobility_nonneg η_K _ hηK (hpos e)) (sq_nonneg _)
  linarith

/-- Theorem 3: Exact Degree-Balanced Hessian Identity at uniform synchronization (`φ_i = ε v_i`,
`k_e ≡ K*`). For ANY `D`-orthogonal perturbation (`∑ d_i v_i = 0`, `vol = ∑ d_i > 0`):
(1) `ε = 0` is a stationary point (`h'(0) = 0`);
(2) exact second variation is `h''(0) = γ * (∑ d_i v_i²) - K* * (∑_e (v_{src e} - v_{dst e})²)`
    `= (D^{1/2} v)ᵀ (γ I - K* L_sym) (D^{1/2} v)`;
(3) `R_sym(v) < γ / K* ⇒ h''(0) > 0` (linear instability along dense community modes);
(4) `R_sym(v) > γ / K* ⇒ h''(0) < 0` (strict local stability on expanders). -/
theorem degree_balanced_hessian_normalized_laplacian_identity
    {n m : ℕ} (g : BondGraph n m) (d v : Fin n → ℝ)
    {r γ K_star : ℝ} (hKs : 0 < K_star)
    (hvol : 0 < ∑ i, d i)
    (horth : ∑ i, d i * v i = 0) :
    let h : ℝ → ℝ := fun ε => degBalancedFreeCapital g r d γ (fun i => ε * v i) (fun _ => K_star)
    let h' : ℝ → ℝ := fun ε =>
      -(∑ e, K_star * Real.sin (ε * (v (g.src e) - v (g.dst e))) * (v (g.src e) - v (g.dst e))) -
        (γ / (∑ i, d i)) *
          ((∑ i, d i * Real.cos (ε * v i)) * (∑ i, d i * (-Real.sin (ε * v i) * v i)) +
            (∑ i, d i * Real.sin (ε * v i)) * (∑ i, d i * (Real.cos (ε * v i) * v i)))
    let secVar : ℝ := γ * (∑ i, d i * v i ^ 2) - K_star * (∑ e, (v (g.src e) - v (g.dst e)) ^ 2)
    (∀ ε, HasDerivAt h (h' ε) ε) ∧
    (h' 0 = 0) ∧
    HasDerivAt h' secVar 0 ∧
    (0 < ∑ i, d i * v i ^ 2 →
      ((∑ e, (v (g.src e) - v (g.dst e)) ^ 2) / (∑ i, d i * v i ^ 2) < γ / K_star → 0 < secVar) ∧
      (γ / K_star < (∑ e, (v (g.src e) - v (g.dst e)) ^ 2) / (∑ i, d i * v i ^ 2) → secVar < 0)) := by
  intro h h' secVar
  set vol : ℝ := ∑ i, d i
  have hv_ne : vol ≠ 0 := hvol.ne'
  have hh' : ∀ ε, HasDerivAt h (h' ε) ε := by
    intro ε
    have hbond : ∀ e, HasDerivAt
        (fun s => K_star * Real.cos (bondDiff g (fun i => s * v i) e))
        (K_star * (-Real.sin (ε * (v (g.src e) - v (g.dst e))) * (v (g.src e) - v (g.dst e)))) ε := by
      intro e
      have hlin : HasDerivAt (fun s => s * (v (g.src e) - v (g.dst e))) (v (g.src e) - v (g.dst e)) ε := by
        simpa using (hasDerivAt_id ε).mul_const (v (g.src e) - v (g.dst e))
      have hc := ((Real.hasDerivAt_cos (ε * (v (g.src e) - v (g.dst e)))).comp ε hlin).const_mul K_star
      convert hc using 1
      funext s; simp only [bondDiff, Function.comp_def]; ring_nf
    have hF1 : HasDerivAt (fun s => freeCapital g r (fun i => s * v i) (fun _ => K_star))
        (-(∑ e, K_star * Real.sin (ε * (v (g.src e) - v (g.dst e))) * (v (g.src e) - v (g.dst e)))) ε := by
      have hs := (HasDerivAt.sum (u := Finset.univ) (fun e _ => hbond e)).sub
        (hasDerivAt_const ε (∑ _e : Fin m, clrCost r K_star))
      unfold freeCapital
      convert hs using 1
      · funext s; simp
      · rw [sub_zero, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun e _ => by ring
    have hsx : HasDerivAt (fun s => ∑ i, d i * Real.cos (s * v i))
        (∑ i, d i * (-Real.sin (ε * v i) * v i)) ε := by
      have := HasDerivAt.sum (u := Finset.univ) (fun i _ =>
        ((Real.hasDerivAt_cos (ε * v i)).comp ε (by simpa using (hasDerivAt_id ε).mul_const (v i))).const_mul (d i))
      convert this using 1; funext s; simp
    have hsy : HasDerivAt (fun s => ∑ i, d i * Real.sin (s * v i))
        (∑ i, d i * (Real.cos (ε * v i) * v i)) ε := by
      have := HasDerivAt.sum (u := Finset.univ) (fun i _ =>
        ((Real.hasDerivAt_sin (ε * v i)).comp ε (by simpa using (hasDerivAt_id ε).mul_const (v i))).const_mul (d i))
      convert this using 1; funext s; simp
    have hpen : HasDerivAt (fun s => degBalancePenalty d γ (fun i => s * v i))
        ((γ / vol) *
          ((∑ i, d i * Real.cos (ε * v i)) * (∑ i, d i * (-Real.sin (ε * v i) * v i)) +
            (∑ i, d i * Real.sin (ε * v i)) * (∑ i, d i * (Real.cos (ε * v i) * v i)))) ε := by
      have h1 := (hasDerivAt_pow 2 (∑ i, d i * Real.cos (ε * v i))).comp ε hsx
      have h2 := (hasDerivAt_pow 2 (∑ i, d i * Real.sin (ε * v i))).comp ε hsy
      have htot := (h1.add h2).const_mul (γ / (2 * vol))
      unfold degBalancePenalty
      convert htot using 1
      simp only [Nat.cast_ofNat]
      field_simp [hv_ne]
      ring
    unfold h degBalancedFreeCapital
    exact hF1.sub hpen
  have hh0 : h' 0 = 0 := by
    simp [h']
  have hh'' : HasDerivAt h' secVar 0 := by
    -- Part 1: derivative of -∑ K* sin(ε Δv_e) Δv_e at ε = 0
    have hp1 : HasDerivAt
        (fun ε => -(∑ e, K_star * Real.sin (ε * (v (g.src e) - v (g.dst e))) * (v (g.src e) - v (g.dst e))))
        (-K_star * (∑ e, (v (g.src e) - v (g.dst e)) ^ 2)) 0 := by
      have he : ∀ e, HasDerivAt
          (fun ε => K_star * Real.sin (ε * (v (g.src e) - v (g.dst e))) * (v (g.src e) - v (g.dst e)))
          (K_star * (v (g.src e) - v (g.dst e)) ^ 2) 0 := by
        intro e
        have hlin : HasDerivAt (fun ε => ε * (v (g.src e) - v (g.dst e))) (v (g.src e) - v (g.dst e)) 0 := by
          simpa using (hasDerivAt_id (0 : ℝ)).mul_const (v (g.src e) - v (g.dst e))
        have hsin := ((Real.hasDerivAt_sin (0 * (v (g.src e) - v (g.dst e)))).comp 0 hlin).const_mul K_star
        have hmul := hsin.mul_const (v (g.src e) - v (g.dst e))
        convert hmul using 1
        simp [zero_mul, Real.cos_zero]
        ring
      have hsum := (HasDerivAt.sum (u := Finset.univ) (fun e _ => he e)).neg
      convert hsum using 1
      · funext ε; simp
      · rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun e _ => by ring
    -- Part 2: derivative of sx, dsx, sy, dsy at ε = 0
    have hsx0 : HasDerivAt (fun ε => ∑ i, d i * Real.cos (ε * v i)) 0 0 := by
      have hi : ∀ i, HasDerivAt (fun ε => d i * Real.cos (ε * v i)) 0 0 := by
        intro i
        have hlin : HasDerivAt (fun ε => ε * v i) (v i) (0 : ℝ) := by
          simpa using (hasDerivAt_id (0 : ℝ)).mul_const (v i)
        have h1 := ((Real.hasDerivAt_cos ((0 : ℝ) * v i)).comp (0 : ℝ) hlin).const_mul (d i)
        convert h1 using 1
        simp [zero_mul, Real.sin_zero]
      have hsum := HasDerivAt.sum (u := Finset.univ) (fun i _ => hi i)
      convert hsum using 1
      · funext ε; simp
      · simp
    have hdsx0 : HasDerivAt (fun ε => ∑ i, d i * (-Real.sin (ε * v i) * v i))
        (-(∑ i, d i * v i ^ 2)) 0 := by
      have hi : ∀ i, HasDerivAt (fun ε => d i * (-Real.sin (ε * v i) * v i)) (-(d i * v i ^ 2)) 0 := by
        intro i
        have hlin : HasDerivAt (fun ε => ε * v i) (v i) (0 : ℝ) := by
          simpa using (hasDerivAt_id (0 : ℝ)).mul_const (v i)
        have h1 := (((Real.hasDerivAt_sin ((0 : ℝ) * v i)).comp (0 : ℝ) hlin).neg.mul_const (v i)).const_mul (d i)
        convert h1 using 1
        simp only [zero_mul, Real.cos_zero]; ring
      have hsum := HasDerivAt.sum (u := Finset.univ) (fun i _ => hi i)
      convert hsum using 1
      · funext ε; simp
      · rw [Finset.sum_neg_distrib]
    have hsy0 : HasDerivAt (fun ε => ∑ i, d i * Real.sin (ε * v i)) 0 0 := by
      have hi : ∀ i, HasDerivAt (fun ε => d i * Real.sin (ε * v i)) (d i * v i) 0 := by
        intro i
        have hlin : HasDerivAt (fun ε => ε * v i) (v i) (0 : ℝ) := by
          simpa using (hasDerivAt_id (0 : ℝ)).mul_const (v i)
        have h1 := ((Real.hasDerivAt_sin ((0 : ℝ) * v i)).comp (0 : ℝ) hlin).const_mul (d i)
        convert h1 using 1
        simp [zero_mul, Real.cos_zero]
      have hsum := HasDerivAt.sum (u := Finset.univ) (fun i _ => hi i)
      convert hsum using 1
      · funext ε; simp
      · exact horth.symm
    have hdsy0 : HasDerivAt (fun ε => ∑ i, d i * (Real.cos (ε * v i) * v i)) 0 0 := by
      have hi : ∀ i, HasDerivAt (fun ε => d i * (Real.cos (ε * v i) * v i)) 0 0 := by
        intro i
        have hlin : HasDerivAt (fun ε => ε * v i) (v i) (0 : ℝ) := by
          simpa using (hasDerivAt_id (0 : ℝ)).mul_const (v i)
        have h1 := (((Real.hasDerivAt_cos ((0 : ℝ) * v i)).comp (0 : ℝ) hlin).mul_const (v i)).const_mul (d i)
        convert h1 using 1
        simp [zero_mul, Real.sin_zero]
      have hsum := HasDerivAt.sum (u := Finset.univ) (fun i _ => hi i)
      convert hsum using 1
      · funext ε; simp
      · simp
    have hprod1 := hsx0.mul hdsx0
    have hprod2 := hsy0.mul hdsy0
    have hp2 : HasDerivAt
        (fun ε => (γ / vol) *
          ((∑ i, d i * Real.cos (ε * v i)) * (∑ i, d i * (-Real.sin (ε * v i) * v i)) +
            (∑ i, d i * Real.sin (ε * v i)) * (∑ i, d i * (Real.cos (ε * v i) * v i))))
        (-(γ * (∑ i, d i * v i ^ 2))) 0 := by
      have hcomb := (hprod1.add hprod2).const_mul (γ / vol)
      convert hcomb using 1
      simp only [zero_mul, Real.cos_zero, Real.sin_zero, mul_one, neg_zero, mul_zero,
        Finset.sum_const_zero, add_zero, zero_add]
      change -(γ * ∑ i, d i * v i ^ 2) = γ / vol * (vol * -(∑ i, d i * v i ^ 2))
      field_simp [hv_ne]
    have hdiff := hp1.sub hp2
    convert hdiff using 1
    dsimp only [secVar]
    ring
  refine ⟨hh', hh0, hh'', ?_⟩
  intro hdv_pos
  constructor
  · intro hlt
    rw [div_lt_div_iff₀ hdv_pos hKs] at hlt
    dsimp only [secVar]
    linarith
  · intro hgt
    rw [div_lt_div_iff₀ hKs hdv_pos] at hgt
    dsimp only [secVar]
    linarith

/-- Theorem 4: Living vs. Frozen Pruning Energy Advantage.
Using `Foundation.Rung0.SettledLattice.four_div_lt_clrCostSlope` (`U'(s) > 4 / r`), severing an
aligned equilibrium bond `K*` to `0 < ε < K*` costs strictly less than
`(1 - 4/r) K* + (1 + 4/r) ε` in Free Coherence Capital, whereas a frozen antipodal flip costs
`2 K*`. At `r = 5` and `ε ≤ K* / 100`, frozen frustration exceeds living pruning by `> 9×`
(asymptotically `≥ 2r/(r-4) = 10×`, numerically `~15.04×` at `ε = K* / 1000`, limiting to `~15.25×`),
giving a conditional balanced-cut threshold comparison corollary. -/
theorem living_vs_frozen_pruning_energy_advantage
    {r K_star ε : ℝ} (hr : 4 < r) (hε : 0 < ε) (hεK : ε < K_star) :
    let dF_living := (K_star - clrCost r K_star) - (-ε - clrCost r ε)
    let dF_frozen := 2 * K_star
    -- (1) Exact general upper bound on living pruning cost from U'(s) > 4/r
    dF_living < (1 - 4 / r) * K_star + (1 + 4 / r) * ε ∧
    -- (2) Concrete r = 5, ε ≤ K* / 100 separation: frozen cost > 9 * living cost
    (r = 5 → ε ≤ K_star / 100 → 9 * dF_living < dF_frozen) ∧
    -- (3) Conditional balanced 2-block cut energetic comparison corollary (m_out > 0, vol > 0)
    (∀ (vol m_out γ : ℝ), 0 < vol → 0 < m_out →
      m_out * ((1 - 4 / r) * K_star + (1 + 4 / r) * ε) ≤ γ * vol / 2 →
      γ * vol / 2 < m_out * dF_frozen →
      m_out * dF_living < γ * vol / 2 ∧ γ * vol / 2 < m_out * dF_frozen) := by
  intro dF_living dF_frozen
  have hr_pos : 0 < r := by linarith
  have hK_pos : 0 < K_star := lt_trans hε hεK
  have hcont : ContinuousOn (clrCostSlope r) (Set.Ioi 0) := by
    intro x hx
    have hR : Foundation.Bessel.R0 x ≠ 0 :=
      (div_pos (Foundation.Bessel.I1_pos x hx) (Foundation.Bessel.I0_pos x)).ne'
    unfold clrCostSlope
    exact ((continuous_const.mul continuous_id).continuousAt.div
      (continuous_const.mul Foundation.Bessel.continuous_R0).continuousAt
      (mul_ne_zero hr_pos.ne' hR)).continuousWithinAt
  have hsub_εK : Set.uIcc ε K_star ⊆ Set.Ioi 0 := by
    intro x hx
    rcases Set.mem_uIcc.mp hx with h | h
    · exact lt_of_lt_of_le hε h.1
    · exact lt_of_lt_of_le hK_pos h.1
  have hsub_1ε : Set.uIcc (1 : ℝ) ε ⊆ Set.Ioi 0 := by
    intro x hx
    rcases Set.mem_uIcc.mp hx with h | h
    · exact lt_of_lt_of_le one_pos h.1
    · exact lt_of_lt_of_le hε h.1
  have hsub_1K : Set.uIcc (1 : ℝ) K_star ⊆ Set.Ioi 0 := by
    intro x hx
    rcases Set.mem_uIcc.mp hx with h | h
    · exact lt_of_lt_of_le one_pos h.1
    · exact lt_of_lt_of_le hK_pos h.1
  have hint_εK : IntervalIntegrable (clrCostSlope r) MeasureTheory.volume ε K_star :=
    (hcont.mono hsub_εK).intervalIntegrable
  have hint_1ε : IntervalIntegrable (clrCostSlope r) MeasureTheory.volume 1 ε :=
    (hcont.mono hsub_1ε).intervalIntegrable
  have hint_1K : IntervalIntegrable (clrCostSlope r) MeasureTheory.volume 1 K_star :=
    (hcont.mono hsub_1K).intervalIntegrable
  have hcost_diff : clrCost r K_star - clrCost r ε = ∫ s in ε..K_star, clrCostSlope r s := by
    unfold clrCost
    have hadd := intervalIntegral.integral_add_adjacent_intervals hint_1ε hint_εK
    linarith
  have hstrict_int : (4 / r) * (K_star - ε) < ∫ s in ε..K_star, clrCostSlope r s := by
    have hconst_int : ∫ _s in ε..K_star, (4 / r : ℝ) = (4 / r) * (K_star - ε) := by
      rw [intervalIntegral.integral_const, smul_eq_mul]; ring
    rw [← hconst_int]
    have hcont_diff : ContinuousOn (fun s => clrCostSlope r s - 4 / r) (Set.Icc ε K_star) :=
      (hcont.mono (fun x hx => lt_of_lt_of_le hε hx.1)).sub continuousOn_const
    have hpos_int : 0 < ∫ s in ε..K_star, (clrCostSlope r s - 4 / r) :=
      intervalIntegral.integral_pos hεK hcont_diff
        (fun x hx => sub_nonneg.mpr (four_div_lt_clrCostSlope hr_pos (lt_trans hε hx.1)).le)
        ⟨(ε + K_star) / 2, ⟨by linarith, by linarith⟩,
          sub_pos.mpr (four_div_lt_clrCostSlope hr_pos (by linarith))⟩
    rw [intervalIntegral.integral_sub hint_εK intervalIntegrable_const] at hpos_int
    linarith
  have hbound : dF_living < (1 - 4 / r) * K_star + (1 + 4 / r) * ε := by
    have hrew : dF_living = (K_star + ε) - (clrCost r K_star - clrCost r ε) := by
      dsimp only [dF_living]; ring
    rw [hrew, hcost_diff]
    linarith
  refine ⟨hbound, ?_, ?_⟩
  · intro hr5 hε100
    subst hr5
    have h1 : dF_living < (1 - 4 / (5 : ℝ)) * K_star + (1 + 4 / (5 : ℝ)) * ε := hbound
    dsimp only [dF_frozen]
    linarith
  · intro vol m_out γ _hvol hm hlow hhi
    exact ⟨lt_of_lt_of_le (mul_lt_mul_of_pos_left hbound hm) hlow, hhi⟩

/-! ### Part II: Non-Abelian `CliffordMotherPrimitive` Expander De-Cloaking -/

/-- Normalized real `SO(D)` Mother-Primitive alignment `c_e(U) = (1/D) Tr(U_{src e}ᵀ R_e U_{dst e})`. -/
def matAlign {n m D : ℕ} (g : BondGraph n m)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (U : Fin n → Matrix (Fin D) (Fin D) ℝ) (e : Fin m) : ℝ :=
  (1 / (D : ℝ)) * Matrix.trace ((U (g.src e))ᵀ * R e * U (g.dst e))

/-- Real `SO(D)` Mother-Primitive Free Coherence Capital. -/
def matFreeCapital {n m D : ℕ} (g : BondGraph n m) (r : ℝ)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (U : Fin n → Matrix (Fin D) (Fin D) ℝ) (k : Fin m → ℝ) : ℝ :=
  ∑ e, k e * matAlign g R U e - ∑ e, clrCost r (k e)

/-- Euclidean ambient gradient `∂(∑_e k_e c_e(U))/∂U_i` on flat `D × D` real matrices. -/
def matAmbientGrad {n m D : ℕ} (g : BondGraph n m)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (U : Fin n → Matrix (Fin D) (Fin D) ℝ) (k : Fin m → ℝ) (i : Fin n) :
    Matrix (Fin D) (Fin D) ℝ :=
  (1 / (D : ℝ)) • ∑ e, k e •
    ((if i = g.src e then R e * U (g.dst e) else 0) +
      (if i = g.dst e then (R e)ᵀ * U (g.src e) else 0))

/-- Skew-symmetric projection `skew(M) = (M - Mᵀ) / 2` onto `𝔰𝔬(D)`. -/
def skewProj {D : ℕ} (M : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  ((1 / 2 : ℝ)) • (M - Mᵀ)

/-- Theorem 5: Real `SO(D)` `CliffordMotherPrimitive` exact Cauchy–Schwarz bounds, local vertex
gauge invariance, and exact joint Riemannian `SO(D)` + `Foundation.CLR` Free-Capital ascent. -/
theorem matrix_mother_primitive_gauge_invariance_and_joint_ascent
    {n m D : ℕ} (hD : 0 < D) (g : BondGraph n m) {r : ℝ} (hr : 0 < r)
    (R : Fin m → Matrix (Fin D) (Fin D) ℝ)
    (hR : ∀ e, (R e)ᵀ * R e = 1) :
    -- (1) Exact Cauchy-Schwarz alignment bounds & flat-transport saturation
    (∀ (U : Fin n → Matrix (Fin D) (Fin D) ℝ), (∀ i, (U i)ᵀ * U i = 1) →
      ∀ e, -1 ≤ matAlign g R U e ∧ matAlign g R U e ≤ 1 ∧
        (R e = U (g.src e) * (U (g.dst e))ᵀ → matAlign g R U e = 1)) ∧
    -- (2) Exact local vertex gauge invariance of alignments and Free Capital
    (∀ (U g_loc : Fin n → Matrix (Fin D) (Fin D) ℝ) (k : Fin m → ℝ),
      (∀ i, (g_loc i)ᵀ * g_loc i = 1) →
      let U' := fun i => g_loc i * U i
      let R' := fun e => g_loc (g.src e) * R e * (g_loc (g.dst e))ᵀ
      (∀ e, matAlign g R' U' e = matAlign g R U e) ∧
      matFreeCapital g r R' U' k = matFreeCapital g r R U k) ∧
    -- (3) Exact joint Riemannian SO(D) + Foundation.CLR autonomous Free-Capital ascent
    (∀ {η_U η_K : ℝ}, 0 ≤ η_U → 0 ≤ η_K →
      ∀ (U : ℝ → Fin n → Matrix (Fin D) (Fin D) ℝ) (k : ℝ → Fin m → ℝ) (t : ℝ),
        (∀ e, 0 < k t e) →
        (∀ i a b, HasDerivAt (fun s => U s i a b)
          ((η_U • (U t i * skewProj ((U t i)ᵀ * matAmbientGrad g R (U t) (k t) i))) a b) t) →
        (∀ e, HasDerivAt (fun s => k s e) (clrDrift η_K r (matAlign g R (U t) e) (k t e)) t) →
        HasDerivAt (fun s => matFreeCapital g r R (U s) (k s))
          (η_U * ∑ i, ∑ a, ∑ b, (skewProj ((U t i)ᵀ * matAmbientGrad g R (U t) (k t) i) a b) ^ 2 +
            ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - matAlign g R (U t) e) ^ 2) t ∧
          0 ≤ deriv (fun s => matFreeCapital g r R (U s) (k s)) t) := by
  have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hD_ne : (D : ℝ) ≠ 0 := hD_pos.ne'
  refine ⟨?_, ?_, ?_⟩
  · -- Part 1: Cauchy-Schwarz on orthogonal matrices
    intro U hU e
    set A := U (g.src e)
    set B := R e * U (g.dst e)
    have hA_frob : ∑ a, ∑ b, (A a b) ^ 2 = (D : ℝ) := by
      have htr : Matrix.trace (Aᵀ * A) = (D : ℝ) := by
        rw [hU (g.src e), Matrix.trace_one, Fintype.card_fin]
      rw [← htr, Matrix.trace]
      simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => by ring
    have hB_orth : Bᵀ * B = 1 := by
      dsimp only [B]
      rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (R e)ᵀ, hR e, Matrix.one_mul,
        hU (g.dst e)]
    have hB_frob : ∑ a, ∑ b, (B a b) ^ 2 = (D : ℝ) := by
      have htr : Matrix.trace (Bᵀ * B) = (D : ℝ) := by
        rw [hB_orth, Matrix.trace_one, Fintype.card_fin]
      rw [← htr, Matrix.trace]
      simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => by ring
    have htr_eq : Matrix.trace (Aᵀ * R e * U (g.dst e)) = ∑ a, ∑ b, A a b * B a b := by
      rw [Matrix.mul_assoc]
      change Matrix.trace (Aᵀ * B) = _
      rw [Matrix.trace]
      simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
      rw [Finset.sum_comm]
    have hle_D : Matrix.trace (Aᵀ * R e * U (g.dst e)) ≤ (D : ℝ) := by
      have hnn : 0 ≤ ∑ a, ∑ b, (A a b - B a b) ^ 2 :=
        Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
      have hexp : ∑ a, ∑ b, (A a b - B a b) ^ 2 =
          (∑ a, ∑ b, (A a b) ^ 2) + (∑ a, ∑ b, (B a b) ^ 2) - 2 * ∑ a, ∑ b, A a b * B a b := by
        simp only [sub_sq, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum]
        ring
      rw [hA_frob, hB_frob, ← htr_eq] at hexp
      linarith
    have hge_negD : -(D : ℝ) ≤ Matrix.trace (Aᵀ * R e * U (g.dst e)) := by
      have hnn : 0 ≤ ∑ a, ∑ b, (A a b + B a b) ^ 2 :=
        Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
      have hexp : ∑ a, ∑ b, (A a b + B a b) ^ 2 =
          (∑ a, ∑ b, (A a b) ^ 2) + (∑ a, ∑ b, (B a b) ^ 2) + 2 * ∑ a, ∑ b, A a b * B a b := by
        simp only [add_sq, Finset.sum_add_distrib, Finset.mul_sum]
        ring
      rw [hA_frob, hB_frob, ← htr_eq] at hexp
      linarith
    refine ⟨?_, ?_, ?_⟩
    · unfold matAlign
      have := mul_le_mul_of_nonneg_left hge_negD (by positivity : (0 : ℝ) ≤ 1 / (D : ℝ))
      have h1 : (1 / (D : ℝ)) * -(D : ℝ) = -1 := by field_simp [hD_ne]
      linarith
    · unfold matAlign
      have := mul_le_mul_of_nonneg_left hle_D (by positivity : (0 : ℝ) ≤ 1 / (D : ℝ))
      have h1 : (1 / (D : ℝ)) * (D : ℝ) = 1 := by field_simp [hD_ne]
      linarith
    · intro hflat
      unfold matAlign
      rw [hflat]
      have h1 : (U (g.src e))ᵀ * (U (g.src e) * (U (g.dst e))ᵀ) * U (g.dst e) = 1 := by
        calc (U (g.src e))ᵀ * (U (g.src e) * (U (g.dst e))ᵀ) * U (g.dst e)
            = ((U (g.src e))ᵀ * U (g.src e)) * ((U (g.dst e))ᵀ * U (g.dst e)) := by
              simp only [Matrix.mul_assoc]
          _ = 1 * 1 := by rw [hU (g.src e), hU (g.dst e)]
          _ = 1 := Matrix.one_mul 1
      rw [h1, Matrix.trace_one, Fintype.card_fin]
      field_simp [hD_ne]
  · -- Part 2: Exact local vertex gauge invariance
    intro U g_loc k hg U' R'
    have halign : ∀ e, matAlign g R' U' e = matAlign g R U e := by
      intro e
      unfold matAlign
      congr 1
      dsimp only [U', R']
      have hprod : (g_loc (g.src e) * U (g.src e))ᵀ *
          (g_loc (g.src e) * R e * (g_loc (g.dst e))ᵀ) *
          (g_loc (g.dst e) * U (g.dst e)) =
          (U (g.src e))ᵀ * R e * U (g.dst e) := by
        rw [Matrix.transpose_mul]
        calc (U (g.src e))ᵀ * (g_loc (g.src e))ᵀ * (g_loc (g.src e) * R e * (g_loc (g.dst e))ᵀ) *
              (g_loc (g.dst e) * U (g.dst e))
            = (U (g.src e))ᵀ * ((g_loc (g.src e))ᵀ * g_loc (g.src e)) * R e *
              ((g_loc (g.dst e))ᵀ * g_loc (g.dst e)) * U (g.dst e) := by
              simp only [Matrix.mul_assoc]
          _ = (U (g.src e))ᵀ * 1 * R e * 1 * U (g.dst e) := by
              rw [hg (g.src e), hg (g.dst e)]
          _ = (U (g.src e))ᵀ * R e * U (g.dst e) := by
              simp only [Matrix.mul_one]
      rw [hprod]
    refine ⟨halign, ?_⟩
    unfold matFreeCapital
    simp only [halign]
  · -- Part 3: Exact joint SO(D) + Foundation.CLR Free-Capital ascent
    intro η_U η_K hηU hηK U k t hpos hU_d hk_d
    set Ω : Fin n → Matrix (Fin D) (Fin D) ℝ :=
      fun i => skewProj ((U t i)ᵀ * matAmbientGrad g R (U t) (k t) i)
    set Ud : Fin n → Matrix (Fin D) (Fin D) ℝ := fun i => η_U • (U t i * Ω i)
    set kd : Fin m → ℝ := fun e => clrDrift η_K r (matAlign g R (U t) e) (k t e)
    -- Derivative of each bond alignment c_e(U(s))
    have hc_deriv : ∀ e, HasDerivAt (fun s => matAlign g R (U s) e)
        ((1 / (D : ℝ)) *
          (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
            Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))) t := by
      intro e
      have hterm : ∀ b a c : Fin D, HasDerivAt
          (fun s => U s (g.src e) a b * R e a c * U s (g.dst e) c b)
          (Ud (g.src e) a b * R e a c * U t (g.dst e) c b +
            U t (g.src e) a b * R e a c * Ud (g.dst e) c b) t := by
        intro b a c
        have h1 := ((hU_d (g.src e) a b).mul_const (R e a c)).mul (hU_d (g.dst e) c b)
        exact h1
      have hsum_tr : HasDerivAt
          (fun s => ∑ b : Fin D, ∑ a : Fin D, ∑ c : Fin D,
            U s (g.src e) a b * R e a c * U s (g.dst e) c b)
          (∑ b : Fin D, ∑ a : Fin D, ∑ c : Fin D,
            (Ud (g.src e) a b * R e a c * U t (g.dst e) c b +
              U t (g.src e) a b * R e a c * Ud (g.dst e) c b)) t := by
        have := HasDerivAt.sum (u := Finset.univ) (fun b _ =>
          HasDerivAt.sum (u := Finset.univ) (fun a _ =>
            HasDerivAt.sum (u := Finset.univ) (fun c _ => hterm b a c)))
        convert this using 1
        funext s; simp
      have htr_fun : (fun s => matAlign g R (U s) e) =
          fun s => (1 / (D : ℝ)) * ∑ b : Fin D, ∑ a : Fin D, ∑ c : Fin D,
            U s (g.src e) a b * R e a c * U s (g.dst e) c b := by
        funext s
        unfold matAlign
        congr 1
        rw [Matrix.trace]
        refine Finset.sum_congr rfl fun b _ => ?_
        simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
        rw [Finset.sum_comm]
      rw [htr_fun]
      have hsc := hsum_tr.const_mul (1 / (D : ℝ))
      convert hsc using 1
      congr 1
      simp only [Finset.sum_add_distrib]
      congr 1
      · rw [Matrix.trace]
        refine Finset.sum_congr rfl fun b _ => ?_
        simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun c _ => by ring
      · rw [Matrix.trace]
        refine Finset.sum_congr rfl fun b _ => ?_
        simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun a _ => by ring
    -- Combine bond terms k_e(s) * c_e(U(s)) - clrCost r (k_e(s))
    have hkc : HasDerivAt (fun s => ∑ e, k s e * matAlign g R (U s) e)
        (∑ e, (kd e * matAlign g R (U t) e +
          k t e * ((1 / (D : ℝ)) *
            (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
              Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))))) t := by
      have := HasDerivAt.sum (u := Finset.univ) (fun e _ => (hk_d e).mul (hc_deriv e))
      convert this using 1; funext s; simp
    have hUcost : HasDerivAt (fun s => ∑ e, clrCost r (k s e))
        (∑ e, clrCostSlope r (k t e) * kd e) t := by
      have := HasDerivAt.sum (u := Finset.univ)
        (fun e _ => (clrCost_hasDerivAt r (k t e) (hpos e)).comp t (hk_d e))
      convert this using 1; funext s; simp
    have htot : HasDerivAt (fun s => matFreeCapital g r R (U s) (k s))
        ((∑ e, (kd e * matAlign g R (U t) e +
          k t e * ((1 / (D : ℝ)) *
            (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
              Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))))) -
          ∑ e, clrCostSlope r (k t e) * kd e) t := by
      unfold matFreeCapital; exact hkc.sub hUcost
    -- Index swap: sum over edges = sum over vertices of Tr(Ud_iᵀ G_i)
    have hswap_U :
        ∑ e, k t e * ((1 / (D : ℝ)) *
          (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
            Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))) =
        ∑ i, Matrix.trace ((Ud i)ᵀ * matAmbientGrad g R (U t) (k t) i) := by
      have hterm_i : ∀ i : Fin n,
          Matrix.trace ((Ud i)ᵀ * matAmbientGrad g R (U t) (k t) i) =
          ∑ e, (1 / (D : ℝ)) * k t e *
            ((if i = g.src e then Matrix.trace ((Ud i)ᵀ * (R e * U t (g.dst e))) else 0) +
              (if i = g.dst e then Matrix.trace ((Ud i)ᵀ * ((R e)ᵀ * U t (g.src e))) else 0)) := by
        intro i
        unfold matAmbientGrad
        rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Matrix.mul_sum, Matrix.trace_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun e _ => ?_
        rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Matrix.mul_add, Matrix.trace_add]
        have h1 : Matrix.trace ((Ud i)ᵀ * (if i = g.src e then R e * U t (g.dst e) else 0)) =
            if i = g.src e then Matrix.trace ((Ud i)ᵀ * (R e * U t (g.dst e))) else 0 := by
          split_ifs <;> simp
        have h2 : Matrix.trace ((Ud i)ᵀ * (if i = g.dst e then (R e)ᵀ * U t (g.src e) else 0)) =
            if i = g.dst e then Matrix.trace ((Ud i)ᵀ * ((R e)ᵀ * U t (g.src e))) else 0 := by
          split_ifs <;> simp
        rw [h1, h2]; ring
      simp_rw [hterm_i]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hsplit : ∑ i : Fin n, (1 / (D : ℝ)) * k t e *
          ((if i = g.src e then Matrix.trace ((Ud i)ᵀ * (R e * U t (g.dst e))) else 0) +
            (if i = g.dst e then Matrix.trace ((Ud i)ᵀ * ((R e)ᵀ * U t (g.src e))) else 0)) =
          (1 / (D : ℝ)) * k t e *
            ((∑ i : Fin n, if i = g.src e then Matrix.trace ((Ud i)ᵀ * (R e * U t (g.dst e))) else 0) +
              (∑ i : Fin n, if i = g.dst e then Matrix.trace ((Ud i)ᵀ * ((R e)ᵀ * U t (g.src e))) else 0)) := by
        rw [← Finset.sum_add_distrib, Finset.mul_sum]
      rw [hsplit]
      have hsrc : ∑ i : Fin n, (if i = g.src e then Matrix.trace ((Ud i)ᵀ * (R e * U t (g.dst e))) else 0) =
          Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) := by
        rw [Finset.sum_ite_eq' Finset.univ (g.src e)]; simp
      have hdst : ∑ i : Fin n, (if i = g.dst e then Matrix.trace ((Ud i)ᵀ * ((R e)ᵀ * U t (g.src e))) else 0) =
          Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))) := by
        rw [Finset.sum_ite_eq' Finset.univ (g.dst e)]; simp
      rw [hsrc, hdst]; ring
    -- Skew inner product: Tr((η_U U_i Ω_i)ᵀ G_i) = η_U * ‖Ω_i‖_F²
    have hskew_id : ∀ i : Fin n,
        Matrix.trace ((Ud i)ᵀ * matAmbientGrad g R (U t) (k t) i) =
        η_U * ∑ a, ∑ b, (Ω i a b) ^ 2 := by
      intro i
      set M := (U t i)ᵀ * matAmbientGrad g R (U t) (k t) i
      have h1 : Matrix.trace ((Ud i)ᵀ * matAmbientGrad g R (U t) (k t) i) =
          η_U * Matrix.trace ((Ω i)ᵀ * M) := by
        dsimp only [Ud, M]
        rw [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.smul_mul, Matrix.trace_smul,
          smul_eq_mul, Matrix.mul_assoc]
      rw [h1]
      congr 1
      have hΩ_skew : (Ω i)ᵀ = -(Ω i) := by
        dsimp only [Ω, skewProj]
        ext a b
        simp only [Matrix.transpose_apply, Matrix.smul_apply, Matrix.sub_apply, Matrix.neg_apply,
          smul_eq_mul]
        ring
      have htr_orth : Matrix.trace ((Ω i)ᵀ * M) = Matrix.trace ((Ω i)ᵀ * Ω i) := by
        have hM_split : M = ((1 / 2 : ℝ) • (M + Mᵀ)) + Ω i := by
          dsimp only [Ω, skewProj]
          ext a b
          simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
            smul_eq_mul]
          ring
        have hsym_zero : Matrix.trace ((Ω i)ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))) = 0 := by
          set S := (1 / 2 : ℝ) • (M + Mᵀ)
          have hS_sym : Sᵀ = S := by
            dsimp only [S]; ext a b
            simp only [Matrix.transpose_apply, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
            ring
          have htr_t : Matrix.trace ((Ω i)ᵀ * S) = Matrix.trace (((Ω i)ᵀ * S)ᵀ) :=
            (Matrix.trace_transpose _).symm
          have hneg : Matrix.trace (((Ω i)ᵀ * S)ᵀ) = -Matrix.trace ((Ω i)ᵀ * S) := by
            rw [Matrix.transpose_mul, hS_sym, Matrix.transpose_transpose, Matrix.trace_mul_comm,
              hΩ_skew, Matrix.neg_mul, Matrix.trace_neg, neg_neg]
          linarith
        conv_lhs => rw [hM_split]
        rw [Matrix.mul_add, Matrix.trace_add, hsym_zero, zero_add]
      rw [htr_orth, Matrix.trace]
      simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    have hcoup_eq :
        ∑ e, (kd e * matAlign g R (U t) e - clrCostSlope r (k t e) * kd e) =
        ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - matAlign g R (U t) e) ^ 2 := by
      refine Finset.sum_congr rfl fun e _ => ?_
      have hmob := clrDrift_eq_mobility_form η_K r (matAlign g R (U t) e) (k t e) (hpos e) hr.ne'
      change kd e * matAlign g R (U t) e - clrCostSlope r (k t e) * kd e = _
      dsimp only [kd]
      rw [hmob]; ring
    have hderiv_eq :
        ((∑ e, (kd e * matAlign g R (U t) e +
          k t e * ((1 / (D : ℝ)) *
            (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
              Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))))) -
          ∑ e, clrCostSlope r (k t e) * kd e) =
        η_U * ∑ i, ∑ a, ∑ b, (Ω i a b) ^ 2 +
          ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - matAlign g R (U t) e) ^ 2 := by
      have hsplit :
          (∑ e, (kd e * matAlign g R (U t) e +
            k t e * ((1 / (D : ℝ)) *
              (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
                Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))))) -
            ∑ e, clrCostSlope r (k t e) * kd e =
          ∑ e, (kd e * matAlign g R (U t) e - clrCostSlope r (k t e) * kd e) +
            ∑ e, k t e * ((1 / (D : ℝ)) *
              (Matrix.trace ((Ud (g.src e))ᵀ * (R e * U t (g.dst e))) +
                Matrix.trace ((Ud (g.dst e))ᵀ * ((R e)ᵀ * U t (g.src e))))) := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]; ring
      rw [hsplit, hcoup_eq, hswap_U]
      simp_rw [hskew_id]
      rw [← Finset.mul_sum]
      ring
    have hmain := htot.congr_deriv hderiv_eq
    refine ⟨hmain, ?_⟩
    rw [hmain.deriv]
    have h1 : 0 ≤ η_U * ∑ i, ∑ a, ∑ b, (Ω i a b) ^ 2 :=
      mul_nonneg hηU (Finset.sum_nonneg fun i _ =>
        Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _)
    have h2 : 0 ≤ ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - matAlign g R (U t) e) ^ 2 :=
      Finset.sum_nonneg fun e _ => mul_nonneg (clrMobility_nonneg η_K _ hηK (hpos e)) (sq_nonneg _)
    linarith

/-- Theorem 6: Abelian `U(1)` (`D = 2`) Clutter Survival Floor at `r = 5`.
Because `cos(π/6) = √3 / 2 > 4 / 5`, EVERY random `U(1)` expander clutter link whose angle lands
in `[-π/6, π/6]` (at least `1/6` of the circle; exact `arccos(4/5)/π ≈ 20.5%`) lies strictly
above `Foundation.CLR`'s death line `4 / 5` and retains a unique strictly positive resting
coupling `K* > 0` with strictly positive healing drift for `0 < K < K*`. -/
theorem abelian_u1_clutter_survival_floor
    {η θ : ℝ} (hη : 0 < η) (hθ : |θ| ≤ Real.pi / 6) :
    4 / (5 : ℝ) < Real.cos θ ∧
      (∃! K_eq, 0 < K_eq ∧ clrDrift η 5 (Real.cos θ) K_eq = 0) ∧
      (∀ K_eq, 0 < K_eq → clrDrift η 5 (Real.cos θ) K_eq = 0 →
        ∀ K, 0 < K → K < K_eq → 0 < clrDrift η 5 (Real.cos θ) K) := by
  have hcos_ge : Real.sqrt 3 / 2 ≤ Real.cos θ := by
    have h1 : Real.cos (Real.pi / 6) ≤ Real.cos |θ| :=
      Real.strictAntiOn_cos.antitoneOn
        ⟨abs_nonneg θ, by linarith [Real.pi_pos]⟩
        ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩ hθ
    rw [Real.cos_abs, Real.cos_pi_div_six] at h1
    exact h1
  have hsqrt_gt : 4 / (5 : ℝ) < Real.sqrt 3 / 2 := by
    have hsq : (8 / 5 : ℝ) ^ 2 < (Real.sqrt 3) ^ 2 := by
      rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)]
      norm_num
    have h85 : 8 / (5 : ℝ) < Real.sqrt 3 := by
      nlinarith [Real.sqrt_nonneg 3]
    linarith
  have hsuper : 4 / (5 : ℝ) < Real.cos θ := lt_of_lt_of_le hsqrt_gt hcos_ge
  have hex : ∃! K_eq, 0 < K_eq ∧ clrDrift η 5 (Real.cos θ) K_eq = 0 :=
    (clr_resting_existsUnique_iff hη (by norm_num : (0 : ℝ) < 5)).mpr hsuper
  refine ⟨hsuper, hex, ?_⟩
  intro K_eq hKeq hrest K hK hKlt
  have hslope_eq : clrCostSlope 5 K_eq = Real.cos θ :=
    (clrDrift_eq_zero_iff hη.ne' (by norm_num : (5 : ℝ) ≠ 0) hKeq).mp hrest
  have hslope_lt : clrCostSlope 5 K < clrCostSlope 5 K_eq :=
    clrCostSlope_strictMonoOn (by norm_num : (0 : ℝ) < 5) (Set.mem_Ioi.mpr hK) (Set.mem_Ioi.mpr hKeq) hKlt
  rw [clrDrift_eq_mobility_form η 5 (Real.cos θ) K hK (by norm_num : (5 : ℝ) ≠ 0)]
  have hm : 0 < clrMobility η K := mul_pos hη (R0_pos_of_pos K hK)
  nlinarith

/-- Signed permutation matrix `W(π, s)` in the finite hyperoctahedral orthogonal group `B_D ⊂ O(D)`. -/
def signedPermMat {D : ℕ} (π : Equiv.Perm (Fin D)) (s : Fin D → Bool) :
    Matrix (Fin D) (Fin D) ℝ :=
  Matrix.of fun a b => if π a = b then (if s a then (1 : ℝ) else -1) else 0

/-- Theorem 7: Non-Abelian `SO(D)` Concentration of Measure & Exact `O(1/D²)` Clutter Evaporation.
(1) For ANY probability space `(Ω, μ)` and random `D × D` matrix `W` satisfying orthogonal
    second-moment isotropy `∫ W_{aa} W_{bb} dμ = (1/D) δ_{ab}` (exact for Haar `SO(D)`, `D ≥ 3`),
    the normalized trace `c(W) = (1/D) Tr(W)` satisfies `∫ c(W)² dμ = 1 / D²` and Chebyshev
    survival bound `μ.real {|c(W)| ≥ c_crit} ≤ 1 / (c_crit² D²)` (at `c_crit = 4/5, D = 8`,
    `< 1/40` vs. Abelian `U(1)`'s `≥ 1/6` floor).
(2) Explicit zero-assumption finite orthogonal group witness `B_D` (signed permutations of order
    `2^D D!`): every `W(π, s)` is orthogonal (`Wᵀ W = 1`), and its exact finite uniform mean of
    `((1/D) Tr W)²` equals `1 / D²` identically for every `D ≥ 1`. -/
theorem nonabelian_sod_trace_concentration_chebyshev
    {D : ℕ} (hD : 0 < D) :
    -- (1) General isotropic probability law (covers Haar SO(D) for D >= 3)
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      [MeasureTheory.IsProbabilityMeasure μ]
      (W : Ω → Matrix (Fin D) (Fin D) ℝ),
      (∀ a b, MeasureTheory.Integrable (fun ω => W ω a a * W ω b b) μ) →
      (∀ a b, ∫ ω, W ω a a * W ω b b ∂μ = if a = b then (1 : ℝ) / (D : ℝ) else 0) →
      (∫ ω, ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2 ∂μ = 1 / (D : ℝ) ^ 2) ∧
      (∀ {c_crit : ℝ}, 0 < c_crit →
        μ.real {ω | c_crit ≤ |(1 / (D : ℝ)) * Matrix.trace (W ω)|} ≤
          1 / (c_crit ^ 2 * (D : ℝ) ^ 2))) ∧
    -- (2) Concrete finite orthogonal group B_D witness (zero measure assumption)
    ((∀ (π : Equiv.Perm (Fin D)) (s : Fin D → Bool),
        (signedPermMat π s)ᵀ * signedPermMat π s = 1) ∧
      ((∑ π : Equiv.Perm (Fin D), ∑ s : Fin D → Bool,
          ((1 / (D : ℝ)) * Matrix.trace (signedPermMat π s)) ^ 2) /
          ((Fintype.card (Equiv.Perm (Fin D)) * Fintype.card (Fin D → Bool) : ℕ) : ℝ) =
        1 / (D : ℝ) ^ 2)) ∧
    -- (3) Explicit numerical gap at c_crit = 4/5, D = 8 (< 1/40 vs U(1) >= 1/6)
    (1 / ((4 / (5 : ℝ)) ^ 2 * (8 : ℝ) ^ 2) < 1 / (40 : ℝ)) := by
  have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hD_ne : (D : ℝ) ≠ 0 := hD_pos.ne'
  refine ⟨?_, ?_, by norm_num⟩
  · -- Part 1: General isotropic probability space + Chebyshev
    intro Ω _ μ _ W hint hiso
    have htr_sq : ∀ ω, ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2 =
        (1 / (D : ℝ) ^ 2) * ∑ a : Fin D, ∑ b : Fin D, W ω a a * W ω b b := by
      intro ω
      rw [Matrix.trace, mul_pow, one_div, inv_pow, ← one_div]
      congr 1
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by simp only [Matrix.diag_apply]
    have hint_double : MeasureTheory.Integrable
        (fun ω => ∑ a : Fin D, ∑ b : Fin D, W ω a a * W ω b b) μ :=
      MeasureTheory.integrable_finsetSum _ fun a _ =>
        MeasureTheory.integrable_finsetSum _ fun b _ => hint a b
    have hint_sq : MeasureTheory.Integrable (fun ω => ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2) μ := by
      simp_rw [htr_sq]
      exact hint_double.const_mul (1 / (D : ℝ) ^ 2)
    have hmean : ∫ ω, ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2 ∂μ = 1 / (D : ℝ) ^ 2 := by
      simp_rw [htr_sq]
      rw [MeasureTheory.integral_const_mul]
      have hsum_int : ∫ ω, (∑ a : Fin D, ∑ b : Fin D, W ω a a * W ω b b) ∂μ =
          ∑ a : Fin D, ∑ b : Fin D, ∫ ω, W ω a a * W ω b b ∂μ := by
        rw [MeasureTheory.integral_finsetSum _ (fun a _ =>
          MeasureTheory.integrable_finsetSum _ (fun b _ => hint a b))]
        refine Finset.sum_congr rfl fun a _ =>
          MeasureTheory.integral_finsetSum _ (fun b _ => hint a b)
      rw [hsum_int]
      have heval : ∑ a : Fin D, ∑ b : Fin D, ∫ ω, W ω a a * W ω b b ∂μ = (1 : ℝ) := by
        simp_rw [hiso]
        have hinner : ∀ a : Fin D,
            (∑ b : Fin D, if a = b then (1 : ℝ) / (D : ℝ) else 0) = 1 / (D : ℝ) := by
          intro a
          rw [Finset.sum_ite_eq Finset.univ a]; simp
        simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hD_ne]
      rw [heval, mul_one]
    refine ⟨hmean, ?_⟩
    intro c_crit hc
    have hset : {ω | c_crit ≤ |(1 / (D : ℝ)) * Matrix.trace (W ω)|} ⊆
        {ω | c_crit ^ 2 ≤ ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2} := by
      intro ω hω
      rw [Set.mem_setOf_eq] at hω ⊢
      rw [← sq_abs ((1 / (D : ℝ)) * Matrix.trace (W ω))]
      nlinarith [hc, hω]
    have hmono := MeasureTheory.measureReal_mono (μ := μ) hset
    have hmarkov := MeasureTheory.mul_meas_ge_le_integral_of_nonneg
      (μ := μ) (f := fun ω => ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2)
      (Filter.Eventually.of_forall fun ω => sq_nonneg _) hint_sq (c_crit ^ 2)
    rw [hmean] at hmarkov
    have hc2 : 0 < c_crit ^ 2 := sq_pos_of_pos hc
    have hdiv : μ.real {ω | c_crit ^ 2 ≤ ((1 / (D : ℝ)) * Matrix.trace (W ω)) ^ 2} ≤
        (1 / (D : ℝ) ^ 2) / c_crit ^ 2 := (le_div_iff₀' hc2).mpr hmarkov
    have hrew : (1 / (D : ℝ) ^ 2) / c_crit ^ 2 = 1 / (c_crit ^ 2 * (D : ℝ) ^ 2) := by
      field_simp [hD_ne, hc.ne']
    linarith
  · -- Part 2: Finite hyperoctahedral orthogonal group B_D witness
    constructor
    · intro π s
      ext a b
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, signedPermMat, Matrix.of_apply]
      have hterm : ∀ c : Fin D,
          (if π c = a then (if s c then (1 : ℝ) else -1) else 0) *
            (if π c = b then (if s c then (1 : ℝ) else -1) else 0) =
          if c = π.symm a then (if a = b then (1 : ℝ) else 0) else 0 := by
        intro c
        by_cases hca : c = π.symm a
        · subst hca
          simp only [Equiv.apply_symm_apply, ite_true]
          by_cases hab : a = b
          · subst hab; simp only [ite_true]; split_ifs <;> ring
          · simp only [hab, ite_false, mul_zero]
        · have hne : π c ≠ a := fun h => hca (by rw [← h, Equiv.symm_apply_apply])
          simp [hne, hca]
      simp_rw [hterm]
      rw [Finset.sum_ite_eq' Finset.univ (π.symm a)]
      simp
    · -- Exact finite average over B_D equals 1 / D²
      set N_perm : ℝ := (Fintype.card (Equiv.Perm (Fin D)) : ℝ)
      set N_sign : ℝ := (Fintype.card (Fin D → Bool) : ℝ)
      have hNp : (0 : ℝ) < N_perm := by
        dsimp only [N_perm]; exact_mod_cast Fintype.card_pos (α := Equiv.Perm (Fin D))
      have hNs : (0 : ℝ) < N_sign := by
        dsimp only [N_sign]; exact_mod_cast Fintype.card_pos (α := Fin D → Bool)
      have hsign_orth : ∀ (a b : Fin D),
          ∑ s : Fin D → Bool,
            (if s a then (1 : ℝ) else -1) * (if s b then (1 : ℝ) else -1) =
            if a = b then N_sign else 0 := by
        intro a b
        by_cases hab : a = b
        · subst hab
          have h1 : ∀ s : Fin D → Bool,
              (if s a then (1 : ℝ) else -1) * (if s a then (1 : ℝ) else -1) = 1 := by
            intro s; split_ifs <;> ring
          simp_rw [h1, ite_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]; rfl
        · simp only [hab, ite_false]
          let flip : (Fin D → Bool) ≃ (Fin D → Bool) :=
            { toFun := fun s i => if i = a then !s a else s i
              invFun := fun s i => if i = a then !s a else s i
              left_inv := fun s => by funext i; by_cases hi : i = a <;> simp [hi]
              right_inv := fun s => by funext i; by_cases hi : i = a <;> simp [hi] }
          have hneg : ∑ s : Fin D → Bool,
              (if s a then (1 : ℝ) else -1) * (if s b then (1 : ℝ) else -1) =
              -(∑ s : Fin D → Bool,
                (if s a then (1 : ℝ) else -1) * (if s b then (1 : ℝ) else -1)) := by
            conv_lhs =>
              rw [← Equiv.sum_comp flip]
            rw [← Finset.sum_neg_distrib]
            refine Finset.sum_congr rfl fun s _ => ?_
            have hba : b ≠ a := Ne.symm hab
            simp only [flip, Equiv.coe_fn_mk, ite_true, hba, ite_false]
            cases s a <;> cases s b <;> norm_num
          linarith
      have hinner_s : ∀ π : Equiv.Perm (Fin D),
          ∑ s : Fin D → Bool, (Matrix.trace (signedPermMat π s)) ^ 2 =
            N_sign * ∑ a : Fin D, (if π a = a then (1 : ℝ) else 0) := by
        intro π
        have htr_sq : ∀ s : Fin D → Bool,
            (Matrix.trace (signedPermMat π s)) ^ 2 =
            ∑ a : Fin D, ∑ b : Fin D,
              (if π a = a then (1 : ℝ) else 0) * (if π b = b then (1 : ℝ) else 0) *
              ((if s a then (1 : ℝ) else -1) * (if s b then (1 : ℝ) else -1)) := by
          intro s
          rw [Matrix.trace, sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => ?_
          simp only [Matrix.diag_apply, signedPermMat, Matrix.of_apply]
          split_ifs <;> ring
        simp_rw [htr_sq]
        rw [Finset.sum_comm]
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_comm]
        have hpull : ∀ b : Fin D,
            ∑ s : Fin D → Bool,
              (if π a = a then (1 : ℝ) else 0) * (if π b = b then (1 : ℝ) else 0) *
              ((if s a then (1 : ℝ) else -1) * (if s b then (1 : ℝ) else -1)) =
            (if π a = a then (1 : ℝ) else 0) * (if π b = b then (1 : ℝ) else 0) *
              (if a = b then N_sign else 0) := by
          intro b
          rw [← Finset.mul_sum, hsign_orth a b]
        simp_rw [hpull]
        have hcollapse : (∑ b : Fin D,
            (if π a = a then (1 : ℝ) else 0) * (if π b = b then (1 : ℝ) else 0) *
              (if a = b then N_sign else 0)) =
            (if π a = a then (1 : ℝ) else 0) * (if π a = a then (1 : ℝ) else 0) * N_sign := by
          have h1 : ∀ b : Fin D,
              (if π a = a then (1 : ℝ) else 0) * (if π b = b then (1 : ℝ) else 0) *
                (if a = b then N_sign else 0) =
              if b = a then (if π a = a then (1 : ℝ) else 0) * (if π a = a then (1 : ℝ) else 0) * N_sign
              else 0 := by
            intro b
            by_cases hba : b = a
            · subst hba; simp
            · have hab : a ≠ b := Ne.symm hba; simp [hba, hab]
          simp_rw [h1, Finset.sum_ite_eq' Finset.univ a, Finset.mem_univ, ite_true]
        rw [hcollapse]
        split_ifs <;> ring
      -- Fixed-point count averaged over Equiv.Perm (Fin D) equals 1
      have hfix_sum :
          ∑ π : Equiv.Perm (Fin D), ∑ a : Fin D, (if π a = a then (1 : ℝ) else 0) = N_perm := by
        rw [Finset.sum_comm]
        have hfix_a : ∀ a : Fin D,
            (D : ℝ) * ∑ π : Equiv.Perm (Fin D), (if π a = a then (1 : ℝ) else 0) = N_perm := by
          intro a
          have hshift : ∀ b : Fin D,
              ∑ π : Equiv.Perm (Fin D), (if π a = b then (1 : ℝ) else 0) =
              ∑ π : Equiv.Perm (Fin D), (if π a = a then (1 : ℝ) else 0) := by
            intro b
            let τ := Equiv.swap a b
            let lmul : Equiv.Perm (Fin D) ≃ Equiv.Perm (Fin D) :=
              { toFun := fun π => τ * π
                invFun := fun π => τ * π
                left_inv := fun π => by ext x; simp [τ]
                right_inv := fun π => by ext x; simp [τ] }
            rw [← Equiv.sum_comp lmul]
            refine Finset.sum_congr rfl fun π _ => ?_
            have hiff : (lmul π) a = b ↔ π a = a := by
              simp only [lmul, Equiv.coe_fn_mk, Equiv.Perm.mul_apply, τ]
              constructor
              · intro h
                have h2 := congrArg (Equiv.swap a b) h
                simpa using h2
              · intro h; rw [h, Equiv.swap_apply_left]
            simp [hiff]
          have htot : ∑ b : Fin D, ∑ π : Equiv.Perm (Fin D), (if π a = b then (1 : ℝ) else 0) = N_perm := by
            rw [Finset.sum_comm]
            have h1 : ∀ π : Equiv.Perm (Fin D),
                ∑ b : Fin D, (if π a = b then (1 : ℝ) else 0) = 1 := by
              intro π
              rw [Finset.sum_ite_eq Finset.univ (π a)]; simp
            simp_rw [h1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]; rfl
          simp_rw [hshift, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at htot
          exact htot
        have hsum_eq : ∑ a : Fin D, ∑ π : Equiv.Perm (Fin D), (if π a = a then (1 : ℝ) else 0) =
            ∑ _a : Fin D, (N_perm / (D : ℝ)) := by
          refine Finset.sum_congr rfl fun a _ => ?_
          have := hfix_a a
          rw [eq_div_iff hD_ne]; linarith
        rw [hsum_eq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hD_ne]
      have hnum :
          ∑ π : Equiv.Perm (Fin D), ∑ s : Fin D → Bool,
            ((1 / (D : ℝ)) * Matrix.trace (signedPermMat π s)) ^ 2 =
          (1 / (D : ℝ) ^ 2) * (N_sign * N_perm) := by
        have hpull : ∀ π : Equiv.Perm (Fin D),
            ∑ s : Fin D → Bool, ((1 / (D : ℝ)) * Matrix.trace (signedPermMat π s)) ^ 2 =
            (1 / (D : ℝ) ^ 2) * ∑ s : Fin D → Bool, (Matrix.trace (signedPermMat π s)) ^ 2 := by
          intro π
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun s _ => by ring
        simp_rw [hpull, ← Finset.mul_sum, hinner_s, ← Finset.mul_sum, hfix_sum]
      rw [hnum]
      push_cast
      change ((1 / (D : ℝ) ^ 2) * (N_sign * N_perm)) / (N_perm * N_sign) = 1 / (D : ℝ) ^ 2
      field_simp [hD_ne, hNp.ne', hNs.ne']

/-- Theorem 8: Expander-Evaporation Buried-Seam Uncloaking Upper Bound & Unit-Drop Frozen-Bypass
Lower Bound (covering potentials with `|v(src) - v(dst)| = 1` across each bypass edge, e.g. step
potentials or direct pin-to-pin bypasses — NOT a general lower bound on relaxed DC effective
conductance through multi-hop series paths). -/
theorem expander_evaporation_buried_seam_uncloaking_and_frozen_bypass
    {n m : ℕ} (g : BondGraph n m) (k : Fin m → ℝ)
    (isSeam isClutter : Fin m → Bool)
    (hk_nn : ∀ e, 0 ≤ k e) :
    -- (1) Evaporated-expander uncloaking upper bound via step test potential
    (∀ (v : Fin n → ℝ) (ε_s ε_c : ℝ),
      0 ≤ ε_s → 0 ≤ ε_c →
      (∀ e, isSeam e = false → isClutter e = false → v (g.src e) = v (g.dst e)) →
      (∀ e, |v (g.src e) - v (g.dst e)| ≤ 1) →
      (∀ e, isSeam e = true → k e ≤ ε_s) →
      (∀ e, isClutter e = true → k e ≤ ε_c) →
      ∑ e, k e * (v (g.src e) - v (g.dst e)) ^ 2 ≤
        ((Finset.univ.filter (fun e => isSeam e = true)).card : ℝ) * ε_s +
          ((Finset.univ.filter (fun e => isClutter e = true)).card : ℝ) * ε_c) ∧
    -- (2) Frozen cross-seam bypass lower bound even when seam is 100% severed (k_seam = 0)
    (∀ (v : Fin n → ℝ) (K_star : ℝ) (isCrossBypass : Fin m → Bool),
      0 ≤ K_star →
      (∀ e, isCrossBypass e = true → K_star ≤ k e ∧ |v (g.src e) - v (g.dst e)| = 1) →
      ((Finset.univ.filter (fun e => isCrossBypass e = true)).card : ℝ) * K_star ≤
        ∑ e, k e * (v (g.src e) - v (g.dst e)) ^ 2) := by
  constructor
  · intro v ε_s ε_c hεs hεc hflat hdiff hseam hclut
    have hpt : ∀ e : Fin m,
        k e * (v (g.src e) - v (g.dst e)) ^ 2 ≤
        (if isSeam e = true then ε_s else 0) + (if isClutter e = true then ε_c else 0) := by
      intro e
      have hd2 : (v (g.src e) - v (g.dst e)) ^ 2 ≤ 1 := by
        rw [← sq_abs]
        nlinarith [abs_nonneg (v (g.src e) - v (g.dst e)), hdiff e]
      by_cases hs : isSeam e = true
      · simp only [hs, ite_true]
        have h1 : k e * (v (g.src e) - v (g.dst e)) ^ 2 ≤ ε_s := by
          calc k e * (v (g.src e) - v (g.dst e)) ^ 2
              ≤ k e * 1 := mul_le_mul_of_nonneg_left hd2 (hk_nn e)
            _ = k e := mul_one _
            _ ≤ ε_s := hseam e hs
        have h2 : 0 ≤ if isClutter e = true then ε_c else 0 := by split_ifs <;> linarith
        linarith
      · by_cases hc : isClutter e = true
        · simp [hs, hc]
          calc k e * (v (g.src e) - v (g.dst e)) ^ 2
              ≤ k e * 1 := mul_le_mul_of_nonneg_left hd2 (hk_nn e)
            _ = k e := mul_one _
            _ ≤ ε_c := hclut e hc
        · have hsf : isSeam e = false := Bool.eq_false_iff.mpr hs
          have hcf : isClutter e = false := Bool.eq_false_iff.mpr hc
          have heq := hflat e hsf hcf
          simp [hs, hc, heq]
    calc ∑ e, k e * (v (g.src e) - v (g.dst e)) ^ 2
        ≤ ∑ e, ((if isSeam e = true then ε_s else 0) + (if isClutter e = true then ε_c else 0)) :=
          Finset.sum_le_sum fun e _ => hpt e
      _ = (∑ e, if isSeam e = true then ε_s else 0) + (∑ e, if isClutter e = true then ε_c else 0) :=
          Finset.sum_add_distrib
      _ = ((Finset.univ.filter (fun e => isSeam e = true)).card : ℝ) * ε_s +
            ((Finset.univ.filter (fun e => isClutter e = true)).card : ℝ) * ε_c := by
          simp [Finset.sum_ite, Finset.sum_const, nsmul_eq_mul]
  · intro v K_star isCrossBypass hKs hcb
    have hpt : ∀ e : Fin m,
        (if isCrossBypass e = true then K_star else 0) ≤
        k e * (v (g.src e) - v (g.dst e)) ^ 2 := by
      intro e
      by_cases h : isCrossBypass e = true
      · simp only [h, ite_true]
        rcases hcb e h with ⟨hkge, hv1⟩
        have hv2 : (v (g.src e) - v (g.dst e)) ^ 2 = 1 := by
          rw [← sq_abs, hv1, one_pow]
        rw [hv2, mul_one]; exact hkge
      · simp [h]
        exact mul_nonneg (hk_nn e) (sq_nonneg _)
    calc ((Finset.univ.filter (fun e => isCrossBypass e = true)).card : ℝ) * K_star
        = ∑ e, if isCrossBypass e = true then K_star else 0 := by
          simp [Finset.sum_ite, Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ e, k e * (v (g.src e) - v (g.dst e)) ^ 2 :=
          Finset.sum_le_sum fun e _ => hpt e

/-- Theorem 9: Pure Frustrated-Expander Zero-Hallucination Extinction Theorem.
For ANY `C¹` positive bond trajectory obeying `Foundation.CLR` under strictly subcritical
alignment `c(s) ≤ c_max < 4 / r` on `[0, T]`, using `Foundation.Rung0.SettledLattice.R0_lt_half`,
proves uniform non-asymptotic exponential extinction `K(t) ≤ K(0) * exp(-γ_ext * t)` with
strictly positive extinction rate `γ_ext = η * (2 / r - max c_max 0 / 2) > 0`. -/
theorem pure_frustrated_expander_zero_hallucination
    {η r c_max T : ℝ} (hη : 0 < η) (hr : 0 < r) (hsub : c_max < 4 / r) (hT : 0 ≤ T)
    (c K : ℝ → ℝ)
    (hK_pos : ∀ s ∈ Set.Icc (0 : ℝ) T, 0 < K s)
    (hc_le : ∀ s ∈ Set.Icc (0 : ℝ) T, c s ≤ c_max)
    (hK_deriv : ∀ s ∈ Set.Icc (0 : ℝ) T, HasDerivAt K (clrDrift η r (c s) (K s)) s) :
    let γ_ext := η * (2 / r - max c_max 0 / 2)
    0 < γ_ext ∧ ∀ t ∈ Set.Icc (0 : ℝ) T, K t ≤ K 0 * Real.exp (-γ_ext * t) := by
  intro γ_ext
  have hγ_pos : 0 < γ_ext := by
    have hmax : max c_max 0 < 4 / r := max_lt hsub (by positivity)
    have h42 : (4 : ℝ) / r = 2 * (2 / r) := by ring
    dsimp only [γ_ext]
    nlinarith
  refine ⟨hγ_pos, ?_⟩
  let g : ℝ → ℝ := fun s => K s * Real.exp (γ_ext * s)
  have hg_deriv : ∀ s ∈ Set.Icc (0 : ℝ) T,
      HasDerivAt g ((clrDrift η r (c s) (K s) + γ_ext * K s) * Real.exp (γ_ext * s)) s := by
    intro s hs
    have hexp : HasDerivAt (fun x => Real.exp (γ_ext * x)) (γ_ext * Real.exp (γ_ext * s)) s := by
      have hlin : HasDerivAt (fun x => γ_ext * x) γ_ext s := by
        simpa using (hasDerivAt_id s).const_mul γ_ext
      convert (Real.hasDerivAt_exp (γ_ext * s)).comp s hlin using 1
      ring
    convert (hK_deriv s hs).mul hexp using 1
    ring
  have hg_nonpos : ∀ s ∈ Set.Icc (0 : ℝ) T, deriv g s ≤ 0 := by
    intro s hs
    rw [(hg_deriv s hs).deriv]
    have hKs := hK_pos s hs
    have hR_pos : 0 < Foundation.Bessel.R0 (K s) := R0_pos_of_pos (K s) hKs
    have hR_lt : Foundation.Bessel.R0 (K s) < K s / 2 := R0_lt_half hKs
    have hcs_le : c s ≤ max c_max 0 := le_trans (hc_le s hs) (le_max_left _ _)
    have hterm : c s * Foundation.Bessel.R0 (K s) ≤ max c_max 0 * (K s / 2) := by
      calc c s * Foundation.Bessel.R0 (K s)
          ≤ max c_max 0 * Foundation.Bessel.R0 (K s) :=
            mul_le_mul_of_nonneg_right hcs_le hR_pos.le
        _ ≤ max c_max 0 * (K s / 2) :=
            mul_le_mul_of_nonneg_left hR_lt.le (le_max_right _ _)
    have hbr : clrDrift η r (c s) (K s) + γ_ext * K s ≤ 0 := by
      have h2r : 2 * K s / r = (2 / r) * K s := by ring
      unfold clrDrift; dsimp only [γ_ext]; nlinarith
    exact mul_nonpos_of_nonpos_of_nonneg hbr (Real.exp_pos _).le
  have hg_cont : ContinuousOn g (Set.Icc (0 : ℝ) T) :=
    fun s hs => (hg_deriv s hs).continuousAt.continuousWithinAt
  have hg_anti : AntitoneOn g (Set.Icc (0 : ℝ) T) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hg_cont ?_ ?_
    · intro s hs
      exact (hg_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      exact hg_nonpos s (interior_subset hs)
  intro t ht
  have hle : g t ≤ g 0 := hg_anti ⟨le_refl 0, hT⟩ ht ht.1
  dsimp only [g] at hle
  rw [mul_zero, Real.exp_zero, mul_one] at hle
  have hmul := mul_le_mul_of_nonneg_right hle (Real.exp_pos (-γ_ext * t)).le
  have hcan : Real.exp (γ_ext * t) * Real.exp (-γ_ext * t) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  calc K t = K t * (Real.exp (γ_ext * t) * Real.exp (-γ_ext * t)) := by rw [hcan, mul_one]
    _ = (K t * Real.exp (γ_ext * t)) * Real.exp (-γ_ext * t) := by ring
    _ ≤ K 0 * Real.exp (-γ_ext * t) := hmul

/-- Theorem 10: Direct joint invocation of Foundation `CliffordMotherPrimitive`,
`JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, and Rung-2
Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) for Experiment `R-J20`. -/
theorem foundation_clifford_mother_and_module92_bridge_rj20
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
  exact ⟨hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.OppositeWorldExpanderDecloaking
