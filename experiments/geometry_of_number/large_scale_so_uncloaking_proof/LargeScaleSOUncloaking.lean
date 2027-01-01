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
# Lean 4 Formal Companion — Experiment `R-J22` (`LargeScaleSOUncloaking.lean`)

Directly imports `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) and proves 6
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) establishing the mathematical foundations of
Experiment `R-J22` (*Large-Scale Coordinate-Free Uncloaking, Spectral Occlusion, Girth-6 Diamond,
& the `SO(D)` Clutter Scaling Law*):

1. **`spectral_rank_overflow_obstruction_and_local_gauge_freedom`:**
   (a) **Exact Fixed-Rank Spectral Obstruction & Two-Band Spectral Occlusion (Bessel / Eckart–Young
       Subspace Trace Bound):** For ANY orthonormal signal basis of rank `C * D` and ANY rank-`k`
       orthonormal projector frame `u : Fin k → ℝ^M`, total captured signal energy satisfies
       `E_cap ≤ k`, captured fraction `≤ k / (C D)`, unrecovered fraction `≥ 1 - k / (C D)`, and
       for any two-band partition `S ⊔ Sᶜ`, `E(Sᶜ) ≤ k - E(S)` (`E(S) = k ⇒ E(Sᶜ) = 0`).
       In `R-J22`'s heterogeneous atlas (2 cracked `16×16` 2D `NN+NNN` sheets + 2 cracked `8×8×4`
       3D cubic crystals, `N = 1,024`, `D = 8`), Band A contributes `192` eigenvalues strictly above
       `λ = 6.0`, so low/moderate ranks `k ∈ {32, 64, 128} < 192` are occluded on Band B whereas
       higher ranks `k ∈ {256, 384, 512} > 192` progressively recover Band B;
   (b) **Zero Rank Ceiling for Local `SO(D)` Gauge Frames:** On ANY graph with `C` vertex-disjoint
       flat gauge-twisted components (`R_e = G_u G_vᵀ`) and arbitrary independent component
       orientations `Q_c ∈ O(D)`, setting `U_i = G_i Q_{comp(i)}` achieves exact maximum alignment
       `c_e = 1` simultaneously on EVERY intra-component edge across all `C` components regardless
       of `C * D` or degree heterogeneity (fixed-point capacity; finite-time convergence from
       random start is empirical).
2. **`so_d_clutter_variance_concentration_and_bbp_contrast`:**
   (a) **Exact `1 / D²` Haar-Isotropic Concentration & `d_c / D` Scaling:** Under exact Haar `O(D)`
       second moments `𝔼[W_{ab} W_{cd}] = (1/D) δ_{ac} δ_{bd}`, a random clutter edge's normalized
       alignment `Tr(W)/D` has exact variance `1 / D²`, the sum of `d_c` uncorrelated clutter
       alignments has variance `d_c / D²`, and the linear clutter force projected onto any fixed
       tangent matrix `X` has variance `‖X‖_F² / D³` — giving a single-mode equilibrium deflection
       variance proportional to `(d_c / (d_s² D)) (K_c / K_s)²`;
   (b) **D-Independent Algebraic BBP Surrogate Contrast:** For `d_s > √(d_c - 1)` (`d_c ≥ 2`), the
       spiked-model location `d_s + (d_c - 1) / d_s` exceeds the bulk edge `2 √(d_c - 1)` by
       `(d_s - √(d_c - 1))² / d_s > 0`, and the `D`-independent BBP-type overlap surrogate
       `1 - (d_c - 1) / d_s²` evaluates to `13/36 ≈ 0.361` at `3D 4×` and `7/36 ≈ 0.194` at `3D 5×`
       (algebraic surrogate — exact Kesten–McKay regular-graph eigenvector overlaps differ slightly,
       ~`0.384` and ~`0.230`; finite-`N` `SO(D)` spin-glass thresholds are empirical).
3. **`girth6_diamond_111_zero_short_cycles_and_cleavage_stability`:**
   (a) **Exact Girth `≥ 6` (`n_3 = n_4 = n_5 = 0`) on `(111)`-Cleavage Lonsdaleite Diamond:**
       For ALL `L_k ≥ 1` and ALL `L1 ≥ 3, L2 ≥ 3`, proves the 3D `(111)`-cleavage diamond graph
       is bipartite (ZERO 3-cycles and ZERO 5-cycles) AND no two distinct vertices share two
       distinct common neighbors (ZERO 4-cycles!) — proving BOTH one-pass triangle holonomy
       AND one-pass 4-cycle (square) holonomy have ZERO structural buried loops;
   (b) **`(111)` vs `(100)` Cleavage Trap-Escape Contrast:** At `β = 7/20 = 0.35`, `(111)` cleavage
       preserves `d_seam = 3` intra-bilayer bonds (`3 * 0.35 = 21/20 > 1`, flipping the single-captor
       antipodal trap strictly UNSTABLE on `O(D)`), whereas `(100)` cleavage leaves `d_seam = 2`
       (`2 * 0.35 = 7/10 < 1`, leaving the antipodal trap strictly locally STABLE).
4. **`post_pulse_exponential_residual_decay_and_ascent`:**
   (a) Exact autonomous post-pulse `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR`
       Free-Capital ascent `dF_mat / dt ≥ 0` (zero permanent floor);
   (b) Exact subcritical exponential decay `K(t) ≤ (β K*) exp(-γ t)` (`γ = η (2/r - max(c_max, 0)/2) > 0`),
       and exact squaring of exponential suppression when doubling `T_2 = 180 → 360` at `r = 5, η_K = 0.30`.
5. **`surface_area_rim_leak_scaling_and_interior_leaf_shield`:**
   (a) Exact rim surface-area failure scaling `1 - (1 - p)^A_1 < 1 - (1 - p)^A_2` for `A_1 < A_2`
       and `0 < p < 1`, with Bernoulli union bound `1 - (1 - p)^A ≤ A * p`;
   (b) Exact unpinned-rim leaf zero-current shield (interior-port electrodes) and rigid antipodal
       multi-site shard destabilization whenever `b_ext * β > w_cap`.
6. **`foundation_clifford_clr_anchor_rj22`:**
   Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) anchor bundling `Bessel.R0_lt_half`,
   `U(1)` `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`,
   `CliffordMotherPrimitive` (`U(1)` + `SU(2)`), and Rung-2 Module 92.
-/

namespace Platonic.LargeScaleSOUncloaking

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

/-- Euclidean dot product in `ℝ^M`. -/
def vecDot {M : ℕ} (x y : Fin M → ℝ) : ℝ :=
  ∑ i : Fin M, x i * y i

/-- Graph Dirichlet energy `∑ e, k e * (V (src e) - V (dst e))²`. -/
def dirichletEnergy {n m : ℕ} (g : BondGraph n m) (k : Fin m → ℝ) (V : Fin n → ℝ) : ℝ :=
  ∑ e : Fin m, k e * (V (g.src e) - V (g.dst e)) ^ 2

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

/-- Elementary finite-dimensional Bessel inequality: for any orthonormal family `v` indexed by
`Fin C × Fin D` and any vector `x ∈ ℝ^M`, `∑ c, ∑ a, ⟨x, v c a⟩² ≤ ‖x‖²`. -/
private lemma bessel_ineq_pair {M C D : ℕ}
    (v : Fin C → Fin D → (Fin M → ℝ))
    (hv_orth : ∀ c1 a1 c2 a2, vecDot (v c1 a1) (v c2 a2) = if (c1 = c2 ∧ a1 = a2) then 1 else 0)
    (x : Fin M → ℝ) :
    ∑ c : Fin C, ∑ a : Fin D, (vecDot x (v c a)) ^ 2 ≤ vecDot x x := by
  let coeff : Fin C → Fin D → ℝ := fun c a => vecDot x (v c a)
  let res : Fin M → ℝ := fun i => x i - ∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i
  have hres_nn : 0 ≤ vecDot res res := by
    unfold vecDot
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg (res i)
  have hproj_norm :
      ∑ i : Fin M, (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i) *
        (∑ c' : Fin C, ∑ a' : Fin D, coeff c' a' * v c' a' i) =
      ∑ c : Fin C, ∑ a : Fin D, (coeff c a) ^ 2 := by
    have hpt : ∀ i : Fin M,
        (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i) *
          (∑ c' : Fin C, ∑ a' : Fin D, coeff c' a' * v c' a' i) =
        ∑ c : Fin C, ∑ a : Fin D, ∑ c' : Fin C, ∑ a' : Fin D,
          (coeff c a * coeff c' a') * (v c a i * v c' a' i) := by
      intro i
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c' _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a' _ => by ring
    simp_rw [hpt]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hinner :
        ∑ i : Fin M, ∑ c' : Fin C, ∑ a' : Fin D, (coeff c a * coeff c' a') * (v c a i * v c' a' i) =
        ∑ c' : Fin C, ∑ a' : Fin D, (coeff c a * coeff c' a') * vecDot (v c a) (v c' a') := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c' _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a' _ => ?_
      unfold vecDot
      rw [← Finset.mul_sum]
    rw [hinner]
    rw [Finset.sum_eq_single c]
    · rw [Finset.sum_eq_single a]
      · rw [hv_orth c a c a]; simp [sq]
      · intro a' _ ha'
        rw [hv_orth c a c a']; simp [ha'.symm]
      · intro ha; exact absurd (Finset.mem_univ a) ha
    · intro c' _ hc'
      exact Finset.sum_eq_zero fun a' _ => by rw [hv_orth c a c' a']; simp [hc'.symm]
    · intro hc; exact absurd (Finset.mem_univ c) hc
  have hcross :
      ∑ i : Fin M, x i * (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i) =
      ∑ c : Fin C, ∑ a : Fin D, (coeff c a) ^ 2 := by
    have hpt : ∀ i : Fin M,
        x i * (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i) =
        ∑ c : Fin C, ∑ a : Fin D, coeff c a * (x i * v c a i) := by
      intro i
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    simp_rw [hpt]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.mul_sum]
    change coeff c a * vecDot x (v c a) = (coeff c a) ^ 2
    dsimp only [coeff]; ring
  have hexp : vecDot res res = vecDot x x - ∑ c : Fin C, ∑ a : Fin D, (coeff c a) ^ 2 := by
    unfold vecDot
    have hpt : ∀ i : Fin M, res i * res i =
        x i * x i - 2 * (x i * (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i)) +
          (∑ c : Fin C, ∑ a : Fin D, coeff c a * v c a i) *
            (∑ c' : Fin C, ∑ a' : Fin D, coeff c' a' * v c' a' i) := by
      intro i; dsimp only [res]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hcross, hproj_norm]; ring
  linarith

/-! ### Theorem 1: Spectral Rank-Overflow Obstruction vs. Zero-Rank-Cap Local `SO(D)` Gauge Lock -/

/-- Theorem 1: Spectral Rank-Overflow Obstruction, Spectral Occlusion & Local `SO(D)` Gauge Freedom.
(1) **Exact Fixed-Rank Spectral Obstruction & Spectral Occlusion:** For ANY orthonormal signal
    subspace of dimension `C * D` (representing `C` vertex-disjoint flat `SO(D)` manifold
    components) and ANY rank-`k` orthonormal spectral projector `P_k = ∑_{r=1}^k u_r u_rᵀ`:
    - total captured signal energy satisfies `E_cap ≤ k`, captured fraction `≤ k / (C D)`,
      unrecovered fraction `≥ 1 - k / (C D)`, and there exists a component `c : Fin C` with
      captured fraction `≤ k / (C D)` (strictly `< 1` whenever `k < C D`);
    - **Spectral Occlusion (Two-Band Shadowing):** for any partition of components into a
      high-eigenvalue band `S` and a lower-eigenvalue band `Sᶜ`, `E(S) + E(Sᶜ) ≤ k`, hence
      `E(Sᶜ) ≤ k - E(S)` (whenever the top-`k` eigenvectors are absorbed by band `S`, band `Sᶜ`
      receives `E(Sᶜ) = 0` — total spectral occlusion!).
(2) **Simultaneous Exact Local `SO(D)` Gauge Lock (No Rank Ceiling):** On ANY graph partitioned
    into `C` flat gauge-twisted components (`R_e = G_u G_vᵀ` on intra-component edges) with ANY
    independent per-component orientations `Q_c ∈ O(D)`, setting `U_i = G_i Q_{comp(i)}` achieves
    exact maximum alignment `c_e = 1` simultaneously on every intra-component edge across all `C`
    components regardless of `C * D` or degree heterogeneity between bands. -/
theorem spectral_rank_overflow_obstruction_and_local_gauge_freedom :
    -- (1) Exact rank-k projector overflow bound, pigeonhole degradation & two-band spectral occlusion
    (∀ {M C D k : ℕ}, 0 < C → 0 < D →
      ∀ (v : Fin C → Fin D → (Fin M → ℝ)),
      (∀ c1 a1 c2 a2, vecDot (v c1 a1) (v c2 a2) = if (c1 = c2 ∧ a1 = a2) then 1 else 0) →
      ∀ (u : Fin k → (Fin M → ℝ)),
      (∀ r : Fin k, vecDot (u r) (u r) = 1) →
      let E_comp : Fin C → ℝ := fun c =>
        ∑ r : Fin k, ∑ a : Fin D, (vecDot (u r) (v c a)) ^ 2
      let E_cap : ℝ := ∑ c : Fin C, E_comp c
      E_cap ≤ (k : ℝ) ∧
      E_cap / ((C * D : ℕ) : ℝ) ≤ (k : ℝ) / ((C * D : ℕ) : ℝ) ∧
      1 - (k : ℝ) / ((C * D : ℕ) : ℝ) ≤ 1 - E_cap / ((C * D : ℕ) : ℝ) ∧
      (∃ c : Fin C, E_comp c / (D : ℝ) ≤ (k : ℝ) / ((C * D : ℕ) : ℝ)) ∧
      (∀ (S : Finset (Fin C)),
        (∑ c ∈ Sᶜ, E_comp c) ≤ (k : ℝ) - (∑ c ∈ S, E_comp c) ∧
        ((∑ c ∈ S, E_comp c) = (k : ℝ) → (∑ c ∈ Sᶜ, E_comp c) = 0))) ∧
    -- (1b) Concrete R-J22 two-band spectral occlusion inequalities (192 Band-A modes > lambda=6.0)
    ((32 : ℝ) < 192 ∧ (64 : ℝ) < 192 ∧ (128 : ℝ) < 192 ∧ (192 : ℝ) < 256) ∧
    -- (2) Simultaneous exact local SO(D) gauge lock across arbitrarily many components C
    (∀ {n m C D : ℕ}, 0 < D →
      ∀ (g : BondGraph n m) (comp : Fin n → Fin C)
        (G : Fin n → Matrix (Fin D) (Fin D) ℝ)
        (Q : Fin C → Matrix (Fin D) (Fin D) ℝ)
        (R : Fin m → Matrix (Fin D) (Fin D) ℝ),
      (∀ i, (G i)ᵀ * G i = 1) →
      (∀ c, (Q c)ᵀ * Q c = 1) →
      (∀ e, comp (g.src e) = comp (g.dst e) → R e = G (g.src e) * (G (g.dst e))ᵀ) →
      let U : Fin n → Matrix (Fin D) (Fin D) ℝ := fun i => G i * Q (comp i)
      (∀ i, (U i)ᵀ * U i = 1) ∧
      (∀ e, comp (g.src e) = comp (g.dst e) →
        (((U (g.src e))ᵀ * R e * U (g.dst e)).trace / (D : ℝ)) = 1)) := by
  refine ⟨?_, by norm_num, ?_⟩
  · intro M C D k hC hD v hv u hu E_comp E_cap
    have hC_pos : (0 : ℝ) < (C : ℝ) := by exact_mod_cast hC
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    have hCD_pos : (0 : ℝ) < ((C * D : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hC hD
    have hE_swap : E_cap = ∑ r : Fin k, ∑ c : Fin C, ∑ a : Fin D, (vecDot (u r) (v c a)) ^ 2 := by
      dsimp only [E_cap, E_comp]
      rw [Finset.sum_comm]
    have hE_le : E_cap ≤ (k : ℝ) := by
      rw [hE_swap]
      calc ∑ r : Fin k, ∑ c : Fin C, ∑ a : Fin D, (vecDot (u r) (v c a)) ^ 2
          ≤ ∑ r : Fin k, vecDot (u r) (u r) :=
            Finset.sum_le_sum fun r _ => bessel_ineq_pair v hv (u r)
        _ = ∑ _r : Fin k, (1 : ℝ) := Finset.sum_congr rfl fun r _ => hu r
        _ = (k : ℝ) := by simp
    have hfrac : E_cap / ((C * D : ℕ) : ℝ) ≤ (k : ℝ) / ((C * D : ℕ) : ℝ) :=
      div_le_div_of_nonneg_right hE_le hCD_pos.le
    have hunrec : 1 - (k : ℝ) / ((C * D : ℕ) : ℝ) ≤ 1 - E_cap / ((C * D : ℕ) : ℝ) := by linarith
    have hpig : ∃ c : Fin C, E_comp c / (D : ℝ) ≤ (k : ℝ) / ((C * D : ℕ) : ℝ) := by
      by_contra hnone
      push Not at hnone
      have hgt : ∀ c : Fin C, (k : ℝ) / (C : ℝ) < E_comp c := by
        intro c
        have hc := hnone c
        rw [div_lt_div_iff₀ hCD_pos hD_pos] at hc
        have hcast : ((C * D : ℕ) : ℝ) = (C : ℝ) * (D : ℝ) := by push_cast; ring
        rw [hcast] at hc
        rw [div_lt_iff₀ hC_pos]
        nlinarith
      have hsum_gt : (k : ℝ) < E_cap := by
        have hnonempty : (Finset.univ : Finset (Fin C)).Nonempty :=
          Finset.univ_nonempty_iff.mpr ⟨⟨0, hC⟩⟩
        have h1 : ∑ _c : Fin C, (k : ℝ) / (C : ℝ) < ∑ c : Fin C, E_comp c :=
          Finset.sum_lt_sum_of_nonempty hnonempty fun c _ => hgt c
        have h2 : ∑ _c : Fin C, (k : ℝ) / (C : ℝ) = (k : ℝ) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp [hC_pos.ne']
        rw [h2] at h1
        exact h1
      linarith
    have hoccl : ∀ (S : Finset (Fin C)),
        (∑ c ∈ Sᶜ, E_comp c) ≤ (k : ℝ) - (∑ c ∈ S, E_comp c) ∧
        ((∑ c ∈ S, E_comp c) = (k : ℝ) → (∑ c ∈ Sᶜ, E_comp c) = 0) := by
      intro S
      have hpart : (∑ c ∈ S, E_comp c) + (∑ c ∈ Sᶜ, E_comp c) = E_cap := by
        dsimp only [E_cap]
        exact Finset.sum_add_sum_compl S E_comp
      have hnn : 0 ≤ ∑ c ∈ Sᶜ, E_comp c :=
        Finset.sum_nonneg fun c _ => Finset.sum_nonneg fun r _ => Finset.sum_nonneg fun a _ => sq_nonneg _
      refine ⟨by linarith, fun hEq => by linarith⟩
    exact ⟨hE_le, hfrac, hunrec, hpig, hoccl⟩
  · intro n m C D hD g comp G Q R hG hQ hR U
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    refine ⟨?_, ?_⟩
    · intro i
      dsimp only [U]
      calc (G i * Q (comp i))ᵀ * (G i * Q (comp i))
          = (Q (comp i))ᵀ * ((G i)ᵀ * G i) * Q (comp i) := by
              rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
        _ = (Q (comp i))ᵀ * 1 * Q (comp i) := by rw [hG i]
        _ = 1 := by rw [Matrix.mul_one, hQ (comp i)]
    · intro e hsame
      dsimp only [U]
      rw [hR e hsame]
      have hprod : (G (g.src e) * Q (comp (g.src e)))ᵀ *
          (G (g.src e) * (G (g.dst e))ᵀ) * (G (g.dst e) * Q (comp (g.dst e))) = 1 := by
        rw [Matrix.transpose_mul, hsame]
        calc (Q (comp (g.dst e)))ᵀ * (G (g.src e))ᵀ * (G (g.src e) * (G (g.dst e))ᵀ) *
              (G (g.dst e) * Q (comp (g.dst e)))
            = (Q (comp (g.dst e)))ᵀ * (((G (g.src e))ᵀ * G (g.src e)) *
              (((G (g.dst e))ᵀ * G (g.dst e)) * Q (comp (g.dst e)))) := by
                simp only [Matrix.mul_assoc]
          _ = (Q (comp (g.dst e)))ᵀ * Q (comp (g.dst e)) := by
                rw [hG (g.src e), hG (g.dst e), Matrix.one_mul, Matrix.one_mul]
          _ = 1 := hQ (comp (g.dst e))
      rw [hprod]
      have htr : (1 : Matrix (Fin D) (Fin D) ℝ).trace = (D : ℝ) := by
        simp [Matrix.trace, Matrix.diag_apply]
      rw [htr, div_self hD_pos.ne']

/-! ### Theorem 2: `SO(D)` Haar Concentration (`1 / D²`, `d_c / D`) & D-Independent BBP Contrast -/

/-- Theorem 2: Exact `SO(D)` Haar-Isotropic Clutter Concentration & Static BBP Contrast.
(1) Under exact Haar `O(D)` second moments `𝔼[W_{ab} W_{cd}] = (1/D) δ_{ac} δ_{bd}`:
    (a) normalized alignment `c = Tr(W) / D` has exact variance `1 / D²`;
    (b) linear clutter torque projected onto any fixed matrix `X` has exact variance
        `‖X‖_F² / D³` (so single-mode deflection variance vs restoring stiffness `d_s K_s / D`
        scales linearly as `(d_c / (d_s² D)) (K_c / K_s)²`);
    (c) the sum of `d_c` uncorrelated clutter alignments has exact variance `d_c / D²`;
(2) **D-Independent Static BBP Spectral Contrast:** For `d_c ≥ 2` and `d_s > √(d_c - 1)`, the
    BBP spike `d_s + (d_c - 1) / d_s` clears the Kesten–McKay bulk edge `2 √(d_c - 1)` by
    `(d_s - √(d_c - 1))² / d_s > 0`, while its linear eigenvector overlap `1 - (d_c - 1) / d_s²`
    is independent of `D` (`13/36` at `3D 4×`, `7/36` at `3D 5×`). -/
theorem so_d_clutter_variance_concentration_and_bbp_contrast :
    -- (1a) Single Haar O(D) matrix: Var(Tr(W)/D) = 1/D² and Var(⟨X, W⟩_F / D) = ‖X‖_F² / D³
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      {D : ℕ}, 0 < D → ∀ (W : Ω → Matrix (Fin D) (Fin D) ℝ),
      (∀ a b c d, MeasureTheory.Integrable (fun ω => W ω a b * W ω c d) μ) →
      (∀ a b c d, ∫ ω, W ω a b * W ω c d ∂μ = if (a = c ∧ b = d) then (1 : ℝ) / (D : ℝ) else 0) →
      (∫ ω, ((W ω).trace / (D : ℝ)) ^ 2 ∂μ = 1 / (D : ℝ) ^ 2) ∧
      (∀ (X : Matrix (Fin D) (Fin D) ℝ),
        ∫ ω, (frobInner X (W ω) / (D : ℝ)) ^ 2 ∂μ = frobNormSq X / (D : ℝ) ^ 3)) ∧
    -- (1b) Sum of d_c uncorrelated clutter edge alignments has exact variance d_c / D²
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      {D d_c : ℕ}, 0 < D → ∀ (c : Fin d_c → Ω → ℝ),
      (∀ i j, MeasureTheory.Integrable (fun ω => c i ω * c j ω) μ) →
      (∀ i, ∫ ω, c i ω * c i ω ∂μ = 1 / (D : ℝ) ^ 2) →
      (∀ i j, i ≠ j → ∫ ω, c i ω * c j ω ∂μ = 0) →
      ∫ ω, (∑ j : Fin d_c, c j ω) ^ 2 ∂μ = (d_c : ℝ) / (D : ℝ) ^ 2) ∧
    -- (1c) Single-mode tangent deflection variance scales linearly in d_c / D
    (∀ {d_s d_c D K_s K_c : ℝ}, 0 < d_s → 0 < D → 0 < K_s →
      ((d_c * K_c ^ 2 / D ^ 3) / (d_s * K_s / D) ^ 2) =
        (d_c / (d_s ^ 2 * D)) * (K_c / K_s) ^ 2) ∧
    -- (2) D-independent BBP spike clearance & static overlap values at 3D 4x and 3D 5x
    ((∀ {d_s d_c : ℝ}, 1 ≤ d_c → Real.sqrt (d_c - 1) < d_s →
        let lam_sig := d_s + (d_c - 1) / d_s
        let lam_bulk := 2 * Real.sqrt (d_c - 1)
        lam_sig - lam_bulk = (d_s - Real.sqrt (d_c - 1)) ^ 2 / d_s ∧
        0 < lam_sig - lam_bulk ∧
        0 < 1 - (d_c - 1) / d_s ^ 2) ∧
      (1 - ((24 : ℝ) - 1) / (6 : ℝ) ^ 2 = 13 / 36 ∧
       1 - ((30 : ℝ) - 1) / (6 : ℝ) ^ 2 = 7 / 36)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Ω _ μ D hD W hint hmom
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    have hD_ne : (D : ℝ) ≠ 0 := hD_pos.ne'
    refine ⟨?_, ?_⟩
    · have hpt : ∀ ω : Ω, ((W ω).trace / (D : ℝ)) ^ 2 =
          (1 / (D : ℝ) ^ 2) * ∑ a : Fin D, ∑ b : Fin D, W ω a a * W ω b b := by
        intro ω
        simp only [Matrix.trace, Matrix.diag_apply, div_pow, sq (∑ a : Fin D, W ω a a),
          Finset.sum_mul_sum]
        ring
      simp_rw [hpt]
      rw [MeasureTheory.integral_const_mul]
      have hrow_int : ∀ a : Fin D,
          MeasureTheory.Integrable (fun ω => ∑ b : Fin D, W ω a a * W ω b b) μ :=
        fun a => MeasureTheory.integrable_finsetSum Finset.univ (fun b _ => hint a a b b)
      rw [MeasureTheory.integral_finsetSum Finset.univ (fun a _ => hrow_int a)]
      have hrow : ∀ a : Fin D, ∫ ω, (∑ b : Fin D, W ω a a * W ω b b) ∂μ = 1 / (D : ℝ) := by
        intro a
        rw [MeasureTheory.integral_finsetSum Finset.univ (fun b _ => hint a a b b)]
        rw [Finset.sum_eq_single a]
        · rw [hmom a a a a]; simp
        · intro b _ hba; rw [hmom a a b b]; simp [hba.symm]
        · intro ha; exact absurd (Finset.mem_univ a) ha
      simp_rw [hrow]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hD_ne]
    · intro X
      have hpt : ∀ ω : Ω, (frobInner X (W ω) / (D : ℝ)) ^ 2 =
          (1 / (D : ℝ) ^ 2) * ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
            (X a b * X c d) * (W ω a b * W ω c d) := by
        intro ω
        unfold frobInner
        rw [div_pow, sq]
        have hmul : (∑ a : Fin D, ∑ b : Fin D, X a b * W ω a b) *
            (∑ c : Fin D, ∑ d : Fin D, X c d * W ω c d) =
            ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
              (X a b * X c d) * (W ω a b * W ω c d) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun b _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun d _ => by ring
        rw [hmul]; ring
      simp_rw [hpt]
      rw [MeasureTheory.integral_const_mul]
      have hi4 : ∀ a b c d : Fin D,
          MeasureTheory.Integrable (fun ω => (X a b * X c d) * (W ω a b * W ω c d)) μ :=
        fun a b c d => (hint a b c d).const_mul (X a b * X c d)
      have hi3 : ∀ a b c : Fin D,
          MeasureTheory.Integrable (fun ω => ∑ d : Fin D, (X a b * X c d) * (W ω a b * W ω c d)) μ :=
        fun a b c => MeasureTheory.integrable_finsetSum Finset.univ (fun d _ => hi4 a b c d)
      have hi2 : ∀ a b : Fin D,
          MeasureTheory.Integrable (fun ω => ∑ c : Fin D, ∑ d : Fin D, (X a b * X c d) * (W ω a b * W ω c d)) μ :=
        fun a b => MeasureTheory.integrable_finsetSum Finset.univ (fun c _ => hi3 a b c)
      have hi1 : ∀ a : Fin D,
          MeasureTheory.Integrable (fun ω => ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D, (X a b * X c d) * (W ω a b * W ω c d)) μ :=
        fun a => MeasureTheory.integrable_finsetSum Finset.univ (fun b _ => hi2 a b)
      rw [MeasureTheory.integral_finsetSum Finset.univ (fun a _ => hi1 a)]
      have hterm : ∀ a : Fin D,
          ∫ ω, (∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D, (X a b * X c d) * (W ω a b * W ω c d)) ∂μ =
          ∑ b : Fin D, (X a b * X a b) * (1 / (D : ℝ)) := by
        intro a
        rw [MeasureTheory.integral_finsetSum Finset.univ (fun b _ => hi2 a b)]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [MeasureTheory.integral_finsetSum Finset.univ (fun c _ => hi3 a b c)]
        rw [Finset.sum_eq_single a]
        · rw [MeasureTheory.integral_finsetSum Finset.univ (fun d _ => hi4 a b a d)]
          rw [Finset.sum_eq_single b]
          · rw [MeasureTheory.integral_const_mul, hmom a b a b]; simp
          · intro d _ hdb
            rw [MeasureTheory.integral_const_mul, hmom a b a d]; simp [hdb.symm]
          · intro hb; exact absurd (Finset.mem_univ b) hb
        · intro c _ hca
          rw [MeasureTheory.integral_finsetSum Finset.univ (fun d _ => hi4 a b c d)]
          exact Finset.sum_eq_zero fun d _ => by
            rw [MeasureTheory.integral_const_mul, hmom a b c d]; simp [hca.symm]
        · intro ha; exact absurd (Finset.mem_univ a) ha
      simp_rw [hterm]
      have hpull : ∑ a : Fin D, ∑ b : Fin D, (X a b * X a b) * (1 / (D : ℝ)) =
          frobNormSq X * (1 / (D : ℝ)) := by
        unfold frobNormSq frobInner
        simp_rw [← Finset.sum_mul]
      rw [hpull]
      field_simp [hD_ne]
  · intro Ω _ μ D d_c hD c hint hdiag hoff
    have hpt : ∀ ω : Ω, (∑ j : Fin d_c, c j ω) ^ 2 =
        ∑ i : Fin d_c, ∑ j : Fin d_c, c i ω * c j ω := by
      intro ω; rw [sq, Finset.sum_mul_sum]
    simp_rw [hpt]
    have hi1 : ∀ i : Fin d_c, MeasureTheory.Integrable (fun ω => ∑ j : Fin d_c, c i ω * c j ω) μ :=
      fun i => MeasureTheory.integrable_finsetSum Finset.univ (fun j _ => hint i j)
    rw [MeasureTheory.integral_finsetSum Finset.univ (fun i _ => hi1 i)]
    have hrow : ∀ i : Fin d_c, ∫ ω, (∑ j : Fin d_c, c i ω * c j ω) ∂μ = 1 / (D : ℝ) ^ 2 := by
      intro i
      rw [MeasureTheory.integral_finsetSum Finset.univ (fun j _ => hint i j)]
      rw [Finset.sum_eq_single i]
      · exact hdiag i
      · intro j _ hji; exact hoff i j hji.symm
      · intro hi; exact absurd (Finset.mem_univ i) hi
    simp_rw [hrow]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · intro d_s d_c D K_s K_c hds hD hKs
    field_simp [hds.ne', hD.ne', hKs.ne']
  · refine ⟨?_, by norm_num⟩
    intro d_s d_c hdc hgt lam_sig lam_bulk
    have hsq_nn : 0 ≤ d_c - 1 := by linarith
    have hrt_nn : 0 ≤ Real.sqrt (d_c - 1) := Real.sqrt_nonneg _
    have hds_pos : 0 < d_s := lt_of_le_of_lt hrt_nn hgt
    have hrt_sq : Real.sqrt (d_c - 1) ^ 2 = d_c - 1 := Real.sq_sqrt hsq_nn
    have hdiff : lam_sig - lam_bulk = (d_s - Real.sqrt (d_c - 1)) ^ 2 / d_s := by
      dsimp only [lam_sig, lam_bulk]
      field_simp [hds_pos.ne']
      nlinarith [hrt_sq]
    have hpos : 0 < lam_sig - lam_bulk := by
      rw [hdiff]
      exact div_pos (sq_pos_of_pos (by linarith)) hds_pos
    have hov : 0 < 1 - (d_c - 1) / d_s ^ 2 := by
      have hsq_lt : d_c - 1 < d_s ^ 2 := by
        rw [← hrt_sq]
        nlinarith
      rw [sub_pos, div_lt_one (sq_pos_of_pos hds_pos)]
      exact hsq_lt
    exact ⟨hdiff, hpos, hov⟩

/-! ### Theorem 3: Girth-6 3D `(111)`-Cleavage Lonsdaleite Diamond (`n_3 = n_4 = n_5 = 0`) -/

/-- Vertex of the `(111)`-cleavage 3D Lonsdaleite diamond slab:
`(k, i, j, s)` where `k ∈ Fin Lk` is the bilayer index, `(i, j) ∈ Fin L1 × Fin L2` are periodic
triangular coordinates, and `s = false` is sublattice `A`, `s = true` is sublattice `B`. -/
abbrev Dia111Vert (Lk L1 L2 : ℕ) := Fin Lk × Fin L1 × Fin L2 × Bool

/-- Directed `A → B` incidence on the 3D `(111)`-cleavage diamond slab:
each `A(k, i, j)` connects to 3 intra-bilayer honeycomb neighbors `B(k, i, j)`,
`B(k, (i + L1 - 1) % L1, j)`, `B(k, i, (j + L2 - 1) % L2)` plus (when `k > 0`) 1 vertical
inter-bilayer neighbor `B(k - 1, i, j)`. -/
def isDia111AB {Lk L1 L2 : ℕ} (a b : Dia111Vert Lk L1 L2) : Prop :=
  a.2.2.2 = false ∧ b.2.2.2 = true ∧
  ( (a.1 = b.1 ∧ a.2.1 = b.2.1 ∧ a.2.2.1 = b.2.2.1) ∨
    (a.1 = b.1 ∧ (b.2.1.val + 1) % L1 = a.2.1.val ∧ a.2.2.1 = b.2.2.1) ∨
    (a.1 = b.1 ∧ a.2.1 = b.2.1 ∧ (b.2.2.1.val + 1) % L2 = a.2.2.1.val) ∨
    (b.1.val + 1 = a.1.val ∧ a.2.1 = b.2.1 ∧ a.2.2.1 = b.2.2.1) )

/-- Undirected edge relation on the 3D `(111)`-cleavage Lonsdaleite diamond slab. -/
def isDia111Edge {Lk L1 L2 : ℕ} (u v : Dia111Vert Lk L1 L2) : Prop :=
  isDia111AB u v ∨ isDia111AB v u

private lemma mod_succ_ne_self_of_ge3 {L x : ℕ} (hL : 3 ≤ L) (hx : x < L) :
    (x + 1) % L ≠ x := by
  by_cases h1 : x + 1 < L
  · rw [Nat.mod_eq_of_lt h1]; omega
  · have hxL : x + 1 = L := by omega
    rw [hxL, Nat.mod_self]; omega

private lemma mod_succ_not_involution_of_ge3 {L x y : ℕ} (hL : 3 ≤ L) (hx : x < L) (hy : y < L)
    (h1 : (x + 1) % L = y) (h2 : (y + 1) % L = x) : False := by
  by_cases hx1 : x + 1 < L
  · rw [Nat.mod_eq_of_lt hx1] at h1
    by_cases hy1 : y + 1 < L
    · rw [Nat.mod_eq_of_lt hy1] at h2; omega
    · have hyL : y + 1 = L := by omega
      rw [hyL, Nat.mod_self] at h2; omega
  · have hxL : x + 1 = L := by omega
    rw [hxL, Nat.mod_self] at h1
    have hy1 : y + 1 < L := by omega
    rw [Nat.mod_eq_of_lt hy1] at h2; omega

private lemma dia111_intra_unique {L1 L2 : ℕ} (hL1 : 3 ≤ L1) (hL2 : 3 ≤ L2)
    {i1 i2 x1 x2 : Fin L1} {j1 j2 y1 y2 : Fin L2}
    (hne : ¬ (i1 = i2 ∧ j1 = j2))
    (h11 : (i1 = x1 ∧ j1 = y1) ∨ ((x1.val + 1) % L1 = i1.val ∧ j1 = y1) ∨ (i1 = x1 ∧ (y1.val + 1) % L2 = j1.val))
    (h21 : (i2 = x1 ∧ j2 = y1) ∨ ((x1.val + 1) % L1 = i2.val ∧ j2 = y1) ∨ (i2 = x1 ∧ (y1.val + 1) % L2 = j2.val))
    (h12 : (i1 = x2 ∧ j1 = y2) ∨ ((x2.val + 1) % L1 = i1.val ∧ j1 = y2) ∨ (i1 = x2 ∧ (y2.val + 1) % L2 = j1.val))
    (h22 : (i2 = x2 ∧ j2 = y2) ∨ ((x2.val + 1) % L1 = i2.val ∧ j2 = y2) ∨ (i2 = x2 ∧ (y2.val + 1) % L2 = j2.val)) :
    x1 = x2 ∧ y1 = y2 := by
  have hclass : ∀ (x : Fin L1) (y : Fin L2),
      ((i1 = x ∧ j1 = y) ∨ ((x.val + 1) % L1 = i1.val ∧ j1 = y) ∨ (i1 = x ∧ (y.val + 1) % L2 = j1.val)) →
      ((i2 = x ∧ j2 = y) ∨ ((x.val + 1) % L1 = i2.val ∧ j2 = y) ∨ (i2 = x ∧ (y.val + 1) % L2 = j2.val)) →
      ((i1.val + 1) % L1 = i2.val ∧ j1 = j2 ∧ x = i1 ∧ y = j1) ∨
      (i1 = i2 ∧ (j1.val + 1) % L2 = j2.val ∧ x = i1 ∧ y = j1) ∨
      ((i2.val + 1) % L1 = i1.val ∧ j1 = j2 ∧ x = i2 ∧ y = j2) ∨
      (i1 = i2 ∧ (j2.val + 1) % L2 = j1.val ∧ x = i2 ∧ y = j2) ∨
      ((i2.val + 1) % L1 = i1.val ∧ (j1.val + 1) % L2 = j2.val ∧ x = i2 ∧ y = j1) ∨
      ((i1.val + 1) % L1 = i2.val ∧ (j2.val + 1) % L2 = j1.val ∧ x = i1 ∧ y = j2) := by
    intro x y ha hb
    rcases ha with ⟨hi1, hj1⟩ | ⟨hi1, hj1⟩ | ⟨hi1, hj1⟩ <;>
    rcases hb with ⟨hi2, hj2⟩ | ⟨hi2, hj2⟩ | ⟨hi2, hj2⟩
    · exfalso; exact hne ⟨hi1.trans hi2.symm, hj1.trans hj2.symm⟩
    · left; refine ⟨?_, hj1.trans hj2.symm, hi1.symm, hj1.symm⟩; rw [hi1]; exact hi2
    · right; left; refine ⟨hi1.trans hi2.symm, ?_, hi1.symm, hj1.symm⟩; rw [hj1]; exact hj2
    · right; right; left; refine ⟨?_, hj1.trans hj2.symm, hi2.symm, hj2.symm⟩; rw [hi2]; exact hi1
    · exfalso; exact hne ⟨Fin.ext (hi1.symm.trans hi2), hj1.trans hj2.symm⟩
    · right; right; right; right; left; refine ⟨?_, ?_, hi2.symm, hj1.symm⟩
      · rw [hi2]; exact hi1
      · rw [hj1]; exact hj2
    · right; right; right; left; refine ⟨hi1.trans hi2.symm, ?_, hi2.symm, hj2.symm⟩; rw [hj2]; exact hj1
    · right; right; right; right; right; refine ⟨?_, ?_, hi1.symm, hj2.symm⟩
      · rw [hi1]; exact hi2
      · rw [hj2]; exact hj1
    · exfalso; exact hne ⟨hi1.trans hi2.symm, Fin.ext (hj1.symm.trans hj2)⟩
  have hne_i_of_succ1 : (i1.val + 1) % L1 = i2.val → i1 ≠ i2 := fun h heq => by
    subst heq; exact mod_succ_ne_self_of_ge3 hL1 i1.isLt h
  have hne_i_of_succ2 : (i2.val + 1) % L1 = i1.val → i1 ≠ i2 := fun h heq => by
    subst heq; exact mod_succ_ne_self_of_ge3 hL1 i1.isLt h
  have hne_j_of_succ1 : (j1.val + 1) % L2 = j2.val → j1 ≠ j2 := fun h heq => by
    subst heq; exact mod_succ_ne_self_of_ge3 hL2 j1.isLt h
  have hne_j_of_succ2 : (j2.val + 1) % L2 = j1.val → j1 ≠ j2 := fun h heq => by
    subst heq; exact mod_succ_ne_self_of_ge3 hL2 j1.isLt h
  have c1 := hclass x1 y1 h11 h21
  have c2 := hclass x2 y2 h12 h22
  by_cases hi : i1 = i2
  · by_cases hj : j1 = j2
    · exact absurd ⟨hi, hj⟩ hne
    · have h1 : ((j1.val + 1) % L2 = j2.val ∧ x1 = i1 ∧ y1 = j1) ∨
                ((j2.val + 1) % L2 = j1.val ∧ x1 = i2 ∧ y1 = j2) := by
        rcases c1 with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
        · exact absurd hi (hne_i_of_succ1 h)
        · exact Or.inl h
        · exact absurd hi (hne_i_of_succ2 h)
        · exact Or.inr h
        · exact absurd hi (hne_i_of_succ2 h)
        · exact absurd hi (hne_i_of_succ1 h)
      have h2 : ((j1.val + 1) % L2 = j2.val ∧ x2 = i1 ∧ y2 = j1) ∨
                ((j2.val + 1) % L2 = j1.val ∧ x2 = i2 ∧ y2 = j2) := by
        rcases c2 with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
        · exact absurd hi (hne_i_of_succ1 h)
        · exact Or.inl h
        · exact absurd hi (hne_i_of_succ2 h)
        · exact Or.inr h
        · exact absurd hi (hne_i_of_succ2 h)
        · exact absurd hi (hne_i_of_succ1 h)
      rcases h1 with ⟨ha1, hx1, hy1⟩ | ⟨ha1, hx1, hy1⟩ <;>
      rcases h2 with ⟨ha2, hx2, hy2⟩ | ⟨ha2, hx2, hy2⟩
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩
      · exact absurd (mod_succ_not_involution_of_ge3 hL2 j1.isLt j2.isLt ha1 ha2) id
      · exact absurd (mod_succ_not_involution_of_ge3 hL2 j2.isLt j1.isLt ha1 ha2) id
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩
  · by_cases hj : j1 = j2
    · have h1 : ((i1.val + 1) % L1 = i2.val ∧ x1 = i1 ∧ y1 = j1) ∨
                ((i2.val + 1) % L1 = i1.val ∧ x1 = i2 ∧ y1 = j2) := by
        rcases c1 with ⟨ha, _, hx, hy⟩ | ⟨h, _⟩ | ⟨ha, _, hx, hy⟩ | ⟨h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩
        · exact Or.inl ⟨ha, hx, hy⟩
        · exact absurd h hi
        · exact Or.inr ⟨ha, hx, hy⟩
        · exact absurd h hi
        · exact absurd hj (hne_j_of_succ1 h)
        · exact absurd hj (hne_j_of_succ2 h)
      have h2 : ((i1.val + 1) % L1 = i2.val ∧ x2 = i1 ∧ y2 = j1) ∨
                ((i2.val + 1) % L1 = i1.val ∧ x2 = i2 ∧ y2 = j2) := by
        rcases c2 with ⟨ha, _, hx, hy⟩ | ⟨h, _⟩ | ⟨ha, _, hx, hy⟩ | ⟨h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩
        · exact Or.inl ⟨ha, hx, hy⟩
        · exact absurd h hi
        · exact Or.inr ⟨ha, hx, hy⟩
        · exact absurd h hi
        · exact absurd hj (hne_j_of_succ1 h)
        · exact absurd hj (hne_j_of_succ2 h)
      rcases h1 with ⟨ha1, hx1, hy1⟩ | ⟨ha1, hx1, hy1⟩ <;>
      rcases h2 with ⟨ha2, hx2, hy2⟩ | ⟨ha2, hx2, hy2⟩
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩
      · exact absurd (mod_succ_not_involution_of_ge3 hL1 i1.isLt i2.isLt ha1 ha2) id
      · exact absurd (mod_succ_not_involution_of_ge3 hL1 i2.isLt i1.isLt ha1 ha2) id
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩
    · have h1 : ((i2.val + 1) % L1 = i1.val ∧ x1 = i2 ∧ y1 = j1) ∨
                ((i1.val + 1) % L1 = i2.val ∧ x1 = i1 ∧ y1 = j2) := by
        rcases c1 with ⟨_, h, _⟩ | ⟨h, _⟩ | ⟨_, h, _⟩ | ⟨h, _⟩ | ⟨ha, _, hx, hy⟩ | ⟨ha, _, hx, hy⟩
        · exact absurd h hj
        · exact absurd h hi
        · exact absurd h hj
        · exact absurd h hi
        · exact Or.inl ⟨ha, hx, hy⟩
        · exact Or.inr ⟨ha, hx, hy⟩
      have h2 : ((i2.val + 1) % L1 = i1.val ∧ x2 = i2 ∧ y2 = j1) ∨
                ((i1.val + 1) % L1 = i2.val ∧ x2 = i1 ∧ y2 = j2) := by
        rcases c2 with ⟨_, h, _⟩ | ⟨h, _⟩ | ⟨_, h, _⟩ | ⟨h, _⟩ | ⟨ha, _, hx, hy⟩ | ⟨ha, _, hx, hy⟩
        · exact absurd h hj
        · exact absurd h hi
        · exact absurd h hj
        · exact absurd h hi
        · exact Or.inl ⟨ha, hx, hy⟩
        · exact Or.inr ⟨ha, hx, hy⟩
      rcases h1 with ⟨ha1, hx1, hy1⟩ | ⟨ha1, hx1, hy1⟩ <;>
      rcases h2 with ⟨ha2, hx2, hy2⟩ | ⟨ha2, hx2, hy2⟩
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩
      · exact absurd (mod_succ_not_involution_of_ge3 hL1 i2.isLt i1.isLt ha1 ha2) id
      · exact absurd (mod_succ_not_involution_of_ge3 hL1 i1.isLt i2.isLt ha1 ha2) id
      · exact ⟨hx1.trans hx2.symm, hy1.trans hy2.symm⟩

private lemma dia111_no_two_common_B {Lk L1 L2 : ℕ} (hL1 : 3 ≤ L1) (hL2 : 3 ≤ L2)
    {a1 a2 b1 b2 : Dia111Vert Lk L1 L2}
    (ha : a1 ≠ a2) (hb : b1 ≠ b2)
    (h11 : isDia111AB a1 b1) (h12 : isDia111AB a1 b2)
    (h21 : isDia111AB a2 b1) (h22 : isDia111AB a2 b2) : False := by
  rcases a1 with ⟨k1, i1, j1, sa1⟩
  rcases a2 with ⟨k2, i2, j2, sa2⟩
  rcases b1 with ⟨l1, x1, y1, sb1⟩
  rcases b2 with ⟨l2, x2, y2, sb2⟩
  rcases h11 with ⟨hsa1, hsb1, r11⟩
  rcases h12 with ⟨_, hsb2, r12⟩
  rcases h21 with ⟨hsa2, _, r21⟩
  rcases h22 with ⟨_, _, r22⟩
  dsimp only at hsa1 hsa2 hsb1 hsb2 r11 r12 r21 r22
  subst hsa1; subst hsa2; subst hsb1; subst hsb2
  have hlayer_le : ∀ {k l : Fin Lk} {i x : Fin L1} {j y : Fin L2},
      ((k = l ∧ i = x ∧ j = y) ∨
       (k = l ∧ (x.val + 1) % L1 = i.val ∧ j = y) ∨
       (k = l ∧ i = x ∧ (y.val + 1) % L2 = j.val) ∨
       (l.val + 1 = k.val ∧ i = x ∧ j = y)) →
      l.val = k.val ∨ l.val + 1 = k.val := by
    intro k l i x j y h
    rcases h with ⟨hk, _⟩ | ⟨hk, _⟩ | ⟨hk, _⟩ | ⟨hk, _⟩
    · left; exact congrArg Fin.val hk.symm
    · left; exact congrArg Fin.val hk.symm
    · left; exact congrArg Fin.val hk.symm
    · right; exact hk
  have hvis_vert : ∀ {k l : Fin Lk} {i x : Fin L1} {j y : Fin L2},
      ((k = l ∧ i = x ∧ j = y) ∨
       (k = l ∧ (x.val + 1) % L1 = i.val ∧ j = y) ∨
       (k = l ∧ i = x ∧ (y.val + 1) % L2 = j.val) ∨
       (l.val + 1 = k.val ∧ i = x ∧ j = y)) →
      l.val < k.val → l.val + 1 = k.val ∧ i = x ∧ j = y := by
    intro k l i x j y h hlt
    rcases h with ⟨hk, _⟩ | ⟨hk, _⟩ | ⟨hk, _⟩ | hv
    · exfalso; have := congrArg Fin.val hk; omega
    · exfalso; have := congrArg Fin.val hk; omega
    · exfalso; have := congrArg Fin.val hk; omega
    · exact hv
  by_cases hk : k1 = k2
  · subst hk
    -- Both b1 and b2 must lie in layer k1 (if either lay in k1 - 1, vertical uniqueness forces a1 = a2!)
    have hl1_eq : l1 = k1 := by
      rcases hlayer_le r11 with h | h
      · exact Fin.ext h
      · exfalso
        have v1 := hvis_vert r11 (by omega)
        have v2 := hvis_vert r21 (by omega)
        apply ha
        have hi : i1 = i2 := v1.2.1.trans v2.2.1.symm
        have hj : j1 = j2 := v1.2.2.trans v2.2.2.symm
        subst hi; subst hj; rfl
    have hl2_eq : l2 = k1 := by
      rcases hlayer_le r12 with h | h
      · exact Fin.ext h
      · exfalso
        have v1 := hvis_vert r12 (by omega)
        have v2 := hvis_vert r22 (by omega)
        apply ha
        have hi : i1 = i2 := v1.2.1.trans v2.2.1.symm
        have hj : j1 = j2 := v1.2.2.trans v2.2.2.symm
        subst hi; subst hj; rfl
    subst hl1_eq; subst hl2_eq
    have hextract : ∀ {k : Fin Lk} {i x : Fin L1} {j y : Fin L2},
        ((k = k ∧ i = x ∧ j = y) ∨
         (k = k ∧ (x.val + 1) % L1 = i.val ∧ j = y) ∨
         (k = k ∧ i = x ∧ (y.val + 1) % L2 = j.val) ∨
         (k.val + 1 = k.val ∧ i = x ∧ j = y)) →
        (i = x ∧ j = y) ∨ ((x.val + 1) % L1 = i.val ∧ j = y) ∨ (i = x ∧ (y.val + 1) % L2 = j.val) := by
      intro k i x j y h
      rcases h with ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨hbad, _⟩
      · left; exact h1
      · right; left; exact h1
      · right; right; exact h1
      · omega
    have hne : ¬ (i1 = i2 ∧ j1 = j2) := by
      intro ⟨hi, hj⟩; apply ha; subst hi; subst hj; rfl
    obtain ⟨hx, hy⟩ := dia111_intra_unique hL1 hL2 hne
      (hextract r11) (hextract r21) (hextract r12) (hextract r22)
    apply hb; subst hx; subst hy; rfl
  · -- k1 ≠ k2: the higher layer's vertex has ONLY ONE vertical neighbor in the lower layer, forcing b1 = b2!
    have hk_ne : k1.val ≠ k2.val := fun h => hk (Fin.ext h)
    by_cases hlt : k2.val < k1.val
    · have hl1_lt : l1.val < k1.val := by
        rcases hlayer_le r21 with h | h <;> omega
      have hl2_lt : l2.val < k1.val := by
        rcases hlayer_le r22 with h | h <;> omega
      have v1 := hvis_vert r11 hl1_lt
      have v2 := hvis_vert r12 hl2_lt
      apply hb
      have hl : l1 = l2 := Fin.ext (by omega)
      have hx : x1 = x2 := v1.2.1.symm.trans v2.2.1
      have hy : y1 = y2 := v1.2.2.symm.trans v2.2.2
      subst hl; subst hx; subst hy; rfl
    · have hgt : k1.val < k2.val := by omega
      have hl1_lt : l1.val < k2.val := by
        rcases hlayer_le r11 with h | h <;> omega
      have hl2_lt : l2.val < k2.val := by
        rcases hlayer_le r12 with h | h <;> omega
      have v1 := hvis_vert r21 hl1_lt
      have v2 := hvis_vert r22 hl2_lt
      apply hb
      have hl : l1 = l2 := Fin.ext (by omega)
      have hx : x1 = x2 := v1.2.1.symm.trans v2.2.1
      have hy : y1 = y2 := v1.2.2.symm.trans v2.2.2
      subst hl; subst hx; subst hy; rfl

/-- Theorem 3: Girth-6 3D `(111)`-Cleavage Diamond (`n_3 = n_4 = n_5 = 0`) & `(111)` vs `(100)`
Cleavage Stability Contrast.
(1) For ALL `Lk ≥ 1` and ALL `L1 ≥ 3, L2 ≥ 3`:
    - `isDia111Edge` strictly flips sublattice parity `v.2.2.2` → **ZERO 3-cycles** AND **ZERO 5-cycles**;
    - No simple 4-cycle exists anywhere (`isDia111Edge u v ∧ isDia111Edge v w ∧ isDia111Edge w z ∧ isDia111Edge z u ∧ u ≠ w ∧ v ≠ z` is impossible!) → **ZERO 4-cycles** (`girth ≥ 6`)!
(2) At unified pulse `β = 7/20 = 0.35`, `(111)` cleavage (`d_seam = 3`) satisfies `3 * β > 1` so the
    single-captor antipodal trap flips strictly UNSTABLE on `O(D)` (`+((3 β - 1) K* / D) ‖U'(0)‖_F² > 0`),
    whereas `(100)` cleavage (`d_seam = 2`) has `2 * β < 1`, leaving the antipodal trap strictly
    locally STABLE (`-((1 - 2 β) K* / D) ‖U'(0)‖_F² < 0`). -/
theorem girth6_diamond_111_zero_short_cycles_and_cleavage_stability :
    -- (1) Exact girth >= 6 (n3 = n4 = n5 = 0) for ALL Lk, L1 >= 3, L2 >= 3
    (∀ {Lk L1 L2 : ℕ}, 3 ≤ L1 → 3 ≤ L2 →
      (∀ u v : Dia111Vert Lk L1 L2, isDia111Edge u v → u.2.2.2 ≠ v.2.2.2) ∧
      (∀ u v w : Dia111Vert Lk L1 L2,
        ¬ (isDia111Edge u v ∧ isDia111Edge v w ∧ isDia111Edge w u)) ∧
      (∀ u v w z : Dia111Vert Lk L1 L2,
        ¬ (isDia111Edge u v ∧ isDia111Edge v w ∧ isDia111Edge w z ∧ isDia111Edge z u ∧
           u ≠ w ∧ v ≠ z)) ∧
      (∀ v1 v2 v3 v4 v5 : Dia111Vert Lk L1 L2,
        ¬ (isDia111Edge v1 v2 ∧ isDia111Edge v2 v3 ∧ isDia111Edge v3 v4 ∧
           isDia111Edge v4 v5 ∧ isDia111Edge v5 v1))) ∧
    -- (2) (111) cleavage (d_seam = 3) escapes antipodal trap at β = 7/20 while (100) (d_seam = 2) stays trapped
    (∀ {D : ℕ}, 0 < D → ∀ {K_star : ℝ}, 0 < K_star →
      let β : ℝ := 7 / 20
      1 < (3 : ℝ) * β ∧ (2 : ℝ) * β < 1 ∧
      ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_111' := fun τ =>
        (K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        ((3 : ℝ) * β * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      let F_100' := fun τ =>
        (K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        ((2 : ℝ) * β * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      HasDerivAt F_111' ((((3 : ℝ) * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      0 < (((3 : ℝ) * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0) ∧
      HasDerivAt F_100' (-((1 - (2 : ℝ) * β) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      -((1 - (2 : ℝ) * β) * K_star / (D : ℝ)) * frobNormSq (U' 0) < 0) := by
  refine ⟨?_, ?_⟩
  · intro Lk L1 L2 hL1 hL2
    have hflip : ∀ u v : Dia111Vert Lk L1 L2, isDia111Edge u v → u.2.2.2 ≠ v.2.2.2 := by
      intro u v h
      rcases h with ⟨hu, hv, _⟩ | ⟨hv, hu, _⟩ <;> simp [hu, hv]
    refine ⟨hflip, ?_, ?_, ?_⟩
    · intro u v w ⟨h1, h2, h3⟩
      have c1 := hflip u v h1; have c2 := hflip v w h2; have c3 := hflip w u h3
      cases hu : u.2.2.2 <;> cases hv : v.2.2.2 <;> cases hw : w.2.2.2
      all_goals rw [hu, hv] at c1; rw [hv, hw] at c2; rw [hw, hu] at c3
      all_goals first | exact c1 rfl | exact c2 rfl | exact c3 rfl
    · intro u v w z ⟨huv, hvw, hwz, hzu, huw, hvz⟩
      have hneg : ∀ x y : Dia111Vert Lk L1 L2, isDia111Edge x y → y.2.2.2 = !x.2.2.2 := by
        intro x y h
        have hne := hflip x y h
        cases hx : x.2.2.2 <;> cases hy : y.2.2.2
        · rw [hx, hy] at hne; exact absurd rfl hne
        · rfl
        · rfl
        · rw [hx, hy] at hne; exact absurd rfl hne
      cases hu : u.2.2.2
      · -- u is A, so v, z are B and w is A
        have hv : v.2.2.2 = true := by rw [hneg u v huv, hu]; rfl
        have hz : z.2.2.2 = true := by
          have := hneg z u hzu
          cases hz' : z.2.2.2
          · rw [hz', hu] at this; contradiction
          · rfl
        have hw : w.2.2.2 = false := by rw [hneg v w hvw, hv]; rfl
        have hab1 : isDia111AB u v := by
          rcases huv with h | h; · exact h
          · exfalso; have := h.1; rw [hv] at this; contradiction
        have hab2 : isDia111AB u z := by
          rcases hzu with h | h
          · exfalso; have := h.1; rw [hz] at this; contradiction
          · exact h
        have hab3 : isDia111AB w v := by
          rcases hvw with h | h
          · exfalso; have := h.1; rw [hv] at this; contradiction
          · exact h
        have hab4 : isDia111AB w z := by
          rcases hwz with h | h; · exact h
          · exfalso; have := h.1; rw [hz] at this; contradiction
        exact dia111_no_two_common_B hL1 hL2 huw hvz hab1 hab2 hab3 hab4
      · -- u is B, so v, z are A and w is B
        have hv : v.2.2.2 = false := by rw [hneg u v huv, hu]; rfl
        have hz : z.2.2.2 = false := by
          have := hneg z u hzu
          cases hz' : z.2.2.2
          · rfl
          · rw [hz', hu] at this; contradiction
        have hw : w.2.2.2 = true := by rw [hneg v w hvw, hv]; rfl
        have hab1 : isDia111AB v u := by
          rcases huv with h | h
          · exfalso; have := h.1; rw [hu] at this; contradiction
          · exact h
        have hab2 : isDia111AB v w := by
          rcases hvw with h | h; · exact h
          · exfalso; have := h.1; rw [hw] at this; contradiction
        have hab3 : isDia111AB z u := by
          rcases hzu with h | h; · exact h
          · exfalso; have := h.1; rw [hu] at this; contradiction
        have hab4 : isDia111AB z w := by
          rcases hwz with h | h
          · exfalso; have := h.1; rw [hw] at this; contradiction
          · exact h
        exact dia111_no_two_common_B hL1 hL2 hvz huw hab1 hab2 hab3 hab4
    · intro v1 v2 v3 v4 v5 ⟨h1, h2, h3, h4, h5⟩
      have hneg : ∀ u v : Dia111Vert Lk L1 L2, isDia111Edge u v → v.2.2.2 = !u.2.2.2 := by
        intro u v h
        have hne := hflip u v h
        cases hu : u.2.2.2 <;> cases hv : v.2.2.2
        · rw [hu, hv] at hne; exact absurd rfl hne
        · rfl
        · rfl
        · rw [hu, hv] at hne; exact absurd rfl hne
      have e2 := hneg v1 v2 h1
      have e3 := hneg v2 v3 h2
      have e4 := hneg v3 v4 h3
      have e5 := hneg v4 v5 h4
      have e1 := hneg v5 v1 h5
      rw [e2] at e3; rw [e3] at e4; rw [e4] at e5; rw [e5] at e1
      cases hb1 : v1.2.2.2 <;> rw [hb1] at e1 <;> exact Bool.noConfusion e1
  · intro D hD K_star hKs β
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    refine ⟨by dsimp only [β]; norm_num, by dsimp only [β]; norm_num, ?_⟩
    intro U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_111' F_100'
    obtain ⟨_, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
    rw [hU0] at htr2
    have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
      have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hd111 : HasDerivAt F_111' ((((3 : ℝ) * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U' U''0 hderU'
      have hb := trace_linear_hasDerivAt ((3 : ℝ) * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U' U''0 hderU'
      have hsum := ha.add hb
      rw [htr2, hI_d2] at hsum
      convert hsum using 1; ring
    have hd100 : HasDerivAt F_100' (-((1 - (2 : ℝ) * β) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U' U''0 hderU'
      have hb := trace_linear_hasDerivAt ((2 : ℝ) * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U' U''0 hderU'
      have hsum := ha.add hb
      rw [htr2, hI_d2] at hsum
      convert hsum using 1; ring
    have hfn : 0 < frobNormSq (U' 0) := frobNormSq_pos_of_ne_zero hU'ne
    have hpos111 : 0 < (((3 : ℝ) * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0) := by
      have hcoef : 0 < ((3 : ℝ) * β - 1) * K_star / (D : ℝ) :=
        div_pos (mul_pos (by dsimp only [β]; norm_num) hKs) hD_pos
      exact mul_pos hcoef hfn
    have hneg100 : -((1 - (2 : ℝ) * β) * K_star / (D : ℝ)) * frobNormSq (U' 0) < 0 := by
      have hcoef : 0 < (1 - (2 : ℝ) * β) * K_star / (D : ℝ) :=
        div_pos (mul_pos (by dsimp only [β]; norm_num) hKs) hD_pos
      nlinarith
    exact ⟨hd111, hpos111, hd100, hneg100⟩

/-! ### Theorem 4: Post-Pulse Exponential Residual Decay (`T_2 = 180 → 360`) & Autonomous Ascent -/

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

/-- Theorem 4: Post-Pulse Autonomous Free-Capital Ascent & Exponential Residual Decay (`T_2 → 2 T_2`).
(1) Autonomous `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR` satisfies exact
    non-negative Free-Capital dissipation `dF_mat / dt ≥ 0` (zero permanent floor);
(2) Every subcritical pulsed clutter/seam bond (`c(s) ≤ c_max < 4/r`, `K(0) ≤ β K*`) decays
    exponentially as `K(t) ≤ (β K*) exp(-γ t)` with `γ = η (2/r - max(c_max, 0)/2) > 0`;
(3) Doubling the post-pulse settling horizon `T_2 → 2 T_2` squares the exponential attenuation
    factor `exp(-γ (2 T_2)) = (exp(-γ T_2))²`, strictly shrinking residual clutter tail bounds. -/
theorem post_pulse_exponential_residual_decay_and_ascent :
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
    -- (2) Exponential re-evaporation bound from K(0) <= β K*
    (∀ {r η c_max T β K_star : ℝ}, 4 < r → 0 < η → c_max < 4 / r → 0 ≤ T →
      ∀ (K c : ℝ → ℝ),
      K 0 ≤ β * K_star →
      (∀ s ∈ Set.Icc 0 T, 0 < K s) →
      (∀ s ∈ Set.Icc 0 T, c s ≤ c_max) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) →
      let γ_ext := η * (2 / r - max c_max 0 / 2)
      0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ (β * K_star) * Real.exp (-γ_ext * t)) ∧
    -- (3) Doubling horizon T_2 -> 2 T_2 squares exponential suppression (strictly smaller tail)
    (∀ {γ T2 : ℝ}, 0 < γ → 0 < T2 →
      Real.exp (-γ * (2 * T2)) = (Real.exp (-γ * T2)) ^ 2 ∧
      Real.exp (-γ * (2 * T2)) < Real.exp (-γ * T2)) := by
  refine ⟨?_, ?_, ?_⟩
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
  · intro r η c_max T β K_star hr hη hc hT K c hK0 hKp hcle hODE γ_ext
    obtain ⟨hγ, hdec⟩ := clr_subcritical_decay hr hη hc hT K c hKp hcle hODE
    refine ⟨hγ, fun t ht => le_trans (hdec t ht) (mul_le_mul_of_nonneg_right hK0 (Real.exp_pos _).le)⟩
  · intro γ T2 hγ hT2
    refine ⟨?_, ?_⟩
    · rw [sq, ← Real.exp_add]; congr 1; ring
    · exact Real.exp_lt_exp.mpr (by nlinarith)

/-! ### Theorem 5: Surface-Area Rim-Leak Scaling, Interior Leaf Shield & Multi-Site Shard Escape -/

private lemma bernoulli_one_sub_ge (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    ∀ A : ℕ, 1 - (A : ℝ) * p ≤ (1 - p) ^ A
  | 0 => by simp
  | A + 1 => by
      have ih := bernoulli_one_sub_ge p hp0 hp1 A
      have h1mp : 0 ≤ 1 - p := by linarith
      calc 1 - ((A + 1 : ℕ) : ℝ) * p
          = 1 - (A : ℝ) * p - p := by push_cast; ring
        _ ≤ (1 - (A : ℝ) * p) * (1 - p) := by
            have hA : 0 ≤ (A : ℝ) := Nat.cast_nonneg A
            have hAp2 : 0 ≤ (A : ℝ) * p ^ 2 := mul_nonneg hA (sq_nonneg p)
            linarith
        _ ≤ (1 - p) ^ A * (1 - p) := mul_le_mul_of_nonneg_right ih h1mp
        _ = (1 - p) ^ (A + 1) := by rw [pow_succ]

/-- Theorem 5: Rim Surface-Area Failure Scaling, Interior-Port Leaf Shield & Multi-Site Shard Escape.
(1) For any independent per-rim-site capture probability `0 < p < 1`, the probability
    `1 - (1 - p)^A` that at least one open-rim electrode site captures is strictly increasing in
    rim surface area `A` (`A_1 < A_2 ⇒ 1 - (1 - p)^{A_1} < 1 - (1 - p)^{A_2}`) and obeys the exact
    Bernoulli union bound `1 - (1 - p)^A ≤ A * p`;
(2) Moving measurement electrodes into the full-degree bulk (`pins`) leaves every detached unpinned
    rim/seam leaf (`w ∉ pins`, at most one active wire `e_* = (w, u)`) with `V(w) = V(u)` and zero
    harmonic dissipation;
(3) Any rigid antipodal multi-site shard attached to `I_D` by `b_ext` dead bulk bonds (pulsed to
    `β K*`) and `w_cap` active clutter wires flips strictly UNSTABLE whenever `b_ext * β > w_cap`. -/
theorem surface_area_rim_leak_scaling_and_interior_leaf_shield :
    -- (1) Surface-area rim-leak scaling & exact Bernoulli union bound
    (∀ {p : ℝ}, 0 < p → p < 1 →
      (∀ {A1 A2 : ℕ}, A1 < A2 → 1 - (1 - p) ^ A1 < 1 - (1 - p) ^ A2) ∧
      (∀ A : ℕ, 1 - (1 - p) ^ A ≤ (A : ℝ) * p)) ∧
    -- (2) Interior-port unpinned-rim leaf zero-current shield
    (∀ {n m : ℕ} (g : BondGraph n m) (k : Fin m → ℝ) (pins : Finset (Fin n)) (w u : Fin n),
      w ∉ pins → w ≠ u →
      ∀ (e_star : Fin m),
        ((g.src e_star = w ∧ g.dst e_star = u) ∨ (g.src e_star = u ∧ g.dst e_star = w)) →
        (∀ e : Fin m, e ≠ e_star → (g.src e = w ∨ g.dst e = w) → k e = 0) →
        0 < k e_star →
        ∀ (V : Fin n → ℝ),
          (∀ W : Fin n → ℝ, (∀ p ∈ pins, W p = V p) → dirichletEnergy g k V ≤ dirichletEnergy g k W) →
          V w = V u ∧ k e_star * (V w - V u) ^ 2 = 0) ∧
    -- (3) Rigid antipodal multi-site shard destabilization under blind pulse (b_ext * β > w_cap)
    (∀ {D : ℕ}, 0 < D → ∀ {K_star b_ext w_cap β : ℝ},
      0 < K_star → w_cap < b_ext * β →
      ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_cl' := fun τ =>
        (w_cap * K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (b_ext * β * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      HasDerivAt F_cl' (((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      0 < ((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro p hp0 hp1
    refine ⟨?_, ?_⟩
    · intro A1 A2 hlt
      have hpow : (1 - p) ^ A2 < (1 - p) ^ A1 := pow_lt_pow_right_of_lt_one₀ (by linarith) (by linarith) hlt
      linarith
    · intro A
      have h := bernoulli_one_sub_ge p hp0.le hp1.le A
      linarith
  · intro n m g k pins w u hwnot hwu e_star he_conn hdead hkp V hmin
    let V' := Function.update V w (V u)
    have hkeep : ∀ v : Fin n, v ≠ w → V' v = V v := fun v hv => Function.update_of_ne hv _ V
    have hpins : ∀ p ∈ pins, V' p = V p := fun p hp => hkeep p (fun hpw => hwnot (hpw ▸ hp))
    have hVw : V' w = V u := Function.update_self w (V u) V
    have hVu : V' u = V u := hkeep u hwu.symm
    have hdiff : dirichletEnergy g k V - dirichletEnergy g k V' = k e_star * (V w - V u) ^ 2 := by
      unfold dirichletEnergy
      rw [← Finset.sum_sub_distrib]
      have hpt : ∀ e : Fin m,
          k e * (V (g.src e) - V (g.dst e)) ^ 2 - k e * (V' (g.src e) - V' (g.dst e)) ^ 2 =
            if e = e_star then k e_star * (V w - V u) ^ 2 else 0 := by
        intro e
        by_cases he : e = e_star
        · subst he; simp only [ite_true]
          rcases he_conn with ⟨hs, hd⟩ | ⟨hs, hd⟩ <;> (rw [hs, hd, hVw, hVu]; ring)
        · simp only [he, ite_false]
          by_cases htouch : g.src e = w ∨ g.dst e = w
          · rw [hdead e he htouch]; ring
          · push Not at htouch
            rw [hkeep (g.src e) htouch.1, hkeep (g.dst e) htouch.2]; ring
      simp_rw [hpt]; simp
    have hle : dirichletEnergy g k V ≤ dirichletEnergy g k V' := hmin V' hpins
    have hsq_nn : 0 ≤ (V w - V u) ^ 2 := sq_nonneg _
    have hsq_eq : (V w - V u) ^ 2 = 0 := by nlinarith
    have heq : V w = V u := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq_eq)
    exact ⟨heq, by rw [heq]; ring⟩
  · intro D hD K_star b_ext w_cap β hKs hlt U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_cl'
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    obtain ⟨_, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
    rw [hU0] at htr2
    have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
      have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hd2 : HasDerivAt F_cl' (((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have ha := trace_linear_hasDerivAt (w_cap * K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U' U''0 hderU'
      have hb := trace_linear_hasDerivAt (b_ext * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U' U''0 hderU'
      have hsum := ha.add hb
      rw [htr2, hI_d2] at hsum
      convert hsum using 1; ring
    have hpos : 0 < ((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0) :=
      mul_pos (div_pos (mul_pos (by linarith) hKs) hD_pos) (frobNormSq_pos_of_ne_zero hU'ne)
    exact ⟨hd2, hpos⟩

/-! ### Theorem 6: Direct `Foundation` (`73607b2f`) Anchor -/

/-- Theorem 6: Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) Anchor bundling
`Bessel.R0_lt_half`, `U(1)` `JointCoherenceAscent`, `SettledLattice`,
`MaxwellOrganogenesisAndScaleLaws`, `CliffordMotherPrimitive` (`U(1)` + `SU(2)`),
and Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`). -/
theorem foundation_clifford_clr_anchor_rj22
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
