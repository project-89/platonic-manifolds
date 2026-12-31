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
# Lean 4 Formal Companion — Experiment `R-J21` (`OppositeWorldTrapEscape.lean`)

Directly imports `Foundation` (`6d86e6164ef358d3e4145f704f972f19e81f1d16`) and proves 6
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) establishing the mathematical foundations of
Experiment `R-J21` (escaping `R-J20`'s dead-bond traps via a single blind uniform re-nucleation
pulse, separating constant-floor no-go from transient pulsing, and breaking one-pass local
triangle holonomy on bipartite 3D and noisy buried manifolds):

1. **`constant_floor_no_go_trap_and_recloaking`:**
   Proves why a permanent nonzero bond floor `K_e ≥ ε > 0` cannot solve `R-J20`'s dead-bond trap
   without re-cloaking the seam:
   (a) whenever `0 < d_s * ε < K*`, the antipodal 1-wire captured frame `U(0) = -I_D` (with `d_s`
       sheet neighbors at `I_D` held at `ε`) STILL has exact `0` first derivative and strictly
       negative second derivative `-((K* - d_s * ε) / D) ‖U'(0)‖_F² < 0` along EVERY smooth `O(D)`
       curve with `U'(0) ≠ 0` — so no small permanent floor can destabilize the local trap;
   (b) conversely, keeping every edge at `k_e ≥ ε > 0` across `P` edge-disjoint cross-seam simple
       paths of lengths `ℓ_1, …, ℓ_P` forces `∑_p (ε / ℓ_p) ≤ dirichletEnergy g k V` for EVERY
       pinned potential `V`; concretely, at the trap-breaking floor `ε ≥ K* / 5` on `R-J20`'s
       sheet (`G_hom = (48/15) K*`), just `P = 16` direct cross-seam wires force `G_eff / G_hom ≥ 1`.
2. **`blind_renucleation_two_inequality_quartic_window`:**
   Proves an exact static, local, single-captor design window (NOT a sufficient condition for
   global dynamical recovery) for a single blind uniform pulse `K_e ← max(K_e, β K*)` (`0 < β < 1`)
   after Stage-1 settling:
   (a) **Single-Captor Trap Instability (`d_s * β > 1`):** modeling ONLY the `d_s` synchronized
       sheet neighbors at `I_D` (pulsed to `β K*`) against 1 captured clutter wire at `K*` toward
       `U_0 ∈ O(D)` — explicitly omitting the other `d_c - 1` pulsed clutter wires at the captured
       vertex — proves:
       (i) `F_loc(I_D) - F_loc(U_0) = ((d_s * β - 1) * K* / (2 D)) ‖U_0 - I_D‖_F² > 0` for all `U_0 ≠ I_D`,
       (ii) the antipodal trap `U_0 = -I_D` flips strictly UNSTABLE with positive second variation
            `+((d_s * β - 1) * K* / D) ‖U'(0)‖_F² > 0` along every smooth `O(D)` curve with `U'(0) ≠ 0`
            (other symmetric orthogonal reflections `U_0ᵀ = U_0 ≠ ±I_D` are not separately asserted unstable), and
       (iii) for any non-symmetric `U_0` (`U_0ᵀ ≠ U_0`), the Riemannian skew gradient is strictly nonzero;
   (b) **Static Healthy-Vertex Frobenius Heuristic (`β² < (d_s² / d_c) * (r² - 16) / 16`):** on an
       already-locked healthy vertex (`d_s` sheet bonds at `K*`, `d_c` clutter wires pulsed only
       to `β K*`), the static Frobenius force-SNR proxy scales as `(d_s² / d_c) / β²`, clearing
       `16 / (r² - 16)` iff `β² < (d_s² / d_c)(r² - 16)/16`;
   (c) **Algebraic Nonemptiness (`d_c < ((r² - 16) / 16) d_s⁴`):** the two inequalities admit a
       common `β > 0` iff `d_c < ((r² - 16) / 16) d_s⁴`, explicitly containing `β = 7/20 = 0.35`
       for `r = 5, d_s = 5` at `d_c ∈ {32, 40, 48}`. **Scope caveat:** because the remaining
       `d_c - 1` pulsed clutter wires at a captured site and global multi-site dynamics are
       omitted, this algebraic window is a local design heuristic rather than a global recovery
       capacity guarantee (for instance, 3D `4×` clutter `d_s = 6, d_c = 24` lies inside the
       algebraic inequality yet breaks down globally).
3. **`cluster_capture_escape_and_autonomous_post_pulse_ascent`:**
   (a) Generalizes antipodal trap instability to a rigid, antipodal captured multi-site cluster
       attached by `b_ext` dead sheet bonds to `I_D` (pulsed to `β K*`) and `w_cap` active clutter
       wires at `K*` toward `-I_D` (omitting other pulsed clutter wires): whenever `b_ext * β > w_cap`,
       the antipodal cluster flips strictly unstable `+((b_ext * β - w_cap) * K* / D) ‖U'(0)‖_F² > 0`;
   (b) After the instantaneous pulse (`t > T_1`), unmodified autonomous Riemannian `SO(D) × ℝ_+^M`
       `CliffordMotherPrimitive + Foundation.CLR` satisfies exact non-negative Free-Capital
       dissipation `dF_mat / dt ≥ 0` (zero permanent floor) AND drives every subcritical clutter
       and seam bond (`c(s) ≤ c_max < 4/r`) exponentially from `β K*` down to `≤ β K* exp(-γ t)`.
4. **`bipartite_3d_cubic_zero_triangles_and_conductance_law`:**
   (a) Proves that on any `Lx × Ly × Lz` 3D `NN` cubic lattice (periodic in even `Ly, Lz`, open
       in `x`), the checkerboard parity coloring `χ(x, y, z) = decide ((x + y + z) % 2 = 1)` flips
       across every `NN` edge, proving **ZERO** pure buried 3-cycles exist anywhere in the lattice;
   (b) Taking the `8×8×4` homogeneous conductance `G_hom = (32/7) K*` as given, proves any single
       captured `K*` electrode bypass reaching the opposite face in `ℓ ≤ 4` hops forces
       `G_eff / G_hom ≥ 7/128`.
5. **`collective_noise_averaging_and_holonomy_cubing_law`:**
   (a) In a small-angle uncorrelated scalar edge-noise model (`Var = σ²`), the `d_s`-neighbor
       averaged vertex field error has exact variance `σ² / d_s`, giving an exact `3 d_s`× variance
       ratio against the given 3-cycle variance `3 σ²` (`24×` at `d_s = 8`, `15×` at `d_s = 5`);
   (b) Under Gaussian-like edge attenuation `exp(-σ² / 2)`, 3-edge triangle holonomy attenuates as
       `(exp(-σ² / 2))³ = exp(-3 σ² / 2) < exp(-σ² / 2)`, decaying `3×` faster in exponent.
6. **`interior_port_leaf_shield_and_foundation_anchor_rj21`:**
   (a) Proves that any fully detached unpinned vertex (e.g. a `d_s = 5` rim or seam vertex when
       electrodes sit in the `d_s = 8` interior) with at most one active wire carries identically
       zero harmonic current;
   (b) Direct `Foundation` (`6d86e616`) anchor bundling `Bessel.R0_lt_half`, `U(1)`
       `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`,
       `CliffordMotherPrimitive` (`U(1)` + `SU(2)`), and Rung-2 Module 92.
-/

namespace Platonic.OppositeWorldTrapEscape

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

private lemma fin_sum_telescope : ∀ (ℓ : ℕ) (f : Fin (ℓ + 1) → ℝ),
    ∑ t : Fin ℓ, (f t.succ - f t.castSucc) = f (Fin.last ℓ) - f 0
  | 0, f => by simp
  | ℓ + 1, f => by
    rw [Fin.sum_univ_castSucc]
    have ih := fin_sum_telescope ℓ (fun i => f i.castSucc)
    have hcast : ∀ t : Fin ℓ,
        f t.castSucc.succ - f t.castSucc.castSucc =
          f t.succ.castSucc - f t.castSucc.castSucc := fun _ => rfl
    simp_rw [hcast]
    rw [ih]
    simp only [Fin.succ_last, Fin.castSucc_zero]
    ring

/-- Core differential identity for ANY smooth curve `U : ℝ → O(D)`:
differentiating `((U τ)ᵀ * U τ) a a = 1` twice at `0` gives
`((U' 0)ᵀ * U 0).trace = 0` and `(U''0ᵀ * U 0).trace = -frobNormSq (U' 0)`. -/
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

private lemma single_path_cauchy_schwarz {n m ℓ : ℕ} (hℓ : 0 < ℓ)
    (g : BondGraph n m) (k : Fin m → ℝ)
    (path : Fin ℓ → Fin m)
    (u : Fin (ℓ + 1) → Fin n)
    (hconnect : ∀ t : Fin ℓ,
      (g.src (path t) = u t.castSucc ∧ g.dst (path t) = u t.succ) ∨
      (g.src (path t) = u t.succ ∧ g.dst (path t) = u t.castSucc))
    (hk_pos : ∀ t : Fin ℓ, 0 < k (path t))
    (V : Fin n → ℝ) (hV0 : V (u 0) = 0) (hV1 : V (u (Fin.last ℓ)) = 1) :
    (∑ t : Fin ℓ, (k (path t))⁻¹)⁻¹ ≤
      ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2 := by
  have htele : ∑ t : Fin ℓ, (V (u t.succ) - V (u t.castSucc)) = 1 := by
    have h := fin_sum_telescope ℓ (fun i => V (u i))
    rw [hV1, hV0, sub_zero] at h
    exact h
  have hR_pos : 0 < ∑ t : Fin ℓ, (k (path t))⁻¹ :=
    Finset.sum_pos (fun t _ => inv_pos.mpr (hk_pos t)) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hℓ⟩⟩)
  have hcs : (1 : ℝ) ^ 2 ≤
      (∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2) *
        (∑ t : Fin ℓ, (k (path t))⁻¹) := by
    have h1 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun t : Fin ℓ => Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc)))
      (fun t : Fin ℓ => (Real.sqrt (k (path t)))⁻¹)
    have hlhs : ∑ t : Fin ℓ,
        (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) *
          (Real.sqrt (k (path t)))⁻¹ = 1 := by
      have hpt : ∀ t : Fin ℓ,
          (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) *
            (Real.sqrt (k (path t)))⁻¹ = V (u t.succ) - V (u t.castSucc) := by
        intro t
        have hsqne : Real.sqrt (k (path t)) ≠ 0 := (Real.sqrt_pos.mpr (hk_pos t)).ne'
        field_simp [hsqne]
      simp_rw [hpt]; exact htele
    have hr1 : ∀ t : Fin ℓ,
        (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) ^ 2 =
          k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 := fun t => by
      rw [mul_pow, Real.sq_sqrt (hk_pos t).le]
    have hr2 : ∀ t : Fin ℓ, ((Real.sqrt (k (path t)))⁻¹) ^ 2 = (k (path t))⁻¹ := fun t => by
      rw [inv_pow, Real.sq_sqrt (hk_pos t).le]
    rw [hlhs] at h1
    simp_rw [hr1, hr2] at h1
    exact h1
  have hrew : ∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 =
      ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    rcases hconnect t with ⟨hs, hd⟩ | ⟨hs, hd⟩
    · rw [hs, hd]; ring
    · rw [hs, hd]
  rw [← hrew, inv_le_iff_one_le_mul₀' hR_pos]
  simpa [mul_comm] using hcs

/-! ### Theorem 1: Constant-Floor No-Go (Trap Survival vs. Mandatory Seam Re-Cloaking) -/

/-- Theorem 1: Permanent Nonzero Bond Floor No-Go Theorem.
Proves why no constant bond floor `K_e ≥ ε > 0` can resolve `R-J20`'s dead-bond trap without
re-cloaking the buried seam:
(1) Trap Survival (`d_s * ε < K*`): for ANY smooth curve `U : ℝ → O(D)` through the antipodal
    1-wire captured frame `U(0) = -I_D` with nonzero velocity `U'(0) ≠ 0`, the local Free Capital
    `F_flr(τ) = (K*/D) Tr(U(τ)ᵀ (-I_D)) + (d_s * ε / D) Tr(U(τ)ᵀ I_D)` has exact `0` first
    derivative and strictly negative second derivative `-((K* - d_s * ε) / D) ‖U'(0)‖_F² < 0`,
    so the 1-wire trap remains a strict local maximum;
(2) Mandatory Seam Re-Cloaking: conversely, if `k e ≥ ε > 0` on all edges, then ANY collection
    of `P` pairwise edge-disjoint simple cross-seam paths of lengths `ℓ_p ≥ 1` forces
    `∑ p, ε / (ℓ_p : ℝ) ≤ dirichletEnergy g k V` for EVERY pinned potential `V`; concretely,
    at the trap-breaking floor `ε ≥ K* / 5` on `R-J20`'s sheet (`G_hom = (48/15) K*`), just
    `P ≥ 16` direct 1-hop cross-seam wires force `G_eff / G_hom ≥ 1`. -/
theorem constant_floor_no_go_trap_and_recloaking :
    -- (1) Any permanent floor ε < K* / d_s leaves the antipodal 1-wire trap strictly locally stable
    (∀ {D : ℕ}, 0 < D → ∀ {K_star ε d_s : ℝ},
      0 < K_star → d_s * ε < K_star →
      ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_flr := fun τ =>
        (K_star / (D : ℝ)) * ((U τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (d_s * ε / (D : ℝ)) * ((U τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      let F_flr' := fun τ =>
        (K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (d_s * ε / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      HasDerivAt F_flr 0 0 ∧
      HasDerivAt F_flr' (-((K_star - d_s * ε) / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      -((K_star - d_s * ε) / (D : ℝ)) * frobNormSq (U' 0) < 0) ∧
    -- (2) Permanent floor ε > 0 across P edge-disjoint cross-seam paths forces seam re-cloaking
    (∀ {n m P : ℕ} (g : BondGraph n m) (k : Fin m → ℝ) (ε : ℝ),
      0 < ε → (∀ e, ε ≤ k e) →
      ∀ (ℓ : Fin P → ℕ), (∀ p, 0 < ℓ p) →
        ∀ (path : ∀ p : Fin P, Fin (ℓ p) → Fin m),
        (∀ p, Function.Injective (path p)) →
        (∀ p q : Fin P, p ≠ q → ∀ t1 t2, path p t1 ≠ path q t2) →
        ∀ (u : ∀ p : Fin P, Fin (ℓ p + 1) → Fin n),
        (∀ p (t : Fin (ℓ p)),
          (g.src (path p t) = u p t.castSucc ∧ g.dst (path p t) = u p t.succ) ∨
          (g.src (path p t) = u p t.succ ∧ g.dst (path p t) = u p t.castSucc)) →
        ∀ (V : Fin n → ℝ),
        (∀ p, V (u p 0) = 0) → (∀ p, V (u p (Fin.last (ℓ p))) = 1) →
      ∑ p : Fin P, ε / (ℓ p : ℝ) ≤ dirichletEnergy g k V ∧
      (∀ K_star : ℝ, 0 < K_star → K_star / 5 ≤ ε → 16 ≤ P → (∀ p, ℓ p = 1) →
        (1 : ℝ) ≤ dirichletEnergy g k V / ((48 / 15 : ℝ) * K_star))) := by
  refine ⟨?_, ?_⟩
  · intro D hD K_star ε d_s _hKs hlt U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_flr F_flr'
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    obtain ⟨htr1, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
    rw [hU0] at htr1 htr2
    have hI_d1 : ((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = 0 := by
      have h1 : ((U' 0)ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -(((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
      have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hd1 : HasDerivAt F_flr 0 0 := by
      have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U (U' 0) (hderU 0)
      have hb := trace_linear_hasDerivAt (d_s * ε / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U (U' 0) (hderU 0)
      have hsum := ha.add hb
      rw [htr1, hI_d1] at hsum
      convert hsum using 1; ring
    have hd2 : HasDerivAt F_flr' (-((K_star - d_s * ε) / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U' U''0 hderU'
      have hb := trace_linear_hasDerivAt (d_s * ε / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U' U''0 hderU'
      have hsum := ha.add hb
      rw [htr2, hI_d2] at hsum
      convert hsum using 1; ring
    have hneg : -((K_star - d_s * ε) / (D : ℝ)) * frobNormSq (U' 0) < 0 := by
      have h1 : 0 < (K_star - d_s * ε) / (D : ℝ) := div_pos (by linarith) hD_pos
      have h2 : 0 < frobNormSq (U' 0) := frobNormSq_pos_of_ne_zero hU'ne
      nlinarith
    exact ⟨hd1, hd2, hneg⟩
  · intro n m P g k ε hε hk_ge ℓ hℓ path hpinj hdisj u hconn V hV0 hV1
    have hpath_lb : ∀ p : Fin P,
        ε / (ℓ p : ℝ) ≤
          ∑ e ∈ Finset.image (path p) Finset.univ, k e * (V (g.src e) - V (g.dst e)) ^ 2 := by
      intro p
      have hk_pos : ∀ t : Fin (ℓ p), 0 < k (path p t) := fun t => lt_of_lt_of_le hε (hk_ge _)
      have hcs := single_path_cauchy_schwarz (hℓ p) g k (path p) (u p) (hconn p) hk_pos V (hV0 p) (hV1 p)
      have hℓp_pos : (0 : ℝ) < (ℓ p : ℝ) := by exact_mod_cast hℓ p
      have hR_pos : 0 < ∑ t : Fin (ℓ p), (k (path p t))⁻¹ :=
        Finset.sum_pos (fun t _ => inv_pos.mpr (hk_pos t))
          (Finset.univ_nonempty_iff.mpr ⟨⟨0, hℓ p⟩⟩)
      have hR_le : ∑ t : Fin (ℓ p), (k (path p t))⁻¹ ≤ (ℓ p : ℝ) / ε := by
        calc ∑ t : Fin (ℓ p), (k (path p t))⁻¹
            ≤ ∑ _t : Fin (ℓ p), ε⁻¹ :=
              Finset.sum_le_sum fun t _ => (inv_le_inv₀ (hk_pos t) hε).mpr (hk_ge _)
          _ = (ℓ p : ℝ) * ε⁻¹ := by simp
          _ = (ℓ p : ℝ) / ε := by rw [div_eq_mul_inv]
      have hinv : ε / (ℓ p : ℝ) ≤ (∑ t : Fin (ℓ p), (k (path p t))⁻¹)⁻¹ := by
        have h1 := (inv_le_inv₀ (div_pos hℓp_pos hε) hR_pos).mpr hR_le
        rwa [inv_div] at h1
      have himg : ∑ t : Fin (ℓ p), k (path p t) * (V (g.src (path p t)) - V (g.dst (path p t))) ^ 2 =
          ∑ e ∈ Finset.image (path p) Finset.univ, k e * (V (g.src e) - V (g.dst e)) ^ 2 := by
        rw [Finset.sum_image (fun a _ b _ hab => hpinj p hab)]
      rw [← himg]
      exact le_trans hinv hcs
    have hdisj_sets : Set.PairwiseDisjoint (↑(Finset.univ : Finset (Fin P)) : Set (Fin P))
        (fun p => Finset.image (path p) Finset.univ) := by
      intro p _ q _ hpq
      change Disjoint (Finset.image (path p) Finset.univ) (Finset.image (path q) Finset.univ)
      rw [Finset.disjoint_left]
      intro e hep heq
      rcases Finset.mem_image.mp hep with ⟨t1, _, rfl⟩
      rcases Finset.mem_image.mp heq with ⟨t2, _, h2⟩
      exact hdisj p q hpq t1 t2 h2.symm
    have hmain : ∑ p : Fin P, ε / (ℓ p : ℝ) ≤ dirichletEnergy g k V := by
      calc ∑ p : Fin P, ε / (ℓ p : ℝ)
          ≤ ∑ p : Fin P, ∑ e ∈ Finset.image (path p) Finset.univ,
              k e * (V (g.src e) - V (g.dst e)) ^ 2 :=
            Finset.sum_le_sum fun p _ => hpath_lb p
        _ = ∑ e ∈ Finset.biUnion Finset.univ (fun p => Finset.image (path p) Finset.univ),
              k e * (V (g.src e) - V (g.dst e)) ^ 2 := by
            rw [Finset.sum_biUnion hdisj_sets]
        _ ≤ ∑ e : Fin m, k e * (V (g.src e) - V (g.dst e)) ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
              (fun e _ _ => mul_nonneg (le_trans hε.le (hk_ge e)) (sq_nonneg _))
    refine ⟨hmain, ?_⟩
    intro K_star hKs hε5 hP16 hℓ1
    have hsum_eq : ∑ p : Fin P, ε / (ℓ p : ℝ) = (P : ℝ) * ε := by
      have hpt : ∀ p : Fin P, ε / (ℓ p : ℝ) = ε := fun p => by rw [hℓ1 p]; simp
      simp_rw [hpt, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hP_r : (16 : ℝ) ≤ (P : ℝ) := by exact_mod_cast hP16
    have hGhom_pos : 0 < (48 / 15 : ℝ) * K_star := by positivity
    rw [le_div_iff₀ hGhom_pos, one_mul]
    have hlb : (48 / 15 : ℝ) * K_star ≤ (P : ℝ) * ε := by nlinarith
    linarith

/-! ### Theorem 2: Static Local Single-Captor Re-Nucleation Design Window (`d_s⁴` Heuristic) -/

/-- Theorem 2: Static Local Single-Captor Re-Nucleation Design Window.
Establishes a static, local, single-captor design window (NOT a sufficient condition for global
recovery) for a blind uniform pulse `K_e ← max(K_e, β K*)` (`0 < β < 1`) after Stage-1 settling:
(1) **Single-Captor Trap Instability (`d_s * β > 1`):** modeling ONLY the `d_s` synchronized
    sheet neighbors at `I_D` (pulsed to `β K*`) against 1 captured clutter wire at `K*` toward
    `U_0 ∈ O(D)` — explicitly omitting the other `d_c - 1` pulsed clutter wires at the captured site:
    - `F_loc(I_D) - F_loc(U_0) = ((d_s * β - 1) * K* / (2 D)) ‖U_0 - I_D‖_F² > 0` for all `U_0 ≠ I_D`;
    - the antipodal trap `U_0 = -I_D` becomes strictly UNSTABLE along EVERY smooth `O(D)` curve
      (`+((d_s * β - 1) * K* / D) ‖U'(0)‖_F² > 0`; other symmetric reflections `U_0ᵀ = U_0 ≠ ±I_D`
      are not separately asserted unstable);
    - for any non-symmetric `U_0` (`U_0ᵀ ≠ U_0`), the Riemannian skew gradient is strictly nonzero;
(2) **Static Healthy-Vertex Frobenius Heuristic & Algebraic Nonemptiness:** on already-locked
    healthy vertices (`K_s = K*`, pulsed clutter `K_c = β K*`), the static Frobenius SNR proxy
    scales as `(d_s² / d_c) / β²`, clearing `16 / (r² - 16)` iff `β² < (d_s² / d_c) * (r² - 16) / 16`;
    combining with `1 / d_s < β` admits a common `β > 0` iff `d_c < ((r² - 16) / 16) * d_s⁴`,
    and explicitly verifies `β = 7 / 20 = 0.35` lies inside this algebraic interval for `r = 5, d_s = 5`
    at `d_c ∈ {32, 40, 48}`. Scope caveat: omitting the other `d_c - 1` pulsed clutter wires and
    global multi-site dynamics means this window is a local design heuristic, not a sufficient
    global capacity law (e.g. 3D `4×` clutter `d_s = 6, d_c = 24` satisfies the inequality yet fails globally). -/
theorem blind_renucleation_two_inequality_quartic_window :
    -- (1) Trap annihilation whenever d_s * β > 1
    (∀ {D : ℕ}, 0 < D → ∀ {K_star d_s β : ℝ},
      0 < K_star → 0 < d_s → 0 < β → 1 < d_s * β →
      -- (1a) Global dominance of I_D over any captured U_0 ∈ O(D), U_0 ≠ I_D
      (∀ (U0 : Matrix (Fin D) (Fin D) ℝ), U0ᵀ * U0 = 1 →
        let F_at := fun (U : Matrix (Fin D) (Fin D) ℝ) =>
          (K_star / (D : ℝ)) * (Uᵀ * U0).trace + (d_s * β * K_star / (D : ℝ)) * (Uᵀ * 1).trace
        F_at 1 - F_at U0 = ((d_s * β - 1) * K_star / (2 * (D : ℝ))) * frobNormSq (U0 - 1) ∧
        (U0 ≠ 1 → F_at U0 < F_at 1) ∧
        (U0ᵀ ≠ U0 → skewPart (U0ᵀ * ((K_star / (D : ℝ)) • U0 + (d_s * β * K_star / (D : ℝ)) • 1)) ≠ 0)) ∧
      -- (1b) Antipodal trap U_0 = -I_D flips strictly unstable along EVERY smooth O(D) curve
      (∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
        (∀ τ, (U τ)ᵀ * U τ = 1) →
        U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
        U' 0 ≠ 0 →
        (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
        (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
        let F_p := fun τ =>
          (K_star / (D : ℝ)) * ((U τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
          (d_s * β * K_star / (D : ℝ)) * ((U τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
        let F_p' := fun τ =>
          (K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
          (d_s * β * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
        HasDerivAt F_p 0 0 ∧
        HasDerivAt F_p' (((d_s * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
        0 < ((d_s * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0))) ∧
    -- (2) Exact healthy-vertex SNR amplification (1/β²) & quartic d_s⁴ nonemptiness law
    (∀ {r d_s d_c : ℝ}, 4 < r → 0 < d_s → 0 < d_c →
      (∀ {β : ℝ}, 0 < β →
        (16 / (r ^ 2 - 16) < (d_s ^ 2 / d_c) * (1 / β) ^ 2 ↔
          β ^ 2 < (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16)) ∧
      ((∃ β : ℝ, 0 < β ∧ 1 < d_s * β ∧ 16 / (r ^ 2 - 16) < (d_s ^ 2 / d_c) * (1 / β) ^ 2) ↔
        d_c < ((r ^ 2 - 16) / 16) * d_s ^ 4)) ∧
    -- (3) Concrete R-J21 operating point β = 7/20 = 0.35 clears r=5, d_s=5 across 4x, 5x, AND 6x!
    ((1 : ℝ) < 5 * (7 / 20 : ℝ) ∧
      (16 : ℝ) / ((5 : ℝ) ^ 2 - 16) < ((5 : ℝ) ^ 2 / 32) * (1 / (7 / 20 : ℝ)) ^ 2 ∧
      (16 : ℝ) / ((5 : ℝ) ^ 2 - 16) < ((5 : ℝ) ^ 2 / 40) * (1 / (7 / 20 : ℝ)) ^ 2 ∧
      (16 : ℝ) / ((5 : ℝ) ^ 2 - 16) < ((5 : ℝ) ^ 2 / 48) * (1 / (7 / 20 : ℝ)) ^ 2) := by
  refine ⟨?_, ?_, by norm_num⟩
  · intro D hD K_star d_s β hKs hds hβ hdb
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    have hD_ne : (D : ℝ) ≠ 0 := hD_pos.ne'
    refine ⟨?_, ?_⟩
    · intro U0 hU0 F_at
      have htr1 : ((1 : Matrix (Fin D) (Fin D) ℝ)ᵀ * 1).trace = (D : ℝ) := by
        simp [Matrix.trace, Matrix.diag_apply]
      have htrU0U0 : (U0ᵀ * U0).trace = (D : ℝ) := by
        rw [hU0]; simp [Matrix.trace, Matrix.diag_apply]
      have htrU0_sym : ((1 : Matrix (Fin D) (Fin D) ℝ)ᵀ * U0).trace = (U0ᵀ * 1).trace := by
        rw [Matrix.transpose_one, Matrix.one_mul, Matrix.mul_one, Matrix.trace_transpose]
      have hnorm_id : frobNormSq (U0 - 1) = 2 * ((D : ℝ) - (U0ᵀ * 1).trace) := by
        rw [frobNormSq, frobInner_eq_trace, Matrix.transpose_sub, Matrix.transpose_one]
        have hexp : (U0ᵀ - 1) * (U0 - 1) = U0ᵀ * U0 - U0ᵀ * 1 - 1 * U0 + 1 * 1 := by
          rw [sub_mul, mul_sub, mul_sub]; abel
        rw [hexp, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub, htrU0U0, Matrix.one_mul,
          Matrix.mul_one, Matrix.trace_transpose, Matrix.one_mul]
        have hI : (1 : Matrix (Fin D) (Fin D) ℝ).trace = (D : ℝ) := by
          simp [Matrix.trace, Matrix.diag_apply]
        rw [hI]; ring
      have hdiff : F_at 1 - F_at U0 =
          ((d_s * β - 1) * K_star / (2 * (D : ℝ))) * frobNormSq (U0 - 1) := by
        dsimp only [F_at]
        rw [htr1, htrU0U0, htrU0_sym, hnorm_id]
        field_simp [hD_ne]; ring
      refine ⟨hdiff, ?_, ?_⟩
      · intro hne
        have hsub_ne : U0 - 1 ≠ 0 := sub_ne_zero.mpr hne
        have hpos1 : 0 < (d_s * β - 1) * K_star / (2 * (D : ℝ)) :=
          div_pos (mul_pos (by linarith) hKs) (by positivity)
        have hpos2 : 0 < frobNormSq (U0 - 1) := frobNormSq_pos_of_ne_zero hsub_ne
        linarith [mul_pos hpos1 hpos2]
      · intro hnsym hzero
        apply hnsym
        have hmul : U0ᵀ * ((K_star / (D : ℝ)) • U0 + (d_s * β * K_star / (D : ℝ)) • 1) =
            (K_star / (D : ℝ)) • (1 : Matrix (Fin D) (Fin D) ℝ) +
            (d_s * β * K_star / (D : ℝ)) • U0ᵀ := by
          rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, hU0, Matrix.mul_one]
        rw [hmul] at hzero
        unfold skewPart at hzero
        have hcoef : (d_s * β * K_star / (D : ℝ)) ≠ 0 := by positivity
        have h1 : (K_star / (D : ℝ)) • (1 : Matrix (Fin D) (Fin D) ℝ) +
            (d_s * β * K_star / (D : ℝ)) • U0ᵀ -
            ((K_star / (D : ℝ)) • (1 : Matrix (Fin D) (Fin D) ℝ) +
            (d_s * β * K_star / (D : ℝ)) • U0ᵀ)ᵀ = 0 := by
          have := smul_eq_zero.mp hzero
          rcases this with h | h
          · norm_num at h
          · exact h
        rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one,
          Matrix.transpose_smul, Matrix.transpose_transpose] at h1
        have h2 : (d_s * β * K_star / (D : ℝ)) • (U0ᵀ - U0) = 0 := by
          rw [smul_sub]
          have hcancel : (K_star / (D : ℝ)) • (1 : Matrix (Fin D) (Fin D) ℝ) +
              (d_s * β * K_star / (D : ℝ)) • U0ᵀ -
              ((K_star / (D : ℝ)) • (1 : Matrix (Fin D) (Fin D) ℝ) +
              (d_s * β * K_star / (D : ℝ)) • U0) =
              (d_s * β * K_star / (D : ℝ)) • U0ᵀ - (d_s * β * K_star / (D : ℝ)) • U0 := by abel
          rw [← hcancel]; exact h1
        rcases smul_eq_zero.mp h2 with h | h
        · exact absurd h hcoef
        · exact sub_eq_zero.mp h
    · intro U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_p F_p'
      obtain ⟨htr1, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
      rw [hU0] at htr1 htr2
      have hI_d1 : ((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = 0 := by
        have h1 : ((U' 0)ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
            -(((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
          rw [Matrix.mul_neg, Matrix.trace_neg]
        linarith
      have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
        have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
            -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
          rw [Matrix.mul_neg, Matrix.trace_neg]
        linarith
      have hd1 : HasDerivAt F_p 0 0 := by
        have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
          U (U' 0) (hderU 0)
        have hb := trace_linear_hasDerivAt (d_s * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
          U (U' 0) (hderU 0)
        have hsum := ha.add hb
        rw [htr1, hI_d1] at hsum
        convert hsum using 1; ring
      have hd2 : HasDerivAt F_p' (((d_s * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
        have ha := trace_linear_hasDerivAt (K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
          U' U''0 hderU'
        have hb := trace_linear_hasDerivAt (d_s * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
          U' U''0 hderU'
        have hsum := ha.add hb
        rw [htr2, hI_d2] at hsum
        convert hsum using 1; ring
      have hpos : 0 < ((d_s * β - 1) * K_star / (D : ℝ)) * frobNormSq (U' 0) :=
        mul_pos (div_pos (mul_pos (by linarith) hKs) hD_pos) (frobNormSq_pos_of_ne_zero hU'ne)
      exact ⟨hd1, hd2, hpos⟩
  · intro r d_s d_c hr hds hdc
    have hr2 : 0 < r ^ 2 - 16 := by nlinarith
    have hiff : ∀ {β : ℝ}, 0 < β →
        (16 / (r ^ 2 - 16) < (d_s ^ 2 / d_c) * (1 / β) ^ 2 ↔
          β ^ 2 < (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16) := by
      intro β hβ
      have hβ2 : 0 < β ^ 2 := sq_pos_of_pos hβ
      have hrew : (d_s ^ 2 / d_c) * (1 / β) ^ 2 = (d_s ^ 2 / d_c) / β ^ 2 := by
        field_simp [hdc.ne', hβ.ne']
      rw [hrew, lt_div_iff₀ hβ2, div_mul_eq_mul_div, div_lt_iff₀ hr2]
      have hrew2 : (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16 = ((d_s ^ 2 / d_c) * (r ^ 2 - 16)) / 16 := rfl
      rw [hrew2, lt_div_iff₀ (by norm_num : (0 : ℝ) < 16)]
      constructor <;> intro h <;> linarith
    refine ⟨hiff, ?_⟩
    constructor
    · rintro ⟨β, hβ, hdb, hsnr⟩
      have hupper := (hiff hβ).mp hsnr
      have hinv : 1 / d_s < β := by rw [div_lt_iff₀ hds]; linarith
      have hsq : (1 / d_s) ^ 2 < β ^ 2 := by nlinarith [div_pos one_pos hds]
      have hlt : (1 / d_s) ^ 2 < (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16 := lt_trans hsq hupper
      have h1 : 1 / d_s ^ 2 < d_s ^ 2 * (r ^ 2 - 16) / (16 * d_c) := by
        convert hlt using 1 <;> field_simp [hds.ne', hdc.ne']
      rw [div_lt_div_iff₀ (sq_pos_of_pos hds) (by positivity)] at h1
      have h2 : 16 * d_c < (r ^ 2 - 16) * d_s ^ 4 := by nlinarith
      linarith
    · intro hdc4
      have hlo_sq : (1 / d_s) ^ 2 < (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16 := by
        have h1 : 16 * d_c < (r ^ 2 - 16) * d_s ^ 4 := by linarith
        have h2 : 1 / d_s ^ 2 < d_s ^ 2 * (r ^ 2 - 16) / (16 * d_c) := by
          rw [div_lt_div_iff₀ (sq_pos_of_pos hds) (by positivity)]; nlinarith
        convert h2 using 1 <;> field_simp [hds.ne', hdc.ne']
      let lo := 1 / d_s
      let hi := Real.sqrt ((d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16)
      have hlo_pos : 0 < lo := div_pos one_pos hds
      have hhi_sq : hi ^ 2 = (d_s ^ 2 / d_c) * (r ^ 2 - 16) / 16 :=
        Real.sq_sqrt (by positivity)
      have hlo_lt_hi : lo < hi := by
        have hhi_nn : 0 ≤ hi := Real.sqrt_nonneg _
        nlinarith
      let β := (lo + hi) / 2
      have hβ_pos : 0 < β := by dsimp only [β]; linarith
      have hβ_gt : lo < β := by dsimp only [β]; linarith
      have hβ_lt : β < hi := by dsimp only [β]; linarith
      refine ⟨β, hβ_pos, ?_, (hiff hβ_pos).mpr ?_⟩
      · have : 1 / d_s < β := hβ_gt
        rw [div_lt_iff₀ hds] at this; linarith
      · rw [← hhi_sq]; nlinarith

/-! ### Theorem 3: Multi-Site Cluster Trap Escape & Post-Pulse Autonomous Ascent -/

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

/-- Theorem 3: Rigid Antipodal Cluster Trap Instability & Post-Pulse Autonomous Ascent + Extinction.
(1) Generalizes Theorem 2(1) to a rigid, antipodal captured multi-site cluster attached by `b_ext`
    dead sheet bonds to `I_D` (pulsed to `β K*`) and `w_cap` active clutter wires at `K*` toward `-I_D`
    (omitting other pulsed clutter wires): whenever `b_ext * β > w_cap`, the antipodal trapped
    cluster orientation flips strictly unstable with positive second variation
    `+((b_ext * β - w_cap) * K* / D) ‖U'(0)‖_F² > 0`;
(2) Post-pulse autonomous `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR` flow
    satisfies exact non-negative Free-Capital dissipation `dF_mat / dt ≥ 0` with zero floor,
    AND drives every subcritical clutter/seam bond (`c ≤ c_max < 4/r`, starting from `K(0) ≤ β K*`)
    exponentially to `≤ β K* exp(-γ t)`. -/
theorem cluster_capture_escape_and_autonomous_post_pulse_ascent :
    -- (1) Multi-site cluster antipodal trap annihilation whenever b_ext * β > w_cap
    (∀ {D : ℕ}, 0 < D → ∀ {K_star b_ext w_cap β : ℝ},
      0 < K_star → w_cap < b_ext * β →
      ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ) (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U 0 = -(1 : Matrix (Fin D) (Fin D) ℝ) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_cl := fun τ =>
        (w_cap * K_star / (D : ℝ)) * ((U τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (b_ext * β * K_star / (D : ℝ)) * ((U τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      let F_cl' := fun τ =>
        (w_cap * K_star / (D : ℝ)) * ((U' τ)ᵀ * (-(1 : Matrix (Fin D) (Fin D) ℝ))).trace +
        (b_ext * β * K_star / (D : ℝ)) * ((U' τ)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace
      HasDerivAt F_cl 0 0 ∧
      HasDerivAt F_cl' (((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      0 < ((b_ext * β - w_cap) * K_star / (D : ℝ)) * frobNormSq (U' 0)) ∧
    -- (2) Exact post-pulse autonomous SO(D) + Foundation.CLR Free-Capital ascent (zero floor!)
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
    -- (3) Post-pulse exponential re-evaporation of every subcritical pulsed clutter/seam bond
    (∀ {r η c_max T β K_star : ℝ}, 4 < r → 0 < η → c_max < 4 / r → 0 ≤ T →
      ∀ (K c : ℝ → ℝ),
      K 0 ≤ β * K_star →
      (∀ s ∈ Set.Icc 0 T, 0 < K s) →
      (∀ s ∈ Set.Icc 0 T, c s ≤ c_max) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) →
      let γ_ext := η * (2 / r - max c_max 0 / 2)
      0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ (β * K_star) * Real.exp (-γ_ext * t)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro D hD K_star b_ext w_cap β hKs hlt U U' U''0 hU_orth hU0 hU'ne hderU hderU' F_cl F_cl'
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    obtain ⟨htr1, htr2⟩ := orth_curve_first_second_trace U U' U''0 hU_orth hderU hderU'
    rw [hU0] at htr1 htr2
    have hI_d1 : ((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = 0 := by
      have h1 : ((U' 0)ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -(((U' 0)ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hI_d2 : (U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace = frobNormSq (U' 0) := by
      have h1 : (U''0ᵀ * -(1 : Matrix (Fin D) (Fin D) ℝ)).trace =
          -((U''0ᵀ * (1 : Matrix (Fin D) (Fin D) ℝ)).trace) := by
        rw [Matrix.mul_neg, Matrix.trace_neg]
      linarith
    have hd1 : HasDerivAt F_cl 0 0 := by
      have ha := trace_linear_hasDerivAt (w_cap * K_star / (D : ℝ)) (-(1 : Matrix (Fin D) (Fin D) ℝ))
        U (U' 0) (hderU 0)
      have hb := trace_linear_hasDerivAt (b_ext * β * K_star / (D : ℝ)) (1 : Matrix (Fin D) (Fin D) ℝ)
        U (U' 0) (hderU 0)
      have hsum := ha.add hb
      rw [htr1, hI_d1] at hsum
      convert hsum using 1; ring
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
    exact ⟨hd1, hd2, hpos⟩
  · -- Part (2): Exact autonomous SO(D) + CLR Free-Capital dissipation dF/dt >= 0
    intro n m D hD g r η_U η_K hr hηU hηK R U_t k_t t hk_pos hU_der hk_der F_s c_e Ω_i dF
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    let U0 := U_t t
    let k0 := k_t t
    let dU : Fin n → Matrix (Fin D) (Fin D) ℝ :=
      fun i => η_U • (U0 i * Ω_i i)
    -- Derivative of each edge alignment trace Tr(U_src^T R_e U_dst)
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
        rw [hfun, ← hval]
        exact hsum
      exact htr_s.div_const (D : ℝ)
    -- Derivative of each edge Free-Capital term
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
      have hprod := (hk_der e).mul (hedge_c_der e)
      have hsub := hprod.sub hcost
      convert hsub using 1
      have hmob := clrDrift_eq_mobility_form η_K r (c_e e) (k0 e) (hk_pos e) hr.ne'
      rw [hmob]
      ring
    -- Sum over edges and regroup the U-variation by vertices i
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
          intro i
          unfold matLocalField
          rw [Matrix.mul_sum, Matrix.trace_sum]
          refine Finset.sum_congr rfl fun e _ => ?_
          rw [Matrix.mul_add, Matrix.trace_add]
          congr 1
          · by_cases hs : g.src e = i
            · simp [hs, Matrix.trace_smul, smul_eq_mul]
            · simp [hs]
          · by_cases hd : g.dst e = i
            · simp [hd, Matrix.trace_smul, smul_eq_mul]
            · simp [hd]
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
        rw [frobNormSq, frobInner_eq_trace]
        unfold skewPart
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
            = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ) + (1 / 2 : ℝ) • (M + Mᵀ))).trace := by
                congr 2
          _ = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ))).trace +
              (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M + Mᵀ))).trace := by
                rw [Matrix.mul_add, Matrix.trace_add]
          _ = (((1 / 2 : ℝ) • (M - Mᵀ))ᵀ * ((1 / 2 : ℝ) • (M - Mᵀ))).trace := by
                rw [htr_orth, add_zero]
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
      have hR0 : 0 ≤ R0 (k_t t e) := (div_pos (I1_pos _ (hk_pos e)) (I0_pos _)).le
      exact mul_nonneg hηK hR0
    exact ⟨htotal_der, hdF_nn⟩
  · -- Part (3): Post-pulse exponential re-evaporation from K(0) <= β K*
    intro r η c_max T β K_star hr hη hc hT K c hK0 hKp hcle hODE γ_ext
    obtain ⟨hγ, hdec⟩ := clr_subcritical_decay hr hη hc hT K c hKp hcle hODE
    refine ⟨hγ, fun t ht => le_trans (hdec t ht) (mul_le_mul_of_nonneg_right hK0 (Real.exp_pos _).le)⟩

/-! ### Theorem 4: Bipartite 3D Cubic `NN` Lattice — Zero Buried Triangles & Conductance Floor -/

/-- Parity 2-coloring `χ(x, y, z) = decide ((x + y + z) % 2 = 1)` on a 3D lattice `Fin Lx × Fin Ly × Fin Lz`. -/
def cubicParity {Lx Ly Lz : ℕ} (p : Fin Lx × Fin Ly × Fin Lz) : Bool :=
  decide ((p.1.val + p.2.1.val + p.2.2.val) % 2 = 1)

/-- Nearest-neighbor adjacency on a 3D cubic lattice (open in `x`, periodic in `y` and `z`). -/
def isCubicNN {Lx Ly Lz : ℕ} (p q : Fin Lx × Fin Ly × Fin Lz) : Prop :=
  ((p.1.val + 1 = q.1.val ∨ q.1.val + 1 = p.1.val) ∧ p.2.1 = q.2.1 ∧ p.2.2 = q.2.2) ∨
  (p.1 = q.1 ∧ ((p.2.1.val + 1) % Ly = q.2.1.val ∨ (q.2.1.val + 1) % Ly = p.2.1.val) ∧ p.2.2 = q.2.2) ∨
  (p.1 = q.1 ∧ p.2.1 = q.2.1 ∧ ((p.2.2.val + 1) % Lz = q.2.2.val ∨ (q.2.2.val + 1) % Lz = p.2.2.val))

private lemma mod_even_succ_parity {L a b : ℕ} (hEven : L % 2 = 0)
    (hstep : (a + 1) % L = b) :
    (a + 1) % 2 = b % 2 := by
  have hdvd : 2 ∣ L := Nat.dvd_of_mod_eq_zero hEven
  have hmod : ((a + 1) % L) % 2 = (a + 1) % 2 := Nat.mod_mod_of_dvd (a + 1) hdvd
  rw [hstep] at hmod
  exact hmod.symm

/-- Theorem 4: Bipartite 3D Cubic `NN` Lattice — Zero Pure Buried Triangles & Conductance Floor.
(1) Whenever `Ly` and `Lz` are positive even integers, `cubicParity` flips across every 3D `NN`
    edge, proving that ZERO triples `(u, v, w)` form a pure buried 3-cycle (`isCubicNN` is
    triangle-free — one-pass triangle holonomy has zero structural buried signal!);
(2) Taking the `8×8×4` cubic homogeneous conductance `G_hom = (32/7) K*` as given, any single
    captured `K*` electrode bypass reaching the opposite face in `ℓ ≤ 4` active `K*` hops forces
    `G_eff / G_hom ≥ 7 / 128 ≈ 0.0547 ≫ 10⁻³`. -/
theorem bipartite_3d_cubic_zero_triangles_and_conductance_law :
    -- (1) Parity flip on every 3D cubic NN edge & zero pure buried triangles (even Ly, Lz)
    (∀ {Lx Ly Lz : ℕ}, 0 < Ly → 0 < Lz → Ly % 2 = 0 → Lz % 2 = 0 →
      (∀ p q : Fin Lx × Fin Ly × Fin Lz, isCubicNN p q → cubicParity p ≠ cubicParity q) ∧
      (∀ u v w : Fin Lx × Fin Ly × Fin Lz, ¬ (isCubicNN u v ∧ isCubicNN v w ∧ isCubicNN w u))) ∧
    -- (2) Exact 8x8x4 cubic single-wire leak lower bound (G_hom = (32/7) K*, ℓ <= 4 -> >= 7/128)
    (∀ {n m ℓ : ℕ}, 0 < ℓ → ℓ ≤ 4 → ∀ (g : BondGraph n m) (k : Fin m → ℝ) (K_star : ℝ),
      0 < K_star → (∀ e, 0 ≤ k e) →
      ∀ (path : Fin ℓ → Fin m), Function.Injective path →
      ∀ (u : Fin (ℓ + 1) → Fin n),
      (∀ t : Fin ℓ,
        (g.src (path t) = u t.castSucc ∧ g.dst (path t) = u t.succ) ∨
        (g.src (path t) = u t.succ ∧ g.dst (path t) = u t.castSucc)) →
      (∀ t : Fin ℓ, K_star ≤ k (path t)) →
      ∀ (V : Fin n → ℝ), V (u 0) = 0 → V (u (Fin.last ℓ)) = 1 →
      (7 : ℝ) / 128 ≤ dirichletEnergy g k V / ((32 / 7 : ℝ) * K_star)) := by
  refine ⟨?_, ?_⟩
  · intro Lx Ly Lz _hLy _hLz hEy hEz
    have hflip : ∀ p q : Fin Lx × Fin Ly × Fin Lz, isCubicNN p q → cubicParity p ≠ cubicParity q := by
      intro p q hnn
      unfold cubicParity
      rcases hnn with ⟨hx, hy, hz⟩ | ⟨hx, hy, hz⟩ | ⟨hx, hy, hz⟩
      · rcases hx with hx | hx <;>
          (rw [hy, hz]; intro h; have hiff := (decide_eq_decide.mp h); omega)
      · rcases hy with hy | hy
        · have hm := mod_even_succ_parity hEy hy
          rw [hx, hz]; intro h; have hiff := (decide_eq_decide.mp h); omega
        · have hm := mod_even_succ_parity hEy hy
          rw [hx, hz]; intro h; have hiff := (decide_eq_decide.mp h); omega
      · rcases hz with hz | hz
        · have hm := mod_even_succ_parity hEz hz
          rw [hx, hy]; intro h; have hiff := (decide_eq_decide.mp h); omega
        · have hm := mod_even_succ_parity hEz hz
          rw [hx, hy]; intro h; have hiff := (decide_eq_decide.mp h); omega
    refine ⟨hflip, ?_⟩
    intro u v w ⟨h1, h2, h3⟩
    have c1 := hflip u v h1
    have c2 := hflip v w h2
    have c3 := hflip w u h3
    cases hu : cubicParity u <;> cases hv : cubicParity v <;> cases hw : cubicParity w
    all_goals rw [hu, hv] at c1; rw [hv, hw] at c2; rw [hw, hu] at c3
    all_goals first | exact c1 rfl | exact c2 rfl | exact c3 rfl
  · intro n m ℓ hℓ hℓ4 g k K_star hKs hk_nn path hpinj u hconn hkKs V hV0 hV1
    have hk_pos : ∀ t : Fin ℓ, 0 < k (path t) := fun t => lt_of_lt_of_le hKs (hkKs t)
    have hcs := single_path_cauchy_schwarz hℓ g k path u hconn hk_pos V hV0 hV1
    have hpath_le : ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2 ≤
        dirichletEnergy g k V := by
      unfold dirichletEnergy
      calc ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2
          = ∑ e ∈ Finset.image path Finset.univ, k e * (V (g.src e) - V (g.dst e)) ^ 2 := by
            rw [Finset.sum_image (fun a _ b _ hab => hpinj hab)]
        _ ≤ ∑ e : Fin m, k e * (V (g.src e) - V (g.dst e)) ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
              (fun e _ _ => mul_nonneg (hk_nn e) (sq_nonneg _))
    have hℓ_pos : (0 : ℝ) < (ℓ : ℝ) := by exact_mod_cast hℓ
    have hℓ4_r : (ℓ : ℝ) ≤ 4 := by exact_mod_cast hℓ4
    have hR_pos : 0 < ∑ t : Fin ℓ, (k (path t))⁻¹ :=
      Finset.sum_pos (fun t _ => inv_pos.mpr (hk_pos t)) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hℓ⟩⟩)
    have hR_le : ∑ t : Fin ℓ, (k (path t))⁻¹ ≤ (ℓ : ℝ) / K_star := by
      calc ∑ t : Fin ℓ, (k (path t))⁻¹
          ≤ ∑ _t : Fin ℓ, K_star⁻¹ :=
            Finset.sum_le_sum fun t _ => (inv_le_inv₀ (hk_pos t) hKs).mpr (hkKs t)
        _ = (ℓ : ℝ) * K_star⁻¹ := by simp
        _ = (ℓ : ℝ) / K_star := by rw [div_eq_mul_inv]
    have hinv : K_star / (ℓ : ℝ) ≤ dirichletEnergy g k V := by
      have h1 := (inv_le_inv₀ (div_pos hℓ_pos hKs) hR_pos).mpr hR_le
      rw [inv_div] at h1
      exact le_trans h1 (le_trans hcs hpath_le)
    have hGhom_pos : 0 < (32 / 7 : ℝ) * K_star := by positivity
    rw [le_div_iff₀ hGhom_pos]
    have h1 : (7 : ℝ) / 128 * ((32 / 7 : ℝ) * K_star) = K_star / 4 := by ring
    rw [h1]
    exact le_trans (div_le_div_of_nonneg_left hKs.le hℓ_pos hℓ4_r) hinv

/-! ### Theorem 5: Collective `1 / d_s` Noise Averaging & 3-Cycle Exponential Cubing Law -/

/-- Theorem 5: Collective `1 / d_s` Noise Averaging vs. `3×` Local Triangle Attenuation.
(1) Small-angle scalar noise model: averaging `d_s ≥ 1` uncorrelated zero-mean edge perturbations
    of variance `σ²` around a vertex reduces variance to `σ² / d_s`, giving an exact `3 d_s`×
    variance ratio against the given 3-cycle variance `3 σ²` (`24×` at `d_s = 8`, `15×` at `d_s = 5`);
(2) Exponential holonomy cubing law: under Gaussian-like single-edge attenuation `a = exp(-σ² / 2)`
    (`σ ≠ 0`), 3-cycle holonomy attenuates as `a³ = exp(-3 σ² / 2) < a`, shrinking signal `3×`
    faster in the exponent. -/
theorem collective_noise_averaging_and_holonomy_cubing_law :
    -- (1) Exact 1/d_s collective vertex variance & 3 d_s ratio vs 3-cycle variance
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      {d_s : ℕ}, 0 < d_s → ∀ (ξ : Fin d_s → Ω → ℝ) (σsq : ℝ),
      (∀ a b, MeasureTheory.Integrable (fun ω => ξ a ω * ξ b ω) μ) →
      (∀ a, ∫ ω, ξ a ω * ξ a ω ∂μ = σsq) →
      (∀ a b, a ≠ b → ∫ ω, ξ a ω * ξ b ω ∂μ = 0) →
      ∫ ω, (((1 : ℝ) / (d_s : ℝ)) * ∑ j : Fin d_s, ξ j ω) ^ 2 ∂μ = σsq / (d_s : ℝ) ∧
      (0 < σsq → (3 * σsq) / (σsq / (d_s : ℝ)) = 3 * (d_s : ℝ))) ∧
    -- (2) Exponential cubing law: (exp(-σ²/2))³ = exp(-3 σ²/2) < exp(-σ²/2) for σ ≠ 0
    (∀ {σ : ℝ}, σ ≠ 0 →
      Real.exp (-(σ ^ 2) / 2) ^ 3 = Real.exp (-(3 * σ ^ 2) / 2) ∧
      Real.exp (-(3 * σ ^ 2) / 2) < Real.exp (-(σ ^ 2) / 2)) := by
  refine ⟨?_, ?_⟩
  · intro Ω _ μ d_s hd_s ξ σsq hint hdiag hoff
    have hd_pos : (0 : ℝ) < (d_s : ℝ) := by exact_mod_cast hd_s
    have hd_ne : (d_s : ℝ) ≠ 0 := hd_pos.ne'
    have hpt : ∀ ω : Ω,
        (((1 : ℝ) / (d_s : ℝ)) * ∑ j : Fin d_s, ξ j ω) ^ 2 =
          (1 / (d_s : ℝ) ^ 2) * ∑ a : Fin d_s, ∑ b : Fin d_s, ξ a ω * ξ b ω := by
      intro ω; rw [mul_pow, sq (∑ j : Fin d_s, ξ j ω), Finset.sum_mul_sum]; ring
    have hvar : ∫ ω, (((1 : ℝ) / (d_s : ℝ)) * ∑ j : Fin d_s, ξ j ω) ^ 2 ∂μ = σsq / (d_s : ℝ) := by
      simp_rw [hpt]
      rw [MeasureTheory.integral_const_mul]
      have hint_row : ∀ a : Fin d_s,
          MeasureTheory.Integrable (fun ω => ∑ b : Fin d_s, ξ a ω * ξ b ω) μ :=
        fun a => MeasureTheory.integrable_finsetSum Finset.univ (fun b _ => hint a b)
      rw [MeasureTheory.integral_finsetSum Finset.univ (fun a _ => hint_row a)]
      have hrow : ∀ a : Fin d_s, ∫ ω, (∑ b : Fin d_s, ξ a ω * ξ b ω) ∂μ = σsq := by
        intro a
        rw [MeasureTheory.integral_finsetSum Finset.univ (fun b _ => hint a b)]
        rw [Finset.sum_eq_single a]
        · exact hdiag a
        · intro b _ hba; exact hoff a b hba.symm
        · intro ha; exact absurd (Finset.mem_univ a) ha
      simp_rw [hrow]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hd_ne]
    refine ⟨hvar, ?_⟩
    intro hσ
    field_simp [hd_ne, hσ.ne']
  · intro σ hσ
    have hsq : 0 < σ ^ 2 := sq_pos_of_ne_zero hσ
    refine ⟨?_, ?_⟩
    · rw [← Real.exp_nat_mul]
      congr 1; push_cast; ring
    · exact Real.exp_lt_exp.mpr (by linarith)

/-! ### Theorem 6: Interior-Port Leaf Shield & Direct `Foundation` (`6d86e616`) Anchor -/

/-- Theorem 6: Interior-Port Unpinned-Rim Leaf Shield & Direct `Foundation` Anchor.
(1) When measurement electrodes sit strictly inside the full-degree bulk (`pins`), any fully
    detached unpinned rim/seam vertex `w ∉ pins` attached by at most one active wire `e_* = (w, u)`
    has `V(w) = V(u)` at every harmonic minimizer and dissipates identically zero current;
(2) Direct `Foundation` anchor bundling `Bessel.R0_lt_half`, `U(1)` `JointCoherenceAscent`,
    `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, `CliffordMotherPrimitive` (`U(1)` + `SU(2)`),
    and Rung-2 Module 92 (`6d86e616`). -/
theorem interior_port_leaf_shield_and_foundation_anchor_rj21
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
    -- (1) Interior-port unpinned-rim leaf shield (zero harmonic dissipation)
    (∀ (k : Fin m → ℝ) (pins : Finset (Fin n)) (w u : Fin n),
      w ∉ pins → w ≠ u →
      ∀ (e_star : Fin m),
        ((g.src e_star = w ∧ g.dst e_star = u) ∨ (g.src e_star = u ∧ g.dst e_star = w)) →
        (∀ e : Fin m, e ≠ e_star → (g.src e = w ∨ g.dst e = w) → k e = 0) →
        0 < k e_star →
        ∀ (V : Fin n → ℝ),
          (∀ W : Fin n → ℝ, (∀ p ∈ pins, W p = V p) → dirichletEnergy g k V ≤ dirichletEnergy g k W) →
          V w = V u ∧ k e_star * (V w - V u) ^ 2 = 0) ∧
    -- (2) Direct Foundation anchor (6d86e616)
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
  have hleaf : ∀ (k : Fin m → ℝ) (pins : Finset (Fin n)) (w u : Fin n),
      w ∉ pins → w ≠ u →
      ∀ (e_star : Fin m),
        ((g.src e_star = w ∧ g.dst e_star = u) ∨ (g.src e_star = u ∧ g.dst e_star = w)) →
        (∀ e : Fin m, e ≠ e_star → (g.src e = w ∨ g.dst e = w) → k e = 0) →
        0 < k e_star →
        ∀ (V : Fin n → ℝ),
          (∀ W : Fin n → ℝ, (∀ p ∈ pins, W p = V p) → dirichletEnergy g k V ≤ dirichletEnergy g k W) →
          V w = V u ∧ k e_star * (V w - V u) ^ 2 = 0 := by
    intro k pins w u hwnot hwu e_star he_conn hdead hkp V hmin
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
  have hasc := joint_coherence_ascent g η rEff hη.le hrEff.ne' φ_t k_t t hpos hφ hk
  have hkirch := kirchhoff_series_conductance_variational_and_dispersion_law hb hKi hKb
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
  have hcl_u1 := cliffordCLR_U1_eq_spine_clr η r⁻¹ k_star
  have hcl_su2 := (cliffordCLR_SU2_existsUnique_iff hη hr_pos).mpr hr
  have hmax := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart2 := hmax.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hleaf, R0_lt_half hk_star, hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end
