/-
Formal Companion for Experiment NA-1 (`nonabelian_symmetry_composition`):
Blind Discovery of Hidden Non-Abelian Symmetries & Zero-Shot Compositional Generalization
on a Living Gauge-Coupled Oscillator Lattice (`dK/dt ≠ 0`).

Imports live Rung-0 Foundation modules (`CliffordMotherPrimitive`, `JointCoherenceAscent`,
`SettledLattice`, `MultiHopCompositionObstruction`) plus `Mathlib`.
Zero `sorry`, zero `admit`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only,
strict `-DwarningAsError=true`.

8 Public Theorems:
1. `abelian_commutator_collapse_obstruction`
2. `nonabelian_faithful_composition_closure_and_separation`
3. `global_orthogonal_gauge_invariance_of_free_capital`
4. `polar_procrustes_exact_rotor_ascent`
5. `joint_nonabelian_coherence_ascent_law`
6. `clr_corrupted_bond_expulsion_vs_clean_survival`
7. `welch_schur_diversity_and_coset_collapse_barrier`
8. `direct_product_g2_factored_composition_and_q8_obstruction`

HONEST SCOPE (do not round up):
- Exact analytical laws under their stated premises (exact finite group algebra, real matrix
  identities, exact Riemannian/CLR calculus, and strict inequalities).
- Floating-point discretization, inertial heavy-ball convergence from random initializations,
  empirical zero-shot accuracy on sparse/corrupted graphs, and live rule-rewiring rollouts are
  empirical claims tested separately in Experiment NA-1.
-/
import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung0_Substrate.MultiHopCompositionObstruction

set_option linter.unusedVariables.analyzeTactics true

namespace Platonic.NonAbelianSymmetryComposition

open Foundation
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung0.MultiHopCompositionObstruction
open Foundation.Rung0.DicyclicDihedralObstruction
open scoped BigOperators Matrix

noncomputable section

/-! ## Shared Geometric Primitives & Free Coherence Capital Functional -/

/-- Standard Euclidean inner product on `Fin r → ℝ`. -/
def dotVec {r : ℕ} (u v : Fin r → ℝ) : ℝ :=
  ∑ i : Fin r, u i * v i

/-- Squared Euclidean norm on `Fin r → ℝ`. -/
def normSqVec {r : ℕ} (u : Fin r → ℝ) : ℝ :=
  dotVec u u

/-- Frobenius inner product on `r × r` real matrices. -/
def frobInner {r : ℕ} (A B : Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ i : Fin r, ∑ j : Fin r, A i j * B i j

/-- Frobenius norm squared on `r × r` real matrices. -/
def frobNormSq {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  frobInner A A

/-- Real orthogonal matrix predicate: `Rᵀ * R = 1 ∧ R * Rᵀ = 1`. -/
def IsOrth {r : ℕ} (R : Matrix (Fin r) (Fin r) ℝ) : Prop :=
  Rᵀ * R = 1 ∧ R * Rᵀ = 1

/-- Directed labeled transition graph (`E` observed transitions over `N` states and `M` generators). -/
structure GaugeGraph (N M E : ℕ) where
  src : Fin E → Fin N
  gen : Fin E → Fin M
  dst : Fin E → Fin N

/-- Gauge-transported edge alignment `c_e = ⟨v_{dst e}, R_{gen e} v_{src e}⟩`. -/
def edgeAlign {N M E r : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (e : Fin E) : ℝ :=
  dotVec (V (G.dst e)) (R (G.gen e) *ᵥ V (G.src e))

/-- Generator correlation matrix `M_g = ∑_{e : gen e = g} K_e v_{dst e} v_{src e}ᵀ`. -/
def genCorr {N M E r : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin r → ℝ)) (K : Fin E → ℝ) (g : Fin M) : Matrix (Fin r) (Fin r) ℝ :=
  Matrix.of fun i j =>
    ∑ e : Fin E, if G.gen e = g then K e * V (G.dst e) i * V (G.src e) j else 0

/-- Welch / Gram Frobenius spectral diversity penalty `(λ_PR / (2 N)) ∑_{x,y} ⟨v_x, v_y⟩²`. -/
def welchPenalty {N r : ℕ} (lamPR : ℝ) (V : Fin N → (Fin r → ℝ)) : ℝ :=
  (lamPR / (2 * (N : ℝ))) * ∑ x : Fin N, ∑ y : Fin N, (dotVec (V x) (V y)) ^ 2

/-- Smooth Boltzmann coset-distinctness barrier `(λ_sep / (N β)) ∑_{x ≠ y} exp(β (⟨v_x, v_y⟩ - 1))`. -/
def distinctnessBarrier {N r : ℕ} (lamSep beta : ℝ) (V : Fin N → (Fin r → ℝ)) : ℝ :=
  (lamSep / ((N : ℝ) * beta)) *
    ∑ x : Fin N, ∑ y : Fin N, if x = y then 0 else Real.exp (beta * (dotVec (V x) (V y) - 1))

/-- Full Free Coherence Capital of the Living Non-Abelian Gauge Lattice:
`F(V, R, K) = ∑_e K_e c_e - ∑_e clrCost r_clr (K_e) - welchPenalty - distinctnessBarrier`. -/
def freeGaugeCapital {N M E r : ℕ} (G : GaugeGraph N M E)
    (r_clr lamPR lamSep beta : ℝ)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, K e * edgeAlign G V R e)
    - (∑ e : Fin E, clrCost r_clr (K e))
    - welchPenalty lamPR V
    - distinctnessBarrier lamSep beta V

/-- Euclidean gradient of `freeGaugeCapital` with respect to state vector `V x`. -/
def gradV {N M E r : ℕ} (G : GaugeGraph N M E)
    (lamPR lamSep beta : ℝ)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (K : Fin E → ℝ)
    (x : Fin N) (i : Fin r) : ℝ :=
  (∑ e : Fin E,
      ((if G.dst e = x then K e * (R (G.gen e) *ᵥ V (G.src e)) i else 0) +
       (if G.src e = x then K e * ((R (G.gen e))ᵀ *ᵥ V (G.dst e)) i else 0)))
    - (2 * lamPR / (N : ℝ)) * (∑ y : Fin N, dotVec (V x) (V y) * V y i)
    - (2 * lamSep / (N : ℝ)) *
        (∑ y : Fin N, if x = y then 0 else Real.exp (beta * (dotVec (V x) (V y) - 1)) * V y i)

/-- Euclidean gradient of `freeGaugeCapital` with respect to generator rotor `R g`: equals `genCorr`. -/
def gradR {N M E r : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin r → ℝ)) (K : Fin E → ℝ) (g : Fin M) : Matrix (Fin r) (Fin r) ℝ :=
  genCorr G V K g

/-- Left-invariant skew-symmetric Lie-algebra ascent velocity `Ω_g = ½(M_g R_gᵀ - R_g M_gᵀ)`. -/
def rotorOmega {N M E r : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (K : Fin E → ℝ)
    (g : Fin M) : Matrix (Fin r) (Fin r) ℝ :=
  ((1 / 2 : ℝ) • (gradR G V K g * (R g)ᵀ - R g * (gradR G V K g)ᵀ))

/-! ## Private Algebraic & Calculus Helpers -/

private lemma dotVec_comm {r : ℕ} (u v : Fin r → ℝ) : dotVec u v = dotVec v u := by
  unfold dotVec
  exact Finset.sum_congr rfl fun i _ => mul_comm (u i) (v i)

private lemma dotVec_orth {r : ℕ} {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (u v : Fin r → ℝ) : dotVec (Q *ᵥ u) (Q *ᵥ v) = dotVec u v := by
  unfold dotVec
  have hmul : ∀ i j : Fin r, (Qᵀ * Q) i j = if i = j then 1 else 0 := by
    intro i j
    rw [hQ.1]
    simp [Matrix.one_apply]
  calc
    ∑ k : Fin r, (Q *ᵥ u) k * (Q *ᵥ v) k
        = ∑ k : Fin r, (∑ i : Fin r, Q k i * u i) * (∑ j : Fin r, Q k j * v j) := by
            simp [Matrix.mulVec, dotProduct]
    _ = ∑ i : Fin r, ∑ j : Fin r, (∑ k : Fin r, Q k i * Q k j) * (u i * v j) := by
            simp_rw [Finset.sum_mul, Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun k _ => by ring
    _ = ∑ i : Fin r, ∑ j : Fin r, (if i = j then (1 : ℝ) else 0) * (u i * v j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            have hq : ∑ k : Fin r, Q k i * Q k j = (Qᵀ * Q) i j := by
              simp [Matrix.mul_apply, Matrix.transpose_apply]
            rw [hq, hmul i j]
    _ = ∑ i : Fin r, u i * v i := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp

private lemma dotVec_mulVec_transpose {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ)
    (u v : Fin r → ℝ) : dotVec u (A *ᵥ v) = dotVec (Aᵀ *ᵥ u) v := by
  unfold dotVec
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

private lemma frobInner_eq_trace {r : ℕ} (A B : Matrix (Fin r) (Fin r) ℝ) :
    frobInner A B = Matrix.trace (Aᵀ * B) := by
  unfold frobInner
  rw [Matrix.trace]
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

private lemma frobInner_orth_right {r : ℕ} {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (A : Matrix (Fin r) (Fin r) ℝ) : frobNormSq (A * Q) = frobNormSq A := by
  unfold frobNormSq
  rw [frobInner_eq_trace, frobInner_eq_trace]
  have h1 : (A * Q)ᵀ * (A * Q) = Qᵀ * (Aᵀ * A) * Q := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_assoc]
  rw [h1, Matrix.trace_mul_cycle, hQ.2, Matrix.one_mul]

private lemma frobInner_skew_symm_zero {r : ℕ} {W S : Matrix (Fin r) (Fin r) ℝ}
    (hW : Wᵀ = -W) (hS : Sᵀ = S) : frobInner W S = 0 := by
  have h1 : frobInner W S = frobInner Wᵀ Sᵀ := by
    unfold frobInner
    rw [Finset.sum_comm]
    simp [Matrix.transpose_apply]
  rw [hW, hS] at h1
  have h2 : frobInner (-W) S = -frobInner W S := by
    unfold frobInner
    simp [Finset.sum_neg_distrib]
  linarith

private lemma frobInner_grad_mul_skew {r : ℕ} (M R : Matrix (Fin r) (Fin r) ℝ) (_hR : IsOrth R) :
    let Ω := (1 / 2 : ℝ) • (M * Rᵀ - R * Mᵀ)
    frobInner M (Ω * R) = frobNormSq Ω := by
  intro Ω
  have hΩ_skew : Ωᵀ = -Ω := by
    dsimp only [Ω]
    rw [Matrix.transpose_smul, Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul,
        Matrix.transpose_transpose, Matrix.transpose_transpose, ← smul_neg, neg_sub]
  have hS_symm : ((1 / 2 : ℝ) • (M * Rᵀ + R * Mᵀ))ᵀ = (1 / 2 : ℝ) • (M * Rᵀ + R * Mᵀ) := by
    rw [Matrix.transpose_smul, Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_mul,
        Matrix.transpose_transpose, Matrix.transpose_transpose, add_comm]
  have hdecomp : M * Rᵀ = Ω + (1 / 2 : ℝ) • (M * Rᵀ + R * Mᵀ) := by
    ext i j
    simp [Ω]
    ring
  have hstep1 : frobInner M (Ω * R) = frobInner (M * Rᵀ) Ω := by
    rw [frobInner_eq_trace, frobInner_eq_trace]
    have htr : (M * Rᵀ)ᵀ * Ω = R * Mᵀ * Ω := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    rw [htr, ← Matrix.mul_assoc Mᵀ Ω R, Matrix.trace_mul_cycle, Matrix.mul_assoc]
  rw [hstep1, hdecomp]
  have hadd : frobInner (Ω + (1 / 2 : ℝ) • (M * Rᵀ + R * Mᵀ)) Ω =
      frobNormSq Ω + frobInner Ω ((1 / 2 : ℝ) • (M * Rᵀ + R * Mᵀ)) := by
    unfold frobNormSq frobInner
    simp_rw [Matrix.add_apply, add_mul, Finset.sum_add_distrib]
    congr 1
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _
  rw [hadd, frobInner_skew_symm_zero hΩ_skew hS_symm, add_zero]

/-- Explicit 90°-x rotation matrix in `SO(3)`. -/
def rotX90 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![1, 0, 0; 0, 0, -1; 0, 1, 0]

/-- Explicit 90°-y rotation matrix in `SO(3)`. -/
def rotY90 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 0, 1; 0, 1, 0; -1, 0, 0]

/-! ## Theorem 1: Abelian Commutator Collapse Obstruction -/

/-- **Theorem 1 — Abelian Commutator Collapse Obstruction (`S_3` & `S_4` Witnesses):**
Any homomorphism `ρ : G →* A` from a group `G` into ANY commutative group `A` (such as a flat
phase torus `U(1)^m` or Cartan torus `SO(2)^m` of arbitrary dimension) collapses every commutator
`g * h * g⁻¹ * h⁻¹ ↦ 1`, forces `ρ (g * h) = ρ (h * g)`, and merges `ρ (g * h * x) = ρ (h * g * x)`
for every state `x`. Concretely, on both `S_3 = Equiv.Perm (Fin 3)` and `S_4 = Equiv.Perm (Fin 4)`,
explicit non-commuting pairs `σ₁ * σ₂ ≠ σ₂ * σ₁` exist yet are collapsed identically by every
commutative homomorphism `ρ`. -/
theorem abelian_commutator_collapse_obstruction :
    (∀ {G A : Type*} [Group G] [CommGroup A] (ρ : G →* A) (g h x : G),
      ρ (g * h * g⁻¹ * h⁻¹) = 1 ∧ ρ (g * h) = ρ (h * g) ∧ ρ (g * h * x) = ρ (h * g * x)) ∧
    (∃ σ₁ σ₂ : Equiv.Perm (Fin 3),
      σ₁ * σ₂ ≠ σ₂ * σ₁ ∧
      ∀ {A : Type*} [CommGroup A] (ρ : Equiv.Perm (Fin 3) →* A), ρ (σ₁ * σ₂) = ρ (σ₂ * σ₁)) ∧
    (∃ τ₁ τ₂ : Equiv.Perm (Fin 4),
      τ₁ * τ₂ ≠ τ₂ * τ₁ ∧
      ∀ {A : Type*} [CommGroup A] (ρ : Equiv.Perm (Fin 4) →* A), ρ (τ₁ * τ₂) = ρ (τ₂ * τ₁)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro G A _ _ ρ g h x
    have hcomm : ρ (g * h) = ρ (h * g) := by
      rw [map_mul, map_mul, mul_comm]
    refine ⟨?_, hcomm, ?_⟩
    · rw [map_mul, map_mul, map_mul, map_inv, map_inv]
      rw [mul_comm (ρ g) (ρ h), mul_assoc (ρ h) (ρ g) (ρ g)⁻¹, mul_inv_cancel, mul_one, mul_inv_cancel]
    · rw [map_mul, hcomm, ← map_mul]
  · refine ⟨Equiv.swap (0 : Fin 3) 1, Equiv.swap (1 : Fin 3) 2, ?_, fun ρ => by rw [map_mul, map_mul, mul_comm]⟩
    intro heq
    have h0 := congrArg (fun p : Equiv.Perm (Fin 3) => p 0) heq
    revert h0; decide
  · refine ⟨Equiv.swap (0 : Fin 4) 1, Equiv.swap (1 : Fin 4) 2, ?_, fun ρ => by rw [map_mul, map_mul, mul_comm]⟩
    intro heq
    have h0 := congrArg (fun p : Equiv.Perm (Fin 4) => p 0) heq
    revert h0; decide

/-! ## Theorem 2: Non-Abelian Faithful Multi-Hop Composition Closure & SO(3) Witness -/

/-- **Theorem 2 — Non-Abelian Faithful Composition Closure & Concrete `SO(3)` Separation:**
(a) For any orthogonal matrix representation `ρ : G →* Matrix (Fin r) (Fin r) ℝ` and any state
orbit `v x := ρ x *ᵥ v₀`, arbitrary-depth sequential parallel transport along any word `w : List G`
satisfies `w.foldr (fun g acc => ρ g *ᵥ acc) (v x) = v (w.prod * x)` identically (riding
`Foundation.Rung0.MultiHopCompositionObstruction.hom_foldr_leftMul`), preserving strict separation
whenever the orbit is injective (`Function.Injective v`).
(b) Concretely, the 90° cube rotations `rotX90, rotY90` satisfy `IsOrth`, `det = 1`,
`rotX90 * rotY90 ≠ rotY90 * rotX90`, and strictly separate order on `v₀ = ![1, 2, 3]`, breaking the
Abelian collapse obstruction of Theorem 1. -/
theorem nonabelian_faithful_composition_closure_and_separation :
    (∀ {G : Type*} [Group G] {r : ℕ} (ρ : G →* Matrix (Fin r) (Fin r) ℝ) (v₀ : Fin r → ℝ)
      (w : List G) (x : G),
      w.foldr (fun g acc => ρ g *ᵥ acc) (ρ x *ᵥ v₀) = ρ (w.prod * x) *ᵥ v₀) ∧
    (∀ {G : Type*} [Group G] {r : ℕ} (ρ : G →* Matrix (Fin r) (Fin r) ℝ) (v₀ : Fin r → ℝ),
      Function.Injective (fun x : G => ρ x *ᵥ v₀) →
      ∀ (g h x : G), g * h * x ≠ h * g * x →
        ρ g *ᵥ (ρ h *ᵥ (ρ x *ᵥ v₀)) ≠ ρ h *ᵥ (ρ g *ᵥ (ρ x *ᵥ v₀))) ∧
    (IsOrth rotX90 ∧ IsOrth rotY90 ∧
      Matrix.det rotX90 = 1 ∧ Matrix.det rotY90 = 1 ∧
      rotX90 * rotY90 ≠ rotY90 * rotX90 ∧
      (rotX90 * rotY90) *ᵥ (![1, 2, 3] : Fin 3 → ℝ) ≠ (rotY90 * rotX90) *ᵥ ![1, 2, 3]) := by
  refine ⟨?_, ?_, ?_⟩
  · intro G _ r ρ v₀ w x
    have haux : ∀ (u : List G) (z : Fin r → ℝ),
        u.foldr (fun g acc => ρ g *ᵥ acc) z = (u.foldr (fun g acc => ρ g * acc) 1) *ᵥ z := by
      intro u
      induction u with
      | nil => intro z; simp
      | cons g rest ih =>
        intro z
        simp only [List.foldr_cons, ih, Matrix.mulVec_mulVec]
    rw [haux, hom_foldr_leftMul, Matrix.mulVec_mulVec, ← map_mul]
  · intro G _ r ρ v₀ hinj g h x hne heq
    have h1 : ρ g *ᵥ (ρ h *ᵥ (ρ x *ᵥ v₀)) = ρ (g * h * x) *ᵥ v₀ := by
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← map_mul, ← map_mul, mul_assoc]
    have h2 : ρ h *ᵥ (ρ g *ᵥ (ρ x *ᵥ v₀)) = ρ (h * g * x) *ᵥ v₀ := by
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← map_mul, ← map_mul, mul_assoc]
    rw [h1, h2] at heq
    exact hne (hinj heq)
  · have hOx : IsOrth rotX90 := by
      constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
        simp [rotX90, Matrix.mul_apply, Fin.sum_univ_three]
    have hOy : IsOrth rotY90 := by
      constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
        simp [rotY90, Matrix.mul_apply, Fin.sum_univ_three]
    have hdx : Matrix.det rotX90 = 1 := by
      simp [rotX90, Matrix.det_fin_three]
    have hdy : Matrix.det rotY90 = 1 := by
      simp [rotY90, Matrix.det_fin_three]
    have hvec : (rotX90 * rotY90) *ᵥ (![1, 2, 3] : Fin 3 → ℝ) ≠ (rotY90 * rotX90) *ᵥ ![1, 2, 3] := by
      intro h
      have h0 := congrFun h 0
      simp [rotX90, rotY90, Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_three] at h0
    have hmat : rotX90 * rotY90 ≠ rotY90 * rotX90 := by
      intro h
      exact hvec (by rw [h])
    exact ⟨hOx, hOy, hdx, hdy, hmat, hvec⟩

/-! ## Theorem 3: Global Orthogonal Gauge Invariance of Free Coherence Capital -/

/-- **Theorem 3 — Global `O(r)` Gauge Invariance of the Living Free Coherence Capital:**
For ANY global orthogonal rotation `Q ∈ O(r)` (`IsOrth Q`), transforming all state vectors
`v_x ↦ Q *ᵥ v_x` and conjugating all generator rotors `R_g ↦ Q * R_g * Qᵀ` leaves EVERY pairwise
inner product, EVERY gauge-transported edge alignment `c_e`, the Welch diversity penalty, the
Boltzmann distinctness barrier, and the entire `freeGaugeCapital` identically invariant. -/
theorem global_orthogonal_gauge_invariance_of_free_capital
    {N M E r : ℕ} (G : GaugeGraph N M E) (r_clr lamPR lamSep beta : ℝ)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (K : Fin E → ℝ)
    {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q) :
    let V' : Fin N → (Fin r → ℝ) := fun x => Q *ᵥ V x
    let R' : Fin M → Matrix (Fin r) (Fin r) ℝ := fun g => Q * R g * Qᵀ
    (∀ x y : Fin N, dotVec (V' x) (V' y) = dotVec (V x) (V y)) ∧
    (∀ e : Fin E, edgeAlign G V' R' e = edgeAlign G V R e) ∧
    freeGaugeCapital G r_clr lamPR lamSep beta V' R' K =
      freeGaugeCapital G r_clr lamPR lamSep beta V R K := by
  intro V' R'
  have hdot : ∀ x y : Fin N, dotVec (V' x) (V' y) = dotVec (V x) (V y) :=
    fun x y => dotVec_orth hQ (V x) (V y)
  have halign : ∀ e : Fin E, edgeAlign G V' R' e = edgeAlign G V R e := by
    intro e
    unfold edgeAlign
    have hact : R' (G.gen e) *ᵥ V' (G.src e) = Q *ᵥ (R (G.gen e) *ᵥ V (G.src e)) := by
      dsimp only [R', V']
      rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, hQ.1, Matrix.mul_one,
          ← Matrix.mulVec_mulVec]
    rw [hact]
    exact dotVec_orth hQ (V (G.dst e)) (R (G.gen e) *ᵥ V (G.src e))
  refine ⟨hdot, halign, ?_⟩
  unfold freeGaugeCapital welchPenalty distinctnessBarrier
  simp_rw [halign, hdot]

/-! ## Theorem 4: Exact Polar Procrustes Rotor Optimality on O(r) -/

/-- **Theorem 4 — Exact MotherPrimitive Trace Identity & Polar Procrustes Optimality on `O(r)`:**
(a) The coupling-weighted MotherPrimitive alignment of generator `g` equals the matrix Frobenius
inner product `Matrix.trace (Rᵀ * genCorr G V K g)`.
(b) For ANY orthogonal matrix `P ∈ O(r)` and ANY positive semidefinite Gram factor `S = Aᵀ * A`
yielding polar factorization `M = P * (Aᵀ * A)`, every competing orthogonal rotor `R ∈ O(r)`
satisfies `Matrix.trace (Rᵀ * M) ≤ Matrix.trace (Pᵀ * M) = Matrix.trace (Aᵀ * A)`. Thus exact polar
updating of `R_g` globally maximizes generator Free Coherence Capital over `O(r)`. -/
theorem polar_procrustes_exact_rotor_ascent :
    (∀ {N M E r : ℕ} (G : GaugeGraph N M E) (V : Fin N → (Fin r → ℝ)) (K : Fin E → ℝ)
      (g : Fin M) (R : Matrix (Fin r) (Fin r) ℝ),
      (∑ e : Fin E, if G.gen e = g then K e * dotVec (V (G.dst e)) (R *ᵥ V (G.src e)) else 0) =
        Matrix.trace (Rᵀ * genCorr G V K g)) ∧
    (∀ {r : ℕ} (P R A : Matrix (Fin r) (Fin r) ℝ),
      IsOrth P → IsOrth R →
      Matrix.trace (Rᵀ * (P * (Aᵀ * A))) ≤ Matrix.trace (Pᵀ * (P * (Aᵀ * A))) ∧
      Matrix.trace (Pᵀ * (P * (Aᵀ * A))) = Matrix.trace (Aᵀ * A)) := by
  constructor
  · intro N M E r G V K g R
    rw [Matrix.trace]
    simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, genCorr, Matrix.of_apply,
      dotVec, Matrix.mulVec, dotProduct]
    -- Expand LHS and match sums over (e, i, j)
    have hL :
        (∑ e : Fin E,
          if G.gen e = g then
            K e * ∑ i : Fin r, V (G.dst e) i * ∑ j : Fin r, R i j * V (G.src e) j
          else 0) =
        ∑ j : Fin r, ∑ i : Fin r,
          R i j * ∑ e : Fin E, if G.gen e = g then K e * V (G.dst e) i * V (G.src e) j else 0 := by
      have h1 : ∀ e : Fin E,
          (if G.gen e = g then
              K e * ∑ i : Fin r, V (G.dst e) i * ∑ j : Fin r, R i j * V (G.src e) j
            else 0) =
          ∑ j : Fin r, ∑ i : Fin r,
            R i j * (if G.gen e = g then K e * V (G.dst e) i * V (G.src e) j else 0) := by
        intro e
        split_ifs with hge
        · rw [Finset.sum_comm]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
        · simp
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
    exact hL
  · intro r P R A hP hR
    have hPP : Matrix.trace (Pᵀ * (P * (Aᵀ * A))) = Matrix.trace (Aᵀ * A) := by
      rw [← Matrix.mul_assoc, hP.1, Matrix.one_mul]
    refine ⟨?_, hPP⟩
    rw [hPP]
    set Q : Matrix (Fin r) (Fin r) ℝ := Pᵀ * R
    have hQ : IsOrth Q := by
      constructor
      · dsimp only [Q]
        rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc,
            ← Matrix.mul_assoc P Pᵀ, hP.2, Matrix.one_mul, hR.1]
      · dsimp only [Q]
        rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc,
            ← Matrix.mul_assoc R Rᵀ, hR.2, Matrix.one_mul, hP.1]
    have hnonneg : 0 ≤ frobNormSq (A * Q - A) := by
      unfold frobNormSq frobInner
      exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg _
    have hexp : frobNormSq (A * Q - A) =
        frobNormSq (A * Q) + frobNormSq A - 2 * frobInner (A * Q) A := by
      unfold frobNormSq frobInner
      have hterm : ∀ i j : Fin r,
          ((A * Q - A) i j) * ((A * Q - A) i j) =
            (A * Q) i j * (A * Q) i j + A i j * A i j - 2 * ((A * Q) i j * A i j) := by
        intro i j; simp [Matrix.sub_apply]; ring
      simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hexp, frobInner_orth_right hQ A] at hnonneg
    have htr1 : frobInner (A * Q) A = Matrix.trace (Rᵀ * (P * (Aᵀ * A))) := by
      rw [frobInner_eq_trace]
      have h1 : (A * Q)ᵀ * A = Rᵀ * P * (Aᵀ * A) := by
        dsimp only [Q]
        rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
            Matrix.mul_assoc, Matrix.mul_assoc]
      rw [h1, Matrix.mul_assoc]
    have htr2 : frobNormSq A = Matrix.trace (Aᵀ * A) := frobInner_eq_trace A A
    linarith

/-! ## Theorem 5: Exact Joint Non-Abelian Coherence Ascent Law (`dF/dt ≥ 0`) -/

/-- **Theorem 5 — Exact Joint Non-Abelian Coherence Ascent Law (Living States, Rotors, & `CliffordCLR`):**
Along any smooth trajectory where:
1. every unit-sphere state oscillator `V x` obeys tangential Riemannian ascent
   `V̇_x = gradV_x - ⟨gradV_x, V_x⟩ V_x` on `S^{r-1}` (`⟨V_x, V_x⟩ = 1`),
2. every orthogonal generator rotor `R g` obeys left-invariant Lie-algebra ascent
   `Ṙ_g = Ω_g * R_g` with `Ω_g = rotorOmega` (`IsOrth (R g)`), and
3. every positive living bond `K e > 0` obeys exact `Foundation` `CliffordCLR` (`clrDrift η r_clr c_e (K e)`),
the total `freeGaugeCapital` obeys the EXACT instantaneous ascent identity:
  `dF/dt = ∑_x ‖V̇_x‖² + ∑_g ‖Ω_g‖_F² + ∑_e η R₀(K_e) (c_e - clrCostSlope r_clr (K_e))² ≥ 0`.
No frozen-`c`, frozen-`K`, or timescale-separation assumption is used. -/
theorem joint_nonabelian_coherence_ascent_law
    {N M E r : ℕ} (G : GaugeGraph N M E)
    (η r_clr lamPR lamSep beta : ℝ) (hη : 0 ≤ η) (hr : r_clr ≠ 0)
    (hN : (N : ℝ) ≠ 0) (hbeta : beta ≠ 0)
    (V : ℝ → Fin N → (Fin r → ℝ))
    (R : ℝ → Fin M → Matrix (Fin r) (Fin r) ℝ)
    (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hUnit : ∀ x : Fin N, dotVec (V t x) (V t x) = 1)
    (hOrth : ∀ g : Fin M, IsOrth (R t g))
    (hKpos : ∀ e : Fin E, 0 < K t e)
    (hV : ∀ x i, HasDerivAt (fun s => V s x i)
      (gradV G lamPR lamSep beta (V t) (R t) (K t) x i -
        dotVec (gradV G lamPR lamSep beta (V t) (R t) (K t) x) (V t x) * V t x i) t)
    (hR : ∀ g i j, HasDerivAt (fun s => R s g i j)
      ((rotorOmega G (V t) (R t) (K t) g * R t g) i j) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η r_clr (edgeAlign G (V t) (R t) e) (K t e)) t) :
    let dV : Fin N → (Fin r → ℝ) := fun x i =>
      gradV G lamPR lamSep beta (V t) (R t) (K t) x i -
        dotVec (gradV G lamPR lamSep beta (V t) (R t) (K t) x) (V t x) * V t x i
    let Ω : Fin M → Matrix (Fin r) (Fin r) ℝ := fun g =>
      rotorOmega G (V t) (R t) (K t) g
    let rate : ℝ :=
      (∑ x : Fin N, normSqVec (dV x)) +
      (∑ g : Fin M, frobNormSq (Ω g)) +
      (∑ e : Fin E, clrMobility η (K t e) *
        (edgeAlign G (V t) (R t) e - clrCostSlope r_clr (K t e)) ^ 2)
    HasDerivAt (fun s => freeGaugeCapital G r_clr lamPR lamSep beta (V s) (R s) (K s)) rate t ∧
    0 ≤ rate := by
  intro dV Ω rate
  set dR : Fin M → Matrix (Fin r) (Fin r) ℝ := fun g => Ω g * R t g
  set dK : Fin E → ℝ := fun e => clrDrift η r_clr (edgeAlign G (V t) (R t) e) (K t e)
  -- Helper: derivative of dotVec (V s x) (V s y)
  have hdot_deriv : ∀ x y : Fin N,
      HasDerivAt (fun s => dotVec (V s x) (V s y))
        (dotVec (dV x) (V t y) + dotVec (V t x) (dV y)) t := by
    intro x y
    unfold dotVec
    have hterm : ∀ i : Fin r,
        HasDerivAt (fun s => V s x i * V s y i) (dV x i * V t y i + V t x i * dV y i) t :=
      fun i => (hV x i).mul (hV y i)
    convert HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hterm i) using 1
    rw [Finset.sum_add_distrib]
  -- 1. Derivative of edge alignment c_e(s) = ∑_i V_y_i (∑_j R_g_ij V_x_j)
  have halign_deriv : ∀ e : Fin E,
      HasDerivAt (fun s => edgeAlign G (V s) (R s) e)
        (dotVec (dV (G.dst e)) (R t (G.gen e) *ᵥ V t (G.src e)) +
         dotVec ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) (dV (G.src e)) +
         frobInner (Matrix.of fun i j => V t (G.dst e) i * V t (G.src e) j) (dR (G.gen e))) t := by
    intro e
    unfold edgeAlign dotVec
    have hterm : ∀ i : Fin r,
        HasDerivAt (fun s => V s (G.dst e) i * (R s (G.gen e) *ᵥ V s (G.src e)) i)
          (dV (G.dst e) i * (R t (G.gen e) *ᵥ V t (G.src e)) i +
           V t (G.dst e) i * (∑ j : Fin r, (dR (G.gen e) i j * V t (G.src e) j +
             R t (G.gen e) i j * dV (G.src e) j))) t := by
      intro i
      have hmv : HasDerivAt (fun s => (R s (G.gen e) *ᵥ V s (G.src e)) i)
          (∑ j : Fin r, (dR (G.gen e) i j * V t (G.src e) j +
            R t (G.gen e) i j * dV (G.src e) j)) t := by
        simp only [Matrix.mulVec, dotProduct]
        exact HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hR (G.gen e) i j).mul (hV (G.src e) j)
      exact (hV (G.dst e) i).mul hmv
    convert HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hterm i) using 1
    have hRhs :
        (∑ i : Fin r, (dV (G.dst e) i * (R t (G.gen e) *ᵥ V t (G.src e)) i +
          V t (G.dst e) i * ∑ j : Fin r, (dR (G.gen e) i j * V t (G.src e) j +
            R t (G.gen e) i j * dV (G.src e) j))) =
        (∑ i : Fin r, dV (G.dst e) i * (R t (G.gen e) *ᵥ V t (G.src e)) i) +
        (∑ i : Fin r, ∑ j : Fin r, V t (G.dst e) i * (dR (G.gen e) i j * V t (G.src e) j)) +
        (∑ i : Fin r, ∑ j : Fin r, V t (G.dst e) i * (R t (G.gen e) i j * dV (G.src e) j)) := by
      simp_rw [Finset.sum_add_distrib, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
      ring
    have hswap :
        (∑ i : Fin r, ∑ j : Fin r, V t (G.dst e) i * (R t (G.gen e) i j * dV (G.src e) j)) =
        ∑ j : Fin r, (∑ i : Fin r, R t (G.gen e) i j * V t (G.dst e) i) * dV (G.src e) j := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => by ring
    have hswap2 :
        (∑ i : Fin r, ∑ j : Fin r, V t (G.dst e) i * (dR (G.gen e) i j * V t (G.src e) j)) =
        ∑ i : Fin r, ∑ j : Fin r, V t (G.dst e) i * V t (G.src e) j * dR (G.gen e) i j := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [hRhs, hswap, hswap2]
    unfold frobInner
    simp only [Matrix.of_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    ring
  -- 2. Derivative of alignment term A(s) = ∑_e K_e(s) * c_e(s)
  have hA : HasDerivAt (fun s => ∑ e : Fin E, K s e * edgeAlign G (V s) (R s) e)
      ((∑ e : Fin E, dK e * edgeAlign G (V t) (R t) e) +
       (∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
         ((if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) +
          (if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0)))) +
       (∑ g : Fin M, frobInner (gradR G (V t) (K t) g) (dR g))) t := by
    have he : ∀ e : Fin E,
        HasDerivAt (fun s => K s e * edgeAlign G (V s) (R s) e)
          (dK e * edgeAlign G (V t) (R t) e +
           K t e * (dotVec (dV (G.dst e)) (R t (G.gen e) *ᵥ V t (G.src e)) +
             dotVec ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) (dV (G.src e)) +
             frobInner (Matrix.of fun i j => V t (G.dst e) i * V t (G.src e) j) (dR (G.gen e)))) t :=
      fun e => (hK e).mul (halign_deriv e)
    convert HasDerivAt.fun_sum (u := Finset.univ) (fun e _ => he e) using 1
    have hdst :
        (∑ e : Fin E, K t e * dotVec (dV (G.dst e)) (R t (G.gen e) *ᵥ V t (G.src e))) =
        ∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) := by
      unfold dotVec
      calc
        ∑ e : Fin E, K t e * ∑ i : Fin r, dV (G.dst e) i * (R t (G.gen e) *ᵥ V t (G.src e)) i
            = ∑ e : Fin E, ∑ x : Fin N,
                if G.dst e = x then
                  ∑ i : Fin r, dV x i * (K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i)
                else 0 := by
              refine Finset.sum_congr rfl fun e _ => ?_
              rw [Finset.sum_ite_eq Finset.univ (G.dst e)]
              simp [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = ∑ x : Fin N, ∑ i : Fin r, dV x i *
              ∑ e : Fin E, if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0 := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun x _ => ?_
              have hpull : ∀ e : Fin E,
                  (if G.dst e = x then
                      ∑ i : Fin r, dV x i * (K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i)
                    else 0) =
                  ∑ i : Fin r, dV x i *
                    (if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) := by
                intro e; split_ifs <;> simp
              simp_rw [hpull]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    have hsrc :
        (∑ e : Fin E, K t e * dotVec ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) (dV (G.src e))) =
        ∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0) := by
      unfold dotVec
      calc
        ∑ e : Fin E, K t e * ∑ i : Fin r, ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i * dV (G.src e) i
            = ∑ e : Fin E, ∑ x : Fin N,
                if G.src e = x then
                  ∑ i : Fin r, dV x i * (K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i)
                else 0 := by
              refine Finset.sum_congr rfl fun e _ => ?_
              rw [Finset.sum_ite_eq Finset.univ (G.src e)]
              simp [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = ∑ x : Fin N, ∑ i : Fin r, dV x i *
              ∑ e : Fin E, if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0 := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun x _ => ?_
              have hpull : ∀ e : Fin E,
                  (if G.src e = x then
                      ∑ i : Fin r, dV x i * (K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i)
                    else 0) =
                  ∑ i : Fin r, dV x i *
                    (if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0) := by
                intro e; split_ifs <;> simp
              simp_rw [hpull]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    have hgen :
        (∑ e : Fin E, K t e * frobInner (Matrix.of fun i j => V t (G.dst e) i * V t (G.src e) j)
          (dR (G.gen e))) =
        ∑ g : Fin M, frobInner (gradR G (V t) (K t) g) (dR g) := by
      unfold frobInner gradR genCorr
      calc
        ∑ e : Fin E, K t e * ∑ i : Fin r, ∑ j : Fin r,
            V t (G.dst e) i * V t (G.src e) j * dR (G.gen e) i j
            = ∑ e : Fin E, ∑ g : Fin M,
                if G.gen e = g then
                  ∑ i : Fin r, ∑ j : Fin r,
                    (K t e * V t (G.dst e) i * V t (G.src e) j) * dR g i j
                else 0 := by
              refine Finset.sum_congr rfl fun e _ => ?_
              rw [Finset.sum_ite_eq Finset.univ (G.gen e)]
              simp [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ g : Fin M, ∑ i : Fin r, ∑ j : Fin r,
              (∑ e : Fin E, if G.gen e = g then K t e * V t (G.dst e) i * V t (G.src e) j else 0) *
                dR g i j := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun g _ => ?_
              have hpull : ∀ e : Fin E,
                  (if G.gen e = g then
                      ∑ i : Fin r, ∑ j : Fin r,
                        (K t e * V t (G.dst e) i * V t (G.src e) j) * dR g i j
                    else 0) =
                  ∑ i : Fin r, ∑ j : Fin r,
                    (if G.gen e = g then K t e * V t (G.dst e) i * V t (G.src e) j else 0) *
                      dR g i j := by
                intro e; split_ifs <;> simp
              simp_rw [hpull]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
    have hsplit :
        (∑ e : Fin E, (dK e * edgeAlign G (V t) (R t) e +
          K t e * (dotVec (dV (G.dst e)) (R t (G.gen e) *ᵥ V t (G.src e)) +
            dotVec ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) (dV (G.src e)) +
            frobInner (Matrix.of fun i j => V t (G.dst e) i * V t (G.src e) j) (dR (G.gen e))))) =
        (∑ e : Fin E, dK e * edgeAlign G (V t) (R t) e) +
        (∑ e : Fin E, K t e * dotVec (dV (G.dst e)) (R t (G.gen e) *ᵥ V t (G.src e))) +
        (∑ e : Fin E, K t e * dotVec ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) (dV (G.src e))) +
        (∑ e : Fin E, K t e * frobInner (Matrix.of fun i j => V t (G.dst e) i * V t (G.src e) j)
          (dR (G.gen e))) := by
      simp_rw [mul_add, Finset.sum_add_distrib]
      ring
    have hcomb :
        (∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0)) +
        (∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0)) =
        ∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          ((if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) +
           (if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0))) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      unfold dotVec
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only
      rw [Finset.sum_add_distrib, mul_add]
    rw [hsplit, hdst, hsrc, hgen]
    linarith [hcomb]
  -- 3. Derivative of CLR upkeep M(s) = ∑_e clrCost r_clr (K s e)
  have hM : HasDerivAt (fun s => ∑ e : Fin E, clrCost r_clr (K s e))
      (∑ e : Fin E, clrCostSlope r_clr (K t e) * dK e) t := by
    have he : ∀ e : Fin E,
        HasDerivAt (fun s => clrCost r_clr (K s e)) (clrCostSlope r_clr (K t e) * dK e) t := by
      intro e
      simpa [Function.comp_def] using (clrCost_hasDerivAt r_clr (K t e) (hKpos e)).comp t (hK e)
    exact HasDerivAt.fun_sum (u := Finset.univ) fun e _ => he e
  -- 4. Derivative of Welch spectral diversity penalty
  have hW : HasDerivAt (fun s => welchPenalty lamPR (V s))
      (∑ x : Fin N, dotVec (dV x)
        (fun i => (2 * lamPR / (N : ℝ)) * ∑ y : Fin N, dotVec (V t x) (V t y) * V t y i)) t := by
    unfold welchPenalty
    have hpair : ∀ x y : Fin N,
        HasDerivAt (fun s => (dotVec (V s x) (V s y)) ^ 2)
          (2 * dotVec (V t x) (V t y) * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y))) t := by
      intro x y
      have hmul := (hdot_deriv x y).mul (hdot_deriv x y)
      convert hmul using 1
      · funext s; simp [sq]
      · ring
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun x _ =>
      HasDerivAt.fun_sum (u := Finset.univ) fun y _ => hpair x y
    convert hsum.const_mul (lamPR / (2 * (N : ℝ))) using 1
    -- Symmetrize the (x, y) double sum
    have hsym :
        (∑ x : Fin N, ∑ y : Fin N, 2 * dotVec (V t x) (V t y) * dotVec (V t x) (dV y)) =
        ∑ x : Fin N, ∑ y : Fin N, 2 * dotVec (V t x) (V t y) * dotVec (dV x) (V t y) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
      rw [dotVec_comm (V t y) (V t x), dotVec_comm (V t y) (dV x)]
    have h1 :
        (∑ x : Fin N, ∑ y : Fin N,
          2 * dotVec (V t x) (V t y) * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y))) =
        2 * ∑ x : Fin N, ∑ y : Fin N, 2 * dotVec (V t x) (V t y) * dotVec (dV x) (V t y) := by
      simp_rw [mul_add, Finset.sum_add_distrib]
      rw [hsym]; ring
    rw [h1]
    have h2 :
        (lamPR / (2 * (N : ℝ))) *
          (2 * ∑ x : Fin N, ∑ y : Fin N, 2 * dotVec (V t x) (V t y) * dotVec (dV x) (V t y)) =
        ∑ x : Fin N, dotVec (dV x)
          (fun i => (2 * lamPR / (N : ℝ)) * ∑ y : Fin N, dotVec (V t x) (V t y) * V t y i) := by
      have hc : lamPR / (2 * (N : ℝ)) * 2 * 2 = 2 * lamPR / (N : ℝ) := by
        field_simp [hN]
      calc
        _ = (2 * lamPR / (N : ℝ)) *
              ∑ x : Fin N, ∑ y : Fin N, dotVec (V t x) (V t y) * dotVec (dV x) (V t y) := by
            have hpull :
                (∑ x : Fin N, ∑ y : Fin N, 2 * dotVec (V t x) (V t y) * dotVec (dV x) (V t y)) =
                2 * ∑ x : Fin N, ∑ y : Fin N, dotVec (V t x) (V t y) * dotVec (dV x) (V t y) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun x _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun y _ => by ring
            rw [hpull, ← mul_assoc, ← mul_assoc, hc]
        _ = ∑ x : Fin N, dotVec (dV x)
              (fun i => (2 * lamPR / (N : ℝ)) * ∑ y : Fin N, dotVec (V t x) (V t y) * V t y i) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => ?_
            unfold dotVec
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            refine Finset.sum_congr rfl fun y _ => by ring
    exact h2.symm
  -- 5. Derivative of Boltzmann distinctness barrier
  have hB : HasDerivAt (fun s => distinctnessBarrier lamSep beta (V s))
      (∑ x : Fin N, dotVec (dV x)
        (fun i => (2 * lamSep / (N : ℝ)) *
          ∑ y : Fin N, if x = y then 0 else Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i)) t := by
    unfold distinctnessBarrier
    have hpair : ∀ x y : Fin N,
        HasDerivAt
          (fun s => if x = y then (0 : ℝ) else Real.exp (beta * (dotVec (V s x) (V s y) - 1)))
          (if x = y then 0 else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) *
              (beta * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y)))) t := by
      intro x y
      by_cases hxy : x = y
      · simp [hxy, hasDerivAt_const]
      · simp only [hxy, ↓reduceIte]
        have hlin : HasDerivAt (fun s => beta * (dotVec (V s x) (V s y) - 1))
            (beta * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y))) t := by
          simpa using ((hdot_deriv x y).sub_const 1).const_mul beta
        exact (Real.hasDerivAt_exp _).comp t hlin
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun x _ =>
      HasDerivAt.fun_sum (u := Finset.univ) fun y _ => hpair x y
    convert hsum.const_mul (lamSep / ((N : ℝ) * beta)) using 1
    have hsym :
        (∑ x : Fin N, ∑ y : Fin N,
          if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (V t x) (dV y))) =
        ∑ x : Fin N, ∑ y : Fin N,
          if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (dV x) (V t y)) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
      by_cases hxy : x = y
      · simp [hxy]
      · have hyx : y ≠ x := Ne.symm hxy
        simp only [hxy, hyx, ↓reduceIte]
        rw [dotVec_comm (V t y) (V t x), dotVec_comm (V t y) (dV x)]
    have h1 :
        (∑ x : Fin N, ∑ y : Fin N,
          if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) *
              (beta * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y)))) =
        (2 * beta) * ∑ x : Fin N, ∑ y : Fin N,
          if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y) := by
      have hterm : ∀ x y : Fin N,
          (if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) *
              (beta * (dotVec (dV x) (V t y) + dotVec (V t x) (dV y)))) =
          (if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (dV x) (V t y))) +
          (if x = y then (0 : ℝ) else
            Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (V t x) (dV y))) := by
        intro x y; split_ifs <;> ring
      simp_rw [hterm, Finset.sum_add_distrib]
      rw [hsym]
      rw [Finset.mul_sum]
      have h2 :
          (∑ x : Fin N, ∑ y : Fin N,
            if x = y then (0 : ℝ) else
              Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (dV x) (V t y))) +
          (∑ x : Fin N, ∑ y : Fin N,
            if x = y then (0 : ℝ) else
              Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * (beta * dotVec (dV x) (V t y))) =
          ∑ x : Fin N, (2 * beta) * ∑ y : Fin N,
            if x = y then (0 : ℝ) else
              Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [← Finset.sum_add_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun y _ => by split_ifs <;> ring
      exact h2
    rw [h1]
    have hc : lamSep / ((N : ℝ) * beta) * (2 * beta) = 2 * lamSep / (N : ℝ) := by
      field_simp [hN, hbeta]
    have h2 :
        lamSep / ((N : ℝ) * beta) * ((2 * beta) *
            ∑ x : Fin N, ∑ y : Fin N,
              if x = y then (0 : ℝ) else
                Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y)) =
        ∑ x : Fin N, dotVec (dV x)
          (fun i => (2 * lamSep / (N : ℝ)) *
            ∑ y : Fin N, if x = y then 0 else
              Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i) := by
      calc
        _ = (2 * lamSep / (N : ℝ)) *
              ∑ x : Fin N, ∑ y : Fin N,
                if x = y then (0 : ℝ) else
                  Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y) := by
              rw [← mul_assoc, hc]
        _ = ∑ x : Fin N, ∑ y : Fin N, (2 * lamSep / (N : ℝ)) *
              (if x = y then (0 : ℝ) else
                Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y)) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun x _ => Finset.mul_sum _ _ _
        _ = ∑ x : Fin N, dotVec (dV x)
              (fun i => (2 * lamSep / (N : ℝ)) *
                ∑ y : Fin N, if x = y then 0 else
                  Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i) := by
              refine Finset.sum_congr rfl fun x _ => ?_
              have hpull : ∀ y : Fin N,
                  (2 * lamSep / (N : ℝ)) *
                    (if x = y then (0 : ℝ) else
                      Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * dotVec (dV x) (V t y)) =
                  ∑ i : Fin r, dV x i * ((2 * lamSep / (N : ℝ)) *
                    (if x = y then (0 : ℝ) else
                      Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i)) := by
                intro y; split_ifs
                · simp
                · unfold dotVec
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl fun i _ => by ring
              simp_rw [hpull]
              rw [Finset.sum_comm]
              unfold dotVec
              refine Finset.sum_congr rfl fun i _ => ?_
              dsimp only
              rw [Finset.mul_sum, Finset.mul_sum]
    exact h2.symm
  -- 6. Combine all four derivatives and simplify each sector to its exact sum of squares!
  have hF : HasDerivAt (fun s => freeGaugeCapital G r_clr lamPR lamSep beta (V s) (R s) (K s))
      rate t := by
    have hraw := ((hA.sub hM).sub hW).sub hB
    convert hraw using 1
    -- Sector 1: V contribution = ∑_x dotVec (dV x) (gradV x) = ∑_x normSqVec (dV x)
    have hV_sec :
        (∑ x : Fin N, dotVec (dV x) (fun i => ∑ e : Fin E,
          ((if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) +
           (if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0)))) -
        (∑ x : Fin N, dotVec (dV x)
          (fun i => (2 * lamPR / (N : ℝ)) * ∑ y : Fin N, dotVec (V t x) (V t y) * V t y i)) -
        (∑ x : Fin N, dotVec (dV x)
          (fun i => (2 * lamSep / (N : ℝ)) *
            ∑ y : Fin N, if x = y then 0 else Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i)) =
        ∑ x : Fin N, normSqVec (dV x) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      set gV : Fin r → ℝ := gradV G lamPR lamSep beta (V t) (R t) (K t) x
      have hcomb :
          dotVec (dV x) (fun i => ∑ e : Fin E,
            ((if G.dst e = x then K t e * (R t (G.gen e) *ᵥ V t (G.src e)) i else 0) +
             (if G.src e = x then K t e * ((R t (G.gen e))ᵀ *ᵥ V t (G.dst e)) i else 0))) -
          dotVec (dV x) (fun i => (2 * lamPR / (N : ℝ)) * ∑ y : Fin N, dotVec (V t x) (V t y) * V t y i) -
          dotVec (dV x) (fun i => (2 * lamSep / (N : ℝ)) *
            ∑ y : Fin N, if x = y then 0 else Real.exp (beta * (dotVec (V t x) (V t y) - 1)) * V t y i) =
          dotVec (dV x) gV := by
        rw [dotVec, dotVec, dotVec, dotVec]
        simp only [gV, gradV]
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hcomb]
      have horth_dv : dotVec (dV x) (V t x) = 0 := by
        unfold dotVec
        have h1 : (∑ i : Fin r, (gV i - dotVec gV (V t x) * V t x i) * V t x i) =
            dotVec gV (V t x) - dotVec gV (V t x) * dotVec (V t x) (V t x) := by
          unfold dotVec
          simp_rw [sub_mul, Finset.sum_sub_distrib, mul_assoc, ← Finset.mul_sum]
        rw [show (∑ i : Fin r, dV x i * V t x i) =
              ∑ i : Fin r, (gV i - dotVec gV (V t x) * V t x i) * V t x i from rfl,
            h1, hUnit x]
        ring
      have hsq : normSqVec (dV x) = dotVec (dV x) gV - dotVec gV (V t x) * dotVec (dV x) (V t x) := by
        unfold normSqVec dotVec
        have h1 : (∑ i : Fin r, dV x i * (gV i - dotVec gV (V t x) * V t x i)) =
            (∑ i : Fin r, dV x i * gV i) - dotVec gV (V t x) * ∑ i : Fin r, dV x i * V t x i := by
          simp_rw [mul_sub, Finset.sum_sub_distrib]
          congr 1
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        exact h1
      rw [horth_dv, mul_zero, sub_zero] at hsq
      exact hsq.symm
    -- Sector 2: R contribution = ∑_g frobNormSq (Ω g)
    have hR_sec :
        (∑ g : Fin M, frobInner (gradR G (V t) (K t) g) (dR g)) =
        ∑ g : Fin M, frobNormSq (Ω g) := by
      refine Finset.sum_congr rfl fun g _ => frobInner_grad_mul_skew _ _ (hOrth g)
    -- Sector 3: K contribution = ∑_e clrMobility η (K t e) * (c_e - clrCostSlope r_clr (K t e))²
    have hK_sec :
        (∑ e : Fin E, dK e * edgeAlign G (V t) (R t) e) -
        (∑ e : Fin E, clrCostSlope r_clr (K t e) * dK e) =
        ∑ e : Fin E, clrMobility η (K t e) *
          (edgeAlign G (V t) (R t) e - clrCostSlope r_clr (K t e)) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hd : dK e = -(clrMobility η (K t e)) *
          (clrCostSlope r_clr (K t e) - edgeAlign G (V t) (R t) e) :=
        clrDrift_eq_mobility_form η r_clr (edgeAlign G (V t) (R t) e) (K t e) (hKpos e) hr
      rw [hd]; ring
    dsimp only [rate]
    linarith
  -- 7. Non-negativity of rate
  have hnonneg : 0 ≤ rate := by
    dsimp only [rate]
    have h1 : 0 ≤ ∑ x : Fin N, normSqVec (dV x) := by
      refine Finset.sum_nonneg fun x _ => ?_
      unfold normSqVec dotVec
      exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
    have h2 : 0 ≤ ∑ g : Fin M, frobNormSq (Ω g) := by
      refine Finset.sum_nonneg fun g _ => ?_
      unfold frobNormSq frobInner
      exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg _
    have h3 : 0 ≤ ∑ e : Fin E, clrMobility η (K t e) *
        (edgeAlign G (V t) (R t) e - clrCostSlope r_clr (K t e)) ^ 2 :=
      Finset.sum_nonneg fun e _ =>
        mul_nonneg (clrMobility_nonneg η (K t e) hη (hKpos e)) (sq_nonneg _)
    linarith
  exact ⟨hF, hnonneg⟩

/-! ## Theorem 6: `CliffordCLR` Corrupted-Bond Expulsion vs Clean-Bond Survival -/

/-- **Theorem 6 — Living `CliffordCLR` Self-Purification Bifurcation (`c ≤ 4/r` Expulsion vs `c > 4/r` Survival):**
Directly riding `Foundation.Rung0.SettledLattice` and `CliffordMotherPrimitive` (all statements
are exact pointwise laws conditional on edge alignment `c`; categorical trajectory-level
purification of every corrupted edge on coupled graphs is an empirical claim tested in NA-1):
1. Exact spine rooting: `cliffordCLR_U1 η (1 / r) K = clrDrift η r 1 K`.
2. **Corrupted-edge strict expulsion:** For every alignment `c ≤ 4 / r` and every `K > 0`,
   `clrDrift η r c K < 0`; moreover, `clrDrift η r c K ≤ -η * (4 - r * c) / (2 * r) * K` when
   `0 ≤ c` and `clrDrift η r c K ≤ -(2 * η / r) * K` when `c ≤ 0`.
3. **Clean-edge unique coherent equilibrium:** For every `c > 4 / r` (in particular `c = 1` whenever
   `4 < r`), there exists a unique positive equilibrium `K* > 0` with `clrDrift η r c K* = 0`,
   strictly positive drift for `0 < K < K*`, and strictly negative drift for `K > K*`.
4. **Free-capital gain of melting corrupted bonds:** Whenever `c ≤ 4 / r` and `0 < K₀ < K₁`,
   `c * K₁ - clrCost r K₁ < c * K₀ - clrCost r K₀` (at fixed alignment `c ≤ 4 / r`, melting
   corrupted bonds strictly increases Free Coherence Capital over a larger coupling `K₁`). -/
theorem clr_corrupted_bond_expulsion_vs_clean_survival
    {η r : ℝ} (hη : 0 < η) (hr : 0 < r) :
    (∀ K : ℝ, cliffordCLR_U1 η (1 / r) K = clrDrift η r 1 K) ∧
    (∀ c K : ℝ, c ≤ 4 / r → 0 < K →
      clrDrift η r c K < 0 ∧
      (0 ≤ c → clrDrift η r c K ≤ -(η * (4 - r * c) / (2 * r)) * K) ∧
      (c ≤ 0 → clrDrift η r c K ≤ -(2 * η / r) * K)) ∧
    (∀ c : ℝ, 4 / r < c →
      ∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r c Kstar = 0 ∧
        (∀ K, 0 < K → K < Kstar → 0 < clrDrift η r c K) ∧
        (∀ K, Kstar < K → clrDrift η r c K < 0)) ∧
    (∀ c K₀ K₁ : ℝ, c ≤ 4 / r → 0 < K₀ → K₀ < K₁ →
      c * K₁ - clrCost r K₁ < c * K₀ - clrCost r K₀) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro K
    unfold cliffordCLR_U1 clrDrift
    rw [R_U1_eq_R0]
    ring
  · intro c K hc hK
    refine ⟨clrDrift_neg_of_le_four_div hη hr hc hK, ?_, ?_⟩
    · intro hc0
      have hR : Bessel.R0 K < K / 2 := R0_lt_half hK
      unfold clrDrift
      have hmul : c * Bessel.R0 K ≤ c * (K / 2) := mul_le_mul_of_nonneg_left hR.le hc0
      have h1 : η * (Bessel.R0 K * c - 2 * K / r) ≤ η * (K / 2 * c - 2 * K / r) := by
        apply mul_le_mul_of_nonneg_left _ hη.le
        linarith
      have h2 : η * (K / 2 * c - 2 * K / r) = -(η * (4 - r * c) / (2 * r)) * K := by
        field_simp [hr.ne']
        ring
      linarith
    · intro hc0
      have hRpos : 0 < Bessel.R0 K := JointCoherenceConvergence.R0_pos_of_pos K hK
      unfold clrDrift
      have hprod : Bessel.R0 K * c ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hRpos.le hc0
      have h1 : η * (Bessel.R0 K * c - 2 * K / r) ≤ η * (0 - 2 * K / r) :=
        mul_le_mul_of_nonneg_left (by linarith) hη.le
      have h2 : η * (0 - 2 * K / r) = -(2 * η / r) * K := by
        field_simp [hr.ne']
        ring
      linarith
  · intro c hc
    obtain ⟨Kstar, ⟨hKpos, hzero⟩, huniq⟩ := (clr_resting_existsUnique_iff hη hr).mpr hc
    have hslope_eq : clrCostSlope r Kstar = c :=
      (clrDrift_eq_zero_iff hη.ne' hr.ne' hKpos).mp hzero
    have hmono : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr
    refine ⟨Kstar, ⟨hKpos, hzero, ?_, ?_⟩, ?_⟩
    · intro K hK hlt
      have hsl : clrCostSlope r K < c := by
        rw [← hslope_eq]
        exact hmono hK hKpos hlt
      rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
      have hmob : 0 < clrMobility η K := mul_pos hη (JointCoherenceConvergence.R0_pos_of_pos K hK)
      have _ : clrCostSlope r K - c < 0 := sub_lt_zero.mpr hsl
      nlinarith
    · intro K hgt
      have hK : 0 < K := lt_trans hKpos hgt
      have hsl : c < clrCostSlope r K := by
        rw [← hslope_eq]
        exact hmono hKpos hK hgt
      rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
      have hmob : 0 < clrMobility η K := mul_pos hη (JointCoherenceConvergence.R0_pos_of_pos K hK)
      have _ : 0 < clrCostSlope r K - c := sub_pos.mpr hsl
      nlinarith
    · intro K' ⟨hK'pos, hK'zero, _, _⟩
      exact huniq K' ⟨hK'pos, hK'zero⟩
  · intro c K₀ K₁ hc hK₀ hlt
    -- Show f(k) = c * k - clrCost r k has strictly negative derivative on [K₀, K₁]
    have hderiv : ∀ k ∈ Set.Icc K₀ K₁,
        HasDerivAt (fun s => c * s - clrCost r s) (c - clrCostSlope r k) k := by
      intro k hk
      have hkpos : 0 < k := lt_of_lt_of_le hK₀ hk.1
      have h1 : HasDerivAt (fun s => c * s) c k := by
        simpa using (hasDerivAt_id k).const_mul c
      exact h1.sub (clrCost_hasDerivAt r k hkpos)
    have hcont : ContinuousOn (fun s => c * s - clrCost r s) (Set.Icc K₀ K₁) :=
      fun k hk => (hderiv k hk).continuousAt.continuousWithinAt
    obtain ⟨ξ, hξ_mem, hξ_eq⟩ := exists_hasDerivAt_eq_slope (fun s => c * s - clrCost r s)
      (fun s => c - clrCostSlope r s) hlt hcont
      (fun k hk => hderiv k (Set.Ioo_subset_Icc_self hk))
    have hξpos : 0 < ξ := lt_trans hK₀ hξ_mem.1
    have hsl : 4 / r < clrCostSlope r ξ := four_div_lt_clrCostSlope hr hξpos
    have hneg : c - clrCostSlope r ξ < 0 := by linarith
    have hnum : (c * K₁ - clrCost r K₁) - (c * K₀ - clrCost r K₀) =
        (c - clrCostSlope r ξ) * (K₁ - K₀) := by
      rw [hξ_eq]
      field_simp [(sub_pos.mpr hlt).ne']
    have hprod_neg : (c - clrCostSlope r ξ) * (K₁ - K₀) < 0 :=
      mul_neg_of_neg_of_pos hneg (sub_pos.mpr hlt)
    linarith

/-! ## Theorem 7: Welch / Spectral Diversity Bound & Boltzmann Coset-Collapse Barrier -/

/-- **Theorem 7 — Exact Welch Spectral Lower Bound & Strict Coset-Collapse Barrier:**
(a) For ANY `N` unit vectors `V : Fin N → (Fin r → ℝ)` (`1 ≤ r`), the Gram Frobenius norm squared
satisfies the exact Welch / Participation-Ratio bound `(N : ℝ)² / r ≤ ∑_{x,y} ⟨V x, V y⟩²`, whereas
a collapsed single-point state `V x ≡ v₀` attains `(N : ℝ)²` (strictly `r` times worse for `1 < r`, `0 < N`).
(b) For ANY `β > 0` and `δ > 0`, every well-separated pair (`⟨v_x, v_y⟩ ≤ 1 - δ`) pays strictly
smaller Boltzmann distinctness energy `exp(β (⟨v_x, v_y⟩ - 1)) ≤ exp(-β δ) < 1` than a collapsed
pair (`⟨v_x, v_y⟩ = 1`, paying `1`). -/
theorem welch_schur_diversity_and_coset_collapse_barrier
    {N r : ℕ} (hr : 0 < r)
    (V : Fin N → (Fin r → ℝ)) (hUnit : ∀ x : Fin N, dotVec (V x) (V x) = 1) :
    ((N : ℝ) ^ 2 / (r : ℝ) ≤ ∑ x : Fin N, ∑ y : Fin N, (dotVec (V x) (V y)) ^ 2) ∧
    (∀ v₀ : Fin r → ℝ, dotVec v₀ v₀ = 1 →
      ∑ _x : Fin N, ∑ _y : Fin N, (dotVec v₀ v₀) ^ 2 = (N : ℝ) ^ 2) ∧
    (∀ (beta delta : ℝ), 0 < beta → 0 < delta →
      ∀ u w : Fin r → ℝ, dotVec u w ≤ 1 - delta →
        Real.exp (beta * (dotVec u w - 1)) ≤ Real.exp (-(beta * delta)) ∧
        Real.exp (-(beta * delta)) < Real.exp (beta * (1 - 1))) := by
  refine ⟨?_, ?_, ?_⟩
  · -- Define covariance matrix M i j = ∑_x V x i * V x j.
    -- Then ∑_{x,y} ⟨V x, V y⟩² = ∑_{i,j} M i j² ≥ ∑_i (M i i)² ≥ (∑_i M i i)² / r = N² / r.
    set M : Matrix (Fin r) (Fin r) ℝ := Matrix.of fun i j => ∑ x : Fin N, V x i * V x j
    have hGeqM : ∑ x : Fin N, ∑ y : Fin N, (dotVec (V x) (V y)) ^ 2 =
        ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2 := by
      calc
        ∑ x : Fin N, ∑ y : Fin N, (dotVec (V x) (V y)) ^ 2
            = ∑ x : Fin N, ∑ y : Fin N,
                (∑ i : Fin r, V x i * V y i) * (∑ j : Fin r, V x j * V y j) := by
                simp only [dotVec, sq]
        _ = ∑ i : Fin r, ∑ j : Fin r,
              (∑ x : Fin N, V x i * V x j) * (∑ y : Fin N, V y i * V y j) := by
                simp_rw [Finset.sum_mul, Finset.mul_sum]
                trans (∑ x : Fin N, ∑ i : Fin r, ∑ j : Fin r, ∑ y : Fin N,
                    (V x i * V y i) * (V x j * V y j))
                · refine Finset.sum_congr rfl fun x _ => ?_
                  rw [Finset.sum_comm]
                  refine Finset.sum_congr rfl fun i _ => ?_
                  rw [Finset.sum_comm]
                · rw [Finset.sum_comm]
                  refine Finset.sum_congr rfl fun i _ => ?_
                  rw [Finset.sum_comm]
                  refine Finset.sum_congr rfl fun j _ => ?_
                  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring
        _ = ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2 := by
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
                  simp [M, sq]
    have hdiag_le : ∑ i : Fin r, (M i i) ^ 2 ≤ ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      have hmem : i ∈ (Finset.univ : Finset (Fin r)) := Finset.mem_univ i
      exact Finset.single_le_sum (fun j _ => sq_nonneg (M i j)) hmem
    have htrace : ∑ i : Fin r, M i i = (N : ℝ) := by
      simp only [M, Matrix.of_apply]
      rw [Finset.sum_comm]
      calc
        ∑ x : Fin N, ∑ i : Fin r, V x i * V x i = ∑ x : Fin N, dotVec (V x) (V x) := rfl
        _ = ∑ _x : Fin N, (1 : ℝ) := Finset.sum_congr rfl fun x _ => hUnit x
        _ = (N : ℝ) := by simp
    -- Cauchy-Schwarz: (∑_i 1 * M i i)² ≤ (∑_i 1²) * (∑_i (M i i)²) = r * ∑_i (M i i)²
    have hcs : (∑ i : Fin r, M i i) ^ 2 ≤ (r : ℝ) * ∑ i : Fin r, (M i i) ^ 2 := by
      have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin r))
        (fun _ => (1 : ℝ)) (fun i => M i i)
      simpa using h
    rw [htrace] at hcs
    have hrpos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr hr
    rw [div_le_iff₀ hrpos, hGeqM]
    calc
      (N : ℝ) ^ 2 ≤ (r : ℝ) * ∑ i : Fin r, (M i i) ^ 2 := hcs
      _ ≤ (r : ℝ) * ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2 :=
        mul_le_mul_of_nonneg_left hdiag_le hrpos.le
      _ = (∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2) * (r : ℝ) := mul_comm _ _
  · intro v₀ hv₀
    simp [hv₀, sq]
  · intro beta delta hbeta hdelta u w hle
    have h1 : beta * (dotVec u w - 1) ≤ -(beta * delta) := by nlinarith
    have h2 : -(beta * delta) < beta * (1 - 1) := by nlinarith
    exact ⟨Real.exp_le_exp.mpr h1, Real.exp_lt_exp.mpr h2⟩

/-! ## Theorem 8: Direct-Product `G2` Factored Compositional Law & `Q_8` `SO(3)` Obstruction -/

/-- Block-diagonal direct sum `A ⊕ B` on `Fin r₁ ⊕ Fin r₂`. -/
def blockDiag {r₁ r₂ : ℕ} (A : Matrix (Fin r₁) (Fin r₁) ℝ) (B : Matrix (Fin r₂) (Fin r₂) ℝ) :
    Matrix (Fin r₁ ⊕ Fin r₂) (Fin r₁ ⊕ Fin r₂) ℝ :=
  Matrix.fromBlocks A 0 0 B

/-- Unit-normalized composite factored state `(1/√2) (u, w)` on `Fin r₁ ⊕ Fin r₂`. -/
def compositeState {r₁ r₂ : ℕ} (u : Fin r₁ → ℝ) (w : Fin r₂ → ℝ) : Fin r₁ ⊕ Fin r₂ → ℝ :=
  Sum.elim (fun i => (Real.sqrt 2)⁻¹ * u i) (fun j => (Real.sqrt 2)⁻¹ * w j)

/-- **Theorem 8 — Sufficient `G2` Direct-Sum Realizability & Exact `Q_8` `O(3)` / `SO(3)` Obstruction:**
(a) **Sufficient direct-sum construction:** Given ANY two orthogonal representations
`ρ₁ : G₁ →* M_{r₁}(ℝ)` and `ρ₂ : G₂ →* M_{r₂}(ℝ)`, their block-diagonal direct sum
`blockDiag (ρ₁ g₁) (ρ₂ g₂)` satisfies:
  1. exact orthogonality (`(blockDiag A B)ᵀ * blockDiag A B = 1`),
  2. exact cross-factor commutativity `blockDiag (ρ₁ g₁) 1 * blockDiag 1 (ρ₂ g₂) = blockDiag 1 (ρ₂ g₂) * blockDiag (ρ₁ g₁)`,
  3. exact zero-shot factored transport on EVERY unseen combination `(a, b)`:
     `blockDiag (ρ₁ g₁) (ρ₂ g₂) *ᵥ compositeState u_a w_b = compositeState (ρ₁ g₁ *ᵥ u_a) (ρ₂ g₂ *ᵥ w_b)`,
  4. exact unit-norm preservation whenever `u_a ∈ S^{r₁-1}` and `w_b ∈ S^{r₂-1}`.
(Note: this establishes sufficiency — a blind solver in `O(r)` may discover other faithful
commuting-factor representations achieving predictive `G2` generalization without being strictly
block-diagonal.)
(b) **Exact `SO(3)` and full `O(3)` non-embeddability of `Q_8`:** Directly riding
`Foundation.Rung0.MultiHopCompositionObstruction.dicyclic_no_faithful_so3` plus the odd-dimensional
determinant-twist homomorphism `g ↦ det(φ g) • (φ g)`, the quaternion group `Q_8 = DicyclicGroup 2`
admits ZERO injective homomorphisms into `SO(3)` AND ZERO injective homomorphisms into the full
orthogonal group `O(3)` (including improper reflections `det = -1`). (Exact group-homomorphism
obstruction; empirical nearest-state decoding accuracy in `O(3)` vs `O(4)` is tested in Gate 1.) -/
theorem direct_product_g2_factored_composition_and_q8_obstruction :
    (∀ {r₁ r₂ : ℕ} (A : Matrix (Fin r₁) (Fin r₁) ℝ) (B : Matrix (Fin r₂) (Fin r₂) ℝ),
      IsOrth A → IsOrth B →
      (blockDiag A B)ᵀ * blockDiag A B = 1 ∧ blockDiag A B * (blockDiag A B)ᵀ = 1) ∧
    (∀ {r₁ r₂ : ℕ} (A : Matrix (Fin r₁) (Fin r₁) ℝ) (B : Matrix (Fin r₂) (Fin r₂) ℝ),
      blockDiag A (1 : Matrix (Fin r₂) (Fin r₂) ℝ) * blockDiag (1 : Matrix (Fin r₁) (Fin r₁) ℝ) B =
        blockDiag (1 : Matrix (Fin r₁) (Fin r₁) ℝ) B * blockDiag A (1 : Matrix (Fin r₂) (Fin r₂) ℝ) ∧
      blockDiag A (1 : Matrix (Fin r₂) (Fin r₂) ℝ) * blockDiag (1 : Matrix (Fin r₁) (Fin r₁) ℝ) B =
        blockDiag A B) ∧
    (∀ {r₁ r₂ : ℕ} (A : Matrix (Fin r₁) (Fin r₁) ℝ) (B : Matrix (Fin r₂) (Fin r₂) ℝ)
      (u : Fin r₁ → ℝ) (w : Fin r₂ → ℝ),
      blockDiag A B *ᵥ compositeState u w = compositeState (A *ᵥ u) (B *ᵥ w)) ∧
    (∀ {r₁ r₂ : ℕ} (u : Fin r₁ → ℝ) (w : Fin r₂ → ℝ),
      dotVec u u = 1 → dotVec w w = 1 →
      (∑ x : Fin r₁ ⊕ Fin r₂, compositeState u w x * compositeState u w x) = 1) ∧
    (∀ φ : DicyclicGroup 2 →* Matrix.specialOrthogonalGroup (Fin 3) ℝ, ¬ Function.Injective φ) ∧
    (∀ φ : DicyclicGroup 2 →* Matrix.orthogonalGroup (Fin 3) ℝ, ¬ Function.Injective φ) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r₁ r₂ A B hA hB
    unfold blockDiag
    constructor
    · rw [Matrix.fromBlocks_transpose, Matrix.transpose_zero, Matrix.fromBlocks_multiply]
      simp [hA.1, hB.1, Matrix.fromBlocks_one]
    · rw [Matrix.fromBlocks_transpose, Matrix.transpose_zero, Matrix.fromBlocks_multiply]
      simp [hA.2, hB.2, Matrix.fromBlocks_one]
  · intro r₁ r₂ A B
    unfold blockDiag
    constructor <;> simp [Matrix.fromBlocks_multiply]
  · intro r₁ r₂ A B u w
    unfold blockDiag compositeState
    rw [Matrix.fromBlocks_mulVec]
    simp only [Matrix.zero_mulVec, add_zero, zero_add]
    ext x
    cases x with
    | inl i =>
      simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    | inr j =>
      simp [Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => by ring
  · intro r₁ r₂ u w hu hw
    rw [Fintype.sum_sum_type]
    unfold compositeState
    simp only [Sum.elim_inl, Sum.elim_inr]
    have h2 : (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = (2 : ℝ)⁻¹ := by
      rw [← mul_inv, Real.mul_self_sqrt (by norm_num)]
    have h1 : (∑ i : Fin r₁, (Real.sqrt 2)⁻¹ * u i * ((Real.sqrt 2)⁻¹ * u i)) = (2 : ℝ)⁻¹ := by
      calc
        _ = (2 : ℝ)⁻¹ * ∑ i : Fin r₁, u i * u i := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by
            calc
              (Real.sqrt 2)⁻¹ * u i * ((Real.sqrt 2)⁻¹ * u i)
                  = ((Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹) * (u i * u i) := by ring
              _ = (2 : ℝ)⁻¹ * (u i * u i) := by rw [h2]
        _ = (2 : ℝ)⁻¹ := by rw [show (∑ i : Fin r₁, u i * u i) = dotVec u u from rfl, hu, mul_one]
    have h3 : (∑ j : Fin r₂, (Real.sqrt 2)⁻¹ * w j * ((Real.sqrt 2)⁻¹ * w j)) = (2 : ℝ)⁻¹ := by
      calc
        _ = (2 : ℝ)⁻¹ * ∑ j : Fin r₂, w j * w j := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by
            calc
              (Real.sqrt 2)⁻¹ * w j * ((Real.sqrt 2)⁻¹ * w j)
                  = ((Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹) * (w j * w j) := by ring
              _ = (2 : ℝ)⁻¹ * (w j * w j) := by rw [h2]
        _ = (2 : ℝ)⁻¹ := by rw [show (∑ j : Fin r₂, w j * w j) = dotVec w w from rfl, hw, mul_one]
    rw [h1, h3]
    norm_num
  · exact fun φ => (dicyclic_no_faithful_so3 (by decide : 2 ≤ 2) φ).2.2
  · intro φ hφ
    -- Determinant-twist homomorphism ψ : Q_8 →* SO(3), g ↦ det(φ g) • (φ g)
    have hdet_sq : ∀ g : DicyclicGroup 2, ((φ g).1.det) ^ 2 = 1 := by
      intro g
      have hmul : (φ g).1ᵀ * (φ g).1 = 1 := (Matrix.mem_orthogonalGroup_iff' (Fin 3) ℝ).mp (φ g).2
      have hd := congrArg Matrix.det hmul
      rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at hd
      simpa [sq] using hd
    let ψ : DicyclicGroup 2 →* Matrix.specialOrthogonalGroup (Fin 3) ℝ := {
      toFun := fun g => ⟨((φ g).1.det) • (φ g).1, by
        rw [Matrix.mem_specialOrthogonalGroup_iff]
        refine ⟨?_, ?_⟩
        · rw [Matrix.mem_orthogonalGroup_iff' (Fin 3) ℝ]
          have horth : (φ g).1ᵀ * (φ g).1 = 1 :=
            (Matrix.mem_orthogonalGroup_iff' (Fin 3) ℝ).mp (φ g).2
          rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
              ← sq, hdet_sq g, one_smul, horth]
        · rw [Matrix.det_smul, Fintype.card_fin]
          have hs := hdet_sq g
          calc
            (φ g).1.det ^ 3 * (φ g).1.det = ((φ g).1.det ^ 2) ^ 2 := by ring
            _ = 1 := by rw [hs]; ring⟩
      map_one' := by
        apply Subtype.ext
        change ((φ 1).1.det) • (φ 1).1 = 1
        rw [map_one]
        simp
      map_mul' := fun g h => by
        apply Subtype.ext
        change ((φ (g * h)).1.det) • (φ (g * h)).1 =
          (((φ g).1.det) • (φ g).1) * (((φ h).1.det) • (φ h).1)
        have hgm : (φ (g * h)).1 = (φ g).1 * (φ h).1 := by rw [map_mul]; rfl
        rw [hgm, Matrix.det_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    }
    -- Upstream central-element obstruction forces ψ (a 2) = 1
    have hψz : ψ (DicyclicGroup.a (2 : ZMod (2 * 2))) = 1 :=
      (dicyclic_no_faithful_so3 (by decide : 2 ≤ 2) ψ).2.1 ⟨1, rfl⟩
    -- Since a 2 = a 1 * a 1 is a square in Q_8, det(φ (a 2)) = det(φ (a 1))² = 1!
    have hsq_el : DicyclicGroup.a (2 : ZMod (2 * 2)) =
        DicyclicGroup.a (1 : ZMod (2 * 2)) * DicyclicGroup.a (1 : ZMod (2 * 2)) := by
      rw [DicyclicGroup.a_mul_a]
      norm_num
    have hdet_z : (φ (DicyclicGroup.a (2 : ZMod (2 * 2)))).1.det = 1 := by
      rw [hsq_el]
      have hgm : (φ (DicyclicGroup.a (1 : ZMod (2 * 2)) * DicyclicGroup.a (1 : ZMod (2 * 2)))).1 =
          (φ (DicyclicGroup.a (1 : ZMod (2 * 2)))).1 * (φ (DicyclicGroup.a (1 : ZMod (2 * 2)))).1 := by
        rw [map_mul]; rfl
      rw [hgm, Matrix.det_mul, ← sq]
      exact hdet_sq (DicyclicGroup.a (1 : ZMod (2 * 2)))
    have hφz_val : (φ (DicyclicGroup.a (2 : ZMod (2 * 2)))).1 = 1 := by
      have h1 : (ψ (DicyclicGroup.a (2 : ZMod (2 * 2)))).1 = 1 := congrArg Subtype.val hψz
      change ((φ (DicyclicGroup.a (2 : ZMod (2 * 2)))).1.det) •
        (φ (DicyclicGroup.a (2 : ZMod (2 * 2)))).1 = 1 at h1
      rw [hdet_z, one_smul] at h1
      exact h1
    have hφz : φ (DicyclicGroup.a (2 : ZMod (2 * 2))) = φ 1 := by
      rw [map_one]
      exact Subtype.ext hφz_val
    have hzeq : DicyclicGroup.a (2 : ZMod (2 * 2)) = 1 := hφ hφz
    have hzne : DicyclicGroup.a (2 : ZMod (2 * 2)) ≠ 1 := by
      intro h
      have h0 : (2 : ZMod (2 * 2)) = 0 := by
        simpa [DicyclicGroup.one_def] using DicyclicGroup.a.inj h
      revert h0; decide
    exact hzne hzeq

end

end Platonic.NonAbelianSymmetryComposition
