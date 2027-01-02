/-
Formal Companion for Experiment NA-3 (`nonabelian_compactification_and_crossgroup_streaming`):
Double Dissociation of Kaluza–Klein Extra-Dimensional Lifting & Spectral Compactification,
Non-Isomorphic Order-24 Group Realizations (`S_4`, `A_4 × Z_2`, `D_12`),
and Living `CliffordCLR` Selective Factor Quarantine & Partial/Cross-Group Reorganization (`dK/dt ≠ 0`).

Imports live Rung-0 Foundation modules (`Bessel`, `CLR`, `SettledLattice`, `JointCoherenceAscent`,
`CliffordMotherPrimitive`) plus `Mathlib`.
Zero `sorry`, zero `admit`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only,
strict `-DwarningAsError=true`.

6 Public Theorems:
1. `extra_dim_outlier_absorption_and_projection_annihilation`
2. `spectral_compactification_clean_subspace_stability`
3. `nonisomorphic_order24_groups_S4_A4Z2_D12`
4. `structure_preserving_partial_poisoning_alignment_floor`
5. `factor_quarantine_clr_dominance`
6. `partial_and_cross_group_majority_capital_inversion`

HONEST SCOPE (do not round up):
- Exact analytical laws under their stated premises (exact orthogonal block-diagonal algebra in
  `ℝ^{r + k}`, exact Rayleigh-quotient and zero-cross-covariance eigenvector bounds for `Vᵀ V`,
  exact finite-group cardinality, structural invariants, 3-generator closure, and pairwise
  non-isomorphism of `S_4`, `A_4 × Z_2`, and `D_12`, exact weighted alignment floor and scalar
  thermostat deficit inequalities, and exact `CliffordCLR` Free Coherence Capital dominance over
  uniform and matched-mean frozen couplings plus majority inversion).
- Finite-step floating-point convergence, empirical zero-shot accuracy under 18% replacement
  corruption, empirical retention under 50% structure-preserving Factor-2 poisoning, and empirical
  streaming reorganization across `S_4 ↔ A_4 × Z_2 ↔ D_12` are empirical claims tested separately
  in Experiment NA-3.
-/
import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.CliffordMotherPrimitive

set_option linter.unusedVariables.analyzeTactics true

namespace Platonic.NonAbelianCompactificationAndCrossGroup

open Foundation
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open scoped BigOperators Matrix

private def app4 (a b c d x : Fin 4) : Fin 4 :=
  match x with | 0 => a | 1 => b | 2 => c | 3 => d

noncomputable section

/-! ## Shared Geometric & Subspace Primitives -/

/-- Standard Euclidean inner product on `Fin d → ℝ`. -/
def dotVec {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm on `Fin d → ℝ`. -/
def normSqVec {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  dotVec u u

/-- Real orthogonal matrix predicate: `Rᵀ * R = 1 ∧ R * Rᵀ = 1`. -/
def IsOrth {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  Rᵀ * R = 1 ∧ R * Rᵀ = 1

/-- Directed labeled transition graph (`E` observed transitions over `N` states and `M` generators). -/
structure GaugeGraph (N M E : ℕ) where
  src : Fin E → Fin N
  gen : Fin E → Fin M
  dst : Fin E → Fin N

/-- Gauge-transported edge alignment `c_e = ⟨v_{dst e}, R_{gen e} v_{src e}⟩`. -/
def edgeAlign {N M E d : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin d → ℝ)) (R : Fin M → Matrix (Fin d) (Fin d) ℝ) (e : Fin E) : ℝ :=
  dotVec (V (G.dst e)) (R (G.gen e) *ᵥ V (G.src e))

/-- Instantaneous global mean gauge alignment `c̄(V, R) = (1 / E) ∑_e c_e`. -/
def meanAlign {N M E d : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin d → ℝ)) (R : Fin M → Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  (∑ e : Fin E, edgeAlign G V R e) / (E : ℝ)

/-- Embed a clean `r`-dimensional vector into `ℝ^{r + k}` by zero-padding the trailing `k` axes. -/
def embedClean {r k : ℕ} (v : Fin r → ℝ) : Fin (r + k) → ℝ :=
  Fin.addCases v (fun _ => 0)

/-- Embed a trailing `k`-dimensional extra-space vector into `ℝ^{r + k}` by zero-padding the first `r` axes. -/
def tailVector {r k : ℕ} (u : Fin k → ℝ) : Fin (r + k) → ℝ :=
  Fin.addCases (fun _ => 0) u

/-- Orthogonal projection `ℝ^{r + k} → ℝ^r` onto the leading clean coordinates. -/
def projClean {r k : ℕ} (w : Fin (r + k) → ℝ) : Fin r → ℝ :=
  fun i => w (Fin.castAdd k i)

/-- Orthogonal projection `ℝ^{r + k} → ℝ^k` onto the trailing extra-dimensional coordinates. -/
def projTail {r k : ℕ} (w : Fin (r + k) → ℝ) : Fin k → ℝ :=
  fun j => w (Fin.natAdd r j)

/-- Block-diagonal rotor `diag(R_r, R_k)` acting independently on the clean `r`-subspace and tail `k`-subspace. -/
def blockDiagRotor {r k : ℕ} (R_r : Matrix (Fin r) (Fin r) ℝ) (R_k : Matrix (Fin k) (Fin k) ℝ) :
    Matrix (Fin (r + k)) (Fin (r + k)) ℝ :=
  Matrix.of fun i j =>
    Fin.addCases
      (fun i₁ => Fin.addCases (fun j₁ => R_r i₁ j₁) (fun _ => 0) j)
      (fun i₂ => Fin.addCases (fun _ => 0) (fun j₂ => R_k i₂ j₂) j)
      i

/-- State covariance operator `C(V) = ∑_x v_x v_xᵀ` in `ℝ^{d × d}`. -/
def stateCov {N d : ℕ} (V : Fin N → (Fin d → ℝ)) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j => ∑ x : Fin N, V x i * V x j

/-- Quadratic form `wᵀ A w` on `ℝ^d`. -/
def quadForm {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (w : Fin d → ℝ) : ℝ :=
  dotVec w (A *ᵥ w)

private lemma dotVec_mulVec_orth {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : IsOrth Q)
    (u v : Fin d → ℝ) : dotVec (Q *ᵥ u) (Q *ᵥ v) = dotVec u v := by
  have h1 : dotVec (Q *ᵥ u) (Q *ᵥ v) = (Q *ᵥ u) ⬝ᵥ (Q *ᵥ v) := rfl
  have h2 : dotVec u v = u ⬝ᵥ v := rfl
  rw [h1, h2, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec,
      hQ.1, Matrix.one_mulVec]

private lemma edgeAlign_gauge_invariant {N M E d : ℕ} (G : GaugeGraph N M E)
    {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : IsOrth Q)
    (V : Fin N → (Fin d → ℝ)) (R : Fin M → Matrix (Fin d) (Fin d) ℝ) (e : Fin E) :
    edgeAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) e = edgeAlign G V R e := by
  unfold edgeAlign
  have hstep : (Q * R (G.gen e) * Qᵀ) *ᵥ (Q *ᵥ V (G.src e)) = Q *ᵥ (R (G.gen e) *ᵥ V (G.src e)) := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, hQ.1, Matrix.mul_one,
        ← Matrix.mulVec_mulVec]
  rw [hstep, dotVec_mulVec_orth hQ]

private lemma dotVec_add_split {r k : ℕ} (u v : Fin (r + k) → ℝ) :
    dotVec u v = dotVec (projClean u) (projClean v) + dotVec (projTail u) (projTail v) := by
  unfold dotVec projClean projTail
  exact Fin.sum_univ_add (fun i => u i * v i)

private lemma projClean_embedClean {r k : ℕ} (v : Fin r → ℝ) :
    projClean (k := k) (embedClean v) = v := by
  ext i
  simp [projClean, embedClean]

private lemma projTail_embedClean {r k : ℕ} (v : Fin r → ℝ) :
    projTail (k := k) (embedClean v) = 0 := by
  ext j
  simp [projTail, embedClean]

private lemma projClean_tailVector {r k : ℕ} (u : Fin k → ℝ) :
    projClean (r := r) (tailVector u) = 0 := by
  ext i
  simp [projClean, tailVector]

private lemma projTail_tailVector {r k : ℕ} (u : Fin k → ℝ) :
    projTail (r := r) (tailVector u) = u := by
  ext j
  simp [projTail, tailVector]

private lemma blockDiagRotor_mulVec {r k : ℕ}
    (R_r : Matrix (Fin r) (Fin r) ℝ) (R_k : Matrix (Fin k) (Fin k) ℝ)
    (v : Fin r → ℝ) (u : Fin k → ℝ) :
    blockDiagRotor R_r R_k *ᵥ (embedClean v + tailVector u) =
      embedClean (R_r *ᵥ v) + tailVector (R_k *ᵥ u) := by
  ext idx
  refine Fin.addCases ?_ ?_ idx
  · intro i₁
    simp only [Matrix.mulVec, dotProduct, Pi.add_apply, embedClean, tailVector, blockDiagRotor,
      Matrix.of_apply, Fin.addCases_left, add_zero]
    rw [Fin.sum_univ_add]
    simp
  · intro i₂
    simp only [Matrix.mulVec, dotProduct, Pi.add_apply, embedClean, tailVector, blockDiagRotor,
      Matrix.of_apply, Fin.addCases_right, zero_add]
    rw [Fin.sum_univ_add]
    simp

private lemma blockDiagRotor_isOrth {r k : ℕ}
    {R_r : Matrix (Fin r) (Fin r) ℝ} {R_k : Matrix (Fin k) (Fin k) ℝ}
    (hRr : IsOrth R_r) (hRk : IsOrth R_k) :
    IsOrth (blockDiagRotor R_r R_k) := by
  constructor
  · ext i j
    refine Fin.addCases
      (fun i₁ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j)
      (fun i₂ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j) i
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have h1 : (R_rᵀ * R_r) i₁ j₁ = (1 : Matrix (Fin r) (Fin r) ℝ) i₁ j₁ := by rw [hRr.1]
      simp [Matrix.mul_apply, Matrix.one_apply] at h1 ⊢
      exact h1
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have hne : Fin.castAdd k i₁ ≠ Fin.natAdd r j₂ := by
        intro h
        have hv := congrArg Fin.val h
        simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
        omega
      simp [hne]
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have hne : Fin.natAdd r i₂ ≠ Fin.castAdd k j₁ := by
        intro h
        have hv := congrArg Fin.val h
        simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
        omega
      simp [hne]
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have h2 : (R_kᵀ * R_k) i₂ j₂ = (1 : Matrix (Fin k) (Fin k) ℝ) i₂ j₂ := by rw [hRk.1]
      simp [Matrix.mul_apply, Matrix.one_apply] at h2 ⊢
      exact h2
  · ext i j
    refine Fin.addCases
      (fun i₁ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j)
      (fun i₂ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j) i
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have h1 : (R_r * R_rᵀ) i₁ j₁ = (1 : Matrix (Fin r) (Fin r) ℝ) i₁ j₁ := by rw [hRr.2]
      simp [Matrix.mul_apply, Matrix.one_apply] at h1 ⊢
      exact h1
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have hne : Fin.castAdd k i₁ ≠ Fin.natAdd r j₂ := by
        intro h
        have hv := congrArg Fin.val h
        simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
        omega
      simp [hne]
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have hne : Fin.natAdd r i₂ ≠ Fin.castAdd k j₁ := by
        intro h
        have hv := congrArg Fin.val h
        simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
        omega
      simp [hne]
    · simp only [Matrix.mul_apply, Matrix.transpose_apply, blockDiagRotor, Matrix.of_apply]
      rw [Fin.sum_univ_add]
      have h2 : (R_k * R_kᵀ) i₂ j₂ = (1 : Matrix (Fin k) (Fin k) ℝ) i₂ j₂ := by rw [hRk.2]
      simp [Matrix.mul_apply, Matrix.one_apply] at h2 ⊢
      exact h2

/-! ## Theorem 1: Extra-Dimensional Outlier Absorption vs. Projection Annihilation -/

/-- **Theorem 1 — Extra-Dimensional Outlier Absorption & Clean Projection Annihilation:**
Explains the exact geometric mechanism behind Pillar I's double dissociation (`Stay-Lifted` vs.
`Compactified` under non-duplicate replacement corruption):
1. Clean vectors `embedClean v` and extra-dimensional vectors `tailVector u` are strictly
   orthogonal, and `projClean` recovers `v` identically while annihilating `tailVector u`.
2. Any lifted rotor `blockDiagRotor R_r R_k` with `R_r ∈ O(r)`, `R_k ∈ O(k)` lies in `O(r + k)`.
3. For any unit clean states `v_x, v_y ∈ S^{r-1}`, unit tail vector `u ∈ S^{k-1}`, and mixing
   angle `α`, the lifted unit-sphere states `w_x = cos α · embedClean v_x + sin α · tailVector u`
   and `w_y = cos α · embedClean v_y + sin α · tailVector (R_k *ᵥ u)` satisfy:
   - `‖w_x‖² = 1` and `‖w_y‖² = 1`,
   - exact alignment `⟨w_y, diag(R_r, R_k) w_x⟩ = cos² α · ⟨v_y, R_r v_x⟩ + sin² α`,
   - strict alignment inflation above the clean mismatch `c_bad = ⟨v_y, R_r v_x⟩` whenever
     `c_bad < 1` and `sin α ≠ 0` (reaching exact `1` at `cos α = 0`),
   - yet clean projection `projClean w_x = cos α • v_x` completely annihilates the tail component. -/
theorem extra_dim_outlier_absorption_and_projection_annihilation {r k : ℕ} :
    (∀ (v : Fin r → ℝ) (u : Fin k → ℝ),
      dotVec (embedClean v) (tailVector u) = 0 ∧
      projClean (embedClean v + tailVector u) = v ∧
      projClean (tailVector (r := r) u) = 0) ∧
    (∀ (R_r : Matrix (Fin r) (Fin r) ℝ) (R_k : Matrix (Fin k) (Fin k) ℝ),
      IsOrth R_r → IsOrth R_k → IsOrth (blockDiagRotor R_r R_k)) ∧
    (∀ (R_r : Matrix (Fin r) (Fin r) ℝ) (R_k : Matrix (Fin k) (Fin k) ℝ)
      (v_x v_y : Fin r → ℝ) (u : Fin k → ℝ) (α : ℝ),
      IsOrth R_r → IsOrth R_k →
      normSqVec v_x = 1 → normSqVec v_y = 1 → normSqVec u = 1 →
      let w_x : Fin (r + k) → ℝ := embedClean (Real.cos α • v_x) + tailVector (Real.sin α • u)
      let w_y : Fin (r + k) → ℝ :=
        embedClean (Real.cos α • v_y) + tailVector (Real.sin α • (R_k *ᵥ u))
      normSqVec w_x = 1 ∧
      normSqVec w_y = 1 ∧
      dotVec w_y (blockDiagRotor R_r R_k *ᵥ w_x) =
        Real.cos α ^ 2 * dotVec v_y (R_r *ᵥ v_x) + Real.sin α ^ 2 ∧
      (dotVec v_y (R_r *ᵥ v_x) < 1 → Real.sin α ≠ 0 →
        dotVec v_y (R_r *ᵥ v_x) < dotVec w_y (blockDiagRotor R_r R_k *ᵥ w_x)) ∧
      projClean w_x = Real.cos α • v_x) := by
  refine ⟨?_, ?_, ?_⟩
  · intro v u
    refine ⟨?_, ?_, projClean_tailVector u⟩
    · rw [dotVec_add_split, projClean_embedClean, projClean_tailVector, projTail_embedClean,
        projTail_tailVector]
      simp [dotVec]
    · ext i
      simp [projClean, embedClean, tailVector]
  · intro R_r R_k hRr hRk
    exact blockDiagRotor_isOrth hRr hRk
  · intro R_r R_k v_x v_y u α _hRr hRk hvx hvy hu
    dsimp only
    have hRku : normSqVec (R_k *ᵥ u) = 1 := by
      unfold normSqVec
      rw [dotVec_mulVec_orth hRk, ← normSqVec, hu]
    have hscale_norm : ∀ {d : ℕ} (a : ℝ) (z : Fin d → ℝ),
        normSqVec (a • z) = a ^ 2 * normSqVec z := by
      intro d a z
      unfold normSqVec dotVec
      simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by ring
    have hcs : Real.cos α ^ 2 + Real.sin α ^ 2 = 1 := Real.cos_sq_add_sin_sq α
    have hwx : normSqVec (embedClean (Real.cos α • v_x) + tailVector (Real.sin α • u)) = 1 := by
      unfold normSqVec
      rw [dotVec_add_split]
      have hp1 : projClean (embedClean (Real.cos α • v_x) + tailVector (Real.sin α • u)) =
          Real.cos α • v_x := by
        ext i; simp [projClean, embedClean, tailVector]
      have hp2 : projTail (embedClean (Real.cos α • v_x) + tailVector (Real.sin α • u)) =
          Real.sin α • u := by
        ext j; simp [projTail, embedClean, tailVector]
      rw [hp1, hp2]
      change normSqVec (Real.cos α • v_x) + normSqVec (Real.sin α • u) = 1
      rw [hscale_norm, hscale_norm, hvx, hu]
      linarith
    have hwy : normSqVec (embedClean (Real.cos α • v_y) + tailVector (Real.sin α • (R_k *ᵥ u))) = 1 := by
      unfold normSqVec
      rw [dotVec_add_split]
      have hp1 : projClean (embedClean (Real.cos α • v_y) +
          tailVector (Real.sin α • (R_k *ᵥ u))) = Real.cos α • v_y := by
        ext i; simp [projClean, embedClean, tailVector]
      have hp2 : projTail (embedClean (Real.cos α • v_y) +
          tailVector (Real.sin α • (R_k *ᵥ u))) = Real.sin α • (R_k *ᵥ u) := by
        ext j; simp [projTail, embedClean, tailVector]
      rw [hp1, hp2]
      change normSqVec (Real.cos α • v_y) + normSqVec (Real.sin α • (R_k *ᵥ u)) = 1
      rw [hscale_norm, hscale_norm, hvy, hRku]
      linarith
    have halign :
        dotVec (embedClean (Real.cos α • v_y) + tailVector (Real.sin α • (R_k *ᵥ u)))
          (blockDiagRotor R_r R_k *ᵥ
            (embedClean (Real.cos α • v_x) + tailVector (Real.sin α • u))) =
        Real.cos α ^ 2 * dotVec v_y (R_r *ᵥ v_x) + Real.sin α ^ 2 := by
      rw [blockDiagRotor_mulVec, dotVec_add_split]
      have hpc1 : projClean (embedClean (Real.cos α • v_y) +
          tailVector (Real.sin α • (R_k *ᵥ u))) = Real.cos α • v_y := by
        ext i; simp [projClean, embedClean, tailVector]
      have hpt1 : projTail (embedClean (Real.cos α • v_y) +
          tailVector (Real.sin α • (R_k *ᵥ u))) = Real.sin α • (R_k *ᵥ u) := by
        ext j; simp [projTail, embedClean, tailVector]
      have hpc2 : projClean (embedClean (R_r *ᵥ (Real.cos α • v_x)) +
          tailVector (R_k *ᵥ (Real.sin α • u))) = Real.cos α • (R_r *ᵥ v_x) := by
        ext i; simp [projClean, embedClean, tailVector, Matrix.mulVec_smul]
      have hpt2 : projTail (embedClean (R_r *ᵥ (Real.cos α • v_x)) +
          tailVector (R_k *ᵥ (Real.sin α • u))) = Real.sin α • (R_k *ᵥ u) := by
        ext j; simp [projTail, embedClean, tailVector, Matrix.mulVec_smul]
      rw [hpc1, hpt1, hpc2, hpt2]
      have hd1 : dotVec (Real.cos α • v_y) (Real.cos α • (R_r *ᵥ v_x)) =
          Real.cos α ^ 2 * dotVec v_y (R_r *ᵥ v_x) := by
        unfold dotVec
        simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      have hd2 : dotVec (Real.sin α • (R_k *ᵥ u)) (Real.sin α • (R_k *ᵥ u)) =
          Real.sin α ^ 2 := by
        change normSqVec (Real.sin α • (R_k *ᵥ u)) = Real.sin α ^ 2
        rw [hscale_norm, hRku, mul_one]
      rw [hd1, hd2]
    refine ⟨hwx, hwy, halign, ?_, ?_⟩
    · intro hcbad hsin
      rw [halign]
      have hspos : 0 < Real.sin α ^ 2 := sq_pos_of_ne_zero hsin
      nlinarith [hcs, hspos]
    · ext i
      simp [projClean, embedClean, tailVector]

/-! ## Theorem 2: Spectral Compactification Clean-Subspace Stability -/

private lemma quadForm_stateCov {N d : ℕ} (V : Fin N → (Fin d → ℝ)) (w : Fin d → ℝ) :
    quadForm (stateCov V) w = ∑ x : Fin N, (dotVec (V x) w) ^ 2 := by
  unfold quadForm stateCov dotVec
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply]
  calc
    ∑ i : Fin d, w i * ∑ j : Fin d, (∑ x : Fin N, V x i * V x j) * w j
        = ∑ i : Fin d, ∑ j : Fin d, ∑ x : Fin N, w i * (V x i * V x j) * w j := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
    _ = ∑ x : Fin N, ∑ i : Fin d, ∑ j : Fin d, (V x i * w i) * (V x j * w j) := by
            rw [Finset.sum_comm]
            trans ∑ j : Fin d, ∑ x : Fin N, ∑ i : Fin d, (V x i * w i) * (V x j * w j)
            · refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun x _ =>
                Finset.sum_congr rfl fun i _ => by ring
            · rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun x _ => Finset.sum_comm
    _ = ∑ x : Fin N, (∑ i : Fin d, V x i * w i) ^ 2 := by
            refine Finset.sum_congr rfl fun x _ => ?_
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]

private lemma dotVec_sq_le_mul_normSq {d : ℕ} (u v : Fin d → ℝ) :
    (dotVec u v) ^ 2 ≤ normSqVec u * normSqVec v := by
  unfold normSqVec dotVec
  simpa [sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v

/-- **Theorem 2 — Spectral Compactification Clean-Subspace Stability & Gauge Invariance:**
Proves why `eigh(Vᵀ V)` separates clean `r`-dimensional manifold signal from over-expanded
extra-dimensional outlier energy:
1. **Exact `O(d)` gauge invariance of the Rayleigh quotient:** For any `Q ∈ O(d)` (`det = ±1`),
   `quadForm (stateCov (Q *ᵥ V ·)) (Q *ᵥ w) = quadForm (stateCov V) w`.
2. **Unconditional clean-vs-tail Rayleigh separation (no cross-covariance assumption needed):**
   If the clean `r`-projection satisfies `λ_min * ‖a‖² ≤ ∑_x ⟨projClean (V x), a⟩²` and total
   extra-dimensional energy satisfies `∑_x ‖projTail (V x)‖² < λ_min`, then for EVERY unit clean
   vector `a` and EVERY unit tail vector `b`,
   `quadForm (stateCov V) (tailVector b) < quadForm (stateCov V) (embedClean a)`.
3. **Exact zero-tail eigenvector localization:** When clean–tail cross-covariance vanishes
   (`∀ i j, ∑_x projClean (V x) i * projTail (V x) j = 0`), every eigenvector `w` of `stateCov V`
   with eigenvalue `μ ≥ λ_min` has identically zero extra-dimensional component (`projTail w = 0`)! -/
theorem spectral_compactification_clean_subspace_stability {N r k : ℕ} :
    (∀ {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (_hQ : IsOrth Q)
      (V : Fin N → (Fin d → ℝ)) (w : Fin d → ℝ),
      quadForm (stateCov (fun x => Q *ᵥ V x)) (Q *ᵥ w) = quadForm (stateCov V) w) ∧
    (∀ (V : Fin N → (Fin (r + k) → ℝ)) (lam_min : ℝ),
      (∀ a : Fin r → ℝ,
        lam_min * normSqVec a ≤ ∑ x : Fin N, (dotVec (projClean (V x)) a) ^ 2) →
      (∑ x : Fin N, normSqVec (projTail (V x))) < lam_min →
      (∀ (a : Fin r → ℝ) (b : Fin k → ℝ),
        normSqVec a = 1 → normSqVec b = 1 →
        quadForm (stateCov V) (tailVector b) < quadForm (stateCov V) (embedClean a)) ∧
      ((∀ (i : Fin r) (j : Fin k),
          ∑ x : Fin N, projClean (V x) i * projTail (V x) j = 0) →
        ∀ (w : Fin (r + k) → ℝ) (μ : ℝ),
          stateCov V *ᵥ w = μ • w → lam_min ≤ μ → projTail w = 0)) := by
  refine ⟨?_, ?_⟩
  · intro d Q hQ V w
    rw [quadForm_stateCov, quadForm_stateCov]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [dotVec_mulVec_orth hQ]
  · intro V lam_min hclean htail
    have htail_bound : ∀ b : Fin k → ℝ,
        quadForm (stateCov V) (tailVector b) ≤
          (∑ x : Fin N, normSqVec (projTail (V x))) * normSqVec b := by
      intro b
      rw [quadForm_stateCov, Finset.sum_mul]
      refine Finset.sum_le_sum fun x _ => ?_
      have hdot : dotVec (V x) (tailVector b) = dotVec (projTail (V x)) b := by
        rw [dotVec_add_split, projClean_tailVector, projTail_tailVector]
        simp [dotVec]
      rw [hdot]
      exact dotVec_sq_le_mul_normSq (projTail (V x)) b
    have hclean_eval : ∀ a : Fin r → ℝ,
        quadForm (stateCov V) (embedClean a) = ∑ x : Fin N, (dotVec (projClean (V x)) a) ^ 2 := by
      intro a
      rw [quadForm_stateCov]
      refine Finset.sum_congr rfl fun x _ => ?_
      have hdot : dotVec (V x) (embedClean a) = dotVec (projClean (V x)) a := by
        rw [dotVec_add_split, projClean_embedClean, projTail_embedClean]
        simp [dotVec]
      rw [hdot]
    refine ⟨?_, ?_⟩
    · intro a b ha hb
      have h1 : lam_min ≤ quadForm (stateCov V) (embedClean a) := by
        rw [hclean_eval]
        have := hclean a
        rw [ha, mul_one] at this
        exact this
      have h2 : quadForm (stateCov V) (tailVector b) < lam_min := by
        have := htail_bound b
        rw [hb, mul_one] at this
        exact lt_of_le_of_lt this htail
      exact lt_of_lt_of_le h2 h1
    · intro hcross w μ heig hmu
      -- Take inner product of `stateCov V *ᵥ w = μ • w` with `tailVector (projTail w)`
      have hlhs : dotVec (tailVector (projTail w)) (stateCov V *ᵥ w) =
          quadForm (stateCov V) (tailVector (projTail w)) := by
        have hcross_vec : ∀ j : Fin k,
            (stateCov V *ᵥ w) (Fin.natAdd r j) =
              (stateCov V *ᵥ tailVector (projTail w)) (Fin.natAdd r j) := by
          intro j
          simp only [Matrix.mulVec, dotProduct, stateCov, Matrix.of_apply]
          rw [Fin.sum_univ_add, Fin.sum_univ_add]
          have hzero1 : ∑ i : Fin r,
              (∑ x : Fin N, V x (Fin.natAdd r j) * V x (Fin.castAdd k i)) *
                w (Fin.castAdd k i) = 0 := by
            refine Finset.sum_eq_zero fun i _ => ?_
            have hc : ∑ x : Fin N, V x (Fin.natAdd r j) * V x (Fin.castAdd k i) = 0 := by
              have := hcross i j
              unfold projClean projTail at this
              simpa [mul_comm] using this
            rw [hc, zero_mul]
          have hzero2 : ∑ i : Fin r,
              (∑ x : Fin N, V x (Fin.natAdd r j) * V x (Fin.castAdd k i)) *
                tailVector (projTail w) (Fin.castAdd k i) = 0 := by
            refine Finset.sum_eq_zero fun i _ => ?_
            simp [tailVector]
          rw [hzero1, hzero2, zero_add, zero_add]
          refine Finset.sum_congr rfl fun j' _ => ?_
          simp [tailVector, projTail]
        unfold quadForm
        rw [dotVec_add_split, dotVec_add_split, projClean_tailVector, projTail_tailVector]
        simp only [dotVec, Pi.zero_apply, zero_mul, Finset.sum_const_zero, zero_add, projTail]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [hcross_vec j]
      have hrhs : dotVec (tailVector (projTail w)) (stateCov V *ᵥ w) =
          μ * normSqVec (projTail w) := by
        rw [heig, dotVec_add_split, projClean_tailVector, projTail_tailVector]
        simp only [dotVec, Pi.zero_apply, zero_mul, Finset.sum_const_zero, zero_add, projTail,
          Pi.smul_apply, smul_eq_mul, normSqVec, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => by ring
      have hle : μ * normSqVec (projTail w) ≤
          (∑ x : Fin N, normSqVec (projTail (V x))) * normSqVec (projTail w) := by
        rw [← hrhs, hlhs]
        exact htail_bound (projTail w)
      have hnn : 0 ≤ normSqVec (projTail w) := by
        unfold normSqVec dotVec
        exact Finset.sum_nonneg fun j _ => mul_self_nonneg _
      have hstrict : ∑ x : Fin N, normSqVec (projTail (V x)) < μ := lt_of_lt_of_le htail hmu
      have hzero_norm : normSqVec (projTail w) = 0 := by
        by_contra hne
        have hpos : 0 < normSqVec (projTail w) := lt_of_le_of_ne hnn (Ne.symm hne)
        nlinarith [hstrict, hle, hpos]
      ext j
      unfold normSqVec dotVec at hzero_norm
      have hterm : projTail w j * projTail w j = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_self_nonneg (projTail w i)).mp
          hzero_norm j (Finset.mem_univ j)
      exact mul_self_eq_zero.mp hterm

/-! ## Theorem 3: Exact Non-Isomorphism & Structural Invariants of `S_4`, `A_4 × Z_2`, and `D_12` -/

/-- Exact canonical type for `S_4` (order 24). -/
abbrev GroupS4 := Equiv.Perm (Fin 4)

/-- Exact canonical type for `A_4 × Z_2` (order 24). -/
abbrev GroupA4Z2 := alternatingGroup (Fin 4) × Multiplicative (ZMod 2)

/-- Exact canonical type for `D_12` (order 24). -/
abbrev GroupD12 := DihedralGroup 12

/-- Number of involutions (`g ≠ 1 ∧ g * g = 1`) in a finite group `G`. -/
def involutionCount (G : Type*) [Group G] [Fintype G] [DecidableEq G] : ℕ :=
  (Finset.univ.filter fun g : G => g ≠ 1 ∧ g * g = 1).card

/-- Number of elements of exact order 4 (`g² ≠ 1 ∧ g⁴ = 1`) in a finite group `G`. -/
def order4Count (G : Type*) [Group G] [Fintype G] [DecidableEq G] : ℕ :=
  (Finset.univ.filter fun g : G =>
    let g2 := g * g
    g2 ≠ 1 ∧ g2 * g2 = 1).card

/-- Number of elements of exact order 12 (`g¹² = 1 ∧ g⁶ ≠ 1 ∧ g⁴ ≠ 1`) in a finite group `G`. -/
def order12Count (G : Type*) [Group G] [Fintype G] [DecidableEq G] : ℕ :=
  (Finset.univ.filter fun g : G =>
    let g2 := g * g
    let g4 := g2 * g2
    let g6 := g4 * g2
    g6 * g6 = 1 ∧ g6 ≠ 1 ∧ g4 ≠ 1).card

/-- Center cardinality `|Z(G)| = |{g ∈ G | ∀ h, g * h = h * g}|`. -/
def centerCard (G : Type*) [Group G] [Fintype G] [DecidableEq G] : ℕ :=
  (Finset.univ.filter fun g : G => ∀ h : G, g * h = h * g).card

private lemma involutionCount_congr {G H : Type*} [Group G] [Fintype G] [DecidableEq G]
    [Group H] [Fintype H] [DecidableEq H] (e : G ≃* H) :
    involutionCount G = involutionCount H := by
  unfold involutionCount
  refine Finset.card_bij (fun g _ => e g) ?_ ?_ ?_
  · intro g hg
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hg ⊢
    refine ⟨?_, ?_⟩
    · intro h1; exact hg.1 (e.injective (h1.trans (map_one e).symm))
    · rw [← map_mul, hg.2, map_one]
  · intro a _ b _ hab
    exact e.injective hab
  · intro h hh
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hh
    refine ⟨e.symm h, ?_, e.apply_symm_apply h⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    refine ⟨?_, ?_⟩
    · intro h1
      have := congrArg e h1
      rw [e.apply_symm_apply, map_one] at this
      exact hh.1 this
    · rw [← map_mul, hh.2, map_one]

/-- Adjacent transpositions generating `S_4` (`(0 1)`, `(1 2)`, `(2 3)`). -/
def s4Gen0 : GroupS4 := Equiv.swap 0 1
def s4Gen1 : GroupS4 := Equiv.swap 1 2
def s4Gen2 : GroupS4 := Equiv.swap 2 3

/-- Three generators of `A_4 × Z_2`: `((0 1 2), 1)`, `((0 1)(2 3), 1)`, `(1, -1)`. -/
def a4z2Gen0 : GroupA4Z2 :=
  (⟨Equiv.swap 0 1 * Equiv.swap 1 2, by rw [Equiv.Perm.mem_alternatingGroup]; decide⟩,
    Multiplicative.ofAdd (0 : ZMod 2))
def a4z2Gen1 : GroupA4Z2 :=
  (⟨Equiv.swap 0 1 * Equiv.swap 2 3, by rw [Equiv.Perm.mem_alternatingGroup]; decide⟩,
    Multiplicative.ofAdd (0 : ZMod 2))
def a4z2Gen2 : GroupA4Z2 :=
  (1, Multiplicative.ofAdd (1 : ZMod 2))

/-- Three generators of `D_12`: rotation `r 1`, reflection `sr 0`, reflection `sr 1`. -/
def d12Gen0 : GroupD12 := DihedralGroup.r 1
def d12Gen1 : GroupD12 := DihedralGroup.sr 0
def d12Gen2 : GroupD12 := DihedralGroup.sr 1

/-- **Theorem 3 — Exact Non-Isomorphism, Structural Invariants, and 3-Generator Closure of the
Gate-5 Order-24 Triple (`S_4`, `A_4 × Z_2`, `D_12`):**
Certifies that Gate 5's streaming law transitions cross strictly non-isomorphic non-Abelian groups
of identical order `N = 24` and identical generator count `M = 3`:
1. All three groups have exact cardinality `24` and are strictly non-Abelian.
2. Exact structural invariants:
   - `S_4`: center `1`, `9` involutions, `6` elements of order 4, `0` of order 12.
   - `A_4 × Z_2`: center `2`, `7` involutions, `0` elements of order 4, `0` of order 12.
   - `D_12`: center `2`, `13` involutions, `2` elements of order 4, `4` of order 12.
3. All three ordered pairs are strictly non-isomorphic (`IsEmpty (S_4 ≃* A_4 × Z_2)`,
   `IsEmpty (S_4 ≃* D_12)`, `IsEmpty (A_4 × Z_2 ≃* D_12)`).
4. Each group's three generators (`M = 3`) generate the entire 24-element group (`closure = ⊤`). -/
theorem nonisomorphic_order24_groups_S4_A4Z2_D12 :
    (Fintype.card GroupS4 = 24 ∧ Fintype.card GroupA4Z2 = 24 ∧ Fintype.card GroupD12 = 24) ∧
    ((∃ a b : GroupS4, a * b ≠ b * a) ∧
     (∃ a b : GroupA4Z2, a * b ≠ b * a) ∧
     (∃ a b : GroupD12, a * b ≠ b * a)) ∧
    (centerCard GroupS4 = 1 ∧ involutionCount GroupS4 = 9 ∧
     order4Count GroupS4 = 6 ∧ order12Count GroupS4 = 0) ∧
    (centerCard GroupA4Z2 = 2 ∧ involutionCount GroupA4Z2 = 7 ∧
     order4Count GroupA4Z2 = 0 ∧ order12Count GroupA4Z2 = 0) ∧
    (centerCard GroupD12 = 2 ∧ involutionCount GroupD12 = 13 ∧
     order4Count GroupD12 = 2 ∧ order12Count GroupD12 = 4) ∧
    (IsEmpty (GroupS4 ≃* GroupA4Z2) ∧
     IsEmpty (GroupS4 ≃* GroupD12) ∧
     IsEmpty (GroupA4Z2 ≃* GroupD12)) ∧
    (Subgroup.closure ({s4Gen0, s4Gen1, s4Gen2} : Set GroupS4) = ⊤ ∧
     Subgroup.closure ({a4z2Gen0, a4z2Gen1, a4z2Gen2} : Set GroupA4Z2) = ⊤ ∧
     Subgroup.closure ({d12Gen0, d12Gen1, d12Gen2} : Set GroupD12) = ⊤) := by
  have hinvS4 : involutionCount GroupS4 = 9 := by decide
  have hinvA4Z2 : involutionCount GroupA4Z2 = 7 := by decide
  have hinvD12 : involutionCount GroupD12 = 13 := by decide
  have hS4_gen : Subgroup.closure ({s4Gen0, s4Gen1, s4Gen2} : Set GroupS4) = ⊤ := by
    let H := Subgroup.closure ({s4Gen0, s4Gen1, s4Gen2} : Set GroupS4)
    have h01 : (Equiv.swap (0 : Fin 4) 1 : GroupS4) ∈ H := Subgroup.subset_closure (by simp [s4Gen0])
    have h12 : (Equiv.swap (1 : Fin 4) 2 : GroupS4) ∈ H := Subgroup.subset_closure (by simp [s4Gen1])
    have h23 : (Equiv.swap (2 : Fin 4) 3 : GroupS4) ∈ H := Subgroup.subset_closure (by simp [s4Gen2])
    have h02 : (Equiv.swap (0 : Fin 4) 2 : GroupS4) ∈ H := by
      have heq : Equiv.swap (0 : Fin 4) 2 = Equiv.swap 0 1 * Equiv.swap 1 2 * Equiv.swap 0 1 := by decide
      rw [heq]; exact H.mul_mem (H.mul_mem h01 h12) h01
    have h13 : (Equiv.swap (1 : Fin 4) 3 : GroupS4) ∈ H := by
      have heq : Equiv.swap (1 : Fin 4) 3 = Equiv.swap 1 2 * Equiv.swap 2 3 * Equiv.swap 1 2 := by decide
      rw [heq]; exact H.mul_mem (H.mul_mem h12 h23) h12
    have h03 : (Equiv.swap (0 : Fin 4) 3 : GroupS4) ∈ H := by
      have heq : Equiv.swap (0 : Fin 4) 3 = Equiv.swap 0 1 * Equiv.swap 1 3 * Equiv.swap 0 1 := by decide
      rw [heq]; exact H.mul_mem (H.mul_mem h01 h13) h01
    rw [eq_top_iff]
    intro σ _
    refine Equiv.Perm.swap_induction_on σ (H.one_mem) ?_
    intro f x y hxy hf
    have hsw : Equiv.swap x y ∈ H := by
      fin_cases x <;> fin_cases y
      · exact False.elim (hxy rfl)
      · exact h01
      · exact h02
      · exact h03
      · rw [Equiv.swap_comm]; exact h01
      · exact False.elim (hxy rfl)
      · exact h12
      · exact h13
      · rw [Equiv.swap_comm]; exact h02
      · rw [Equiv.swap_comm]; exact h12
      · exact False.elim (hxy rfl)
      · exact h23
      · rw [Equiv.swap_comm]; exact h03
      · rw [Equiv.swap_comm]; exact h13
      · rw [Equiv.swap_comm]; exact h23
      · exact False.elim (hxy rfl)
    exact H.mul_mem hsw hf
  have hA4Z2_gen : Subgroup.closure ({a4z2Gen0, a4z2Gen1, a4z2Gen2} : Set GroupA4Z2) = ⊤ := by
    let H := Subgroup.closure ({a4z2Gen0, a4z2Gen1, a4z2Gen2} : Set GroupA4Z2)
    have hg0 : a4z2Gen0 ∈ H := Subgroup.subset_closure (by simp)
    have hg1 : a4z2Gen1 ∈ H := Subgroup.subset_closure (by simp)
    have hg2 : a4z2Gen2 ∈ H := Subgroup.subset_closure (by simp)
    -- All 12 elements of A_4 × {0} are explicit short words in {g0, g1}
    have hwords : ∀ a : alternatingGroup (Fin 4), (a, Multiplicative.ofAdd (0 : ZMod 2)) ∈ H := by
      have h_id : (1, Multiplicative.ofAdd (0 : ZMod 2)) ∈ H := H.one_mem
      have h_g0_2 : a4z2Gen0 * a4z2Gen0 ∈ H := H.mul_mem hg0 hg0
      have h_g0g1 : a4z2Gen0 * a4z2Gen1 ∈ H := H.mul_mem hg0 hg1
      have h_g1g0 : a4z2Gen1 * a4z2Gen0 ∈ H := H.mul_mem hg1 hg0
      have h_g0g0g1 : a4z2Gen0 * a4z2Gen0 * a4z2Gen1 ∈ H := H.mul_mem h_g0_2 hg1
      have h_g1g0g0 : a4z2Gen1 * (a4z2Gen0 * a4z2Gen0) ∈ H := H.mul_mem hg1 h_g0_2
      have h_g0g1g0 : a4z2Gen0 * a4z2Gen1 * a4z2Gen0 ∈ H := H.mul_mem h_g0g1 hg0
      have h_g0g1g00 : a4z2Gen0 * a4z2Gen1 * (a4z2Gen0 * a4z2Gen0) ∈ H := H.mul_mem h_g0g1 h_g0_2
      have h_g00g1g0 : a4z2Gen0 * a4z2Gen0 * a4z2Gen1 * a4z2Gen0 ∈ H := H.mul_mem h_g0g0g1 hg0
      have h_g00g1g00 : a4z2Gen0 * a4z2Gen0 * a4z2Gen1 * (a4z2Gen0 * a4z2Gen0) ∈ H :=
        H.mul_mem h_g0g0g1 h_g0_2
      have h_all : ∀ p : Equiv.Perm (Fin 4), Equiv.Perm.sign p = 1 →
          p = 1 ∨
          p = a4z2Gen0.1.val ∨
          p = a4z2Gen1.1.val ∨
          p = (a4z2Gen0 * a4z2Gen0).1.val ∨
          p = (a4z2Gen0 * a4z2Gen1).1.val ∨
          p = (a4z2Gen1 * a4z2Gen0).1.val ∨
          p = (a4z2Gen0 * a4z2Gen0 * a4z2Gen1).1.val ∨
          p = (a4z2Gen1 * (a4z2Gen0 * a4z2Gen0)).1.val ∨
          p = (a4z2Gen0 * a4z2Gen1 * a4z2Gen0).1.val ∨
          p = (a4z2Gen0 * a4z2Gen1 * (a4z2Gen0 * a4z2Gen0)).1.val ∨
          p = (a4z2Gen0 * a4z2Gen0 * a4z2Gen1 * a4z2Gen0).1.val ∨
          p = (a4z2Gen0 * a4z2Gen0 * a4z2Gen1 * (a4z2Gen0 * a4z2Gen0)).1.val := by
        decide
      intro ⟨p, hp⟩
      have hsign : Equiv.Perm.sign p = 1 := Equiv.Perm.mem_alternatingGroup.mp hp
      have hmk : ∀ (g : GroupA4Z2), g.2 = Multiplicative.ofAdd (0 : ZMod 2) →
          p = g.1.val → (⟨p, hp⟩, Multiplicative.ofAdd (0 : ZMod 2)) = g := by
        intro g hg2 hpg
        rcases g with ⟨⟨gp, hgp⟩, gz⟩
        dsimp only at hg2 hpg
        subst hpg; subst hg2; rfl
      rcases h_all p hsign with h | h | h | h | h | h | h | h | h | h | h | h
      · have : (⟨p, hp⟩ : alternatingGroup (Fin 4)) = 1 := Subtype.ext h
        rw [this]; exact h_id
      · rw [hmk _ rfl h]; exact hg0
      · rw [hmk _ rfl h]; exact hg1
      · rw [hmk _ (by decide) h]; exact h_g0_2
      · rw [hmk _ (by decide) h]; exact h_g0g1
      · rw [hmk _ (by decide) h]; exact h_g1g0
      · rw [hmk _ (by decide) h]; exact h_g0g0g1
      · rw [hmk _ (by decide) h]; exact h_g1g0g0
      · rw [hmk _ (by decide) h]; exact h_g0g1g0
      · rw [hmk _ (by decide) h]; exact h_g0g1g00
      · rw [hmk _ (by decide) h]; exact h_g00g1g0
      · rw [hmk _ (by decide) h]; exact h_g00g1g00
    have hz_all : ∀ z : Multiplicative (ZMod 2),
        z = Multiplicative.ofAdd (0 : ZMod 2) ∨ z = Multiplicative.ofAdd (1 : ZMod 2) := by
      decide
    rw [eq_top_iff]
    intro ⟨a, z⟩ _
    rcases hz_all z with rfl | rfl
    · exact hwords a
    · have hm : (a, Multiplicative.ofAdd (0 : ZMod 2)) * a4z2Gen2 =
          (a, Multiplicative.ofAdd (1 : ZMod 2)) := by
        ext <;> simp [a4z2Gen2]
      rw [← hm]
      exact H.mul_mem (hwords a) hg2
  have hD12_gen : Subgroup.closure ({d12Gen0, d12Gen1, d12Gen2} : Set GroupD12) = ⊤ := by
    let H := Subgroup.closure ({d12Gen0, d12Gen1, d12Gen2} : Set GroupD12)
    have hr1 : DihedralGroup.r (1 : ZMod 12) ∈ H := Subgroup.subset_closure (by simp [d12Gen0])
    have hsr0 : DihedralGroup.sr (0 : ZMod 12) ∈ H := Subgroup.subset_closure (by simp [d12Gen1])
    have hr_pow : ∀ n : ℕ, DihedralGroup.r (n : ZMod 12) ∈ H := by
      intro n
      induction n with
      | zero => exact H.one_mem
      | succ n ih =>
        have : DihedralGroup.r ((n + 1 : ℕ) : ZMod 12) =
            DihedralGroup.r (n : ZMod 12) * DihedralGroup.r 1 := by
          simp [DihedralGroup.r_mul_r]
        rw [this]
        exact H.mul_mem ih hr1
    rw [eq_top_iff]
    intro g _
    cases g with
    | r k =>
      have hk : k = (k.val : ZMod 12) := (ZMod.natCast_zmod_val k).symm
      rw [hk]
      exact hr_pow k.val
    | sr k =>
      have hk : DihedralGroup.sr k = DihedralGroup.sr (0 : ZMod 12) * DihedralGroup.r k := by
        simp [DihedralGroup.sr_mul_r]
      rw [hk]
      have hkv : k = (k.val : ZMod 12) := (ZMod.natCast_zmod_val k).symm
      rw [hkv]
      exact H.mul_mem hsr0 (hr_pow k.val)
  have hS4_ord12 : order12Count GroupS4 = 0 := by
    have hfin4 : ∀ a b c d : Fin 4,
        (a ≠ b ∧ a ≠ c ∧ a ≠ d ∧ b ≠ c ∧ b ≠ d ∧ c ≠ d) →
        (∀ x : Fin 4, app4 a b c d (app4 a b c d (app4 a b c d (app4 a b c d x))) = x) ∨
        (∀ x : Fin 4, app4 a b c d (app4 a b c d (app4 a b c d x)) = x) := by
      decide
    have hpow : ∀ g : GroupS4, g * g * (g * g) = 1 ∨ g * g * g = 1 := by
      intro g
      have hfg : ∀ x : Fin 4, app4 (g 0) (g 1) (g 2) (g 3) x = g x := by
        intro x; fin_cases x <;> rfl
      have hres := hfin4 (g 0) (g 1) (g 2) (g 3)
        ⟨fun h => absurd (g.injective h) (by decide),
         fun h => absurd (g.injective h) (by decide),
         fun h => absurd (g.injective h) (by decide),
         fun h => absurd (g.injective h) (by decide),
         fun h => absurd (g.injective h) (by decide),
         fun h => absurd (g.injective h) (by decide)⟩
      rcases hres with h4 | h3
      · left
        apply Equiv.ext
        intro x
        have hx := h4 x
        simp only [hfg] at hx
        simpa [Equiv.Perm.mul_apply] using hx
      · right
        apply Equiv.ext
        intro x
        have hx := h3 x
        simp only [hfg] at hx
        simpa [Equiv.Perm.mul_apply] using hx
    unfold order12Count
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro g _ ⟨_, h6, h4⟩
    rcases hpow g with h4eq | h3eq
    · exact h4 h4eq
    · have h6eq : g * g * (g * g) * (g * g) = 1 := by
        calc
          g * g * (g * g) * (g * g) = (g * g * g) * (g * g * g) := by simp [mul_assoc]
          _ = 1 * 1 := by rw [h3eq]
          _ = 1 := mul_one 1
      exact h6 h6eq
  have hA4Z2_ord12 : order12Count GroupA4Z2 = 0 := by
    have hA4_pow : ∀ p : Equiv.Perm (Fin 4), Equiv.Perm.sign p = 1 →
        p * p = 1 ∨ p * p * p = 1 := by decide
    have hZ2_sq : ∀ z : Multiplicative (ZMod 2), z * z = 1 := by decide
    unfold order12Count
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro ⟨⟨p, hp⟩, z⟩ _ ⟨_, h6, _⟩
    have h6eq : (⟨p, hp⟩, z) * (⟨p, hp⟩, z) * ((⟨p, hp⟩, z) * (⟨p, hp⟩, z)) *
        ((⟨p, hp⟩, z) * (⟨p, hp⟩, z)) = (1 : GroupA4Z2) := by
      rcases hA4_pow p (Equiv.Perm.mem_alternatingGroup.mp hp) with hp2 | hp3
      · apply Prod.ext
        · apply Subtype.ext
          change p * p * (p * p) * (p * p) = 1
          rw [hp2, one_mul, one_mul]
        · change z * z * (z * z) * (z * z) = 1
          rw [hZ2_sq z, one_mul, one_mul]
      · apply Prod.ext
        · apply Subtype.ext
          change p * p * (p * p) * (p * p) = 1
          calc
            p * p * (p * p) * (p * p) = (p * p * p) * (p * p * p) := by simp [mul_assoc]
            _ = 1 * 1 := by rw [hp3]
            _ = 1 := mul_one 1
        · change z * z * (z * z) * (z * z) = 1
          rw [hZ2_sq z, one_mul, one_mul]
    exact h6 h6eq
  refine ⟨⟨by decide, by decide, by decide⟩,
          ⟨⟨s4Gen0, s4Gen1, by decide⟩, ⟨a4z2Gen0, a4z2Gen1, by decide⟩,
           ⟨d12Gen0, d12Gen1, by decide⟩⟩,
          ⟨by decide, hinvS4, by decide, hS4_ord12⟩,
          ⟨by decide, hinvA4Z2, by decide, hA4Z2_ord12⟩,
          ⟨by decide, hinvD12, by decide, by decide⟩,
          ⟨⟨fun e => by have := involutionCount_congr e; omega⟩,
           ⟨fun e => by have := involutionCount_congr e; omega⟩,
           ⟨fun e => by have := involutionCount_congr e; omega⟩⟩,
          ⟨hS4_gen, hA4Z2_gen, hD12_gen⟩⟩

/-! ## Theorem 4: Structure-Preserving Partial Poisoning Alignment Floor & Thermostat Quiescence -/

/-- Weighted two-factor mean alignment `(n₁ c₁ + n₂ c₂) / (n₁ + n₂)`. -/
def twoFactorMean (n₁ n₂ : ℕ) (c₁ c₂ : ℝ) : ℝ :=
  ((n₁ : ℝ) * c₁ + (n₂ : ℝ) * c₂) / ((n₁ + n₂ : ℕ) : ℝ)

/-- Autonomous coherence deficit `φ(c̄) = clamp(1 - c̄ / c_melt, 0, 1)`. -/
def coherenceDeficit (c_melt c_bar : ℝ) : ℝ :=
  max 0 (min 1 (1 - c_bar / c_melt))

/-- **Theorem 4 — Structure-Preserving Partial Poisoning Alignment Floor & Gauge Invariance:**
Explains why NA-3 Gate 4's global coherence thermostat stays gentle and preserves Factor `G₁`
under `50%` structure-preserving targeted Factor-2 poisoning without any factor labels:
1. **Exact `O(r)` gauge invariance (`det = ±1`):** `meanAlign` and `coherenceDeficit` are strictly
   invariant under arbitrary global orthogonal gauge transformations `V ↦ Q V`, `R ↦ Q R Qᵀ`.
2. **Strict alignment floor & strict deficit reduction vs. full turnover:** Whenever `n₁ > 0`,
   `n₂ > 0`, `0 ≤ c₂ < c_melt`, and `c₂ < c₁`, the preserved factor `G₁` strictly lifts global
   mean alignment (`c₂ < twoFactorMean n₁ n₂ c₁ c₂ < c₁`) and strictly lowers the global
   coherence deficit (`coherenceDeficit c_melt (twoFactorMean n₁ n₂ c₁ c₂) < coherenceDeficit c_melt c₂`).
3. **50/50 Partial-Poisoning Quiescence & Deficit Ceiling:** When `n₁ = n₂ > 0`,
   `twoFactorMean n₁ n₁ c₁ c₂ = (c₁ + c₂) / 2`; if `2 * c_melt ≤ c₁ + c₂`, the global thermostat
   stays strictly quiescent (`coherenceDeficit = 0`); and whenever `c₁ = 1`, `0 ≤ c₂`, and
   `1 / 2 < c_melt`, the deficit is strictly capped at `≤ 1 - 1 / (2 * c_melt) < 1`. -/
theorem structure_preserving_partial_poisoning_alignment_floor :
    (∀ {N M E d : ℕ} (G : GaugeGraph N M E) {Q : Matrix (Fin d) (Fin d) ℝ} (_hQ : IsOrth Q)
      (V : Fin N → (Fin d → ℝ)) (R : Fin M → Matrix (Fin d) (Fin d) ℝ) (c_melt : ℝ),
      meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) = meanAlign G V R ∧
      coherenceDeficit c_melt (meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ)) =
        coherenceDeficit c_melt (meanAlign G V R)) ∧
    (∀ (n₁ n₂ : ℕ) (c₁ c₂ c_melt : ℝ),
      0 < n₁ → 0 < n₂ → 0 < c_melt → 0 ≤ c₂ → c₂ < c_melt → c₂ < c₁ →
      c₂ < twoFactorMean n₁ n₂ c₁ c₂ ∧
      twoFactorMean n₁ n₂ c₁ c₂ < c₁ ∧
      coherenceDeficit c_melt (twoFactorMean n₁ n₂ c₁ c₂) < coherenceDeficit c_melt c₂) ∧
    (∀ (n₁ : ℕ) (c₁ c₂ c_melt : ℝ),
      0 < n₁ → 0 < c_melt →
      twoFactorMean n₁ n₁ c₁ c₂ = (c₁ + c₂) / 2 ∧
      (2 * c_melt ≤ c₁ + c₂ → coherenceDeficit c_melt (twoFactorMean n₁ n₁ c₁ c₂) = 0) ∧
      (c₁ = 1 → 0 ≤ c₂ → 1 / 2 < c_melt →
        coherenceDeficit c_melt (twoFactorMean n₁ n₁ c₁ c₂) ≤ 1 - 1 / (2 * c_melt) ∧
        1 - 1 / (2 * c_melt) < 1)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro N M E d G Q hQ V R c_melt
    have hm : meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) = meanAlign G V R := by
      unfold meanAlign
      congr 1
      refine Finset.sum_congr rfl fun e _ => edgeAlign_gauge_invariant G hQ V R e
    exact ⟨hm, by rw [hm]⟩
  · intro n₁ n₂ c₁ c₂ c_melt hn₁ hn₂ hcm hc₂_nn hc₂_lt hc₂_lt_c₁
    have h1 : (0 : ℝ) < (n₁ : ℝ) := Nat.cast_pos.mpr hn₁
    have h2 : (0 : ℝ) < (n₂ : ℝ) := Nat.cast_pos.mpr hn₂
    have hsum_pos : (0 : ℝ) < ((n₁ + n₂ : ℕ) : ℝ) := by
      rw [Nat.cast_add]; linarith
    have hgt : c₂ < twoFactorMean n₁ n₂ c₁ c₂ := by
      unfold twoFactorMean
      rw [lt_div_iff₀ hsum_pos, Nat.cast_add]
      nlinarith
    have hlt : twoFactorMean n₁ n₂ c₁ c₂ < c₁ := by
      unfold twoFactorMean
      rw [div_lt_iff₀ hsum_pos, Nat.cast_add]
      nlinarith
    have hdef_c2 : coherenceDeficit c_melt c₂ = 1 - c₂ / c_melt := by
      unfold coherenceDeficit
      have hnn_div : 0 ≤ c₂ / c_melt := div_nonneg hc₂_nn hcm.le
      have hlt_one : c₂ / c_melt < 1 := (div_lt_one hcm).mpr hc₂_lt
      rw [min_eq_right (by linarith), max_eq_right (by linarith)]
    have hdef_c2_pos : 0 < coherenceDeficit c_melt c₂ := by
      rw [hdef_c2]
      have : c₂ / c_melt < 1 := (div_lt_one hcm).mpr hc₂_lt
      linarith
    have hdef_lt : coherenceDeficit c_melt (twoFactorMean n₁ n₂ c₁ c₂) <
        coherenceDeficit c_melt c₂ := by
      rw [hdef_c2]
      unfold coherenceDeficit
      refine max_lt (by rw [← hdef_c2]; exact hdef_c2_pos) ?_
      refine lt_of_le_of_lt (min_le_right _ _) ?_
      have hdiv_lt : c₂ / c_melt < twoFactorMean n₁ n₂ c₁ c₂ / c_melt :=
        div_lt_div_of_pos_right hgt hcm
      linarith
    exact ⟨hgt, hlt, hdef_lt⟩
  · intro n₁ c₁ c₂ c_melt hn₁ hcm
    have h1 : (0 : ℝ) < (n₁ : ℝ) := Nat.cast_pos.mpr hn₁
    have hmean : twoFactorMean n₁ n₁ c₁ c₂ = (c₁ + c₂) / 2 := by
      unfold twoFactorMean
      rw [Nat.cast_add]
      field_simp [h1.ne']
      ring
    refine ⟨hmean, ?_, ?_⟩
    · intro hge
      rw [hmean]
      unfold coherenceDeficit
      have hdiv : 1 ≤ ((c₁ + c₂) / 2) / c_melt := (one_le_div hcm).mpr (by linarith)
      exact max_eq_left (le_trans (min_le_right _ _) (by linarith))
    · intro hc₁ hc₂_nn hcm_half
      rw [hmean, hc₁]
      have hdiv_ge : 1 / (2 * c_melt) ≤ ((1 + c₂) / 2) / c_melt := by
        have h2cm : 0 < 2 * c_melt := by linarith
        rw [div_div]
        have : 1 ≤ 1 + c₂ := by linarith
        exact div_le_div_of_nonneg_right this h2cm.le
      have hcap_pos : 0 < 1 - 1 / (2 * c_melt) := by
        have hlt1 : 1 / (2 * c_melt) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
        linarith
      have hcap_lt1 : 1 - 1 / (2 * c_melt) < 1 := by
        have hpos : 0 < 1 / (2 * c_melt) := one_div_pos.mpr (by linarith)
        linarith
      refine ⟨?_, hcap_lt1⟩
      unfold coherenceDeficit
      refine max_le hcap_pos.le ?_
      exact le_trans (min_le_right _ _) (by linarith)

/-! ## Theorems 5 & 6: Living `CliffordCLR` Factor Quarantine, Matched-Mean-K Dominance & Majority Inversion -/

/-- Per-edge Free Coherence Capital `f_r(c, K) = c * K - clrCost r K` (riding `JointCoherenceAscent`). -/
def edgeCapital (r c K : ℝ) : ℝ :=
  c * K - clrCost r K

private lemma edgeCapital_lt_of_le_four_div {r c K₀ K₁ : ℝ}
    (hr : 0 < r) (hc : c ≤ 4 / r) (hK₀ : 0 < K₀) (hlt : K₀ < K₁) :
    edgeCapital r c K₁ < edgeCapital r c K₀ := by
  have hderiv : ∀ k ∈ Set.Icc K₀ K₁,
      HasDerivAt (fun s => edgeCapital r c s) (c - clrCostSlope r k) k := by
    intro k hk
    have hkpos : 0 < k := lt_of_lt_of_le hK₀ hk.1
    have h1 : HasDerivAt (fun s => c * s) c k := by
      simpa using (hasDerivAt_id k).const_mul c
    exact h1.sub (clrCost_hasDerivAt r k hkpos)
  have hcont : ContinuousOn (fun s => edgeCapital r c s) (Set.Icc K₀ K₁) :=
    fun k hk => (hderiv k hk).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ_mem, hξ_eq⟩ := exists_hasDerivAt_eq_slope (fun s => edgeCapital r c s)
    (fun s => c - clrCostSlope r s) hlt hcont
    (fun k hk => hderiv k (Set.Ioo_subset_Icc_self hk))
  have hξpos : 0 < ξ := lt_trans hK₀ hξ_mem.1
  have hsl : 4 / r < clrCostSlope r ξ := four_div_lt_clrCostSlope hr hξpos
  have hneg : c - clrCostSlope r ξ < 0 := by linarith
  have hdiff : edgeCapital r c K₁ - edgeCapital r c K₀ = (c - clrCostSlope r ξ) * (K₁ - K₀) := by
    have hne : K₁ - K₀ ≠ 0 := sub_ne_zero.mpr hlt.ne'
    field_simp [hne] at hξ_eq ⊢
    linarith
  have : (c - clrCostSlope r ξ) * (K₁ - K₀) < 0 :=
    mul_neg_of_neg_of_pos hneg (sub_pos.mpr hlt)
  linarith

private lemma edgeCapital_lt_at_clr_eq_of_ne {η r c Kstar K : ℝ}
    (hη : 0 < η) (hr : 0 < r) (hKstar : 0 < Kstar)
    (hzero : clrDrift η r c Kstar = 0) (hK : 0 < K) (hne : K ≠ Kstar) :
    edgeCapital r c K < edgeCapital r c Kstar := by
  have hslope_eq : clrCostSlope r Kstar = c :=
    (clrDrift_eq_zero_iff hη.ne' hr.ne' hKstar).mp hzero
  have hmono : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hderiv : ∀ k ∈ Set.Icc K Kstar,
        HasDerivAt (fun s => edgeCapital r c s) (c - clrCostSlope r k) k := by
      intro k hk
      have hkpos : 0 < k := lt_of_lt_of_le hK hk.1
      have h1 : HasDerivAt (fun s => c * s) c k := by
        simpa using (hasDerivAt_id k).const_mul c
      exact h1.sub (clrCost_hasDerivAt r k hkpos)
    have hcont : ContinuousOn (fun s => edgeCapital r c s) (Set.Icc K Kstar) :=
      fun k hk => (hderiv k hk).continuousAt.continuousWithinAt
    obtain ⟨ξ, hξ_mem, hξ_eq⟩ := exists_hasDerivAt_eq_slope (fun s => edgeCapital r c s)
      (fun s => c - clrCostSlope r s) hlt hcont
      (fun k hk => hderiv k (Set.Ioo_subset_Icc_self hk))
    have hξpos : 0 < ξ := lt_trans hK hξ_mem.1
    have hsl : clrCostSlope r ξ < c := by
      rw [← hslope_eq]; exact hmono hξpos hKstar hξ_mem.2
    have hdiff : edgeCapital r c Kstar - edgeCapital r c K = (c - clrCostSlope r ξ) * (Kstar - K) := by
      have hne' : Kstar - K ≠ 0 := sub_ne_zero.mpr hlt.ne'
      field_simp [hne'] at hξ_eq ⊢; linarith
    have : 0 < (c - clrCostSlope r ξ) * (Kstar - K) :=
      mul_pos (sub_pos.mpr hsl) (sub_pos.mpr hlt)
    linarith
  · have hderiv : ∀ k ∈ Set.Icc Kstar K,
        HasDerivAt (fun s => edgeCapital r c s) (c - clrCostSlope r k) k := by
      intro k hk
      have hkpos : 0 < k := lt_of_lt_of_le hKstar hk.1
      have h1 : HasDerivAt (fun s => c * s) c k := by
        simpa using (hasDerivAt_id k).const_mul c
      exact h1.sub (clrCost_hasDerivAt r k hkpos)
    have hcont : ContinuousOn (fun s => edgeCapital r c s) (Set.Icc Kstar K) :=
      fun k hk => (hderiv k hk).continuousAt.continuousWithinAt
    obtain ⟨ξ, hξ_mem, hξ_eq⟩ := exists_hasDerivAt_eq_slope (fun s => edgeCapital r c s)
      (fun s => c - clrCostSlope r s) hgt hcont
      (fun k hk => hderiv k (Set.Ioo_subset_Icc_self hk))
    have hξpos : 0 < ξ := lt_trans hKstar hξ_mem.1
    have hsl : c < clrCostSlope r ξ := by
      rw [← hslope_eq]; exact hmono hKstar hξpos hξ_mem.1
    have hdiff : edgeCapital r c K - edgeCapital r c Kstar = (c - clrCostSlope r ξ) * (K - Kstar) := by
      have hne' : K - Kstar ≠ 0 := sub_ne_zero.mpr hgt.ne'
      field_simp [hne'] at hξ_eq ⊢; linarith
    have : (c - clrCostSlope r ξ) * (K - Kstar) < 0 :=
      mul_neg_of_neg_of_pos (sub_neg.mpr hsl) (sub_pos.mpr hgt)
    linarith

private lemma edgeCapital_le_at_clr_eq {η r c Kstar K : ℝ}
    (hη : 0 < η) (hr : 0 < r) (hKstar : 0 < Kstar)
    (hzero : clrDrift η r c Kstar = 0) (hK : 0 < K) :
    edgeCapital r c K ≤ edgeCapital r c Kstar := by
  by_cases h : K = Kstar
  · rw [h]
  · exact (edgeCapital_lt_at_clr_eq_of_ne hη hr hKstar hzero hK h).le

/-- **Theorem 5 — Living `CliffordCLR` Selective Factor Quarantine Dominance (Including Oracle-Matched Mean-K):**
Directly riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`:
On a structure-preserving partially poisoned stream with `n₁` coherent preserved Factor-1 edges
(`c₁ > 4/r`, equilibrium `K₁* > 0`) and `n₂ > 0` poisoned Factor-2 edges (`c₂ ≤ 4/r`, melted
coupling `0 < K_melt < K₁*`):
1. **Strict dominance over ANY uniform frozen coupling `K_f > K_melt`:**
   `(n₁ : ℝ) * edgeCapital r c₁ K_f + (n₂ : ℝ) * edgeCapital r c₂ K_f < (n₁ : ℝ) * edgeCapital r c₁ K₁* + (n₂ : ℝ) * edgeCapital r c₂ K_melt`.
2. **Strict dominance over the oracle-matched mean coupling `K_mean = (n₁ K₁* + n₂ K_melt) / (n₁ + n₂)`:**
   Whenever `n₁ > 0` and `n₂ > 0`, `K_melt < K_mean < K₁*`, so BOTH preserved and poisoned factor
   terms strictly lose under uniform `K_mean` (`edgeCapital r c₁ K_mean < edgeCapital r c₁ K₁*`
   AND `edgeCapital r c₂ K_mean < edgeCapital r c₂ K_melt`), strictly lowering total Free Coherence Capital! -/
theorem factor_quarantine_clr_dominance
    {η r : ℝ} (hη : 0 < η) (hr : 0 < r) :
    (∀ (c₁ c₂ K₁star K_melt K_f : ℝ) (n₁ n₂ : ℕ),
      4 / r < c₁ → c₂ ≤ 4 / r →
      0 < K₁star → clrDrift η r c₁ K₁star = 0 →
      0 < K_melt → K_melt < K_f → 0 < n₂ →
      (n₁ : ℝ) * edgeCapital r c₁ K_f + (n₂ : ℝ) * edgeCapital r c₂ K_f <
      (n₁ : ℝ) * edgeCapital r c₁ K₁star + (n₂ : ℝ) * edgeCapital r c₂ K_melt) ∧
    (∀ (c₁ c₂ K₁star K_melt : ℝ) (n₁ n₂ : ℕ),
      4 / r < c₁ → c₂ ≤ 4 / r →
      0 < K₁star → clrDrift η r c₁ K₁star = 0 →
      0 < K_melt → K_melt < K₁star → 0 < n₁ → 0 < n₂ →
      let K_mean : ℝ := ((n₁ : ℝ) * K₁star + (n₂ : ℝ) * K_melt) / ((n₁ + n₂ : ℕ) : ℝ)
      K_melt < K_mean ∧ K_mean < K₁star ∧
      edgeCapital r c₁ K_mean < edgeCapital r c₁ K₁star ∧
      edgeCapital r c₂ K_mean < edgeCapital r c₂ K_melt ∧
      (n₁ : ℝ) * edgeCapital r c₁ K_mean + (n₂ : ℝ) * edgeCapital r c₂ K_mean <
      (n₁ : ℝ) * edgeCapital r c₁ K₁star + (n₂ : ℝ) * edgeCapital r c₂ K_melt) := by
  refine ⟨?_, ?_⟩
  · intro c₁ c₂ K₁star K_melt K_f n₁ n₂ _hc₁ hc₂ hK₁ hzero hKm hlt hn₂
    have hKf : 0 < K_f := lt_trans hKm hlt
    have h1 : edgeCapital r c₁ K_f ≤ edgeCapital r c₁ K₁star :=
      edgeCapital_le_at_clr_eq hη hr hK₁ hzero hKf
    have h2 : edgeCapital r c₂ K_f < edgeCapital r c₂ K_melt :=
      edgeCapital_lt_of_le_four_div hr hc₂ hKm hlt
    have hn₁_nn : (0 : ℝ) ≤ (n₁ : ℝ) := Nat.cast_nonneg n₁
    have hn₂_pos : (0 : ℝ) < (n₂ : ℝ) := Nat.cast_pos.mpr hn₂
    have ht1 : (n₁ : ℝ) * edgeCapital r c₁ K_f ≤ (n₁ : ℝ) * edgeCapital r c₁ K₁star :=
      mul_le_mul_of_nonneg_left h1 hn₁_nn
    have ht2 : (n₂ : ℝ) * edgeCapital r c₂ K_f < (n₂ : ℝ) * edgeCapital r c₂ K_melt :=
      mul_lt_mul_of_pos_left h2 hn₂_pos
    linarith
  · intro c₁ c₂ K₁star K_melt n₁ n₂ _hc₁ hc₂ hK₁ hzero hKm hKm_lt hn₁ hn₂
    dsimp only
    set K_mean : ℝ := ((n₁ : ℝ) * K₁star + (n₂ : ℝ) * K_melt) / ((n₁ + n₂ : ℕ) : ℝ)
    have hn₁_pos : (0 : ℝ) < (n₁ : ℝ) := Nat.cast_pos.mpr hn₁
    have hn₂_pos : (0 : ℝ) < (n₂ : ℝ) := Nat.cast_pos.mpr hn₂
    have hsum_pos : (0 : ℝ) < ((n₁ + n₂ : ℕ) : ℝ) := by
      rw [Nat.cast_add]; linarith
    have hgt : K_melt < K_mean := by
      dsimp only [K_mean]
      rw [lt_div_iff₀ hsum_pos, Nat.cast_add]
      nlinarith
    have hlt : K_mean < K₁star := by
      dsimp only [K_mean]
      rw [div_lt_iff₀ hsum_pos, Nat.cast_add]
      nlinarith
    have hKmean_pos : 0 < K_mean := lt_trans hKm hgt
    have hc1_lt : edgeCapital r c₁ K_mean < edgeCapital r c₁ K₁star :=
      edgeCapital_lt_at_clr_eq_of_ne hη hr hK₁ hzero hKmean_pos hlt.ne
    have hc2_lt : edgeCapital r c₂ K_mean < edgeCapital r c₂ K_melt :=
      edgeCapital_lt_of_le_four_div hr hc₂ hKm hgt
    have ht1 : (n₁ : ℝ) * edgeCapital r c₁ K_mean < (n₁ : ℝ) * edgeCapital r c₁ K₁star :=
      mul_lt_mul_of_pos_left hc1_lt hn₁_pos
    have ht2 : (n₂ : ℝ) * edgeCapital r c₂ K_mean < (n₂ : ℝ) * edgeCapital r c₂ K_melt :=
      mul_lt_mul_of_pos_left hc2_lt hn₂_pos
    exact ⟨hgt, hlt, hc1_lt, hc2_lt, by linarith⟩

/-- **Theorem 6 — Exact Partial-Factor & Cross-Group Majority Capital Inversion and Coherent Surplus:**
Directly riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`:
1. **Factor-1-independent exact `50%` majority inversion:** With `n₁` preserved Factor-1 edges at
   `(c₁, K₁)`, `n_old` lingering old-law edges, and `n_new` coherent new-law edges (`c_star > 4/r`
   at equilibrium `Kstar`, cross-law misalignment `c_x ≤ 4/r` at `0 < K_melt`), total living Free
   Coherence Capital favors the new law over the old law **if and only if `n_old < n_new`** (and
   setting `n₁ = 0` gives the exact cross-group majority law for non-isomorphic transitions).
2. **Exact linear coherent-vs-incoherent capital surplus:** Replacing `n_new > 0` incoherent edges
   at `(c_x, K_melt)` with `n_new` coherent new-law edges at `(c_star, Kstar)` (holding `n₁` and
   `n_old` fixed) increases Free Coherence Capital by exact positive surplus
   `(n_new : ℝ) * (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt) > 0`. -/
theorem partial_and_cross_group_majority_capital_inversion
    {η r : ℝ} (hη : 0 < η) (hr : 0 < r)
    (c₁ K₁ c_star c_x Kstar K_melt : ℝ) (n₁ n_old n_new : ℕ)
    (hcs : 4 / r < c_star) (hcx : c_x ≤ 4 / r)
    (hKstar : 0 < Kstar) (hzero : clrDrift η r c_star Kstar = 0)
    (hKm : 0 < K_melt) :
    edgeCapital r c_x K_melt < edgeCapital r c_star Kstar ∧
    (((n₁ : ℝ) * edgeCapital r c₁ K₁ +
        (n_old : ℝ) * edgeCapital r c_star Kstar + (n_new : ℝ) * edgeCapital r c_x K_melt <
      (n₁ : ℝ) * edgeCapital r c₁ K₁ +
        (n_new : ℝ) * edgeCapital r c_star Kstar + (n_old : ℝ) * edgeCapital r c_x K_melt) ↔
      n_old < n_new) ∧
    (0 < n_new →
      ((n₁ : ℝ) * edgeCapital r c₁ K₁ + (n_old : ℝ) * edgeCapital r c_x K_melt +
          (n_new : ℝ) * edgeCapital r c_star Kstar) -
      ((n₁ : ℝ) * edgeCapital r c₁ K₁ + (n_old : ℝ) * edgeCapital r c_x K_melt +
          (n_new : ℝ) * edgeCapital r c_x K_melt) =
        (n_new : ℝ) * (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt) ∧
      0 < (n_new : ℝ) * (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt)) := by
  have h1 : edgeCapital r c_x K_melt < edgeCapital r c_star K_melt := by
    unfold edgeCapital
    have hmul : c_x * K_melt < c_star * K_melt :=
      mul_lt_mul_of_pos_right (lt_of_le_of_lt hcx hcs) hKm
    linarith
  have h2 : edgeCapital r c_star K_melt ≤ edgeCapital r c_star Kstar :=
    edgeCapital_le_at_clr_eq hη hr hKstar hzero hKm
  have hgap : 0 < edgeCapital r c_star Kstar - edgeCapital r c_x K_melt := by linarith
  refine ⟨by linarith, ?_, ?_⟩
  · have hrew :
        ((n₁ : ℝ) * edgeCapital r c₁ K₁ +
          (n_new : ℝ) * edgeCapital r c_star Kstar + (n_old : ℝ) * edgeCapital r c_x K_melt) -
        ((n₁ : ℝ) * edgeCapital r c₁ K₁ +
          (n_old : ℝ) * edgeCapital r c_star Kstar + (n_new : ℝ) * edgeCapital r c_x K_melt) =
        ((n_new : ℝ) - (n_old : ℝ)) * (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt) := by
      ring
    constructor
    · intro hF
      have hprod : 0 < ((n_new : ℝ) - (n_old : ℝ)) *
          (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt) := by
        rw [← hrew]; linarith
      have hsub : 0 < (n_new : ℝ) - (n_old : ℝ) := pos_of_mul_pos_left hprod hgap.le
      have hlt_real : (n_old : ℝ) < (n_new : ℝ) := by linarith
      exact Nat.cast_lt.mp hlt_real
    · intro hnat
      have hsub : 0 < (n_new : ℝ) - (n_old : ℝ) := by
        have : (n_old : ℝ) < (n_new : ℝ) := Nat.cast_lt.mpr hnat
        linarith
      have hprod : 0 < ((n_new : ℝ) - (n_old : ℝ)) *
          (edgeCapital r c_star Kstar - edgeCapital r c_x K_melt) :=
        mul_pos hsub hgap
      linarith [hrew, hprod]
  · intro hnnew
    have hpos : (0 : ℝ) < (n_new : ℝ) := Nat.cast_pos.mpr hnnew
    exact ⟨by ring, mul_pos hpos hgap⟩

end

end Platonic.NonAbelianCompactificationAndCrossGroup
