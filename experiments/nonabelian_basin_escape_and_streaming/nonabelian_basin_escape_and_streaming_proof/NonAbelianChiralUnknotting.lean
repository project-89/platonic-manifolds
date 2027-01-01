/-
Formal Companion for Experiment NA-2 (`nonabelian_basin_escape_and_streaming`):
Topological Chiral Unknotting (Extra-Dimensional Kaluza–Klein Lifting on SO(r + k))
& Autonomous Coherence-Thermostat Online Streaming on a Living Non-Abelian Lattice (`dK/dt ≠ 0`).

Imports live Rung-0 Foundation modules (`Bessel`, `CLR`, `SettledLattice`, `JointCoherenceAscent`,
`CliffordMotherPrimitive`) plus `Mathlib`.
Zero `sorry`, zero `admit`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only,
strict `-DwarningAsError=true`.

6 Public Theorems:
1. `so4_isoclinic_chiral_splitting_and_parity_inversion`
2. `extra_dimensional_so_lift_connects_chiral_and_det_sectors`
3. `wilson_plaquette_commutator_energy_gap`
4. `gauge_covariant_spectral_compactification_invariance`
5. `autonomous_thermostat_invariance_and_stability`
6. `streaming_clr_dominance_and_majority_capital_inversion`

HONEST SCOPE (do not round up):
- Exact analytical laws under their stated premises (exact quaternion/matrix algebra, smooth
  SO(5) path connectivity, exact Euclidean/Frobenius inequalities, exact O(r) gauge covariance,
  exact scalar thermostat fixed-point/activation analysis, and exact CliffordCLR Free Coherence
  Capital optimality and majority inversion).
- Floating-point stepping, finite-budget heavy-ball crystallization rates from random starts,
  empirical zero-shot accuracy on sparse/corrupted/shifting streams, and trajectory-level basin
  escape frequencies are empirical claims tested separately in Experiment NA-2.
-/
import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.CliffordMotherPrimitive

set_option linter.unusedVariables.analyzeTactics true

namespace Platonic.NonAbelianChiralUnknotting

open Foundation
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open scoped BigOperators Matrix

noncomputable section

/-! ## Shared Geometric Primitives -/

/-- Standard Euclidean inner product on `Fin r → ℝ`. -/
def dotVec {r : ℕ} (u v : Fin r → ℝ) : ℝ :=
  ∑ i : Fin r, u i * v i

/-- Squared Euclidean norm on `Fin r → ℝ`. -/
def normSqVec {r : ℕ} (u : Fin r → ℝ) : ℝ :=
  dotVec u u

/-- Squared Frobenius norm on `r × r` real matrices. -/
def frobNormSq {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ i : Fin r, ∑ j : Fin r, (A i j) ^ 2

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

private lemma dotVec_mulVec_orth {r : ℕ} {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (u v : Fin r → ℝ) : dotVec (Q *ᵥ u) (Q *ᵥ v) = dotVec u v := by
  have h1 : dotVec (Q *ᵥ u) (Q *ᵥ v) = (Q *ᵥ u) ⬝ᵥ (Q *ᵥ v) := rfl
  have h2 : dotVec u v = u ⬝ᵥ v := rfl
  rw [h1, h2, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec,
      hQ.1, Matrix.one_mulVec]

private lemma normSqVec_mulVec_orth {r : ℕ} {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (u : Fin r → ℝ) : normSqVec (Q *ᵥ u) = normSqVec u :=
  dotVec_mulVec_orth hQ u u

private lemma edgeAlign_gauge_invariant {N M E r : ℕ} (G : GaugeGraph N M E)
    {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) (e : Fin E) :
    edgeAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) e = edgeAlign G V R e := by
  unfold edgeAlign
  have hstep : (Q * R (G.gen e) * Qᵀ) *ᵥ (Q *ᵥ V (G.src e)) = Q *ᵥ (R (G.gen e) *ᵥ V (G.src e)) := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, hQ.1, Matrix.mul_one,
        ← Matrix.mulVec_mulVec]
  rw [hstep, dotVec_mulVec_orth hQ]

/-! ## Theorem 1: `SO(4)` Isoclinic Chiral Splitting & Spatial Parity Inversion -/

/-- Left-isoclinic quaternion multiplication matrix `L(a, b, c, d)` acting on `ℝ⁴ ≅ ℍ`. -/
def leftIsoclinic (a b c d : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![a, -b, -c, -d;
     b,  a, -d,  c;
     c,  d,  a, -b;
     d, -c,  b,  a]

/-- Right-isoclinic quaternion multiplication matrix `R(a, b, c, d)` acting on `ℝ⁴ ≅ ℍ`. -/
def rightIsoclinic (a b c d : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![a, -b, -c, -d;
     b,  a,  d, -c;
     c, -d,  a,  b;
     d,  c, -b,  a]

/-- Spatial parity reflection `H = diag(1, -1, -1, -1)` in `O(4)` (`det H = -1`). -/
def parityRefl4 : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.diagonal ![1, -1, -1, -1]

/-- **Theorem 1 — `SO(4) ≅ (SU(2)_L × SU(2)_R) / ℤ₂` Chiral Splitting & Parity Inversion:**
Explains the exact 4D chiral-locking obstruction observed on composite products `G₁ × G₂`:
1. Every unit-quaternion left- and right-isoclinic matrix lies in `O(4)`.
2. **Opposite chirality commutes identically:** `L(a,b,c,d) * R(p,q,r,s) = R(p,q,r,s) * L(a,b,c,d)`.
3. **Same chirality clashes:** `L(i)` and `L(j)` fail to commute, with exact squared Frobenius
   commutator norm `‖[L(i), L(j)]‖_F² = 16`.
4. **Spatial parity reflection maps Left-chiral identically to Right-chiral:** `parityRefl4` is
   orthogonal with `det = -1`, and `H * L(a,b,c,d) * Hᵀ = R(a,-b,-c,-d)`. -/
theorem so4_isoclinic_chiral_splitting_and_parity_inversion :
    (∀ a b c d : ℝ, a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 = 1 →
      IsOrth (leftIsoclinic a b c d) ∧ IsOrth (rightIsoclinic a b c d)) ∧
    (∀ a b c d p q r s : ℝ,
      leftIsoclinic a b c d * rightIsoclinic p q r s =
      rightIsoclinic p q r s * leftIsoclinic a b c d) ∧
    (leftIsoclinic 0 1 0 0 * leftIsoclinic 0 0 1 0 ≠
      leftIsoclinic 0 0 1 0 * leftIsoclinic 0 1 0 0 ∧
      frobNormSq (leftIsoclinic 0 1 0 0 * leftIsoclinic 0 0 1 0 -
        leftIsoclinic 0 0 1 0 * leftIsoclinic 0 1 0 0) = 16) ∧
    (IsOrth parityRefl4 ∧ Matrix.det parityRefl4 = -1 ∧
      ∀ a b c d : ℝ,
        parityRefl4 * leftIsoclinic a b c d * parityRefl4ᵀ =
        rightIsoclinic a (-b) (-c) (-d)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a b c d hnorm
    constructor
    · constructor <;>
      · ext i j
        fin_cases i <;> fin_cases j <;>
          simp [leftIsoclinic, Matrix.mul_apply, Fin.sum_univ_four] <;>
          nlinarith
    · constructor <;>
      · ext i j
        fin_cases i <;> fin_cases j <;>
          simp [rightIsoclinic, Matrix.mul_apply, Fin.sum_univ_four] <;>
          nlinarith
  · intro a b c d p q r s
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [leftIsoclinic, rightIsoclinic, Matrix.mul_apply, Fin.sum_univ_four] <;>
      ring
  · constructor
    · intro h
      have h03 := congrFun (congrFun h 0) 3
      simp [leftIsoclinic, Matrix.mul_apply, Fin.sum_univ_four] at h03
      norm_num at h03
    · unfold frobNormSq
      simp [leftIsoclinic, Fin.sum_univ_four]
      norm_num
  · refine ⟨?_, ?_, ?_⟩
    · constructor <;>
      · ext i j
        fin_cases i <;> fin_cases j <;>
          simp [parityRefl4, Matrix.mul_apply, Fin.sum_univ_four]
    · simp [parityRefl4, Matrix.det_diagonal, Fin.prod_univ_four]
    · intro a b c d
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [parityRefl4, leftIsoclinic, rightIsoclinic, Matrix.mul_apply, Fin.sum_univ_four]

/-! ## Theorem 2: Extra-Dimensional `SO(r + 1)` Lift Connects Disconnected Orthogonal & Chiral Sectors -/

/-- Exact determinant-canceling Kaluza–Klein lift `O(r) ↪ SO(r + 1)`:
places `A` in the top-left `r × r` block and `det A` in the extra `(r, r)` coordinate. -/
def liftSO {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) : Matrix (Fin (r + 1)) (Fin (r + 1)) ℝ :=
  Matrix.of fun i j =>
    Fin.lastCases
      (Fin.lastCases (Matrix.det A) (fun _ => 0) j)
      (fun i' => Fin.lastCases 0 (fun j' => A i' j') j)
      i

/-- Smooth path `γ : ℝ → SO(5)` from `I₅` (`t = 0`) to `liftSO parityRefl4 = diag(1,-1,-1,-1,-1)`
(`t = π`), acting by simultaneous planar rotations in coordinates `(1, 2)` and `(3, 4)`. -/
def parityPath5 (t : ℝ) : Matrix (Fin 5) (Fin 5) ℝ :=
  !![1, 0, 0, 0, 0;
     0, Real.cos t, -Real.sin t, 0, 0;
     0, Real.sin t,  Real.cos t, 0, 0;
     0, 0, 0, Real.cos t, -Real.sin t;
     0, 0, 0, Real.sin t,  Real.cos t]

private lemma liftSO_mul {r : ℕ} (A B : Matrix (Fin r) (Fin r) ℝ) :
    liftSO (A * B) = liftSO A * liftSO B := by
  ext i j
  refine Fin.lastCases ?_ ?_ i <;> refine Fin.lastCases ?_ ?_ j
  · simp [liftSO, Matrix.mul_apply, Fin.sum_univ_castSucc, Matrix.det_mul]
  · intro j'
    simp [liftSO, Matrix.mul_apply, Fin.sum_univ_castSucc]
  · intro i'
    simp [liftSO, Matrix.mul_apply, Fin.sum_univ_castSucc]
  · intro i' j'
    simp [liftSO, Matrix.mul_apply, Fin.sum_univ_castSucc]

private lemma liftSO_transpose {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) :
    (liftSO A)ᵀ = liftSO Aᵀ := by
  ext i j
  refine Fin.lastCases ?_ ?_ i <;> refine Fin.lastCases ?_ ?_ j <;>
    simp [liftSO, Matrix.det_transpose]

private lemma liftSO_one {r : ℕ} :
    liftSO (1 : Matrix (Fin r) (Fin r) ℝ) = 1 := by
  ext i j
  refine Fin.lastCases ?_ ?_ i <;> refine Fin.lastCases ?_ ?_ j
  · simp [liftSO]
  · intro j'
    have hne : Fin.last r ≠ j'.castSucc := (Fin.castSucc_ne_last j').symm
    simp [liftSO, Matrix.one_apply, hne]
  · intro i'
    simp [liftSO, Matrix.one_apply, Fin.castSucc_ne_last]
  · intro i' j'
    simp [liftSO, Matrix.one_apply]

private lemma det_liftSO {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) :
    Matrix.det (liftSO A) = (Matrix.det A) ^ 2 := by
  have hrow : ∀ j : Fin (r + 1), j ≠ Fin.last r → liftSO A (Fin.last r) j = 0 := by
    intro j
    refine Fin.lastCases ?_ ?_ j
    · intro hj; exact False.elim (hj rfl)
    · intro j' _; simp [liftSO]
  rw [Matrix.det_succ_row (liftSO A) (Fin.last r)]
  rw [Finset.sum_eq_single (Fin.last r)]
  · have hsign : (-1 : ℝ) ^ ((Fin.last r : ℕ) + (Fin.last r : ℕ)) = 1 := by
      rw [← two_mul, pow_mul]; norm_num
    have hdiag : liftSO A (Fin.last r) (Fin.last r) = Matrix.det A := by simp [liftSO]
    have hsub : (liftSO A).submatrix (Fin.last r).succAbove (Fin.last r).succAbove = A := by
      ext i' j'
      simp [liftSO, Fin.succAbove_last]
    rw [hsign, one_mul, hdiag, hsub, sq]
  · intro j _ hj
    rw [hrow j hj, mul_zero, zero_mul]
  · intro h; exact False.elim (h (Finset.mem_univ _))

private lemma det_parityPath5 (t : ℝ) : Matrix.det (parityPath5 t) = 1 := by
  have hcs : Real.cos t ^ 2 + Real.sin t ^ 2 = 1 := Real.cos_sq_add_sin_sq t
  let C : Matrix (Fin 4) (Fin 4) ℝ :=
    !![Real.cos t, -Real.sin t, 0, 0;
       Real.sin t,  Real.cos t, 0, 0;
       0, 0, Real.cos t, -Real.sin t;
       0, 0, Real.sin t,  Real.cos t]
  let C0 : Matrix (Fin 3) (Fin 3) ℝ :=
    !![Real.cos t, 0, 0;
       0, Real.cos t, -Real.sin t;
       0, Real.sin t,  Real.cos t]
  let C1 : Matrix (Fin 3) (Fin 3) ℝ :=
    !![Real.sin t, 0, 0;
       0, Real.cos t, -Real.sin t;
       0, Real.sin t,  Real.cos t]
  have hP0 : (parityPath5 t).submatrix Fin.succ Fin.succ = C := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [parityPath5, C]
  have hC0 : C.submatrix (0 : Fin 4).succAbove (0 : Fin 4).succAbove = C0 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [C, C0]
  have hC1 : C.submatrix (0 : Fin 4).succAbove (1 : Fin 4).succAbove = C1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [C, C1, Fin.succAbove]
  have hdetP : Matrix.det (parityPath5 t) = Matrix.det C := by
    rw [Matrix.det_succ_row_zero, Fin.sum_univ_five]
    simp [parityPath5]
    change ((parityPath5 t).submatrix Fin.succ Fin.succ).det = C.det
    rw [hP0]
  have hdetC : Matrix.det C = (Real.cos t ^ 2 + Real.sin t ^ 2) ^ 2 := by
    have hrow : Matrix.det C =
        Real.cos t * Matrix.det (C.submatrix (0 : Fin 4).succAbove (0 : Fin 4).succAbove) -
        (-Real.sin t) * Matrix.det (C.submatrix (0 : Fin 4).succAbove (1 : Fin 4).succAbove) := by
      rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
      simp [C]
    rw [hrow, hC0, hC1, Matrix.det_fin_three, Matrix.det_fin_three]
    simp [C0, C1]
    nlinarith [hcs]
  rw [hdetP, hdetC, hcs]
  norm_num

/-- **Theorem 2 — Extra-Dimensional `SO(r + 1)` Lift Unknots Both Determinant & `SO(4)` Chiral Sectors:**
1. `liftSO : O(r) → SO(r + 1)` is an exact group homomorphism sending EVERY orthogonal matrix
   (both `det = +1` and `det = -1`) strictly into `SO(r + 1)` (`det = +1`).
2. `parityPath5 : ℝ → SO(5)` is continuous, stays strictly inside `SO(5)` for all `t ∈ ℝ`,
   satisfies `parityPath5 0 = 1` and `parityPath5 π = liftSO parityRefl4`.
3. Consequently, for EVERY unit-quaternion left-isoclinic rotation `L(a,b,c,d)`, the continuous
   conjugation path `γ_q(t) = parityPath5 t * liftSO (L(a,b,c,d)) * (parityPath5 t)ᵀ` connects
   Left-chiral `liftSO (L(a,b,c,d))` (`t = 0`) smoothly to Right-chiral
   `liftSO (R(a,-b,-c,-d))` (`t = π`) strictly inside `SO(5)`! -/
theorem extra_dimensional_so_lift_connects_chiral_and_det_sectors :
    (∀ {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ), IsOrth A →
      IsOrth (liftSO A) ∧ Matrix.det (liftSO A) = 1) ∧
    (∀ {r : ℕ} (A B : Matrix (Fin r) (Fin r) ℝ),
      liftSO (A * B) = liftSO A * liftSO B) ∧
    (Continuous parityPath5 ∧
      (∀ t : ℝ, IsOrth (parityPath5 t) ∧ Matrix.det (parityPath5 t) = 1) ∧
      parityPath5 0 = 1 ∧
      parityPath5 Real.pi = liftSO parityRefl4) ∧
    (∀ a b c d : ℝ, a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 = 1 →
      let path : ℝ → Matrix (Fin 5) (Fin 5) ℝ :=
        fun t => parityPath5 t * liftSO (leftIsoclinic a b c d) * (parityPath5 t)ᵀ
      Continuous path ∧
      (∀ t : ℝ, IsOrth (path t) ∧ Matrix.det (path t) = 1) ∧
      path 0 = liftSO (leftIsoclinic a b c d) ∧
      path Real.pi = liftSO (rightIsoclinic a (-b) (-c) (-d))) := by
  have hdet_sq_one : ∀ {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ), IsOrth A → (Matrix.det A) ^ 2 = 1 := by
    intro r A hA
    have h1 := congrArg Matrix.det hA.1
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h1
    nlinarith
  have hlift_orth : ∀ {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ), IsOrth A →
      IsOrth (liftSO A) ∧ Matrix.det (liftSO A) = 1 := by
    intro r A hA
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · rw [liftSO_transpose, ← liftSO_mul, hA.1, liftSO_one]
    · rw [liftSO_transpose, ← liftSO_mul, hA.2, liftSO_one]
    · rw [det_liftSO, hdet_sq_one A hA]
  have hpath_cont : Continuous parityPath5 := by
    refine continuous_pi fun i => continuous_pi fun j => ?_
    fin_cases i <;> fin_cases j <;>
      simp [parityPath5] <;>
      fun_prop
  have hpath_orth : ∀ t : ℝ, IsOrth (parityPath5 t) ∧ Matrix.det (parityPath5 t) = 1 := by
    intro t
    have hcs : Real.cos t ^ 2 + Real.sin t ^ 2 = 1 := Real.cos_sq_add_sin_sq t
    refine ⟨⟨?_, ?_⟩, det_parityPath5 t⟩
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [parityPath5, Matrix.mul_apply, Fin.sum_univ_five] <;>
        nlinarith [hcs]
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [parityPath5, Matrix.mul_apply, Fin.sum_univ_five] <;>
        nlinarith [hcs]
  have hpath_0 : parityPath5 0 = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [parityPath5]
  have hpath_pi : parityPath5 Real.pi = liftSO parityRefl4 := by
    have hdetH : Matrix.det parityRefl4 = -1 := by
      simp [parityRefl4, Matrix.det_diagonal, Fin.prod_univ_four]
    ext i j
    refine Fin.lastCases ?_ ?_ i <;> refine Fin.lastCases ?_ ?_ j
    · simp only [liftSO, Matrix.of_apply, Fin.lastCases_last, hdetH]
      simp [parityPath5]
    · intro j'
      simp only [liftSO, Matrix.of_apply, Fin.lastCases_last, Fin.lastCases_castSucc]
      fin_cases j' <;> simp [parityPath5]
    · intro i'
      simp only [liftSO, Matrix.of_apply, Fin.lastCases_last, Fin.lastCases_castSucc]
      fin_cases i' <;> simp [parityPath5]
    · intro i' j'
      simp only [liftSO, Matrix.of_apply, Fin.lastCases_castSucc]
      fin_cases i' <;> fin_cases j' <;> simp [parityPath5, parityRefl4]
  refine ⟨fun A hA => hlift_orth A hA, fun A B => liftSO_mul A B,
          ⟨hpath_cont, hpath_orth, hpath_0, hpath_pi⟩, ?_⟩
  intro a b c d hnorm
  have hL_orth : IsOrth (leftIsoclinic a b c d) :=
    (so4_isoclinic_chiral_splitting_and_parity_inversion.1 a b c d hnorm).1
  have hLiftL := hlift_orth (leftIsoclinic a b c d) hL_orth
  have hH_conj := so4_isoclinic_chiral_splitting_and_parity_inversion.2.2.2.2.2 a b c d
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · have htr : Continuous (fun t => (parityPath5 t)ᵀ) := by
      refine continuous_pi fun i => continuous_pi fun j => ?_
      exact (continuous_apply i).comp ((continuous_apply j).comp hpath_cont)
    exact (hpath_cont.mul continuous_const).mul htr
  · intro t
    have hP := hpath_orth t
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · calc
        (parityPath5 t * liftSO (leftIsoclinic a b c d) * (parityPath5 t)ᵀ)ᵀ *
            (parityPath5 t * liftSO (leftIsoclinic a b c d) * (parityPath5 t)ᵀ)
            = parityPath5 t * ((liftSO (leftIsoclinic a b c d))ᵀ *
              (((parityPath5 t)ᵀ * parityPath5 t) * liftSO (leftIsoclinic a b c d))) *
              (parityPath5 t)ᵀ := by
                simp [Matrix.transpose_mul, Matrix.mul_assoc]
        _ = parityPath5 t * ((liftSO (leftIsoclinic a b c d))ᵀ * liftSO (leftIsoclinic a b c d)) *
              (parityPath5 t)ᵀ := by
                rw [hP.1.1, Matrix.one_mul]
        _ = parityPath5 t * (parityPath5 t)ᵀ := by
                rw [hLiftL.1.1, Matrix.mul_one]
        _ = 1 := hP.1.2
    · calc
        (parityPath5 t * liftSO (leftIsoclinic a b c d) * (parityPath5 t)ᵀ) *
            (parityPath5 t * liftSO (leftIsoclinic a b c d) * (parityPath5 t)ᵀ)ᵀ
            = parityPath5 t * (liftSO (leftIsoclinic a b c d) *
              (((parityPath5 t)ᵀ * parityPath5 t) * (liftSO (leftIsoclinic a b c d))ᵀ)) *
              (parityPath5 t)ᵀ := by
                simp [Matrix.transpose_mul, Matrix.mul_assoc]
        _ = parityPath5 t * (liftSO (leftIsoclinic a b c d) * (liftSO (leftIsoclinic a b c d))ᵀ) *
              (parityPath5 t)ᵀ := by
                rw [hP.1.1, Matrix.one_mul]
        _ = parityPath5 t * (parityPath5 t)ᵀ := by
                rw [hLiftL.1.2, Matrix.mul_one]
        _ = 1 := hP.1.2
    · rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, hP.2, hLiftL.2]; ring
  · rw [hpath_0, Matrix.transpose_one, Matrix.one_mul, Matrix.mul_one]
  · rw [hpath_pi, liftSO_transpose, ← liftSO_mul, ← liftSO_mul, hH_conj]

/-! ## Theorem 3: Exact Wilson-Plaquette Commutator Energy Gap -/

/-- **Theorem 3 — Exact Quadratic Wilson-Plaquette Commutator Energy Gap:**
For any commuting square of unit-sphere states `v₀, v₁, v₂, v₃ ∈ S^{r-1}` and orthogonal rotors
`R₁, R₂ ∈ O(r)`, any nonzero cross-factor commutator defect `‖(R₂ R₁ - R₁ R₂) v₀‖²` enforces a
strictly positive alignment defect across the four plaquette edges:
`‖(R₂ R₁ - R₁ R₂) v₀‖² ≤ 8 * ((1 - c₁) + (1 - c₂) + (1 - c₃) + (1 - c₄))`. -/
theorem wilson_plaquette_commutator_energy_gap {r : ℕ}
    (R₁ R₂ : Matrix (Fin r) (Fin r) ℝ) (hR₁ : IsOrth R₁) (hR₂ : IsOrth R₂)
    (v₀ v₁ v₂ v₃ : Fin r → ℝ)
    (hv₀ : normSqVec v₀ = 1) (hv₁ : normSqVec v₁ = 1)
    (hv₂ : normSqVec v₂ = 1) (hv₃ : normSqVec v₃ = 1) :
    normSqVec ((R₂ * R₁ - R₁ * R₂) *ᵥ v₀) ≤
      8 * ((1 - dotVec v₁ (R₁ *ᵥ v₀)) +
           (1 - dotVec v₃ (R₂ *ᵥ v₁)) +
           (1 - dotVec v₂ (R₂ *ᵥ v₀)) +
           (1 - dotVec v₃ (R₁ *ᵥ v₂))) := by
  let e₁ : Fin r → ℝ := R₁ *ᵥ v₀ - v₁
  let e₂ : Fin r → ℝ := R₂ *ᵥ v₁ - v₃
  let e₃ : Fin r → ℝ := R₂ *ᵥ v₀ - v₂
  let e₄ : Fin r → ℝ := R₁ *ᵥ v₂ - v₃
  have hdecomp : (R₂ * R₁ - R₁ * R₂) *ᵥ v₀ =
      (R₂ *ᵥ e₁) + e₂ - (R₁ *ᵥ e₃) - e₄ := by
    ext i
    simp only [e₁, e₂, e₃, e₄, Matrix.sub_mulVec, Matrix.mulVec_sub, Matrix.mulVec_mulVec,
      Pi.add_apply, Pi.sub_apply]
    ring
  -- Pointwise Cauchy-Schwarz: (a + b - c - d)^2 ≤ 4 (a^2 + b^2 + c^2 + d^2)
  have hcs : normSqVec ((R₂ * R₁ - R₁ * R₂) *ᵥ v₀) ≤
      4 * (normSqVec (R₂ *ᵥ e₁) + normSqVec e₂ + normSqVec (R₁ *ᵥ e₃) + normSqVec e₄) := by
    rw [hdecomp]
    unfold normSqVec dotVec
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    simp only [Pi.add_apply, Pi.sub_apply]
    nlinarith [sq_nonneg ((R₂ *ᵥ e₁) i - e₂ i),
               sq_nonneg ((R₂ *ᵥ e₁) i + (R₁ *ᵥ e₃) i),
               sq_nonneg ((R₂ *ᵥ e₁) i + e₄ i),
               sq_nonneg (e₂ i + (R₁ *ᵥ e₃) i),
               sq_nonneg (e₂ i + e₄ i),
               sq_nonneg ((R₁ *ᵥ e₃) i - e₄ i)]
  have hnorm_sub : ∀ (u w : Fin r → ℝ), normSqVec u = 1 → normSqVec w = 1 →
      normSqVec (u - w) = 2 * (1 - dotVec w u) := by
    intro u w hu hw
    unfold normSqVec dotVec at hu hw ⊢
    have h1 : ∑ i : Fin r, (u i - w i) * (u i - w i) =
        (∑ i : Fin r, u i * u i) - 2 * (∑ i : Fin r, w i * u i) + ∑ i : Fin r, w i * w i := by
      have hterm : ∀ i : Fin r,
          (u i - w i) * (u i - w i) = u i * u i - 2 * (w i * u i) + w i * w i := fun i => by ring
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp only [Pi.sub_apply]
    rw [h1, hu, hw]
    ring
  have he1 : normSqVec (R₂ *ᵥ e₁) = 2 * (1 - dotVec v₁ (R₁ *ᵥ v₀)) := by
    rw [normSqVec_mulVec_orth hR₂]
    exact hnorm_sub (R₁ *ᵥ v₀) v₁ (by rw [normSqVec_mulVec_orth hR₁, hv₀]) hv₁
  have he2 : normSqVec e₂ = 2 * (1 - dotVec v₃ (R₂ *ᵥ v₁)) :=
    hnorm_sub (R₂ *ᵥ v₁) v₃ (by rw [normSqVec_mulVec_orth hR₂, hv₁]) hv₃
  have he3 : normSqVec (R₁ *ᵥ e₃) = 2 * (1 - dotVec v₂ (R₂ *ᵥ v₀)) := by
    rw [normSqVec_mulVec_orth hR₁]
    exact hnorm_sub (R₂ *ᵥ v₀) v₂ (by rw [normSqVec_mulVec_orth hR₂, hv₀]) hv₂
  have he4 : normSqVec e₄ = 2 * (1 - dotVec v₃ (R₁ *ᵥ v₂)) :=
    hnorm_sub (R₁ *ᵥ v₂) v₃ (by rw [normSqVec_mulVec_orth hR₁, hv₂]) hv₃
  linarith

/-! ## Theorem 4: Gauge-Covariant Spectral Compactification Invariance -/

/-- State covariance operator `C(V) = ∑_x v_x v_xᵀ` in `ℝ^{r × r}`. -/
def stateCov {N r : ℕ} (V : Fin N → (Fin r → ℝ)) : Matrix (Fin r) (Fin r) ℝ :=
  Matrix.of fun i j => ∑ x : Fin N, V x i * V x j

/-- Confining energy of states inside a trailing orthonormal subspace `Q_tail : ℝ^{r × k}`. -/
def tailEnergy {N r k : ℕ} (Q_tail : Matrix (Fin r) (Fin k) ℝ)
    (V : Fin N → (Fin r → ℝ)) : ℝ :=
  ∑ x : Fin N, normSqVec (Q_tailᵀ *ᵥ V x)

/-- **Theorem 4 — Exact Global `O(r_lift)` Gauge Covariance of Kaluza–Klein Compactification:**
Under ANY global orthogonal gauge transformation `Q ∈ O(r_lift)` (both `det = +1` and `det = -1`):
1. The state covariance matrix transforms covariantly: `C(Q V) = Q * C(V) * Qᵀ`.
2. Projecting rotated states `Q V` onto the rotated principal basis `Q * Q_sub` yields the EXACT
   same compactified coordinates `(Q * Q_sub)ᵀ *ᵥ (Q *ᵥ V x) = Q_subᵀ *ᵥ V x`.
3. Projecting rotated rotors `Q R_g Qᵀ` onto `Q * Q_sub` yields the EXACT same compressed
   operator `(Q * Q_sub)ᵀ * (Q * R_g * Qᵀ) * (Q * Q_sub) = Q_subᵀ * R_g * Q_sub`.
4. The trailing-subspace confining energy is strictly invariant: `tailEnergy (Q * Q_tail) (Q V) = tailEnergy Q_tail V`. -/
theorem gauge_covariant_spectral_compactification_invariance
    {N r r_sub k : ℕ} {Q : Matrix (Fin r) (Fin r) ℝ} (hQ : IsOrth Q)
    (V : Fin N → (Fin r → ℝ)) (R : Matrix (Fin r) (Fin r) ℝ)
    (Q_sub : Matrix (Fin r) (Fin r_sub) ℝ) (Q_tail : Matrix (Fin r) (Fin k) ℝ) :
    stateCov (fun x => Q *ᵥ V x) = Q * stateCov V * Qᵀ ∧
    (∀ x : Fin N, (Q * Q_sub)ᵀ *ᵥ (Q *ᵥ V x) = Q_subᵀ *ᵥ V x) ∧
    (Q * Q_sub)ᵀ * (Q * R * Qᵀ) * (Q * Q_sub) = Q_subᵀ * R * Q_sub ∧
    tailEnergy (Q * Q_tail) (fun x => Q *ᵥ V x) = tailEnergy Q_tail V := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j
    simp only [stateCov, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct]
    calc
      ∑ x : Fin N, (∑ a : Fin r, Q i a * V x a) * (∑ b : Fin r, Q j b * V x b)
          = ∑ x : Fin N, ∑ a : Fin r, ∑ b : Fin r, Q i a * V x a * (Q j b * V x b) := by
              refine Finset.sum_congr rfl fun x _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _
      _ = ∑ a : Fin r, ∑ b : Fin r, ∑ x : Fin N, Q i a * V x a * (Q j b * V x b) := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ b : Fin r, (∑ a : Fin r, Q i a * (∑ x : Fin N, V x a * V x b)) * Q j b := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun b _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.mul_sum, Finset.sum_mul]
              refine Finset.sum_congr rfl fun x _ => by ring
  · intro x
    rw [Matrix.transpose_mul, Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ.1, Matrix.mul_one]
  · calc
      (Q * Q_sub)ᵀ * (Q * R * Qᵀ) * (Q * Q_sub)
          = Q_subᵀ * ((Qᵀ * Q) * R * (Qᵀ * Q)) * Q_sub := by
              simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Q_subᵀ * R * Q_sub := by
              rw [hQ.1, Matrix.one_mul, Matrix.mul_one]
  · unfold tailEnergy
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Matrix.transpose_mul, Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ.1, Matrix.mul_one]

/-! ## Theorem 5: Autonomous Coherence-Thermostat Gauge Invariance & Stability–Plasticity -/

/-- Instantaneous global mean gauge alignment `c̄(V, R) = (1 / E) ∑_e c_e`. -/
def meanAlign {N M E r : ℕ} (G : GaugeGraph N M E)
    (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  (∑ e : Fin E, edgeAlign G V R e) / (E : ℝ)

/-- Autonomous coherence deficit `φ(c̄) = clamp(1 - c̄ / c_melt, 0, 1)`. -/
def coherenceDeficit (c_melt c_bar : ℝ) : ℝ :=
  max 0 (min 1 (1 - c_bar / c_melt))

/-- One step of the autonomous first-order thermostat ODE `θ' = θ + (φ(c̄) - θ) / τ`. -/
def thermoStep (c_melt tau_heat tau_cool theta c_bar : ℝ) : ℝ :=
  let phi := coherenceDeficit c_melt c_bar
  let tau := if phi > theta then tau_heat else tau_cool
  theta + (phi - theta) / tau

/-- **Theorem 5 — Autonomous Coherence-Thermostat Gauge Invariance, Quiescence, & Crisis Activation:**
Proves the exact stability–plasticity bifurcation of the clock-free, detector-free thermostat:
1. **Exact `O(r)` gauge invariance (`det = ±1`):** `meanAlign`, `coherenceDeficit`, and `thermoStep`
   are strictly invariant under arbitrary global orthogonal rotations `V ↦ Q V`, `R ↦ Q R Qᵀ`.
2. **Dead-zone quiescence (minority-poisoning stability):** Whenever `0 < c_melt` and
   `c_melt ≤ c_bar`, `coherenceDeficit c_melt c_bar = 0`; `θ = 0` is an exact fixed point; and for
   any `θ ∈ [0, 1]` and `1 ≤ τ_cool`, `thermoStep` contracts strictly to `(1 - 1 / τ_cool) * θ`
   remaining in `[0, θ]`.
3. **Autonomous crisis activation (coherent law-shift plasticity):** Whenever `0 < c_melt`,
   `c_bar < c_melt`, and `1 ≤ τ_heat`, `0 < coherenceDeficit c_melt c_bar ≤ 1`, and starting from
   the cold crystal `θ = 0`, `0 < thermoStep c_melt tau_heat tau_cool 0 c_bar ≤ 1` strictly wakes up! -/
theorem autonomous_thermostat_invariance_and_stability :
    (∀ {N M E r : ℕ} (G : GaugeGraph N M E) {Q : Matrix (Fin r) (Fin r) ℝ} (_hQ : IsOrth Q)
      (V : Fin N → (Fin r → ℝ)) (R : Fin M → Matrix (Fin r) (Fin r) ℝ)
      (c_melt tau_heat tau_cool theta : ℝ),
      meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) = meanAlign G V R ∧
      thermoStep c_melt tau_heat tau_cool theta
          (meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ)) =
        thermoStep c_melt tau_heat tau_cool theta (meanAlign G V R)) ∧
    (∀ c_melt tau_heat tau_cool theta c_bar : ℝ,
      0 < c_melt → c_melt ≤ c_bar → 1 ≤ tau_cool → 0 ≤ theta → theta ≤ 1 →
      coherenceDeficit c_melt c_bar = 0 ∧
      thermoStep c_melt tau_heat tau_cool 0 c_bar = 0 ∧
      thermoStep c_melt tau_heat tau_cool theta c_bar = (1 - 1 / tau_cool) * theta ∧
      0 ≤ thermoStep c_melt tau_heat tau_cool theta c_bar ∧
      thermoStep c_melt tau_heat tau_cool theta c_bar ≤ theta) ∧
    (∀ c_melt tau_heat tau_cool c_bar : ℝ,
      0 < c_melt → c_bar < c_melt → 1 ≤ tau_heat →
      0 < coherenceDeficit c_melt c_bar ∧
      coherenceDeficit c_melt c_bar ≤ 1 ∧
      0 < thermoStep c_melt tau_heat tau_cool 0 c_bar ∧
      thermoStep c_melt tau_heat tau_cool 0 c_bar ≤ 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro N M E r G Q hQ V R c_melt tau_heat tau_cool theta
    have hm : meanAlign G (fun x => Q *ᵥ V x) (fun g => Q * R g * Qᵀ) = meanAlign G V R := by
      unfold meanAlign
      congr 1
      refine Finset.sum_congr rfl fun e _ => edgeAlign_gauge_invariant G hQ V R e
    exact ⟨hm, by rw [hm]⟩
  · intro c_melt tau_heat tau_cool theta c_bar hcm hge htau hth0 _hth1
    have hdiv : 1 ≤ c_bar / c_melt := (one_le_div hcm).mpr hge
    have hphi : coherenceDeficit c_melt c_bar = 0 := by
      unfold coherenceDeficit
      have hle : min 1 (1 - c_bar / c_melt) ≤ 0 := le_trans (min_le_right _ _) (by linarith)
      exact max_eq_left hle
    have htau_pos : 0 < tau_cool := by linarith
    have h0 : thermoStep c_melt tau_heat tau_cool 0 c_bar = 0 := by
      unfold thermoStep
      rw [hphi]
      simp
    have hstep : thermoStep c_melt tau_heat tau_cool theta c_bar = (1 - 1 / tau_cool) * theta := by
      unfold thermoStep
      rw [hphi]
      have hnot : ¬ (0 : ℝ) > theta := not_lt.mpr hth0
      simp only [hnot, ite_false]
      field_simp [htau_pos.ne']
      ring
    have hfac_nonneg : 0 ≤ 1 - 1 / tau_cool := by
      have : 1 / tau_cool ≤ 1 := (div_le_one htau_pos).mpr htau
      linarith
    have hfac_le : 1 - 1 / tau_cool ≤ 1 := by
      have : 0 < 1 / tau_cool := one_div_pos.mpr htau_pos
      linarith
    refine ⟨hphi, h0, hstep, ?_, ?_⟩
    · rw [hstep]; exact mul_nonneg hfac_nonneg hth0
    · rw [hstep]; nlinarith
  · intro c_melt tau_heat tau_cool c_bar hcm hlt htau
    have hdiv : c_bar / c_melt < 1 := (div_lt_one hcm).mpr hlt
    have hpos_sub : 0 < 1 - c_bar / c_melt := by linarith
    have hphi_pos : 0 < coherenceDeficit c_melt c_bar := by
      unfold coherenceDeficit
      exact lt_max_of_lt_right (lt_min zero_lt_one hpos_sub)
    have hphi_le : coherenceDeficit c_melt c_bar ≤ 1 := by
      unfold coherenceDeficit
      exact max_le (by norm_num) (min_le_left _ _)
    have htau_pos : 0 < tau_heat := by linarith
    have hstep_eq : thermoStep c_melt tau_heat tau_cool 0 c_bar =
        coherenceDeficit c_melt c_bar / tau_heat := by
      unfold thermoStep
      have hgt : coherenceDeficit c_melt c_bar > 0 := hphi_pos
      simp only [hgt, ite_true, sub_zero, zero_add]
    refine ⟨hphi_pos, hphi_le, ?_, ?_⟩
    · rw [hstep_eq]; exact div_pos hphi_pos htau_pos
    · rw [hstep_eq]; exact (div_le_one htau_pos).mpr (le_trans hphi_le htau)

/-! ## Theorem 6: Streaming `CliffordCLR` Dominance & Exact 50% Majority Capital Inversion -/

/-- Per-edge Free Coherence Capital `f_r(c, K) = c * K - clrCost r K`. -/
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

private lemma edgeCapital_le_at_clr_eq {η r c Kstar K : ℝ}
    (hη : 0 < η) (hr : 0 < r) (hKstar : 0 < Kstar)
    (hzero : clrDrift η r c Kstar = 0) (hK : 0 < K) :
    edgeCapital r c K ≤ edgeCapital r c Kstar := by
  have hslope_eq : clrCostSlope r Kstar = c :=
    (clrDrift_eq_zero_iff hη.ne' hr.ne' hKstar).mp hzero
  have hmono : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr
  rcases lt_trichotomy K Kstar with hlt | rfl | hgt
  · -- Case K < Kstar: derivative c - clrCostSlope r ξ > 0 on (K, Kstar)
    have hderiv : ∀ k ∈ Set.Icc K Kstar,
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
      have hne : Kstar - K ≠ 0 := sub_ne_zero.mpr hlt.ne'
      field_simp [hne] at hξ_eq ⊢; linarith
    have : 0 < (c - clrCostSlope r ξ) * (Kstar - K) :=
      mul_pos (sub_pos.mpr hsl) (sub_pos.mpr hlt)
    linarith
  · exact le_rfl
  · -- Case Kstar < K: derivative c - clrCostSlope r ξ < 0 on (Kstar, K)
    have hderiv : ∀ k ∈ Set.Icc Kstar K,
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
      have hne : K - Kstar ≠ 0 := sub_ne_zero.mpr hgt.ne'
      field_simp [hne] at hξ_eq ⊢; linarith
    have : (c - clrCostSlope r ξ) * (K - Kstar) < 0 :=
      mul_neg_of_neg_of_pos (sub_neg.mpr hsl) (sub_pos.mpr hgt)
    linarith

/-- **Theorem 6 — Streaming `CliffordCLR` Dominance & Exact 50% Majority Capital Inversion:**
Directly riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`:
1. **Strict living-over-frozen dominance under minority poisoning:** On any mixed stream window
   with `n_clean ≥ 0` coherent edges (`c_clean > 4/r`) and `n_bad > 0` misaligned edges
   (`c_bad ≤ 4/r`), the living `CliffordCLR` profile `(K*, K_melt)` with `0 < K_melt < K_f`
   strictly outperforms ANY uniform frozen coupling `K_f > 0` on total Free Coherence Capital.
2. **Exact 50% majority coherent law-shift inversion:** When `n_old` old-law edges and `n_new`
   new-law edges coexist with identical coherent quality `c* > 4/r` (equilibrium `K*`) and
   cross-law misalignment `c_x ≤ 4/r` (melted coupling `0 < K_melt < K*`), the coherent-vs-melted
   per-edge surplus is strictly positive, and total living Free Coherence Capital strictly favors
   the new coherent law over the old law **if and only if `n_new > n_old`** (exact 50% threshold!). -/
theorem streaming_clr_dominance_and_majority_capital_inversion
    {η r : ℝ} (hη : 0 < η) (hr : 0 < r) :
    (∀ (c_clean c_bad Kstar K_melt K_f : ℝ) (n_clean n_bad : ℕ),
      4 / r < c_clean → c_bad ≤ 4 / r →
      0 < Kstar → clrDrift η r c_clean Kstar = 0 →
      0 < K_melt → K_melt < K_f → 0 < n_bad →
      (n_clean : ℝ) * edgeCapital r c_clean K_f + (n_bad : ℝ) * edgeCapital r c_bad K_f <
      (n_clean : ℝ) * edgeCapital r c_clean Kstar + (n_bad : ℝ) * edgeCapital r c_bad K_melt) ∧
    (∀ (c_star c_x Kstar K_melt : ℝ) (n_old n_new : ℕ),
      4 / r < c_star → c_x ≤ 4 / r →
      0 < Kstar → clrDrift η r c_star Kstar = 0 →
      0 < K_melt →
      edgeCapital r c_x K_melt < edgeCapital r c_star Kstar ∧
      ((n_old : ℝ) * edgeCapital r c_star Kstar + (n_new : ℝ) * edgeCapital r c_x K_melt <
       (n_new : ℝ) * edgeCapital r c_star Kstar + (n_old : ℝ) * edgeCapital r c_x K_melt ↔
       n_old < n_new)) := by
  refine ⟨?_, ?_⟩
  · intro c_clean c_bad Kstar K_melt K_f n_clean n_bad _hcc hcb hKstar hzero hKm hlt hnbad
    have hKf : 0 < K_f := lt_trans hKm hlt
    have h1 : edgeCapital r c_clean K_f ≤ edgeCapital r c_clean Kstar :=
      edgeCapital_le_at_clr_eq hη hr hKstar hzero hKf
    have h2 : edgeCapital r c_bad K_f < edgeCapital r c_bad K_melt :=
      edgeCapital_lt_of_le_four_div hr hcb hKm hlt
    have hnc_nonneg : (0 : ℝ) ≤ (n_clean : ℝ) := Nat.cast_nonneg n_clean
    have hnb_pos : (0 : ℝ) < (n_bad : ℝ) := Nat.cast_pos.mpr hnbad
    have hterm1 : (n_clean : ℝ) * edgeCapital r c_clean K_f ≤
        (n_clean : ℝ) * edgeCapital r c_clean Kstar :=
      mul_le_mul_of_nonneg_left h1 hnc_nonneg
    have hterm2 : (n_bad : ℝ) * edgeCapital r c_bad K_f <
        (n_bad : ℝ) * edgeCapital r c_bad K_melt :=
      mul_lt_mul_of_pos_left h2 hnb_pos
    linarith
  · intro c_star c_x Kstar K_melt n_old n_new hcs hcx hKstar hzero hKm
    -- Show edgeCapital r c_x K_melt < edgeCapital r c_star K_melt ≤ edgeCapital r c_star Kstar
    have h1 : edgeCapital r c_x K_melt < edgeCapital r c_star K_melt := by
      unfold edgeCapital
      have hmul : c_x * K_melt < c_star * K_melt :=
        mul_lt_mul_of_pos_right (lt_of_le_of_lt hcx hcs) hKm
      linarith
    have h2 : edgeCapital r c_star K_melt ≤ edgeCapital r c_star Kstar :=
      edgeCapital_le_at_clr_eq hη hr hKstar hzero hKm
    have hgap : 0 < edgeCapital r c_star Kstar - edgeCapital r c_x K_melt := by linarith
    refine ⟨by linarith, ?_⟩
    have hrew :
        ((n_new : ℝ) * edgeCapital r c_star Kstar + (n_old : ℝ) * edgeCapital r c_x K_melt) -
        ((n_old : ℝ) * edgeCapital r c_star Kstar + (n_new : ℝ) * edgeCapital r c_x K_melt) =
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

end

end Platonic.NonAbelianChiralUnknotting
