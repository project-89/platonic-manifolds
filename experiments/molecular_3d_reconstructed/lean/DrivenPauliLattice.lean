import Mathlib
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.SettledLattice

/-!
# M3D-21 · Onsager Cavity Driven Living Pauli-Screened Lattice

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, standard axioms only
`[propext, Classical.choice, Quot.sound]`):

1. **`cavity_precision_projected`:** For any symmetric positive-definite `M : Matrix (Fin N) (Fin N) ℝ`
   (`M.PosDef`, `2 ≤ N`), with `Q = M⁻¹` and `1_v = fun _ => 1`:
   `1_v ⬝ᵥ (Q *ᵥ 1_v) > 0`, the projected precision
   `P = Q - (1_v ⬝ᵥ (Q *ᵥ 1_v))⁻¹ • Matrix.vecMulVec (Q *ᵥ 1_v) (Q *ᵥ 1_v)`
   is symmetric (`P.IsHermitian`), positive semidefinite (`P.PosSemidef`), satisfies `P *ᵥ 1_v = 0`,
   `P * M * P = P`, `H * P = P`, `P * H = P`, strictly positive cavity diagonals `0 < P i i`
   for every `i : Fin N`, and the exact centering identity `P = H * (H * K * H + x₀ • 1)⁻¹ * H`
   when `M = K + x₀ • 1` with `K.PosSemidef`, `0 < x₀`, and `H = 1 - (N : ℝ)⁻¹ • J`.
2. **`cavity_press_identity`:** Exact refitted-intercept deleted-row LOO (Allen PRESS) identity:
   for any `M.PosDef` (`2 ≤ N`), target vector `y : Fin N → ℝ`, and held-out index `i : Fin N`,
   there exists a deleted-row solution `(α_del, b_del)` with `α_del i = 0`, `∑ j, α_del j = 0`,
   and `(M *ᵥ α_del + b_del • 1_v) j = y j` for all `j ≠ i`, and EVERY such solution satisfies
   `y i - (M *ᵥ α_del + b_del • 1_v) i = (P *ᵥ y) i / P i i`. Consequently, for multi-output
   `Y : Matrix (Fin N) (Fin D) ℝ`, the Onsager Cavity Free Capital equals
   `-(1 / 2)` times the exact refitted-intercept LOO MSE.
3. **`cavity_precision_derivative`:** For any curve `M : ℝ → Matrix (Fin N) (Fin N) ℝ` with
   `(M t).PosDef` (`2 ≤ N`) and symmetric entrywise derivative `dM` (`dM.IsHermitian`),
   the projected precision `P(τ)` is entrywise differentiable at `t` with exact derivative
   `dP = -(P t * dM * P t)`.
4. **`cavity_capital_gradient`:** For any `(M t).PosDef` (`2 ≤ N`) with symmetric entrywise
   derivative `dM` and target `Y : Matrix (Fin N) (Fin D) ℝ` (`G_Y = Y * Yᵀ`),
   `d/dt E_cav(M(t), Y) = (1 / N) * Tr((P * D * P * G_Y * P - P * W * P) * dM)`
   where `D = diag(P_{ii}⁻²)` and `W = diag((P G_Y P)_{ii} / P_{ii}³)`. For linear bath mixtures
   `M(x) = ∑ ℓ, (a ℓ * x ℓ) • B ℓ` with symmetric `B ℓ`,
   `d/dt E_cav(M(x(t)), Y) = ∑ ℓ, a ℓ * c_ℓ(x(t)) * x'_ℓ(t)`.
5. **`cavity_scale_euler`:** Exact scale invariance `E_cav(s • M, Y) = E_cav(M, Y)` (`s > 0`),
   exact orthogonal invariance `E_cav(M, Y * O) = E_cav(M, Y)` (`O * Oᵀ = 1`),
   and exact weighted Euler identity `∑ ℓ, a ℓ * x ℓ * c_ℓ(x) = 0`.
6. **`cavity_clr_conserved_ascent`:** Along any positive solution of the conserved-resource
   Onsager Cavity CLR flow `x'_ℓ = η * R₀(x_ℓ) * (c_ℓ(x) - μ(x))` with
   `μ(x) = (∑ m, a m * R₀(x_m) * c_m(x)) / (∑ m, a m * R₀(x_m))`,
   the total budget `∑ ℓ, a ℓ * x_ℓ` has derivative `0` and
   `d/dt E_cav(M(x(t)), Y) = η * ∑ ℓ, a ℓ * R₀(x_ℓ) * (c_ℓ(x) - μ(x))² ≥ 0`.
7. **`cavity_clr_positive`:** Under explicit bounded-drive premises (`|c_ℓ(s)| ≤ C` whenever all
   amplitudes are positive on `[0, T]`), first-zero exclusion yields exponential positivity
   `x_ℓ(t) ≥ x_ℓ(0) * exp(-η * C * t) > 0` for all `t ∈ [0, T]` and all `ℓ`, and preserves
   strict positive definiteness `M(x(t)).PosDef` when `B 0 = 1` and `B ℓ` (`ℓ ≠ 0`) are `PosSemidef`.
8. **`cavity_gamma_restriction`:** Exact 1D projected CLR restriction `cav_gamma_only` holding
   relative chemical composition `p_ℓ` fixed (`x_0 = u`, `x_ℓ = (B - u) * p_ℓ / a_ℓ`): conserves
   budget `B`, preserves composition `p_ℓ`, yields exact monotone ascent, and simplifies for
   uniform `p_ℓ = 1 / L, a_ℓ = 1 / L` to
   `u' = η * (R₀(u) * R₀(B - u) / (R₀(u) + R₀(B - u))) * (c_0 - (1 / L) * ∑_ℓ c_ℓ)`.
9. **`cavity_nonconcave_counterexample`:** Explicit `3 × 3` symmetric positive-definite channel
   counterexample (`B = 1 + (1/2) A_path`, `Y = (1, 0, -1)ᵀ`) proving strict non-concavity of
   `t ↦ E_cav(t • B + (2 - t) • 1, Y)` on the strictly interior SPD segment `t ∈ (0, 2)`.
-/

namespace Molecular3D.DrivenPauliLattice

open Matrix Finset
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open scoped BigOperators

noncomputable section

/-! ### 0. Vectors, Centering, Projected Precision, and Cavity Free Capital -/

/-- All-ones vector `1_v ∈ ℝ^N`. -/
def onesVec (N : ℕ) : Fin N → ℝ := fun _ => 1

/-- Centering projection matrix `H = I - (1/N) 1 1ᵀ`. -/
def centerMat (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  (1 : Matrix (Fin N) (Fin N) ℝ) - ((N : ℝ)⁻¹ • Matrix.of fun _ _ => (1 : ℝ))

/-- Scalar quadratic form `s(M) = 1ᵀ M⁻¹ 1`. -/
def invOnesSum {N : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  onesVec N ⬝ᵥ (M⁻¹ *ᵥ onesVec N)

/-- Projected precision matrix `P(M) = Q - (Q 1)(Q 1)ᵀ / (1ᵀ Q 1)` where `Q = M⁻¹`. -/
def cavityPrecision {N : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  M⁻¹ - (invOnesSum M)⁻¹ • Matrix.vecMulVec (M⁻¹ *ᵥ onesVec N) (M⁻¹ *ᵥ onesVec N)

/-- Target Gram matrix `G_Y = Y * Yᵀ`. -/
def targetGram {N D : ℕ} (Y : Matrix (Fin N) (Fin D) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  Y * Yᵀ

/-- Diagonal inverse-squared precision matrix `D = diag(P_{ii}⁻²)`. -/
def cavityDiagD {N : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.diagonal fun i => (cavityPrecision M i i)⁻¹ ^ 2

/-- Diagonal cubic residual-weight matrix `W = diag((P G_Y P)_{ii} / P_{ii}³)`. -/
def cavityDiagW {N D : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin D) ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  Matrix.diagonal fun i =>
    (cavityPrecision M * targetGram Y * cavityPrecision M) i i / (cavityPrecision M i i) ^ 3

/-- Onsager Cavity Free Capital `E_cav(M, Y) = -(1 / (2 N)) ∑_i (P G_Y P)_{ii} / P_{ii}²`. -/
def cavityCapital {N D : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin D) ℝ) : ℝ :=
  (-((2 * (N : ℝ))⁻¹)) *
    ∑ i : Fin N,
      (cavityPrecision M * targetGram Y * cavityPrecision M) i i / (cavityPrecision M i i) ^ 2

/-- Shared cavity response operator `R_cav(M, Y) = P D P G_Y P - P W P`. -/
def cavityResponse {N D : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin D) ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  cavityPrecision M * cavityDiagD M * cavityPrecision M * targetGram Y * cavityPrecision M -
    cavityPrecision M * cavityDiagW M Y * cavityPrecision M

/-- Local cavity drive `c_B(M, Y) = (1 / N) Tr(R_cav(M, Y) * B)` on a channel matrix `B`. -/
def cavityDrive {N D : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin D) ℝ)
    (B : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  (N : ℝ)⁻¹ * Matrix.trace (cavityResponse M Y * B)

/-- Linear channel bath `M(x) = ∑ ℓ, (a ℓ * x ℓ) • B ℓ`. -/
def channelBath {N K : ℕ} (a : Fin K → ℝ) (B : Fin K → Matrix (Fin N) (Fin N) ℝ)
    (x : Fin K → ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  ∑ ℓ : Fin K, (a ℓ * x ℓ) • B ℓ

/-- Conserved-resource CLR chemical potential `μ(x, c) = (∑ m, a m R₀(x m) c m) / (∑ m, a m R₀(x m))`. -/
def cavityChemPot {K : ℕ} (a x c : Fin K → ℝ) : ℝ :=
  (∑ m : Fin K, a m * Foundation.Bessel.R0 (x m) * c m) /
    (∑ m : Fin K, a m * Foundation.Bessel.R0 (x m))

/-! ### Helper Lemmas on Positive-Definite Real Matrices & Inverses -/

private lemma smul_mulVec' {N : ℕ} (c : ℝ) (A : Matrix (Fin N) (Fin N) ℝ) (v : Fin N → ℝ) :
    (c • A) *ᵥ v = c • (A *ᵥ v) := by
  ext i
  simp [mulVec, dotProduct, Finset.mul_sum, mul_assoc]

private lemma trace_sum' {N K : ℕ} (f : Fin K → Matrix (Fin N) (Fin N) ℝ) :
    Matrix.trace (∑ ℓ : Fin K, f ℓ) = ∑ ℓ : Fin K, Matrix.trace (f ℓ) := by
  simp only [Matrix.trace, Matrix.diag, Matrix.sum_apply]
  exact Finset.sum_comm

private lemma isHermitian_transpose_eq {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.IsHermitian) : Aᵀ = A := by
  simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hA

private lemma isHermitian_of_transpose_eq {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : Aᵀ = A) : A.IsHermitian := by
  simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hA

private lemma targetGram_isHermitian {N D : ℕ} (Y : Matrix (Fin N) (Fin D) ℝ) :
    (targetGram Y).IsHermitian := by
  apply isHermitian_of_transpose_eq
  simp [targetGram, Matrix.transpose_mul]

private lemma posDef_det_pos {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    0 < M.det := by
  have hspec := hM.isHermitian.spectral_theorem
  have hU1 : (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
      (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ = 1 := by
    have h := Matrix.mem_unitaryGroup_iff.mp hM.isHermitian.eigenvectorUnitary.2
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have hU2 : (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ *
      (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) = 1 := by
    have h := Matrix.mem_unitaryGroup_iff'.mp hM.isHermitian.eigenvectorUnitary.2
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have hM_eq : M = (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
      Matrix.diagonal hM.isHermitian.eigenvalues *
      (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ := by
    simpa only [Unitary.conjStarAlgAut_apply, RCLike.ofReal_real_eq_id, Function.id_comp,
      Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using hspec
  have hdetU : Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
      Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ = 1 := by
    rw [← Matrix.det_mul, hU1, Matrix.det_one]
  have heig : ∀ m : Fin N, 0 < hM.isHermitian.eigenvalues m := by
    intro m
    set U : Matrix (Fin N) (Fin N) ℝ :=
      (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
    set v : Fin N → ℝ := fun i => U i m
    have hv_ne : v ≠ 0 := by
      intro h0
      have h1 : (Uᵀ * U) m m = 1 := by rw [hU2]; simp
      have h2 : (Uᵀ * U) m m = 0 := by
        simp [Matrix.mul_apply, Matrix.transpose_apply,
          show ∀ i, U i m = 0 from fun i => congrFun h0 i]
      linarith
    have hpos := hM.dotProduct_mulVec_pos hv_ne
    have hv_norm : Uᵀ *ᵥ v = Pi.single m (1 : ℝ) := by
      ext k
      have hmul : (Uᵀ * U) k m = (1 : Matrix (Fin N) (Fin N) ℝ) k m := by rw [hU2]
      have hleft : (Uᵀ *ᵥ v) k = (Uᵀ * U) k m := by
        simp [mulVec, dotProduct, Matrix.mul_apply, v]
      rw [hleft, hmul]
      by_cases hkm : k = m <;> simp [hkm, Matrix.one_apply]
    have hval : star v ⬝ᵥ (M *ᵥ v) = hM.isHermitian.eigenvalues m := by
      conv_lhs => rw [hM_eq]
      simp only [star_trivial]
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
      have hvec : v ᵥ* U = Uᵀ *ᵥ v := by
        ext k; simp [vecMul, mulVec, dotProduct, Matrix.transpose_apply, mul_comm]
      rw [hvec, hv_norm]
      simp only [dotProduct, Matrix.mulVec_diagonal]
      rw [Finset.sum_eq_single m]
      · simp
      · intro k _ hkm; simp [Pi.single_eq_of_ne hkm]
      · intro hm; exact (hm (Finset.mem_univ m)).elim
    linarith
  rw [hM_eq, Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal]
  have hprod : 0 < ∏ m : Fin N, hM.isHermitian.eigenvalues m :=
    Finset.prod_pos fun m _ => heig m
  have hrew : Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
      (∏ m : Fin N, hM.isHermitian.eigenvalues m) *
      Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ =
      (Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
        Matrix.det (hM.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ) *
      (∏ m : Fin N, hM.isHermitian.eigenvalues m) := by ring
  rw [hrew, hdetU, one_mul]
  exact hprod

private lemma posDef_isUnit_det {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    IsUnit M.det :=
  isUnit_iff_ne_zero.mpr (posDef_det_pos hM).ne'

private lemma posDef_mul_inv {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    M * M⁻¹ = 1 :=
  Matrix.mul_nonsing_inv M (posDef_isUnit_det hM)

private lemma posDef_inv_mul {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    M⁻¹ * M = 1 :=
  Matrix.nonsing_inv_mul M (posDef_isUnit_det hM)

private lemma posDef_inv_isHermitian {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    M⁻¹.IsHermitian := by
  apply isHermitian_of_transpose_eq
  rw [Matrix.transpose_nonsing_inv, isHermitian_transpose_eq hM.isHermitian]

private lemma posDef_inv_posDef {N : ℕ} {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    M⁻¹.PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos (posDef_inv_isHermitian hM) ?_
  intro x hx
  set y := M⁻¹ *ᵥ x
  have hy_ne : y ≠ 0 := by
    intro h0
    apply hx
    calc
      x = (1 : Matrix (Fin N) (Fin N) ℝ) *ᵥ x := (Matrix.one_mulVec x).symm
      _ = (M * M⁻¹) *ᵥ x := by rw [posDef_mul_inv hM]
      _ = M *ᵥ y := (Matrix.mulVec_mulVec x M M⁻¹).symm
      _ = 0 := by rw [h0, Matrix.mulVec_zero]
  have hpos := hM.dotProduct_mulVec_pos hy_ne
  have hMy : M *ᵥ y = x := by
    rw [show y = M⁻¹ *ᵥ x from rfl, Matrix.mulVec_mulVec, posDef_mul_inv hM, Matrix.one_mulVec]
  have hsym : star y ⬝ᵥ x = star x ⬝ᵥ y := by
    simp only [star_trivial, dotProduct, mul_comm]
  rw [hMy, hsym] at hpos
  exact hpos

private lemma dotProduct_mulVec_comm {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.IsHermitian) (u v : Fin N → ℝ) :
    u ⬝ᵥ (A *ᵥ v) = v ⬝ᵥ (A *ᵥ u) := by
  have hAt := isHermitian_transpose_eq hA
  have hsym : ∀ i j, A j i = A i j := fun i j => congrFun (congrFun hAt i) j
  simp only [dotProduct, mulVec, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [hsym i j]; ring

private lemma vecMulVec_mulVec {N : ℕ} (u v w : Fin N → ℝ) :
    Matrix.vecMulVec u v *ᵥ w = (v ⬝ᵥ w) • u := by
  ext i
  simp only [Matrix.vecMulVec, mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, Finset.sum_mul,
    Matrix.of_apply]
  refine Finset.sum_congr rfl fun j _ => by ring

private lemma vecMulVec_transpose {N : ℕ} (u v : Fin N → ℝ) :
    (Matrix.vecMulVec u v)ᵀ = Matrix.vecMulVec v u := by
  ext i j
  simp [Matrix.vecMulVec, mul_comm]

private lemma mul_vecMulVec {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) (u v : Fin N → ℝ) :
    A * Matrix.vecMulVec u v = Matrix.vecMulVec (A *ᵥ u) v := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec, mulVec, dotProduct, Finset.sum_mul, Matrix.of_apply]
  refine Finset.sum_congr rfl fun k _ => by ring

private lemma vecMulVec_mul {N : ℕ} (u v : Fin N → ℝ) (A : Matrix (Fin N) (Fin N) ℝ) :
    Matrix.vecMulVec u v * A = Matrix.vecMulVec u (Aᵀ *ᵥ v) := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec, mulVec, dotProduct, Finset.mul_sum,
    Matrix.transpose_apply, Matrix.of_apply]
  refine Finset.sum_congr rfl fun k _ => by ring

private lemma onesVec_ne_zero {N : ℕ} (hN : 0 < N) : onesVec N ≠ 0 := by
  intro h0
  have h := congrFun h0 ⟨0, hN⟩
  simp [onesVec] at h

private lemma invOnesSum_pos {N : ℕ} (hN : 0 < N) {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    0 < invOnesSum M := by
  have hQ := posDef_inv_posDef hM
  have hpos := hQ.dotProduct_mulVec_pos (onesVec_ne_zero hN)
  simpa [invOnesSum, star_trivial] using hpos

private lemma centerMat_isHermitian (N : ℕ) : (centerMat N).IsHermitian := by
  apply isHermitian_of_transpose_eq
  ext i j
  simp [centerMat, Matrix.one_apply, eq_comm]

private lemma centerMat_mulVec_ones {N : ℕ} (hN : 0 < N) :
    centerMat N *ᵥ onesVec N = 0 := by
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hN)
  ext i
  simp [centerMat, onesVec, mulVec, dotProduct, Matrix.sub_apply, Matrix.one_apply,
    Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, hN0]

private lemma centerMat_mul_vecMulVec_ones {N : ℕ} (hN : 0 < N) (v : Fin N → ℝ) :
    centerMat N * Matrix.vecMulVec (onesVec N) v = 0 := by
  rw [mul_vecMulVec, centerMat_mulVec_ones hN]
  ext i j; simp [Matrix.vecMulVec]

private lemma centerMat_mul_of_ones_dot_zero {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (h1 : ∀ j, (onesVec N ⬝ᵥ fun i => A i j) = 0) :
    centerMat N * A = A := by
  unfold centerMat
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
  ext i j
  have hsum : ∑ k : Fin N, A k j = 0 := by
    have := h1 j
    simpa [onesVec, dotProduct] using this
  simp [Matrix.mul_apply, hsum]

/-! ### 1. Projected Precision Operator (`cavity_precision_projected`) -/

/-- **Theorem 1 — Projected Precision Operator (`cavity_precision_projected`).** -/
theorem cavity_precision_projected {N : ℕ} (hN : 2 ≤ N)
    {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    0 < invOnesSum M ∧
    (cavityPrecision M).IsHermitian ∧
    (cavityPrecision M).PosSemidef ∧
    cavityPrecision M *ᵥ onesVec N = 0 ∧
    cavityPrecision M * M * cavityPrecision M = cavityPrecision M ∧
    centerMat N * cavityPrecision M = cavityPrecision M ∧
    cavityPrecision M * centerMat N = cavityPrecision M ∧
    (∀ i : Fin N, 0 < cavityPrecision M i i) ∧
    (∀ (K : Matrix (Fin N) (Fin N) ℝ) (x₀ : ℝ),
      K.PosSemidef → 0 < x₀ → M = K + x₀ • (1 : Matrix (Fin N) (Fin N) ℝ) →
      (centerMat N * K * centerMat N + x₀ • (1 : Matrix (Fin N) (Fin N) ℝ)).PosDef ∧
      cavityPrecision M =
        centerMat N * (centerMat N * K * centerMat N + x₀ • (1 : Matrix (Fin N) (Fin N) ℝ))⁻¹ *
          centerMat N) := by
  have hNpos : 0 < N := by omega
  have hQ_pd : M⁻¹.PosDef := posDef_inv_posDef hM
  have hQ_h : M⁻¹.IsHermitian := posDef_inv_isHermitian hM
  have hQt : M⁻¹ᵀ = M⁻¹ := isHermitian_transpose_eq hQ_h
  have hs_pos : 0 < invOnesSum M := invOnesSum_pos hNpos hM
  have hs_ne : invOnesSum M ≠ 0 := hs_pos.ne'
  set Q := M⁻¹
  set q1 := Q *ᵥ onesVec N
  set s := invOnesSum M
  have hs_def : s = onesVec N ⬝ᵥ q1 := rfl
  have hP_def : cavityPrecision M = Q - s⁻¹ • Matrix.vecMulVec q1 q1 := rfl
  have hP_herm : (cavityPrecision M).IsHermitian := by
    apply isHermitian_of_transpose_eq
    rw [hP_def, Matrix.transpose_sub, Matrix.transpose_smul, hQt, vecMulVec_transpose]
  have hP_quad : ∀ x : Fin N → ℝ,
      x ⬝ᵥ (cavityPrecision M *ᵥ x) =
        (x - (s⁻¹ * (q1 ⬝ᵥ x)) • onesVec N) ⬝ᵥ (Q *ᵥ (x - (s⁻¹ * (q1 ⬝ᵥ x)) • onesVec N)) := by
    intro x
    set α := s⁻¹ * (q1 ⬝ᵥ x)
    have hq1_dot : onesVec N ⬝ᵥ (Q *ᵥ x) = q1 ⬝ᵥ x := by
      have hcomm := dotProduct_mulVec_comm hQ_h (onesVec N) x
      rw [hcomm]
      simp only [q1, dotProduct, mul_comm]
    have h1 : Q *ᵥ (x - α • onesVec N) = Q *ᵥ x - α • q1 := by
      rw [Matrix.mulVec_sub, Matrix.mulVec_smul]
    have h2 : (x - α • onesVec N) ⬝ᵥ (Q *ᵥ x - α • q1) =
        x ⬝ᵥ (Q *ᵥ x) - α * (x ⬝ᵥ q1) - α * (onesVec N ⬝ᵥ (Q *ᵥ x)) + α * (α * (onesVec N ⬝ᵥ q1)) := by
      simp only [dotProduct, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      have hterm : ∀ i : Fin N,
          (x i - α * onesVec N i) * ((Q *ᵥ x) i - α * q1 i) =
            x i * (Q *ᵥ x) i - α * (x i * q1 i) - α * (onesVec N i * (Q *ᵥ x) i) +
              α * (α * (onesVec N i * q1 i)) := by intro i; ring
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hx_q1 : x ⬝ᵥ q1 = q1 ⬝ᵥ x := dotProduct_comm x q1
    have hP_lhs : x ⬝ᵥ (cavityPrecision M *ᵥ x) = x ⬝ᵥ (Q *ᵥ x) - s⁻¹ * (q1 ⬝ᵥ x) ^ 2 := by
      rw [hP_def, Matrix.sub_mulVec, smul_mulVec', vecMulVec_mulVec]
      change ∑ i : Fin N, x i * ((Q *ᵥ x) i - s⁻¹ * ((q1 ⬝ᵥ x) * q1 i)) =
          (∑ i : Fin N, x i * (Q *ᵥ x) i) - s⁻¹ * (q1 ⬝ᵥ x) ^ 2
      have hterm : ∀ i : Fin N,
          x i * ((Q *ᵥ x) i - s⁻¹ * ((q1 ⬝ᵥ x) * q1 i)) =
            x i * (Q *ᵥ x) i - (s⁻¹ * (q1 ⬝ᵥ x)) * (x i * q1 i) := by intro i; ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have : ∑ i : Fin N, x i * q1 i = q1 ⬝ᵥ x := by
        calc
          ∑ i : Fin N, x i * q1 i = x ⬝ᵥ q1 := rfl
          _ = q1 ⬝ᵥ x := hx_q1
      rw [this]; ring
    rw [h1, h2, hx_q1, hq1_dot, ← hs_def, hP_lhs]
    dsimp only [α]
    field_simp [hs_ne]
    ring
  have hP_psd : (cavityPrecision M).PosSemidef := by
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg hP_herm ?_
    intro x
    simp only [star_trivial]
    rw [hP_quad x]
    have hnn := hQ_pd.posSemidef.dotProduct_mulVec_nonneg (x - (s⁻¹ * (q1 ⬝ᵥ x)) • onesVec N)
    simpa [star_trivial] using hnn
  have hP_ones : cavityPrecision M *ᵥ onesVec N = 0 := by
    rw [hP_def, Matrix.sub_mulVec, smul_mulVec', vecMulVec_mulVec]
    have hdot : q1 ⬝ᵥ onesVec N = s := by rw [dotProduct_comm]; rfl
    rw [hdot, smul_smul, inv_mul_cancel₀ hs_ne, one_smul, sub_self]
  have hMP : M * cavityPrecision M = 1 - s⁻¹ • Matrix.vecMulVec (onesVec N) q1 := by
    rw [hP_def, Matrix.mul_sub, Matrix.mul_smul, posDef_mul_inv hM, mul_vecMulVec]
    have hMq1 : M *ᵥ q1 = onesVec N := by
      rw [show q1 = M⁻¹ *ᵥ onesVec N from rfl, Matrix.mulVec_mulVec, posDef_mul_inv hM,
        Matrix.one_mulVec]
    rw [hMq1]
  have hPMP : cavityPrecision M * M * cavityPrecision M = cavityPrecision M := by
    rw [Matrix.mul_assoc, hMP, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul, mul_vecMulVec,
      hP_ones]
    have hzero : Matrix.vecMulVec (0 : Fin N → ℝ) q1 = 0 := by ext i j; simp [Matrix.vecMulVec]
    rw [hzero, smul_zero, sub_zero]
  have hHP : centerMat N * cavityPrecision M = cavityPrecision M := by
    apply centerMat_mul_of_ones_dot_zero
    intro j
    have hPt := isHermitian_transpose_eq hP_herm
    have hcol : (onesVec N ⬝ᵥ fun i => cavityPrecision M i j) = (cavityPrecision M *ᵥ onesVec N) j := by
      simp only [dotProduct, mulVec, onesVec, one_mul, mul_one]
      refine Finset.sum_congr rfl fun i _ => congrFun (congrFun hPt j) i
    rw [hcol, hP_ones]; rfl
  have hPH : cavityPrecision M * centerMat N = cavityPrecision M := by
    have h1 := congrArg Matrix.transpose hHP
    rw [Matrix.transpose_mul, isHermitian_transpose_eq hP_herm,
      isHermitian_transpose_eq (centerMat_isHermitian N)] at h1
    exact h1
  have hP_diag_pos : ∀ i : Fin N, 0 < cavityPrecision M i i := by
    intro i
    set ei : Fin N → ℝ := Pi.single i 1
    have hei_quad : cavityPrecision M i i = ei ⬝ᵥ (cavityPrecision M *ᵥ ei) := by
      simp only [dotProduct, mulVec, ei]
      rw [Finset.sum_eq_single i]
      · simp only [Pi.single_eq_same, one_mul]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji; simp [Pi.single_eq_of_ne hji]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      · intro k _ hki; simp [Pi.single_eq_of_ne hki]
      · intro hi; exact (hi (Finset.mem_univ i)).elim
    rw [hei_quad, hP_quad ei]
    set v := ei - (s⁻¹ * (q1 ⬝ᵥ ei)) • onesVec N
    have hv_ne : v ≠ 0 := by
      intro h0
      have ⟨j, hj⟩ : ∃ j : Fin N, j ≠ i := by
        by_cases hi0 : i.val = 0
        · refine ⟨⟨1, by omega⟩, ?_⟩
          intro heq
          have hval : (1 : ℕ) = i.val := congrArg Fin.val heq
          omega
        · refine ⟨⟨0, hNpos⟩, ?_⟩
          intro heq
          have hval : (0 : ℕ) = i.val := congrArg Fin.val heq
          omega
      have hvi : v i = 0 := congrFun h0 i
      have hvj : v j = 0 := congrFun h0 j
      have hvi' : (1 : ℝ) - s⁻¹ * (q1 ⬝ᵥ ei) * 1 = 0 := by
        simpa [v, ei, onesVec, Pi.single_eq_same] using hvi
      have hvj' : (0 : ℝ) - s⁻¹ * (q1 ⬝ᵥ ei) * 1 = 0 := by
        simpa [v, ei, onesVec, Pi.single_eq_of_ne hj] using hvj
      linarith
    have hpos := hQ_pd.dotProduct_mulVec_pos hv_ne
    simpa [star_trivial] using hpos
  refine ⟨hs_pos, hP_herm, hP_psd, hP_ones, hPMP, hHP, hPH, hP_diag_pos, ?_⟩
  intro K x₀ hK hx₀ hMK
  set H := centerMat N
  set A := H * K * H + x₀ • (1 : Matrix (Fin N) (Fin N) ℝ)
  have hA_herm : A.IsHermitian := by
    apply isHermitian_of_transpose_eq
    have hHt : Hᵀ = H := isHermitian_transpose_eq (centerMat_isHermitian N)
    simp only [A, Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_smul,
      Matrix.transpose_one, isHermitian_transpose_eq hK.isHermitian, hHt, Matrix.mul_assoc]
  have hA_pd : A.PosDef := by
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hA_herm ?_
    intro x hx
    have hA_quad : star x ⬝ᵥ (A *ᵥ x) =
        x ⬝ᵥ ((H * K * H) *ᵥ x) + x₀ * (x ⬝ᵥ x) := by
      simp only [star_trivial, A]
      rw [Matrix.add_mulVec, smul_mulVec', Matrix.one_mulVec, dotProduct_add, dotProduct_smul,
        smul_eq_mul]
    rw [hA_quad]
    have hHKH_nn : 0 ≤ x ⬝ᵥ ((H * K * H) *ᵥ x) := by
      have hHt : Hᵀ = H := isHermitian_transpose_eq (centerMat_isHermitian N)
      have hvec : x ⬝ᵥ ((H * K * H) *ᵥ x) = (H *ᵥ x) ⬝ᵥ (K *ᵥ (H *ᵥ x)) := by
        rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
        have hxH : x ᵥ* H = H *ᵥ x := by
          ext k
          simp only [vecMul, mulVec, dotProduct]
          refine Finset.sum_congr rfl fun j _ => ?_
          have hsym : H j k = H k j := by
            have := congrFun (congrFun hHt k) j
            simpa [Matrix.transpose_apply] using this
          rw [hsym]; ring
        rw [hxH, ← Matrix.mulVec_mulVec]
      rw [hvec]
      simpa [star_trivial] using hK.dotProduct_mulVec_nonneg (H *ᵥ x)
    have hxx_pos : 0 < x ⬝ᵥ x := by
      obtain ⟨k, hk⟩ := Function.ne_iff.mp hx
      refine Finset.sum_pos' (fun j _ => mul_self_nonneg (x j)) ?_
      exact ⟨k, Finset.mem_univ k, mul_self_pos.mpr hk⟩
    nlinarith
  have hAP : A * cavityPrecision M = H := by
    calc
      A * cavityPrecision M
          = H * K * (H * cavityPrecision M) + x₀ • cavityPrecision M := by
              simp only [A, Matrix.add_mul, Matrix.mul_assoc, Matrix.smul_mul, Matrix.one_mul]
      _ = H * K * cavityPrecision M + x₀ • (H * cavityPrecision M) := by rw [hHP]
      _ = H * ((K + x₀ • (1 : Matrix (Fin N) (Fin N) ℝ)) * cavityPrecision M) := by
              rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_add, Matrix.mul_smul,
                Matrix.mul_assoc]
      _ = H * (M * cavityPrecision M) := by rw [← hMK]
      _ = H * (1 - s⁻¹ • Matrix.vecMulVec (onesVec N) q1) := by rw [hMP]
      _ = H - s⁻¹ • (H * Matrix.vecMulVec (onesVec N) q1) := by
              rw [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul]
      _ = H := by rw [centerMat_mul_vecMulVec_ones hNpos q1, smul_zero, sub_zero]
  have hP_eq : cavityPrecision M = A⁻¹ * H := by
    calc
      cavityPrecision M = (1 : Matrix (Fin N) (Fin N) ℝ) * cavityPrecision M :=
        (Matrix.one_mul _).symm
      _ = (A⁻¹ * A) * cavityPrecision M := by rw [posDef_inv_mul hA_pd]
      _ = A⁻¹ * (A * cavityPrecision M) := Matrix.mul_assoc _ _ _
      _ = A⁻¹ * H := by rw [hAP]
  refine ⟨hA_pd, ?_⟩
  calc
    cavityPrecision M = H * cavityPrecision M := hHP.symm
    _ = H * (A⁻¹ * H) := by rw [hP_eq]
    _ = H * A⁻¹ * H := (Matrix.mul_assoc _ _ _).symm

/-! ### 2. Exact Refitted-Intercept Deleted-Row LOO (Allen PRESS) Identity (`cavity_press_identity`) -/

/-- **Theorem 2 — Exact Refitted-Intercept Deleted-Row LOO Identity (`cavity_press_identity`).** -/
theorem cavity_press_identity {N D : ℕ} (hN : 2 ≤ N)
    {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef) :
    (∀ (y : Fin N → ℝ) (i : Fin N),
      (∃ (α : Fin N → ℝ) (b : ℝ),
        α i = 0 ∧ onesVec N ⬝ᵥ α = 0 ∧
        (∀ j : Fin N, j ≠ i → (M *ᵥ α + b • onesVec N) j = y j) ∧
        y i - (M *ᵥ α + b • onesVec N) i = (cavityPrecision M *ᵥ y) i / cavityPrecision M i i) ∧
      (∀ (α : Fin N → ℝ) (b : ℝ),
        α i = 0 → onesVec N ⬝ᵥ α = 0 →
        (∀ j : Fin N, j ≠ i → (M *ᵥ α + b • onesVec N) j = y j) →
        y i - (M *ᵥ α + b • onesVec N) i = (cavityPrecision M *ᵥ y) i / cavityPrecision M i i)) ∧
    (∀ (Y : Matrix (Fin N) (Fin D) ℝ),
      cavityCapital M Y =
        (-((2 * (N : ℝ))⁻¹)) *
          ∑ i : Fin N, ∑ d : Fin D, ((cavityPrecision M * Y) i d / cavityPrecision M i i) ^ 2) := by
  have hproj := cavity_precision_projected hN hM
  have hP_herm : (cavityPrecision M).IsHermitian := hproj.2.1
  have hP_ones : cavityPrecision M *ᵥ onesVec N = 0 := hproj.2.2.2.1
  have hP_diag_pos : ∀ i : Fin N, 0 < cavityPrecision M i i := hproj.2.2.2.2.2.2.2.1
  set Q := M⁻¹
  set P := cavityPrecision M
  set q1 := Q *ᵥ onesVec N
  set s := invOnesSum M
  have hMP_recon : ∀ v : Fin N → ℝ,
      M *ᵥ (P *ᵥ v) + (s⁻¹ * (q1 ⬝ᵥ v)) • onesVec N = v := by
    intro v
    have hMP : M * P = 1 - s⁻¹ • Matrix.vecMulVec (onesVec N) q1 := by
      show M * (Q - s⁻¹ • Matrix.vecMulVec q1 q1) = _
      rw [Matrix.mul_sub, Matrix.mul_smul, posDef_mul_inv hM, mul_vecMulVec]
      have hMq1 : M *ᵥ q1 = onesVec N := by
        rw [show q1 = M⁻¹ *ᵥ onesVec N from rfl, Matrix.mulVec_mulVec, posDef_mul_inv hM,
          Matrix.one_mulVec]
      rw [hMq1]
    rw [Matrix.mulVec_mulVec, hMP, Matrix.sub_mulVec, Matrix.one_mulVec, smul_mulVec',
      vecMulVec_mulVec, smul_smul, sub_add_cancel]
  have hPM_zero : ∀ α : Fin N → ℝ, onesVec N ⬝ᵥ α = 0 → P *ᵥ (M *ᵥ α) = α := by
    intro α hα
    have hPM : P * M = 1 - s⁻¹ • Matrix.vecMulVec q1 (onesVec N) := by
      show (Q - s⁻¹ • Matrix.vecMulVec q1 q1) * M = _
      rw [Matrix.sub_mul, Matrix.smul_mul, posDef_inv_mul hM, vecMulVec_mul,
        isHermitian_transpose_eq hM.isHermitian]
      have hMq1 : M *ᵥ q1 = onesVec N := by
        rw [show q1 = M⁻¹ *ᵥ onesVec N from rfl, Matrix.mulVec_mulVec, posDef_mul_inv hM,
          Matrix.one_mulVec]
      rw [hMq1]
    rw [Matrix.mulVec_mulVec, hPM, Matrix.sub_mulVec, Matrix.one_mulVec, smul_mulVec',
      vecMulVec_mulVec, hα, zero_smul, smul_zero, sub_zero]
  constructor
  · intro y i
    have hPii_ne : P i i ≠ 0 := (hP_diag_pos i).ne'
    set ei : Fin N → ℝ := Pi.single i 1
    set r := (P *ᵥ y) i / P i i
    constructor
    · set v := y - r • ei
      refine ⟨P *ᵥ v, s⁻¹ * (q1 ⬝ᵥ v), ?_, ?_, ?_, ?_⟩
      · have hPei : (P *ᵥ ei) i = P i i := by
          simp only [mulVec, dotProduct, ei]
          rw [Finset.sum_eq_single i]
          · simp
          · intro j _ hji; simp [Pi.single_eq_of_ne hji]
          · intro hi; exact (hi (Finset.mem_univ i)).elim
        rw [Matrix.mulVec_sub, Matrix.mulVec_smul]
        simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hPei, r]
        field_simp [hPii_ne]
        ring
      · rw [dotProduct_mulVec_comm hP_herm (onesVec N) v, hP_ones, dotProduct_zero]
      · intro j hji
        rw [hMP_recon v]
        simp [v, ei, Pi.single_eq_of_ne hji]
      · rw [hMP_recon v]
        simp [v, ei, Pi.single_eq_same, r]
    · intro α b hαi hα1 hmatch
      set res := y i - (M *ᵥ α + b • onesVec N) i
      have hvec : M *ᵥ α + b • onesVec N = y - res • ei := by
        ext j
        by_cases hji : j = i
        · subst hji; simp [res, ei, Pi.single_eq_same]
        · simp [hmatch j hji, ei, Pi.single_eq_of_ne hji]
      have hPapply := congrArg (fun w => P *ᵥ w) hvec
      rw [Matrix.mulVec_add, hPM_zero α hα1, Matrix.mulVec_smul, hP_ones, smul_zero, add_zero,
        Matrix.mulVec_sub, Matrix.mulVec_smul] at hPapply
      have hi_eq := congrFun hPapply i
      have hPei : (P *ᵥ ei) i = P i i := by
        simp only [mulVec, dotProduct, ei]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji; simp [Pi.single_eq_of_ne hji]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hαi, hPei] at hi_eq
      have hmul : res * P i i = (P *ᵥ y) i := by linarith
      exact (eq_div_iff hPii_ne).mpr hmul
  · intro Y
    unfold cavityCapital targetGram
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdiag : (P * (Y * Yᵀ) * P) i i = ∑ d : Fin D, ((P * Y) i d) ^ 2 := by
      have hPt := isHermitian_transpose_eq hP_herm
      have hrew : P * (Y * Yᵀ) * P = (P * Y) * (P * Y)ᵀ := by
        rw [Matrix.transpose_mul, hPt, Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_assoc]
      rw [hrew]
      simp only [Matrix.mul_apply, Matrix.transpose_apply, sq]
    rw [hdiag, Finset.sum_div]
    refine Finset.sum_congr rfl fun d _ => by rw [div_pow]

/-! ### 3. Matrix Inverse & Projected Precision Differentiation (`cavity_precision_derivative`) -/

private lemma hasDerivAt_matrix_mul {N : ℕ}
    {A B : ℝ → Matrix (Fin N) (Fin N) ℝ} {dA dB : Matrix (Fin N) (Fin N) ℝ} {t : ℝ}
    (hA : ∀ i j, HasDerivAt (fun τ => A τ i j) (dA i j) t)
    (hB : ∀ i j, HasDerivAt (fun τ => B τ i j) (dB i j) t) :
    ∀ i j, HasDerivAt (fun τ => (A τ * B τ) i j) ((dA * B t + A t * dB) i j) t := by
  intro i j
  have hsum : HasDerivAt (fun τ => ∑ k : Fin N, A τ i k * B τ k j)
      (∑ k : Fin N, (dA i k * B t k j + A t i k * dB k j)) t :=
    HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (hA i k).mul (hB k j)
  simpa only [Matrix.mul_apply, Matrix.add_apply, Finset.sum_add_distrib] using hsum

private lemma differentiableAt_finset_prod {ι : Type*} (s : Finset ι)
    (f : ι → ℝ → ℝ) {t : ℝ} (hf : ∀ i ∈ s, DifferentiableAt ℝ (f i) t) :
    DifferentiableAt ℝ (fun τ => ∏ i ∈ s, f i τ) t := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp [differentiableAt_const]
  | insert a s ha ih =>
      have h1 : DifferentiableAt ℝ (f a) t := hf a (Finset.mem_insert_self a s)
      have h2 : DifferentiableAt ℝ (fun τ => ∏ i ∈ s, f i τ) t :=
        ih fun i hi => hf i (Finset.mem_insert_of_mem hi)
      have heq : (fun τ => ∏ i ∈ insert a s, f i τ) = fun τ => f a τ * ∏ i ∈ s, f i τ := by
        funext τ; exact Finset.prod_insert ha
      rw [heq]
      exact h1.mul h2

private lemma hasDerivAt_det {N : ℕ} {M : ℝ → Matrix (Fin N) (Fin N) ℝ}
    {dM : Matrix (Fin N) (Fin N) ℝ} {t : ℝ}
    (hM : ∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) :
    DifferentiableAt ℝ (fun τ => (M τ).det) t := by
  have heq : (fun τ => (M τ).det) =
      fun τ => ∑ σ : Equiv.Perm (Fin N), ((Equiv.Perm.sign σ : ℤ) : ℝ) * ∏ i : Fin N, M τ (σ i) i := by
    funext τ
    rw [Matrix.det_apply]
    refine Finset.sum_congr rfl fun σ _ => ?_
    simp [Units.smul_def, zsmul_eq_mul]
  rw [heq]
  refine DifferentiableAt.fun_sum fun σ _ => ?_
  refine DifferentiableAt.const_mul ?_ _
  exact differentiableAt_finset_prod Finset.univ (fun i τ => M τ (σ i) i)
    fun i _ => (hM (σ i) i).differentiableAt

private lemma hasDerivAt_adjugate {N : ℕ} {M : ℝ → Matrix (Fin N) (Fin N) ℝ}
    {dM : Matrix (Fin N) (Fin N) ℝ} {t : ℝ}
    (hM : ∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) :
    ∀ i j, DifferentiableAt ℝ (fun τ => (M τ).adjugate i j) t := by
  intro i j
  have heq : (fun τ => (M τ).adjugate i j) =
      fun τ => (Matrix.updateRow (M τ) j (Pi.single (M := fun _ => ℝ) i (1 : ℝ))).det := by
    funext τ
    exact Matrix.adjugate_apply (M τ) i j
  rw [heq]
  refine hasDerivAt_det (dM := Matrix.updateRow dM j 0) fun a b => ?_
  by_cases ha : a = j
  · subst ha
    simpa [Matrix.updateRow_self] using hasDerivAt_const t (Pi.single (M := fun _ => ℝ) i (1 : ℝ) b)
  · simpa [Matrix.updateRow_ne ha] using hM a b

private lemma hasDerivAt_matrix_inv {N : ℕ}
    {M : ℝ → Matrix (Fin N) (Fin N) ℝ} {dM : Matrix (Fin N) (Fin N) ℝ} {t : ℝ}
    (hM_pd : (M t).PosDef)
    (hM : ∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) :
    ∀ i j, HasDerivAt (fun τ => (M τ)⁻¹ i j) ((-(M t)⁻¹ * dM * (M t)⁻¹) i j) t := by
  have hdet_ne : (M t).det ≠ 0 := (posDef_det_pos hM_pd).ne'
  have hdet_diff : DifferentiableAt ℝ (fun τ => (M τ).det) t := hasDerivAt_det hM
  have hdet_ev : ∀ᶠ τ in nhds t, (M τ).det ≠ 0 :=
    hdet_diff.continuousAt.eventually_ne hdet_ne
  have hinv_diff : ∀ i j, DifferentiableAt ℝ (fun τ => (M τ)⁻¹ i j) t := by
    intro i j
    have heq : (fun τ => (M τ)⁻¹ i j) = fun τ => ((M τ).det)⁻¹ * (M τ).adjugate i j := by
      funext τ
      simp only [Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul]
    rw [heq]
    exact (hdet_diff.inv hdet_ne).mul (hasDerivAt_adjugate hM i j)
  set dQ : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => deriv (fun τ => (M τ)⁻¹ i j) t
  have hQ_deriv : ∀ i j, HasDerivAt (fun τ => (M τ)⁻¹ i j) (dQ i j) t :=
    fun i j => (hinv_diff i j).hasDerivAt
  have hprod_deriv := hasDerivAt_matrix_mul hM hQ_deriv
  have hprod_eq : ∀ i j, (dM * (M t)⁻¹ + M t * dQ) i j = 0 := by
    intro i j
    have hconst : HasDerivAt (fun _ : ℝ => (1 : Matrix (Fin N) (Fin N) ℝ) i j) 0 t :=
      hasDerivAt_const t _
    have hev : (fun τ => (M τ * (M τ)⁻¹) i j) =ᶠ[nhds t]
        (fun _ => (1 : Matrix (Fin N) (Fin N) ℝ) i j) :=
      hdet_ev.mono fun τ hτ => by
        have h1 : M τ * (M τ)⁻¹ = 1 := Matrix.mul_nonsing_inv (M τ) (isUnit_iff_ne_zero.mpr hτ)
        exact congrFun (congrFun h1 i) j
    have h0 := hconst.congr_of_eventuallyEq hev
    exact (hprod_deriv i j).unique h0
  have hmat0 : dM * (M t)⁻¹ + M t * dQ = 0 := by ext i j; exact hprod_eq i j
  have hdQ_eq : dQ = -(M t)⁻¹ * dM * (M t)⁻¹ := by
    have h1 : M t * dQ = -(dM * (M t)⁻¹) := eq_neg_of_add_eq_zero_right hmat0
    calc
      dQ = (1 : Matrix (Fin N) (Fin N) ℝ) * dQ := (Matrix.one_mul _).symm
      _ = ((M t)⁻¹ * M t) * dQ := by rw [posDef_inv_mul hM_pd]
      _ = (M t)⁻¹ * (M t * dQ) := Matrix.mul_assoc _ _ _
      _ = (M t)⁻¹ * (-(dM * (M t)⁻¹)) := by rw [h1]
      _ = -(M t)⁻¹ * dM * (M t)⁻¹ := by
            rw [Matrix.mul_neg, ← Matrix.mul_assoc, Matrix.neg_mul, Matrix.neg_mul]
  intro i j
  rw [← hdQ_eq]
  exact hQ_deriv i j

/-- **Theorem 3 — Projected Precision Matrix Derivative (`cavity_precision_derivative`).** -/
theorem cavity_precision_derivative {N : ℕ} (hN : 2 ≤ N)
    {M : ℝ → Matrix (Fin N) (Fin N) ℝ} {dM : Matrix (Fin N) (Fin N) ℝ} {t : ℝ}
    (hM_pd : (M t).PosDef)
    (hdM : dM.IsHermitian)
    (hM : ∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) :
    ∀ i j, HasDerivAt (fun τ => cavityPrecision (M τ) i j)
      ((-(cavityPrecision (M t) * dM * cavityPrecision (M t))) i j) t := by
  have hNpos : 0 < N := by omega
  have hQ_deriv := hasDerivAt_matrix_inv hM_pd hM
  set Q := (M t)⁻¹
  set dQ := -(Q * dM * Q)
  have hQ_deriv' : ∀ i j, HasDerivAt (fun τ => (M τ)⁻¹ i j) (dQ i j) t := by
    intro i j
    simpa [dQ, Q, Matrix.neg_mul] using hQ_deriv i j
  set q1 := Q *ᵥ onesVec N
  set dq1 := dQ *ᵥ onesVec N
  set s := invOnesSum (M t)
  set ds := onesVec N ⬝ᵥ dq1
  have hs_ne : s ≠ 0 := (invOnesSum_pos hNpos hM_pd).ne'
  have hq1_deriv : ∀ i, HasDerivAt (fun τ => ((M τ)⁻¹ *ᵥ onesVec N) i) (dq1 i) t := by
    intro i
    have hsum : HasDerivAt (fun τ => ∑ k : Fin N, (M τ)⁻¹ i k * onesVec N k)
        (∑ k : Fin N, dQ i k * onesVec N k) t :=
      HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (hQ_deriv' i k).mul_const (onesVec N k)
    simpa [mulVec, dotProduct, dq1] using hsum
  have hs_deriv : HasDerivAt (fun τ => invOnesSum (M τ)) ds t := by
    have hsum : HasDerivAt (fun τ => ∑ k : Fin N, onesVec N k * ((M τ)⁻¹ *ᵥ onesVec N) k)
        (∑ k : Fin N, onesVec N k * dq1 k) t :=
      HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (hq1_deriv k).const_mul (onesVec N k)
    simpa [invOnesSum, dotProduct, ds] using hsum
  have hQ_h : Q.IsHermitian := posDef_inv_isHermitian hM_pd
  have hQt : Qᵀ = Q := isHermitian_transpose_eq hQ_h
  have hdMt : dMᵀ = dM := isHermitian_transpose_eq hdM
  have h_dq1_mat : Matrix.vecMulVec dq1 q1 = -(Q * dM * Matrix.vecMulVec q1 q1) := by
    rw [mul_vecMulVec]
    ext i j
    have hneg : dq1 = -((Q * dM) *ᵥ q1) := by
      simp [dq1, dQ, q1, Matrix.neg_mulVec, Matrix.mulVec_mulVec]
    rw [hneg]
    simp [Matrix.vecMulVec]
  have h_q1_dq1_mat : Matrix.vecMulVec q1 dq1 = -(Matrix.vecMulVec q1 q1 * dM * Q) := by
    have h1 := congrArg Matrix.transpose h_dq1_mat
    rw [vecMulVec_transpose, Matrix.transpose_neg, Matrix.transpose_mul, Matrix.transpose_mul,
      vecMulVec_transpose, hQt, hdMt] at h1
    simpa only [Matrix.mul_assoc] using h1
  have h_ds_mat : ds • Matrix.vecMulVec q1 q1 =
      -(Matrix.vecMulVec q1 q1 * dM * Matrix.vecMulVec q1 q1) := by
    have hquad : q1 ⬝ᵥ (dM *ᵥ q1) = -ds := by
      have h1 : ds = -(onesVec N ⬝ᵥ (Q *ᵥ (dM *ᵥ q1))) := by
        have hdq : dq1 = -(Q *ᵥ (dM *ᵥ q1)) := by
          simp only [dq1, dQ, q1, Matrix.neg_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        rw [show ds = onesVec N ⬝ᵥ dq1 from rfl, hdq, dotProduct_neg]
      rw [h1, dotProduct_mulVec_comm hQ_h (onesVec N) (dM *ᵥ q1)]
      simp only [q1, dotProduct, neg_neg, mul_comm]
    ext i j
    simp only [Matrix.mul_apply, Matrix.vecMulVec, Matrix.smul_apply, Matrix.neg_apply,
      smul_eq_mul, Matrix.of_apply]
    have hds_eq : -ds = ∑ k : Fin N, q1 k * ∑ r : Fin N, dM k r * q1 r := by
      simpa [mulVec, dotProduct] using hquad.symm
    have hlhs : ∑ x : Fin N, (∑ k : Fin N, q1 i * q1 k * dM k x) * (q1 x * q1 j) =
        (∑ k : Fin N, q1 k * ∑ r : Fin N, dM k r * q1 r) * (q1 i * q1 j) := by
      simp_rw [Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => by ring
    rw [hlhs, ← hds_eq]
    ring
  intro i j
  have hnum : HasDerivAt (fun τ => ((M τ)⁻¹ *ᵥ onesVec N) i * ((M τ)⁻¹ *ᵥ onesVec N) j)
      (dq1 i * q1 j + q1 i * dq1 j) t :=
    (hq1_deriv i).mul (hq1_deriv j)
  have hinv_s : HasDerivAt (fun τ => (invOnesSum (M τ))⁻¹) (-(ds / s ^ 2)) t := by
    have h := hs_deriv.fun_inv hs_ne
    simpa [s, neg_div] using h
  have hdiv : HasDerivAt
      (fun τ => (invOnesSum (M τ))⁻¹ * (((M τ)⁻¹ *ᵥ onesVec N) i * ((M τ)⁻¹ *ᵥ onesVec N) j))
      ((-(ds / s ^ 2)) * (q1 i * q1 j) + s⁻¹ * (dq1 i * q1 j + q1 i * dq1 j)) t :=
    hinv_s.mul hnum
  have hP_entry : HasDerivAt (fun τ => cavityPrecision (M τ) i j)
      (dQ i j - ((-(ds / s ^ 2)) * (q1 i * q1 j) + s⁻¹ * (dq1 i * q1 j + q1 i * dq1 j))) t := by
    have hfn : (fun τ => cavityPrecision (M τ) i j) =
        fun τ => (M τ)⁻¹ i j -
          (invOnesSum (M τ))⁻¹ * (((M τ)⁻¹ *ᵥ onesVec N) i * ((M τ)⁻¹ *ᵥ onesVec N) j) := by
      funext τ
      simp [cavityPrecision, invOnesSum, Matrix.vecMulVec]
    rw [hfn]
    exact (hQ_deriv' i j).sub hdiv
  have hval : dQ i j - ((-(ds / s ^ 2)) * (q1 i * q1 j) + s⁻¹ * (dq1 i * q1 j + q1 i * dq1 j)) =
      (-(cavityPrecision (M t) * dM * cavityPrecision (M t))) i j := by
    have hexpand : -(cavityPrecision (M t) * dM * cavityPrecision (M t)) =
        dQ - s⁻¹ • (Matrix.vecMulVec dq1 q1 + Matrix.vecMulVec q1 dq1) +
          (ds / s ^ 2) • Matrix.vecMulVec q1 q1 := by
      have hP_eq : cavityPrecision (M t) = Q - s⁻¹ • Matrix.vecMulVec q1 q1 := rfl
      rw [hP_eq, Matrix.sub_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul, Matrix.smul_mul,
        Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_smul, smul_smul]
      rw [h_dq1_mat, h_q1_dq1_mat]
      have hds_s : (ds / s ^ 2) • Matrix.vecMulVec q1 q1 =
          -((s⁻¹ * s⁻¹) • (Matrix.vecMulVec q1 q1 * dM * Matrix.vecMulVec q1 q1)) := by
        rw [show ds / s ^ 2 = (s⁻¹ * s⁻¹) * ds by ring, mul_smul, h_ds_mat, smul_neg]
      rw [hds_s]
      simp only [dQ, smul_add, smul_neg]
      abel
    rw [hexpand]
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
      Matrix.vecMulVec, Matrix.of_apply]
    ring
  rw [← hval]
  exact hP_entry

/-! ### 4. Onsager Cavity Free Capital Gradient (`cavity_capital_gradient`) -/

/-- **Theorem 4 — Onsager Cavity Free Capital Gradient (`cavity_capital_gradient`).** -/
theorem cavity_capital_gradient {N D : ℕ} (hN : 2 ≤ N)
    (Y : Matrix (Fin N) (Fin D) ℝ) :
    (∀ (M : ℝ → Matrix (Fin N) (Fin N) ℝ) (dM : Matrix (Fin N) (Fin N) ℝ) (t : ℝ),
      (M t).PosDef → dM.IsHermitian →
      (∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) →
      HasDerivAt (fun τ => cavityCapital (M τ) Y)
        ((N : ℝ)⁻¹ * Matrix.trace (cavityResponse (M t) Y * dM)) t) ∧
    (∀ {K : ℕ} (a : Fin K → ℝ) (B : Fin K → Matrix (Fin N) (Fin N) ℝ)
      (x : ℝ → Fin K → ℝ) (dx : Fin K → ℝ) (t : ℝ),
      (∀ ℓ, (B ℓ).IsHermitian) →
      (channelBath a B (x t)).PosDef →
      (∀ ℓ, HasDerivAt (fun τ => x τ ℓ) (dx ℓ) t) →
      HasDerivAt (fun τ => cavityCapital (channelBath a B (x τ)) Y)
        (∑ ℓ : Fin K, a ℓ * cavityDrive (channelBath a B (x t)) Y (B ℓ) * dx ℓ) t) := by
  have hcore : ∀ (M : ℝ → Matrix (Fin N) (Fin N) ℝ) (dM : Matrix (Fin N) (Fin N) ℝ) (t : ℝ),
      (M t).PosDef → dM.IsHermitian →
      (∀ i j, HasDerivAt (fun τ => M τ i j) (dM i j) t) →
      HasDerivAt (fun τ => cavityCapital (M τ) Y)
        ((N : ℝ)⁻¹ * Matrix.trace (cavityResponse (M t) Y * dM)) t := by
    intro M dM t hM_pd hdM hM
    have hproj := cavity_precision_projected hN hM_pd
    have hP_herm : (cavityPrecision (M t)).IsHermitian := hproj.2.1
    have hPt : (cavityPrecision (M t))ᵀ = cavityPrecision (M t) := isHermitian_transpose_eq hP_herm
    have hP_diag_pos : ∀ i : Fin N, 0 < cavityPrecision (M t) i i := hproj.2.2.2.2.2.2.2.1
    have hP_deriv := cavity_precision_derivative hN hM_pd hdM hM
    set P := cavityPrecision (M t)
    set dP := -(P * dM * P)
    set G := targetGram Y
    have hGt : Gᵀ = G := isHermitian_transpose_eq (targetGram_isHermitian Y)
    have hdMt : dMᵀ = dM := isHermitian_transpose_eq hdM
    have hG_const : ∀ i j, HasDerivAt (fun _ : ℝ => G i j) ((0 : Matrix (Fin N) (Fin N) ℝ) i j) t :=
      fun i j => hasDerivAt_const t (G i j)
    have hPG_deriv := hasDerivAt_matrix_mul hP_deriv hG_const
    have hPGP_deriv := hasDerivAt_matrix_mul hPG_deriv hP_deriv
    have hterm_deriv : ∀ i : Fin N,
        HasDerivAt
          (fun τ => (cavityPrecision (M τ) * G * cavityPrecision (M τ)) i i /
            (cavityPrecision (M τ) i i) ^ 2)
          ((-2 * (P * dM * P * G * P) i i) / (P i i) ^ 2 +
            2 * ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i) t := by
      intro i
      have hPii_ne : P i i ≠ 0 := (hP_diag_pos i).ne'
      have hf := hPGP_deriv i i
      have hnum_val : ((dP * G + P * (0 : Matrix (Fin N) (Fin N) ℝ)) * P + P * G * dP) i i =
          -2 * (P * dM * P * G * P) i i := by
        have hsym : (P * G * (P * dM * P)) i i = (P * dM * P * G * P) i i := by
          have htr : (P * dM * P * G * P)ᵀ = P * G * (P * dM * P) := by
            simp only [Matrix.transpose_mul, hPt, hdMt, hGt, Matrix.mul_assoc]
          have := congrFun (congrFun htr i) i
          simpa [Matrix.transpose_apply] using this.symm
        have hmat : (dP * G + P * (0 : Matrix (Fin N) (Fin N) ℝ)) * P + P * G * dP =
            -(P * dM * P * G * P) - P * G * (P * dM * P) := by
          simp only [dP, Matrix.mul_zero, add_zero, Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc]
          abel
        rw [hmat]
        simp only [Matrix.sub_apply, Matrix.neg_apply, hsym]
        ring
      have hf' : HasDerivAt
          (fun τ => (cavityPrecision (M τ) * G * cavityPrecision (M τ)) i i)
          (-2 * (P * dM * P * G * P) i i) t := by
        rw [← hnum_val]
        exact hf
      have hden : HasDerivAt (fun τ => (cavityPrecision (M τ) i i) ^ 2)
          (2 * P i i * dP i i) t := by
        have h2 := (hP_deriv i i).pow 2
        convert h2 using 1
        simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, P, dP]
      have hq := hf'.div hden (pow_ne_zero 2 hPii_ne)
      have hq_eq : ((-2 * (P * dM * P * G * P) i i) * (P i i) ^ 2 -
            (P * G * P) i i * (2 * P i i * dP i i)) / ((P i i) ^ 2) ^ 2 =
          (-2 * (P * dM * P * G * P) i i) / (P i i) ^ 2 +
            2 * ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i := by
        have hdPi : dP i i = -(P * dM * P) i i := rfl
        rw [hdPi]
        field_simp [hPii_ne]
        ring
      rw [hq_eq] at hq
      exact hq
    have hsum_deriv : HasDerivAt
        (fun τ => (-((2 * (N : ℝ))⁻¹)) * ∑ i : Fin N,
          (cavityPrecision (M τ) * G * cavityPrecision (M τ)) i i /
            (cavityPrecision (M τ) i i) ^ 2)
        ((-((2 * (N : ℝ))⁻¹)) * ∑ i : Fin N,
          ((-2 * (P * dM * P * G * P) i i) / (P i i) ^ 2 +
            2 * ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i)) t :=
      (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hterm_deriv i).const_mul (-((2 * (N : ℝ))⁻¹))
    have hval_eq : (-((2 * (N : ℝ))⁻¹)) * ∑ i : Fin N,
        ((-2 * (P * dM * P * G * P) i i) / (P i i) ^ 2 +
          2 * ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i) =
        (N : ℝ)⁻¹ * Matrix.trace (cavityResponse (M t) Y * dM) := by
      have htr1 : Matrix.trace ((P * cavityDiagD (M t) * P * G * P) * dM) =
          ∑ i : Fin N, (P * dM * P * G * P) i i / (P i i) ^ 2 := by
        have hcyc : Matrix.trace ((P * cavityDiagD (M t) * P * G * P) * dM) =
            Matrix.trace (cavityDiagD (M t) * (P * G * P * dM * P)) := by
          calc
            Matrix.trace ((P * cavityDiagD (M t) * P * G * P) * dM)
                = Matrix.trace (P * (cavityDiagD (M t) * P * G * P * dM)) := by
                    simp only [Matrix.mul_assoc]
            _ = Matrix.trace ((cavityDiagD (M t) * P * G * P * dM) * P) :=
                    Matrix.trace_mul_comm P _
            _ = Matrix.trace (cavityDiagD (M t) * (P * G * P * dM * P)) := by
                    simp only [Matrix.mul_assoc]
        rw [hcyc]
        simp only [cavityDiagD, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.diagonal_apply]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte]
          have hsym : (P * G * P * dM * P) i i = (P * dM * P * G * P) i i := by
            have htr : (P * dM * P * G * P)ᵀ = P * G * P * dM * P := by
              simp only [Matrix.transpose_mul, hPt, hdMt, hGt, Matrix.mul_assoc]
            have := congrFun (congrFun htr i) i
            simpa [Matrix.transpose_apply] using this.symm
          change (P i i)⁻¹ ^ 2 * (P * G * P * dM * P) i i = (P * dM * P * G * P) i i / (P i i) ^ 2
          rw [hsym, inv_pow, div_eq_mul_inv, mul_comm]
        · intro j _ hji; simp [hji.symm]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      have htr2 : Matrix.trace ((P * cavityDiagW (M t) Y * P) * dM) =
          ∑ i : Fin N, ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i := by
        have hcyc : Matrix.trace ((P * cavityDiagW (M t) Y * P) * dM) =
            Matrix.trace (cavityDiagW (M t) Y * (P * dM * P)) := by
          calc
            Matrix.trace ((P * cavityDiagW (M t) Y * P) * dM)
                = Matrix.trace (P * (cavityDiagW (M t) Y * P * dM)) := by
                    simp only [Matrix.mul_assoc]
            _ = Matrix.trace ((cavityDiagW (M t) Y * P * dM) * P) :=
                    Matrix.trace_mul_comm P _
            _ = Matrix.trace (cavityDiagW (M t) Y * (P * dM * P)) := by
                    simp only [Matrix.mul_assoc]
        rw [hcyc]
        simp only [cavityDiagW, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.diagonal_apply]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte]; rfl
        · intro j _ hji; simp [hji.symm]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      have hresp : Matrix.trace (cavityResponse (M t) Y * dM) =
          (∑ i : Fin N, (P * dM * P * G * P) i i / (P i i) ^ 2) -
          (∑ i : Fin N, ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i) := by
        unfold cavityResponse
        rw [Matrix.sub_mul, Matrix.trace_sub, htr1, htr2]
      rw [hresp, Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      have hsum_simp : ∑ i : Fin N, (-2 * (P * dM * P * G * P) i i) / (P i i) ^ 2 +
          ∑ i : Fin N, 2 * ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i =
          (-2) * ∑ i : Fin N, ((P * dM * P * G * P) i i / (P i i) ^ 2 -
            ((P * G * P) i i / (P i i) ^ 3) * (P * dM * P) i i) := by
        rw [← Finset.sum_add_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hsum_simp, mul_inv]
      ring
    rw [hval_eq] at hsum_deriv
    exact hsum_deriv
  refine ⟨hcore, ?_⟩
  intro K a B x dx t hB hM_pd hdx
  set M_fn : ℝ → Matrix (Fin N) (Fin N) ℝ := fun τ => channelBath a B (x τ)
  set dM : Matrix (Fin N) (Fin N) ℝ := ∑ ℓ : Fin K, (a ℓ * dx ℓ) • B ℓ
  have hdM_herm : dM.IsHermitian := by
    apply isHermitian_of_transpose_eq
    simp only [dM, Matrix.transpose_sum, Matrix.transpose_smul]
    refine Finset.sum_congr rfl fun ℓ _ => by rw [isHermitian_transpose_eq (hB ℓ)]
  have hM_deriv : ∀ i j, HasDerivAt (fun τ => M_fn τ i j) (dM i j) t := by
    intro i j
    have hfn : (fun τ => M_fn τ i j) = fun τ => ∑ ℓ : Fin K, (a ℓ * x τ ℓ) * B ℓ i j := by
      funext τ
      simp [M_fn, channelBath, Matrix.sum_apply]
    have hval : dM i j = ∑ ℓ : Fin K, (a ℓ * dx ℓ) * B ℓ i j := by
      simp [dM, Matrix.sum_apply]
    rw [hfn, hval]
    exact HasDerivAt.fun_sum (u := Finset.univ) fun ℓ _ => ((hdx ℓ).const_mul (a ℓ)).mul_const (B ℓ i j)
  have hgrad := hcore M_fn dM t hM_pd hdM_herm hM_deriv
  have hlin : (N : ℝ)⁻¹ * Matrix.trace (cavityResponse (M_fn t) Y * dM) =
      ∑ ℓ : Fin K, a ℓ * cavityDrive (M_fn t) Y (B ℓ) * dx ℓ := by
    dsimp only [dM, cavityDrive]
    rw [Matrix.mul_sum, trace_sum', Finset.mul_sum]
    refine Finset.sum_congr rfl fun ℓ _ => ?_
    rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
    ring
  rw [hlin] at hgrad
  exact hgrad

/-! ### 5. Exact Scale Invariance, Orthogonal Invariance & Weighted Euler Law (`cavity_scale_euler`) -/

/-- **Theorem 5 — Scale Invariance, Orthogonal Invariance & Weighted Euler Law (`cavity_scale_euler`).** -/
theorem cavity_scale_euler {N D K : ℕ} (hN : 2 ≤ N)
    {M : Matrix (Fin N) (Fin N) ℝ} (hM : M.PosDef)
    (Y : Matrix (Fin N) (Fin D) ℝ) :
    (∀ {s : ℝ}, 0 < s → cavityCapital (s • M) Y = cavityCapital M Y) ∧
    (∀ (O : Matrix (Fin D) (Fin D) ℝ), O * Oᵀ = 1 →
      cavityCapital M (Y * O) = cavityCapital M Y) ∧
    (∀ (a x : Fin K → ℝ) (B : Fin K → Matrix (Fin N) (Fin N) ℝ),
      M = channelBath a B x →
      ∑ ℓ : Fin K, a ℓ * x ℓ * cavityDrive M Y (B ℓ) = 0) := by
  have hproj := cavity_precision_projected hN hM
  have hPMP : cavityPrecision M * M * cavityPrecision M = cavityPrecision M := hproj.2.2.2.2.1
  have hP_diag_pos : ∀ i : Fin N, 0 < cavityPrecision M i i := hproj.2.2.2.2.2.2.2.1
  refine ⟨?_, ?_, ?_⟩
  · -- Exact scale invariance E_cav(s • M, Y) = E_cav(M, Y)
    intro s hs
    have hs_ne : s ≠ 0 := hs.ne'
    have hsM_pd : (s • M).PosDef := by
      refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ ?_
      · apply isHermitian_of_transpose_eq
        rw [Matrix.transpose_smul, isHermitian_transpose_eq hM.isHermitian]
      · intro v hv
        rw [smul_mulVec', dotProduct_smul, smul_eq_mul]
        exact mul_pos hs (hM.dotProduct_mulVec_pos hv)
    have hsM_inv : (s • M)⁻¹ = s⁻¹ • M⁻¹ := by
      have hmul : (s • M) * (s⁻¹ • M⁻¹) = 1 := by
        rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs_ne, one_smul,
          posDef_mul_inv hM]
      calc
        (s • M)⁻¹ = (s • M)⁻¹ * (1 : Matrix (Fin N) (Fin N) ℝ) := (Matrix.mul_one _).symm
        _ = (s • M)⁻¹ * ((s • M) * (s⁻¹ • M⁻¹)) := by rw [hmul]
        _ = ((s • M)⁻¹ * (s • M)) * (s⁻¹ • M⁻¹) := (Matrix.mul_assoc _ _ _).symm
        _ = s⁻¹ • M⁻¹ := by rw [posDef_inv_mul hsM_pd, Matrix.one_mul]
    have hP_scale : cavityPrecision (s • M) = s⁻¹ • cavityPrecision M := by
      unfold cavityPrecision invOnesSum
      rw [hsM_inv]
      have hq1 : (s⁻¹ • M⁻¹) *ᵥ onesVec N = s⁻¹ • (M⁻¹ *ᵥ onesVec N) := smul_mulVec' _ _ _
      have hsum : onesVec N ⬝ᵥ (s⁻¹ • (M⁻¹ *ᵥ onesVec N)) =
          s⁻¹ * (onesVec N ⬝ᵥ (M⁻¹ *ᵥ onesVec N)) := by
        rw [dotProduct_smul, smul_eq_mul]
      have hvm : Matrix.vecMulVec (s⁻¹ • (M⁻¹ *ᵥ onesVec N)) (s⁻¹ • (M⁻¹ *ᵥ onesVec N)) =
          (s⁻¹ * s⁻¹) • Matrix.vecMulVec (M⁻¹ *ᵥ onesVec N) (M⁻¹ *ᵥ onesVec N) := by
        ext i j; simp [Matrix.vecMulVec]; ring
      rw [hq1, hsum, hvm, mul_inv, inv_inv, smul_smul]
      have hcoef : s * (onesVec N ⬝ᵥ (M⁻¹ *ᵥ onesVec N))⁻¹ * (s⁻¹ * s⁻¹) =
          s⁻¹ * (onesVec N ⬝ᵥ (M⁻¹ *ᵥ onesVec N))⁻¹ := by
        field_simp [hs_ne]
      rw [hcoef, ← smul_smul, ← smul_sub]
    unfold cavityCapital
    rw [hP_scale]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hPii_ne : cavityPrecision M i i ≠ 0 := (hP_diag_pos i).ne'
    simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_apply, smul_eq_mul]
    field_simp [hs_ne, hPii_ne]
  · -- Exact orthogonal invariance E_cav(M, Y * O) = E_cav(M, Y)
    intro O hO
    unfold cavityCapital targetGram
    have hG : (Y * O) * (Y * O)ᵀ = Y * Yᵀ := by
      rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc O Oᵀ Yᵀ, hO, Matrix.one_mul]
    rw [hG]
  · -- Exact weighted Euler identity ∑ ℓ a_ℓ x_ℓ c_ℓ = 0
    intro a x B hMB
    have hsum : ∑ ℓ : Fin K, a ℓ * x ℓ * cavityDrive M Y (B ℓ) =
        (N : ℝ)⁻¹ * Matrix.trace (cavityResponse M Y * M) := by
      have hmul : cavityResponse M Y * M = ∑ ℓ : Fin K, (a ℓ * x ℓ) • (cavityResponse M Y * B ℓ) := by
        conv_lhs => arg 2; rw [hMB]
        dsimp only [channelBath]
        rw [Matrix.mul_sum]
        refine Finset.sum_congr rfl fun ℓ _ => Matrix.mul_smul _ _ _
      rw [hmul, trace_sum', Finset.mul_sum]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      dsimp only [cavityDrive]
      rw [Matrix.trace_smul, smul_eq_mul]
      ring
    rw [hsum]
    set P := cavityPrecision M
    set G := targetGram Y
    have htr_zero : Matrix.trace (cavityResponse M Y * M) = 0 := by
      unfold cavityResponse
      rw [Matrix.sub_mul, Matrix.trace_sub]
      have h1 : Matrix.trace (P * cavityDiagD M * P * G * P * M) =
          ∑ i : Fin N, (P * G * P) i i / (P i i) ^ 2 := by
        have hcyc : Matrix.trace (P * cavityDiagD M * P * G * P * M) =
            Matrix.trace (cavityDiagD M * (P * G * (P * M * P))) := by
          calc
            Matrix.trace (P * cavityDiagD M * P * G * P * M)
                = Matrix.trace (P * (cavityDiagD M * P * G * P * M)) := by
                    simp only [Matrix.mul_assoc]
            _ = Matrix.trace ((cavityDiagD M * P * G * P * M) * P) := Matrix.trace_mul_comm P _
            _ = Matrix.trace (cavityDiagD M * (P * G * (P * M * P))) := by
                    simp only [Matrix.mul_assoc]
        rw [hcyc, hPMP]
        simp only [cavityDiagD, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.diagonal_apply]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte]
          change (P i i)⁻¹ ^ 2 * (P * G * P) i i = (P * G * P) i i / (P i i) ^ 2
          rw [inv_pow, div_eq_mul_inv, mul_comm]
        · intro j _ hji; simp [hji.symm]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      have h2 : Matrix.trace (P * cavityDiagW M Y * P * M) =
          ∑ i : Fin N, (P * G * P) i i / (P i i) ^ 2 := by
        have hcyc : Matrix.trace (P * cavityDiagW M Y * P * M) =
            Matrix.trace (cavityDiagW M Y * (P * M * P)) := by
          calc
            Matrix.trace (P * cavityDiagW M Y * P * M)
                = Matrix.trace (P * (cavityDiagW M Y * P * M)) := by simp only [Matrix.mul_assoc]
            _ = Matrix.trace ((cavityDiagW M Y * P * M) * P) := Matrix.trace_mul_comm P _
            _ = Matrix.trace (cavityDiagW M Y * (P * M * P)) := by simp only [Matrix.mul_assoc]
        rw [hcyc, hPMP]
        simp only [cavityDiagW, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.diagonal_apply]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i]
        · simp only [↓reduceIte]
          change ((P * G * P) i i / (P i i) ^ 3) * P i i = (P * G * P) i i / (P i i) ^ 2
          have hPii_ne : P i i ≠ 0 := (hP_diag_pos i).ne'
          field_simp [hPii_ne]
        · intro j _ hji; simp [hji.symm]
        · intro hi; exact (hi (Finset.mem_univ i)).elim
      rw [h1, h2, sub_self]
    rw [htr_zero, mul_zero]

/-! ### 6. Conserved-Resource Onsager Cavity CLR Ascent (`cavity_clr_conserved_ascent`) -/

/-- **Theorem 6 — Conserved-Resource Onsager Cavity CLR Ascent (`cavity_clr_conserved_ascent`).** -/
theorem cavity_clr_conserved_ascent {N D K : ℕ} (hN : 2 ≤ N) (hK : 0 < K)
    (a : Fin K → ℝ) (ha : ∀ ℓ, 0 < a ℓ)
    (B : Fin K → Matrix (Fin N) (Fin N) ℝ) (hB : ∀ ℓ, (B ℓ).IsHermitian)
    (Y : Matrix (Fin N) (Fin D) ℝ) {η : ℝ} (hη : 0 ≤ η)
    (x : ℝ → Fin K → ℝ) (t : ℝ)
    (hxt : ∀ ℓ, 0 < x t ℓ)
    (hM_pd : (channelBath a B (x t)).PosDef)
    (hdx : ∀ ℓ, HasDerivAt (fun τ => x τ ℓ)
      (η * Foundation.Bessel.R0 (x t ℓ) *
        (cavityDrive (channelBath a B (x t)) Y (B ℓ) -
          cavityChemPot a (x t) (fun m => cavityDrive (channelBath a B (x t)) Y (B m)))) t) :
    HasDerivAt (fun τ => ∑ ℓ : Fin K, a ℓ * x τ ℓ) 0 t ∧
    HasDerivAt (fun τ => cavityCapital (channelBath a B (x τ)) Y)
      (η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) *
        (cavityDrive (channelBath a B (x t)) Y (B ℓ) -
          cavityChemPot a (x t) (fun m => cavityDrive (channelBath a B (x t)) Y (B m))) ^ 2) t ∧
    0 ≤ η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) *
      (cavityDrive (channelBath a B (x t)) Y (B ℓ) -
        cavityChemPot a (x t) (fun m => cavityDrive (channelBath a B (x t)) Y (B m))) ^ 2 := by
  set M := channelBath a B (x t)
  set c : Fin K → ℝ := fun ℓ => cavityDrive M Y (B ℓ)
  set μ := cavityChemPot a (x t) c
  set dx : Fin K → ℝ := fun ℓ => η * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ)
  have hR0_pos : ∀ ℓ, 0 < Foundation.Bessel.R0 (x t ℓ) :=
    fun ℓ => Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x t ℓ) (hxt ℓ)
  have hden_pos : 0 < ∑ m : Fin K, a m * Foundation.Bessel.R0 (x t m) := by
    refine Finset.sum_pos (fun m _ => mul_pos (ha m) (hR0_pos m)) ?_
    exact ⟨⟨0, hK⟩, Finset.mem_univ _⟩
  have hden_ne : (∑ m : Fin K, a m * Foundation.Bessel.R0 (x t m)) ≠ 0 := hden_pos.ne'
  have hsum_zero : ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) = 0 := by
    have hsplit : ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) =
        (∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * c ℓ) -
        μ * (∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ)) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => by ring
    rw [hsplit]
    have hμ : μ * (∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ)) =
        ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * c ℓ :=
      div_mul_cancel₀ _ hden_ne
    linarith
  have hbudget : HasDerivAt (fun τ => ∑ ℓ : Fin K, a ℓ * x τ ℓ) 0 t := by
    have hd : HasDerivAt (fun τ => ∑ ℓ : Fin K, a ℓ * x τ ℓ) (∑ ℓ : Fin K, a ℓ * dx ℓ) t :=
      HasDerivAt.fun_sum (u := Finset.univ) fun ℓ _ => (hdx ℓ).const_mul (a ℓ)
    have hval : ∑ ℓ : Fin K, a ℓ * dx ℓ = 0 := by
      have hfac : ∑ ℓ : Fin K, a ℓ * dx ℓ =
          η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ℓ _ => by simp only [dx]; ring
      rw [hfac, hsum_zero, mul_zero]
    rw [hval] at hd
    exact hd
  have hcap := (cavity_capital_gradient hN Y).2 a B x dx t hB hM_pd hdx
  have hascent_eq : ∑ ℓ : Fin K, a ℓ * c ℓ * dx ℓ =
      η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) ^ 2 := by
    have hdiff : (∑ ℓ : Fin K, a ℓ * c ℓ * dx ℓ) -
        η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) ^ 2 =
        η * μ * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => by simp only [dx]; ring
    rw [hsum_zero, mul_zero] at hdiff
    linarith
  have hnonneg : 0 ≤ η * ∑ ℓ : Fin K, a ℓ * Foundation.Bessel.R0 (x t ℓ) * (c ℓ - μ) ^ 2 :=
    mul_nonneg hη (Finset.sum_nonneg fun ℓ _ =>
      mul_nonneg (mul_nonneg (ha ℓ).le (hR0_pos ℓ).le) (sq_nonneg _))
  rw [hascent_eq] at hcap
  exact ⟨hbudget, hcap, hnonneg⟩

/-! ### 7. First-Zero Exclusion Positivity & SPD Preservation (`cavity_clr_positive`) -/

/-- **Theorem 7 — First-Zero Exclusion Positivity & SPD Preservation (`cavity_clr_positive`).** -/
theorem cavity_clr_positive {N K : ℕ} (hK : 0 < K)
    (a : Fin K → ℝ) (ha : ∀ ℓ, 0 < a ℓ)
    {η C T : ℝ} (hη : 0 ≤ η) (hC : 0 ≤ C) (_hT : 0 ≤ T)
    (x : ℝ → Fin K → ℝ) (c : ℝ → Fin K → ℝ)
    (hx0 : ∀ ℓ, 0 < x 0 ℓ)
    (hx_cont : ∀ ℓ, ContinuousOn (fun τ => x τ ℓ) (Set.Icc 0 T))
    (hode : ∀ s ∈ Set.Icc 0 T, (∀ m, 0 < x s m) →
      (∀ ℓ, |c s ℓ| ≤ C) ∧
      (∀ ℓ, HasDerivAt (fun τ => x τ ℓ)
        (η * Foundation.Bessel.R0 (x s ℓ) * (c s ℓ - cavityChemPot a (x s) (c s))) s)) :
    (∀ t ∈ Set.Icc 0 T, ∀ ℓ : Fin K, x 0 ℓ * Real.exp (-(η * C) * t) ≤ x t ℓ ∧ 0 < x t ℓ) ∧
    (∀ (B : Fin K → Matrix (Fin N) (Fin N) ℝ),
      B ⟨0, hK⟩ = (1 : Matrix (Fin N) (Fin N) ℝ) →
      (∀ ℓ : Fin K, ℓ ≠ ⟨0, hK⟩ → (B ℓ).PosSemidef) →
      ∀ t ∈ Set.Icc 0 T, (channelBath a B (x t)).PosDef) := by
  set α := η * C
  have hμ_bound : ∀ s ∈ Set.Icc 0 T, (∀ m, 0 < x s m) → |cavityChemPot a (x s) (c s)| ≤ C := by
    intro s hs hpos
    have hcb := (hode s hs hpos).1
    have hR0 : ∀ m, 0 < Foundation.Bessel.R0 (x s m) :=
      fun m => Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x s m) (hpos m)
    have hden_pos : 0 < ∑ m : Fin K, a m * Foundation.Bessel.R0 (x s m) :=
      Finset.sum_pos (fun m _ => mul_pos (ha m) (hR0 m)) ⟨⟨0, hK⟩, Finset.mem_univ _⟩
    rw [cavityChemPot, abs_div, abs_of_pos hden_pos, div_le_iff₀ hden_pos]
    calc
      |∑ m : Fin K, a m * Foundation.Bessel.R0 (x s m) * c s m|
          ≤ ∑ m : Fin K, |a m * Foundation.Bessel.R0 (x s m) * c s m| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ m : Fin K, a m * Foundation.Bessel.R0 (x s m) * |c s m| := by
            refine Finset.sum_congr rfl fun m _ => ?_
            rw [abs_mul, abs_of_pos (mul_pos (ha m) (hR0 m))]
      _ ≤ ∑ m : Fin K, a m * Foundation.Bessel.R0 (x s m) * C :=
            Finset.sum_le_sum fun m _ =>
              mul_le_mul_of_nonneg_left (hcb m) (mul_pos (ha m) (hR0 m)).le
      _ = C * ∑ m : Fin K, a m * Foundation.Bessel.R0 (x s m) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun m _ => by ring
  set w : Fin K → ℝ → ℝ := fun ℓ τ => Real.exp (α * τ) * x τ ℓ
  have hw_deriv : ∀ s ∈ Set.Icc 0 T, (∀ m, 0 < x s m) → ∀ ℓ : Fin K,
      HasDerivAt (w ℓ)
        (Real.exp (α * s) * (α * x s ℓ + η * Foundation.Bessel.R0 (x s ℓ) *
          (c s ℓ - cavityChemPot a (x s) (c s)))) s := by
    intro s hs hpos ℓ
    have hexp : HasDerivAt (fun τ => Real.exp (α * τ)) (Real.exp (α * s) * α) s := by
      have hmul : HasDerivAt (fun τ => α * τ) α s := by
        simpa using (hasDerivAt_id s).const_mul α
      exact hmul.exp
    have hprod := hexp.mul ((hode s hs hpos).2 ℓ)
    convert hprod using 1
    ring
  have hw_deriv_nn : ∀ s ∈ Set.Icc 0 T, (∀ m, 0 < x s m) → ∀ ℓ : Fin K,
      0 ≤ deriv (w ℓ) s := by
    intro s hs hpos ℓ
    rw [(hw_deriv s hs hpos ℓ).deriv]
    refine mul_nonneg (Real.exp_pos _).le ?_
    have hc_lo : -C ≤ c s ℓ := (abs_le.mp ((hode s hs hpos).1 ℓ)).1
    have hμ_hi : cavityChemPot a (x s) (c s) ≤ C := (abs_le.mp (hμ_bound s hs hpos)).2
    have hdiff_lo : -(2 * C) ≤ c s ℓ - cavityChemPot a (x s) (c s) := by linarith
    have hR0_pos : 0 < Foundation.Bessel.R0 (x s ℓ) :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x s ℓ) (hpos ℓ)
    have hR0_lt : Foundation.Bessel.R0 (x s ℓ) < x s ℓ / 2 := R0_lt_half (hpos ℓ)
    have h1 : -(x s ℓ * C) ≤ Foundation.Bessel.R0 (x s ℓ) * (c s ℓ - cavityChemPot a (x s) (c s)) := by
      calc
        -(x s ℓ * C) = (x s ℓ / 2) * (-(2 * C)) := by ring
        _ ≤ Foundation.Bessel.R0 (x s ℓ) * (-(2 * C)) := by nlinarith
        _ ≤ Foundation.Bessel.R0 (x s ℓ) * (c s ℓ - cavityChemPot a (x s) (c s)) :=
              mul_le_mul_of_nonneg_left hdiff_lo hR0_pos.le
    have h2 := mul_le_mul_of_nonneg_left h1 hη
    dsimp only [α]
    linarith
  have hpos_all : ∀ s ∈ Set.Icc 0 T, ∀ ℓ : Fin K, 0 < x s ℓ := by
    by_contra hnot
    push Not at hnot
    set S : Set ℝ := {s ∈ Set.Icc 0 T | ∃ ℓ : Fin K, x s ℓ ≤ 0}
    have hS_ne : S.Nonempty := by
      rcases hnot with ⟨s, hs, ℓ, hle⟩
      exact ⟨s, hs, ℓ, hle⟩
    have hS_closed : IsClosed S := by
      have heq : S = ⋃ ℓ : Fin K, {s ∈ Set.Icc 0 T | x s ℓ ≤ 0} := by
        ext s; simp [S]
      rw [heq]
      refine isClosed_iUnion_of_finite fun ℓ => ?_
      have hsub : {s ∈ Set.Icc 0 T | x s ℓ ≤ 0} = Set.Icc 0 T ∩ (fun τ => x τ ℓ) ⁻¹' Set.Iic 0 := rfl
      rw [hsub]
      exact (hx_cont ℓ).preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic
    have hS_bdd : BddBelow S := ⟨0, fun s hs => hs.1.1⟩
    set t0 := sInf S
    have ht0_mem : t0 ∈ S := hS_closed.csInf_mem hS_ne hS_bdd
    have ht0_Icc : t0 ∈ Set.Icc 0 T := ht0_mem.1
    rcases ht0_mem.2 with ⟨ℓ0, hle0⟩
    have _ht0_pos : 0 < t0 := by
      rcases lt_or_eq_of_le ht0_Icc.1 with hlt | heq
      · exact hlt
      · exfalso
        have : x 0 ℓ0 ≤ 0 := by rwa [← heq] at hle0
        linarith [hx0 ℓ0]
    have hpos_before : ∀ s ∈ Set.Ico 0 t0, ∀ m : Fin K, 0 < x s m := by
      intro s hs m
      by_contra hnm
      push Not at hnm
      have hs_mem : s ∈ S := ⟨⟨hs.1, le_trans hs.2.le ht0_Icc.2⟩, m, hnm⟩
      have hle_s : t0 ≤ s := csInf_le hS_bdd hs_mem
      linarith [hs.2]
    have hw_cont : ContinuousOn (w ℓ0) (Set.Icc 0 t0) :=
      ((Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn).mul
        ((hx_cont ℓ0).mono (Set.Icc_subset_Icc_right ht0_Icc.2))
    have hw_mono : MonotoneOn (w ℓ0) (Set.Icc 0 t0) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t0) hw_cont
      · intro s hs
        rw [interior_Icc] at hs
        have hsT : s ∈ Set.Icc 0 T := ⟨hs.1.le, le_trans hs.2.le ht0_Icc.2⟩
        exact (hw_deriv s hsT (hpos_before s ⟨hs.1.le, hs.2⟩) ℓ0).differentiableAt.differentiableWithinAt
      · intro s hs
        rw [interior_Icc] at hs
        have hsT : s ∈ Set.Icc 0 T := ⟨hs.1.le, le_trans hs.2.le ht0_Icc.2⟩
        exact hw_deriv_nn s hsT (hpos_before s ⟨hs.1.le, hs.2⟩) ℓ0
    have hge : w ℓ0 0 ≤ w ℓ0 t0 :=
      hw_mono (Set.left_mem_Icc.mpr ht0_Icc.1) (Set.right_mem_Icc.mpr ht0_Icc.1) ht0_Icc.1
    have hw0 : w ℓ0 0 = x 0 ℓ0 := by simp [w]
    have hwt0 : w ℓ0 t0 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le hle0
    linarith [hx0 ℓ0]
  have hpart1 : ∀ t ∈ Set.Icc 0 T, ∀ ℓ : Fin K, x 0 ℓ * Real.exp (-(η * C) * t) ≤ x t ℓ ∧ 0 < x t ℓ := by
    intro t ht ℓ
    have hw_cont : ContinuousOn (w ℓ) (Set.Icc 0 t) :=
      ((Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn).mul
        ((hx_cont ℓ).mono (Set.Icc_subset_Icc_right ht.2))
    have hw_mono : MonotoneOn (w ℓ) (Set.Icc 0 t) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t) hw_cont
      · intro s hs
        rw [interior_Icc] at hs
        have hsT : s ∈ Set.Icc 0 T := ⟨hs.1.le, le_trans hs.2.le ht.2⟩
        exact (hw_deriv s hsT (hpos_all s hsT) ℓ).differentiableAt.differentiableWithinAt
      · intro s hs
        rw [interior_Icc] at hs
        have hsT : s ∈ Set.Icc 0 T := ⟨hs.1.le, le_trans hs.2.le ht.2⟩
        exact hw_deriv_nn s hsT (hpos_all s hsT) ℓ
    have hge : w ℓ 0 ≤ w ℓ t :=
      hw_mono (Set.left_mem_Icc.mpr ht.1) (Set.right_mem_Icc.mpr ht.1) ht.1
    have hw0 : w ℓ 0 = x 0 ℓ := by simp [w]
    rw [hw0] at hge
    have hmul := mul_le_mul_of_nonneg_left hge (Real.exp_pos (-α * t)).le
    have hcan : Real.exp (-α * t) * Real.exp (α * t) = 1 := by
      rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
    have hbound : x 0 ℓ * Real.exp (-α * t) ≤ x t ℓ := by
      calc
        x 0 ℓ * Real.exp (-α * t) = Real.exp (-α * t) * x 0 ℓ := mul_comm _ _
        _ ≤ Real.exp (-α * t) * (Real.exp (α * t) * x t ℓ) := hmul
        _ = (Real.exp (-α * t) * Real.exp (α * t)) * x t ℓ := by ring
        _ = x t ℓ := by rw [hcan, one_mul]
    exact ⟨hbound, hpos_all t ht ℓ⟩
  refine ⟨hpart1, ?_⟩
  intro B hB0 hBpsd t ht
  have hB_herm : ∀ ℓ : Fin K, (B ℓ).IsHermitian := by
    intro ℓ
    by_cases h0 : ℓ = ⟨0, hK⟩
    · subst h0; rw [hB0]; exact Matrix.isHermitian_one
    · exact (hBpsd ℓ h0).isHermitian
  have hM_herm : (channelBath a B (x t)).IsHermitian := by
    apply isHermitian_of_transpose_eq
    simp only [channelBath, Matrix.transpose_sum, Matrix.transpose_smul]
    refine Finset.sum_congr rfl fun ℓ _ => by rw [isHermitian_transpose_eq (hB_herm ℓ)]
  refine Matrix.PosDef.of_dotProduct_mulVec_pos hM_herm ?_
  intro v hv
  have hquad : star v ⬝ᵥ (channelBath a B (x t) *ᵥ v) =
      ∑ ℓ : Fin K, (a ℓ * x t ℓ) * (star v ⬝ᵥ (B ℓ *ᵥ v)) := by
    unfold channelBath
    rw [Matrix.sum_mulVec, dotProduct_sum]
    refine Finset.sum_congr rfl fun ℓ _ => ?_
    rw [smul_mulVec', dotProduct_smul, smul_eq_mul]
  rw [hquad]
  have hv_pos : 0 < star v ⬝ᵥ v := by
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hv
    simp only [star_trivial, dotProduct]
    refine Finset.sum_pos' (fun j _ => mul_self_nonneg (v j)) ?_
    exact ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
  refine Finset.sum_pos' ?_ ?_
  · intro ℓ _
    have hcoef_pos : 0 < a ℓ * x t ℓ := mul_pos (ha ℓ) (hpos_all t ht ℓ)
    by_cases h0 : ℓ = ⟨0, hK⟩
    · subst h0
      rw [hB0, Matrix.one_mulVec]
      exact (mul_pos hcoef_pos hv_pos).le
    · exact mul_nonneg hcoef_pos.le ((hBpsd ℓ h0).dotProduct_mulVec_nonneg v)
  · refine ⟨⟨0, hK⟩, Finset.mem_univ _, ?_⟩
    rw [hB0, Matrix.one_mulVec]
    exact mul_pos (mul_pos (ha ⟨0, hK⟩) (hpos_all t ht ⟨0, hK⟩)) hv_pos

/-! ### 8. Exact 1D `cav_gamma_only` Restriction (`cavity_gamma_restriction`) -/

/-- Restricted 1D composition-preserving state `x(u)` with `x_0 = u` and
`x_ℓ = (Budget - u) * p_ℓ / a_ℓ` for `ℓ ≥ 1`. -/
def gammaOnlyState {L : ℕ} (Budget : ℝ) (a p : Fin L → ℝ) (u : ℝ) : Fin (L + 1) → ℝ :=
  Fin.cons (α := fun _ => ℝ) u (fun ℓ => (Budget - u) * p ℓ / a ℓ)

/-- Channel weight vector `(1, a_1, ..., a_L)` with thermal floor weight `a_0 = 1`. -/
def bathWeights {L : ℕ} (a : Fin L → ℝ) : Fin (L + 1) → ℝ :=
  Fin.cons (α := fun _ => ℝ) (1 : ℝ) a

/-- Effective 1D mobility denominator `1 / R₀(u) + ∑_ℓ p_ℓ² / (a_ℓ R₀(x_ℓ))`. -/
def gammaOnlyDenom {L : ℕ} (Budget : ℝ) (a p : Fin L → ℝ) (u : ℝ) : ℝ :=
  (Foundation.Bessel.R0 u)⁻¹ +
    ∑ ℓ : Fin L, (p ℓ) ^ 2 / (a ℓ * Foundation.Bessel.R0 ((Budget - u) * p ℓ / a ℓ))

/-- **Theorem 8 — Exact 1D `cav_gamma_only` Restriction (`cavity_gamma_restriction`).** -/
theorem cavity_gamma_restriction {N D L : ℕ} (hN : 2 ≤ N) (hL : 0 < L)
    (Budget : ℝ) (a p : Fin L → ℝ)
    (ha : ∀ ℓ, 0 < a ℓ) (hp : ∀ ℓ, 0 < p ℓ) (hp_sum : ∑ ℓ : Fin L, p ℓ = 1)
    (B : Fin (L + 1) → Matrix (Fin N) (Fin N) ℝ) (hB : ∀ k, (B k).IsHermitian)
    (Y : Matrix (Fin N) (Fin D) ℝ) {η : ℝ} (hη : 0 ≤ η) :
    (∀ u : ℝ, u < Budget →
      (∑ k : Fin (L + 1), bathWeights a k * gammaOnlyState Budget a p u k = Budget) ∧
      (∀ ℓ : Fin L, a ℓ * gammaOnlyState Budget a p u ℓ.succ / (Budget - u) = p ℓ)) ∧
    (∀ (u : ℝ → ℝ) (t : ℝ),
      0 < u t → u t < Budget →
      (channelBath (bathWeights a) B (gammaOnlyState Budget a p (u t))).PosDef →
      let M := channelBath (bathWeights a) B (gammaOnlyState Budget a p (u t))
      let Δc := cavityDrive M Y (B 0) - ∑ ℓ : Fin L, p ℓ * cavityDrive M Y (B ℓ.succ)
      let den := gammaOnlyDenom Budget a p (u t)
      HasDerivAt u (η * Δc / den) t →
      0 < den ∧
      HasDerivAt (fun τ => cavityCapital
          (channelBath (bathWeights a) B (gammaOnlyState Budget a p (u τ))) Y)
        (η * Δc ^ 2 / den) t ∧
      0 ≤ η * Δc ^ 2 / den) ∧
    (∀ u : ℝ, 0 < u → u < Budget →
      (∀ ℓ : Fin L, a ℓ = (L : ℝ)⁻¹) →
      (∀ ℓ : Fin L, p ℓ = (L : ℝ)⁻¹) →
      (gammaOnlyDenom Budget a p u)⁻¹ =
        Foundation.Bessel.R0 u * Foundation.Bessel.R0 (Budget - u) /
          (Foundation.Bessel.R0 u + Foundation.Bessel.R0 (Budget - u))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro u hu
    have hBu_ne : Budget - u ≠ 0 := (sub_pos.mpr hu).ne'
    constructor
    · rw [Fin.sum_univ_succ]
      simp only [bathWeights, gammaOnlyState, Fin.cons_zero, Fin.cons_succ, one_mul]
      have hsum : ∑ ℓ : Fin L, a ℓ * ((Budget - u) * p ℓ / a ℓ) = Budget - u := by
        have hterm : ∀ ℓ : Fin L, a ℓ * ((Budget - u) * p ℓ / a ℓ) = (Budget - u) * p ℓ := by
          intro ℓ; field_simp [(ha ℓ).ne']
        simp_rw [hterm, ← Finset.mul_sum, hp_sum, mul_one]
      rw [hsum]; ring
    · intro ℓ
      simp only [gammaOnlyState, Fin.cons_succ]
      field_simp [(ha ℓ).ne', hBu_ne]
  · intro u t hu_pos hu_lt hM_pd M Δc den hdu
    have hR0_u : 0 < Foundation.Bessel.R0 (u t) :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (u t) hu_pos
    have hBu_pos : 0 < Budget - u t := sub_pos.mpr hu_lt
    have hR0_x : ∀ ℓ : Fin L, 0 < Foundation.Bessel.R0 ((Budget - u t) * p ℓ / a ℓ) := fun ℓ =>
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _
        (div_pos (mul_pos hBu_pos (hp ℓ)) (ha ℓ))
    have hden_pos : 0 < den := by
      dsimp only [den, gammaOnlyDenom]
      have hterm_nn : 0 ≤ ∑ ℓ : Fin L,
          (p ℓ) ^ 2 / (a ℓ * Foundation.Bessel.R0 ((Budget - u t) * p ℓ / a ℓ)) :=
        Finset.sum_nonneg fun ℓ _ =>
          div_nonneg (sq_nonneg _) (mul_pos (ha ℓ) (hR0_x ℓ)).le
      linarith [inv_pos.mpr hR0_u]
    set x_fn : ℝ → Fin (L + 1) → ℝ := fun τ => gammaOnlyState Budget a p (u τ)
    set du_val := η * Δc / den
    set dx : Fin (L + 1) → ℝ := Fin.cons (α := fun _ => ℝ) du_val (fun ℓ => -(du_val * p ℓ / a ℓ))
    have hdx : ∀ k : Fin (L + 1), HasDerivAt (fun τ => x_fn τ k) (dx k) t := by
      refine Fin.cases ?_ ?_
      · simpa [x_fn, gammaOnlyState, dx, du_val] using hdu
      · intro ℓ
        have hfn : (fun τ => x_fn τ ℓ.succ) = fun τ => (Budget - u τ) * (p ℓ / a ℓ) := by
          funext τ; simp [x_fn, gammaOnlyState]; ring
        rw [hfn]
        have hd1 : HasDerivAt (fun τ => Budget - u τ) (-du_val) t := by
          simpa using hdu.const_sub Budget
        have hd2 := hd1.mul_const (p ℓ / a ℓ)
        convert hd2 using 1
        simp [dx]; ring
    have hcap := (cavity_capital_gradient hN Y).2 (bathWeights a) B x_fn dx t hB hM_pd hdx
    have hsum_eq : ∑ k : Fin (L + 1), bathWeights a k * cavityDrive M Y (B k) * dx k =
        η * Δc ^ 2 / den := by
      rw [Fin.sum_univ_succ]
      simp only [bathWeights, Fin.cons_zero, Fin.cons_succ, one_mul, dx]
      have htail : ∑ ℓ : Fin L, a ℓ * cavityDrive M Y (B ℓ.succ) * -(du_val * p ℓ / a ℓ) =
          -du_val * ∑ ℓ : Fin L, p ℓ * cavityDrive M Y (B ℓ.succ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ℓ _ => ?_
        field_simp [(ha ℓ).ne']
      rw [htail]
      have hfac : cavityDrive M Y (B 0) * du_val +
          -du_val * ∑ ℓ : Fin L, p ℓ * cavityDrive M Y (B ℓ.succ) = du_val * Δc := by
        dsimp only [Δc]; ring
      rw [hfac]
      dsimp only [du_val]
      ring
    rw [hsum_eq] at hcap
    exact ⟨hden_pos, hcap, div_nonneg (mul_nonneg hη (sq_nonneg _)) hden_pos.le⟩
  · intro u hu_pos hu_lt ha_unif hp_unif
    have hL_ne : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hL)
    have hR0_u : 0 < Foundation.Bessel.R0 u :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos u hu_pos
    have hR0_bu : 0 < Foundation.Bessel.R0 (Budget - u) :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (Budget - u) (sub_pos.mpr hu_lt)
    have hsum : ∑ ℓ : Fin L,
        (p ℓ) ^ 2 / (a ℓ * Foundation.Bessel.R0 ((Budget - u) * p ℓ / a ℓ)) =
        (Foundation.Bessel.R0 (Budget - u))⁻¹ := by
      have hterm : ∀ ℓ : Fin L,
          (p ℓ) ^ 2 / (a ℓ * Foundation.Bessel.R0 ((Budget - u) * p ℓ / a ℓ)) =
            (L : ℝ)⁻¹ * (Foundation.Bessel.R0 (Budget - u))⁻¹ := by
        intro ℓ
        rw [ha_unif ℓ, hp_unif ℓ]
        have harg : (Budget - u) * (L : ℝ)⁻¹ / (L : ℝ)⁻¹ = Budget - u := by field_simp [hL_ne]
        rw [harg]
        field_simp [hL_ne, hR0_bu.ne']
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hL_ne, hR0_bu.ne']
    unfold gammaOnlyDenom
    rw [hsum]
    have hsum_pos : Foundation.Bessel.R0 u + Foundation.Bessel.R0 (Budget - u) ≠ 0 := by linarith
    field_simp [hR0_u.ne', hR0_bu.ne', hsum_pos]
    ring

/-! ### 9. Explicit `3 × 3` Non-Concavity Counterexample (`cavity_nonconcave_counterexample`) -/

/-- `3 × 3` path-augmented symmetric PSD channel `B = I + (1/2) A_path`. -/
def pathChannel3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![1, (1 / 2 : ℝ), 0;
     (1 / 2 : ℝ), 1, (1 / 2 : ℝ);
     0, (1 / 2 : ℝ), 1]

/-- `3 × 1` centered target `Y = (1, 0, -1)ᵀ`. -/
def pathTarget3 : Matrix (Fin 3) (Fin 1) ℝ :=
  !![1; 0; -1]

/-- Convex combination `M(t) = t • B + (2 - t) • 1` on `t ∈ (0, 2)`. -/
def pathMix3 (t : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  t • pathChannel3 + (2 - t) • (1 : Matrix (Fin 3) (Fin 3) ℝ)

private lemma pathChannel3_posDef : pathChannel3.PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ ?_
  · apply isHermitian_of_transpose_eq
    ext i j; fin_cases i <;> fin_cases j <;> simp [pathChannel3]
  · intro x hx
    have hquad : star x ⬝ᵥ (pathChannel3 *ᵥ x) =
        (x 0 + x 1 / 2) ^ 2 + (x 2 + x 1 / 2) ^ 2 + (x 1 ^ 2) / 2 := by
      simp [star_trivial, dotProduct, mulVec, pathChannel3, Fin.sum_univ_three]
      ring
    rw [hquad]
    by_contra hle
    push Not at hle
    have h1 : x 1 = 0 := by nlinarith [sq_nonneg (x 0 + x 1 / 2), sq_nonneg (x 2 + x 1 / 2)]
    have h0 : x 0 = 0 := by nlinarith [sq_nonneg (x 2 + x 1 / 2)]
    have h2 : x 2 = 0 := by nlinarith [sq_nonneg (x 0 + x 1 / 2)]
    apply hx
    ext i; fin_cases i <;> simp [h0, h1, h2]

private lemma pathMix3_posDef {t : ℝ} (ht0 : 0 < t) (ht2 : t < 2) : (pathMix3 t).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ ?_
  · apply isHermitian_of_transpose_eq
    rw [pathMix3, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_smul,
      Matrix.transpose_one, isHermitian_transpose_eq pathChannel3_posDef.isHermitian]
  · intro x hx
    rw [pathMix3, Matrix.add_mulVec, smul_mulVec', smul_mulVec',
      Matrix.one_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    have h1 := pathChannel3_posDef.dotProduct_mulVec_pos hx
    have h2 : 0 < star x ⬝ᵥ x := by
      obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
      simp only [star_trivial, dotProduct]
      refine Finset.sum_pos' (fun j _ => mul_self_nonneg (x j)) ?_
      exact ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
    nlinarith

private lemma pathMix3_capital {t : ℝ} (ht0 : 0 < t) (ht2 : t < 2) :
    cavityCapital (pathMix3 t) pathTarget3 = -(4 / 3 : ℝ) * ((3 - t) / (4 - t)) ^ 2 := by
  have hM_pd := pathMix3_posDef ht0 ht2
  have hden_ne : 8 - t ^ 2 ≠ 0 := by nlinarith
  have h3_ne : 3 - t ≠ 0 := by linarith
  have h4_ne : 4 - t ≠ 0 := by linarith
  let Q_exp : Matrix (Fin 3) (Fin 3) ℝ :=
    (4 * (8 - t ^ 2))⁻¹ • !![16 - t ^ 2, -4 * t, t ^ 2;
                             -4 * t, 16, -4 * t;
                             t ^ 2, -4 * t, 16 - t ^ 2]
  have hMQ : pathMix3 t * Q_exp = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pathMix3, pathChannel3, Q_exp, Matrix.mul_apply, Fin.sum_univ_three] <;>
      field_simp [hden_ne] <;> ring
  have hQ_eq : (pathMix3 t)⁻¹ = Q_exp := by
    calc
      (pathMix3 t)⁻¹ = (pathMix3 t)⁻¹ * (1 : Matrix (Fin 3) (Fin 3) ℝ) := (Matrix.mul_one _).symm
      _ = (pathMix3 t)⁻¹ * (pathMix3 t * Q_exp) := by rw [hMQ]
      _ = ((pathMix3 t)⁻¹ * pathMix3 t) * Q_exp := (Matrix.mul_assoc _ _ _).symm
      _ = Q_exp := by rw [posDef_inv_mul hM_pd, Matrix.one_mul]
  have hq1_val : Q_exp *ᵥ onesVec 3 =
      ![(4 - t) / (8 - t ^ 2), (4 - 2 * t) / (8 - t ^ 2), (4 - t) / (8 - t ^ 2)] := by
    ext i
    fin_cases i <;>
      simp [Q_exp, onesVec, mulVec, dotProduct, Fin.sum_univ_three] <;>
      field_simp [hden_ne] <;> ring
  have hs_val : invOnesSum (pathMix3 t) = 4 * (3 - t) / (8 - t ^ 2) := by
    unfold invOnesSum
    rw [hQ_eq, hq1_val]
    simp [onesVec, dotProduct, Fin.sum_univ_three]
    field_simp [hden_ne]
    ring
  have hP00 : cavityPrecision (pathMix3 t) 0 0 = (4 - t) / (4 * (3 - t)) := by
    unfold cavityPrecision
    rw [hs_val, hQ_eq, hq1_val]
    simp [Q_exp, Matrix.vecMulVec]
    field_simp [hden_ne, h3_ne]
    ring
  have hP22 : cavityPrecision (pathMix3 t) 2 2 = (4 - t) / (4 * (3 - t)) := by
    unfold cavityPrecision
    rw [hs_val, hQ_eq, hq1_val]
    simp [Q_exp, Matrix.vecMulVec]
    field_simp [hden_ne, h3_ne]
    ring
  have hPY_all : cavityPrecision (pathMix3 t) * pathTarget3 = !![(1 / 2 : ℝ); 0; -(1 / 2 : ℝ)] := by
    unfold cavityPrecision
    rw [hs_val, hQ_eq, hq1_val, Matrix.sub_mul]
    have hvm0 : Matrix.vecMulVec
        ![(4 - t) / (8 - t ^ 2), (4 - 2 * t) / (8 - t ^ 2), (4 - t) / (8 - t ^ 2)]
        ![(4 - t) / (8 - t ^ 2), (4 - 2 * t) / (8 - t ^ 2), (4 - t) / (8 - t ^ 2)] *
        pathTarget3 = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Matrix.vecMulVec, pathTarget3, Fin.sum_univ_three]
    rw [Matrix.smul_mul, Matrix.smul_mul, hvm0, smul_zero, sub_zero]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pathTarget3] <;>
      field_simp [hden_ne] <;> ring
  have hPY0 : (cavityPrecision (pathMix3 t) * pathTarget3) 0 0 = 1 / 2 := by
    rw [hPY_all]; simp
  have hPY1 : (cavityPrecision (pathMix3 t) * pathTarget3) 1 0 = 0 := by
    rw [hPY_all]; simp
  have hPY2 : (cavityPrecision (pathMix3 t) * pathTarget3) 2 0 = -(1 / 2) := by
    rw [hPY_all]; simp
  rw [(cavity_press_identity (N := 3) (D := 1) (by omega) hM_pd).2 pathTarget3]
  rw [Fin.sum_univ_three]
  simp only [Fin.sum_univ_one, Fin.isValue, hPY0, hPY1, hPY2, hP00, hP22, zero_div]
  norm_num
  field_simp [h4_ne, h3_ne]
  ring

/-- **Theorem 9 — Explicit `3 × 3` Non-Concavity Counterexample (`cavity_nonconcave_counterexample`).** -/
theorem cavity_nonconcave_counterexample :
    pathChannel3.PosDef ∧
    (∀ t : ℝ, 0 < t → t < 2 → (pathMix3 t).PosDef) ∧
    cavityCapital (pathMix3 1) pathTarget3 <
      (1 / 2 : ℝ) * (cavityCapital (pathMix3 (1 / 2)) pathTarget3 +
        cavityCapital (pathMix3 (3 / 2)) pathTarget3) := by
  refine ⟨pathChannel3_posDef, fun t ht0 ht2 => pathMix3_posDef ht0 ht2, ?_⟩
  rw [pathMix3_capital (by norm_num) (by norm_num),
      pathMix3_capital (by norm_num) (by norm_num),
      pathMix3_capital (by norm_num) (by norm_num)]
  norm_num

end

end Molecular3D.DrivenPauliLattice

#print axioms Molecular3D.DrivenPauliLattice.cavity_precision_projected
#print axioms Molecular3D.DrivenPauliLattice.cavity_press_identity
#print axioms Molecular3D.DrivenPauliLattice.cavity_precision_derivative
#print axioms Molecular3D.DrivenPauliLattice.cavity_capital_gradient
#print axioms Molecular3D.DrivenPauliLattice.cavity_scale_euler
#print axioms Molecular3D.DrivenPauliLattice.cavity_clr_conserved_ascent
#print axioms Molecular3D.DrivenPauliLattice.cavity_clr_positive
#print axioms Molecular3D.DrivenPauliLattice.cavity_gamma_restriction
#print axioms Molecular3D.DrivenPauliLattice.cavity_nonconcave_counterexample
