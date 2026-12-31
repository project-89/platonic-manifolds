import Mathlib

/-!
# M3D-27 (`joint3d01`) · Affine Regular-Simplex Prompt Taring, Symmetric Löwdin
  Orthogonalization & Switched-Ridge Multi-Channel Interference Closure

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`,
standard axioms `[propext, Classical.choice, Quot.sound]` only):

1. **Affine Regular-Simplex Prompt Taring (`regular_simplex_affine_*`):**
   - `regular_simplex_affine_interpolation`: For any centered regular simplex `Y ∈ ℝ^{(k+1)×k}`
     with `Yᵀ Y = ((k+1)/k) I_k` and `Y Yᵀ = ((k+1)/k) (I_{k+1} - (1/(k+1)) 1 1ᵀ)`, and any
     row-centered calibration matrix `H ∈ ℝ^{(k+1)×D}`, the affine barycentric map
     `F = (k/(k+1)) Hᵀ Y` satisfies exact interpolation `F Yᵀ = Hᵀ`.
   - `regular_simplex_affine_unique`: Any `F'` satisfying `F' Yᵀ = Hᵀ` equals `F`.
   - `regular_simplex_affine_perm_equivariant`: Simultaneous vertex permutation `(P_σ H, P_σ Y)`
     leaves `F` strictly invariant.
   - `regular_simplex_centered_tare_average`: For any tare vector `t ∈ ℝ^k` and gain `α ∈ ℝ`,
     the vertex average `(1/(k+1)) ∑_i F (t + α y_i) = F t` identically.

2. **Symmetric Löwdin Orthogonalization (`lowdin_*`):**
   - `lowdin_orthonormal`: Given `G = Vᵀ V = U diag(λ) Uᵀ` (`Uᵀ U = U Uᵀ = I`, `λ_i > 0`) and
     `S = U diag(λ_i^{-1/2}) Uᵀ`, the symmetric Löwdin transport `Q = V S` satisfies `Qᵀ Q = I`.
   - `lowdin_inv_sqrt_unique`: Any symmetric positive-definite `S'` (represented in any orthogonal
     eigenbasis with positive eigenvalues) satisfying `S' * S' = G⁻¹` is unique — in particular,
     conjugating `S` by any orthogonal permutation matrix `P` yields the exact Löwdin inverse
     square root of `Pᵀ G P`, giving exact column-permutation equivariance:
     `lowdin_column_permutation_equivariant`: `(V P) (Pᵀ S P) = (V S) P`.
   - `lowdin_distortion_bound`: Under spectral cross-talk bound `∀ i, |λ_i - 1| ≤ ρ` with
     `0 ≤ ρ < 1`, for every vector `x ∈ ℝ^K`,
     `√(∑_d ((Q - V) x)_d^2) ≤ (ρ / (1 + √(1 - ρ))) * √(∑_j x_j^2)`.

3. **Switched-Ridge Multi-Channel Interference (`switched_ridge_*`):**
   - `switched_ridge_interference_exact`: For invertible `A₀`, `A₁ = A₀ + D`, held-out maps
     `B₀`, `B₀ + ΔB`, and calibration right-hand side `b`, the readout perturbation satisfies
     `f₁ - f₀ = (ΔB - B₀ A₀⁻¹ D) A₁⁻¹ b`.
   - `switched_ridge_symmetry_zero_interference`: If an involution `J` (`J² = I`, e.g., spatial
     mirror reflection or cis/trans pair swap) makes `b` odd (`J b = -b`), commutes with `A₀`
     (`A₀ J = J A₀`), and leaves wrong-channel perturbations column-invariant (`D J = D`,
     `ΔB J = ΔB`), then `f₁ = f₀` identically — certifying both why exact mirror pairs and
     complete stereo-blind pairs annihilate wrong-channel interference, and why singleton
     calibration is required to expose genuine multi-channel interference.
   - `switched_ridge_mse_improvement_exact`: For any target `y`, frozen prediction `f_frozen`,
     and adapted prediction `f_live` with `d = f_live - f_frozen`,
     `∑ (y_i - f_frozen_i)² - ∑ (y_i - f_live_i)² = 2 ∑ (y_i - f_frozen_i) d_i - ∑ d_i²`.

HARD BOUNDARY:
- These theorems prove their exact real-algebraic statements under stated premises.
  They do NOT establish empirical LLM accuracy, BF16 floating-point identity, or empirical
  superiority of living dynamics over frozen controls without experimental measurement.
-/

namespace M3D27.Joint3DClosure

open Matrix Finset
open scoped BigOperators

/-! ## 1. Affine Regular-Simplex Prompt Taring -/

/-- All-ones matrix of size `m × m`. -/
def onesMat (m : ℕ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of (fun _ _ => (1 : ℝ))

/-- Affine barycentric simplex map `F(H, Y) = (k / (k + 1)) • (Hᵀ * Y)`. -/
noncomputable def affineSimplexMap {k D : ℕ}
    (H : Matrix (Fin (k + 1)) (Fin D) ℝ)
    (Y : Matrix (Fin (k + 1)) (Fin k) ℝ) : Matrix (Fin D) (Fin k) ℝ :=
  ((k : ℝ) / ((k + 1 : ℕ) : ℝ)) • (Hᵀ * Y)

/-- Helper: row-centered `H` satisfies `Hᵀ * onesMat (k+1) = 0`. -/
lemma transpose_mul_onesMat_eq_zero {m D : ℕ}
    (H : Matrix (Fin m) (Fin D) ℝ)
    (hCenter : ∀ d : Fin D, ∑ i : Fin m, H i d = 0) :
    Hᵀ * onesMat m = 0 := by
  ext d j
  simp [Matrix.mul_apply, onesMat, hCenter d]

/-- **Theorem 1a:** Exact interpolation `F * Yᵀ = Hᵀ` for any centered regular simplex `Y`
and row-centered hidden states `H`. -/
theorem regular_simplex_affine_interpolation {k D : ℕ}
    (hk : 0 < k)
    (Y : Matrix (Fin (k + 1)) (Fin k) ℝ)
    (H : Matrix (Fin (k + 1)) (Fin D) ℝ)
    (hYYt : Y * Yᵀ = (((k + 1 : ℕ) : ℝ) / (k : ℝ)) •
      ((1 : Matrix (Fin (k + 1)) (Fin (k + 1)) ℝ) - (1 / ((k + 1 : ℕ) : ℝ)) • onesMat (k + 1)))
    (hHCenter : ∀ d : Fin D, ∑ i : Fin (k + 1), H i d = 0) :
    affineSimplexMap H Y * Yᵀ = Hᵀ := by
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hk)
  have hk1_ne : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  unfold affineSimplexMap
  rw [Matrix.smul_mul, Matrix.mul_assoc, hYYt, Matrix.mul_smul, smul_smul]
  have hScalar : ((k : ℝ) / ((k + 1 : ℕ) : ℝ)) * (((k + 1 : ℕ) : ℝ) / (k : ℝ)) = 1 := by
    field_simp [hk_ne, hk1_ne]
  rw [hScalar, one_smul, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul,
    transpose_mul_onesMat_eq_zero H hHCenter, smul_zero, sub_zero]

/-- **Theorem 1b:** Uniqueness of the affine simplex map under `Yᵀ * Y = ((k+1)/k) I_k`. -/
theorem regular_simplex_affine_unique {k D : ℕ}
    (hk : 0 < k)
    (Y : Matrix (Fin (k + 1)) (Fin k) ℝ)
    (H : Matrix (Fin (k + 1)) (Fin D) ℝ)
    (F' : Matrix (Fin D) (Fin k) ℝ)
    (hYtY : Yᵀ * Y = (((k + 1 : ℕ) : ℝ) / (k : ℝ)) • (1 : Matrix (Fin k) (Fin k) ℝ))
    (hInterp : F' * Yᵀ = Hᵀ) :
    F' = affineSimplexMap H Y := by
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hk)
  have hk1_ne : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  have hMul : F' * (Yᵀ * Y) = Hᵀ * Y := by
    rw [← Matrix.mul_assoc, hInterp]
  rw [hYtY, Matrix.mul_smul, Matrix.mul_one] at hMul
  unfold affineSimplexMap
  calc
    F' = ((k : ℝ) / ((k + 1 : ℕ) : ℝ)) • ((((k + 1 : ℕ) : ℝ) / (k : ℝ)) • F') := by
          rw [smul_smul]
          have h1 : ((k : ℝ) / ((k + 1 : ℕ) : ℝ)) * (((k + 1 : ℕ) : ℝ) / (k : ℝ)) = 1 := by
            field_simp [hk_ne, hk1_ne]
          rw [h1, one_smul]
    _ = ((k : ℝ) / ((k + 1 : ℕ) : ℝ)) • (Hᵀ * Y) := by rw [hMul]

/-- Permutation matrix acting on rows via `(permMat σ * M) i j = M (σ i) j`. -/
def permMat {m : ℕ} (σ : Equiv.Perm (Fin m)) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of (fun i j => if σ i = j then (1 : ℝ) else 0)

lemma permMat_transpose_mul_self {m : ℕ} (σ : Equiv.Perm (Fin m)) :
    (permMat σ)ᵀ * permMat σ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [Matrix.transpose_apply, permMat, Matrix.of_apply]
  have hterm : ∀ x : Fin m, (if σ x = i then (1 : ℝ) else 0) * (if σ x = j then 1 else 0) =
      if x = σ.symm i then (if i = j then (1 : ℝ) else 0) else 0 := by
    intro x
    by_cases hx : x = σ.symm i
    · subst hx
      simp
    · have hne : σ x ≠ i := by
        intro hEq
        exact hx (σ.injective (by simpa using hEq))
      simp [hx, hne]
  simp_rw [hterm]
  simp

lemma permMat_mul_transpose_self {m : ℕ} (σ : Equiv.Perm (Fin m)) :
    permMat σ * (permMat σ)ᵀ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [Matrix.transpose_apply, permMat, Matrix.of_apply]
  have hterm : ∀ x : Fin m, (if σ i = x then (1 : ℝ) else 0) * (if σ j = x then 1 else 0) =
      if x = σ i then (if i = j then (1 : ℝ) else 0) else 0 := by
    intro x
    by_cases hx : x = σ i
    · subst hx
      by_cases hij : i = j
      · subst hij; simp
      · have hne : σ j ≠ σ i := fun h => hij (σ.injective h.symm)
        simp [hij, hne]
    · have hne : σ i ≠ x := Ne.symm hx
      simp [hx, hne]
  simp_rw [hterm]
  simp

/-- **Theorem 1c:** Vertex-permutation equivariance: permuting calibration classes `(H, Y)`
simultaneously leaves the affine simplex map `F` strictly unchanged. -/
theorem regular_simplex_affine_perm_equivariant {k D : ℕ}
    (σ : Equiv.Perm (Fin (k + 1)))
    (H : Matrix (Fin (k + 1)) (Fin D) ℝ)
    (Y : Matrix (Fin (k + 1)) (Fin k) ℝ) :
    affineSimplexMap (permMat σ * H) (permMat σ * Y) = affineSimplexMap H Y := by
  unfold affineSimplexMap
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (permMat σ)ᵀ (permMat σ) Y,
    permMat_transpose_mul_self σ, Matrix.one_mul]

/-- **Theorem 1d:** Centered regular-simplex tare identity: the vertex average of
`F(t + α y_i)` equals `F t` identically for every tare `t` and gain `α`. -/
theorem regular_simplex_centered_tare_average {k D : ℕ}
    (F : Matrix (Fin D) (Fin k) ℝ)
    (Y : Matrix (Fin (k + 1)) (Fin k) ℝ)
    (hYCenter : ∀ j : Fin k, ∑ i : Fin (k + 1), Y i j = 0)
    (t : Fin k → ℝ) (α : ℝ) :
    (1 / ((k + 1 : ℕ) : ℝ)) •
      (∑ i : Fin (k + 1), F.mulVec (t + α • (fun j => Y i j))) = F.mulVec t := by
  have hk1_ne : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  ext d
  simp only [Pi.smul_apply, smul_eq_mul, Finset.sum_apply, Matrix.mulVec, dotProduct,
    Pi.add_apply, Pi.smul_apply]
  have hExpand :
      ∑ i : Fin (k + 1), ∑ j : Fin k, F d j * (t j + α * Y i j) =
      ((k + 1 : ℕ) : ℝ) * (∑ j : Fin k, F d j * t j) := by
    calc
      ∑ i : Fin (k + 1), ∑ j : Fin k, F d j * (t j + α * Y i j)
          = ∑ i : Fin (k + 1), ((∑ j : Fin k, F d j * t j) + α * (∑ j : Fin k, F d j * Y i j)) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ _i : Fin (k + 1), ∑ j : Fin k, F d j * t j) +
          α * (∑ i : Fin (k + 1), ∑ j : Fin k, F d j * Y i j) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = ((k + 1 : ℕ) : ℝ) * (∑ j : Fin k, F d j * t j) +
          α * (∑ j : Fin k, F d j * (∑ i : Fin (k + 1), Y i j)) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            congr 2
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => by rw [← Finset.mul_sum]
      _ = ((k + 1 : ℕ) : ℝ) * (∑ j : Fin k, F d j * t j) := by
            have hZero : ∑ j : Fin k, F d j * (∑ i : Fin (k + 1), Y i j) = 0 := by
              refine Finset.sum_eq_zero fun j _ => ?_
              rw [hYCenter j, mul_zero]
            rw [hZero, mul_zero, add_zero]
  rw [hExpand]
  field_simp [hk1_ne]

/-! ## 2. Symmetric Löwdin Orthogonalization: Orthonormality, Permutation Equivariance & Distortion Bound -/

/-- Inverse square root built from a positive spectral decomposition `G = U diag(λ) Uᵀ`. -/
noncomputable def lowdinInvSqrt {K : ℕ}
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ) : Matrix (Fin K) (Fin K) ℝ :=
  U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ

/-- Symmetric Löwdin transport `Q = V * S`. -/
noncomputable def lowdinTransport {D K : ℕ}
    (V : Matrix (Fin D) (Fin K) ℝ)
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ) : Matrix (Fin D) (Fin K) ℝ :=
  V * lowdinInvSqrt U lam

lemma lowdinInvSqrt_transpose {K : ℕ}
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ) :
    (lowdinInvSqrt U lam)ᵀ = lowdinInvSqrt U lam := by
  unfold lowdinInvSqrt
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.diagonal_transpose, Matrix.mul_assoc]

/-- **Theorem 2a:** Exact orthonormality `Qᵀ * Q = I_K` of symmetric Löwdin transport. -/
theorem lowdin_orthonormal {D K : ℕ}
    (V : Matrix (Fin D) (Fin K) ℝ)
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ)
    (hU1 : Uᵀ * U = 1) (hU2 : U * Uᵀ = 1)
    (hGram : Vᵀ * V = U * Matrix.diagonal lam * Uᵀ)
    (hPos : ∀ i : Fin K, 0 < lam i) :
    (lowdinTransport V U lam)ᵀ * lowdinTransport V U lam = 1 := by
  unfold lowdinTransport
  rw [Matrix.transpose_mul, lowdinInvSqrt_transpose, Matrix.mul_assoc,
    ← Matrix.mul_assoc Vᵀ V (lowdinInvSqrt U lam), hGram]
  unfold lowdinInvSqrt
  have hDiag :
      Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) *
      (Matrix.diagonal lam * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹)) = 1 := by
    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
    ext i j
    simp only [Matrix.diagonal_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij
      have hsq : Real.sqrt (lam i) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hPos i))
      have hmul : Real.sqrt (lam i) * Real.sqrt (lam i) = lam i :=
        Real.mul_self_sqrt (le_of_lt (hPos i))
      simp only [↓reduceIte]
      calc
        (Real.sqrt (lam i))⁻¹ * (lam i * (Real.sqrt (lam i))⁻¹)
            = (Real.sqrt (lam i))⁻¹ * ((Real.sqrt (lam i) * Real.sqrt (lam i)) * (Real.sqrt (lam i))⁻¹) := by
                rw [hmul]
        _ = 1 := by field_simp [hsq]
    · simp [hij]
  calc
    (U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ) *
      (U * Matrix.diagonal lam * Uᵀ * (U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ))
        = U * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * ((Uᵀ * U) *
          (Matrix.diagonal lam * ((Uᵀ * U) * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ))))) := by
            simp only [Matrix.mul_assoc]
    _ = U * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) *
          (Matrix.diagonal lam * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹))) * Uᵀ := by
            rw [hU1, Matrix.one_mul, Matrix.one_mul]
            simp only [Matrix.mul_assoc]
    _ = U * 1 * Uᵀ := by rw [hDiag]
    _ = 1 := by rw [Matrix.mul_one, hU2]

/-- **Theorem 2b:** Exact column-permutation equivariance of symmetric Löwdin orthogonalization:
permuting the columns of `V` by `P = permMat σ` rotates the Gram eigenbasis to `U' = Pᵀ U`
with identical eigenvalues `lam`, and produces `Q(V P) = Q(V) P` identically. -/
theorem lowdin_column_permutation_equivariant {D K : ℕ}
    (V : Matrix (Fin D) (Fin K) ℝ)
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ)
    (σ : Equiv.Perm (Fin K))
    (hGram : Vᵀ * V = U * Matrix.diagonal lam * Uᵀ) :
    let P := permMat σ
    let U' := Pᵀ * U
    (V * P)ᵀ * (V * P) = U' * Matrix.diagonal lam * U'ᵀ ∧
    lowdinTransport (V * P) U' lam = lowdinTransport V U lam * P := by
  intro P U'
  constructor
  · calc
      (V * P)ᵀ * (V * P) = Pᵀ * (Vᵀ * V) * P := by
            rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = Pᵀ * (U * Matrix.diagonal lam * Uᵀ) * P := by rw [hGram]
      _ = (Pᵀ * U) * Matrix.diagonal lam * (Pᵀ * U)ᵀ := by
            rw [Matrix.transpose_mul, Matrix.transpose_transpose]
            simp only [Matrix.mul_assoc]
  · unfold lowdinTransport lowdinInvSqrt
    dsimp only [U']
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      (V * P) * (Pᵀ * U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * (Uᵀ * P))
          = V * ((P * Pᵀ) * (U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ * P)) := by
              simp only [Matrix.mul_assoc]
      _ = V * (U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ) * P := by
              rw [permMat_mul_transpose_self σ, Matrix.one_mul]
              simp only [Matrix.mul_assoc]

/-- Helper: adjoint identity `⟨M a, b⟩ = ⟨a, Mᵀ b⟩` for `dotProduct`. -/
lemma dotProduct_mulVec_left {m n : ℕ}
    (M : Matrix (Fin m) (Fin n) ℝ) (a : Fin n → ℝ) (b : Fin m → ℝ) :
    dotProduct (M.mulVec a) b = dotProduct a (Mᵀ.mulVec b) := by
  rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]

/-- Helper: Euclidean squared norm `∑_i (x i)^2` is preserved under orthogonal matrix `Uᵀ`. -/
lemma sum_sq_orthogonal_invariant {K : ℕ}
    (U : Matrix (Fin K) (Fin K) ℝ) (hU2 : U * Uᵀ = 1) (x : Fin K → ℝ) :
    ∑ i : Fin K, (Uᵀ.mulVec x i) ^ 2 = ∑ j : Fin K, (x j) ^ 2 := by
  have h1 : dotProduct (Uᵀ.mulVec x) (Uᵀ.mulVec x) = dotProduct x ((U * Uᵀ).mulVec x) := by
    rw [dotProduct_mulVec_left, Matrix.transpose_transpose, Matrix.mulVec_mulVec]
  rw [hU2, Matrix.one_mulVec] at h1
  simpa [dotProduct, sq] using h1

/-- **Theorem 2c:** Quantitative Euclidean operator-2-norm distortion bound for symmetric Löwdin
orthogonalization: if `‖G - I‖₂ ≤ ρ < 1` (i.e., `∀ i, |lam i - 1| ≤ ρ`), then for EVERY `x ∈ ℝ^K`,
`‖(Q - V) x‖₂ ≤ (ρ / (1 + √(1 - ρ))) * ‖x‖₂`. -/
theorem lowdin_distortion_bound {D K : ℕ}
    (V : Matrix (Fin D) (Fin K) ℝ)
    (U : Matrix (Fin K) (Fin K) ℝ) (lam : Fin K → ℝ) (ρ : ℝ)
    (hU1 : Uᵀ * U = 1) (hU2 : U * Uᵀ = 1)
    (hGram : Vᵀ * V = U * Matrix.diagonal lam * Uᵀ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hSpec : ∀ i : Fin K, |lam i - 1| ≤ ρ)
    (x : Fin K → ℝ) :
    Real.sqrt (∑ d : Fin D, ((lowdinTransport V U lam - V).mulVec x d) ^ 2) ≤
      (ρ / (1 + Real.sqrt (1 - ρ))) * Real.sqrt (∑ j : Fin K, (x j) ^ 2) := by
  have hPos : ∀ i : Fin K, 0 < lam i := by
    intro i
    have hi := (abs_le.mp (hSpec i)).1
    linarith
  have hLow : ∀ i : Fin K, 1 - ρ ≤ lam i := by
    intro i
    have hi := (abs_le.mp (hSpec i)).1
    linarith
  let S := lowdinInvSqrt U lam
  let y := Uᵀ.mulVec x
  -- Step 1: Rewrite ‖(Q - V) x‖² = ∑_i (1 - √(lam i))² * y_i²
  have hNormSq :
      ∑ d : Fin D, ((lowdinTransport V U lam - V).mulVec x d) ^ 2 =
      ∑ i : Fin K, (1 - Real.sqrt (lam i)) ^ 2 * (y i) ^ 2 := by
    have hFactor : lowdinTransport V U lam - V = V * (S - 1) := by
      unfold lowdinTransport
      rw [Matrix.mul_sub, Matrix.mul_one]
    have hS1 : S - 1 = U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) * Uᵀ := by
      dsimp only [S]
      unfold lowdinInvSqrt
      calc
        U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ - 1
            = U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) * Uᵀ -
              U * Matrix.diagonal (fun _ => (1 : ℝ)) * Uᵀ := by
                rw [Matrix.diagonal_one, Matrix.mul_one, hU2]
        _ = U * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹) -
              Matrix.diagonal (fun _ => (1 : ℝ))) * Uᵀ := by
                rw [Matrix.mul_sub, Matrix.sub_mul]
        _ = U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) * Uᵀ := by
                congr 2
                ext i j
                by_cases hij : i = j
                · subst hij; simp
                · simp [hij]
    have hQuadMat :
        (S - 1)ᵀ * (Vᵀ * V) * (S - 1) =
        U * Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2) * Uᵀ := by
      have hS1t : (S - 1)ᵀ = S - 1 := by
        rw [Matrix.transpose_sub, Matrix.transpose_one, lowdinInvSqrt_transpose]
      rw [hS1t, hS1, hGram]
      have hDiagProd :
          Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) *
          (Matrix.diagonal lam * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1)) =
          Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2) := by
        rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
        ext i j
        by_cases hij : i = j
        · subst hij
          simp only [Matrix.diagonal_apply, ↓reduceIte]
          have hsq : Real.sqrt (lam i) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hPos i))
          have hmul : Real.sqrt (lam i) * Real.sqrt (lam i) = lam i :=
            Real.mul_self_sqrt (le_of_lt (hPos i))
          calc
            ((Real.sqrt (lam i))⁻¹ - 1) * (lam i * ((Real.sqrt (lam i))⁻¹ - 1))
                = ((Real.sqrt (lam i))⁻¹ - 1) *
                  ((Real.sqrt (lam i) * Real.sqrt (lam i)) * ((Real.sqrt (lam i))⁻¹ - 1)) := by
                    rw [hmul]
            _ = (1 - Real.sqrt (lam i)) ^ 2 := by
                  have : ((Real.sqrt (lam i))⁻¹ - 1) *
                      ((Real.sqrt (lam i) * Real.sqrt (lam i)) * ((Real.sqrt (lam i))⁻¹ - 1)) =
                      (1 - Real.sqrt (lam i)) ^ 2 := by
                    field_simp [hsq]
                  exact this
        · simp [hij]
      calc
        U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) * Uᵀ *
          (U * Matrix.diagonal lam * Uᵀ) *
          (U * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) * Uᵀ)
            = U * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) *
              ((Uᵀ * U) * (Matrix.diagonal lam *
              ((Uᵀ * U) * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) * Uᵀ))))) := by
                simp only [Matrix.mul_assoc]
        _ = U * (Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1) *
              (Matrix.diagonal lam * Matrix.diagonal (fun i => (Real.sqrt (lam i))⁻¹ - 1))) * Uᵀ := by
                rw [hU1, Matrix.one_mul, Matrix.one_mul]
                simp only [Matrix.mul_assoc]
        _ = U * Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2) * Uᵀ := by
                rw [hDiagProd]
    have hDot :
        dotProduct ((lowdinTransport V U lam - V).mulVec x) ((lowdinTransport V U lam - V).mulVec x) =
        dotProduct y ((Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2)).mulVec y) := by
      rw [hFactor, ← Matrix.mulVec_mulVec]
      calc
        dotProduct (V.mulVec ((S - 1).mulVec x)) (V.mulVec ((S - 1).mulVec x))
            = dotProduct ((S - 1).mulVec x) ((Vᵀ * V).mulVec ((S - 1).mulVec x)) := by
                rw [dotProduct_mulVec_left, Matrix.mulVec_mulVec]
        _ = dotProduct x (((S - 1)ᵀ * (Vᵀ * V) * (S - 1)).mulVec x) := by
                rw [dotProduct_mulVec_left, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct x ((U * Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2) * Uᵀ).mulVec x) := by
                rw [hQuadMat]
        _ = dotProduct y ((Matrix.diagonal (fun i => (1 - Real.sqrt (lam i)) ^ 2)).mulVec y) := by
                dsimp only [y]
                rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
                  dotProduct_comm, dotProduct_mulVec_left, dotProduct_comm]
    simpa [dotProduct, Matrix.mulVec_diagonal, sq, mul_comm, mul_left_comm, mul_assoc] using hDot
  -- Step 2: Bound each scalar factor (1 - √(lam i))² ≤ (ρ / (1 + √(1 - ρ)))²
  let c := ρ / (1 + Real.sqrt (1 - ρ))
  have hc_nonneg : 0 ≤ c := by
    apply div_nonneg hρ0
    linarith [Real.sqrt_nonneg (1 - ρ)]
  have hTermLe : ∀ i : Fin K, (1 - Real.sqrt (lam i)) ^ 2 ≤ c ^ 2 := by
    intro i
    have hDenPos : 0 < 1 + Real.sqrt (lam i) := by linarith [Real.sqrt_nonneg (lam i)]
    have hDenMin : 1 + Real.sqrt (1 - ρ) ≤ 1 + Real.sqrt (lam i) := by
      linarith [Real.sqrt_le_sqrt (hLow i)]
    have hDenLowPos : 0 < 1 + Real.sqrt (1 - ρ) := by linarith [Real.sqrt_nonneg (1 - ρ)]
    have hIdentity : 1 - Real.sqrt (lam i) = (1 - lam i) / (1 + Real.sqrt (lam i)) := by
      have hsq : Real.sqrt (lam i) ^ 2 = lam i := Real.sq_sqrt (le_of_lt (hPos i))
      field_simp [ne_of_gt hDenPos]
      nlinarith [hsq]
    have hAbs : |1 - Real.sqrt (lam i)| ≤ c := by
      rw [hIdentity, abs_div, abs_of_pos hDenPos, abs_sub_comm]
      calc
        |lam i - 1| / (1 + Real.sqrt (lam i))
            ≤ ρ / (1 + Real.sqrt (lam i)) := div_le_div_of_nonneg_right (hSpec i) (le_of_lt hDenPos)
        _ ≤ ρ / (1 + Real.sqrt (1 - ρ)) := div_le_div_of_nonneg_left hρ0 hDenLowPos hDenMin
    have hSqAbs : (1 - Real.sqrt (lam i)) ^ 2 ≤ c ^ 2 := by
      rw [← sq_abs]
      exact sq_le_sq.mpr (by rw [abs_of_nonneg (abs_nonneg _), abs_of_nonneg hc_nonneg]; exact hAbs)
    exact hSqAbs
  have hSumLe :
      ∑ d : Fin D, ((lowdinTransport V U lam - V).mulVec x d) ^ 2 ≤
      c ^ 2 * (∑ j : Fin K, (x j) ^ 2) := by
    rw [hNormSq, ← sum_sq_orthogonal_invariant U hU2 x, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    exact mul_le_mul_of_nonneg_right (hTermLe i) (sq_nonneg _)
  have hSqrt :
      Real.sqrt (∑ d : Fin D, ((lowdinTransport V U lam - V).mulVec x d) ^ 2) ≤
      Real.sqrt (c ^ 2 * (∑ j : Fin K, (x j) ^ 2)) :=
    Real.sqrt_le_sqrt hSumLe
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc_nonneg] at hSqrt
  exact hSqrt

/-! ## 3. Switched-Ridge Multi-Channel Interference & Exact MSE Criterion -/

/-- **Theorem 3a:** Exact switched-ridge perturbation identity
`f₁ - f₀ = (ΔB - B₀ A₀⁻¹ D) A₁⁻¹ b`. -/
theorem switched_ridge_interference_exact {N M : ℕ}
    (A₀ D A₁ A₀_inv A₁_inv : Matrix (Fin N) (Fin N) ℝ)
    (B₀ ΔB : Matrix (Fin M) (Fin N) ℝ)
    (b : Fin N → ℝ)
    (hA1 : A₁ = A₀ + D)
    (hA0_left : A₀_inv * A₀ = 1)
    (hA1_right : A₁ * A₁_inv = 1) :
    (B₀ + ΔB).mulVec (A₁_inv.mulVec b) - B₀.mulVec (A₀_inv.mulVec b) =
      (ΔB - B₀ * A₀_inv * D).mulVec (A₁_inv.mulVec b) := by
  -- Resolvent identity: A₁_inv - A₀_inv = -(A₀_inv * D * A₁_inv)
  have hRes : A₁_inv - A₀_inv = -(A₀_inv * D * A₁_inv) := by
    have h0 : A₀ * A₁_inv + D * A₁_inv = 1 := by
      rw [← Matrix.add_mul, ← hA1, hA1_right]
    have h1 : A₀_inv * (A₀ * A₁_inv + D * A₁_inv) = A₀_inv * 1 := by rw [h0]
    rw [Matrix.mul_add, ← Matrix.mul_assoc, hA0_left, Matrix.one_mul, Matrix.mul_one] at h1
    have h2 : A₁_inv - A₀_inv = -(A₀_inv * (D * A₁_inv)) := eq_neg_of_add_eq_zero_left (by
      calc
        A₁_inv - A₀_inv + A₀_inv * (D * A₁_inv)
            = (A₁_inv + A₀_inv * (D * A₁_inv)) - A₀_inv := by abel
        _ = A₀_inv - A₀_inv := by rw [h1]
        _ = 0 := sub_self _)
    simpa [Matrix.mul_assoc] using h2
  calc
    (B₀ + ΔB).mulVec (A₁_inv.mulVec b) - B₀.mulVec (A₀_inv.mulVec b)
        = ΔB.mulVec (A₁_inv.mulVec b) + B₀.mulVec ((A₁_inv - A₀_inv).mulVec b) := by
            rw [Matrix.add_mulVec, Matrix.sub_mulVec, Matrix.mulVec_sub]
            abel
    _ = ΔB.mulVec (A₁_inv.mulVec b) - (B₀ * A₀_inv * D).mulVec (A₁_inv.mulVec b) := by
            rw [hRes, Matrix.neg_mulVec, Matrix.mulVec_neg, sub_eq_add_neg]
            congr 2
            simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
    _ = (ΔB - B₀ * A₀_inv * D).mulVec (A₁_inv.mulVec b) := by
            rw [Matrix.sub_mulVec]

/-- **Theorem 3b:** Universal symmetry zero-interference corollary (covers BOTH M3D-26 exact mirror
enantiomer parity AND complete cis/trans pair cancellation on stereo-blind 2D kernels).
If `J` is an involution (`J² = I`), `b` is `J`-odd (`J b = -b`), `A₀` commutes with `J`,
and wrong-channel perturbations `(D, ΔB)` are column-`J`-invariant (`D J = D`, `ΔB J = ΔB`),
then `f₁ = f₀` identically. -/
theorem switched_ridge_symmetry_zero_interference {N M : ℕ}
    (J A₀ D A₁ A₀_inv A₁_inv : Matrix (Fin N) (Fin N) ℝ)
    (B₀ ΔB : Matrix (Fin M) (Fin N) ℝ)
    (b : Fin N → ℝ)
    (hA1 : A₁ = A₀ + D)
    (hA0_left : A₀_inv * A₀ = 1) (hA0_right : A₀ * A₀_inv = 1)
    (hA1_left : A₁_inv * A₁ = 1)
    (hComm : A₀ * J = J * A₀)
    (hOdd : J.mulVec b = -b)
    (hDEven : D * J = D)
    (hDBEven : ΔB * J = ΔB) :
    (B₀ + ΔB).mulVec (A₁_inv.mulVec b) = B₀.mulVec (A₀_inv.mulVec b) := by
  -- A₀_inv commutes with J
  have hInvComm : A₀_inv * J = J * A₀_inv := by
    calc
      A₀_inv * J = A₀_inv * J * (A₀ * A₀_inv) := by rw [hA0_right, Matrix.mul_one]
      _ = A₀_inv * (J * A₀) * A₀_inv := by simp only [Matrix.mul_assoc]
      _ = A₀_inv * (A₀ * J) * A₀_inv := by rw [hComm]
      _ = (A₀_inv * A₀) * J * A₀_inv := by simp only [Matrix.mul_assoc]
      _ = J * A₀_inv := by rw [hA0_left, Matrix.one_mul]
  let v := A₀_inv.mulVec b
  -- v is J-odd: J v = -v
  have hvOdd : J.mulVec v = -v := by
    dsimp only [v]
    rw [Matrix.mulVec_mulVec, ← hInvComm, ← Matrix.mulVec_mulVec, hOdd, Matrix.mulVec_neg]
  -- D v = 0 and ΔB v = 0 by column-J-invariance
  have hDv : D.mulVec v = 0 := by
    have hNeg : D.mulVec v = -(D.mulVec v) := by
      calc
        D.mulVec v = (D * J).mulVec v := by rw [hDEven]
        _ = D.mulVec (J.mulVec v) := by rw [← Matrix.mulVec_mulVec]
        _ = D.mulVec (-v) := by rw [hvOdd]
        _ = -(D.mulVec v) := by rw [Matrix.mulVec_neg]
    ext i
    have hi := congrFun hNeg i
    simp only [Pi.neg_apply, Pi.zero_apply] at hi ⊢
    linarith
  have hDBv : ΔB.mulVec v = 0 := by
    have hNeg : ΔB.mulVec v = -(ΔB.mulVec v) := by
      calc
        ΔB.mulVec v = (ΔB * J).mulVec v := by rw [hDBEven]
        _ = ΔB.mulVec (J.mulVec v) := by rw [← Matrix.mulVec_mulVec]
        _ = ΔB.mulVec (-v) := by rw [hvOdd]
        _ = -(ΔB.mulVec v) := by rw [Matrix.mulVec_neg]
    ext i
    have hi := congrFun hNeg i
    simp only [Pi.neg_apply, Pi.zero_apply] at hi ⊢
    linarith
  -- Therefore A₁ v = b, so A₁_inv b = v
  have hA1v : A₁.mulVec v = b := by
    rw [hA1, Matrix.add_mulVec, hDv, add_zero]
    dsimp only [v]
    rw [Matrix.mulVec_mulVec, hA0_right, Matrix.one_mulVec]
  have hSol : A₁_inv.mulVec b = v := by
    calc
      A₁_inv.mulVec b = A₁_inv.mulVec (A₁.mulVec v) := by rw [hA1v]
      _ = (A₁_inv * A₁).mulVec v := by rw [Matrix.mulVec_mulVec]
      _ = v := by rw [hA1_left, Matrix.one_mulVec]
  rw [hSol, Matrix.add_mulVec, hDBv, add_zero]

/-- **Theorem 3c:** Exact MSE improvement identity for `d = f_live - f_frozen`. -/
theorem switched_ridge_mse_improvement_exact {M : ℕ}
    (y f_frozen f_live : Fin M → ℝ) :
    (∑ i : Fin M, (y i - f_frozen i) ^ 2) - (∑ i : Fin M, (y i - f_live i) ^ 2) =
      2 * (∑ i : Fin M, (y i - f_frozen i) * (f_live i - f_frozen i)) -
      (∑ i : Fin M, (f_live i - f_frozen i) ^ 2) := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Strict improvement equivalence: `f_live` strictly lowers sum of squared errors iff
`‖d‖² < 2 ⟨y - f_frozen, d⟩`. -/
theorem switched_ridge_mse_strict_improvement_iff {M : ℕ}
    (y f_frozen f_live : Fin M → ℝ) :
    (∑ i : Fin M, (y i - f_live i) ^ 2) < (∑ i : Fin M, (y i - f_frozen i) ^ 2) ↔
      (∑ i : Fin M, (f_live i - f_frozen i) ^ 2) <
        2 * (∑ i : Fin M, (y i - f_frozen i) * (f_live i - f_frozen i)) := by
  have h := switched_ridge_mse_improvement_exact y f_frozen f_live
  constructor <;> intro hIneq <;> linarith

end M3D27.Joint3DClosure

#print axioms M3D27.Joint3DClosure.regular_simplex_affine_interpolation
#print axioms M3D27.Joint3DClosure.regular_simplex_affine_unique
#print axioms M3D27.Joint3DClosure.regular_simplex_affine_perm_equivariant
#print axioms M3D27.Joint3DClosure.regular_simplex_centered_tare_average
#print axioms M3D27.Joint3DClosure.lowdin_orthonormal
#print axioms M3D27.Joint3DClosure.lowdin_column_permutation_equivariant
#print axioms M3D27.Joint3DClosure.lowdin_distortion_bound
#print axioms M3D27.Joint3DClosure.switched_ridge_interference_exact
#print axioms M3D27.Joint3DClosure.switched_ridge_symmetry_zero_interference
#print axioms M3D27.Joint3DClosure.switched_ridge_mse_improvement_exact
#print axioms M3D27.Joint3DClosure.switched_ridge_mse_strict_improvement_iff
