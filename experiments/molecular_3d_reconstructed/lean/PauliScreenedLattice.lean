import Mathlib
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.SettledLattice

/-!
# M3D-20 · Pauli-Screened Coherence Capital & Living Pauli-CLR Lattice

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, standard axioms only
`[propext, Classical.choice, Quot.sound]`):

1. **`scalar_screened_max`:** For `γ > 0`, `λ : ℝ`, and `g ∈ [0, 1)`, the scalar screened
   objective `(λ + γ) g + γ log (1 - g)` is uniquely maximized at
   `g*(λ) = max λ 0 / (max λ 0 + γ) ∈ [0, 1)` (including `λ ≤ 0`, where `g*(λ) = 0`), with
   exact optimal value `max λ 0 - γ log (1 + max λ 0 / γ)`.
2. **`screened_global_max`:** Non-commutative matrix optimality over ALL symmetric matrices
   `0 ≼ G ≺ I` (`G.PosSemidef ∧ (1 - G).PosDef`) for EVERY Hermitian `K` (including indefinite `K`):
   `Ψ_γ(G, K) = Tr(K G) + γ (Tr G + log det (1 - G))` attains its unique global maximum at
   `G*(K) = K_+ (K_+ + γ I)⁻¹` with `0 ≼ G*(K) ≺ I` and optimal value `Φ*_γ(K)`.
3. **`screened_gradient_lipschitz`:** Exact convex supporting inequality
   `Φ*_γ(K₂) - Φ*_γ(K₁) ≥ Tr(G*(K₁) (K₂ - K₁))`, exact Frobenius co-coercivity
   `γ ‖G*(K₁) - G*(K₂)‖_F² ≤ Tr((K₁ - K₂)(G*(K₁) - G*(K₂)))`, and global `(1/γ)`-Lipschitz
   continuity `‖G*(K₁) - G*(K₂)‖_F ≤ (1 / γ) ‖K₁ - K₂‖_F`.
4. **`charge_energy_decay`:** For `K.PosSemidef` and `γ > 0`, `M = K + γ • 1` is `PosDef`,
   the inhibitory oscillator free energy `E_q(u) = (1/2) ⟨u, M u⟩ - ⟨k_q, u⟩` has unique
   global minimizer `u* = M⁻¹ k_q` (`E_q(u) - E_q(u*) ≥ (γ/2) ‖u - u*‖²`), and any smooth
   solution of `u̇ = -(M u - k_q)` obeys `d/dt E_q(u(t)) = -‖u̇(t)‖² ≤ 0` and exponential
   convergence `‖u(t) - u*‖² ≤ exp(-2 γ t) ‖u(0) - u*‖²`.
5. **`charge_ridge_identity`:** Exact Gram distinction `U_ref U_refᵀ = (G*(K))²` vs.
   `Z_ref Z_refᵀ = G*(K)`, exact query duality `Z_qᵀ Z_ref = u_q`, and exact linear readout
   equivalence with centered-target ridge under matching centering and intercept conventions.
6. **`screened_entry_half_bound`:** Strict off-diagonal bound `|G i j| < 1/2` (`i ≠ j`) for
   every `G` satisfying `G.PosSemidef` and `(1 - G).PosDef` (and hence for `G*(K)`).
7. **`screened_clr_positive`:** Using `|G*_{ij}| < 1/2` and `SettledLattice.R0_lt_half`,
   continuous exponential positivity `x(t) ≥ x(0) exp(-η(1/4 + 2/r) t) > 0` and finite-step
   midpoint positivity sufficiency.
8. **`screened_clr_ascent`:** Exact `HasDerivAt` of `t ↦ Φ*_γ(K(x(t)))`, exact reduced
   free-capital ascent `dF*_PS/dt = Σ_e a_e η R₀(x_e) (G*_{ij}(K(x)) - M_r'(x_e))² ≥ 0`,
   and the exact zero-quadrature convexity step lower bound
   `F*_PS(x') - F*_PS(x) ≥ Σ_e a_e (G*_{ij}(K(x)) - M_r'(x'_e)) (x'_e - x_e)`.
-/

namespace Molecular3D.PauliScreenedLattice

open Matrix Finset
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open scoped BigOperators

noncomputable section

/-! ### 0. Spectral & Frobenius Helper Infrastructure -/

/-- Real Frobenius inner product `⟨A, B⟩_F = ∑_{i,j} A_{ij} B_{ij}`. -/
def frobInner {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  ∑ i : Fin N, ∑ j : Fin N, A i j * B i j

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} A_{ij}²`. -/
def frobSq {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  frobInner A A

/-- Matrix reconstruction `U * diag(σ) * Uᵀ` in the eigenbasis of a Hermitian real matrix `K`. -/
def spectralMat {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ : Fin N → ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
    Matrix.diagonal σ *
    (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ

/-- Scalar Pauli-screened occupation `g*(λ) = max(λ, 0) / (max(λ, 0) + γ)`. -/
def screenedScalar (γ lam : ℝ) : ℝ :=
  max lam 0 / (max lam 0 + γ)

/-- Scalar Pauli-screened equilibrium potential `φ*(λ) = max(λ, 0) - γ log(1 + max(λ, 0) / γ)`. -/
def screenedScalarEnv (γ lam : ℝ) : ℝ :=
  max lam 0 - γ * Real.log (1 + max lam 0 / γ)

/-- Matrix Pauli-screened objective `Ψ_γ(G, K) = Tr(K G) + γ (Tr G + log det (1 - G))`. -/
def screenedObj {N : ℕ} (γ : ℝ) (K G : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  Matrix.trace (K * G) + γ * (Matrix.trace G + Real.log (Matrix.det (1 - G)))

/-- Matrix Pauli-screened equilibrium `G*(K) = K_+ (K_+ + γ I)⁻¹`. -/
def screenedGram {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (γ : ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m))

/-- Matrix Pauli-screened equilibrium envelope `Φ*_γ(K) = ∑_m φ*(λ_m)`. -/
def screenedEnv {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (γ : ℝ) : ℝ :=
  ∑ m : Fin N, screenedScalarEnv γ (hK.eigenvalues m)

private lemma unitary_mul_transpose {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian) :
    (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) *
      (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ = 1 := by
  have h := Matrix.mem_unitaryGroup_iff.mp hK.eigenvectorUnitary.2
  simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h

private lemma unitary_transpose_mul {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian) :
    (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)ᵀ *
      (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ) = 1 := by
  have h := Matrix.mem_unitaryGroup_iff'.mp hK.eigenvectorUnitary.2
  simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h

private lemma spectral_eq_spectralMat {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) :
    K = spectralMat hK hK.eigenvalues := by
  have hspec := hK.spectral_theorem
  simpa only [spectralMat, Unitary.conjStarAlgAut_apply, RCLike.ofReal_real_eq_id,
    Function.id_comp, Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial] using hspec

private lemma spectralMat_isHermitian {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ : Fin N → ℝ) :
    (spectralMat hK σ).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  unfold spectralMat
  simp [Matrix.transpose_mul, Matrix.mul_assoc]

private lemma spectralMat_mul {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ τ : Fin N → ℝ) :
    spectralMat hK σ * spectralMat hK τ = spectralMat hK (fun m => σ m * τ m) := by
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  have hUtU : Uᵀ * U = 1 := unitary_transpose_mul hK
  calc
    (U * Matrix.diagonal σ * Uᵀ) * (U * Matrix.diagonal τ * Uᵀ)
        = U * Matrix.diagonal σ * (Uᵀ * U) * Matrix.diagonal τ * Uᵀ := by simp only [Matrix.mul_assoc]
    _ = U * (Matrix.diagonal σ * Matrix.diagonal τ) * Uᵀ := by
          rw [hUtU, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = U * Matrix.diagonal (fun m => σ m * τ m) * Uᵀ := by
          rw [Matrix.diagonal_mul_diagonal]

private lemma spectralMat_add {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ τ : Fin N → ℝ) :
    spectralMat hK σ + spectralMat hK τ = spectralMat hK (fun m => σ m + τ m) := by
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  rw [← Matrix.add_mul, ← Matrix.mul_add]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [Matrix.diagonal, h]

private lemma spectralMat_sub {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ τ : Fin N → ℝ) :
    spectralMat hK σ - spectralMat hK τ = spectralMat hK (fun m => σ m - τ m) := by
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  rw [← Matrix.sub_mul, ← Matrix.mul_sub]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [Matrix.diagonal, h]

private lemma spectralMat_one {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian) :
    spectralMat hK (fun _ => (1 : ℝ)) = 1 := by
  unfold spectralMat
  have hdiag : Matrix.diagonal (fun _ : Fin N => (1 : ℝ)) = 1 := Matrix.diagonal_one
  rw [hdiag, Matrix.mul_one]
  exact unitary_mul_transpose hK

private lemma spectralMat_smul {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (c : ℝ) (σ : Fin N → ℝ) :
    c • spectralMat hK σ = spectralMat hK (fun m => c * σ m) := by
  unfold spectralMat
  rw [← Matrix.smul_mul, ← Matrix.mul_smul]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [Matrix.diagonal, h]

private lemma spectralMat_trace {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ : Fin N → ℝ) :
    Matrix.trace (spectralMat hK σ) = ∑ m : Fin N, σ m := by
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  calc
    Matrix.trace (U * Matrix.diagonal σ * Uᵀ)
        = Matrix.trace (Uᵀ * (U * Matrix.diagonal σ)) := Matrix.trace_mul_comm _ Uᵀ
    _ = Matrix.trace ((Uᵀ * U) * Matrix.diagonal σ) := by simp only [Matrix.mul_assoc]
    _ = Matrix.trace (Matrix.diagonal σ) := by rw [unitary_transpose_mul hK, Matrix.one_mul]
    _ = ∑ m : Fin N, σ m := Matrix.trace_diagonal σ

private lemma spectralMat_det {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) (σ : Fin N → ℝ) :
    Matrix.det (spectralMat hK σ) = ∏ m : Fin N, σ m := by
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  have hdet1 : Matrix.det U * Matrix.det Uᵀ = 1 := by
    rw [← Matrix.det_mul, unitary_mul_transpose hK, Matrix.det_one]
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal]
  calc
    Matrix.det U * (∏ m : Fin N, σ m) * Matrix.det Uᵀ
        = (Matrix.det U * Matrix.det Uᵀ) * (∏ m : Fin N, σ m) := by ring
    _ = ∏ m : Fin N, σ m := by rw [hdet1, one_mul]

private lemma spectralMat_posSemidef {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) {σ : Fin N → ℝ} (hσ : ∀ m, 0 ≤ σ m) :
    (spectralMat hK σ).PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (spectralMat_isHermitian hK σ) ?_
  intro x
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  have hquad : star x ⬝ᵥ (spectralMat hK σ *ᵥ x) = ∑ m : Fin N, σ m * ((Uᵀ *ᵥ x) m) ^ 2 := by
    unfold spectralMat
    simp only [star_trivial]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
    have hvec : x ᵥ* U = Uᵀ *ᵥ x := by
      ext m
      simp [vecMul, mulVec, dotProduct, Matrix.transpose_apply, mul_comm]
    rw [hvec]
    simp only [dotProduct, Matrix.mulVec_diagonal]
    exact Finset.sum_congr rfl fun m _ => by ring
  rw [hquad]
  exact Finset.sum_nonneg fun m _ => mul_nonneg (hσ m) (sq_nonneg _)

private lemma spectralMat_posDef {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) {σ : Fin N → ℝ} (hσ : ∀ m, 0 < σ m) :
    (spectralMat hK σ).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos (spectralMat_isHermitian hK σ) ?_
  intro x hx
  set U : Matrix (Fin N) (Fin N) ℝ := (hK.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  have hquad : star x ⬝ᵥ (spectralMat hK σ *ᵥ x) = ∑ m : Fin N, σ m * ((Uᵀ *ᵥ x) m) ^ 2 := by
    unfold spectralMat
    simp only [star_trivial]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
    have hvec : x ᵥ* U = Uᵀ *ᵥ x := by
      ext m
      simp [vecMul, mulVec, dotProduct, Matrix.transpose_apply, mul_comm]
    rw [hvec]
    simp only [dotProduct, Matrix.mulVec_diagonal]
    exact Finset.sum_congr rfl fun m _ => by ring
  rw [hquad]
  have hy_ne : Uᵀ *ᵥ x ≠ 0 := by
    intro hzero
    apply hx
    calc
      x = (1 : Matrix (Fin N) (Fin N) ℝ) *ᵥ x := (Matrix.one_mulVec x).symm
      _ = (U * Uᵀ) *ᵥ x := by rw [unitary_mul_transpose hK]
      _ = U *ᵥ (Uᵀ *ᵥ x) := (Matrix.mulVec_mulVec x U Uᵀ).symm
      _ = 0 := by rw [hzero, Matrix.mulVec_zero]
  obtain ⟨m₀, hm₀⟩ := Function.ne_iff.mp hy_ne
  refine Finset.sum_pos' (fun m _ => mul_nonneg (le_of_lt (hσ m)) (sq_nonneg _)) ?_
  exact ⟨m₀, Finset.mem_univ m₀, mul_pos (hσ m₀) (sq_pos_of_ne_zero hm₀)⟩

private lemma posDef_eigenvalues_pos {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosDef) (m : Fin N) : 0 < hA.isHermitian.eigenvalues m := by
  set U : Matrix (Fin N) (Fin N) ℝ := (hA.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  set v : Fin N → ℝ := fun i => U i m
  have hv_ne : v ≠ 0 := by
    intro h0
    have h1 : (Uᵀ * U) m m = 1 := by rw [unitary_transpose_mul hA.isHermitian]; simp
    have h2 : (Uᵀ * U) m m = 0 := by
      simp [Matrix.mul_apply, Matrix.transpose_apply, show ∀ i, U i m = 0 from fun i => congrFun h0 i]
    linarith
  have hpos := hA.dotProduct_mulVec_pos hv_ne
  have hv_norm : Uᵀ *ᵥ v = Pi.single m (1 : ℝ) := by
    ext k
    have hmul : (Uᵀ * U) k m = (1 : Matrix (Fin N) (Fin N) ℝ) k m := by
      rw [unitary_transpose_mul hA.isHermitian]
    have hleft : (Uᵀ *ᵥ v) k = (Uᵀ * U) k m := by
      simp [mulVec, dotProduct, Matrix.mul_apply, v]
    rw [hleft, hmul]
    by_cases hkm : k = m <;> simp [hkm, Matrix.one_apply]
  have hval : star v ⬝ᵥ (A *ᵥ v) = hA.isHermitian.eigenvalues m := by
    have hA_eq := spectral_eq_spectralMat hA.isHermitian
    conv_lhs => rw [hA_eq]
    unfold spectralMat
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

private lemma posSemidef_eigenvalues_nonneg {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosSemidef) (m : Fin N) : 0 ≤ hA.isHermitian.eigenvalues m := by
  set U : Matrix (Fin N) (Fin N) ℝ := (hA.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  set v : Fin N → ℝ := fun i => U i m
  have hnonneg := hA.dotProduct_mulVec_nonneg v
  have hv_norm : Uᵀ *ᵥ v = Pi.single m (1 : ℝ) := by
    ext k
    have hmul : (Uᵀ * U) k m = (1 : Matrix (Fin N) (Fin N) ℝ) k m := by
      rw [unitary_transpose_mul hA.isHermitian]
    have hleft : (Uᵀ *ᵥ v) k = (Uᵀ * U) k m := by
      simp [mulVec, dotProduct, Matrix.mul_apply, v]
    rw [hleft, hmul]
    by_cases hkm : k = m <;> simp [hkm, Matrix.one_apply]
  have hval : star v ⬝ᵥ (A *ᵥ v) = hA.isHermitian.eigenvalues m := by
    have hA_eq := spectral_eq_spectralMat hA.isHermitian
    conv_lhs => rw [hA_eq]
    unfold spectralMat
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

private lemma trace_mul_nonneg_of_posSemidef {N : ℕ} {A B : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : 0 ≤ Matrix.trace (A * B) := by
  rw [spectral_eq_spectralMat hA.isHermitian]
  unfold spectralMat
  set U : Matrix (Fin N) (Fin N) ℝ := (hA.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
  have htr : Matrix.trace (U * Matrix.diagonal hA.isHermitian.eigenvalues * Uᵀ * B) =
      Matrix.trace (Matrix.diagonal hA.isHermitian.eigenvalues * (Uᵀ * B * U)) := by
    calc
      Matrix.trace (U * Matrix.diagonal hA.isHermitian.eigenvalues * Uᵀ * B)
          = Matrix.trace (U * (Matrix.diagonal hA.isHermitian.eigenvalues * Uᵀ * B)) := by
              simp only [Matrix.mul_assoc]
      _ = Matrix.trace ((Matrix.diagonal hA.isHermitian.eigenvalues * Uᵀ * B) * U) :=
            Matrix.trace_mul_comm U _
      _ = Matrix.trace (Matrix.diagonal hA.isHermitian.eigenvalues * (Uᵀ * B * U)) := by
            simp only [Matrix.mul_assoc]
  rw [htr]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.diagonal_apply]
  refine Finset.sum_nonneg fun m _ => ?_
  rw [Finset.sum_eq_single m]
  · simp only [↓reduceIte]
    have hlam := posSemidef_eigenvalues_nonneg hA m
    have hdiag : 0 ≤ (Uᵀ * B * U) m m := by
      set v : Fin N → ℝ := fun i => U i m
      have hnn := hB.dotProduct_mulVec_nonneg v
      have hBt : Bᵀ = B := by
        simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hB.isHermitian
      have hBsym : ∀ a b : Fin N, B b a = B a b := fun a b => congrFun (congrFun hBt a) b
      have heq : star v ⬝ᵥ (B *ᵥ v) = (Uᵀ * B * U) m m := by
        simp only [star_trivial, dotProduct, mulVec, Matrix.mul_apply, Matrix.transpose_apply, v,
          Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        rw [hBsym i j]
        ring
      linarith
    exact mul_nonneg hlam hdiag
  · intro j _ hjm; simp [hjm.symm]
  · intro hm; exact (hm (Finset.mem_univ m)).elim

private lemma frobInner_eq_trace_transpose_mul {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ) :
    frobInner A B = Matrix.trace (Aᵀ * B) := by
  unfold frobInner
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

private lemma frobInner_eq_trace_mul_of_herm {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.IsHermitian) (B : Matrix (Fin N) (Fin N) ℝ) :
    frobInner A B = Matrix.trace (A * B) := by
  rw [frobInner_eq_trace_transpose_mul]
  have hAt : Aᵀ = A := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hA
  rw [hAt]

private lemma frobSq_nonneg {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) : 0 ≤ frobSq A := by
  unfold frobSq frobInner
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg (A i j)

private lemma frobSq_eq_zero_iff {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) :
    frobSq A = 0 ↔ A = 0 := by
  constructor
  · intro h0
    ext i j
    have hsum : ∀ i' ∈ (Finset.univ : Finset (Fin N)),
        (∑ j' : Fin N, A i' j' * A i' j') = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i' _ =>
        Finset.sum_nonneg fun j' _ => mul_self_nonneg _).mp h0
    have hij := (Finset.sum_eq_zero_iff_of_nonneg fun j' _ =>
        mul_self_nonneg (A i j')).mp (hsum i (Finset.mem_univ i)) j (Finset.mem_univ j)
    exact mul_self_eq_zero.mp hij
  · intro h0; subst h0; simp [frobSq, frobInner]

private lemma frobInner_sq_le {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ) :
    (frobInner A B) ^ 2 ≤ frobSq A * frobSq B := by
  have hquad : ∀ t : ℝ, 0 ≤ frobSq (A + t • B) := fun t => frobSq_nonneg _
  have hexp : ∀ t : ℝ, frobSq (A + t • B) = frobSq A + 2 * t * frobInner A B + t ^ 2 * frobSq B := by
    intro t
    unfold frobSq frobInner
    have hterm : ∀ i j : Fin N,
        (A i j + t * B i j) * (A i j + t * B i j) =
          A i j * A i j + 2 * t * (A i j * B i j) + t ^ 2 * (B i j * B i j) := by
      intro i j; ring
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, hterm, Finset.sum_add_distrib,
      ← Finset.mul_sum]
  by_cases hB : frobSq B = 0
  · have hB0 := (frobSq_eq_zero_iff B).mp hB
    subst hB0
    simp [frobInner, frobSq]
  · have hBpos : 0 < frobSq B := lt_of_le_of_ne (frobSq_nonneg B) (Ne.symm hB)
    have h := hquad (-frobInner A B / frobSq B)
    rw [hexp] at h
    have halg : frobSq A + 2 * (-frobInner A B / frobSq B) * frobInner A B +
        (-frobInner A B / frobSq B) ^ 2 * frobSq B =
        (frobSq A * frobSq B - (frobInner A B) ^ 2) / frobSq B := by
      field_simp [hBpos.ne']
      ring
    rw [halg, div_nonneg_iff] at h
    rcases h with ⟨hnum, _⟩ | ⟨_, hden⟩
    · linarith
    · linarith

private lemma posDef_det_pos {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ} (hA : A.PosDef) :
    0 < Matrix.det A := by
  rw [spectral_eq_spectralMat hA.isHermitian, spectralMat_det]
  exact Finset.prod_pos fun m _ => posDef_eigenvalues_pos hA m

private lemma posDef_conj {N : ℕ} {A B : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosDef) (hB : B.IsHermitian) (hB_inv : ∀ x : Fin N → ℝ, B *ᵥ x = 0 → x = 0) :
    (B * A * B).PosDef := by
  have hHerm : (B * A * B).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    have hBt : Bᵀ = B := by simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hB
    have hAt : Aᵀ = A := by simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hA.isHermitian
    simp [Matrix.transpose_mul, hBt, hAt, Matrix.mul_assoc]
  refine Matrix.PosDef.of_dotProduct_mulVec_pos hHerm ?_
  intro x hx
  have hBx : B *ᵥ x ≠ 0 := fun h0 => hx (hB_inv x h0)
  have hpos := hA.dotProduct_mulVec_pos hBx
  have hBt : Bᵀ = B := by simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hB
  have heq : star x ⬝ᵥ ((B * A * B) *ᵥ x) = star (B *ᵥ x) ⬝ᵥ (A *ᵥ (B *ᵥ x)) := by
    simp only [star_trivial]
    rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
    have hvec : x ᵥ* B = B *ᵥ x := by
      ext i
      have hBi : ∀ j, B j i = B i j := fun j => congrFun (congrFun hBt i) j
      simp [vecMul, mulVec, dotProduct, hBi, mul_comm]
    rw [hvec]
  linarith

private lemma posDef_mulVec_injective {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosDef) (x : Fin N → ℝ) (hx : A *ᵥ x = 0) : x = 0 := by
  by_contra hne
  have hpos := hA.dotProduct_mulVec_pos hne
  rw [hx, dotProduct_zero] at hpos
  linarith

private lemma posSemidef_sub_of_le_one {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    (hA : A.PosDef) (h1A : (1 - A).PosSemidef) :
    (spectralMat hA.isHermitian (fun m => 1 / hA.isHermitian.eigenvalues m) - 1).PosSemidef := by
  have hle : ∀ m : Fin N, hA.isHermitian.eigenvalues m ≤ 1 := by
    intro m
    set U : Matrix (Fin N) (Fin N) ℝ := (hA.isHermitian.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
    set v : Fin N → ℝ := fun i => U i m
    have hnn := h1A.dotProduct_mulVec_nonneg v
    have hv_norm : Uᵀ *ᵥ v = Pi.single m (1 : ℝ) := by
      ext k
      have hmul : (Uᵀ * U) k m = (1 : Matrix (Fin N) (Fin N) ℝ) k m := by
        rw [unitary_transpose_mul hA.isHermitian]
      have hleft : (Uᵀ *ᵥ v) k = (Uᵀ * U) k m := by simp [mulVec, dotProduct, Matrix.mul_apply, v]
      rw [hleft, hmul]
      by_cases hkm : k = m <;> simp [hkm, Matrix.one_apply]
    have hvv : star v ⬝ᵥ v = 1 := by
      have h1 : (Uᵀ * U) m m = 1 := by rw [unitary_transpose_mul hA.isHermitian]; simp
      have h2 : star v ⬝ᵥ v = (Uᵀ * U) m m := by
        simp [star_trivial, dotProduct, Matrix.mul_apply, Matrix.transpose_apply, v]
      linarith
    have hvAv : star v ⬝ᵥ (A *ᵥ v) = hA.isHermitian.eigenvalues m := by
      have hA_eq := spectral_eq_spectralMat hA.isHermitian
      conv_lhs => rw [hA_eq]
      unfold spectralMat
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
    have hdiff : star v ⬝ᵥ ((1 - A) *ᵥ v) = star v ⬝ᵥ v - star v ⬝ᵥ (A *ᵥ v) := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub]
    linarith
  rw [← spectralMat_one hA.isHermitian, spectralMat_sub]
  refine spectralMat_posSemidef hA.isHermitian fun m => ?_
  have hpos := posDef_eigenvalues_pos hA m
  have h1 := (one_le_div hpos).mpr (hle m)
  linarith

/-! ### 1. Scalar Pauli-Screened Global Maximum -/

/-- **Theorem 1 — Scalar Pauli-Screened Maximum (`scalar_screened_max`).**
For `γ > 0`, arbitrary `λ : ℝ` (including `λ ≤ 0`), and every `g ∈ [0, 1)`,
`g*(λ) = max(λ, 0) / (max(λ, 0) + γ) ∈ [0, 1)` uniquely maximizes `(λ + γ) g + γ log(1 - g)`
with exact value `max(λ, 0) - γ log(1 + max(λ, 0) / γ)`. -/
theorem scalar_screened_max (γ lam : ℝ) (hγ : 0 < γ) :
    (0 ≤ screenedScalar γ lam ∧ screenedScalar γ lam < 1) ∧
    ((lam + γ) * screenedScalar γ lam + γ * Real.log (1 - screenedScalar γ lam) =
      screenedScalarEnv γ lam) ∧
    (∀ g : ℝ, 0 ≤ g → g < 1 →
      (lam + γ) * g + γ * Real.log (1 - g) ≤ screenedScalarEnv γ lam ∧
      ((lam + γ) * g + γ * Real.log (1 - g) = screenedScalarEnv γ lam ↔
        g = screenedScalar γ lam)) := by
  set p := max lam 0
  set q := max (-lam) 0
  have hp : 0 ≤ p := le_max_right lam 0
  have hq : 0 ≤ q := le_max_right (-lam) 0
  have hlam : lam = p - q := by
    by_cases h : 0 ≤ lam
    · simp [p, q, max_eq_left h, max_eq_right (by linarith : -lam ≤ 0)]
    · push Not at h
      simp [p, q, max_eq_right (le_of_lt h), max_eq_left (by linarith : 0 ≤ -lam)]
  have hpq : p * q = 0 := by
    by_cases h : 0 ≤ lam
    · simp [p, q, max_eq_right (by linarith : -lam ≤ 0)]
    · push Not at h
      simp [p, q, max_eq_right (le_of_lt h)]
  have hden : 0 < p + γ := by linarith
  have hgs_eq : screenedScalar γ lam = p / (p + γ) := rfl
  have hgs_nn : 0 ≤ screenedScalar γ lam := div_nonneg hp hden.le
  have hgs_lt : screenedScalar γ lam < 1 := (div_lt_one hden).mpr (by linarith)
  have h1m_gs : 1 - screenedScalar γ lam = γ / (p + γ) := by
    rw [hgs_eq]; field_simp [hden.ne']; ring
  have hval : (lam + γ) * screenedScalar γ lam + γ * Real.log (1 - screenedScalar γ lam) =
      screenedScalarEnv γ lam := by
    unfold screenedScalarEnv
    rw [h1m_gs, hgs_eq]
    have hlog : Real.log (γ / (p + γ)) = -Real.log (1 + p / γ) := by
      have harg : 1 + p / γ = (p + γ) / γ := by field_simp [hγ.ne']; ring
      rw [harg, Real.log_div hγ.ne' hden.ne', Real.log_div hden.ne' hγ.ne']
      ring
    rw [hlog]
    have hq_term : q * (p / (p + γ)) = 0 := by
      rw [← mul_div_assoc, mul_comm q p, hpq, zero_div]
    have halg : (lam + γ) * (p / (p + γ)) = p := by
      calc
        (lam + γ) * (p / (p + γ)) = (p - q + γ) * (p / (p + γ)) := by rw [hlam]
        _ = (p + γ) * (p / (p + γ)) - q * (p / (p + γ)) := by ring
        _ = p - 0 := by rw [mul_div_cancel₀ p hden.ne', hq_term]
        _ = p := sub_zero p
    change (lam + γ) * (p / (p + γ)) + γ * -Real.log (1 + p / γ) = p - γ * Real.log (1 + p / γ)
    rw [halg]
    ring
  refine ⟨⟨hgs_nn, hgs_lt⟩, hval, ?_⟩
  intro g hg0 hg1
  have h1mg : 0 < 1 - g := by linarith
  have h1mgs_pos : 0 < 1 - screenedScalar γ lam := by linarith
  set μ := (1 - g) / (1 - screenedScalar γ lam)
  have hμ_pos : 0 < μ := div_pos h1mg h1mgs_pos
  have hgap : screenedScalarEnv γ lam - ((lam + γ) * g + γ * Real.log (1 - g)) =
      q * g + γ * (μ - 1 - Real.log μ) := by
    rw [← hval]
    have hlog_diff : Real.log (1 - screenedScalar γ lam) - Real.log (1 - g) = -Real.log μ := by
      simp only [μ, Real.log_div h1mg.ne' h1mgs_pos.ne']
      ring
    have hlin : (lam + γ) * (screenedScalar γ lam - g) =
        q * g + γ * (μ - 1) := by
      have hq_term : q * screenedScalar γ lam = 0 := by
        rw [hgs_eq, ← mul_div_assoc, mul_comm q p, hpq, zero_div]
      have hμ_eq : γ * (μ - 1) = (p + γ) * (screenedScalar γ lam - g) := by
        simp only [μ, h1m_gs]
        field_simp [hγ.ne', hden.ne']
        rw [hgs_eq]
        field_simp [hden.ne']
        ring
      have hlam_exp : (lam + γ) * (screenedScalar γ lam - g) =
          (p + γ) * (screenedScalar γ lam - g) - q * screenedScalar γ lam + q * g := by
        calc
          (lam + γ) * (screenedScalar γ lam - g)
              = (p - q + γ) * (screenedScalar γ lam - g) := by rw [hlam]
          _ = (p + γ) * (screenedScalar γ lam - g) - q * screenedScalar γ lam + q * g := by ring
      linarith
    calc
      (lam + γ) * screenedScalar γ lam + γ * Real.log (1 - screenedScalar γ lam) -
          ((lam + γ) * g + γ * Real.log (1 - g))
          = (lam + γ) * (screenedScalar γ lam - g) +
              γ * (Real.log (1 - screenedScalar γ lam) - Real.log (1 - g)) := by ring
      _ = (q * g + γ * (μ - 1)) + γ * (-Real.log μ) := by rw [hlin, hlog_diff]
      _ = q * g + γ * (μ - 1 - Real.log μ) := by ring
  have hlog_le : Real.log μ ≤ μ - 1 := Real.log_le_sub_one_of_pos hμ_pos
  have hqg : 0 ≤ q * g := mul_nonneg hq hg0
  have hle : (lam + γ) * g + γ * Real.log (1 - g) ≤ screenedScalarEnv γ lam := by
    have h1 : 0 ≤ γ * (μ - 1 - Real.log μ) := mul_nonneg hγ.le (by linarith)
    linarith
  refine ⟨hle, ?_⟩
  constructor
  · intro heq
    have h0 : q * g + γ * (μ - 1 - Real.log μ) = 0 := by linarith
    have hterm : γ * (μ - 1 - Real.log μ) = 0 := by
      have h1 : 0 ≤ γ * (μ - 1 - Real.log μ) := mul_nonneg hγ.le (by linarith)
      linarith
    have hμ_log : Real.log μ = μ - 1 := by
      have : μ - 1 - Real.log μ = 0 := (mul_eq_zero.mp hterm).resolve_left hγ.ne'
      linarith
    have hμ1 : μ = 1 := by
      by_contra hne
      have hlt := Real.log_lt_sub_one_of_pos hμ_pos hne
      linarith
    have : 1 - g = 1 - screenedScalar γ lam := by
      have := (div_eq_one_iff_eq h1mgs_pos.ne').mp hμ1
      exact this
    linarith
  · intro hge
    subst hge
    exact hval

/-! ### 2. Non-Commutative Matrix Global Maximization (`screened_global_max`) -/

/-- Exact feasibility and objective value of `G*(K)` on `0 ≼ G ≺ I`. -/
private lemma screenedGram_feasible_and_value {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) {γ : ℝ} (hγ : 0 < γ) :
    (screenedGram hK γ).IsHermitian ∧
    (screenedGram hK γ).PosSemidef ∧
    (1 - screenedGram hK γ).PosDef ∧
    screenedObj γ K (screenedGram hK γ) = screenedEnv hK γ := by
  have hgs : ∀ m, 0 ≤ screenedScalar γ (hK.eigenvalues m) ∧
      screenedScalar γ (hK.eigenvalues m) < 1 :=
    fun m => (scalar_screened_max γ (hK.eigenvalues m) hγ).1
  have hHerm : (screenedGram hK γ).IsHermitian := spectralMat_isHermitian hK _
  have hPSD : (screenedGram hK γ).PosSemidef :=
    spectralMat_posSemidef hK fun m => (hgs m).1
  have h1m : 1 - screenedGram hK γ =
      spectralMat hK (fun m => 1 - screenedScalar γ (hK.eigenvalues m)) := by
    unfold screenedGram
    rw [← spectralMat_one hK, spectralMat_sub]
  have hPD : (1 - screenedGram hK γ).PosDef := by
    rw [h1m]
    exact spectralMat_posDef hK fun m => by linarith [(hgs m).2]
  have hval : screenedObj γ K (screenedGram hK γ) = screenedEnv hK γ := by
    unfold screenedObj screenedEnv screenedGram
    have hK_eq := spectral_eq_spectralMat hK
    have htrK : Matrix.trace (K * spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m))) =
        ∑ m : Fin N, hK.eigenvalues m * screenedScalar γ (hK.eigenvalues m) := by
      have hK_mul : K * spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m)) =
          spectralMat hK hK.eigenvalues * spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m)) :=
        congrArg (· * spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m))) (spectral_eq_spectralMat hK)
      rw [hK_mul, spectralMat_mul, spectralMat_trace]
    rw [htrK, spectralMat_trace]
    rw [show 1 - spectralMat hK (fun m => screenedScalar γ (hK.eigenvalues m)) =
        spectralMat hK (fun m => 1 - screenedScalar γ (hK.eigenvalues m)) from h1m]
    rw [spectralMat_det, Real.log_prod fun m _ => ne_of_gt (by linarith [(hgs m).2])]
    rw [mul_add, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hm := (scalar_screened_max γ (hK.eigenvalues m) hγ).2.1
    linarith
  exact ⟨hHerm, hPSD, hPD, hval⟩

/-- **Theorem 2 — Matrix Pauli-Screened Global Maximum (`screened_global_max`).**
For EVERY Hermitian `K` (including indefinite `K`) and `γ > 0`, `G*(K) = K_+(K_+ + γ I)⁻¹`
is feasible (`0 ≼ G*(K) ≺ I`) and is the **UNIQUE** global maximizer of
`Ψ_γ(G, K) = Tr(K G) + γ(Tr G + log det(1 - G))` over ALL symmetric `G` with `0 ≼ G ≺ I`
(without assuming `G` commutes with `K`). -/
theorem screened_global_max {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) {γ : ℝ} (hγ : 0 < γ) :
    (screenedGram hK γ).IsHermitian ∧
    (screenedGram hK γ).PosSemidef ∧
    (1 - screenedGram hK γ).PosDef ∧
    screenedObj γ K (screenedGram hK γ) = screenedEnv hK γ ∧
    (∀ G : Matrix (Fin N) (Fin N) ℝ, G.PosSemidef → (1 - G).PosDef →
      screenedObj γ K G ≤ screenedEnv hK γ ∧
      (screenedObj γ K G = screenedEnv hK γ ↔ G = screenedGram hK γ)) := by
  obtain ⟨hHerm, hPSD, hPD, hval⟩ := screenedGram_feasible_and_value hK hγ
  refine ⟨hHerm, hPSD, hPD, hval, ?_⟩
  intro G hG_psd h1G_pd
  set Gstar := screenedGram hK γ
  set H := 1 - G
  set Hstar := 1 - Gstar
  have hlam_pos : ∀ m, 0 < max (hK.eigenvalues m) 0 + γ :=
    fun m => lt_of_lt_of_le hγ (by linarith [le_max_right (hK.eigenvalues m) 0])
  have h1m_eq : ∀ m, 1 - screenedScalar γ (hK.eigenvalues m) =
      γ / (max (hK.eigenvalues m) 0 + γ) := by
    intro m; unfold screenedScalar; field_simp [(hlam_pos m).ne']; ring
  set Kpos := spectralMat hK (fun m => max (hK.eigenvalues m) 0)
  set Kneg := spectralMat hK (fun m => max (-hK.eigenvalues m) 0)
  have hKsplit : K = Kpos - Kneg := by
    have hK_eq := spectral_eq_spectralMat hK
    conv_lhs => rw [hK_eq]
    rw [spectralMat_sub]
    congr 1; ext m
    by_cases hm : 0 ≤ hK.eigenvalues m
    · simp [max_eq_left hm, max_eq_right (by linarith : -hK.eigenvalues m ≤ 0)]
    · push Not at hm
      simp [max_eq_right (le_of_lt hm), max_eq_left (by linarith : 0 ≤ -hK.eigenvalues m)]
  have hKneg_psd : Kneg.PosSemidef := spectralMat_posSemidef hK fun m => le_max_right _ 0
  have hKneg_Gstar : Kneg * Gstar = 0 := by
    unfold Kneg Gstar screenedGram
    rw [spectralMat_mul]
    have hz : (fun m => max (-hK.eigenvalues m) 0 * screenedScalar γ (hK.eigenvalues m)) =
        fun _ => (0 : ℝ) := by
      ext m; unfold screenedScalar
      by_cases hm : 0 ≤ hK.eigenvalues m
      · simp [max_eq_right (by linarith : -hK.eigenvalues m ≤ 0)]
      · push Not at hm
        simp [max_eq_right (le_of_lt hm)]
    rw [hz]
    unfold spectralMat
    simp [Matrix.diagonal_zero]
  set Hstar_inv := spectralMat hK (fun m => (max (hK.eigenvalues m) 0 + γ) / γ)
  set Hstar_isqrt := spectralMat hK (fun m => Real.sqrt ((max (hK.eigenvalues m) 0 + γ) / γ))
  have hHs_inv_eq : Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ) = γ • Hstar_inv := by
    rw [← spectralMat_one hK, spectralMat_smul, spectralMat_add, spectralMat_smul]
    congr 1; ext m; field_simp [hγ.ne']
  have hHs_isqrt_sq : Hstar_isqrt * Hstar_isqrt = Hstar_inv := by
    rw [spectralMat_mul]
    congr 1; ext m
    exact Real.mul_self_sqrt (div_nonneg (hlam_pos m).le hγ.le)
  have hHs_eq : Hstar = spectralMat hK (fun m => γ / (max (hK.eigenvalues m) 0 + γ)) := by
    change 1 - screenedGram hK γ = _
    unfold screenedGram
    rw [← spectralMat_one hK, spectralMat_sub]
    congr 1; ext m; exact h1m_eq m
  have hHs_inv_mul : Hstar_inv * Hstar = 1 := by
    rw [hHs_eq, spectralMat_mul]
    have h1 : (fun m => (max (hK.eigenvalues m) 0 + γ) / γ *
        (γ / (max (hK.eigenvalues m) 0 + γ))) = fun _ => (1 : ℝ) := by
      ext m; field_simp [hγ.ne', (hlam_pos m).ne']
    rw [h1, spectralMat_one]
  set M := Hstar_isqrt * H * Hstar_isqrt
  have hHs_isqrt_pd : Hstar_isqrt.PosDef :=
    spectralMat_posDef hK fun m => Real.sqrt_pos.mpr (div_pos (hlam_pos m) hγ)
  have hM_pd : M.PosDef :=
    posDef_conj h1G_pd hHs_isqrt_pd.isHermitian (posDef_mulVec_injective hHs_isqrt_pd)
  have hdet_M : Matrix.det M = Matrix.det H / Matrix.det Hstar := by
    have hdet_inv : Matrix.det Hstar_inv * Matrix.det Hstar = 1 := by
      rw [← Matrix.det_mul, hHs_inv_mul, Matrix.det_one]
    have hdet_isqrt : Matrix.det Hstar_isqrt * Matrix.det Hstar_isqrt = Matrix.det Hstar_inv := by
      rw [← Matrix.det_mul, hHs_isqrt_sq]
    have hdet_Hs_pos := posDef_det_pos hPD
    have h1 : Matrix.det M = Matrix.det Hstar_inv * Matrix.det H := by
      simp only [M, Matrix.det_mul]
      calc
        Matrix.det Hstar_isqrt * Matrix.det H * Matrix.det Hstar_isqrt
            = (Matrix.det Hstar_isqrt * Matrix.det Hstar_isqrt) * Matrix.det H := by ring
        _ = Matrix.det Hstar_inv * Matrix.det H := by rw [hdet_isqrt]
    rw [h1]
    field_simp [hdet_Hs_pos.ne']
    calc
      Matrix.det Hstar_inv * Matrix.det H * Matrix.det Hstar
          = (Matrix.det Hstar_inv * Matrix.det Hstar) * Matrix.det H := by ring
      _ = Matrix.det H := by rw [hdet_inv, one_mul]
  have htr_M : Matrix.trace M = Matrix.trace (Hstar_inv * H) := by
    calc
      Matrix.trace (Hstar_isqrt * H * Hstar_isqrt)
          = Matrix.trace (Hstar_isqrt * (Hstar_isqrt * H)) := Matrix.trace_mul_comm _ Hstar_isqrt
      _ = Matrix.trace ((Hstar_isqrt * Hstar_isqrt) * H) := by simp only [Matrix.mul_assoc]
      _ = Matrix.trace (Hstar_inv * H) := by rw [hHs_isqrt_sq]
  have hgap : screenedEnv hK γ - screenedObj γ K G =
      Matrix.trace (Kneg * G) +
        γ * ∑ m : Fin N, (hM_pd.isHermitian.eigenvalues m - 1 -
          Real.log (hM_pd.isHermitian.eigenvalues m)) := by
    rw [← hval]
    unfold screenedObj
    have hdet_H_pos := posDef_det_pos h1G_pd
    have hdet_Hs_pos := posDef_det_pos hPD
    have hlog_M : Real.log (Matrix.det Hstar) - Real.log (Matrix.det H) =
        -(∑ m : Fin N, Real.log (hM_pd.isHermitian.eigenvalues m)) := by
      have hM_det_eig : Matrix.det M = ∏ m : Fin N, hM_pd.isHermitian.eigenvalues m := by
        conv_lhs => rw [spectral_eq_spectralMat hM_pd.isHermitian]
        exact spectralMat_det hM_pd.isHermitian _
      have hlog_eq : Real.log (Matrix.det M) =
          ∑ m : Fin N, Real.log (hM_pd.isHermitian.eigenvalues m) := by
        rw [hM_det_eig, Real.log_prod fun m _ => (posDef_eigenvalues_pos hM_pd m).ne']
      rw [hdet_M, Real.log_div hdet_H_pos.ne' hdet_Hs_pos.ne'] at hlog_eq
      linarith
    have htr_M_eig : Matrix.trace M = ∑ m : Fin N, hM_pd.isHermitian.eigenvalues m := by
      conv_lhs => rw [spectral_eq_spectralMat hM_pd.isHermitian]
      exact spectralMat_trace hM_pd.isHermitian _
    have htr_1 : Matrix.trace (1 : Matrix (Fin N) (Fin N) ℝ) = ∑ _m : Fin N, (1 : ℝ) := by
      simp [Matrix.trace]
    have htr_lin : Matrix.trace (K * Gstar) - Matrix.trace (K * G) +
        γ * (Matrix.trace Gstar - Matrix.trace G) =
        Matrix.trace (Kneg * G) + γ * (Matrix.trace M - Matrix.trace (1 : Matrix (Fin N) (Fin N) ℝ)) := by
      have hdiff_G : Gstar - G = H - Hstar := by simp [H, Hstar]
      have h1 : Matrix.trace (K * Gstar) - Matrix.trace (K * G) +
          γ * (Matrix.trace Gstar - Matrix.trace G) =
          Matrix.trace ((K + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (Gstar - G)) := by
        have hsm : (γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (Gstar - G) =
            γ • Gstar - γ • G := by
          rw [Matrix.smul_mul, Matrix.one_mul, smul_sub]
        rw [Matrix.add_mul, Matrix.mul_sub, hsm, Matrix.trace_add, Matrix.trace_sub,
          Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul]
        ring
      rw [h1, hKsplit]
      have hsplit2 : (Kpos - Kneg + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (Gstar - G) =
          (Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H - Hstar) - Kneg * Gstar + Kneg * G := by
        have h1a : Kpos - Kneg + γ • (1 : Matrix (Fin N) (Fin N) ℝ) =
            (Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - Kneg := by abel
        calc
          (Kpos - Kneg + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (Gstar - G)
              = ((Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - Kneg) * (Gstar - G) := by rw [h1a]
          _ = (Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (Gstar - G) - Kneg * (Gstar - G) :=
                Matrix.sub_mul _ _ _
          _ = (Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H - Hstar) - (Kneg * Gstar - Kneg * G) := by
                rw [Matrix.mul_sub Kneg Gstar G, hdiff_G]
          _ = (Kpos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H - Hstar) - Kneg * Gstar + Kneg * G := by
                abel
      rw [hsplit2, hKneg_Gstar, sub_zero, hHs_inv_eq, Matrix.smul_mul, Matrix.mul_sub,
        hHs_inv_mul, Matrix.trace_add, Matrix.trace_smul, Matrix.trace_sub, smul_eq_mul, htr_M]
      ring
    have hsum_split : ∑ m : Fin N, (hM_pd.isHermitian.eigenvalues m - 1 -
        Real.log (hM_pd.isHermitian.eigenvalues m)) =
        Matrix.trace M - Matrix.trace (1 : Matrix (Fin N) (Fin N) ℝ) -
          ∑ m : Fin N, Real.log (hM_pd.isHermitian.eigenvalues m) := by
      rw [htr_M_eig, htr_1]
      simp_rw [Finset.sum_sub_distrib]
    rw [hsum_split]
    have hobj_diff : Matrix.trace (K * Gstar) + γ * (Matrix.trace Gstar + Real.log (Matrix.det Hstar)) -
        (Matrix.trace (K * G) + γ * (Matrix.trace G + Real.log (Matrix.det H))) =
        (Matrix.trace (K * Gstar) - Matrix.trace (K * G) + γ * (Matrix.trace Gstar - Matrix.trace G)) +
          γ * (Real.log (Matrix.det Hstar) - Real.log (Matrix.det H)) := by ring
    change Matrix.trace (K * Gstar) + γ * (Matrix.trace Gstar + Real.log (Matrix.det Hstar)) -
        (Matrix.trace (K * G) + γ * (Matrix.trace G + Real.log (Matrix.det H))) = _
    rw [hobj_diff, htr_lin, hlog_M]
    ring
  have hterm_nn : ∀ m : Fin N,
      0 ≤ hM_pd.isHermitian.eigenvalues m - 1 - Real.log (hM_pd.isHermitian.eigenvalues m) := by
    intro m
    have := Real.log_le_sub_one_of_pos (posDef_eigenvalues_pos hM_pd m)
    linarith
  have htr_kn_nn : 0 ≤ Matrix.trace (Kneg * G) := trace_mul_nonneg_of_posSemidef hKneg_psd hG_psd
  have hsum_nn : 0 ≤ ∑ m : Fin N, (hM_pd.isHermitian.eigenvalues m - 1 -
      Real.log (hM_pd.isHermitian.eigenvalues m)) := Finset.sum_nonneg fun m _ => hterm_nn m
  have hle : screenedObj γ K G ≤ screenedEnv hK γ := by
    have := mul_nonneg hγ.le hsum_nn
    linarith
  refine ⟨hle, ?_⟩
  constructor
  · intro heq
    have hsum0 : ∑ m : Fin N, (hM_pd.isHermitian.eigenvalues m - 1 -
        Real.log (hM_pd.isHermitian.eigenvalues m)) = 0 := by
      have h1 : γ * ∑ m : Fin N, (hM_pd.isHermitian.eigenvalues m - 1 -
          Real.log (hM_pd.isHermitian.eigenvalues m)) = 0 := by
        have := mul_nonneg hγ.le hsum_nn
        linarith
      exact (mul_eq_zero.mp h1).resolve_left hγ.ne'
    have heig1 : ∀ m : Fin N, hM_pd.isHermitian.eigenvalues m = 1 := by
      intro m
      have hm0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hterm_nn j).mp hsum0 m (Finset.mem_univ m)
      by_contra hne
      have hlt := Real.log_lt_sub_one_of_pos (posDef_eigenvalues_pos hM_pd m) hne
      linarith
    have hM1 : M = 1 := by
      rw [spectral_eq_spectralMat hM_pd.isHermitian]
      have : hM_pd.isHermitian.eigenvalues = fun _ => (1 : ℝ) := funext heig1
      rw [this, spectralMat_one]
    have hH_eq : H = Hstar := by
      set Hstar_sqrt := spectralMat hK (fun m => Real.sqrt (γ / (max (hK.eigenvalues m) 0 + γ)))
      have hpair : Hstar_sqrt * Hstar_isqrt = 1 := by
        rw [spectralMat_mul]
        have h1 : (fun m => Real.sqrt (γ / (max (hK.eigenvalues m) 0 + γ)) *
            Real.sqrt ((max (hK.eigenvalues m) 0 + γ) / γ)) = fun _ => (1 : ℝ) := by
          ext m
          rw [← Real.sqrt_mul (div_nonneg hγ.le (hlam_pos m).le)]
          have : γ / (max (hK.eigenvalues m) 0 + γ) * ((max (hK.eigenvalues m) 0 + γ) / γ) = 1 := by
            field_simp [hγ.ne', (hlam_pos m).ne']
          rw [this, Real.sqrt_one]
        rw [h1, spectralMat_one]
      have hpairR : Hstar_isqrt * Hstar_sqrt = 1 := by
        rw [spectralMat_mul]
        have h1 : (fun m => Real.sqrt ((max (hK.eigenvalues m) 0 + γ) / γ) *
            Real.sqrt (γ / (max (hK.eigenvalues m) 0 + γ))) = fun _ => (1 : ℝ) := by
          ext m
          rw [← Real.sqrt_mul (div_nonneg (hlam_pos m).le hγ.le)]
          have : (max (hK.eigenvalues m) 0 + γ) / γ * (γ / (max (hK.eigenvalues m) 0 + γ)) = 1 := by
            field_simp [hγ.ne', (hlam_pos m).ne']
          rw [this, Real.sqrt_one]
        rw [h1, spectralMat_one]
      have hsq : Hstar_sqrt * Hstar_sqrt = Hstar := by
        rw [spectralMat_mul, hHs_eq]
        congr 1; ext m
        exact Real.mul_self_sqrt (div_nonneg hγ.le (hlam_pos m).le)
      calc
        H = 1 * H * 1 := by rw [Matrix.one_mul, Matrix.mul_one]
        _ = (Hstar_sqrt * Hstar_isqrt) * H * (Hstar_isqrt * Hstar_sqrt) := by rw [hpair, hpairR]
        _ = Hstar_sqrt * M * Hstar_sqrt := by simp only [M, Matrix.mul_assoc]
        _ = Hstar_sqrt * 1 * Hstar_sqrt := by rw [hM1]
        _ = Hstar := by rw [Matrix.mul_one, hsq]
    have : 1 - G = 1 - Gstar := hH_eq
    exact sub_right_inj.mp this
  · intro hGeq
    subst hGeq
    exact hval

/-! ### 3. Convexity Supporting Inequality, Co-Coercivity & Global `(1/γ)`-Lipschitz Gradient -/

/-- Exact supporting inequality `Φ*_γ(K₂) - Φ*_γ(K₁) ≥ Tr(G*(K₁)(K₂ - K₁))`. -/
theorem screened_env_supporting {N : ℕ} {K₁ K₂ : Matrix (Fin N) (Fin N) ℝ}
    (hK₁ : K₁.IsHermitian) (hK₂ : K₂.IsHermitian) {γ : ℝ} (hγ : 0 < γ) :
    Matrix.trace (screenedGram hK₁ γ * (K₂ - K₁)) ≤ screenedEnv hK₂ γ - screenedEnv hK₁ γ := by
  obtain ⟨_, hPSD₁, hPD₁, hval₁, _⟩ := screened_global_max hK₁ hγ
  obtain ⟨_, _, _, _, hmax₂⟩ := screened_global_max hK₂ hγ
  have hle := (hmax₂ (screenedGram hK₁ γ) hPSD₁ hPD₁).1
  unfold screenedObj at hle hval₁
  have htr : Matrix.trace (K₂ * screenedGram hK₁ γ) - Matrix.trace (K₁ * screenedGram hK₁ γ) =
      Matrix.trace (screenedGram hK₁ γ * (K₂ - K₁)) := by
    rw [Matrix.trace_mul_comm K₂, Matrix.trace_mul_comm K₁, ← Matrix.trace_sub, ← Matrix.mul_sub]
  linarith

/-- **Theorem 3 — Convexity, Co-Coercivity & Global `(1/γ)`-Lipschitz Continuity (`screened_gradient_lipschitz`).**
For ALL Hermitian `K₁, K₂` and `γ > 0`:
1. Convex supporting inequality: `Tr(G*(K₁)(K₂ - K₁)) ≤ Φ*_γ(K₂) - Φ*_γ(K₁)`.
2. Frobenius co-coercivity: `γ ‖G*(K₁) - G*(K₂)‖_F² ≤ Tr((K₁ - K₂)(G*(K₁) - G*(K₂)))`.
3. Global `(1/γ)`-Lipschitz continuity: `‖G*(K₁) - G*(K₂)‖_F² ≤ (1 / γ²) ‖K₁ - K₂‖_F²`
   (equivalently `Real.sqrt (frobSq (G₁ - G₂)) ≤ (1 / γ) * Real.sqrt (frobSq (K₁ - K₂))`). -/
theorem screened_gradient_lipschitz {N : ℕ} {K₁ K₂ : Matrix (Fin N) (Fin N) ℝ}
    (hK₁ : K₁.IsHermitian) (hK₂ : K₂.IsHermitian) {γ : ℝ} (hγ : 0 < γ) :
    Matrix.trace (screenedGram hK₁ γ * (K₂ - K₁)) ≤ screenedEnv hK₂ γ - screenedEnv hK₁ γ ∧
    γ * frobSq (screenedGram hK₁ γ - screenedGram hK₂ γ) ≤
      Matrix.trace ((K₁ - K₂) * (screenedGram hK₁ γ - screenedGram hK₂ γ)) ∧
    Real.sqrt (frobSq (screenedGram hK₁ γ - screenedGram hK₂ γ)) ≤
      (1 / γ) * Real.sqrt (frobSq (K₁ - K₂)) := by
  have hsup := screened_env_supporting hK₁ hK₂ hγ
  set G₁ := screenedGram hK₁ γ
  set G₂ := screenedGram hK₂ γ
  set H₁ := 1 - G₁
  set H₂ := 1 - G₂
  set D := G₁ - G₂
  obtain ⟨hH₁_herm, hG₁_psd, hH₁_pd, _, _⟩ := screened_global_max hK₁ hγ
  obtain ⟨hH₂_herm, hG₂_psd, hH₂_pd, _, _⟩ := screened_global_max hK₂ hγ
  -- Express K_i = K_{i,+} - K_{i,-} and H_i⁻¹ = (K_{i,+} + γ I) / γ
  have hlam_pos₁ : ∀ m, 0 < max (hK₁.eigenvalues m) 0 + γ :=
    fun m => lt_of_lt_of_le hγ (by linarith [le_max_right (hK₁.eigenvalues m) 0])
  have hlam_pos₂ : ∀ m, 0 < max (hK₂.eigenvalues m) 0 + γ :=
    fun m => lt_of_lt_of_le hγ (by linarith [le_max_right (hK₂.eigenvalues m) 0])
  set K₁pos := spectralMat hK₁ (fun m => max (hK₁.eigenvalues m) 0)
  set K₁neg := spectralMat hK₁ (fun m => max (-hK₁.eigenvalues m) 0)
  set K₂pos := spectralMat hK₂ (fun m => max (hK₂.eigenvalues m) 0)
  set K₂neg := spectralMat hK₂ (fun m => max (-hK₂.eigenvalues m) 0)
  set H₁inv := spectralMat hK₁ (fun m => (max (hK₁.eigenvalues m) 0 + γ) / γ)
  set H₂inv := spectralMat hK₂ (fun m => (max (hK₂.eigenvalues m) 0 + γ) / γ)
  have hsplit : ∀ {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian),
      K = spectralMat hK (fun m => max (hK.eigenvalues m) 0) -
          spectralMat hK (fun m => max (-hK.eigenvalues m) 0) := by
    intro K hK
    have hK_eq := spectral_eq_spectralMat hK
    conv_lhs => rw [hK_eq]
    rw [spectralMat_sub]
    congr 1; ext m
    by_cases hm : 0 ≤ hK.eigenvalues m
    · simp [max_eq_left hm, max_eq_right (by linarith : -hK.eigenvalues m ≤ 0)]
    · push Not at hm
      simp [max_eq_right (le_of_lt hm), max_eq_left (by linarith : 0 ≤ -hK.eigenvalues m)]
  have hKnegG : ∀ {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian),
      spectralMat hK (fun m => max (-hK.eigenvalues m) 0) * screenedGram hK γ = 0 := by
    intro K hK
    unfold screenedGram
    rw [spectralMat_mul]
    have hz : (fun m => max (-hK.eigenvalues m) 0 * screenedScalar γ (hK.eigenvalues m)) =
        fun _ => (0 : ℝ) := by
      ext m; unfold screenedScalar
      by_cases hm : 0 ≤ hK.eigenvalues m
      · simp [max_eq_right (by linarith : -hK.eigenvalues m ≤ 0)]
      · push Not at hm; simp [max_eq_right (le_of_lt hm)]
    rw [hz]; unfold spectralMat; simp [Matrix.diagonal_zero]
  have hinv_id : ∀ {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian),
      spectralMat hK (fun m => (max (hK.eigenvalues m) 0 + γ) / γ) * (1 - screenedGram hK γ) = 1 := by
    intro K hK
    have h1m : 1 - screenedGram hK γ =
        spectralMat hK (fun m => γ / (max (hK.eigenvalues m) 0 + γ)) := by
      unfold screenedGram; rw [← spectralMat_one hK, spectralMat_sub]
      congr 1; ext m; unfold screenedScalar
      have hp : 0 < max (hK.eigenvalues m) 0 + γ :=
        lt_of_lt_of_le hγ (by linarith [le_max_right (hK.eigenvalues m) 0])
      field_simp [hp.ne']; ring
    rw [h1m, spectralMat_mul]
    have h1 : (fun m => (max (hK.eigenvalues m) 0 + γ) / γ *
        (γ / (max (hK.eigenvalues m) 0 + γ))) = fun _ => (1 : ℝ) := by
      ext m
      have hp : 0 < max (hK.eigenvalues m) 0 + γ :=
        lt_of_lt_of_le hγ (by linarith [le_max_right (hK.eigenvalues m) 0])
      field_simp [hγ.ne', hp.ne']
    rw [h1, spectralMat_one]
  have hinv_idR : ∀ {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian),
      (1 - screenedGram hK γ) * spectralMat hK (fun m => (max (hK.eigenvalues m) 0 + γ) / γ) = 1 := by
    intro K hK
    have h1m : 1 - screenedGram hK γ =
        spectralMat hK (fun m => γ / (max (hK.eigenvalues m) 0 + γ)) := by
      unfold screenedGram; rw [← spectralMat_one hK, spectralMat_sub]
      congr 1; ext m; unfold screenedScalar
      have hp : 0 < max (hK.eigenvalues m) 0 + γ :=
        lt_of_lt_of_le hγ (by linarith [le_max_right (hK.eigenvalues m) 0])
      field_simp [hp.ne']; ring
    rw [h1m, spectralMat_mul]
    have h1 : (fun m => γ / (max (hK.eigenvalues m) 0 + γ) *
        ((max (hK.eigenvalues m) 0 + γ) / γ)) = fun _ => (1 : ℝ) := by
      ext m
      have hp : 0 < max (hK.eigenvalues m) 0 + γ :=
        lt_of_lt_of_le hγ (by linarith [le_max_right (hK.eigenvalues m) 0])
      field_simp [hγ.ne', hp.ne']
    rw [h1, spectralMat_one]
  have hKp_eq₁ : K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ) = γ • H₁inv := by
    rw [← spectralMat_one hK₁, spectralMat_smul, spectralMat_add, spectralMat_smul]
    congr 1; ext m; field_simp [hγ.ne']
  have hKp_eq₂ : K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ) = γ • H₂inv := by
    rw [← spectralMat_one hK₂, spectralMat_smul, spectralMat_add, spectralMat_smul]
    congr 1; ext m; field_simp [hγ.ne']
  -- Symmetrized trace identity: Tr((K₁ - K₂)(G₁ - G₂)) = Tr(K₁neg G₂) + Tr(K₂neg G₁) + γ Tr(H₁inv D H₂inv D)
  have hsym : Matrix.trace ((K₁ - K₂) * D) =
      Matrix.trace (K₁neg * G₂) + Matrix.trace (K₂neg * G₁) +
        γ * Matrix.trace (H₁inv * D * H₂inv * D) := by
    have hD_H : D = H₂ - H₁ := by simp [D, H₁, H₂]
    have hterm1 : Matrix.trace ((K₁ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D) =
        Matrix.trace (K₁neg * G₂) + γ * Matrix.trace (H₁inv * H₂ - 1) := by
      have h1 : (K₁ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D =
          (K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₂ - H₁) - K₁neg * G₁ + K₁neg * G₂ := by
        have h1a : K₁pos - K₁neg + γ • (1 : Matrix (Fin N) (Fin N) ℝ) =
            (K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - K₁neg := by abel
        calc
          (K₁ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D
              = (K₁pos - K₁neg + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D := by rw [hsplit hK₁]
          _ = ((K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - K₁neg) * D := by rw [h1a]
          _ = (K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D - K₁neg * D := Matrix.sub_mul _ _ _
          _ = (K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₂ - H₁) - (K₁neg * G₁ - K₁neg * G₂) := by
                have hKD : K₁neg * D = K₁neg * G₁ - K₁neg * G₂ := by
                  change K₁neg * (G₁ - G₂) = _; exact Matrix.mul_sub _ _ _
                rw [hKD, hD_H]
          _ = (K₁pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₂ - H₁) - K₁neg * G₁ + K₁neg * G₂ := by abel
      rw [h1, hKnegG hK₁, sub_zero, hKp_eq₁, Matrix.smul_mul, Matrix.mul_sub,
        hinv_id hK₁, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul]
      ring
    have hterm2 : Matrix.trace ((K₂ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D)) =
        Matrix.trace (K₂neg * G₁) + γ * Matrix.trace (H₂inv * H₁ - 1) := by
      have h1 : (K₂ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D) =
          (K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₁ - H₂) - K₂neg * G₂ + K₂neg * G₁ := by
        have hmD : -D = H₁ - H₂ := by simp [D, H₁, H₂]
        have hG : -D = G₂ - G₁ := by simp [D]
        have h1a : K₂pos - K₂neg + γ • (1 : Matrix (Fin N) (Fin N) ℝ) =
            (K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - K₂neg := by abel
        calc
          (K₂ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D)
              = (K₂pos - K₂neg + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D) := by rw [hsplit hK₂]
          _ = ((K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) - K₂neg) * (-D) := by rw [h1a]
          _ = (K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D) - K₂neg * (-D) := Matrix.sub_mul _ _ _
          _ = (K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₁ - H₂) - (K₂neg * G₂ - K₂neg * G₁) := by
                have hKD : K₂neg * (-D) = K₂neg * G₂ - K₂neg * G₁ := by
                  rw [hG]; exact Matrix.mul_sub _ _ _
                rw [hKD, hmD]
          _ = (K₂pos + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (H₁ - H₂) - K₂neg * G₂ + K₂neg * G₁ := by abel
      rw [h1, hKnegG hK₂, sub_zero, hKp_eq₂, Matrix.smul_mul, Matrix.mul_sub,
        hinv_id hK₂, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul]
      ring
    have hburg : Matrix.trace (H₁inv * H₂ - 1) + Matrix.trace (H₂inv * H₁ - 1) =
        Matrix.trace (H₁inv * D * H₂inv * D) := by
      have hexact : H₁inv * (H₂ - H₁) * H₂inv * (H₂ - H₁) =
          (H₁inv * H₂ - 1) + (H₂inv * H₁ - 1) := by
        have hA : H₁inv * (H₂ - H₁) = H₁inv * H₂ - 1 := by
          rw [Matrix.mul_sub, hinv_id hK₁]
        have hB : H₂inv * (H₂ - H₁) = 1 - H₂inv * H₁ := by
          rw [Matrix.mul_sub, hinv_id hK₂]
        calc
          H₁inv * (H₂ - H₁) * H₂inv * (H₂ - H₁)
              = (H₁inv * (H₂ - H₁)) * (H₂inv * (H₂ - H₁)) := by simp only [Matrix.mul_assoc]
          _ = (H₁inv * H₂ - 1) * (1 - H₂inv * H₁) := by rw [hA, hB]
          _ = H₁inv * H₂ - H₁inv * (H₂ * H₂inv) * H₁ - 1 + H₂inv * H₁ := by
                simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
                  Matrix.mul_assoc]
                abel
          _ = H₁inv * H₂ - H₁inv * H₁ - 1 + H₂inv * H₁ := by rw [hinv_idR hK₂, Matrix.mul_one]
          _ = (H₁inv * H₂ - 1) + (H₂inv * H₁ - 1) := by rw [hinv_id hK₁]; abel
      rw [hD_H, hexact, Matrix.trace_add]
    have hsum_L : Matrix.trace ((K₁ - K₂) * D) =
        Matrix.trace ((K₁ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * D) +
          Matrix.trace ((K₂ + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) * (-D)) := by
      rw [← Matrix.trace_add]
      congr 1
      simp only [Matrix.mul_neg, Matrix.sub_mul, Matrix.add_mul]
      abel
    rw [hsum_L, hterm1, hterm2, ← hburg]
    ring
  -- Lower bound Tr(H₁inv D H₂inv D) ≥ Tr(D²) = frobSq D since H_i⁻¹ ≽ I!
  have hH₁inv_ge1 : (H₁inv - 1).PosSemidef := by
    rw [← spectralMat_one hK₁, spectralMat_sub]
    refine spectralMat_posSemidef hK₁ fun m => ?_
    have hm : 0 ≤ max (hK₁.eigenvalues m) 0 := le_max_right _ 0
    have : 1 ≤ (max (hK₁.eigenvalues m) 0 + γ) / γ := (one_le_div hγ).mpr (by linarith)
    linarith
  have hH₂inv_ge1 : (H₂inv - 1).PosSemidef := by
    rw [← spectralMat_one hK₂, spectralMat_sub]
    refine spectralMat_posSemidef hK₂ fun m => ?_
    have hm : 0 ≤ max (hK₂.eigenvalues m) 0 := le_max_right _ 0
    have : 1 ≤ (max (hK₂.eigenvalues m) 0 + γ) / γ := (one_le_div hγ).mpr (by linarith)
    linarith
  have hH₁inv_psd : H₁inv.PosSemidef :=
    spectralMat_posSemidef hK₁ fun m => div_nonneg (hlam_pos₁ m).le hγ.le
  have hD_herm : D.IsHermitian := hH₁_herm.sub hH₂_herm
  have hDt : Dᵀ = D := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hD_herm
  have hD_conj_psd : ∀ {P : Matrix (Fin N) (Fin N) ℝ}, P.PosSemidef → (D * P * D).PosSemidef := by
    intro P hP
    have hHerm : (D * P * D).IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      have hPt : Pᵀ = P := by
        simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hP.isHermitian
      simp [Matrix.transpose_mul, hDt, hPt, Matrix.mul_assoc]
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg hHerm ?_
    intro x
    have hnn := hP.dotProduct_mulVec_nonneg (D *ᵥ x)
    have heq : star x ⬝ᵥ ((D * P * D) *ᵥ x) = star (D *ᵥ x) ⬝ᵥ (P *ᵥ (D *ᵥ x)) := by
      simp only [star_trivial]
      rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
      have hvec : x ᵥ* D = D *ᵥ x := by
        ext i
        have hDi : ∀ j, D j i = D i j := fun j => congrFun (congrFun hDt i) j
        simp [vecMul, mulVec, dotProduct, hDi, mul_comm]
      rw [hvec]
    linarith
  have hD2_psd : (D * D).PosSemidef := by
    have := hD_conj_psd (Matrix.PosSemidef.one (R := ℝ) (n := Fin N))
    simpa [Matrix.mul_one] using this
  have hstep1 : Matrix.trace (H₁inv * (D * D)) ≤ Matrix.trace (H₁inv * D * H₂inv * D) := by
    have hdiff : Matrix.trace (H₁inv * D * H₂inv * D) - Matrix.trace (H₁inv * (D * D)) =
        Matrix.trace (H₁inv * (D * (H₂inv - 1) * D)) := by
      rw [← Matrix.trace_sub]
      congr 1
      simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_assoc]
    have hnn := trace_mul_nonneg_of_posSemidef hH₁inv_psd (hD_conj_psd hH₂inv_ge1)
    linarith
  have hstep2 : Matrix.trace (D * D) ≤ Matrix.trace (H₁inv * (D * D)) := by
    have hmat : H₁inv * (D * D) - D * D = (H₁inv - 1) * (D * D) := by
      simp [Matrix.sub_mul]
    have hdiff : Matrix.trace (H₁inv * (D * D)) - Matrix.trace (D * D) =
        Matrix.trace ((H₁inv - 1) * (D * D)) := by
      rw [← Matrix.trace_sub, hmat]
    have hnn := trace_mul_nonneg_of_posSemidef hH₁inv_ge1 hD2_psd
    linarith
  have htr_D2 : Matrix.trace (D * D) = frobSq D := (frobInner_eq_trace_mul_of_herm hD_herm D).symm
  have hkn1 : 0 ≤ Matrix.trace (K₁neg * G₂) :=
    trace_mul_nonneg_of_posSemidef (spectralMat_posSemidef hK₁ fun _ => le_max_right _ 0) hG₂_psd
  have hkn2 : 0 ≤ Matrix.trace (K₂neg * G₁) :=
    trace_mul_nonneg_of_posSemidef (spectralMat_posSemidef hK₂ fun _ => le_max_right _ 0) hG₁_psd
  have hcoco : γ * frobSq D ≤ Matrix.trace ((K₁ - K₂) * D) := by
    have : frobSq D ≤ Matrix.trace (H₁inv * D * H₂inv * D) := by linarith
    have := mul_le_mul_of_nonneg_left this hγ.le
    linarith
  have hlip : Real.sqrt (frobSq D) ≤ (1 / γ) * Real.sqrt (frobSq (K₁ - K₂)) := by
    have htr_frob : Matrix.trace ((K₁ - K₂) * D) = frobInner (K₁ - K₂) D :=
      (frobInner_eq_trace_mul_of_herm (hK₁.sub hK₂) D).symm
    have hcs := frobInner_sq_le (K₁ - K₂) D
    have hcs_sqrt : frobInner (K₁ - K₂) D ≤ Real.sqrt (frobSq (K₁ - K₂)) * Real.sqrt (frobSq D) := by
      calc
        frobInner (K₁ - K₂) D ≤ Real.sqrt ((frobInner (K₁ - K₂) D) ^ 2) :=
          le_trans (le_abs_self _) (Real.sqrt_sq_eq_abs _).symm.le
        _ ≤ Real.sqrt (frobSq (K₁ - K₂) * frobSq D) := Real.sqrt_le_sqrt hcs
        _ = Real.sqrt (frobSq (K₁ - K₂)) * Real.sqrt (frobSq D) :=
          Real.sqrt_mul (frobSq_nonneg _) _
    have hmul : γ * (Real.sqrt (frobSq D) * Real.sqrt (frobSq D)) ≤
        Real.sqrt (frobSq (K₁ - K₂)) * Real.sqrt (frobSq D) := by
      rw [Real.mul_self_sqrt (frobSq_nonneg D)]
      linarith [hcoco, htr_frob, hcs_sqrt]
    by_cases hD0 : Real.sqrt (frobSq D) = 0
    · rw [hD0]
      exact mul_nonneg (div_nonneg zero_le_one hγ.le) (Real.sqrt_nonneg _)
    · have hDpos : 0 < Real.sqrt (frobSq D) := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hD0)
      have h1 : γ * Real.sqrt (frobSq D) ≤ Real.sqrt (frobSq (K₁ - K₂)) := by
        nlinarith
      rw [one_div, inv_mul_eq_div]
      exact (le_div_iff₀' hγ).mpr h1
  exact ⟨hsup, hcoco, hlip⟩

/-! ### 4. Inhibitory Coupled-Oscillator Free Energy & Exponential Convergence -/

/-- Inhibitory oscillator free energy `E_q(u) = (1/2) ⟨u, (K + γ I) u⟩ - ⟨k_q, u⟩`. -/
def chargeEnergy {N : ℕ} (K : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ)
    (kq u : Fin N → ℝ) : ℝ :=
  (1 / 2 : ℝ) * (u ⬝ᵥ ((K + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) *ᵥ u)) - kq ⬝ᵥ u

/-- Spectral inverse `(K + γ I)⁻¹` for a PSD Hermitian matrix `K` and `γ > 0`. -/
def screenedInv {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ} (hK : K.IsHermitian) (γ : ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  spectralMat hK (fun m => 1 / (hK.eigenvalues m + γ))

/-- **Theorem 4 — Inhibitory Oscillator Equilibrium & Exponential Decay (`charge_energy_decay`).**
For `K.PosSemidef` and `γ > 0`:
1. `M = K + γ I` is `PosDef` with explicit inverse `M⁻¹ = screenedInv hK γ`.
2. `u* = M⁻¹ k_q` is the unique global minimizer of `E_q`, satisfying
   `E_q(u) - E_q(u*) = (1/2) ⟨u - u*, M (u - u*)⟩ ≥ (γ/2) ‖u - u*‖²`.
3. Along any smooth ODE solution `u̇(t) = -(M u(t) - k_q)`:
   - `d/dt E_q(u(t)) = -‖u̇(t)‖² ≤ 0`, and
   - `‖u(t) - u*‖² ≤ exp(-2 γ t) ‖u(0) - u*‖²` for every `t ≥ 0`. -/
theorem charge_energy_decay {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.PosSemidef) {γ : ℝ} (hγ : 0 < γ) (kq : Fin N → ℝ) :
    let M := K + γ • (1 : Matrix (Fin N) (Fin N) ℝ)
    let Minv := screenedInv hK.isHermitian γ
    let ustar := Minv *ᵥ kq
    M.PosDef ∧
    M * Minv = 1 ∧
    Minv * M = 1 ∧
    (∀ u : Fin N → ℝ,
      chargeEnergy K γ kq u - chargeEnergy K γ kq ustar =
        (1 / 2 : ℝ) * ((u - ustar) ⬝ᵥ (M *ᵥ (u - ustar))) ∧
      (γ / 2) * ((u - ustar) ⬝ᵥ (u - ustar)) ≤
        chargeEnergy K γ kq u - chargeEnergy K γ kq ustar) ∧
    (∀ (u : ℝ → Fin N → ℝ) (t : ℝ),
      (∀ i s, HasDerivAt (fun τ => u τ i) (-(M *ᵥ u s - kq) i) s) →
      HasDerivAt (fun τ => chargeEnergy K γ kq (u τ))
        (-((M *ᵥ u t - kq) ⬝ᵥ (M *ᵥ u t - kq))) t) ∧
    (∀ (u : ℝ → Fin N → ℝ) (t : ℝ), 0 ≤ t →
      (∀ i s, HasDerivAt (fun τ => u τ i) (-(M *ᵥ u s - kq) i) s) →
      ((u t - ustar) ⬝ᵥ (u t - ustar)) ≤
        Real.exp (-2 * γ * t) * ((u 0 - ustar) ⬝ᵥ (u 0 - ustar))) := by
  intro M Minv ustar
  have heig_pos : ∀ m, 0 < hK.isHermitian.eigenvalues m + γ :=
    fun m => lt_of_lt_of_le hγ (by linarith [posSemidef_eigenvalues_nonneg hK m])
  have hM_spec : M = spectralMat hK.isHermitian (fun m => hK.isHermitian.eigenvalues m + γ) := by
    change K + γ • (1 : Matrix (Fin N) (Fin N) ℝ) = _
    conv_lhs => rw [spectral_eq_spectralMat hK.isHermitian, ← spectralMat_one hK.isHermitian]
    rw [spectralMat_smul, spectralMat_add]
    congr 1; ext m; ring
  have hM_pd : M.PosDef := by
    rw [hM_spec]; exact spectralMat_posDef hK.isHermitian heig_pos
  have hM_Minv : M * Minv = 1 := by
    rw [hM_spec]; unfold Minv screenedInv; rw [spectralMat_mul]
    have h1 : (fun m => (hK.isHermitian.eigenvalues m + γ) *
        (1 / (hK.isHermitian.eigenvalues m + γ))) = fun _ => (1 : ℝ) := by
      ext m; field_simp [(heig_pos m).ne']
    rw [h1, spectralMat_one]
  have hMinv_M : Minv * M = 1 := by
    rw [hM_spec]; unfold Minv screenedInv; rw [spectralMat_mul]
    have h1 : (fun m => (1 / (hK.isHermitian.eigenvalues m + γ)) *
        (hK.isHermitian.eigenvalues m + γ)) = fun _ => (1 : ℝ) := by
      ext m; field_simp [(heig_pos m).ne']
    rw [h1, spectralMat_one]
  have hMustar : M *ᵥ ustar = kq := by
    change M *ᵥ (Minv *ᵥ kq) = kq
    rw [Matrix.mulVec_mulVec, hM_Minv, Matrix.one_mulVec]
  have hMt : Mᵀ = M := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hM_pd.isHermitian
  have hsym_dot : ∀ a b : Fin N → ℝ, a ⬝ᵥ (M *ᵥ b) = b ⬝ᵥ (M *ᵥ a) := by
    intro a b
    have h1 : ∀ v : Fin N → ℝ, v ᵥ* M = M *ᵥ v := by
      intro v; ext i
      have hMi : ∀ j, M j i = M i j := fun j => congrFun (congrFun hMt i) j
      simp [vecMul, mulVec, dotProduct, hMi, mul_comm]
    rw [Matrix.dotProduct_mulVec, h1 a, dotProduct_comm]
  have hquad_lb : ∀ d : Fin N → ℝ, γ * (d ⬝ᵥ d) ≤ d ⬝ᵥ (M *ᵥ d) := by
    intro d
    have hKnn : 0 ≤ d ⬝ᵥ (K *ᵥ d) := by
      simpa [star_trivial] using hK.dotProduct_mulVec_nonneg d
    have hexp : d ⬝ᵥ (M *ᵥ d) = d ⬝ᵥ (K *ᵥ d) + γ * (d ⬝ᵥ d) := by
      change d ⬝ᵥ ((K + γ • (1 : Matrix (Fin N) (Fin N) ℝ)) *ᵥ d) = _
      rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_add,
        dotProduct_smul, smul_eq_mul]
    linarith
  have hopt : ∀ u : Fin N → ℝ,
      chargeEnergy K γ kq u - chargeEnergy K γ kq ustar =
        (1 / 2 : ℝ) * ((u - ustar) ⬝ᵥ (M *ᵥ (u - ustar))) ∧
      (γ / 2) * ((u - ustar) ⬝ᵥ (u - ustar)) ≤
        chargeEnergy K γ kq u - chargeEnergy K γ kq ustar := by
    intro u
    have hid : chargeEnergy K γ kq u - chargeEnergy K γ kq ustar =
        (1 / 2 : ℝ) * ((u - ustar) ⬝ᵥ (M *ᵥ (u - ustar))) := by
      unfold chargeEnergy
      have h1 : (u - ustar) ⬝ᵥ (M *ᵥ (u - ustar)) =
          u ⬝ᵥ (M *ᵥ u) - 2 * (ustar ⬝ᵥ (M *ᵥ u)) + ustar ⬝ᵥ (M *ᵥ ustar) := by
        rw [Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub,
          hsym_dot u ustar]
        ring
      have h2 : ustar ⬝ᵥ (M *ᵥ u) = kq ⬝ᵥ u := by
        rw [hsym_dot ustar u, hMustar, dotProduct_comm]
      have h3 : ustar ⬝ᵥ (M *ᵥ ustar) = kq ⬝ᵥ ustar := by
        rw [hMustar, dotProduct_comm]
      change (1 / 2 : ℝ) * (u ⬝ᵥ (M *ᵥ u)) - kq ⬝ᵥ u -
          ((1 / 2 : ℝ) * (ustar ⬝ᵥ (M *ᵥ ustar)) - kq ⬝ᵥ ustar) = _
      rw [h1, h2, h3]
      ring
    refine ⟨hid, ?_⟩
    have := hquad_lb (u - ustar)
    linarith
  have hderivE : ∀ (u : ℝ → Fin N → ℝ) (t : ℝ),
      (∀ i s, HasDerivAt (fun τ => u τ i) (-(M *ᵥ u s - kq) i) s) →
      HasDerivAt (fun τ => chargeEnergy K γ kq (u τ))
        (-((M *ᵥ u t - kq) ⬝ᵥ (M *ᵥ u t - kq))) t := by
    intro u t hdu
    set v := fun i => -(M *ᵥ u t - kq) i
    have hq_deriv : HasDerivAt (fun τ => u τ ⬝ᵥ (M *ᵥ u τ))
        (2 * (v ⬝ᵥ (M *ᵥ u t))) t := by
      have hfn : (fun τ => u τ ⬝ᵥ (M *ᵥ u τ)) =
          fun τ => ∑ i : Fin N, ∑ j : Fin N, M i j * (u τ i * u τ j) := by
        funext τ
        simp only [dotProduct, mulVec, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      rw [hfn]
      have hterm : ∀ i ∈ (Finset.univ : Finset (Fin N)),
          HasDerivAt (fun τ => ∑ j : Fin N, M i j * (u τ i * u τ j))
            (∑ j : Fin N, M i j * (v i * u t j + u t i * v j)) t := by
        intro i _
        exact HasDerivAt.fun_sum fun j _ => ((hdu i t).mul (hdu j t)).const_mul (M i j)
      have hsum := HasDerivAt.fun_sum hterm
      convert hsum using 1
      have h1 : ∑ i : Fin N, ∑ j : Fin N, M i j * (v i * u t j) = v ⬝ᵥ (M *ᵥ u t) := by
        simp only [dotProduct, mulVec, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      have h2 : ∑ i : Fin N, ∑ j : Fin N, M i j * (u t i * v j) = u t ⬝ᵥ (M *ᵥ v) := by
        simp only [dotProduct, mulVec, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      simp_rw [mul_add, Finset.sum_add_distrib]
      rw [h1, h2, hsym_dot (u t) v]
      ring
    have hlin_deriv : HasDerivAt (fun τ => kq ⬝ᵥ u τ) (kq ⬝ᵥ v) t := by
      have hfn : (fun τ => kq ⬝ᵥ u τ) = fun τ => ∑ i : Fin N, kq i * u τ i := rfl
      rw [hfn]
      exact HasDerivAt.fun_sum fun i _ => (hdu i t).const_mul (kq i)
    have hfull := (hq_deriv.const_mul (1 / 2 : ℝ)).sub hlin_deriv
    convert hfull using 1
    have hv_eq : v = -(M *ᵥ u t - kq) := rfl
    rw [hv_eq]
    simp only [dotProduct, Pi.neg_apply, Pi.sub_apply]
    have hcancel : (1 / 2 : ℝ) * (2 * ∑ x : Fin N, -((M *ᵥ u t) x - kq x) * (M *ᵥ u t) x) =
        ∑ x : Fin N, -((M *ᵥ u t) x - kq x) * (M *ᵥ u t) x := by ring
    rw [hcancel, ← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hexp : ∀ (u : ℝ → Fin N → ℝ) (t : ℝ), 0 ≤ t →
      (∀ i s, HasDerivAt (fun τ => u τ i) (-(M *ᵥ u s - kq) i) s) →
      ((u t - ustar) ⬝ᵥ (u t - ustar)) ≤
        Real.exp (-2 * γ * t) * ((u 0 - ustar) ⬝ᵥ (u 0 - ustar)) := by
    intro u t ht hdu
    set V : ℝ → ℝ := fun τ => (u τ - ustar) ⬝ᵥ (u τ - ustar)
    set W : ℝ → ℝ := fun τ => Real.exp (2 * γ * τ) * V τ
    have hV_deriv : ∀ s : ℝ, HasDerivAt V (-2 * ((u s - ustar) ⬝ᵥ (M *ᵥ (u s - ustar)))) s := by
      intro s
      have hfn : V = fun τ => ∑ i : Fin N, (u τ i - ustar i) * (u τ i - ustar i) := rfl
      rw [hfn]
      have hsum := HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin N))) fun i _ =>
        ((hdu i s).sub_const (ustar i)).mul ((hdu i s).sub_const (ustar i))
      convert hsum using 1
      have hMu : ∀ i, (M *ᵥ u s) i - kq i = (M *ᵥ (u s - ustar)) i := by
        intro i
        have : M *ᵥ u s - kq = M *ᵥ (u s - ustar) := by rw [Matrix.mulVec_sub, hMustar]
        exact congrFun this i
      simp only [dotProduct, Pi.sub_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hMu i]
      ring
    have hW_deriv : ∀ s : ℝ, HasDerivAt W
        (Real.exp (2 * γ * s) * (2 * γ * V s - 2 * ((u s - ustar) ⬝ᵥ (M *ᵥ (u s - ustar))))) s := by
      intro s
      have he : HasDerivAt (fun τ => Real.exp (2 * γ * τ)) (Real.exp (2 * γ * s) * (2 * γ)) s := by
        have hlin : HasDerivAt (fun τ => 2 * γ * τ) (2 * γ) s := by
          simpa using (hasDerivAt_id s).const_mul (2 * γ)
        exact hlin.exp
      have hprod := he.mul (hV_deriv s)
      convert hprod using 1
      ring
    have hW_anti : ∀ s : ℝ, deriv W s ≤ 0 := by
      intro s
      rw [(hW_deriv s).deriv]
      have hlb := hquad_lb (u s - ustar)
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (by linarith)
    have hW_le : W t ≤ W 0 :=
      (antitone_of_deriv_nonpos (fun s => (hW_deriv s).differentiableAt) hW_anti) ht
    have hW0 : W 0 = V 0 := by simp [W]
    rw [hW0] at hW_le
    have hmul := mul_le_mul_of_nonneg_left hW_le (Real.exp_pos (-2 * γ * t)).le
    have hexp_cancel : Real.exp (-2 * γ * t) * Real.exp (2 * γ * t) = 1 := by
      rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
    calc
      V t = (Real.exp (-2 * γ * t) * Real.exp (2 * γ * t)) * V t := by rw [hexp_cancel, one_mul]
      _ = Real.exp (-2 * γ * t) * W t := by simp only [W, mul_assoc]
      _ ≤ Real.exp (-2 * γ * t) * V 0 := hmul
  exact ⟨hM_pd, hM_Minv, hMinv_M, hopt, hderivE, hexp⟩

/-! ### 5. Exact Charge vs. Whitened Gram Distinction & Centered-Target Ridge Duality -/

/-- **Theorem 5 — Charge vs. Whitened Grams & Ridge Identity (`charge_ridge_identity`).**
For `K.PosDef` and `γ > 0`:
1. Reference charge matrix `U = K (K + γ I)⁻¹` equals `G*(K)` and has Gram `U Uᵀ = (G*(K))²`.
2. Whitened feature matrix `Z_ref = U_K diag(√(λ / (λ + γ)))` has Gram `Z_ref Z_refᵀ = G*(K)`.
3. Whitened query map `z_q = (diag(1 / √(λ (λ + γ))) U_Kᵀ) k_q` satisfies `Z_ref z_q = (K + γ I)⁻¹ k_q = u_q`.
4. Under centered training targets `y_c = y - ȳ`, `ȳ + ⟨u_q, y_c⟩ = ȳ + ⟨Z_ref z_q, y_c⟩`,
   recovering centered-target kernel ridge identically. -/
theorem charge_ridge_identity {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.PosDef) {γ : ℝ} (hγ : 0 < γ) (kq y : Fin N → ℝ) (ybar : ℝ) :
    let hKh := hK.isHermitian
    let Ueig : Matrix (Fin N) (Fin N) ℝ := (hKh.eigenvectorUnitary : Matrix (Fin N) (Fin N) ℝ)
    let Uref := K * screenedInv hKh γ
    let uq := screenedInv hKh γ *ᵥ kq
    let Zref := Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ)))
    let zq := (Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ))) * Ueigᵀ) *ᵥ kq
    Uref = screenedGram hKh γ ∧
    Uref * Urefᵀ = screenedGram hKh γ * screenedGram hKh γ ∧
    Zref * Zrefᵀ = screenedGram hKh γ ∧
    Zref *ᵥ zq = uq ∧
    ybar + (Zref *ᵥ zq) ⬝ᵥ (fun i => y i - ybar) = ybar + uq ⬝ᵥ (fun i => y i - ybar) := by
  intro hKh Ueig Uref uq Zref zq
  have hlam : ∀ m, 0 < hKh.eigenvalues m := fun m => posDef_eigenvalues_pos hK m
  have hden : ∀ m, 0 < hKh.eigenvalues m + γ := fun m => by linarith [hlam m]
  have hUref_eq : Uref = screenedGram hKh γ := by
    change K * screenedInv hKh γ = screenedGram hKh γ
    unfold screenedInv screenedGram
    have hK_eq := spectral_eq_spectralMat hKh
    conv_lhs => arg 1; rw [hK_eq]
    rw [spectralMat_mul]
    congr 1; ext m; unfold screenedScalar
    rw [max_eq_left (hlam m).le]
    field_simp [(hden m).ne']
  have hG_herm := (screenedGram_feasible_and_value hKh hγ).1
  have hGt : (screenedGram hKh γ)ᵀ = screenedGram hKh γ := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hG_herm
  have hUgram : Uref * Urefᵀ = screenedGram hKh γ * screenedGram hKh γ := by
    rw [hUref_eq, hGt]
  have hZgram : Zref * Zrefᵀ = screenedGram hKh γ := by
    change (Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ)))) *
        (Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))))ᵀ = _
    rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
    have hdiag_sq : Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
        Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) =
        Matrix.diagonal (fun m => screenedScalar γ (hKh.eigenvalues m)) := by
      rw [Matrix.diagonal_mul_diagonal]
      congr 1; ext m; unfold screenedScalar
      rw [max_eq_left (hlam m).le]
      exact Real.mul_self_sqrt (div_nonneg (hlam m).le (hden m).le)
    calc
      Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
          (Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) * Ueigᵀ)
          = Ueig * (Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
              Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ)))) * Ueigᵀ := by
              simp only [Matrix.mul_assoc]
      _ = Ueig * Matrix.diagonal (fun m => screenedScalar γ (hKh.eigenvalues m)) * Ueigᵀ := by rw [hdiag_sq]
      _ = screenedGram hKh γ := rfl
  have hZ_zq : Zref *ᵥ zq = uq := by
    change Zref *ᵥ ((Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ))) * Ueigᵀ) *ᵥ kq) =
      screenedInv hKh γ *ᵥ kq
    rw [Matrix.mulVec_mulVec]
    congr 1
    change (Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ)))) *
        (Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ))) * Ueigᵀ) =
        spectralMat hKh (fun m => 1 / (hKh.eigenvalues m + γ))
    unfold spectralMat
    have hdiag_prod : Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
        Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ))) =
        Matrix.diagonal (fun m => 1 / (hKh.eigenvalues m + γ)) := by
      rw [Matrix.diagonal_mul_diagonal]
      congr 1; ext m
      have hl := hlam m
      have hd := hden m
      rw [Real.sqrt_div hl.le, Real.sqrt_mul hl.le]
      have hsl : Real.sqrt (hKh.eigenvalues m) ≠ 0 := (Real.sqrt_pos.mpr hl).ne'
      have hsd : Real.sqrt (hKh.eigenvalues m + γ) ≠ 0 := (Real.sqrt_pos.mpr hd).ne'
      have hsq : Real.sqrt (hKh.eigenvalues m + γ) ^ 2 = hKh.eigenvalues m + γ :=
        Real.sq_sqrt hd.le
      field_simp [hsl, hsd]
      rw [hsq]
    calc
      Ueig * Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
          (Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ))) * Ueigᵀ)
          = Ueig * (Matrix.diagonal (fun m => Real.sqrt (hKh.eigenvalues m / (hKh.eigenvalues m + γ))) *
              Matrix.diagonal (fun m => 1 / Real.sqrt (hKh.eigenvalues m * (hKh.eigenvalues m + γ)))) * Ueigᵀ := by
              simp only [Matrix.mul_assoc]
      _ = Ueig * Matrix.diagonal (fun m => 1 / (hKh.eigenvalues m + γ)) * Ueigᵀ := by rw [hdiag_prod]
  refine ⟨hUref_eq, hUgram, hZgram, hZ_zq, ?_⟩
  rw [hZ_zq]

/-! ### 6. Strict Off-Diagonal Half-Bound (`screened_entry_half_bound`) -/

/-- **Theorem 6 — Strict Off-Diagonal Half-Bound (`screened_entry_half_bound`).**
For EVERY matrix `G` satisfying `G.PosSemidef` and `(1 - G).PosDef`, every off-diagonal
entry obeys `|G i j| < 1/2` (`i ≠ j`). Consequently `|G*(K)_{ij}| < 1/2` for every Hermitian
`K` and `γ > 0`. -/
theorem screened_entry_half_bound {N : ℕ} {G : Matrix (Fin N) (Fin N) ℝ}
    (hG : G.PosSemidef) (h1G : (1 - G).PosDef) {i j : Fin N} (hij : i ≠ j) :
    |G i j| < 1 / 2 := by
  have hGt : Gᵀ = G := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hG.isHermitian
  have hGsym : G j i = G i j := congrFun (congrFun hGt i) j
  -- Evaluate quadratic forms at e_i + e_j and e_i - e_j
  set vp : Fin N → ℝ := fun k => (if k = i then (1 : ℝ) else 0) + (if k = j then (1 : ℝ) else 0)
  set vm : Fin N → ℝ := fun k => (if k = i then (1 : ℝ) else 0) - (if k = j then (1 : ℝ) else 0)
  have hvp_ne : vp ≠ 0 := by
    intro h0
    have := congrFun h0 i
    simp [vp, hij] at this
  have hvm_ne : vm ≠ 0 := by
    intro h0
    have := congrFun h0 i
    simp [vm, hij] at this
  have hquad_p : ∀ A : Matrix (Fin N) (Fin N) ℝ, A j i = A i j →
      star vp ⬝ᵥ (A *ᵥ vp) = A i i + A j j + 2 * A i j := by
    intro A hAsym
    simp only [star_trivial, dotProduct, mulVec, vp]
    have hinner : ∀ k : Fin N, ∑ l : Fin N, A k l * ((if l = i then (1 : ℝ) else 0) +
        (if l = j then (1 : ℝ) else 0)) = A k i + A k j := by
      intro k
      simp [mul_add, Finset.sum_add_distrib]
    simp only [hinner, add_mul, Finset.sum_add_distrib, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    linarith
  have hquad_m : ∀ A : Matrix (Fin N) (Fin N) ℝ, A j i = A i j →
      star vm ⬝ᵥ (A *ᵥ vm) = A i i + A j j - 2 * A i j := by
    intro A hAsym
    simp only [star_trivial, dotProduct, mulVec, vm]
    have hinner : ∀ k : Fin N, ∑ l : Fin N, A k l * ((if l = i then (1 : ℝ) else 0) -
        (if l = j then (1 : ℝ) else 0)) = A k i - A k j := by
      intro k
      simp [mul_sub, Finset.sum_sub_distrib]
    simp only [hinner, sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    linarith
  have h1G_sym : (1 - G) j i = (1 - G) i j := by
    simp [Matrix.sub_apply, Matrix.one_apply_ne hij, Matrix.one_apply_ne hij.symm, hGsym]
  have h1G_ii : (1 - G) i i = 1 - G i i := by simp
  have h1G_jj : (1 - G) j j = 1 - G j j := by simp
  have h1G_ij : (1 - G) i j = -G i j := by simp [Matrix.one_apply_ne hij]
  have hGp : 0 ≤ G i i + G j j + 2 * G i j := by
    have := hG.dotProduct_mulVec_nonneg vp; rw [hquad_p G hGsym] at this; exact this
  have hGm : 0 ≤ G i i + G j j - 2 * G i j := by
    have := hG.dotProduct_mulVec_nonneg vm; rw [hquad_m G hGsym] at this; exact this
  have hHp : 0 < (1 - G i i) + (1 - G j j) - 2 * G i j := by
    have := h1G.dotProduct_mulVec_pos hvp_ne
    rw [hquad_p (1 - G) h1G_sym, h1G_ii, h1G_jj, h1G_ij] at this
    linarith
  have hHm : 0 < (1 - G i i) + (1 - G j j) + 2 * G i j := by
    have := h1G.dotProduct_mulVec_pos hvm_ne
    rw [hquad_m (1 - G) h1G_sym, h1G_ii, h1G_jj, h1G_ij] at this
    linarith
  rw [abs_lt]
  constructor <;> linarith

/-- Specialization of `screened_entry_half_bound` to `G*(K)`. -/
theorem screenedGram_entry_half_bound {N : ℕ} {K : Matrix (Fin N) (Fin N) ℝ}
    (hK : K.IsHermitian) {γ : ℝ} (hγ : 0 < γ) {i j : Fin N} (hij : i ≠ j) :
    |screenedGram hK γ i j| < 1 / 2 := by
  obtain ⟨_, hPSD, hPD, _⟩ := screenedGram_feasible_and_value hK hγ
  exact screened_entry_half_bound hPSD hPD hij

/-! ### 7. Living Pauli-CLR Strict Positivity (`screened_clr_positive`) -/

/-- **Theorem 7 — Continuous & Finite-Step Positivity under Pauli-Screened CLR (`screened_clr_positive`).**
1. Using `|c(t)| ≤ 1/2` (guaranteed strictly by `screenedGram_entry_half_bound`) and
   `SettledLattice.R0_lt_half`, any differentiable trajectory solving
   `x'(t) = η (R₀(x(t)) c(t) - 2 x(t) / r)` from strictly positive initial condition `0 < x(0)`
   stays strictly positive for all `t ≥ 0` and obeys the sharpened exponential floor
   `x(t) ≥ x(0) exp(-η (1/4 + 2/r) t) > 0` (proved via first-zero exclusion + Grönwall).
2. For any explicit step `x' = x + h η (R₀(x_mid) c_mid - 2 x_mid / r)` with `0 < x`,
   `0 < x_mid`, `|c_mid| ≤ 1/2`, if `h η (1/4 + 2/r) x_mid < x` then `0 < x'`. -/
theorem screened_clr_positive {η r : ℝ} (hη : 0 ≤ η) (_hr : 0 < r) :
    (∀ (x c : ℝ → ℝ) (t : ℝ), 0 ≤ t →
      0 < x 0 →
      (∀ s, 0 ≤ s → |c s| ≤ 1 / 2) →
      (∀ s, 0 ≤ s → HasDerivAt x (η * (Foundation.Bessel.R0 (x s) * c s - 2 * x s / r)) s) →
      x 0 * Real.exp (-(η * (1 / 4 + 2 / r)) * t) ≤ x t ∧ 0 < x t) ∧
    (∀ (x x_mid c_mid h : ℝ), 0 < x → 0 < x_mid → 0 ≤ h → |c_mid| ≤ 1 / 2 →
      h * η * (1 / 4 + 2 / r) * x_mid < x →
      0 < x + h * η * (Foundation.Bessel.R0 x_mid * c_mid - 2 * x_mid / r)) := by
  constructor
  · intro x c t ht hx0 hc hdx
    set α := η * (1 / 4 + 2 / r)
    set w : ℝ → ℝ := fun s => Real.exp (α * s) * x s
    have hw_deriv : ∀ s, 0 ≤ s → HasDerivAt w
        (Real.exp (α * s) * (α * x s + η * (Foundation.Bessel.R0 (x s) * c s - 2 * x s / r))) s := by
      intro s hs
      have he : HasDerivAt (fun τ => Real.exp (α * τ)) (Real.exp (α * s) * α) s := by
        have hlin : HasDerivAt (fun τ => α * τ) α s := by simpa using (hasDerivAt_id s).const_mul α
        exact hlin.exp
      convert he.mul (hdx s hs) using 1
      ring
    have hw_deriv_nonneg : ∀ s, 0 ≤ s → 0 < x s → 0 ≤ deriv w s := by
      intro s hs hxs
      rw [(hw_deriv s hs).deriv]
      have hR0_pos : 0 < Foundation.Bessel.R0 (x s) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x s) hxs
      have hR0_lt : Foundation.Bessel.R0 (x s) < x s / 2 := R0_lt_half hxs
      have hc_lo : -(1 / 2 : ℝ) ≤ c s := (abs_le.mp (hc s hs)).1
      have hprod : -(x s / 4) ≤ Foundation.Bessel.R0 (x s) * c s := by
        have h1 : -(1 / 2 : ℝ) * Foundation.Bessel.R0 (x s) ≤ Foundation.Bessel.R0 (x s) * c s := by
          nlinarith
        linarith
      have hbr : 0 ≤ α * x s + η * (Foundation.Bessel.R0 (x s) * c s - 2 * x s / r) := by
        have : α * x s + η * (Foundation.Bessel.R0 (x s) * c s - 2 * x s / r) =
            η * (Foundation.Bessel.R0 (x s) * c s + x s / 4) := by
          simp only [α]; ring
        rw [this]
        exact mul_nonneg hη (by linarith)
      exact mul_nonneg (Real.exp_pos _).le hbr
    have hx_cont : ContinuousOn x (Set.Icc 0 t) := fun s hs =>
      (hdx s hs.1).continuousAt.continuousWithinAt
    have hw_cont : ∀ b, 0 ≤ b → ContinuousOn w (Set.Icc 0 b) := fun b _ s hs =>
      (hw_deriv s hs.1).continuousAt.continuousWithinAt
    -- First-zero exclusion: x(u) > 0 for every u ∈ [0, t].
    have hpos_on : ∀ u ∈ Set.Icc (0 : ℝ) t, 0 < x u := by
      by_contra hnot
      push Not at hnot
      obtain ⟨u, hu_mem, hu_le⟩ := hnot
      set S : Set ℝ := {s ∈ Set.Icc (0 : ℝ) t | x s ≤ 0}
      have hS_ne : S.Nonempty := ⟨u, hu_mem, hu_le⟩
      have hS_closed : IsClosed S := by
        have hpre : IsClosed (Set.Icc (0 : ℝ) t ∩ x ⁻¹' Set.Iic (0 : ℝ)) :=
          hx_cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic
        exact hpre
      have hS_compact : IsCompact S := isCompact_Icc.of_isClosed_subset hS_closed (fun _ h => h.1)
      obtain ⟨t0, ht0_mem, ht0_min⟩ := hS_compact.exists_isMinOn hS_ne continuousOn_id
      have ht0_ge0 : 0 ≤ t0 := ht0_mem.1.1
      have ht0_le_t : t0 ≤ t := ht0_mem.1.2
      have hxt0_le : x t0 ≤ 0 := ht0_mem.2
      have hpos_before : ∀ s ∈ Set.Ioo (0 : ℝ) t0, 0 < x s := by
        intro s hs
        by_contra hle
        push Not at hle
        have hs_S : s ∈ S := ⟨⟨hs.1.le, hs.2.le.trans ht0_le_t⟩, hle⟩
        exact not_le_of_gt hs.2 (ht0_min hs_S)
      have hw_mono0 : MonotoneOn w (Set.Icc 0 t0) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t0) (hw_cont t0 ht0_ge0)
        · intro s hs
          rw [interior_Icc] at hs
          exact (hw_deriv s hs.1.le).differentiableAt.differentiableWithinAt
        · intro s hs
          rw [interior_Icc] at hs
          exact hw_deriv_nonneg s hs.1.le (hpos_before s hs)
      have hw_ge0 : w 0 ≤ w t0 :=
        hw_mono0 (Set.left_mem_Icc.mpr ht0_ge0) (Set.right_mem_Icc.mpr ht0_ge0) ht0_ge0
      have hw0_eq : w 0 = x 0 := by simp [w]
      have hwt0_le : w t0 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le hxt0_le
      linarith
    have hw_mono : MonotoneOn w (Set.Icc 0 t) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t) (hw_cont t ht)
      · intro s hs
        rw [interior_Icc] at hs
        exact (hw_deriv s hs.1.le).differentiableAt.differentiableWithinAt
      · intro s hs
        rw [interior_Icc] at hs
        exact hw_deriv_nonneg s hs.1.le (hpos_on s ⟨hs.1.le, hs.2.le⟩)
    have hw_ge : w 0 ≤ w t :=
      hw_mono (Set.left_mem_Icc.mpr ht) (Set.right_mem_Icc.mpr ht) ht
    have hw0 : w 0 = x 0 := by simp [w]
    rw [hw0] at hw_ge
    have hmul := mul_le_mul_of_nonneg_left hw_ge (Real.exp_pos (-α * t)).le
    have hcan : Real.exp (-α * t) * Real.exp (α * t) = 1 := by
      rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
    have hbound : x 0 * Real.exp (-α * t) ≤ x t := by
      calc
        x 0 * Real.exp (-α * t) = Real.exp (-α * t) * x 0 := mul_comm _ _
        _ ≤ Real.exp (-α * t) * (Real.exp (α * t) * x t) := hmul
        _ = (Real.exp (-α * t) * Real.exp (α * t)) * x t := by ring
        _ = x t := by rw [hcan, one_mul]
    exact ⟨hbound, hpos_on t (Set.right_mem_Icc.mpr ht)⟩
  · intro x x_mid c_mid h hx hxmid hh hc hstep
    have hR0_pos : 0 < Foundation.Bessel.R0 x_mid :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos x_mid hxmid
    have hR0_lt : Foundation.Bessel.R0 x_mid < x_mid / 2 := R0_lt_half hxmid
    have hc_lo : -(1 / 2 : ℝ) ≤ c_mid := (abs_le.mp hc).1
    have hprod : -(x_mid / 4) ≤ Foundation.Bessel.R0 x_mid * c_mid := by nlinarith
    have hdrift : -((1 / 4 + 2 / r) * x_mid) ≤ Foundation.Bessel.R0 x_mid * c_mid - 2 * x_mid / r := by
      have : -((1 / 4 + 2 / r) * x_mid) = -(x_mid / 4) - 2 * x_mid / r := by ring
      linarith
    have hmul : -(h * η * (1 / 4 + 2 / r) * x_mid) ≤
        h * η * (Foundation.Bessel.R0 x_mid * c_mid - 2 * x_mid / r) := by
      have h1 := mul_le_mul_of_nonneg_left hdrift (mul_nonneg hh hη)
      linarith
    linarith

/-! ### 8. Living Pauli-CLR Reduced Free-Capital Ascent & Zero-Quadrature Step Certificate -/

/-- Symmetric dense coupling matrix `K(x)` with fixed diagonal `1` and unordered edges
`e : Fin m` linking `ei e ≠ ej e` with positive envelopes `env e ≥ 0`. -/
def edgeCoupling {N m : ℕ} (ei ej : Fin m → Fin N) (env x : Fin m → ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  (1 : Matrix (Fin N) (Fin N) ℝ) +
    Matrix.of fun i j =>
      ∑ e : Fin m, env e * x e *
        ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
         (if i = ej e ∧ j = ei e then (1 : ℝ) else 0))

private lemma edgeCoupling_isHermitian {N m : ℕ} (ei ej : Fin m → Fin N) (env x : Fin m → ℝ) :
    (edgeCoupling ei ej env x).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  ext i j
  simp only [edgeCoupling, Matrix.transpose_apply, Matrix.add_apply, Matrix.one_apply,
    Matrix.of_apply, eq_comm]
  congr 1
  refine Finset.sum_congr rfl fun e _ => ?_
  have h1 : (j = ei e ∧ i = ej e) ↔ (i = ej e ∧ j = ei e) := and_comm
  have h2 : (j = ej e ∧ i = ei e) ↔ (i = ei e ∧ j = ej e) := and_comm
  simp [h1, h2, add_comm]

private lemma trace_herm_mul_edgeCoupling_diff {N m : ℕ}
    (ei ej : Fin m → Fin N) (env x y : Fin m → ℝ)
    {G : Matrix (Fin N) (Fin N) ℝ} (hG : G.IsHermitian) :
    Matrix.trace (G * (edgeCoupling ei ej env y - edgeCoupling ei ej env x)) =
      2 * ∑ e : Fin m, env e * (y e - x e) * G (ei e) (ej e) := by
  have hGt : Gᵀ = G := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hG
  have hGsym : ∀ a b : Fin N, G b a = G a b := fun a b => congrFun (congrFun hGt a) b
  have hdiff : ∀ i j : Fin N,
      (edgeCoupling ei ej env y - edgeCoupling ei ej env x) i j =
        ∑ e : Fin m, env e * (y e - x e) *
          ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
           (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)) := by
    intro i j
    simp only [edgeCoupling, Matrix.sub_apply, Matrix.add_apply, Matrix.of_apply]
    ring_nf
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => by ring
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, hdiff, Finset.mul_sum]
  rw [Finset.sum_comm]
  conv_lhs =>
    arg 2; ext j
    rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  have he : ∑ i : Fin N, ∑ j : Fin N,
      G i j * (env e * (y e - x e) *
        ((if j = ei e ∧ i = ej e then (1 : ℝ) else 0) +
         (if j = ej e ∧ i = ei e then (1 : ℝ) else 0))) =
      env e * (y e - x e) * (G (ej e) (ei e) + G (ei e) (ej e)) := by
    have hsplit : ∀ i j : Fin N,
        G i j * (env e * (y e - x e) *
          ((if j = ei e ∧ i = ej e then (1 : ℝ) else 0) +
           (if j = ej e ∧ i = ei e then (1 : ℝ) else 0))) =
        (env e * (y e - x e)) *
          ((if i = ej e ∧ j = ei e then G i j else 0) +
           (if i = ei e ∧ j = ej e then G i j else 0)) := by
      intro i j
      have hc1 : (j = ei e ∧ i = ej e) ↔ (i = ej e ∧ j = ei e) := and_comm
      have hc2 : (j = ej e ∧ i = ei e) ↔ (i = ei e ∧ j = ej e) := and_comm
      simp only [hc1, hc2]
      split_ifs <;> ring
    simp_rw [hsplit, ← Finset.mul_sum, Finset.sum_add_distrib]
    congr 1
    have s1 : ∑ i : Fin N, ∑ j : Fin N, (if i = ej e ∧ j = ei e then G i j else 0) =
        G (ej e) (ei e) := by
      rw [Finset.sum_eq_single (ej e)]
      · rw [Finset.sum_eq_single (ei e)]
        · simp
        · intro j _ hj; simp [hj]
        · intro h; exact (h (Finset.mem_univ _)).elim
      · intro i _ hi
        refine Finset.sum_eq_zero fun j _ => ?_; simp [hi]
      · intro h; exact (h (Finset.mem_univ _)).elim
    have s2 : ∑ i : Fin N, ∑ j : Fin N, (if i = ei e ∧ j = ej e then G i j else 0) =
        G (ei e) (ej e) := by
      rw [Finset.sum_eq_single (ei e)]
      · rw [Finset.sum_eq_single (ej e)]
        · simp
        · intro j _ hj; simp [hj]
        · intro h; exact (h (Finset.mem_univ _)).elim
      · intro i _ hi
        refine Finset.sum_eq_zero fun j _ => ?_; simp [hi]
      · intro h; exact (h (Finset.mem_univ _)).elim
    rw [s1, s2]
  rw [Finset.sum_comm]
  rw [he, hGsym (ei e) (ej e)]
  ring

/-- Reduced Pauli-screened free coherence capital
`F*_PS(x) = (1/2) Φ*_γ(K(x)) - ∑_e a_e M_r(x_e)`. -/
def pauliFreeCapital {N m : ℕ} (ei ej : Fin m → Fin N) (env : Fin m → ℝ)
    (γ r : ℝ) (x : Fin m → ℝ) : ℝ :=
  (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env x) γ -
    ∑ e : Fin m, env e * clrCost r (x e)

/-- Exact zero-quadrature convexity step lower bound:
`D_lower(x, x') = ∑_e a_e (G*_{ij}(K(x)) - M_r'(x'_e)) (x'_e - x_e)`. -/
def pauliStepLowerBound {N m : ℕ} (ei ej : Fin m → Fin N) (env : Fin m → ℝ)
    (γ r : ℝ) (x x' : Fin m → ℝ) : ℝ :=
  ∑ e : Fin m, env e *
    (screenedGram (edgeCoupling_isHermitian ei ej env x) γ (ei e) (ej e) -
      clrCostSlope r (x' e)) * (x' e - x e)

private lemma clrCost_convex_step {r a b : ℝ} (hr : 0 < r) (ha : 0 < a) (hb : 0 < b) :
    clrCost r b - clrCost r a ≤ clrCostSlope r b * (b - a) := by
  by_cases hab : a = b
  · subst hab; simp
  · have hslope_mono : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) :=
      clrCostSlope_strictMonoOn hr
    rcases lt_or_gt_of_ne hab with hlt | hgt
    · have hcont : ContinuousOn (clrCost r) (Set.Icc a b) := fun z hz =>
        (clrCost_hasDerivAt r z (lt_of_lt_of_le ha hz.1)).continuousAt.continuousWithinAt
      have hdiff : ∀ z ∈ Set.Ioo a b, HasDerivAt (clrCost r) (clrCostSlope r z) z :=
        fun z hz => clrCost_hasDerivAt r z (lt_trans ha hz.1)
      obtain ⟨c, hc, hmv⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hlt hcont hdiff
      have hsc : clrCostSlope r c ≤ clrCostSlope r b :=
        (hslope_mono (lt_trans ha hc.1) hb hc.2).le
      have hpos : 0 < b - a := sub_pos.mpr hlt
      have heq : clrCost r b - clrCost r a = clrCostSlope r c * (b - a) := by
        have := (eq_div_iff hpos.ne').mp hmv
        linarith
      rw [heq]
      exact mul_le_mul_of_nonneg_right hsc hpos.le
    · have hcont : ContinuousOn (clrCost r) (Set.Icc b a) := fun z hz =>
        (clrCost_hasDerivAt r z (lt_of_lt_of_le hb hz.1)).continuousAt.continuousWithinAt
      have hdiff : ∀ z ∈ Set.Ioo b a, HasDerivAt (clrCost r) (clrCostSlope r z) z :=
        fun z hz => clrCost_hasDerivAt r z (lt_trans hb hz.1)
      obtain ⟨c, hc, hmv⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hgt hcont hdiff
      have hsc : clrCostSlope r b ≤ clrCostSlope r c :=
        (hslope_mono hb (lt_trans hb hc.1) hc.1).le
      have hpos : 0 < a - b := sub_pos.mpr hgt
      have heq : clrCost r a - clrCost r b = clrCostSlope r c * (a - b) := by
        have := (eq_div_iff hpos.ne').mp hmv
        linarith
      have hmul : clrCostSlope r b * (a - b) ≤ clrCostSlope r c * (a - b) :=
        mul_le_mul_of_nonneg_right hsc hpos.le
      linarith

/-- **Theorem 8 — Living Pauli-CLR Free-Capital Ascent & Step Certificate (`screened_clr_ascent`).**
For `γ > 0`, `r > 0`, `η ≥ 0`, nonnegative envelopes `env e ≥ 0`:
1. **Zero-quadrature convexity step certificate:** For EVERY pair of positive states `x, x' > 0`,
   `F*_PS(x') - F*_PS(x) ≥ ∑_e a_e (G*_{ij}(K(x)) - M_r'(x'_e)) (x'_e - x_e)`.
2. **Exact continuous-time ascent law:** Along any smooth positive trajectory solving
   `x'_e(t) = η (R₀(x_e(t)) G*_{ij}(K(x(t))) - 2 x_e(t) / r)`,
   `d/dt F*_PS(x(t)) = ∑_e a_e η R₀(x_e(t)) (G*_{ij}(K(x(t))) - M_r'(x_e(t)))² ≥ 0`. -/
theorem screened_clr_ascent {N m : ℕ} (ei ej : Fin m → Fin N) (env : Fin m → ℝ)
    (henv : ∀ e, 0 ≤ env e) {γ r η : ℝ} (hγ : 0 < γ) (hr : 0 < r) (hη : 0 ≤ η) :
    (∀ x x' : Fin m → ℝ, (∀ e, 0 < x e) → (∀ e, 0 < x' e) →
      pauliStepLowerBound ei ej env γ r x x' ≤
        pauliFreeCapital ei ej env γ r x' - pauliFreeCapital ei ej env γ r x) ∧
    (∀ (x : ℝ → Fin m → ℝ) (t : ℝ),
      (∀ e, 0 < x t e) →
      (∀ e, HasDerivAt (fun τ => x τ e)
        (η * (Foundation.Bessel.R0 (x t e) *
          screenedGram (edgeCoupling_isHermitian ei ej env (x t)) γ (ei e) (ej e) -
          2 * x t e / r)) t) →
      HasDerivAt (fun τ => pauliFreeCapital ei ej env γ r (x τ))
        (∑ e : Fin m, env e * η * Foundation.Bessel.R0 (x t e) *
          (screenedGram (edgeCoupling_isHermitian ei ej env (x t)) γ (ei e) (ej e) -
            clrCostSlope r (x t e)) ^ 2) t ∧
      0 ≤ ∑ e : Fin m, env e * η * Foundation.Bessel.R0 (x t e) *
        (screenedGram (edgeCoupling_isHermitian ei ej env (x t)) γ (ei e) (ej e) -
          clrCostSlope r (x t e)) ^ 2) := by
  constructor
  · intro x x' hx hx'
    unfold pauliStepLowerBound pauliFreeCapital
    have hKsup := screened_env_supporting
      (edgeCoupling_isHermitian ei ej env x) (edgeCoupling_isHermitian ei ej env x') hγ
    have hG_herm := (screenedGram_feasible_and_value (edgeCoupling_isHermitian ei ej env x) hγ).1
    rw [trace_herm_mul_edgeCoupling_diff ei ej env x x' hG_herm] at hKsup
    have hM_ub : ∑ e : Fin m, env e * clrCost r (x' e) - ∑ e : Fin m, env e * clrCost r (x e) ≤
        ∑ e : Fin m, env e * clrCostSlope r (x' e) * (x' e - x e) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum fun e _ => ?_
      have hc := clrCost_convex_step hr (hx e) (hx' e)
      have hmul := mul_le_mul_of_nonneg_left hc (henv e)
      linarith
    have hsplit : ∑ e : Fin m, env e *
        (screenedGram (edgeCoupling_isHermitian ei ej env x) γ (ei e) (ej e) -
          clrCostSlope r (x' e)) * (x' e - x e) =
        (∑ e : Fin m, env e * (x' e - x e) *
          screenedGram (edgeCoupling_isHermitian ei ej env x) γ (ei e) (ej e)) -
        (∑ e : Fin m, env e * clrCostSlope r (x' e) * (x' e - x e)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => by ring
    rw [hsplit]
    linarith
  · intro x t hxt hdx
    set G_t := screenedGram (edgeCoupling_isHermitian ei ej env (x t)) γ
    set dx : Fin m → ℝ := fun e =>
      η * (Foundation.Bessel.R0 (x t e) * G_t (ei e) (ej e) - 2 * x t e / r)
    -- Step 1: Prove HasDerivAt (τ ↦ (1/2) Φ*_γ(K(x τ))) (∑_e env e * dx e * G_t (ei e) (ej e)) t
    -- directly from the supporting inequality + (1/γ)-Lipschitz Frobenius sandwich!
    have hPhi_deriv : HasDerivAt
        (fun τ => (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env (x τ)) γ)
        (∑ e : Fin m, env e * dx e * G_t (ei e) (ej e)) t := by
      rw [hasDerivAt_iff_tendsto_slope]
      set L := ∑ e : Fin m, env e * dx e * G_t (ei e) (ej e)
      -- Define linear approximation slope and sandwich difference by O(|τ - t|)
      set linSlope : ℝ → ℝ := fun τ =>
        (τ - t)⁻¹ * ∑ e : Fin m, env e * (x τ e - x t e) * G_t (ei e) (ej e)
      have hlin_tend : Filter.Tendsto linSlope (nhdsWithin t {t}ᶜ) (nhds L) := by
        have hsum_fn : linSlope = fun τ =>
            ∑ e : Fin m, env e * G_t (ei e) (ej e) * slope (fun s => x s e) t τ := by
          funext τ
          simp only [linSlope, slope, vsub_eq_sub, smul_eq_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun e _ => by ring
        rw [hsum_fn]
        have hL_eq : L = ∑ e : Fin m, env e * G_t (ei e) (ej e) * dx e :=
          Finset.sum_congr rfl fun e _ => by ring
        rw [hL_eq]
        exact tendsto_finsetSum _ fun e _ =>
          ((hasDerivAt_iff_tendsto_slope.mp (hdx e)).const_mul (env e * G_t (ei e) (ej e)))
      -- Bound |actual_slope - linSlope| ≤ (1/(2γ)) * (‖ΔK‖_F² / |τ - t|) → 0
      set errBound : ℝ → ℝ := fun τ =>
        (1 / (2 * γ)) * (|τ - t| *
          frobSq ((τ - t)⁻¹ • (edgeCoupling ei ej env (x τ) - edgeCoupling ei ej env (x t))))
      have herr_tend : Filter.Tendsto errBound (nhdsWithin t {t}ᶜ) (nhds 0) := by
        have hmat_tend : ∀ i j : Fin N,
            Filter.Tendsto
              (fun τ => ((τ - t)⁻¹ •
                (edgeCoupling ei ej env (x τ) - edgeCoupling ei ej env (x t))) i j)
              (nhdsWithin t {t}ᶜ)
              (nhds (∑ e : Fin m, env e * dx e *
                ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
                 (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)))) := by
          intro i j
          have hfn : (fun τ => ((τ - t)⁻¹ •
              (edgeCoupling ei ej env (x τ) - edgeCoupling ei ej env (x t))) i j) =
              fun τ => ∑ e : Fin m, env e *
                ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
                 (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)) *
                slope (fun s => x s e) t τ := by
            funext τ
            simp only [edgeCoupling, Matrix.smul_apply, Matrix.sub_apply, Matrix.add_apply,
              Matrix.of_apply, smul_eq_mul, slope, vsub_eq_sub]
            rw [show (1 : Matrix (Fin N) (Fin N) ℝ) i j + _ -
                ((1 : Matrix (Fin N) (Fin N) ℝ) i j + _) =
                ∑ e : Fin m, env e * (x τ e - x t e) *
                  ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
                   (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)) by
                  ring_nf; rw [← Finset.sum_sub_distrib]
                  refine Finset.sum_congr rfl fun e _ => by ring]
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun e _ => by ring
          rw [hfn]
          have hlim : ∑ e : Fin m, env e * dx e *
              ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
               (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)) =
              ∑ e : Fin m, env e *
                ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
                 (if i = ej e ∧ j = ei e then (1 : ℝ) else 0)) * dx e :=
            Finset.sum_congr rfl fun e _ => by ring
          rw [hlim]
          exact tendsto_finsetSum _ fun e _ =>
            (hasDerivAt_iff_tendsto_slope.mp (hdx e)).const_mul _
        have hfrob_tend : ∃ C : ℝ, Filter.Tendsto
            (fun τ => frobSq ((τ - t)⁻¹ •
              (edgeCoupling ei ej env (x τ) - edgeCoupling ei ej env (x t))))
            (nhdsWithin t {t}ᶜ) (nhds C) := by
          refine ⟨∑ i : Fin N, ∑ j : Fin N,
            (∑ e : Fin m, env e * dx e *
              ((if i = ei e ∧ j = ej e then (1 : ℝ) else 0) +
               (if i = ej e ∧ j = ei e then (1 : ℝ) else 0))) ^ 2, ?_⟩
          unfold frobSq frobInner
          refine tendsto_finsetSum _ fun i _ => tendsto_finsetSum _ fun j _ => ?_
          simpa [sq] using (hmat_tend i j).mul (hmat_tend i j)
        obtain ⟨C, hC⟩ := hfrob_tend
        have hdt0 : Filter.Tendsto (fun τ : ℝ => |τ - t|) (nhdsWithin t {t}ᶜ) (nhds 0) := by
          have hcont : Continuous (fun τ : ℝ => |τ - t|) :=
            continuous_abs.comp (continuous_id.sub continuous_const)
          have hsub : Filter.Tendsto (fun τ : ℝ => |τ - t|) (nhdsWithin t {t}ᶜ) (nhds |t - t|) :=
            hcont.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
          simpa using hsub
        have hprod := (hdt0.mul hC).const_mul (1 / (2 * γ))
        simpa [errBound] using hprod
      -- Sandwich slope between linSlope - errBound and linSlope + errBound on {t}ᶜ
      have hsand : ∀ τ ∈ ({t}ᶜ : Set ℝ),
          linSlope τ - errBound τ ≤
            slope (fun s => (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env (x s)) γ) t τ ∧
          slope (fun s => (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env (x s)) γ) t τ ≤
            linSlope τ + errBound τ := by
        intro τ hτ
        have hne : τ - t ≠ 0 := sub_ne_zero.mpr hτ
        have habs_pos : 0 < |τ - t| := abs_pos.mpr hne
        set K_t := edgeCoupling ei ej env (x t)
        set K_τ := edgeCoupling ei ej env (x τ)
        have hKt := edgeCoupling_isHermitian ei ej env (x t)
        have hKτ := edgeCoupling_isHermitian ei ej env (x τ)
        set G_τ := screenedGram hKτ γ
        have hsup1 := screened_env_supporting hKt hKτ hγ
        have hsup2 := screened_env_supporting hKτ hKt hγ
        have hGt_h := (screenedGram_feasible_and_value hKt hγ).1
        have hGτ_h := (screenedGram_feasible_and_value hKτ hγ).1
        have htr1 := trace_herm_mul_edgeCoupling_diff ei ej env (x t) (x τ) hGt_h
        have hdiff_lo : 0 ≤ (1 / 2 : ℝ) * (screenedEnv hKτ γ - screenedEnv hKt γ) -
            ∑ e : Fin m, env e * (x τ e - x t e) * G_t (ei e) (ej e) := by
          change 0 ≤ (1 / 2 : ℝ) * (screenedEnv hKτ γ - screenedEnv hKt γ) -
              ∑ e : Fin m, env e * (x τ e - x t e) * screenedGram hKt γ (ei e) (ej e)
          linarith
        have hdiff_hi : (1 / 2 : ℝ) * (screenedEnv hKτ γ - screenedEnv hKt γ) -
            ∑ e : Fin m, env e * (x τ e - x t e) * G_t (ei e) (ej e) ≤
            (1 / (2 * γ)) * frobSq (K_τ - K_t) := by
          have htr_gap : screenedEnv hKτ γ - screenedEnv hKt γ -
              Matrix.trace (G_t * (K_τ - K_t)) ≤
              Matrix.trace ((G_τ - G_t) * (K_τ - K_t)) := by
            have h1 : Matrix.trace (G_τ * (K_t - K_τ)) = -Matrix.trace (G_τ * (K_τ - K_t)) := by
              rw [show K_t - K_τ = -(K_τ - K_t) by abel, Matrix.mul_neg, Matrix.trace_neg]
            have h2 : Matrix.trace ((G_τ - G_t) * (K_τ - K_t)) =
                Matrix.trace (G_τ * (K_τ - K_t)) - Matrix.trace (G_t * (K_τ - K_t)) := by
              rw [Matrix.sub_mul, Matrix.trace_sub]
            linarith
          have hlip := (screened_gradient_lipschitz hKτ hKt hγ).2.2
          have hcs := frobInner_sq_le (G_τ - G_t) (K_τ - K_t)
          have htr_eq : Matrix.trace ((G_τ - G_t) * (K_τ - K_t)) =
              frobInner (G_τ - G_t) (K_τ - K_t) :=
            (frobInner_eq_trace_mul_of_herm (hGτ_h.sub hGt_h) (K_τ - K_t)).symm
          have hcs_s : frobInner (G_τ - G_t) (K_τ - K_t) ≤
              Real.sqrt (frobSq (G_τ - G_t)) * Real.sqrt (frobSq (K_τ - K_t)) := by
            calc
              frobInner (G_τ - G_t) (K_τ - K_t)
                  ≤ Real.sqrt ((frobInner (G_τ - G_t) (K_τ - K_t)) ^ 2) :=
                    le_trans (le_abs_self _) (Real.sqrt_sq_eq_abs _).symm.le
              _ ≤ Real.sqrt (frobSq (G_τ - G_t) * frobSq (K_τ - K_t)) := Real.sqrt_le_sqrt hcs
              _ = Real.sqrt (frobSq (G_τ - G_t)) * Real.sqrt (frobSq (K_τ - K_t)) :=
                Real.sqrt_mul (frobSq_nonneg _) _
          have hprod_le : Real.sqrt (frobSq (G_τ - G_t)) * Real.sqrt (frobSq (K_τ - K_t)) ≤
              (1 / γ) * frobSq (K_τ - K_t) := by
            calc
              Real.sqrt (frobSq (G_τ - G_t)) * Real.sqrt (frobSq (K_τ - K_t))
                  ≤ ((1 / γ) * Real.sqrt (frobSq (K_τ - K_t))) * Real.sqrt (frobSq (K_τ - K_t)) :=
                    mul_le_mul_of_nonneg_right hlip (Real.sqrt_nonneg _)
              _ = (1 / γ) * (Real.sqrt (frobSq (K_τ - K_t)) * Real.sqrt (frobSq (K_τ - K_t))) := by
                    ring
              _ = (1 / γ) * frobSq (K_τ - K_t) := by
                    rw [Real.mul_self_sqrt (frobSq_nonneg _)]
          have hhalf : (1 / 2 : ℝ) * ((1 / γ) * frobSq (K_τ - K_t)) =
              (1 / (2 * γ)) * frobSq (K_τ - K_t) := by ring
          linarith
        have herr_eq : errBound τ = |(τ - t)⁻¹| * ((1 / (2 * γ)) * frobSq (K_τ - K_t)) := by
          have hfrob_smul : frobSq ((τ - t)⁻¹ • (K_τ - K_t)) =
              ((τ - t)⁻¹) ^ 2 * frobSq (K_τ - K_t) := by
            unfold frobSq frobInner
            have hsmul : ∀ i j : Fin N,
                ((τ - t)⁻¹ • (K_τ - K_t)) i j * ((τ - t)⁻¹ • (K_τ - K_t)) i j =
                  ((τ - t)⁻¹) ^ 2 * ((K_τ - K_t) i j * (K_τ - K_t) i j) := by
              intro i j
              change ((τ - t)⁻¹ * (K_τ - K_t) i j) * ((τ - t)⁻¹ * (K_τ - K_t) i j) = _
              ring
            simp_rw [hsmul, ← Finset.mul_sum]
          change (1 / (2 * γ)) * (|τ - t| * frobSq ((τ - t)⁻¹ • (K_τ - K_t))) = _
          rw [hfrob_smul, abs_inv, show ((τ - t)⁻¹) ^ 2 = (|τ - t| ^ 2)⁻¹ by rw [inv_pow, sq_abs]]
          field_simp [habs_pos.ne', hγ.ne']
        have hslope_diff : slope (fun s => (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env (x s)) γ) t τ -
            linSlope τ = (τ - t)⁻¹ * ((1 / 2 : ℝ) * (screenedEnv hKτ γ - screenedEnv hKt γ) -
              ∑ e : Fin m, env e * (x τ e - x t e) * G_t (ei e) (ej e)) := by
          simp only [slope, vsub_eq_sub, smul_eq_mul, linSlope]
          ring
        have habs_diff : |slope (fun s => (1 / 2 : ℝ) * screenedEnv (edgeCoupling_isHermitian ei ej env (x s)) γ) t τ -
            linSlope τ| ≤ errBound τ := by
          rw [hslope_diff, abs_mul, abs_of_nonneg hdiff_lo, herr_eq]
          exact mul_le_mul_of_nonneg_left hdiff_hi (abs_nonneg _)
        have ⟨hlo, hhi⟩ := abs_le.mp habs_diff
        exact ⟨by linarith, by linarith⟩
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun τ => linSlope τ - errBound τ)
        (h := fun τ => linSlope τ + errBound τ) ?_ ?_ ?_ ?_
      · simpa using hlin_tend.sub herr_tend
      · simpa using hlin_tend.add herr_tend
      · exact Filter.eventually_of_mem self_mem_nhdsWithin fun τ hτ => (hsand τ hτ).1
      · exact Filter.eventually_of_mem self_mem_nhdsWithin fun τ hτ => (hsand τ hτ).2
    -- Step 2: Differentiate maintenance ∑_e env e * clrCost r (x τ e)
    have hM_deriv : HasDerivAt (fun τ => ∑ e : Fin m, env e * clrCost r (x τ e))
        (∑ e : Fin m, env e * (clrCostSlope r (x t e) * dx e)) t :=
      HasDerivAt.fun_sum fun e _ => by
        have hc := ((clrCost_hasDerivAt r (x t e) (hxt e)).comp t (hdx e)).const_mul (env e)
        exact hc
    have hF_deriv := hPhi_deriv.sub hM_deriv
    have hval_eq : (∑ e : Fin m, env e * dx e * G_t (ei e) (ej e)) -
        (∑ e : Fin m, env e * (clrCostSlope r (x t e) * dx e)) =
        ∑ e : Fin m, env e * η * Foundation.Bessel.R0 (x t e) *
          (G_t (ei e) (ej e) - clrCostSlope r (x t e)) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hR0_ne : Foundation.Bessel.R0 (x t e) ≠ 0 :=
        (Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x t e) (hxt e)).ne'
      have hdx_eq : dx e = η * Foundation.Bessel.R0 (x t e) *
          (G_t (ei e) (ej e) - clrCostSlope r (x t e)) := by
        simp only [dx, clrCostSlope]
        field_simp [hr.ne', hR0_ne]
      rw [hdx_eq]
      ring
    have hnonneg : 0 ≤ ∑ e : Fin m, env e * η * Foundation.Bessel.R0 (x t e) *
        (G_t (ei e) (ej e) - clrCostSlope r (x t e)) ^ 2 :=
      Finset.sum_nonneg fun e _ =>
        mul_nonneg (mul_nonneg (mul_nonneg (henv e) hη)
          (Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (x t e) (hxt e)).le)
          (sq_nonneg _)
    rw [hval_eq] at hF_deriv
    exact ⟨hF_deriv, hnonneg⟩

end

end Molecular3D.PauliScreenedLattice

#print axioms Molecular3D.PauliScreenedLattice.scalar_screened_max
#print axioms Molecular3D.PauliScreenedLattice.screened_global_max
#print axioms Molecular3D.PauliScreenedLattice.screened_gradient_lipschitz
#print axioms Molecular3D.PauliScreenedLattice.charge_energy_decay
#print axioms Molecular3D.PauliScreenedLattice.charge_ridge_identity
#print axioms Molecular3D.PauliScreenedLattice.screened_entry_half_bound
#print axioms Molecular3D.PauliScreenedLattice.screened_clr_positive
#print axioms Molecular3D.PauliScreenedLattice.screened_clr_ascent
