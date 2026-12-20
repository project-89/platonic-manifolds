import Mathlib

/-!
# M3D-22 (`stereo3d01`) · 3D Spectral Geometry, Conditional Zero-Drift Burg Insertion,
  Clifford Chiral Pseudoscalar, Richness-Regularized Living Cavity & Norm-Preserving Transport

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, standard axioms only
`[propext, Classical.choice, Quot.sound]`):

1. **Family 1 — Nested 3D Symmetry Blindness (`E(3)` vs `SE(3)` & Graph Isomorphism):**
   - `e3_sqDist_invariant`: Squared Euclidean distance `sqDist3` is strictly invariant under every
     orthogonal rigid motion `(Q ∈ O(3), t ∈ ℝ³)` (including improper reflections `det Q = -1`).
   - `e3_spatial_laplacian_invariant`: For any radial edge kernel `w : ℝ → ℝ`, the 3D spatial
     weight matrix `W_3D` and 3D spatial Laplacian `L_3D = diag(W_3D 1) - W_3D` are identically
     invariant under all of `E(3)` (hence strictly blind to mirror reflection `r ↦ -r`).
2. **Family 2 — 2D Bond-Graph Burg Resolvent × 3D Clifford Grade-3 Chiral Pseudoscalar:**
   - `cliffordChiral4_perm_invariant`: The product
     `χ(φ, u) = (∏_{p<q} (φ p - φ q)) * det(u 0 - u 3, u 1 - u 3, u 2 - u 3)`
     is strictly invariant under every ligand permutation `σ ∈ Perm (Fin 4)`.
   - `cliffordChiral4_orth_and_achiral`: Under any affine transform `u ↦ Q *ᵥ u + t`,
     `χ(φ, Q *ᵥ u + t) = Q.det * χ(φ, u)` — yielding exact `SE(3)` invariance (`det Q = 1`),
     exact improper-reflection oddness (`det Q = -1 ⟹ χ ↦ -χ`), and exact vanishing whenever
     any two ligand potentials coincide (`φ p = φ q`, `p ≠ q`).
   - `resolvent_automorphism_equivariant`: For any graph permutation `σ` commuting with adjacency
     `A` and fixing nuclear charges `Z`, whenever `τ • 1 - A` is invertible, the Burg graph
     resolvent potential `φ = (τ • 1 - A)⁻¹ *ᵥ Z` satisfies `φ (σ i) = φ i` (so topologically
     equivalent ligands share identical potential and force `χ = 0`).
3. **Family 3 — Exact Conditional Zero-Drift Burg Insertion:**
   - `conditional_burg_extension_exact`: For symmetric positive-definite frozen anchor Gram
     `G_A : Matrix (Fin N) (Fin N) ℝ`, `α > 0`, and cross-coupling `k : Fin N → ℝ`, with
     `a := k ⬝ᵥ (G_A *ᵥ k) ≥ 0`, `t := 2 / (α + √(α² + 4 a))`, and `g⋆ := t • (G_A *ᵥ k)`:
     (i) `0 < t ≤ 1 / α`, `α * t + a * t² = 1`, and strict Schur positivity
         `1 - g⋆ ⬝ᵥ (G_A⁻¹ *ᵥ g⋆) = α * t > 0`;
     (ii) `g⋆` is the UNIQUE global maximizer of `k ⬝ᵥ g + (α / 2) * log (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g))`
         over the strict ellipsoid `{g | g ⬝ᵥ (G_A⁻¹ *ᵥ g) < 1}`;
     (iii) The frozen-anchor bordered block matrix `G_ext = [[G_A, g⋆], [g⋆ᵀ, 1]]` has exact
         block inverse `[[G_A⁻¹ + (t / α) (k ⊗ k), -(1 / α) k], [-(1 / α) kᵀ, 1 / (α t)]]`,
         preserving `G_A` with zero drift and certifying the rank-one precision update.
4. **Family 4 — Burg-Richness-Regularized Living Cavity Conservation, Ascent & Anti-Collapse:**
   - `richness_clr_conserved_ascent`: Along positive mobilities `M_c > 0`, the projected CLR flow
     `v_c = M_c * (g_c - ḡ)` (`ḡ = (∑ M_c g_c) / (∑ M_c)`) strictly conserves `∑ v_c = 0` and
     has exact nonnegative directional ascent `∑ g_c v_c = ∑ M_c (g_c - ḡ)² ≥ 0`.
   - `burg_richness_interior_bound`: Any positive simplex vector `p` (`∑ p_c = 1`, `0 < p_c`)
     satisfying `-press / 2 + η * ∑ log (C * p_c) ≥ E₀` with `press ≥ 0` and `η > 0` satisfies the
     strict positive lower bound `p_k ≥ (C : ℝ)⁻¹ ^ C * exp (E₀ / η) > 0` for every channel `k`.
5. **Family 5 — Norm-Preserving Parallel Frame Transport:**
   - `norm_preserving_transport_optimal`: For nonnegative weights `∑ w_m = 1`, unit directions
     `v_m`, and `u = ∑ w_m • v_m`: if `u ≠ 0`, `û = ‖u‖⁻¹ • u` has exact unit norm `‖û‖ = 1` and
     uniquely maximizes weighted directional alignment `∑ w_m ⟪v_m, z⟫` over all unit `z`; and
     if all `v_m` lie in a common hemisphere `⟪v_m, e⟫ ≥ δ > 0` (`‖e‖ = 1`), then `‖u‖ ≥ δ > 0`.

HARD BOUNDARY:
- These theorems certify exact algebraic, geometric, and variational identities under their stated
  premises; they do not certify RDKit conformer quality, empirical LLM steering accuracy, or
  finite-step ODE discretization error.
-/

namespace M3D22.Stereo3DSpectral

open Finset Matrix
open scoped BigOperators

/-! ## Family 1: Nested 3D Symmetry Blindness (`E(3)` vs `SE(3)`) -/

def sqDist3 (x y : Fin 3 → ℝ) : ℝ :=
  ∑ a : Fin 3, (x a - y a) ^ 2

def spatialWeightMatrix {N : ℕ} (w : ℝ → ℝ) (r : Fin N → Fin 3 → ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun i j => if i = j then 0 else w (sqDist3 (r i) (r j))

def spatialLaplacian {N : ℕ} (w : ℝ → ℝ) (r : Fin N → Fin 3 → ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  let W := spatialWeightMatrix w r
  Matrix.diagonal (fun i => ∑ j : Fin N, W i j) - W

private lemma sqDist3_eq_dot (x y : Fin 3 → ℝ) :
    sqDist3 x y = (x - y) ⬝ᵥ (x - y) := by
  unfold sqDist3 dotProduct
  refine Finset.sum_congr rfl fun a _ => ?_
  simp [sq]

/-- **Theorem 1.1 (`E(3)` Squared-Distance Invariance).**
Every orthogonal matrix `Q` (`Qᵀ Q = 1`, including improper reflections `det Q = -1`) and
translation `t ∈ ℝ³` preserves `sqDist3` identically. -/
theorem e3_sqDist_invariant (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Qᵀ * Q = 1)
    (t x y : Fin 3 → ℝ) :
    sqDist3 (Q *ᵥ x + t) (Q *ᵥ y + t) = sqDist3 x y := by
  rw [sqDist3_eq_dot, sqDist3_eq_dot]
  have hsub : (Q *ᵥ x + t) - (Q *ᵥ y + t) = Q *ᵥ (x - y) := by
    ext a
    simp [Matrix.mulVec_sub]
  rw [hsub, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
    Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]

/-- **Theorem 1.2 (`E(3)` 3D Spatial Laplacian & Reflection Blindness).**
For any radial coupling kernel `w : ℝ → ℝ`, both `spatialWeightMatrix` and `spatialLaplacian`
are identically invariant under all of `E(3)`, and in particular invariant under mirror inversion
`r ↦ -r`. -/
theorem e3_spatial_laplacian_invariant {N : ℕ} (w : ℝ → ℝ)
    (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Qᵀ * Q = 1) (t : Fin 3 → ℝ)
    (r : Fin N → Fin 3 → ℝ) :
    spatialWeightMatrix w (fun i => Q *ᵥ r i + t) = spatialWeightMatrix w r ∧
    spatialLaplacian w (fun i => Q *ᵥ r i + t) = spatialLaplacian w r ∧
    spatialLaplacian w (fun i => -r i) = spatialLaplacian w r := by
  have hW_any : ∀ (Q' : Matrix (Fin 3) (Fin 3) ℝ), Q'ᵀ * Q' = 1 → ∀ (t' : Fin 3 → ℝ),
      spatialWeightMatrix w (fun i => Q' *ᵥ r i + t') = spatialWeightMatrix w r := by
    intro Q' hQ' t'
    ext i j
    unfold spatialWeightMatrix
    simp only [Matrix.of_apply]
    by_cases h : i = j
    · simp [h]
    · simp only [h, ↓reduceIte]
      rw [e3_sqDist_invariant Q' hQ' t' (r i) (r j)]
  have hW : spatialWeightMatrix w (fun i => Q *ᵥ r i + t) = spatialWeightMatrix w r :=
    hW_any Q hQ t
  have hL : spatialLaplacian w (fun i => Q *ᵥ r i + t) = spatialLaplacian w r := by
    unfold spatialLaplacian
    simp only [hW]
  have hnegQ : (-(1 : Matrix (Fin 3) (Fin 3) ℝ))ᵀ * (-(1 : Matrix (Fin 3) (Fin 3) ℝ)) = 1 := by
    simp
  have hneg_fn : (fun i => (-(1 : Matrix (Fin 3) (Fin 3) ℝ)) *ᵥ r i + 0) = (fun i => -r i) := by
    funext i
    simp [Matrix.neg_mulVec, Matrix.one_mulVec]
  have hW_neg : spatialWeightMatrix w (fun i => -r i) = spatialWeightMatrix w r := by
    rw [← hneg_fn]
    exact hW_any (-1) hnegQ 0
  refine ⟨hW, hL, ?_⟩
  unfold spatialLaplacian
  simp only [hW_neg]

/-! ## Family 2: 2D Bond-Graph Burg Resolvent × 3D Clifford Grade-3 Chiral Pseudoscalar -/

def vand4 (φ : Fin 4 → ℝ) : ℝ :=
  (φ 0 - φ 1) * (φ 0 - φ 2) * (φ 0 - φ 3) * (φ 1 - φ 2) * (φ 1 - φ 3) * (φ 2 - φ 3)

def tetMat4 (u : Fin 4 → Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun k j => u k.castSucc j - u 3 j

def tetDet4 (u : Fin 4 → Fin 3 → ℝ) : ℝ :=
  (tetMat4 u).det

def cliffordChiral4 (φ : Fin 4 → ℝ) (u : Fin 4 → Fin 3 → ℝ) : ℝ :=
  vand4 φ * tetDet4 u

private lemma cliffordChiral4_swap (φ : Fin 4 → ℝ) (u : Fin 4 → Fin 3 → ℝ) (a b : Fin 4) :
    cliffordChiral4 (φ ∘ Equiv.swap a b) (u ∘ Equiv.swap a b) = cliffordChiral4 φ u := by
  by_cases hab : a = b
  · subst hab; simp [cliffordChiral4]
  · unfold cliffordChiral4 vand4 tetDet4 tetMat4
    rw [Matrix.det_fin_three, Matrix.det_fin_three]
    fin_cases a <;> fin_cases b <;> simp_all [Equiv.swap_apply_def] <;> ring

/-- **Theorem 2.1 (Exact `S₄`-Permutation Invariance of the Clifford Chiral Pseudoscalar).**
Both the Vandermonde potential product and the oriented tetrahedral determinant acquire the exact
permutation sign, so their product `cliffordChiral4` is strictly invariant under all `24`
permutations of the four ligands. -/
theorem cliffordChiral4_perm_invariant (φ : Fin 4 → ℝ) (u : Fin 4 → Fin 3 → ℝ)
    (σ : Equiv.Perm (Fin 4)) :
    cliffordChiral4 (φ ∘ σ) (u ∘ σ) = cliffordChiral4 φ u := by
  induction σ using Equiv.Perm.swap_induction_on generalizing φ u with
  | one => rfl
  | swap_mul f x y hxy ih =>
    have hcomp1 : φ ∘ (Equiv.swap x y * f) = (φ ∘ Equiv.swap x y) ∘ f := rfl
    have hcomp2 : u ∘ (Equiv.swap x y * f) = (u ∘ Equiv.swap x y) ∘ f := rfl
    rw [hcomp1, hcomp2, ih (φ ∘ Equiv.swap x y) (u ∘ Equiv.swap x y), cliffordChiral4_swap]

/-- **Theorem 2.2 (`SE(3)` Invariance, Reflection Oddness, & Achiral Vanishing).**
Under any affine transform `u ↦ Q *ᵥ u + t`:
1. `cliffordChiral4 φ (fun k => Q *ᵥ u k + t) = Q.det * cliffordChiral4 φ u`;
2. Proper rotations (`det Q = 1`) preserve `cliffordChiral4` identically;
3. Improper reflections (`det Q = -1`) negate `cliffordChiral4` identically;
4. Any tie among ligand potentials (`φ p = φ q` with `p ≠ q`) forces `cliffordChiral4 = 0`. -/
theorem cliffordChiral4_orth_and_achiral (φ : Fin 4 → ℝ) (u : Fin 4 → Fin 3 → ℝ)
    (Q : Matrix (Fin 3) (Fin 3) ℝ) (t : Fin 3 → ℝ) :
    cliffordChiral4 φ (fun k => Q *ᵥ u k + t) = Q.det * cliffordChiral4 φ u ∧
    (Q.det = 1 → cliffordChiral4 φ (fun k => Q *ᵥ u k + t) = cliffordChiral4 φ u) ∧
    (Q.det = -1 → cliffordChiral4 φ (fun k => Q *ᵥ u k + t) = -cliffordChiral4 φ u) ∧
    ((∃ p q : Fin 4, p ≠ q ∧ φ p = φ q) → cliffordChiral4 φ u = 0) := by
  have hmat : tetMat4 (fun k => Q *ᵥ u k + t) = tetMat4 u * Qᵀ := by
    ext k j
    simp only [tetMat4, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct, Pi.add_apply]
    have hsub : (∑ x : Fin 3, Q j x * u k.castSucc x + t j) -
        (∑ x : Fin 3, Q j x * u 3 x + t j) =
        ∑ x : Fin 3, (u k.castSucc x - u 3 x) * Q j x := by
      rw [add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => by ring
    exact hsub
  have hdet : tetDet4 (fun k => Q *ᵥ u k + t) = Q.det * tetDet4 u := by
    unfold tetDet4
    rw [hmat, Matrix.det_mul, Matrix.det_transpose, mul_comm]
  have hmain : cliffordChiral4 φ (fun k => Q *ᵥ u k + t) = Q.det * cliffordChiral4 φ u := by
    unfold cliffordChiral4
    rw [hdet]
    ring
  refine ⟨hmain, fun h1 => by rw [hmain, h1, one_mul], fun hm => by rw [hmain, hm]; ring, ?_⟩
  rintro ⟨p, q, hpq, heq⟩
  unfold cliffordChiral4 vand4
  fin_cases p <;> fin_cases q <;> simp_all

/-- **Theorem 2.3 (Automorphism Equivariance of the Burg Bond-Graph Resolvent Potential).**
If an atom permutation `σ` commutes with adjacency `A` (`A (σ i) (σ j) = A i j`) and fixes
nuclear charges (`Z (σ i) = Z i`), and `R := τ • 1 - A` is invertible, then the Burg graph
resolvent potential `φ := R⁻¹ *ᵥ Z` satisfies `φ (σ i) = φ i` for every atom `i`. Hence any
two graph-automorphic ligands (such as `-CH₂-` hydrogens) share identical potential and force
`cliffordChiral4 = 0`. -/
theorem resolvent_automorphism_equivariant {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℝ) (Z : Fin N → ℝ) (τ : ℝ)
    (hInv : IsUnit (τ • (1 : Matrix (Fin N) (Fin N) ℝ) - A).det)
    (σ : Equiv.Perm (Fin N))
    (hA : ∀ i j : Fin N, A (σ i) (σ j) = A i j)
    (hZ : ∀ i : Fin N, Z (σ i) = Z i) :
    let R := τ • (1 : Matrix (Fin N) (Fin N) ℝ) - A
    ∀ i : Fin N, (R⁻¹ *ᵥ Z) (σ i) = (R⁻¹ *ᵥ Z) i := by
  intro R
  let φ : Fin N → ℝ := R⁻¹ *ᵥ Z
  have hRφ : R *ᵥ φ = Z := by
    dsimp [φ]
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv R hInv, Matrix.one_mulVec]
  have hR_inv : ∀ i j : Fin N, R (σ i) (σ j) = R i j := by
    intro i j
    simp only [R, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul,
      σ.injective.eq_iff, hA i j]
  have hRφσ : R *ᵥ (φ ∘ σ) = Z := by
    ext i
    have hmul : (R *ᵥ (φ ∘ σ)) i = (R *ᵥ φ) (σ i) := by
      simp only [Matrix.mulVec, dotProduct, Function.comp_apply]
      rw [← Equiv.sum_comp σ (fun j => R (σ i) j * φ j)]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hR_inv i j]
    rw [hmul, hRφ, hZ i]
  have hφeq : φ ∘ σ = φ := by
    have h1 := congrArg (R⁻¹ *ᵥ ·) hRφσ
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul R hInv, Matrix.one_mulVec] at h1
    exact h1
  intro i
  exact congrFun hφeq i

/-! ## Family 3: Exact Conditional Zero-Drift Burg Insertion Theorem -/

private lemma posDef_inv_symm {N : ℕ} {G : Matrix (Fin N) (Fin N) ℝ} (hG : G.PosDef) :
    G⁻¹.IsHermitian ∧ G⁻¹.PosDef := by
  have hdet : IsUnit G.det := isUnit_iff_ne_zero.mpr hG.det_pos.ne'
  have hsym : G⁻¹.IsHermitian := by
    have h1 : G⁻¹ᴴ = (Gᴴ)⁻¹ := Matrix.conjTranspose_nonsing_inv G
    rw [Matrix.IsHermitian, h1, hG.isHermitian.eq]
  have hpd : G⁻¹.PosDef := by
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hsym fun x hx => ?_
    let y := G⁻¹ *ᵥ x
    have hy : y ≠ 0 := by
      intro hy0
      have : x = 0 := by
        calc x = (1 : Matrix (Fin N) (Fin N) ℝ) *ᵥ x := (Matrix.one_mulVec x).symm
          _ = (G * G⁻¹) *ᵥ x := by rw [Matrix.mul_nonsing_inv G hdet]
          _ = G *ᵥ y := by rw [Matrix.mulVec_mulVec]
          _ = 0 := by rw [hy0, Matrix.mulVec_zero]
      exact hx this
    have hquad : star x ⬝ᵥ (G⁻¹ *ᵥ x) = star y ⬝ᵥ (G *ᵥ y) := by
      have hxG : x = G *ᵥ y := by
        dsimp [y]
        rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv G hdet, Matrix.one_mulVec]
      simp only [star_trivial]
      change x ⬝ᵥ y = y ⬝ᵥ (G *ᵥ y)
      rw [hxG, dotProduct_comm]
    rw [hquad]
    exact hG.dotProduct_mulVec_pos hy
  exact ⟨hsym, hpd⟩

private lemma quadratic_root_burg {α a : ℝ} (hα : 0 < α) (ha : 0 ≤ a) :
    let t := 2 / (α + Real.sqrt (α ^ 2 + 4 * a))
    0 < t ∧ t ≤ 1 / α ∧ α * t + a * t ^ 2 = 1 := by
  intro t
  have hrad_nonneg : 0 ≤ α ^ 2 + 4 * a := by positivity
  have hsqrt_ge : α ≤ Real.sqrt (α ^ 2 + 4 * a) := by
    calc α = Real.sqrt (α ^ 2) := (Real.sqrt_sq hα.le).symm
      _ ≤ Real.sqrt (α ^ 2 + 4 * a) := Real.sqrt_le_sqrt (by linarith)
  have hden_pos : 0 < α + Real.sqrt (α ^ 2 + 4 * a) := by linarith
  have ht_pos : 0 < t := div_pos (by norm_num) hden_pos
  have ht_le : t ≤ 1 / α := by
    dsimp [t]
    rw [div_le_div_iff₀ hden_pos hα]
    linarith
  have hsq : (Real.sqrt (α ^ 2 + 4 * a)) ^ 2 = α ^ 2 + 4 * a := Real.sq_sqrt hrad_nonneg
  have heq : α * t + a * t ^ 2 = 1 := by
    dsimp [t]
    field_simp [hden_pos.ne']
    nlinarith [hsq]
  exact ⟨ht_pos, ht_le, heq⟩

/-- **Theorem 3.1 (Exact Conditional Zero-Drift Burg Extension & Block Inverse).**
Let `G_A : Matrix (Fin N) (Fin N) ℝ` be a frozen positive-definite anchor Gram matrix (`hG`),
`α > 0`, and `k : Fin N → ℝ` the query-to-anchor coupling vector. With `a := k ⬝ᵥ (G_A *ᵥ k) ≥ 0`,
`t := 2 / (α + √(α² + 4 a))`, and `g⋆ := t • (G_A *ᵥ k)`:
1. `0 < t ≤ 1 / α`, `α * t + a * t² = 1`, and strict Schur positivity
   `1 - g⋆ ⬝ᵥ (G_A⁻¹ *ᵥ g⋆) = α * t > 0`;
2. `g⋆` is the UNIQUE global maximizer of `f(g) = k ⬝ᵥ g + (α / 2) * log (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g))`
   over the strict ellipsoid `{g | g ⬝ᵥ (G_A⁻¹ *ᵥ g) < 1}` (`f(g) < f(g⋆)` for all `g ≠ g⋆`);
3. The frozen-anchor bordered block matrix `G_ext = fromBlocks G_A (col g⋆) (row g⋆) 1` and
   `B = fromBlocks (G_A⁻¹ + (t / α) • vecMulVec k k) (col (-(1 / α) • k)) (row (-(1 / α) • k)) (1 / (α * t) • 1)`
   satisfy exact inverse identities `G_ext * B = 1` and `B * G_ext = 1`. -/
theorem conditional_burg_extension_exact {N : ℕ}
    (G_A : Matrix (Fin N) (Fin N) ℝ) (hG : G_A.PosDef)
    (α : ℝ) (hα : 0 < α) (k : Fin N → ℝ) :
    let a := k ⬝ᵥ (G_A *ᵥ k)
    let t := 2 / (α + Real.sqrt (α ^ 2 + 4 * a))
    let gStar : Fin N → ℝ := t • (G_A *ᵥ k)
    let f : (Fin N → ℝ) → ℝ := fun g => k ⬝ᵥ g + (α / 2) * Real.log (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g))
    (0 < t ∧ t ≤ 1 / α ∧ α * t + a * t ^ 2 = 1 ∧ 1 - gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar) = α * t ∧
      0 < 1 - gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar)) ∧
    (∀ g : Fin N → ℝ, g ⬝ᵥ (G_A⁻¹ *ᵥ g) < 1 → f g ≤ f gStar ∧ (g ≠ gStar → f g < f gStar)) ∧
    (let G_ext : Matrix (Fin N ⊕ Fin 1) (Fin N ⊕ Fin 1) ℝ :=
        Matrix.fromBlocks G_A (Matrix.of fun i _ => gStar i)
          (Matrix.of fun _ j => gStar j) 1
     let B : Matrix (Fin N ⊕ Fin 1) (Fin N ⊕ Fin 1) ℝ :=
        Matrix.fromBlocks (G_A⁻¹ + (t / α) • Matrix.vecMulVec k k)
          (Matrix.of fun i _ => -(1 / α) * k i)
          (Matrix.of fun _ j => -(1 / α) * k j)
          ((1 / (α * t)) • (1 : Matrix (Fin 1) (Fin 1) ℝ))
     G_ext * B = 1 ∧ B * G_ext = 1) := by
  intro a t gStar f
  have hdet : IsUnit G_A.det := isUnit_iff_ne_zero.mpr hG.det_pos.ne'
  have hGsym : G_Aᵀ = G_A := by
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hG.isHermitian.eq
  have ⟨hInvSym, hInvPD⟩ := posDef_inv_symm hG
  have hInvT : G_A⁻¹ᵀ = G_A⁻¹ := by
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hInvSym.eq
  have ha_nonneg : 0 ≤ a := by
    by_cases hk : k = 0
    · simp [a, hk]
    · simpa [a, star_trivial] using (hG.dotProduct_mulVec_pos hk).le
  have ⟨ht_pos, ht_le, hquad_t⟩ := quadratic_root_burg hα ha_nonneg
  have ht_ne : t ≠ 0 := ht_pos.ne'
  have hα_ne : α ≠ 0 := hα.ne'
  have hαt_ne : α * t ≠ 0 := mul_ne_zero hα_ne ht_ne
  have hGinv_gStar : G_A⁻¹ *ᵥ gStar = t • k := by
    dsimp [gStar]
    rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul G_A hdet,
      Matrix.one_mulVec]
  have hqStar : gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar) = a * t ^ 2 := by
    rw [hGinv_gStar]
    dsimp [gStar, a]
    simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul]
    rw [dotProduct_comm (G_A *ᵥ k) k]
    ring
  have hsStar : 1 - gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar) = α * t := by
    rw [hqStar]; linarith
  have hsStar_pos : 0 < 1 - gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar) := by
    rw [hsStar]; positivity
  -- Part 2: Global unique optimality via log u ≤ u - 1
  have hopt : ∀ g : Fin N → ℝ, g ⬝ᵥ (G_A⁻¹ *ᵥ g) < 1 →
      f g ≤ f gStar ∧ (g ≠ gStar → f g < f gStar) := by
    intro g hg
    have hs_pos : 0 < 1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g) := by linarith
    let h := g - gStar
    have hsplit : g = gStar + h := by ext i; simp [h]
    have hq_exp : g ⬝ᵥ (G_A⁻¹ *ᵥ g) =
        gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar) + 2 * (gStar ⬝ᵥ (G_A⁻¹ *ᵥ h)) + h ⬝ᵥ (G_A⁻¹ *ᵥ h) := by
      have hsym_cross : h ⬝ᵥ (G_A⁻¹ *ᵥ gStar) = gStar ⬝ᵥ (G_A⁻¹ *ᵥ h) := by
        rw [dotProduct_mulVec, ← Matrix.mulVec_transpose, hInvT, dotProduct_comm]
      rw [hsplit, Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, hsym_cross]
      ring
    have hcross : gStar ⬝ᵥ (G_A⁻¹ *ᵥ h) = t * (k ⬝ᵥ h) := by
      have hsym_c : gStar ⬝ᵥ (G_A⁻¹ *ᵥ h) = h ⬝ᵥ (G_A⁻¹ *ᵥ gStar) := by
        rw [dotProduct_mulVec, ← Matrix.mulVec_transpose, hInvT, dotProduct_comm]
      rw [hsym_c, hGinv_gStar, dotProduct_smul, smul_eq_mul, dotProduct_comm]
    have hratio : (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) / (α * t) =
        1 - (2 / α) * (k ⬝ᵥ h) - (1 / (α * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by
      rw [hq_exp, hcross, hqStar]
      have h1 : 1 - a * t ^ 2 = α * t := by linarith [hquad_t]
      have hnum : 1 - (a * t ^ 2 + 2 * (t * (k ⬝ᵥ h)) + h ⬝ᵥ (G_A⁻¹ *ᵥ h)) =
          α * t - 2 * t * (k ⬝ᵥ h) - h ⬝ᵥ (G_A⁻¹ *ᵥ h) := by linarith [h1]
      rw [hnum]
      field_simp [hαt_ne, hα_ne, ht_ne]
    have hlog_step : Real.log ((1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) / (α * t)) ≤
        -(2 / α) * (k ⬝ᵥ h) - (1 / (α * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by
      have hdiv_pos : 0 < (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) / (α * t) := div_pos hs_pos (by positivity)
      have hle := Real.log_le_sub_one_of_pos hdiv_pos
      linarith [hle, hratio]
    have hdiff : f g - f gStar ≤ -(1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by
      have hlog_eq : Real.log (1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) - Real.log (1 - gStar ⬝ᵥ (G_A⁻¹ *ᵥ gStar)) =
          Real.log ((1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) / (α * t)) := by
        rw [hsStar, Real.log_div hs_pos.ne' (by positivity)]
      have hkh : k ⬝ᵥ g - k ⬝ᵥ gStar = k ⬝ᵥ h := by
        rw [← dotProduct_sub]
      have hfdiff : f g - f gStar =
          k ⬝ᵥ h + (α / 2) * Real.log ((1 - g ⬝ᵥ (G_A⁻¹ *ᵥ g)) / (α * t)) := by
        dsimp [f]
        rw [← hkh, ← hlog_eq]
        ring
      rw [hfdiff]
      have hmul := mul_le_mul_of_nonneg_left hlog_step (by positivity : (0 : ℝ) ≤ α / 2)
      have hsimp : (α / 2) * (-(2 / α) * (k ⬝ᵥ h) - (1 / (α * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h))) =
          -(k ⬝ᵥ h) - (1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by
        field_simp [hα.ne', ht_pos.ne']
      linarith
    have hquad_nonneg : 0 ≤ h ⬝ᵥ (G_A⁻¹ *ᵥ h) := by
      by_cases hh : h = 0
      · simp [hh]
      · simpa [star_trivial] using (hInvPD.dotProduct_mulVec_pos hh).le
    have hle_main : f g ≤ f gStar := by
      have hneg : -(1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) ≤ 0 := by
        have : 0 ≤ (1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by positivity
        linarith
      linarith
    refine ⟨hle_main, fun hne => ?_⟩
    have hh_ne : h ≠ 0 := sub_ne_zero.mpr hne
    have hquad_pos : 0 < h ⬝ᵥ (G_A⁻¹ *ᵥ h) := by
      simpa [star_trivial] using hInvPD.dotProduct_mulVec_pos hh_ne
    have hneg_strict : -(1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) < 0 := by
      have : 0 < (1 / (2 * t)) * (h ⬝ᵥ (G_A⁻¹ *ᵥ h)) := by positivity
      linarith
    linarith
  -- Part 3: Exact bordered block-matrix inverse G_ext * B = 1 and B * G_ext = 1
  have hblocks :
      let G_ext : Matrix (Fin N ⊕ Fin 1) (Fin N ⊕ Fin 1) ℝ :=
        Matrix.fromBlocks G_A (Matrix.of fun i _ => gStar i)
          (Matrix.of fun _ j => gStar j) 1
      let B : Matrix (Fin N ⊕ Fin 1) (Fin N ⊕ Fin 1) ℝ :=
        Matrix.fromBlocks (G_A⁻¹ + (t / α) • Matrix.vecMulVec k k)
          (Matrix.of fun i _ => -(1 / α) * k i)
          (Matrix.of fun _ j => -(1 / α) * k j)
          ((1 / (α * t)) • (1 : Matrix (Fin 1) (Fin 1) ℝ))
      G_ext * B = 1 ∧ B * G_ext = 1 := by
    intro G_ext B
    have hG_inv_r : G_A * G_A⁻¹ = 1 := Matrix.mul_nonsing_inv G_A hdet
    have hG_inv_l : G_A⁻¹ * G_A = 1 := Matrix.nonsing_inv_mul G_A hdet
    have hGk : ∀ i, (G_A *ᵥ k) i = ∑ x : Fin N, G_A i x * k x := fun _ => rfl
    have hkg : ∑ x : Fin N, k x * gStar x = t * a := by
      dsimp [gStar, a]
      simp only [dotProduct]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      change k x * (t * (G_A *ᵥ k) x) = t * (k x * (G_A *ᵥ k) x)
      ring
    have hgk : ∑ x : Fin N, gStar x * k x = t * a := by
      rw [← hkg]
      refine Finset.sum_congr rfl fun x _ => by ring
    have hGextB : G_ext * B = 1 := by
      dsimp [G_ext, B]
      rw [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
      congr 1
      · -- (1,1): G_A * (G_A⁻¹ + (t/α) k kᵀ) + g⋆ (-kᵀ/α) = 1
        rw [Matrix.mul_add, hG_inv_r, Matrix.mul_smul]
        ext i j
        simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.smul_apply,
          Matrix.vecMulVec_apply, smul_eq_mul, Finset.univ_unique, Fin.default_eq_zero,
          Finset.sum_singleton]
        have h1 : ∑ x : Fin N, G_A i x * (k x * k j) = (G_A *ᵥ k) i * k j := by
          rw [hGk i, Finset.sum_mul]
          refine Finset.sum_congr rfl fun x _ => by ring
        rw [h1]
        have hg_i : gStar i = t * (G_A *ᵥ k) i := rfl
        rw [hg_i]
        field_simp [hα.ne']
        ring
      · -- (1,2): G_A * (-k/α) + g⋆ * (1/(α t)) = 0
        ext i j
        rw [Fin.eq_zero j]
        simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply,
          Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, Finset.univ_unique,
          Fin.default_eq_zero, Finset.sum_singleton, ↓reduceIte, mul_one]
        have h1 : ∑ x : Fin N, G_A i x * (-(1 / α) * k x) = -(1 / α) * (G_A *ᵥ k) i := by
          rw [hGk i, Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => by ring
        rw [h1]
        have hg_i : gStar i = t * (G_A *ᵥ k) i := rfl
        rw [hg_i]
        field_simp [hα_ne, ht_ne]
        ring
      · -- (2,1): g⋆ᵀ * (G_A⁻¹ + (t/α) k kᵀ) + 1 * (-kᵀ/α) = 0
        ext i j
        rw [Fin.eq_zero i]
        simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply,
          Matrix.smul_apply, Matrix.vecMulVec_apply, Matrix.one_apply, smul_eq_mul,
          Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton, ↓reduceIte, one_mul]
        have hsum1 : ∑ x : Fin N, gStar x * (G_A⁻¹ x j + t / α * (k x * k j)) =
            (G_A⁻¹ *ᵥ gStar) j + (t / α) * (∑ x : Fin N, gStar x * k x) * k j := by
          have hpart : ∀ x : Fin N,
              gStar x * (G_A⁻¹ x j + t / α * (k x * k j)) =
                G_A⁻¹ j x * gStar x + (t / α) * (gStar x * k x) * k j := by
            intro x
            have hsym_ij : G_A⁻¹ x j = G_A⁻¹ j x := by
              simpa [Matrix.transpose_apply] using congrFun (congrFun hInvT j) x
            rw [hsym_ij]; ring
          simp_rw [hpart, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
          rfl
        rw [hsum1, hGinv_gStar, hgk]
        change t * k j + t / α * (t * a) * k j + -(1 / α) * k j = 0
        have hqt_t : α * t + a * t ^ 2 = 1 := hquad_t
        field_simp [hα_ne]
        linear_combination k j * hqt_t
      · -- (2,2): g⋆ᵀ * (-k/α) + 1/(α t) = 1
        ext i j
        rw [Fin.eq_zero i, Fin.eq_zero j]
        simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.one_apply,
          Matrix.smul_apply, smul_eq_mul, ↓reduceIte, one_mul, mul_one]
        have h1 : ∑ x : Fin N, gStar x * (-(1 / α) * k x) = -(1 / α) * (t * a) := by
          rw [← hgk, Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => by ring
        rw [h1]
        field_simp [hα_ne, ht_ne]
        nlinarith [hquad_t]
    have hBGext : B * G_ext = 1 := mul_eq_one_comm.mp hGextB
    exact ⟨hGextB, hBGext⟩
  exact ⟨⟨ht_pos, ht_le, hquad_t, hsStar, hsStar_pos⟩, hopt, hblocks⟩

/-! ## Family 4: Burg-Richness-Regularized Living Cavity Conservation, Ascent & Anti-Collapse -/

/-- **Theorem 4.1 (Simplex Conservation & Nonnegative Ascent of Projected Richness CLR).**
For any channel mobilities `M c > 0` (`C ≥ 1`) and gradient vector `g : Fin C → ℝ`, with
`ḡ = (∑ c, M c * g c) / (∑ c, M c)` and `v c = M c * (g c - ḡ)`:
1. Budget / simplex conservation: `∑ c, v c = 0`;
2. Exact nonnegative ascent: `∑ c, g c * v c = ∑ c, M c * (g c - ḡ)² ≥ 0`. -/
theorem richness_clr_conserved_ascent {C : ℕ} (hC : 0 < C)
    (M g : Fin C → ℝ) (hM : ∀ c : Fin C, 0 < M c) :
    let sumM := ∑ c : Fin C, M c
    let gBar := (∑ c : Fin C, M c * g c) / sumM
    let v : Fin C → ℝ := fun c => M c * (g c - gBar)
    0 < sumM ∧
    (∑ c : Fin C, v c) = 0 ∧
    (∑ c : Fin C, g c * v c) = ∑ c : Fin C, M c * (g c - gBar) ^ 2 ∧
    0 ≤ ∑ c : Fin C, g c * v c := by
  intro sumM gBar v
  have hsumM_pos : 0 < sumM := by
    haveI : Nonempty (Fin C) := ⟨⟨0, hC⟩⟩
    exact Finset.sum_pos (fun c _ => hM c) Finset.univ_nonempty
  have hcons : ∑ c : Fin C, v c = 0 := by
    dsimp [v, gBar]
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    change (∑ c : Fin C, M c * g c) - sumM * ((∑ c : Fin C, M c * g c) / sumM) = 0
    rw [mul_div_cancel₀ _ hsumM_pos.ne', sub_self]
  have hasc : ∑ c : Fin C, g c * v c = ∑ c : Fin C, M c * (g c - gBar) ^ 2 := by
    have hzero : gBar * ∑ c : Fin C, v c = 0 := by rw [hcons, mul_zero]
    have hdiff : ∑ c : Fin C, g c * v c - gBar * ∑ c : Fin C, v c =
        ∑ c : Fin C, M c * (g c - gBar) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      dsimp [v]; ring
    linarith
  have hnonneg : 0 ≤ ∑ c : Fin C, g c * v c := by
    rw [hasc]
    exact Finset.sum_nonneg fun c _ => mul_nonneg (hM c).le (sq_nonneg _)
  exact ⟨hsumM_pos, hcons, hasc, hnonneg⟩

/-- **Theorem 4.2 (Exact Algebraic Anti-Collapse Lower Bound Under Burg Channel Richness).**
For any positive probability vector `p : Fin C → ℝ` (`0 < p c`, `∑ c, p c = 1`, `C ≥ 1`),
nonnegative loss `press ≥ 0`, barrier weight `η > 0`, and lower bound
`-press / 2 + η * ∑ c, log (C * p c) ≥ E₀`, every single channel satisfies the strict positive
lower bound `p k ≥ (C : ℝ)⁻¹ ^ C * exp (E₀ / η) > 0` (preventing channel extinction). -/
theorem burg_richness_interior_bound {C : ℕ} (hC : 0 < C)
    (p : Fin C → ℝ) (hp_pos : ∀ c : Fin C, 0 < p c) (hp_sum : ∑ c : Fin C, p c = 1)
    (press η E₀ : ℝ) (hpress : 0 ≤ press) (hη : 0 < η)
    (hE : -press / 2 + η * ∑ c : Fin C, Real.log ((C : ℝ) * p c) ≥ E₀) :
    ∀ k : Fin C, ((C : ℝ)⁻¹ ^ C * Real.exp (E₀ / η) ≤ p k) ∧
      0 < (C : ℝ)⁻¹ ^ C * Real.exp (E₀ / η) := by
  intro k
  have hCr_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  have hsum_log : E₀ / η ≤ ∑ c : Fin C, Real.log ((C : ℝ) * p c) := by
    have h1 : E₀ ≤ η * ∑ c : Fin C, Real.log ((C : ℝ) * p c) := by linarith
    exact (div_le_iff₀ hη).mpr (by linarith)
  have hpk_le1 : ∀ c : Fin C, p c ≤ 1 := fun c => by
    have hle : p c ≤ ∑ j : Fin C, p j :=
      Finset.single_le_sum (fun j _ => (hp_pos j).le) (Finset.mem_univ c)
    linarith [hp_sum]
  have hother : ∀ c : Fin C, c ≠ k → Real.log ((C : ℝ) * p c) ≤ Real.log (C : ℝ) := fun c _ => by
    apply Real.log_le_log (mul_pos hCr_pos (hp_pos c))
    nlinarith [hpk_le1 c]
  have hsplit : ∑ c : Fin C, Real.log ((C : ℝ) * p c) =
      Real.log ((C : ℝ) * p k) + ∑ c ∈ Finset.univ.erase k, Real.log ((C : ℝ) * p c) :=
    (Finset.add_sum_erase Finset.univ (fun c => Real.log ((C : ℝ) * p c)) (Finset.mem_univ k)).symm
  have herase_le : ∑ c ∈ Finset.univ.erase k, Real.log ((C : ℝ) * p c) ≤
      ((C - 1 : ℕ) : ℝ) * Real.log (C : ℝ) := by
    calc ∑ c ∈ Finset.univ.erase k, Real.log ((C : ℝ) * p c)
        ≤ ∑ _c ∈ Finset.univ.erase k, Real.log (C : ℝ) :=
          Finset.sum_le_sum fun c hc => hother c (Finset.ne_of_mem_erase hc)
      _ = ((Finset.univ.erase k).card : ℝ) * Real.log (C : ℝ) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((C - 1 : ℕ) : ℝ) * Real.log (C : ℝ) := by
          simp [Finset.card_erase_of_mem (Finset.mem_univ k)]
  have hlog_pk : E₀ / η - ((C : ℝ) * Real.log (C : ℝ)) ≤ Real.log (p k) := by
    have hmul_log : Real.log ((C : ℝ) * p k) = Real.log (C : ℝ) + Real.log (p k) :=
      Real.log_mul hCr_pos.ne' (hp_pos k).ne'
    have hCcast : ((C - 1 : ℕ) : ℝ) + 1 = (C : ℝ) := by
      have : C - 1 + 1 = C := Nat.sub_add_cancel hC
      exact_mod_cast this
    have hcomb : Real.log (C : ℝ) + ((C - 1 : ℕ) : ℝ) * Real.log (C : ℝ) =
        (C : ℝ) * Real.log (C : ℝ) := by
      rw [← hCcast]; ring
    linarith [hsum_log, hsplit, herase_le, hmul_log, hcomb]
  have hexp_le : Real.exp (E₀ / η - (C : ℝ) * Real.log (C : ℝ)) ≤ p k := by
    have h1 := Real.exp_le_exp.mpr hlog_pk
    rwa [Real.exp_log (hp_pos k)] at h1
  have hexp_eq : Real.exp (E₀ / η - (C : ℝ) * Real.log (C : ℝ)) =
      (C : ℝ)⁻¹ ^ C * Real.exp (E₀ / η) := by
    rw [Real.exp_sub, Real.exp_nat_mul, Real.exp_log hCr_pos, div_eq_inv_mul, inv_pow]
  rw [← hexp_eq]
  exact ⟨hexp_le, Real.exp_pos _⟩

/-! ## Family 5: Norm-Preserving Parallel Frame Transport Optimality & Nonvanishing -/

/-- **Theorem 5.1 (Unit-Norm Optimality & Common-Hemisphere Nonvanishing of Frame Transport).**
In any real inner-product space `E`, for nonnegative weights `∑ m, w m = 1`, vectors `v m : E`,
and weighted average `u := ∑ m, w m • v m`:
1. Whenever `u ≠ 0`, `û := ‖u‖⁻¹ • u` satisfies `‖û‖ = 1` and uniquely maximizes the weighted
   directional alignment `∑ m, w m * ⟪v m, z⟫_ℝ = ⟪u, z⟫_ℝ` over all unit vectors `‖z‖ = 1`
   (attaining maximum `‖u‖`, with strict inequality whenever `z ≠ û`);
2. **Common-hemisphere nonvanishing:** if there exists a unit vector `e` (`‖e‖ = 1`) and margin
   `δ > 0` such that `⟪v m, e⟫_ℝ ≥ δ` for all `m`, then `‖u‖ ≥ δ > 0` (hence `u ≠ 0`). -/
theorem norm_preserving_transport_optimal {M : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w : Fin M → ℝ) (hw_nonneg : ∀ m : Fin M, 0 ≤ w m) (hw_sum : ∑ m : Fin M, w m = 1)
    (v : Fin M → E) :
    let u : E := ∑ m : Fin M, w m • v m
    (u ≠ 0 →
      let uHat : E := (‖u‖)⁻¹ • u
      ‖uHat‖ = 1 ∧
      (∑ m : Fin M, w m * inner ℝ (v m) uHat) = ‖u‖ ∧
      ∀ z : E, ‖z‖ = 1 →
        (∑ m : Fin M, w m * inner ℝ (v m) z) ≤ ‖u‖ ∧
        (z ≠ uHat → (∑ m : Fin M, w m * inner ℝ (v m) z) < ‖u‖)) ∧
    (∀ (e : E) (δ : ℝ), ‖e‖ = 1 → 0 < δ → (∀ m : Fin M, δ ≤ inner ℝ (v m) e) →
      δ ≤ ‖u‖ ∧ u ≠ 0) := by
  intro u
  have hlin : ∀ z : E, (∑ m : Fin M, w m * inner ℝ (v m) z) = inner ℝ u z := by
    intro z
    dsimp [u]
    rw [sum_inner]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [real_inner_smul_left]
  refine ⟨fun hu => ?_, fun e δ he hδ hhemi => ?_⟩
  · intro uHat
    have hnu_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
    have hnorm_hat : ‖uHat‖ = 1 := by
      dsimp [uHat]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnu_pos),
        inv_mul_cancel₀ hnu_pos.ne']
    have hval_hat : (∑ m : Fin M, w m * inner ℝ (v m) uHat) = ‖u‖ := by
      rw [hlin uHat]
      dsimp [uHat]
      rw [real_inner_smul_right, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
        mul_comm ‖u‖⁻¹ ‖u‖, mul_inv_cancel₀ hnu_pos.ne', one_mul]
    refine ⟨hnorm_hat, hval_hat, fun z hz => ?_⟩
    rw [hlin z]
    have hcs : inner ℝ u z ≤ ‖u‖ := by
      have h1 := real_inner_le_norm u z
      rwa [hz, mul_one] at h1
    refine ⟨hcs, fun hne => ?_⟩
    have hdiff_ne : z - uHat ≠ 0 := sub_ne_zero.mpr hne
    have hdiff_pos : 0 < ‖z - uHat‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hdiff_ne)
    have hexp : ‖z - uHat‖ ^ 2 = 2 - 2 * inner ℝ uHat z := by
      rw [norm_sub_sq_real, hz, hnorm_hat, real_inner_comm z uHat]
      ring
    have hlt1 : inner ℝ uHat z < 1 := by linarith
    have hscale : inner ℝ u z = ‖u‖ * inner ℝ uHat z := by
      dsimp [uHat]
      rw [real_inner_smul_left, ← mul_assoc, mul_inv_cancel₀ hnu_pos.ne', one_mul]
    rw [hscale]
    nlinarith
  · have hinner_ge : δ ≤ inner ℝ u e := by
      rw [← hlin e]
      calc δ = (∑ m : Fin M, w m) * δ := by rw [hw_sum, one_mul]
        _ = ∑ m : Fin M, w m * δ := Finset.sum_mul Finset.univ w δ
        _ ≤ ∑ m : Fin M, w m * inner ℝ (v m) e :=
          Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_left (hhemi m) (hw_nonneg m)
    have hcs : inner ℝ u e ≤ ‖u‖ := by
      have h1 := real_inner_le_norm u e
      rwa [he, mul_one] at h1
    have hge : δ ≤ ‖u‖ := le_trans hinner_ge hcs
    have hne : u ≠ 0 := by
      intro h0
      rw [h0, norm_zero] at hge
      linarith
    exact ⟨hge, hne⟩

end M3D22.Stereo3DSpectral
