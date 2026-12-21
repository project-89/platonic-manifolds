import Mathlib

/-!
# M3D-23 (`ring3d01`) · Unified Resolvent Normal-Bundle Transport,
  Finite-Puckering Sign Guarantee & Unlabeled-Centering Pair Invariance

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, standard axioms only
`[propext, Classical.choice, Quot.sound]`):

1. `coreCov_translation_perm` — Centered `3 × 3` core covariance is invariant under
   rigid translation `r ↦ r + t` and core atom permutation `σ ∈ Perm (Fin k)`.
2. `coreCov_orth_conjugation` — Under linear/orthogonal transform `Q`, centered core
   covariance transforms as `Q * Σ * Qᵀ`.
3. `coreCov_posSemidef` — Centered core covariance is symmetric and positive semidefinite.
4. `shiftedCov_posDef` — For `τ > 0` and symmetric PSD `Σ`, `A = Σ + τ I` is symmetric,
   strictly positive definite, and invertible with symmetric PD inverse `A⁻¹`.
5. `normalResolvent_eigen_action` — For `Σ *ᵥ v = λ • v` (`λ ≥ 0, τ > 0`), the `p`-th
   resolvent power `(τ • (Σ + τ I)⁻¹)^p` scales `v` by `(τ / (λ + τ))^p`.
6. `normalResolvent2_gram` — The `p = 2` resolvent bilinear form equals `τ² * (b_u ⬝ᵥ b_v)`
   where `b_u = (Σ + τ I)⁻¹ *ᵥ u`, `b_v = (Σ + τ I)⁻¹ *ᵥ v`, so the normalized cosine
   reduces to `(b_u ⬝ᵥ b_v) / (‖b_u‖ * ‖b_v‖)`.
7. `normalKappa_bounded` — Nonzero attachment vectors yield strictly positive denominators
   and `-1 ≤ κ_⊥ ≤ 1`.
8. `normalKappa_e3_exchange` — Exact invariance of `κ_⊥` under translation, proper rotation,
   improper reflection (`Q ∈ O(3)`), core reindexing, and attachment exchange `(u, v) ↔ (v, u)`,
   plus exact sign reversal under `v ↦ -v`.
9. `normalKappa_scale_covariant` — Coordinate scaling `r ↦ s • r` (`s > 0`) paired with
   `τ ↦ s² * τ` (and positive rescaling of `u, v`) leaves `κ_⊥` identically invariant.
10. `normalResolvent_nullspace_limit` — In an eigenbasis of `Σ`, each resolvent factor
    `(τ / (λ + τ))^p` (`p ≥ 1`) tends to `1` on `ker Σ` (`λ = 0`) and `0` on `λ > 0` as `τ ↓ 0`.
11. `alkene_transverse_limit` — Rank-1 core (`λ₀ > 0, λ₁ = λ₂ = 0`): as `τ ↓ 0`, `κ_⊥`
    converges to the exact transverse cosine `(u₁ v₁ + u₂ v₂) / (√(u₁²+u₂²) √(v₁²+v₂²))`.
12. `planar_ring_signed_limit` — Rank-2 planar core (`λ₀ > 0, λ₁ > 0, λ₂ = 0`): as `τ ↓ 0`,
    `κ_⊥` converges to `a b / (|a| |b|)` (`+1` same-face `cis`, `-1` opposite-face `trans`).
13. `puckered_ring_sign_sufficient` — **Finite-puckering guarantee**: for `λ₀ ≥ λ₁ ≥ λ₂ ≥ 0`,
    `τ > 0`, unit eigenbasis coordinates `u, v`, `a = u 2`, `b = v 2`, and
    `ρ = ((λ₂ + τ) / (λ₁ + τ))²`, whenever `|a * b| > ρ * √(1 - a²) * √(1 - b²)`,
    the resolvent score `κ_⊥` has the EXACT SAME STRICT SIGN as `a * b`.
14. `fullRank_normalized_limit` — Strictly full-rank puckered core (`λ₀, λ₁, λ₂ > 0`): as
    `τ ↓ 0`, `κ_⊥` converges to the inverse-square metric cosine associated with `Σ⁻²`.
15. `fixed_readout_translation_pair_invariant` — Common feature translation `x' = x + Δ`
    leaves every fixed linear-readout pair difference `f(x'₊) - f(x'₋)` identically unchanged.
-/

open scoped Matrix BigOperators
open Matrix Filter Topology

namespace M3D23.NormalBundleTransport

/-- Squared Euclidean norm on `Fin 3 → ℝ` via `dotProduct`. -/
def normSq3 (v : Fin 3 → ℝ) : ℝ := v ⬝ᵥ v

/-- Euclidean norm on `Fin 3 → ℝ` via `√(v ⬝ᵥ v)`. -/
noncomputable def norm3 (v : Fin 3 → ℝ) : ℝ := Real.sqrt (normSq3 v)

lemma normSq3_nonneg (v : Fin 3 → ℝ) : 0 ≤ normSq3 v := by
  unfold normSq3 dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma normSq3_eq_zero_iff (v : Fin 3 → ℝ) : normSq3 v = 0 ↔ v = 0 := by
  constructor
  · intro h
    unfold normSq3 dotProduct at h
    funext i
    have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin 3)), 0 ≤ v j * v j :=
      fun j _ => mul_self_nonneg (v j)
    have hi := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp hi
  · rintro rfl
    simp [normSq3]

lemma normSq3_pos_of_ne_zero {v : Fin 3 → ℝ} (hv : v ≠ 0) : 0 < normSq3 v :=
  lt_of_le_of_ne (normSq3_nonneg v) (Ne.symm (mt (normSq3_eq_zero_iff v).mp hv))

lemma norm3_pos_of_ne_zero {v : Fin 3 → ℝ} (hv : v ≠ 0) : 0 < norm3 v :=
  Real.sqrt_pos.mpr (normSq3_pos_of_ne_zero hv)

lemma norm3_sq (v : Fin 3 → ℝ) : (norm3 v) ^ 2 = normSq3 v :=
  Real.sq_sqrt (normSq3_nonneg v)

lemma norm3_smul (c : ℝ) (v : Fin 3 → ℝ) : norm3 (c • v) = |c| * norm3 v := by
  unfold norm3 normSq3
  have h1 : (c • v) ⬝ᵥ (c • v) = c ^ 2 * (v ⬝ᵥ v) := by
    simp [dotProduct, sq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [h1, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

lemma dotProduct_abs_le_norm3 (u v : Fin 3 → ℝ) : |u ⬝ᵥ v| ≤ norm3 u * norm3 v := by
  have hcs : (u ⬝ᵥ v) ^ 2 ≤ normSq3 u * normSq3 v := by
    unfold normSq3 dotProduct
    simpa [sq] using Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3)) u v
  have hnn : 0 ≤ norm3 u * norm3 v := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hsq : |u ⬝ᵥ v| ^ 2 ≤ (norm3 u * norm3 v) ^ 2 := by
    rw [sq_abs, mul_pow, norm3_sq, norm3_sq]
    exact hcs
  nlinarith [abs_nonneg (u ⬝ᵥ v)]

lemma orth_mulVec_dotProduct {Q : Matrix (Fin 3) (Fin 3) ℝ} (hQ : Qᵀ * Q = 1)
    (u v : Fin 3 → ℝ) : (Q *ᵥ u) ⬝ᵥ (Q *ᵥ v) = u ⬝ᵥ v := by
  rw [← vecMul_transpose, ← dotProduct_mulVec, mulVec_mulVec, hQ, one_mulVec]

lemma orth_mul_transpose {Q : Matrix (Fin 3) (Fin 3) ℝ} (hQ : Qᵀ * Q = 1) :
    Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ

/-! ### 1. Core Centroid & Centered `3 × 3` Covariance -/

/-- Centroid of `k` core atoms in `ℝ³`. -/
noncomputable def coreMean {k : ℕ} (r : Fin k → Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun a => (1 / (k : ℝ)) * ∑ i : Fin k, r i a

/-- Centered `3 × 3` core covariance matrix
`Σ_S = (1 / k) ∑_{i : Fin k} (r i - r̄)(r i - r̄)ᵀ`. -/
noncomputable def coreCov {k : ℕ} (r : Fin k → Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  fun a b =>
    (1 / (k : ℝ)) * ∑ i : Fin k, (r i a - coreMean r a) * (r i b - coreMean r b)

/-- Theorem 1 (`coreCov_translation_perm`):
Centered core covariance is invariant under rigid translation `r ↦ r + t` (for `k ≠ 0`)
and under any atom reindexing `σ ∈ Perm (Fin k)`. -/
theorem coreCov_translation_perm {k : ℕ} (hk : k ≠ 0) (r : Fin k → Fin 3 → ℝ)
    (t : Fin 3 → ℝ) (σ : Equiv.Perm (Fin k)) :
    coreCov (fun i => r (σ i) + t) = coreCov r := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  have hmean : coreMean (fun i => r (σ i) + t) = coreMean r + t := by
    funext a
    simp only [coreMean, Pi.add_apply]
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [Equiv.sum_comp σ (fun i => r i a)]
    field_simp [hkR]
  ext a b
  simp only [coreCov, hmean, Pi.add_apply]
  have hsub : ∀ i : Fin k,
      (r (σ i) a + t a - (coreMean r a + t a)) * (r (σ i) b + t b - (coreMean r b + t b)) =
      (r (σ i) a - coreMean r a) * (r (σ i) b - coreMean r b) := fun i => by ring
  simp_rw [hsub]
  rw [Equiv.sum_comp σ (fun i => (r i a - coreMean r a) * (r i b - coreMean r b))]

/-- Theorem 2 (`coreCov_orth_conjugation`):
Under any linear (in particular orthogonal) map `Q : Matrix (Fin 3) (Fin 3) ℝ`,
the centered covariance transforms as `Σ_{Q r} = Q * Σ_r * Qᵀ`. -/
theorem coreCov_orth_conjugation {k : ℕ} (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (r : Fin k → Fin 3 → ℝ) :
    coreCov (fun i => Q *ᵥ r i) = Q * coreCov r * Qᵀ := by
  have hmean : coreMean (fun i => Q *ᵥ r i) = Q *ᵥ coreMean r := by
    funext a
    simp only [coreMean, mulVec, dotProduct]
    rw [Finset.mul_sum]
    calc ∑ i : Fin k, (1 / (k : ℝ)) * ∑ j : Fin 3, Q a j * r i j
        = ∑ i : Fin k, ∑ j : Fin 3, (1 / (k : ℝ)) * (Q a j * r i j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
      _ = ∑ j : Fin 3, ∑ i : Fin k, (1 / (k : ℝ)) * (Q a j * r i j) := Finset.sum_comm
      _ = ∑ j : Fin 3, Q a j * ((1 / (k : ℝ)) * ∑ i : Fin k, r i j) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => by ring
  have hdiff : ∀ (i : Fin k) (a : Fin 3),
      (Q *ᵥ r i) a - coreMean (fun j => Q *ᵥ r j) a =
      ∑ c : Fin 3, Q a c * (r i c - coreMean r c) := by
    intro i a
    rw [hmean]
    simp only [mulVec, dotProduct, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c _ => by ring
  ext a b
  simp only [coreCov, hdiff, Matrix.mul_apply, transpose_apply]
  have hstep :
      (1 / (k : ℝ)) * ∑ i : Fin k,
        (∑ c : Fin 3, Q a c * (r i c - coreMean r c)) *
        (∑ d : Fin 3, Q b d * (r i d - coreMean r d)) =
      ∑ d : Fin 3, (∑ c : Fin 3, Q a c *
        ((1 / (k : ℝ)) * ∑ i : Fin k, (r i c - coreMean r c) * (r i d - coreMean r d))) *
        Q b d := by
    calc (1 / (k : ℝ)) * ∑ i : Fin k,
          (∑ c : Fin 3, Q a c * (r i c - coreMean r c)) *
          (∑ d : Fin 3, Q b d * (r i d - coreMean r d))
        = ∑ i : Fin k, ∑ c : Fin 3, ∑ d : Fin 3,
            (1 / (k : ℝ)) * (Q a c * (r i c - coreMean r c) * (Q b d * (r i d - coreMean r d))) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp_rw [Finset.sum_mul, Finset.mul_sum]
      _ = ∑ c : Fin 3, ∑ i : Fin k, ∑ d : Fin 3,
            (1 / (k : ℝ)) * (Q a c * (r i c - coreMean r c) * (Q b d * (r i d - coreMean r d))) :=
            Finset.sum_comm
      _ = ∑ c : Fin 3, ∑ d : Fin 3, ∑ i : Fin k,
            (1 / (k : ℝ)) * (Q a c * (r i c - coreMean r c) * (Q b d * (r i d - coreMean r d))) := by
            refine Finset.sum_congr rfl fun c _ => Finset.sum_comm
      _ = ∑ d : Fin 3, ∑ c : Fin 3, ∑ i : Fin k,
            (1 / (k : ℝ)) * (Q a c * (r i c - coreMean r c) * (Q b d * (r i d - coreMean r d))) :=
            Finset.sum_comm
      _ = ∑ d : Fin 3, (∑ c : Fin 3, Q a c *
            ((1 / (k : ℝ)) * ∑ i : Fin k, (r i c - coreMean r c) * (r i d - coreMean r d))) *
            Q b d := by
            refine Finset.sum_congr rfl fun d _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun c _ => ?_
            simp_rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
  exact hstep

/-- Theorem 3 (`coreCov_posSemidef`):
The centered covariance matrix `coreCov r` is symmetric (`(coreCov r)ᵀ = coreCov r`)
and positive semidefinite (`∀ x, 0 ≤ x ⬝ᵥ (coreCov r *ᵥ x)`). -/
theorem coreCov_posSemidef {k : ℕ} (r : Fin k → Fin 3 → ℝ) :
    (coreCov r)ᵀ = coreCov r ∧ ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (coreCov r *ᵥ x) := by
  constructor
  · ext a b
    simp only [transpose_apply, coreCov]
    congr 1
    refine Finset.sum_congr rfl fun i _ => mul_comm _ _
  · intro x
    have hq : x ⬝ᵥ (coreCov r *ᵥ x) =
        (1 / (k : ℝ)) * ∑ i : Fin k, (∑ a : Fin 3, x a * (r i a - coreMean r a)) ^ 2 := by
      simp only [dotProduct, mulVec, coreCov]
      calc ∑ a : Fin 3, x a * ∑ b : Fin 3,
            ((1 / (k : ℝ)) * ∑ i : Fin k, (r i a - coreMean r a) * (r i b - coreMean r b)) * x b
          = ∑ a : Fin 3, ∑ b : Fin 3, ∑ i : Fin k,
              (1 / (k : ℝ)) * (x a * (r i a - coreMean r a) * (x b * (r i b - coreMean r b))) := by
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun b _ => ?_
              rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = ∑ a : Fin 3, ∑ i : Fin k, ∑ b : Fin 3,
              (1 / (k : ℝ)) * (x a * (r i a - coreMean r a) * (x b * (r i b - coreMean r b))) := by
              refine Finset.sum_congr rfl fun a _ => Finset.sum_comm
        _ = ∑ i : Fin k, ∑ a : Fin 3, ∑ b : Fin 3,
              (1 / (k : ℝ)) * (x a * (r i a - coreMean r a) * (x b * (r i b - coreMean r b))) :=
              Finset.sum_comm
        _ = (1 / (k : ℝ)) * ∑ i : Fin k, (∑ a : Fin 3, x a * (r i a - coreMean r a)) ^ 2 := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => ?_
              simp_rw [sq, Finset.sum_mul, Finset.mul_sum]
    rw [hq]
    refine mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => sq_nonneg _)

/-! ### 2. Shifted Covariance & Resolvent Positive Definiteness -/

/-- Shifted covariance `A(Σ, τ) = Σ + τ • I`. -/
def shiftedCov (S : Matrix (Fin 3) (Fin 3) ℝ) (τ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  S + τ • (1 : Matrix (Fin 3) (Fin 3) ℝ)

/-- Theorem 4 (`shiftedCov_posDef`):
For symmetric positive-semidefinite `Σ` and `τ > 0`, `A = Σ + τ I` is symmetric,
strictly positive definite (`∀ x ≠ 0, 0 < x ⬝ᵥ (A *ᵥ x)`), invertible (`IsUnit A.det`),
and its inverse `A⁻¹` is symmetric and strictly positive definite. -/
theorem shiftedCov_posDef {S : Matrix (Fin 3) (Fin 3) ℝ} {τ : ℝ}
    (hSym : Sᵀ = S) (hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (S *ᵥ x)) (hτ : 0 < τ) :
    let A := shiftedCov S τ
    Aᵀ = A ∧
    (∀ x : Fin 3 → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (A *ᵥ x)) ∧
    IsUnit A.det ∧
    A⁻¹ * A = 1 ∧ A * A⁻¹ = 1 ∧
    A⁻¹ᵀ = A⁻¹ ∧
    (∀ x : Fin 3 → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (A⁻¹ *ᵥ x)) := by
  intro A
  have hAsym : Aᵀ = A := by
    simp [A, shiftedCov, transpose_add, transpose_smul, transpose_one, hSym]
  have hApd : ∀ x : Fin 3 → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (A *ᵥ x) := by
    intro x hx
    have h1 : x ⬝ᵥ (A *ᵥ x) = x ⬝ᵥ (S *ᵥ x) + τ * normSq3 x := by
      simp [A, shiftedCov, add_mulVec, smul_mulVec, one_mulVec, dotProduct_add,
        dotProduct_smul, normSq3]
    rw [h1]
    have h2 := hPSD x
    have h3 : 0 < τ * normSq3 x := mul_pos hτ (normSq3_pos_of_ne_zero hx)
    linarith
  have hker : ∀ x : Fin 3 → ℝ, A *ᵥ x = 0 → x = 0 := by
    intro x hx
    by_contra hne
    have hpos := hApd x hne
    rw [hx, dotProduct_zero] at hpos
    exact lt_irrefl 0 hpos
  have hinj : Function.Injective A.mulVecLin := by
    rw [← LinearMap.ker_eq_bot, Submodule.eq_bot_iff]
    intro x hx
    exact hker x hx
  have hunit : IsUnit A.det := by
    have hbi : Function.Bijective (Matrix.toLin' A) :=
      ⟨hinj, LinearMap.injective_iff_surjective.mp hinj⟩
    have hmul : (Matrix.toLin' A).det ≠ 0 := by
      have h1 : (LinearEquiv.ofBijective (Matrix.toLin' A) hbi : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)) =
          Matrix.toLin' A := rfl
      rw [← h1, ← LinearEquiv.coe_det]
      exact Units.ne_zero _
    rw [LinearMap.det_toLin'] at hmul
    exact isUnit_iff_ne_zero.mpr hmul
  have hLA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hunit
  have hRA : A * A⁻¹ = 1 := Matrix.mul_nonsing_inv A hunit
  have hAinvSym : A⁻¹ᵀ = A⁻¹ := by
    calc A⁻¹ᵀ = A⁻¹ᵀ * (A * A⁻¹) := by rw [hRA, Matrix.mul_one]
      _ = (A⁻¹ᵀ * Aᵀ) * A⁻¹ := by rw [hAsym, Matrix.mul_assoc]
      _ = (A * A⁻¹)ᵀ * A⁻¹ := by rw [← Matrix.transpose_mul]
      _ = A⁻¹ := by rw [hRA, Matrix.transpose_one, Matrix.one_mul]
  have hAinvPD : ∀ x : Fin 3 → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (A⁻¹ *ᵥ x) := by
    intro x hx
    set y := A⁻¹ *ᵥ x
    have hyne : y ≠ 0 := by
      intro hy0
      have hAy : A *ᵥ y = x := by rw [mulVec_mulVec, hRA, one_mulVec]
      rw [hy0, mulVec_zero] at hAy
      exact hx hAy.symm
    have heq : x ⬝ᵥ (A⁻¹ *ᵥ x) = y ⬝ᵥ (A *ᵥ y) := by
      have hxA : x = A *ᵥ y := by rw [mulVec_mulVec, hRA, one_mulVec]
      change x ⬝ᵥ y = y ⬝ᵥ (A *ᵥ y)
      rw [hxA, dotProduct_comm]
    rw [heq]
    exact hApd y hyne
  exact ⟨hAsym, hApd, hunit, hLA, hRA, hAinvSym, hAinvPD⟩

/-- Resolvent normal projector of order `p`: `P_⊥^{(p)}(Σ, τ) = (τ • (Σ + τ I)⁻¹)^p`. -/
noncomputable def normalResolvent (S : Matrix (Fin 3) (Fin 3) ℝ) (τ : ℝ) (p : ℕ) :
    Matrix (Fin 3) (Fin 3) ℝ :=
  (τ • (shiftedCov S τ)⁻¹) ^ p

/-- Theorem 5 (`normalResolvent_eigen_action`):
If `Σ *ᵥ v = λ • v` with `λ ≥ 0` and `τ > 0` (on symmetric PSD `Σ`), then
`normalResolvent Σ τ p *ᵥ v = (τ / (λ + τ))^p • v`. -/
theorem normalResolvent_eigen_action {S : Matrix (Fin 3) (Fin 3) ℝ} {τ l : ℝ}
    (hSym : Sᵀ = S) (hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (S *ᵥ x))
    (hτ : 0 < τ) (hl : 0 ≤ l) {v : Fin 3 → ℝ} (hv : S *ᵥ v = l • v) (p : ℕ) :
    normalResolvent S τ p *ᵥ v = (τ / (l + τ)) ^ p • v := by
  have hPD := shiftedCov_posDef hSym hPSD hτ
  have hLA : (shiftedCov S τ)⁻¹ * shiftedCov S τ = 1 := hPD.2.2.2.1
  have hlt : 0 < l + τ := by linarith
  have hA : shiftedCov S τ *ᵥ v = (l + τ) • v := by
    simp [shiftedCov, add_mulVec, smul_mulVec, one_mulVec, hv, add_smul]
  have hStep : (τ • (shiftedCov S τ)⁻¹) *ᵥ v = (τ / (l + τ)) • v := by
    have hinv : (shiftedCov S τ)⁻¹ *ᵥ v = (l + τ)⁻¹ • v := by
      have h1 : (shiftedCov S τ)⁻¹ *ᵥ (shiftedCov S τ *ᵥ v) = v := by
        rw [mulVec_mulVec, hLA, one_mulVec]
      rw [hA, mulVec_smul] at h1
      have h2 := congrArg (fun z => (l + τ)⁻¹ • z) h1
      simpa [smul_smul, inv_mul_cancel₀ hlt.ne'] using h2
    rw [smul_mulVec, hinv, smul_smul, div_eq_mul_inv]
  unfold normalResolvent
  induction p with
  | zero => simp
  | succ n ih =>
    rw [pow_succ', ← mulVec_mulVec, ih, mulVec_smul, hStep, smul_smul, pow_succ', mul_comm]

/-- Linear-solve vector `b(Σ, τ, u) = (Σ + τ I)⁻¹ *ᵥ u`. -/
noncomputable def resolventVec (S : Matrix (Fin 3) (Fin 3) ℝ) (τ : ℝ) (u : Fin 3 → ℝ) :
    Fin 3 → ℝ :=
  (shiftedCov S τ)⁻¹ *ᵥ u

/-- Normalized `p = 2` resolvent normal-bundle cosine
`κ_⊥(Σ, τ, u, v) = (b_u ⬝ᵥ b_v) / (‖b_u‖ * ‖b_v‖)`. -/
noncomputable def normalKappa (S : Matrix (Fin 3) (Fin 3) ℝ) (τ : ℝ)
    (u v : Fin 3 → ℝ) : ℝ :=
  (resolventVec S τ u ⬝ᵥ resolventVec S τ v) /
    (norm3 (resolventVec S τ u) * norm3 (resolventVec S τ v))

/-- Theorem 6 (`normalResolvent2_gram`):
For symmetric PSD `Σ` and `τ > 0`, the `p = 2` resolvent bilinear form satisfies
`u ⬝ᵥ (P_⊥^{(2)} *ᵥ v) = τ² * (b_u ⬝ᵥ b_v)`, hence normalizing the `p = 2` bilinear form
yields identically `normalKappa Σ τ u v`. -/
theorem normalResolvent2_gram {S : Matrix (Fin 3) (Fin 3) ℝ} {τ : ℝ}
    (hSym : Sᵀ = S) (hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (S *ᵥ x)) (hτ : 0 < τ)
    (u v : Fin 3 → ℝ) :
    u ⬝ᵥ (normalResolvent S τ 2 *ᵥ v) = τ ^ 2 * (resolventVec S τ u ⬝ᵥ resolventVec S τ v) := by
  have hPD := shiftedCov_posDef hSym hPSD hτ
  have hAinvSym : (shiftedCov S τ)⁻¹ᵀ = (shiftedCov S τ)⁻¹ := hPD.2.2.2.2.2.1
  unfold normalResolvent resolventVec
  rw [pow_two, smul_mul, mul_smul_comm, smul_smul, ← sq, smul_mulVec, dotProduct_smul,
    smul_eq_mul, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, hAinvSym]

/-- Theorem 7 (`normalKappa_bounded`):
For nonzero attachment vectors `u, v ≠ 0`, `‖b_u‖ > 0`, `‖b_v‖ > 0`, and
`-1 ≤ normalKappa Σ τ u v ≤ 1`. -/
theorem normalKappa_bounded {S : Matrix (Fin 3) (Fin 3) ℝ} {τ : ℝ}
    (hSym : Sᵀ = S) (hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (S *ᵥ x)) (hτ : 0 < τ)
    {u v : Fin 3 → ℝ} (hu : u ≠ 0) (hv : v ≠ 0) :
    0 < norm3 (resolventVec S τ u) ∧
    0 < norm3 (resolventVec S τ v) ∧
    -1 ≤ normalKappa S τ u v ∧ normalKappa S τ u v ≤ 1 := by
  have hPD := shiftedCov_posDef hSym hPSD hτ
  have hRA : shiftedCov S τ * (shiftedCov S τ)⁻¹ = 1 := hPD.2.2.2.2.1
  have hbu_ne : resolventVec S τ u ≠ 0 := by
    intro h0
    have h1 : shiftedCov S τ *ᵥ resolventVec S τ u = u := by
      unfold resolventVec; rw [mulVec_mulVec, hRA, one_mulVec]
    rw [h0, mulVec_zero] at h1
    exact hu h1.symm
  have hbv_ne : resolventVec S τ v ≠ 0 := by
    intro h0
    have h1 : shiftedCov S τ *ᵥ resolventVec S τ v = v := by
      unfold resolventVec; rw [mulVec_mulVec, hRA, one_mulVec]
    rw [h0, mulVec_zero] at h1
    exact hv h1.symm
  have hnu := norm3_pos_of_ne_zero hbu_ne
  have hnv := norm3_pos_of_ne_zero hbv_ne
  have hden : 0 < norm3 (resolventVec S τ u) * norm3 (resolventVec S τ v) := mul_pos hnu hnv
  have hcs := dotProduct_abs_le_norm3 (resolventVec S τ u) (resolventVec S τ v)
  have hbound : |normalKappa S τ u v| ≤ 1 := by
    unfold normalKappa
    rw [abs_div, abs_of_pos hden, div_le_one hden]
    exact hcs
  exact ⟨hnu, hnv, (abs_le.mp hbound).1, (abs_le.mp hbound).2⟩

/-- Helper: orthogonal conjugation commutes with `resolventVec`. -/
lemma resolventVec_orth {S : Matrix (Fin 3) (Fin 3) ℝ} {τ : ℝ}
    {Q : Matrix (Fin 3) (Fin 3) ℝ} (hQ : Qᵀ * Q = 1)
    (hSym : Sᵀ = S) (hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (S *ᵥ x)) (hτ : 0 < τ)
    (u : Fin 3 → ℝ) :
    resolventVec (Q * S * Qᵀ) τ (Q *ᵥ u) = Q *ᵥ resolventVec S τ u := by
  have hQQ : Q * Qᵀ = 1 := orth_mul_transpose hQ
  have hPD := shiftedCov_posDef hSym hPSD hτ
  have hLA : (shiftedCov S τ)⁻¹ * shiftedCov S τ = 1 := hPD.2.2.2.1
  have hRA : shiftedCov S τ * (shiftedCov S τ)⁻¹ = 1 := hPD.2.2.2.2.1
  have hAconj : shiftedCov (Q * S * Qᵀ) τ = Q * shiftedCov S τ * Qᵀ := by
    simp [shiftedCov, Matrix.mul_add, Matrix.add_mul, hQQ]
  have hSymQ : (Q * S * Qᵀ)ᵀ = Q * S * Qᵀ := by
    simp [Matrix.transpose_mul, hSym, Matrix.mul_assoc]
  have hPSDQ : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ ((Q * S * Qᵀ) *ᵥ x) := by
    intro x
    have h1 : x ⬝ᵥ ((Q * S * Qᵀ) *ᵥ x) = (Qᵀ *ᵥ x) ⬝ᵥ (S *ᵥ (Qᵀ *ᵥ x)) := by
      rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
    rw [h1]
    exact hPSD (Qᵀ *ᵥ x)
  have hPDQ := shiftedCov_posDef hSymQ hPSDQ hτ
  have hInvEq : (shiftedCov (Q * S * Qᵀ) τ)⁻¹ = Q * (shiftedCov S τ)⁻¹ * Qᵀ := by
    set B := shiftedCov (Q * S * Qᵀ) τ
    have hmul : B * (Q * (shiftedCov S τ)⁻¹ * Qᵀ) = 1 := by
      have hB : B = Q * shiftedCov S τ * Qᵀ := hAconj
      rw [hB]
      calc (Q * shiftedCov S τ * Qᵀ) * (Q * (shiftedCov S τ)⁻¹ * Qᵀ)
          = Q * shiftedCov S τ * (Qᵀ * Q) * (shiftedCov S τ)⁻¹ * Qᵀ := by
            simp only [Matrix.mul_assoc]
        _ = Q * (shiftedCov S τ * (shiftedCov S τ)⁻¹) * Qᵀ := by
            rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * Qᵀ := by rw [hRA, Matrix.mul_one]
        _ = 1 := hQQ
    have hLB : B⁻¹ * B = 1 := hPDQ.2.2.2.1
    calc B⁻¹ = B⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = B⁻¹ * (B * (Q * (shiftedCov S τ)⁻¹ * Qᵀ)) := by rw [hmul]
      _ = (B⁻¹ * B) * (Q * (shiftedCov S τ)⁻¹ * Qᵀ) := (Matrix.mul_assoc B⁻¹ B _).symm
      _ = Q * (shiftedCov S τ)⁻¹ * Qᵀ := by rw [hLB, Matrix.one_mul]
  unfold resolventVec
  rw [hInvEq, ← mulVec_mulVec, ← mulVec_mulVec]
  congr 1; congr 1
  rw [mulVec_mulVec, hQ, one_mulVec]

/-- Theorem 8 (`normalKappa_e3_exchange`):
`normalKappa` is strictly invariant under all of `E(3)` (translation, proper rotations,
improper reflections `Q ∈ O(3)`), core atom permutations `σ`, and attachment exchange
`(u, v) ↔ (v, u)`; moreover, flipping one attachment `v ↦ -v` strictly negates `κ_⊥`. -/
theorem normalKappa_e3_exchange {k : ℕ} (hk : k ≠ 0) (r : Fin k → Fin 3 → ℝ)
    (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Qᵀ * Q = 1) (t : Fin 3 → ℝ)
    (σ : Equiv.Perm (Fin k)) (τ : ℝ) (hτ : 0 < τ) (u v : Fin 3 → ℝ) :
    normalKappa (coreCov (fun i => Q *ᵥ r (σ i) + t)) τ (Q *ᵥ u) (Q *ᵥ v) =
      normalKappa (coreCov r) τ u v ∧
    normalKappa (coreCov r) τ v u = normalKappa (coreCov r) τ u v ∧
    normalKappa (coreCov r) τ u (-v) = -normalKappa (coreCov r) τ u v := by
  have hcov : coreCov (fun i => Q *ᵥ r (σ i) + t) = Q * coreCov r * Qᵀ := by
    have h1 := coreCov_translation_perm hk (fun i => Q *ᵥ r i) t σ
    rw [h1, coreCov_orth_conjugation]
  have hPSD := coreCov_posSemidef r
  refine ⟨?_, ?_, ?_⟩
  · unfold normalKappa
    rw [hcov, resolventVec_orth hQ hPSD.1 hPSD.2 hτ u, resolventVec_orth hQ hPSD.1 hPSD.2 hτ v]
    have hdot := orth_mulVec_dotProduct hQ (resolventVec (coreCov r) τ u)
      (resolventVec (coreCov r) τ v)
    have hnu : norm3 (Q *ᵥ resolventVec (coreCov r) τ u) = norm3 (resolventVec (coreCov r) τ u) := by
      unfold norm3 normSq3
      rw [orth_mulVec_dotProduct hQ]
    have hnv : norm3 (Q *ᵥ resolventVec (coreCov r) τ v) = norm3 (resolventVec (coreCov r) τ v) := by
      unfold norm3 normSq3
      rw [orth_mulVec_dotProduct hQ]
    rw [hdot, hnu, hnv]
  · unfold normalKappa
    rw [dotProduct_comm, mul_comm (norm3 (resolventVec (coreCov r) τ v))]
  · unfold normalKappa resolventVec
    rw [mulVec_neg, dotProduct_neg, neg_div]
    have hn : norm3 (-((shiftedCov (coreCov r) τ)⁻¹ *ᵥ v)) =
        norm3 ((shiftedCov (coreCov r) τ)⁻¹ *ᵥ v) := by
      unfold norm3 normSq3
      simp [dotProduct_neg, neg_dotProduct]
    rw [hn]

/-- Theorem 9 (`normalKappa_scale_covariant`):
Scaling core coordinates by `s > 0` and `τ` by `s²` (and scaling attachment vectors `u, v`
by any positive `α, β > 0`) preserves `normalKappa` identically. -/
theorem normalKappa_scale_covariant {k : ℕ} (r : Fin k → Fin 3 → ℝ)
    {s τ α β : ℝ} (hs : 0 < s) (hτ : 0 < τ) (hα : 0 < α) (hβ : 0 < β)
    (u v : Fin 3 → ℝ) :
    normalKappa (coreCov (fun i => s • r i)) (s ^ 2 * τ) (α • u) (β • v) =
      normalKappa (coreCov r) τ u v := by
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have hcov : coreCov (fun i => s • r i) = s ^ 2 • coreCov r := by
    have hmean : coreMean (fun i => s • r i) = s • coreMean r := by
      funext a
      simp only [coreMean, Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum]
      ring
    ext a b
    simp only [coreCov, hmean, Pi.smul_apply, smul_eq_mul, Matrix.smul_apply]
    have hterm : ∀ i : Fin k,
        (s * r i a - s * coreMean r a) * (s * r i b - s * coreMean r b) =
        s ^ 2 * ((r i a - coreMean r a) * (r i b - coreMean r b)) := fun i => by ring
    simp_rw [hterm, ← Finset.mul_sum]
    ring
  have hPSD := coreCov_posSemidef r
  have hPD := shiftedCov_posDef hPSD.1 hPSD.2 hτ
  have hAscale : shiftedCov (s ^ 2 • coreCov r) (s ^ 2 * τ) = s ^ 2 • shiftedCov (coreCov r) τ := by
    simp [shiftedCov, smul_add, smul_smul]
  have hInvScale : (shiftedCov (s ^ 2 • coreCov r) (s ^ 2 * τ))⁻¹ =
      (s ^ 2)⁻¹ • (shiftedCov (coreCov r) τ)⁻¹ := by
    rw [hAscale]
    have hmul : (s ^ 2 • shiftedCov (coreCov r) τ) *
        ((s ^ 2)⁻¹ • (shiftedCov (coreCov r) τ)⁻¹) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs2.ne', one_smul,
        hPD.2.2.2.2.1]
    have hPD2 := shiftedCov_posDef (S := s ^ 2 • coreCov r) (τ := s ^ 2 * τ)
      (by rw [Matrix.transpose_smul, hPSD.1])
      (fun x => by rw [smul_mulVec, dotProduct_smul, smul_eq_mul]; exact mul_nonneg hs2.le (hPSD.2 x))
      (mul_pos hs2 hτ)
    rw [hAscale] at hPD2
    calc (s ^ 2 • shiftedCov (coreCov r) τ)⁻¹
        = (s ^ 2 • shiftedCov (coreCov r) τ)⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = (s ^ 2 • shiftedCov (coreCov r) τ)⁻¹ *
            ((s ^ 2 • shiftedCov (coreCov r) τ) * ((s ^ 2)⁻¹ • (shiftedCov (coreCov r) τ)⁻¹)) := by
            rw [hmul]
      _ = ((s ^ 2 • shiftedCov (coreCov r) τ)⁻¹ * (s ^ 2 • shiftedCov (coreCov r) τ)) *
            ((s ^ 2)⁻¹ • (shiftedCov (coreCov r) τ)⁻¹) := by rw [Matrix.mul_assoc]
      _ = (s ^ 2)⁻¹ • (shiftedCov (coreCov r) τ)⁻¹ := by rw [hPD2.2.2.2.1, Matrix.one_mul]
  have hbu : resolventVec (coreCov (fun i => s • r i)) (s ^ 2 * τ) (α • u) =
      ((s ^ 2)⁻¹ * α) • resolventVec (coreCov r) τ u := by
    unfold resolventVec
    rw [hcov, hInvScale, smul_mulVec, mulVec_smul, smul_smul]
  have hbv : resolventVec (coreCov (fun i => s • r i)) (s ^ 2 * τ) (β • v) =
      ((s ^ 2)⁻¹ * β) • resolventVec (coreCov r) τ v := by
    unfold resolventVec
    rw [hcov, hInvScale, smul_mulVec, mulVec_smul, smul_smul]
  have hc1 : 0 < (s ^ 2)⁻¹ * α := mul_pos (inv_pos.mpr hs2) hα
  have hc2 : 0 < (s ^ 2)⁻¹ * β := mul_pos (inv_pos.mpr hs2) hβ
  unfold normalKappa
  rw [hbu, hbv, smul_dotProduct, dotProduct_smul, norm3_smul, norm3_smul,
    abs_of_pos hc1, abs_of_pos hc2]
  simp only [smul_eq_mul]
  have hc12 : ((s ^ 2)⁻¹ * α) * ((s ^ 2)⁻¹ * β) ≠ 0 := (mul_pos hc1 hc2).ne'
  calc (s ^ 2)⁻¹ * α * ((s ^ 2)⁻¹ * β * (resolventVec (coreCov r) τ u ⬝ᵥ resolventVec (coreCov r) τ v)) /
        ((s ^ 2)⁻¹ * α * norm3 (resolventVec (coreCov r) τ u) *
          ((s ^ 2)⁻¹ * β * norm3 (resolventVec (coreCov r) τ v)))
      = (((s ^ 2)⁻¹ * α) * ((s ^ 2)⁻¹ * β) * (resolventVec (coreCov r) τ u ⬝ᵥ resolventVec (coreCov r) τ v)) /
        (((s ^ 2)⁻¹ * α) * ((s ^ 2)⁻¹ * β) * (norm3 (resolventVec (coreCov r) τ u) * norm3 (resolventVec (coreCov r) τ v))) := by
          ring
    _ = (resolventVec (coreCov r) τ u ⬝ᵥ resolventVec (coreCov r) τ v) /
        (norm3 (resolventVec (coreCov r) τ u) * norm3 (resolventVec (coreCov r) τ v)) :=
        mul_div_mul_left _ _ hc12

/-! ### 3. Spectral Representation, Exact Asymptotic Limits & Finite-Puckering Guarantee -/

/-- Eigenbasis resolvent cosine for diagonal eigenvalues `l : Fin 3 → ℝ` and
eigenbasis coordinates `u v : Fin 3 → ℝ`. By `normalKappa_e3_exchange`, for any symmetric
matrix `Σ = Q * diagonal l * Qᵀ`, `normalKappa Σ τ (Q *ᵥ u) (Q *ᵥ v) = diagKappa l τ u v`. -/
noncomputable def diagKappa (l : Fin 3 → ℝ) (τ : ℝ) (u v : Fin 3 → ℝ) : ℝ :=
  normalKappa (diagonal l) τ u v

lemma shiftedCov_diagonal_inv {l : Fin 3 → ℝ} {τ : ℝ}
    (hl : ∀ i, 0 ≤ l i) (hτ : 0 < τ) :
    (shiftedCov (diagonal l) τ)⁻¹ = diagonal (fun i => (l i + τ)⁻¹) := by
  have hA : shiftedCov (diagonal l) τ = diagonal (fun i => l i + τ) := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp [shiftedCov]
    · simp [shiftedCov, hij]
  have hSym : (diagonal l)ᵀ = diagonal l := by simp
  have hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (diagonal l *ᵥ x) := by
    intro x
    simp only [dotProduct, mulVec_diagonal]
    exact Finset.sum_nonneg fun i _ => by
      have : x i * (l i * x i) = l i * (x i) ^ 2 := by ring
      rw [this]; exact mul_nonneg (hl i) (sq_nonneg _)
  have hPD := shiftedCov_posDef hSym hPSD hτ
  have hmul : shiftedCov (diagonal l) τ * diagonal (fun i => (l i + τ)⁻¹) = 1 := by
    rw [hA, diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij
      have hpos : 0 < l i + τ := by linarith [hl i]
      simp [mul_inv_cancel₀ hpos.ne']
    · simp [hij]
  calc (shiftedCov (diagonal l) τ)⁻¹
      = (shiftedCov (diagonal l) τ)⁻¹ * 1 := (Matrix.mul_one _).symm
    _ = (shiftedCov (diagonal l) τ)⁻¹ *
          (shiftedCov (diagonal l) τ * diagonal (fun i => (l i + τ)⁻¹)) := by rw [hmul]
    _ = ((shiftedCov (diagonal l) τ)⁻¹ * shiftedCov (diagonal l) τ) *
          diagonal (fun i => (l i + τ)⁻¹) := by rw [Matrix.mul_assoc]
    _ = diagonal (fun i => (l i + τ)⁻¹) := by rw [hPD.2.2.2.1, Matrix.one_mul]

lemma diagKappa_explicit {l : Fin 3 → ℝ} {τ : ℝ}
    (hl : ∀ i, 0 ≤ l i) (hτ : 0 < τ) (u v : Fin 3 → ℝ) :
    diagKappa l τ u v =
      (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i)) /
        (Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) *
         Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)) := by
  unfold diagKappa normalKappa resolventVec norm3 normSq3
  rw [shiftedCov_diagonal_inv hl hτ]
  simp only [mulVec_diagonal, dotProduct]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => by ring
  · congr 1 <;> (congr 1; refine Finset.sum_congr rfl fun i _ => by ring)

/-- Theorem 10 (`normalResolvent_nullspace_limit`):
As `τ ↓ 0`, for every eigenvalue `l ≥ 0` and exponent `p ≥ 1`, the resolvent factor
`(τ / (l + τ))^p` converges to `1` if `l = 0` (`ker Σ`) and to `0` if `l > 0`. -/
theorem normalResolvent_nullspace_limit (l : ℝ) (hl : 0 ≤ l) {p : ℕ} (hp : 1 ≤ p) :
    Tendsto (fun τ : ℝ => (τ / (l + τ)) ^ p) (𝓝[>] 0) (𝓝 (if l = 0 then (1 : ℝ) else 0)) := by
  by_cases hl0 : l = 0
  · subst hl0
    simp only [↓reduceIte, zero_add]
    refine Tendsto.congr' ?_ tendsto_const_nhds
    filter_upwards [self_mem_nhdsWithin] with τ (hτ : 0 < τ)
    rw [div_self hτ.ne', one_pow]
  · simp only [hl0, ↓reduceIte]
    have hlpos : 0 < l := lt_of_le_of_ne hl (Ne.symm hl0)
    have hbase : Tendsto (fun τ : ℝ => τ / (l + τ)) (𝓝[>] 0) (𝓝 (0 / (l + 0))) := by
      refine Tendsto.div (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id) ?_ ?_
      · exact tendsto_const_nhds.add (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id)
      · linarith
    have hpow := hbase.pow p
    simpa [zero_div, zero_pow (by omega : p ≠ 0)] using hpow

/-- Helper: `τ² * (l + τ)⁻² → 1` if `l = 0` and `0` if `l > 0` as `τ ↓ 0`. -/
lemma tau_sq_inv_sq_tendsto (l : ℝ) (hl : 0 ≤ l) :
    Tendsto (fun τ : ℝ => τ ^ 2 * (l + τ)⁻¹ ^ 2) (𝓝[>] 0) (𝓝 (if l = 0 then (1 : ℝ) else 0)) := by
  have h := normalResolvent_nullspace_limit l hl (p := 2) (by omega)
  refine h.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with τ _
  rw [div_eq_mul_inv, mul_pow]

/-- Theorem 11 (`alkene_transverse_limit`):
For a rank-1 linear core (`l = ![λ₀, 0, 0]`, `λ₀ > 0`) and nonzero transverse components
`u₁² + u₂² > 0`, `v₁² + v₂² > 0`, as `τ ↓ 0`, `diagKappa l τ u v` converges to the exact
transverse cosine `(u 1 * v 1 + u 2 * v 2) / (√(u 1² + u 2²) * √(v 1² + v 2²))`. -/
theorem alkene_transverse_limit {l0 : ℝ} (hl0 : 0 < l0) (u v : Fin 3 → ℝ)
    (hu : 0 < (u 1) ^ 2 + (u 2) ^ 2) (hv : 0 < (v 1) ^ 2 + (v 2) ^ 2) :
    Tendsto (fun τ : ℝ => diagKappa ![l0, 0, 0] τ u v) (𝓝[>] 0)
      (𝓝 ((u 1 * v 1 + u 2 * v 2) /
        (Real.sqrt ((u 1) ^ 2 + (u 2) ^ 2) * Real.sqrt ((v 1) ^ 2 + (v 2) ^ 2)))) := by
  set l : Fin 3 → ℝ := ![l0, 0, 0]
  have hl : ∀ i, 0 ≤ l i := fun i => by fin_cases i <;> simp [l, hl0.le]
  have h_eq : ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      diagKappa l τ u v =
      ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) + (u 1 * v 1 + u 2 * v 2)) /
        (Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2)) *
         Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2))) := by
    filter_upwards [self_mem_nhdsWithin] with τ (hτ : 0 < τ)
    rw [diagKappa_explicit hl hτ]
    have hτ2 : 0 < τ ^ 2 := sq_pos_of_pos hτ
    have hscale : ∀ a b : ℝ, a / b = (τ ^ 2 * a) / (τ ^ 2 * b) :=
      fun a b => (mul_div_mul_left a b hτ2.ne').symm
    rw [hscale]
    have hnum : τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i) =
        (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) + (u 1 * v 1 + u 2 * v 2) := by
      rw [Fin.sum_univ_three]
      simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        Matrix.head_cons, Matrix.tail_cons, zero_add]
      field_simp [hτ.ne']; ring
    have hsu : τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2)) := by
      calc τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2)
          = Real.sqrt (τ ^ 2) * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) := by
              rw [Real.sqrt_sq hτ.le]
        _ = Real.sqrt (τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) :=
              (Real.sqrt_mul (sq_nonneg τ) _).symm
        _ = Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2)) := by
              congr 1
              rw [Fin.sum_univ_three]
              simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
                Matrix.head_cons, Matrix.tail_cons, zero_add]
              field_simp [hτ.ne']; ring
    have hsv : τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2)) := by
      calc τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)
          = Real.sqrt (τ ^ 2) * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) := by
              rw [Real.sqrt_sq hτ.le]
        _ = Real.sqrt (τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) :=
              (Real.sqrt_mul (sq_nonneg τ) _).symm
        _ = Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2)) := by
              congr 1
              rw [Fin.sum_univ_three]
              simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
                Matrix.head_cons, Matrix.tail_cons, zero_add]
              field_simp [hτ.ne']; ring
    have hden : τ ^ 2 * (Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) *
          Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2)) *
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2)) := by
      rw [← hsu, ← hsv]; ring
    rw [hnum, hden]
  refine Tendsto.congr' (h_eq.mono fun _ h => h.symm) ?_
  have h0 : Tendsto (fun τ : ℝ => τ ^ 2 * (l0 + τ)⁻¹ ^ 2) (𝓝[>] 0) (𝓝 0) := by
    simpa [hl0.ne'] using tau_sq_inv_sq_tendsto l0 hl0.le
  have hnum_t : Tendsto
      (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) + (u 1 * v 1 + u 2 * v 2))
      (𝓝[>] 0) (𝓝 (u 1 * v 1 + u 2 * v 2)) := by
    simpa using (h0.mul_const (u 0 * v 0)).add tendsto_const_nhds
  have hdu_t : Tendsto
      (fun τ : ℝ => Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2)))
      (𝓝[>] 0) (𝓝 (Real.sqrt ((u 1) ^ 2 + (u 2) ^ 2))) := by
    have hinner : Tendsto
        (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 + ((u 1) ^ 2 + (u 2) ^ 2))
        (𝓝[>] 0) (𝓝 ((u 1) ^ 2 + (u 2) ^ 2)) := by
      simpa using (h0.mul_const ((u 0) ^ 2)).add tendsto_const_nhds
    exact (Real.continuous_sqrt.tendsto _).comp hinner
  have hdv_t : Tendsto
      (fun τ : ℝ => Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2)))
      (𝓝[>] 0) (𝓝 (Real.sqrt ((v 1) ^ 2 + (v 2) ^ 2))) := by
    have hinner : Tendsto
        (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 + ((v 1) ^ 2 + (v 2) ^ 2))
        (𝓝[>] 0) (𝓝 ((v 1) ^ 2 + (v 2) ^ 2)) := by
      simpa using (h0.mul_const ((v 0) ^ 2)).add tendsto_const_nhds
    exact (Real.continuous_sqrt.tendsto _).comp hinner
  have hden_ne : Real.sqrt ((u 1) ^ 2 + (u 2) ^ 2) * Real.sqrt ((v 1) ^ 2 + (v 2) ^ 2) ≠ 0 :=
    (mul_pos (Real.sqrt_pos.mpr hu) (Real.sqrt_pos.mpr hv)).ne'
  exact hnum_t.div (hdu_t.mul hdv_t) hden_ne

/-- Theorem 12 (`planar_ring_signed_limit`):
For a rank-2 planar ring core (`l = ![λ₀, λ₁, 0]`, `λ₀ > 0, λ₁ > 0`) and nonzero normal
components `u 2 ≠ 0, v 2 ≠ 0`, as `τ ↓ 0`, `diagKappa l τ u v` converges to
`(u 2 * v 2) / (|u 2| * |v 2|)` (`+1` if `u 2, v 2` share sign, `-1` if opposite). -/
theorem planar_ring_signed_limit {l0 l1 : ℝ} (hl0 : 0 < l0) (hl1 : 0 < l1)
    (u v : Fin 3 → ℝ) (hu : u 2 ≠ 0) (hv : v 2 ≠ 0) :
    Tendsto (fun τ : ℝ => diagKappa ![l0, l1, 0] τ u v) (𝓝[>] 0)
      (𝓝 ((u 2 * v 2) / (|u 2| * |v 2|))) := by
  set l : Fin 3 → ℝ := ![l0, l1, 0]
  have hl : ∀ i, 0 ≤ l i := fun i => by fin_cases i <;> simp [l, hl0.le, hl1.le]
  have h_eq : ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      diagKappa l τ u v =
      ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) + (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1 * v 1) +
        u 2 * v 2) /
        (Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2) *
         Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2)) := by
    filter_upwards [self_mem_nhdsWithin] with τ (hτ : 0 < τ)
    rw [diagKappa_explicit hl hτ]
    have hτ2 : 0 < τ ^ 2 := sq_pos_of_pos hτ
    have hscale : ∀ a b : ℝ, a / b = (τ ^ 2 * a) / (τ ^ 2 * b) :=
      fun a b => (mul_div_mul_left a b hτ2.ne').symm
    rw [hscale]
    have hnum : τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i) =
        (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) + (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1 * v 1) +
        u 2 * v 2 := by
      rw [Fin.sum_univ_three]
      simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        Matrix.head_cons, Matrix.tail_cons, zero_add]
      field_simp [hτ.ne']
    have hsu : τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2) := by
      calc τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2)
          = Real.sqrt (τ ^ 2) * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) := by
              rw [Real.sqrt_sq hτ.le]
        _ = Real.sqrt (τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) :=
              (Real.sqrt_mul (sq_nonneg τ) _).symm
        _ = Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
              (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2) := by
              congr 1
              rw [Fin.sum_univ_three]
              simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
                Matrix.head_cons, Matrix.tail_cons, zero_add]
              field_simp [hτ.ne']
    have hsv : τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2) := by
      calc τ * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)
          = Real.sqrt (τ ^ 2) * Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) := by
              rw [Real.sqrt_sq hτ.le]
        _ = Real.sqrt (τ ^ 2 * ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) :=
              (Real.sqrt_mul (sq_nonneg τ) _).symm
        _ = Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
              (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2) := by
              congr 1
              rw [Fin.sum_univ_three]
              simp only [l, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
                Matrix.head_cons, Matrix.tail_cons, zero_add]
              field_simp [hτ.ne']
    have hden : τ ^ 2 * (Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) *
          Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)) =
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2) *
        Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2) := by
      rw [← hsu, ← hsv]; ring
    rw [hnum, hden]
  refine Tendsto.congr' (h_eq.mono fun _ h => h.symm) ?_
  have h0 : Tendsto (fun τ : ℝ => τ ^ 2 * (l0 + τ)⁻¹ ^ 2) (𝓝[>] 0) (𝓝 0) := by
    simpa [hl0.ne'] using tau_sq_inv_sq_tendsto l0 hl0.le
  have h1 : Tendsto (fun τ : ℝ => τ ^ 2 * (l1 + τ)⁻¹ ^ 2) (𝓝[>] 0) (𝓝 0) := by
    simpa [hl1.ne'] using tau_sq_inv_sq_tendsto l1 hl1.le
  have hnum_t : Tendsto
      (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0 * v 0) +
        (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1 * v 1) + u 2 * v 2)
      (𝓝[>] 0) (𝓝 (u 2 * v 2)) := by
    simpa using ((h0.mul_const (u 0 * v 0)).add (h1.mul_const (u 1 * v 1))).add tendsto_const_nhds
  have hdu_t : Tendsto
      (fun τ : ℝ => Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
        (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2))
      (𝓝[>] 0) (𝓝 |u 2|) := by
    have hinner : Tendsto
        (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (u 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (u 1) ^ 2 + (u 2) ^ 2)
        (𝓝[>] 0) (𝓝 ((u 2) ^ 2)) := by
      simpa using ((h0.mul_const ((u 0) ^ 2)).add (h1.mul_const ((u 1) ^ 2))).add tendsto_const_nhds
    have hcomp := (Real.continuous_sqrt.tendsto ((u 2) ^ 2)).comp hinner
    rw [Real.sqrt_sq_eq_abs] at hcomp
    exact hcomp
  have hdv_t : Tendsto
      (fun τ : ℝ => Real.sqrt ((τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
        (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2))
      (𝓝[>] 0) (𝓝 |v 2|) := by
    have hinner : Tendsto
        (fun τ : ℝ => (τ ^ 2 * (l0 + τ)⁻¹ ^ 2) * (v 0) ^ 2 +
          (τ ^ 2 * (l1 + τ)⁻¹ ^ 2) * (v 1) ^ 2 + (v 2) ^ 2)
        (𝓝[>] 0) (𝓝 ((v 2) ^ 2)) := by
      simpa using ((h0.mul_const ((v 0) ^ 2)).add (h1.mul_const ((v 1) ^ 2))).add tendsto_const_nhds
    have hcomp := (Real.continuous_sqrt.tendsto ((v 2) ^ 2)).comp hinner
    rw [Real.sqrt_sq_eq_abs] at hcomp
    exact hcomp
  have hden_ne : |u 2| * |v 2| ≠ 0 := (mul_pos (abs_pos.mpr hu) (abs_pos.mpr hv)).ne'
  exact hnum_t.div (hdu_t.mul hdv_t) hden_ne

/-- Theorem 13 (`puckered_ring_sign_sufficient`):
**Finite-Puckering Sign Guarantee.** Let `λ₀ ≥ λ₁ ≥ λ₂ ≥ 0`, `τ > 0`, unit eigenbasis
vectors `u, v` (`u ⬝ᵥ u = 1`, `v ⬝ᵥ v = 1`), normal projections `a = u 2, b = v 2`, and
spectral-gap ratio `ρ = ((λ₂ + τ) / (λ₁ + τ))²`. Whenever
`|a * b| > ρ * √(1 - a²) * √(1 - b²)`, the resolvent score `diagKappa ![λ₀, λ₁, λ₂] τ u v`
has the **EXACT SAME STRICT SIGN** as `a * b`. -/
theorem puckered_ring_sign_sufficient {l0 l1 l2 τ : ℝ}
    (hl2 : 0 ≤ l2) (h12 : l2 ≤ l1) (h01 : l1 ≤ l0) (hτ : 0 < τ)
    {u v : Fin 3 → ℝ} (hu : normSq3 u = 1) (hv : normSq3 v = 1)
    (hsuff : ((l2 + τ) / (l1 + τ)) ^ 2 *
        Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2) < |u 2 * v 2|) :
    (0 < u 2 * v 2 → 0 < diagKappa ![l0, l1, l2] τ u v) ∧
    (u 2 * v 2 < 0 → diagKappa ![l0, l1, l2] τ u v < 0) := by
  set l : Fin 3 → ℝ := ![l0, l1, l2]
  have hl : ∀ i, 0 ≤ l i := fun i => by fin_cases i <;> simp [l] <;> linarith
  have hpos0 : 0 < l0 + τ := by linarith
  have hpos1 : 0 < l1 + τ := by linarith
  have hpos2 : 0 < l2 + τ := by linarith
  have hwu : (u 0) ^ 2 + (u 1) ^ 2 = 1 - (u 2) ^ 2 := by
    have h1 : (u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 = 1 := by
      simpa [normSq3, dotProduct, Fin.sum_univ_three, sq] using hu
    linarith
  have hwv : (v 0) ^ 2 + (v 1) ^ 2 = 1 - (v 2) ^ 2 := by
    have h1 : (v 0) ^ 2 + (v 1) ^ 2 + (v 2) ^ 2 = 1 := by
      simpa [normSq3, dotProduct, Fin.sum_univ_three, sq] using hv
    linarith
  set w0 : ℝ := ((l2 + τ) / (l0 + τ)) ^ 2
  set w1 : ℝ := ((l2 + τ) / (l1 + τ)) ^ 2
  have hw0_le : w0 ≤ w1 := by
    have hdiv : (l2 + τ) / (l0 + τ) ≤ (l2 + τ) / (l1 + τ) :=
      div_le_div_of_nonneg_left hpos2.le hpos1 (by linarith)
    exact sq_le_sq' (by nlinarith [div_pos hpos2 hpos0, div_pos hpos2 hpos1]) hdiv
  have hw0_nn : 0 ≤ w0 := sq_nonneg _
  have hw1_nn : 0 ≤ w1 := sq_nonneg _
  -- Bound the tangential contribution |w0 u0 v0 + w1 u1 v1| ≤ w1 √(1 - a²) √(1 - b²)
  have htang : |w0 * (u 0 * v 0) + w1 * (u 1 * v 1)| ≤
      w1 * Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2) := by
    have h1 : |w0 * (u 0 * v 0) + w1 * (u 1 * v 1)| ≤
        w0 * (|u 0| * |v 0|) + w1 * (|u 1| * |v 1|) := by
      calc |w0 * (u 0 * v 0) + w1 * (u 1 * v 1)|
          ≤ |w0 * (u 0 * v 0)| + |w1 * (u 1 * v 1)| := abs_add_le _ _
        _ = w0 * (|u 0| * |v 0|) + w1 * (|u 1| * |v 1|) := by
            rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg hw0_nn, abs_of_nonneg hw1_nn]
    have h2 : w0 * (|u 0| * |v 0|) + w1 * (|u 1| * |v 1|) ≤
        w1 * (|u 0| * |v 0| + |u 1| * |v 1|) := by
      have : w0 * (|u 0| * |v 0|) ≤ w1 * (|u 0| * |v 0|) :=
        mul_le_mul_of_nonneg_right hw0_le (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      linarith
    have h3 : |u 0| * |v 0| + |u 1| * |v 1| ≤
        Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2) := by
      have hcs2 : (|u 0| * |v 0| + |u 1| * |v 1|) ^ 2 ≤
          ((u 0) ^ 2 + (u 1) ^ 2) * ((v 0) ^ 2 + (v 1) ^ 2) := by
        have : ((u 0) ^ 2 + (u 1) ^ 2) * ((v 0) ^ 2 + (v 1) ^ 2) -
            (|u 0| * |v 0| + |u 1| * |v 1|) ^ 2 =
            (|u 0| * |v 1| - |u 1| * |v 0|) ^ 2 := by
          have ha0 : |u 0| ^ 2 = (u 0) ^ 2 := sq_abs _
          have ha1 : |u 1| ^ 2 = (u 1) ^ 2 := sq_abs _
          have hb0 : |v 0| ^ 2 = (v 0) ^ 2 := sq_abs _
          have hb1 : |v 1| ^ 2 = (v 1) ^ 2 := sq_abs _
          nlinarith
        nlinarith [sq_nonneg (|u 0| * |v 1| - |u 1| * |v 0|)]
      rw [hwu, hwv] at hcs2
      have hu_nn : 0 ≤ 1 - (u 2) ^ 2 := by rw [← hwu]; positivity
      have hv_nn : 0 ≤ 1 - (v 2) ^ 2 := by rw [← hwv]; positivity
      have hsq : (|u 0| * |v 0| + |u 1| * |v 1|) ^ 2 ≤
          (Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hu_nn, Real.sq_sqrt hv_nn]
        exact hcs2
      have hL : 0 ≤ |u 0| * |v 0| + |u 1| * |v 1| := by positivity
      have hR : 0 ≤ Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2) := by positivity
      nlinarith
    calc |w0 * (u 0 * v 0) + w1 * (u 1 * v 1)|
        ≤ w1 * (|u 0| * |v 0| + |u 1| * |v 1|) := le_trans h1 h2
      _ ≤ w1 * (Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2)) :=
          mul_le_mul_of_nonneg_left h3 hw1_nn
      _ = w1 * Real.sqrt (1 - (u 2) ^ 2) * Real.sqrt (1 - (v 2) ^ 2) := by ring
  -- Denominator positivity
  have hu_ne : u ≠ 0 := by intro h0; rw [h0] at hu; simp [normSq3] at hu
  have hv_ne : v ≠ 0 := by intro h0; rw [h0] at hv; simp [normSq3] at hv
  have hSym : (diagonal l)ᵀ = diagonal l := by simp
  have hPSD : ∀ x : Fin 3 → ℝ, 0 ≤ x ⬝ᵥ (diagonal l *ᵥ x) := by
    intro x
    simp only [dotProduct, mulVec_diagonal]
    exact Finset.sum_nonneg fun i _ => by
      have : x i * (l i * x i) = l i * (x i) ^ 2 := by ring
      rw [this]; exact mul_nonneg (hl i) (sq_nonneg _)
  have hbd := normalKappa_bounded hSym hPSD hτ hu_ne hv_ne
  have hden_pos : 0 < Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) *
      Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2) := by
    have h1 := mul_pos hbd.1 hbd.2.1
    unfold resolventVec norm3 normSq3 at h1
    rw [shiftedCov_diagonal_inv hl hτ] at h1
    simp only [mulVec_diagonal, dotProduct] at h1
    convert h1 using 2 <;> (congr 1; refine Finset.sum_congr rfl fun i _ => by ring)
  have hnum_scale : ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i) =
      (l2 + τ)⁻¹ ^ 2 * (w0 * (u 0 * v 0) + w1 * (u 1 * v 1) + u 2 * v 2) := by
    rw [Fin.sum_univ_three]
    simp only [l, w0, w1, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    field_simp [hpos0.ne', hpos1.ne', hpos2.ne']
  have hfac_pos : 0 < (l2 + τ)⁻¹ ^ 2 := sq_pos_of_pos (inv_pos.mpr hpos2)
  have hstrict : |w0 * (u 0 * v 0) + w1 * (u 1 * v 1)| < |u 2 * v 2| := lt_of_le_of_lt htang hsuff
  constructor
  · intro hab
    rw [diagKappa_explicit hl hτ, hnum_scale]
    refine div_pos (mul_pos hfac_pos ?_) hden_pos
    have hneg : -(u 2 * v 2) < w0 * (u 0 * v 0) + w1 * (u 1 * v 1) := by
      have := (abs_lt.mp (by rwa [abs_of_pos hab] at hstrict)).1
      exact this
    linarith
  · intro hab
    rw [diagKappa_explicit hl hτ, hnum_scale]
    refine div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hfac_pos ?_) hden_pos
    have hpos : w0 * (u 0 * v 0) + w1 * (u 1 * v 1) < -(u 2 * v 2) := by
      have := (abs_lt.mp (by rwa [abs_of_neg hab] at hstrict)).2
      exact this
    linarith

/-- Theorem 14 (`fullRank_normalized_limit`):
For a strictly full-rank puckered core (`l i > 0` for all `i : Fin 3`) and nonzero `u, v`,
as `τ ↓ 0`, `diagKappa l τ u v` converges to the inverse-square metric cosine
`(∑ i, (l i)⁻² u_i v_i) / (√(∑ i, (l i)⁻² u_i²) * √(∑ i, (l i)⁻² v_i²))`. -/
theorem fullRank_normalized_limit {l : Fin 3 → ℝ} (hl : ∀ i, 0 < l i)
    {u v : Fin 3 → ℝ} (hu : u ≠ 0) (hv : v ≠ 0) :
    Tendsto (fun τ : ℝ => diagKappa l τ u v) (𝓝[>] 0)
      (𝓝 ((∑ i : Fin 3, (l i)⁻¹ ^ 2 * (u i * v i)) /
        (Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (u i) ^ 2) *
         Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (v i) ^ 2)))) := by
  have hl_nn : ∀ i, 0 ≤ l i := fun i => (hl i).le
  have h_eq : ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      diagKappa l τ u v =
      (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i)) /
        (Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2) *
         Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2)) := by
    filter_upwards [self_mem_nhdsWithin] with τ (hτ : 0 < τ)
    exact diagKappa_explicit hl_nn hτ u v
  refine Tendsto.congr' (h_eq.mono fun _ h => h.symm) ?_
  have hterm : ∀ i : Fin 3,
      Tendsto (fun τ : ℝ => (l i + τ)⁻¹ ^ 2) (𝓝[>] 0) (𝓝 ((l i)⁻¹ ^ 2)) := by
    intro i
    have hadd : Tendsto (fun τ : ℝ => l i + τ) (𝓝[>] 0) (𝓝 (l i + 0)) :=
      tendsto_const_nhds.add (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id)
    rw [add_zero] at hadd
    exact (hadd.inv₀ (hl i).ne').pow 2
  have hnum_t : Tendsto (fun τ : ℝ => ∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i * v i))
      (𝓝[>] 0) (𝓝 (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (u i * v i))) :=
    tendsto_finsetSum Finset.univ fun i _ => (hterm i).mul_const (u i * v i)
  have hdu_t : Tendsto (fun τ : ℝ => Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (u i) ^ 2))
      (𝓝[>] 0) (𝓝 (Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (u i) ^ 2))) :=
    (Real.continuous_sqrt.tendsto _).comp
      (tendsto_finsetSum Finset.univ fun i _ => (hterm i).mul_const ((u i) ^ 2))
  have hdv_t : Tendsto (fun τ : ℝ => Real.sqrt (∑ i : Fin 3, (l i + τ)⁻¹ ^ 2 * (v i) ^ 2))
      (𝓝[>] 0) (𝓝 (Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (v i) ^ 2))) :=
    (Real.continuous_sqrt.tendsto _).comp
      (tendsto_finsetSum Finset.univ fun i _ => (hterm i).mul_const ((v i) ^ 2))
  have hsum_pos : ∀ z : Fin 3 → ℝ, z ≠ 0 → 0 < ∑ i : Fin 3, (l i)⁻¹ ^ 2 * (z i) ^ 2 := by
    intro z hz
    have ⟨i, hi⟩ : ∃ i, z i ≠ 0 := Function.ne_iff.mp hz
    exact Finset.sum_pos' (fun j _ => mul_nonneg (sq_nonneg _) (sq_nonneg _))
      ⟨i, Finset.mem_univ i, mul_pos (sq_pos_of_pos (inv_pos.mpr (hl i))) (sq_pos_of_ne_zero hi)⟩
  have hden_ne : Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (u i) ^ 2) *
      Real.sqrt (∑ i : Fin 3, (l i)⁻¹ ^ 2 * (v i) ^ 2) ≠ 0 :=
    (mul_pos (Real.sqrt_pos.mpr (hsum_pos u hu)) (Real.sqrt_pos.mpr (hsum_pos v hv))).ne'
  exact hnum_t.div (hdu_t.mul hdv_t) hden_ne

/-! ### 4. Algebraic Identity: Unlabeled Target Translation Preserves Linear Pair Ranking -/

/-- Theorem 15 (`fixed_readout_translation_pair_invariant`):
For any fixed linear readout `f(x) = w ⬝ᵥ x + c` and any common domain shift `Δ`
(such as unlabeled target-manifold mean centering `x' = x - x̄_B + x̄_A`),
the within-pair difference `f(x'₊) - f(x'₋)` equals `f(x₊) - f(x₋)` identically. -/
theorem fixed_readout_translation_pair_invariant {d : ℕ}
    (w Δ xPos xNeg : Fin d → ℝ) (c : ℝ) :
    (w ⬝ᵥ (xPos + Δ) + c) - (w ⬝ᵥ (xNeg + Δ) + c) =
      (w ⬝ᵥ xPos + c) - (w ⬝ᵥ xNeg + c) := by
  rw [dotProduct_add, dotProduct_add]
  ring

end M3D23.NormalBundleTransport
