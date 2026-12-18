import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.SettledLattice

/-!
# M3D-19 · Full-Field Centered Living Coherence Capital Lattice

PROVEN (Lean 4) under stated mathematical premises, directly extending
`Foundation.Rung0.JointCoherenceAscent` and `Foundation.Rung0.SettledLattice`:

1. **`centered_full_field_geometry`:** For `n > 0`, the row-centering operator `H`
   satisfies `H² = H`, `H 1 = 0`, exact centered-alignment equivalence
   `⟨W, (HU)(HU)ᵀ⟩ = ⟨H W H, U Uᵀ⟩`, instantaneous additive background-shift
   invariance `H(W + c J)H = H W H`, and the exact diagonal-shift identity
   `H(S − I)H = H S H − H`.
2. **`centered_clr_positive`:** For unit-sphere rows `‖u_i‖² = 1`, centered pairwise
   alignments satisfy `-1 ≤ ⟨(HU)_i, (HU)_j⟩ ≤ 4`. Combined with
   `SettledLattice.R0_lt_half`, any smooth positive CLR amplitude obeys the
   continuous exponential lower bound `x(t) ≥ x(0) exp(−η(1/2 + 2/r) t) > 0`,
   and the locked explicit midpoint step (`r = 16, η = 1, h = 1/8`) preserves
   strict positivity with explicit step bounds and zero clipping.
3. **`centered_weighted_free_capital_ascent`:** Along any smooth trajectory `(U, x)`
   of unit-sphere oscillators and positive dense off-diagonal bond amplitudes
   evolving under tangent-projected centered full-field forces (with fixed unit-scaled
   diagonal `1/s` and uncentered crowding `-(λ/4)‖UᵀU‖_F²`) and envelope-weighted
   bulk CLR `clrDrift`, the diagonal-inclusive free coherence capital `F(U, x)` satisfies
   `dF/dt = μ Σ_i ‖Π_{u_i} A_i‖² + Σ_e a_e η R₀(x_e)(M_r'(x_e) − c_e)² ≥ 0`.
4. **`certified_full_field_step_ascent` & `certified_full_field_step_ascent_tol`:**
   Using `SettledLattice.clrCostSlope_strictMonoOn` and `clrCost_hasDerivAt`,
   prove convexity `M_r(x') − M_r(x) ≤ M_r'(x')(x' − x)`, deduce `F(S') − F(S) ≥ D_lower(S, S')`,
   and prove monotone / tolerance-certified capital ascent across finite trajectories.
5. **`centered_inductive_schur_geometry`:** Prove the explicit tensor-product Gram
   representation of the parameter-free Schur kernel `(z·z')(1 + b·b')/2`, PSD
   reference centering, additive background invariance & zero-sum property of inductive
   centered query cross-kernels, and the exact leave-one-out self-excluded reference
   centering identity `k_LOO(i, j) = (N / (s(N−1))) (C_{ij} + C_{ii}/(N−1))`.

These theorems certify the mathematical identities, positivity guarantees, and
convexity bounds of M3D-19; empirical performance on Part A, B1, and B2 is
tested separately.
-/

namespace Molecular3D.FullFieldLattice

open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice

noncomputable section

/-! ### Common Euclidean & Centering Helpers -/

def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ := ∑ a : Fin d, x a * y a

def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ := dot x x

def gram {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) : ℝ := dot (u i) (u j)

def gramFrobSq {n d : ℕ} (u : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, gram u i j ^ 2

def meanRow {n d : ℕ} (u : Fin n → Fin d → ℝ) (a : Fin d) : ℝ :=
  (∑ k : Fin n, u k a) / n

def centerRow {n d : ℕ} (u : Fin n → Fin d → ℝ) (i : Fin n) (a : Fin d) : ℝ :=
  u i a - meanRow u a

def centeredGram {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) : ℝ :=
  dot (centerRow u i) (centerRow u j)

def doubleCenter {n : ℕ} (M : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  M i j - (∑ k : Fin n, M i k) / n - (∑ k : Fin n, M k j) / n +
    (∑ k : Fin n, ∑ l : Fin n, M k l) / ((n : ℝ) * n)

def kronecker {n : ℕ} (i j : Fin n) : ℝ := if i = j then 1 else 0

def centerMat {n : ℕ} (i j : Fin n) : ℝ := kronecker i j - 1 / (n : ℝ)

def tanProj {d : ℕ} (u A : Fin d → ℝ) (a : Fin d) : ℝ := A a - dot A u * u a

private theorem dot_comm {d : ℕ} (x y : Fin d → ℝ) : dot x y = dot y x :=
  Finset.sum_congr rfl fun _ _ => mul_comm _ _

private theorem normSq_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ normSq x := by
  unfold normSq dot
  exact Finset.sum_nonneg fun a _ => mul_self_nonneg (x a)

private theorem dot_sub_left {d : ℕ} (x y z : Fin d → ℝ) :
    dot (fun a => x a - y a) z = dot x z - dot y z := by
  unfold dot
  simp_rw [sub_mul, Finset.sum_sub_distrib]

private theorem dot_sub_right {d : ℕ} (x y z : Fin d → ℝ) :
    dot x (fun a => y a - z a) = dot x y - dot x z := by
  unfold dot
  simp_rw [mul_sub, Finset.sum_sub_distrib]

private theorem dot_add_left {d : ℕ} (x y z : Fin d → ℝ) :
    dot (fun a => x a + y a) z = dot x z + dot y z := by
  unfold dot
  simp_rw [add_mul, Finset.sum_add_distrib]

private theorem dot_div_left {d : ℕ} (x y : Fin d → ℝ) (c : ℝ) :
    dot (fun a => x a / c) y = dot x y / c := by
  unfold dot
  rw [div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => by ring

private theorem dot_div_right {d : ℕ} (x y : Fin d → ℝ) (c : ℝ) :
    dot x (fun a => y a / c) = dot x y / c := by
  unfold dot
  rw [div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => by ring

private theorem dot_sum_left {n d : ℕ} (f : Fin n → Fin d → ℝ) (y : Fin d → ℝ) :
    dot (fun a => ∑ k : Fin n, f k a) y = ∑ k : Fin n, dot (f k) y := by
  unfold dot
  simp_rw [Finset.sum_mul]
  exact Finset.sum_comm

private theorem dot_sum_right {n d : ℕ} (x : Fin d → ℝ) (f : Fin n → Fin d → ℝ) :
    dot x (fun a => ∑ k : Fin n, f k a) = ∑ k : Fin n, dot x (f k) := by
  unfold dot
  simp_rw [Finset.mul_sum]
  exact Finset.sum_comm

private theorem sum_centerRow_zero {n d : ℕ} (hn : 0 < n) (u : Fin n → Fin d → ℝ) (a : Fin d) :
    ∑ i : Fin n, centerRow u i a = 0 := by
  unfold centerRow meanRow
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  field_simp
  ring

private theorem dot_tanProj_eq_normSq {d : ℕ} (u A : Fin d → ℝ) (hunit : normSq u = 1) :
    dot A (tanProj u A) = normSq (tanProj u A) := by
  have h1 : ∑ a : Fin d, A a * (A a - dot A u * u a) = dot A A - dot A u * dot A u := by
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    congr 1
    have hmul : ∑ a : Fin d, A a * (dot A u * u a) = dot A u * ∑ a : Fin d, A a * u a := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    exact hmul
  have h2 : ∑ a : Fin d, (A a - dot A u * u a) * (A a - dot A u * u a) =
      dot A A - 2 * dot A u * dot A u + dot A u * dot A u * normSq u := by
    have hexp : ∀ a : Fin d, (A a - dot A u * u a) * (A a - dot A u * u a) =
        A a * A a - 2 * dot A u * (A a * u a) + (dot A u * dot A u) * (u a * u a) := by
      intro a; ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rfl
  change (∑ a : Fin d, A a * (A a - dot A u * u a)) =
    ∑ a : Fin d, (A a - dot A u * u a) * (A a - dot A u * u a)
  rw [h1, h2, hunit]
  ring

/-! ### 1. Centered Full-Field Geometry -/

section CenteredGeometry

theorem centeredGram_eq_doubleCenter {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) :
    centeredGram u i j = doubleCenter (gram u) i j := by
  unfold centeredGram centerRow meanRow doubleCenter gram
  rw [dot_sub_left, dot_sub_right, dot_sub_right]
  rw [dot_div_left, dot_div_right, dot_div_left, dot_div_right]
  rw [dot_sum_left, dot_sum_right, dot_sum_left]
  simp_rw [dot_sum_right]
  rw [div_div]
  ring

theorem centerRow_idempotent {n d : ℕ} (hn : 0 < n) (u : Fin n → Fin d → ℝ)
    (i : Fin n) (a : Fin d) :
    centerRow (centerRow u) i a = centerRow u i a := by
  unfold centerRow meanRow
  have h0 : ∑ k : Fin n, (u k a - (∑ l : Fin n, u l a) / ↑n) = 0 := sum_centerRow_zero hn u a
  rw [h0, zero_div, sub_zero]

theorem centerRow_const_zero {n d : ℕ} (hn : 0 < n) (c : Fin d → ℝ)
    (i : Fin n) (a : Fin d) :
    centerRow (fun _ => c) i a = 0 := by
  unfold centerRow meanRow
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  field_simp
  ring

theorem doubleCenter_inner_eq_centeredGram {n d : ℕ} (W : Fin n → Fin n → ℝ)
    (u : Fin n → Fin d → ℝ) :
    ∑ i : Fin n, ∑ j : Fin n, W i j * centeredGram u i j =
      ∑ i : Fin n, ∑ j : Fin n, doubleCenter W i j * gram u i j := by
  simp_rw [centeredGram_eq_doubleCenter]
  unfold doubleCenter
  have hL : ∑ i : Fin n, ∑ j : Fin n, W i j *
      (gram u i j - (∑ k : Fin n, gram u i k) / ↑n - (∑ k : Fin n, gram u k j) / ↑n +
        (∑ k : Fin n, ∑ l : Fin n, gram u k l) / (↑n * ↑n)) =
      (∑ i : Fin n, ∑ j : Fin n, W i j * gram u i j) -
      (∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, gram u i k) / ↑n)) -
      (∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, gram u k j) / ↑n)) +
      (∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, ∑ l : Fin n, gram u k l) / (↑n * ↑n))) := by
    simp_rw [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hR : ∑ i : Fin n, ∑ j : Fin n,
      (W i j - (∑ k : Fin n, W i k) / ↑n - (∑ k : Fin n, W k j) / ↑n +
        (∑ k : Fin n, ∑ l : Fin n, W k l) / (↑n * ↑n)) * gram u i j =
      (∑ i : Fin n, ∑ j : Fin n, W i j * gram u i j) -
      (∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, W i k) / ↑n) * gram u i j) -
      (∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, W k j) / ↑n) * gram u i j) +
      (∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, ∑ l : Fin n, W k l) / (↑n * ↑n)) * gram u i j) := by
    simp_rw [add_mul, sub_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [hL, hR]
  have h2 : ∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, gram u i k) / ↑n) =
      ∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, W i k) / ↑n) * gram u i j := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  have h3 : ∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, gram u k j) / ↑n) =
      ∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, W k j) / ↑n) * gram u i j := by
    rw [Finset.sum_comm]
    conv_rhs => rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  have h4 : ∑ i : Fin n, ∑ j : Fin n, W i j * ((∑ k : Fin n, ∑ l : Fin n, gram u k l) / (↑n * ↑n)) =
      ∑ i : Fin n, ∑ j : Fin n, ((∑ k : Fin n, ∑ l : Fin n, W k l) / (↑n * ↑n)) * gram u i j := by
    simp_rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  rw [h2, h3, h4]

theorem doubleCenter_add_const {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ) (c : ℝ)
    (i j : Fin n) :
    doubleCenter (fun p q => W p q + c) i j = doubleCenter W i j := by
  unfold doubleCenter
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp_rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

theorem doubleCenter_sub_identity {n : ℕ} (hn : 0 < n) (S : Fin n → Fin n → ℝ) (i j : Fin n) :
    doubleCenter (fun p q => S p q - kronecker p q) i j =
      doubleCenter S i j - centerMat i j := by
  unfold doubleCenter centerMat kronecker
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hrow : ∑ k : Fin n, (if i = k then (1 : ℝ) else 0) = 1 := by
    simp
  have hcol : ∑ k : Fin n, (if k = j then (1 : ℝ) else 0) = 1 := by
    simp
  have htot : ∑ k : Fin n, ∑ l : Fin n, (if k = l then (1 : ℝ) else 0) = (n : ℝ) := by
    simp
  simp_rw [Finset.sum_sub_distrib]
  rw [hrow, hcol, htot]
  field_simp
  ring

/-- **Theorem 1 — Centered Full-Field Geometry (`H² = H`, `H 1 = 0`, Background Invariance,
Diagonal Shift).** -/
theorem centered_full_field_geometry {n d : ℕ} (hn : 0 < n) :
    (∀ (u : Fin n → Fin d → ℝ) (i : Fin n) (a : Fin d),
      centerRow (centerRow u) i a = centerRow u i a) ∧
    (∀ (c : Fin d → ℝ) (i : Fin n) (a : Fin d),
      centerRow (fun _ => c) i a = 0) ∧
    (∀ (W : Fin n → Fin n → ℝ) (u : Fin n → Fin d → ℝ),
      ∑ i : Fin n, ∑ j : Fin n, W i j * centeredGram u i j =
        ∑ i : Fin n, ∑ j : Fin n, doubleCenter W i j * gram u i j) ∧
    (∀ (W : Fin n → Fin n → ℝ) (c : ℝ) (i j : Fin n),
      doubleCenter (fun p q => W p q + c) i j = doubleCenter W i j) ∧
    (∀ (S : Fin n → Fin n → ℝ) (i j : Fin n),
      doubleCenter (fun p q => S p q - kronecker p q) i j =
        doubleCenter S i j - centerMat i j) :=
  ⟨centerRow_idempotent hn, centerRow_const_zero hn, doubleCenter_inner_eq_centeredGram,
   doubleCenter_add_const hn, doubleCenter_sub_identity hn⟩

end CenteredGeometry

/-! ### 2. Signed Centered Alignment Bounds & Zero-Clipping CLR Positivity -/

section CenteredCLRPositivity

private theorem cauchy_schwarz_sq {d : ℕ} (x y : Fin d → ℝ) :
    (dot x y) ^ 2 ≤ normSq x * normSq y := by
  have hdiff : 0 ≤ ∑ a : Fin d, ∑ b : Fin d, (x a * y b - x b * y a) ^ 2 :=
    Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
  have hid : ∑ a : Fin d, ∑ b : Fin d, (x a * y b - x b * y a) ^ 2 =
      2 * (normSq x * normSq y - (dot x y) ^ 2) := by
    unfold normSq dot
    have hexp : ∀ a b : Fin d, (x a * y b - x b * y a) ^ 2 =
        (x a * x a) * (y b * y b) - 2 * ((x a * y a) * (x b * y b)) + (x b * x b) * (y a * y a) := by
      intro a b; ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h1 : ∑ a : Fin d, ∑ b : Fin d, (x a * x a) * (y b * y b) =
        (∑ a : Fin d, x a * x a) * (∑ b : Fin d, y b * y b) := by
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    have h2 : ∑ a : Fin d, ∑ b : Fin d, (x b * x b) * (y a * y a) =
        (∑ a : Fin d, x a * x a) * (∑ b : Fin d, y b * y b) := by
      rw [Finset.sum_comm]
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    have h3 : ∑ a : Fin d, ∑ b : Fin d, 2 * ((x a * y a) * (x b * y b)) =
        2 * (∑ a : Fin d, x a * y a) ^ 2 := by
      simp_rw [← Finset.mul_sum]
      rw [sq, Finset.sum_mul]
    rw [h1, h2, h3]
    ring
  linarith

private theorem dot_le_one_of_unit {d : ℕ} (x y : Fin d → ℝ)
    (hx : normSq x = 1) (hy : normSq y = 1) :
    -1 ≤ dot x y ∧ dot x y ≤ 1 := by
  have hcs := cauchy_schwarz_sq x y
  rw [hx, hy, mul_one] at hcs
  constructor <;> nlinarith

private theorem normSq_meanRow_le_one {n d : ℕ} (hn : 0 < n) (u : Fin n → Fin d → ℝ)
    (hunit : ∀ k, normSq (u k) = 1) :
    normSq (meanRow u) ≤ 1 := by
  have hnn : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have h1 : normSq (meanRow u) = (∑ i : Fin n, ∑ j : Fin n, dot (u i) (u j)) / ((n : ℝ) * n) := by
    unfold normSq meanRow
    rw [dot_div_left, dot_div_right, dot_sum_left]
    simp_rw [dot_sum_right]
    rw [div_div]
  rw [h1]
  have hsum : ∑ i : Fin n, ∑ j : Fin n, dot (u i) (u j) ≤ (n : ℝ) * n := by
    calc ∑ i : Fin n, ∑ j : Fin n, dot (u i) (u j)
        ≤ ∑ _i : Fin n, ∑ _j : Fin n, (1 : ℝ) :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            (dot_le_one_of_unit (u i) (u j) (hunit i) (hunit j)).2
      _ = (n : ℝ) * n := by simp
  exact (div_le_one (mul_pos hnn hnn)).mpr hsum

private theorem normSq_sub_le_four_of_le_one {d : ℕ} (x y : Fin d → ℝ)
    (hx : normSq x ≤ 1) (hy : normSq y ≤ 1) :
    normSq (fun a => x a - y a) ≤ 4 := by
  have hcs : (dot x y) ^ 2 ≤ 1 := by
    have h1 := cauchy_schwarz_sq x y
    have h2 : normSq x * normSq y ≤ 1 * 1 :=
      mul_le_mul hx hy (normSq_nonneg y) zero_le_one
    linarith
  have hdot_lo : -1 ≤ dot x y := by nlinarith
  have hexp : normSq (fun a => x a - y a) = normSq x - 2 * dot x y + normSq y := by
    unfold normSq
    rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_comm y x]
    ring
  linarith

theorem centeredGram_bounds_of_unit {n d : ℕ} (hn : 0 < n) (u : Fin n → Fin d → ℝ)
    (hunit : ∀ k, normSq (u k) = 1) (i j : Fin n) :
    -1 ≤ centeredGram u i j ∧ centeredGram u i j ≤ 4 := by
  let mid : Fin d → ℝ := fun a => (u i a + u j a) / 2
  let diff : Fin d → ℝ := fun a => u i a - u j a
  have hpol : centeredGram u i j =
      normSq (fun a => meanRow u a - mid a) - (1 / 4) * normSq diff := by
    unfold centeredGram centerRow normSq dot mid diff
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hmid_le : normSq mid ≤ 1 := by
    have hdot := (dot_le_one_of_unit (u i) (u j) (hunit i) (hunit j)).2
    have hexp : normSq mid = (normSq (u i) + 2 * dot (u i) (u j) + normSq (u j)) / 4 := by
      unfold normSq dot mid
      have hterm : ∀ a : Fin d, ((u i a + u j a) / 2) * ((u i a + u j a) / 2) =
          (u i a * u i a + 2 * (u i a * u j a) + u j a * u j a) * (4 : ℝ)⁻¹ := fun a => by ring
      simp_rw [hterm]
      rw [← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
          div_eq_mul_inv]
    rw [hexp, hunit i, hunit j]
    linarith
  have hmean_le : normSq (meanRow u) ≤ 1 := normSq_meanRow_le_one hn u hunit
  have h1 : normSq (fun a => meanRow u a - mid a) ≤ 4 :=
    normSq_sub_le_four_of_le_one (meanRow u) mid hmean_le hmid_le
  have h2 : normSq diff ≤ 4 :=
    normSq_sub_le_four_of_le_one (u i) (u j) (hunit i).le (hunit j).le
  have h1_nn : 0 ≤ normSq (fun a => meanRow u a - mid a) := normSq_nonneg _
  have h2_nn : 0 ≤ normSq diff := normSq_nonneg _
  constructor <;> linarith

theorem clrDrift_ge_linear_of_ge_neg_one {η r c x : ℝ}
    (hη : 0 ≤ η) (hc : -1 ≤ c) (hx : 0 < x) :
    -(η * (1 / 2 + 2 / r)) * x ≤ clrDrift η r c x := by
  unfold clrDrift
  have hRpos : 0 < Foundation.Bessel.R0 x := JointCoherenceConvergence.R0_pos_of_pos x hx
  have hRhalf : Foundation.Bessel.R0 x < x / 2 := R0_lt_half hx
  have h1 : -1 * Foundation.Bessel.R0 x ≤ c * Foundation.Bessel.R0 x :=
    mul_le_mul_of_nonneg_right hc hRpos.le
  have h2 : -(x / 2) ≤ -1 * Foundation.Bessel.R0 x := by linarith
  have h3 : -(x / 2) - 2 * x / r ≤ c * Foundation.Bessel.R0 x - 2 * x / r := by linarith
  have h4 : η * (-(x / 2) - 2 * x / r) ≤ η * (c * Foundation.Bessel.R0 x - 2 * x / r) :=
    mul_le_mul_of_nonneg_left h3 hη
  have heq : η * (-(x / 2) - 2 * x / r) = -(η * (1 / 2 + 2 / r)) * x := by ring
  linarith

theorem clrDrift_le_linear_of_le_four {η r c x : ℝ}
    (hη : 0 ≤ η) (hc : c ≤ 4) (hx : 0 < x) :
    clrDrift η r c x ≤ η * (2 - 2 / r) * x := by
  unfold clrDrift
  have hRpos : 0 < Foundation.Bessel.R0 x := JointCoherenceConvergence.R0_pos_of_pos x hx
  have hRhalf : Foundation.Bessel.R0 x < x / 2 := R0_lt_half hx
  have h1 : c * Foundation.Bessel.R0 x ≤ 4 * Foundation.Bessel.R0 x :=
    mul_le_mul_of_nonneg_right hc hRpos.le
  have h2 : 4 * Foundation.Bessel.R0 x ≤ 2 * x := by linarith
  have h3 : c * Foundation.Bessel.R0 x - 2 * x / r ≤ 2 * x - 2 * x / r := by linarith
  have h4 : η * (c * Foundation.Bessel.R0 x - 2 * x / r) ≤ η * (2 * x - 2 * x / r) :=
    mul_le_mul_of_nonneg_left h3 hη
  have heq : η * (2 * x - 2 * x / r) = η * (2 - 2 / r) * x := by ring
  linarith

theorem continuous_clr_exp_lower_bound {η r T : ℝ}
    (hη : 0 ≤ η) (hT : 0 ≤ T)
    (x c : ℝ → ℝ)
    (hxpos : ∀ t ∈ Set.Icc (0 : ℝ) T, 0 < x t)
    (hc : ∀ t ∈ Set.Icc (0 : ℝ) T, -1 ≤ c t)
    (hode : ∀ t ∈ Set.Icc (0 : ℝ) T, HasDerivAt x (clrDrift η r (c t) (x t)) t) :
    x 0 * Real.exp (-(η * (1 / 2 + 2 / r)) * T) ≤ x T := by
  let α : ℝ := η * (1 / 2 + 2 / r)
  let g : ℝ → ℝ := fun t => Real.exp (α * t) * x t
  have hdiff : ∀ t ∈ Set.Icc (0 : ℝ) T,
      HasDerivAt g (Real.exp (α * t) * (clrDrift η r (c t) (x t) + α * x t)) t := by
    intro t ht
    have he : HasDerivAt (fun s => Real.exp (α * s)) (Real.exp (α * t) * α) t := by
      have hlin : HasDerivAt (fun s => α * s) α t := by
        simpa [mul_one] using (hasDerivAt_id t).const_mul α
      simpa [mul_comm] using hlin.exp
    have hmul := he.mul (hode t ht)
    convert hmul using 1
    ring
  have hcont : ContinuousOn g (Set.Icc 0 T) := fun t ht => (hdiff t ht).continuousAt.continuousWithinAt
  have hnonneg : ∀ t ∈ interior (Set.Icc (0 : ℝ) T), 0 ≤ deriv g t := by
    intro t ht
    have hmem : t ∈ Set.Icc (0 : ℝ) T := interior_subset ht
    rw [(hdiff t hmem).deriv]
    have hlb := clrDrift_ge_linear_of_ge_neg_one (r := r) hη (hc t hmem) (hxpos t hmem)
    exact mul_nonneg (Real.exp_pos _).le (by dsimp only [α]; linarith)
  have hmono : MonotoneOn g (Set.Icc 0 T) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hcont
      (fun t ht => (hdiff t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      hnonneg
  have hge : g 0 ≤ g T := hmono (Set.left_mem_Icc.mpr hT) (Set.right_mem_Icc.mpr hT) hT
  have hg0 : g 0 = x 0 := by simp [g]
  rw [hg0] at hge
  have hexp_pos : 0 < Real.exp (-(α * T)) := Real.exp_pos _
  have hmul := mul_le_mul_of_nonneg_left hge hexp_pos.le
  have hcancel : Real.exp (-(α * T)) * g T = x T := by
    dsimp only [g]
    rw [← mul_assoc, ← Real.exp_add]
    simp
  have hleft : Real.exp (-(α * T)) * x 0 = x 0 * Real.exp (-α * T) := by
    rw [mul_comm]; congr 2; ring
  linarith

/-- Locked midpoint positivity at `r = 16, η = 1` for step size `0 < h ≤ 1/8`. -/
theorem midpoint_clr_positive {h x c0 cmid : ℝ}
    (hh0 : 0 < h) (hh8 : h ≤ 1 / 8) (hx : 0 < x)
    (hc0_lo : -1 ≤ c0) (hc0_hi : c0 ≤ 4) (hcm_lo : -1 ≤ cmid) :
    let xmid := x + (h / 2) * clrDrift 1 16 c0 x
    let xnext := x + h * clrDrift 1 16 cmid xmid
    (1 - 5 * h / 16) * x ≤ xmid ∧
    xmid ≤ (1 + 15 * h / 16) * x ∧
    0 < xmid ∧
    (1 - (5 * h / 8) * (1 + 15 * h / 16)) * x ≤ xnext ∧
    0 < xnext := by
  intro xmid xnext
  have hlb0 := clrDrift_ge_linear_of_ge_neg_one (η := 1) (r := 16) zero_le_one hc0_lo hx
  have hub0 := clrDrift_le_linear_of_le_four (η := 1) (r := 16) zero_le_one hc0_hi hx
  have hxmid_lo : (1 - 5 * h / 16) * x ≤ xmid := by
    dsimp only [xmid]
    have h1 : (h / 2) * (-(1 * (1 / 2 + 2 / (16 : ℝ))) * x) ≤ (h / 2) * clrDrift 1 16 c0 x :=
      mul_le_mul_of_nonneg_left hlb0 (by linarith)
    linarith
  have hxmid_hi : xmid ≤ (1 + 15 * h / 16) * x := by
    dsimp only [xmid]
    have h1 : (h / 2) * clrDrift 1 16 c0 x ≤ (h / 2) * (1 * (2 - 2 / (16 : ℝ)) * x) :=
      mul_le_mul_of_nonneg_left hub0 (by linarith)
    linarith
  have hxmid_pos : 0 < xmid := by
    have hc1 : 0 < 1 - 5 * h / 16 := by linarith
    have : 0 < (1 - 5 * h / 16) * x := mul_pos hc1 hx
    linarith
  have hlbm := clrDrift_ge_linear_of_ge_neg_one (η := 1) (r := 16) zero_le_one hcm_lo hxmid_pos
  have hxnext_lo : (1 - (5 * h / 8) * (1 + 15 * h / 16)) * x ≤ xnext := by
    dsimp only [xnext]
    have h1 : h * (-(1 * (1 / 2 + 2 / (16 : ℝ))) * xmid) ≤ h * clrDrift 1 16 cmid xmid :=
      mul_le_mul_of_nonneg_left hlbm hh0.le
    have h2 : -(5 * h / 8) * ((1 + 15 * h / 16) * x) ≤ -(5 * h / 8) * xmid := by
      nlinarith
    have h3 : h * (-(1 * (1 / 2 + 2 / (16 : ℝ))) * xmid) = -(5 * h / 8) * xmid := by ring
    linarith
  have hcoef_pos : 0 < 1 - (5 * h / 8) * (1 + 15 * h / 16) := by nlinarith
  have hxnext_pos : 0 < xnext := lt_of_lt_of_le (mul_pos hcoef_pos hx) hxnext_lo
  exact ⟨hxmid_lo, hxmid_hi, hxmid_pos, hxnext_lo, hxnext_pos⟩

/-- **Theorem 2 — Signed Centered Alignment Bounds & Zero-Clipping CLR Positivity.** -/
theorem centered_clr_positive {n d : ℕ} (hn : 0 < n) :
    (∀ (u : Fin n → Fin d → ℝ), (∀ k, normSq (u k) = 1) →
      ∀ i j : Fin n, -1 ≤ centeredGram u i j ∧ centeredGram u i j ≤ 4) ∧
    (∀ (η r T : ℝ), 0 ≤ η → 0 ≤ T → ∀ (x c : ℝ → ℝ),
      (∀ t ∈ Set.Icc (0 : ℝ) T, 0 < x t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, -1 ≤ c t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, HasDerivAt x (clrDrift η r (c t) (x t)) t) →
      x 0 * Real.exp (-(η * (1 / 2 + 2 / r)) * T) ≤ x T) ∧
    (∀ (h x c0 cmid : ℝ), 0 < h → h ≤ 1 / 8 → 0 < x → -1 ≤ c0 → c0 ≤ 4 → -1 ≤ cmid →
      let xmid := x + (h / 2) * clrDrift 1 16 c0 x
      let xnext := x + h * clrDrift 1 16 cmid xmid
      (1 - 5 * h / 16) * x ≤ xmid ∧ xmid ≤ (1 + 15 * h / 16) * x ∧ 0 < xmid ∧
      (1 - (5 * h / 8) * (1 + 15 * h / 16)) * x ≤ xnext ∧ 0 < xnext) :=
  ⟨fun u hu i j => centeredGram_bounds_of_unit hn u hu i j,
   fun _ _ _ hη hT x c hxp hc hode => continuous_clr_exp_lower_bound hη hT x c hxp hc hode,
   fun _ _ _ _ hh0 hh8 hx hc0l hc0h hcml => midpoint_clr_positive hh0 hh8 hx hc0l hc0h hcml⟩

end CenteredCLRPositivity

/-! ### 3. Diagonal-Inclusive Centered Free Coherence Capital Ascent -/

section CenteredFreeCapitalAscent

variable {n d m : ℕ}

/-- Raw off-diagonal + diagonal force `W(x) (HU)` before outer left-centering by `H`. -/
def rawCenteredForce (invS : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : Fin n → Fin d → ℝ) (x : Fin m → ℝ) (i : Fin n) (a : Fin d) : ℝ :=
  invS * centerRow u i a +
  ∑ e : Fin m,
    ((if src e = i then env e * x e * centerRow u (dst e) a else 0) +
     (if dst e = i then env e * x e * centerRow u (src e) a else 0))

/-- Full oscillator gradient field `A_i = (H W(x) H U)_i − λ (U Uᵀ U)_i`. -/
def fullField (invS lc : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : Fin n → Fin d → ℝ) (x : Fin m → ℝ) (i : Fin n) (a : Fin d) : ℝ :=
  centerRow (rawCenteredForce invS src dst env u x) i a -
  lc * ∑ j : Fin n, gram u i j * u j a

/-- Non-maintenance energy `B(U, x)` (diagonal-inclusive centered alignment minus uncentered crowding). -/
def nonMaintEnergy (invS lc : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : Fin n → Fin d → ℝ) (x : Fin m → ℝ) : ℝ :=
  (invS / 2) * (∑ i : Fin n, normSq (centerRow u i)) +
  (∑ e : Fin m, env e * (x e * centeredGram u (src e) (dst e))) -
  (lc / 4) * gramFrobSq u

/-- Diagonal-inclusive centered free coherence capital `F(U, x)`. -/
def fullFreeCapital (r invS lc : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : Fin n → Fin d → ℝ) (x : Fin m → ℝ) : ℝ :=
  nonMaintEnergy invS lc src dst env u x - ∑ e : Fin m, env e * clrCost r (x e)

private theorem hasDerivAt_dot {k : ℕ} (x y : ℝ → Fin k → ℝ) (xd yd : Fin k → ℝ) (t : ℝ)
    (hx : ∀ a, HasDerivAt (fun s => x s a) (xd a) t)
    (hy : ∀ a, HasDerivAt (fun s => y s a) (yd a) t) :
    HasDerivAt (fun s => dot (x s) (y s)) (dot xd (y t) + dot (x t) yd) t := by
  unfold dot
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun a _ => (hx a).fun_mul (hy a))
  have heq : ∑ a : Fin k, (xd a * y t a + x t a * yd a) =
      (∑ a : Fin k, xd a * y t a) + ∑ a : Fin k, x t a * yd a := Finset.sum_add_distrib
  simpa only [heq] using hsum

private theorem hasDerivAt_centerRow (u : ℝ → Fin n → Fin d → ℝ) (ud : Fin n → Fin d → ℝ)
    (t : ℝ) (hu : ∀ i a, HasDerivAt (fun s => u s i a) (ud i a) t) (i : Fin n) (a : Fin d) :
    HasDerivAt (fun s => centerRow (u s) i a) (centerRow ud i a) t := by
  unfold centerRow meanRow
  exact (hu i a).fun_sub ((HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hu k a).div_const (n : ℝ))

private theorem hasDerivAt_gramFrobSq (u : ℝ → Fin n → Fin d → ℝ)
    (ud : Fin n → Fin d → ℝ) (t : ℝ)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a) (ud i a) t) :
    HasDerivAt (fun s => gramFrobSq (u s))
      (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i)) t := by
  unfold gramFrobSq gram
  have h1 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
      (hasDerivAt_dot (fun s => u s i) (fun s => u s j) (ud i) (ud j) t (hu i) (hu j)).fun_pow 2
  have hval : ∑ i : Fin n, ∑ j : Fin n,
        2 * dot (u t i) (u t j) ^ (2 - 1) * (dot (ud i) (u t j) + dot (u t i) (ud j)) =
      4 * ∑ i : Fin n, ∑ j : Fin n, dot (u t i) (u t j) * dot (u t j) (ud i) := by
    have hsplit : ∀ i j : Fin n,
        2 * dot (u t i) (u t j) ^ (2 - 1) * (dot (ud i) (u t j) + dot (u t i) (ud j)) =
        2 * (dot (u t i) (u t j) * dot (u t j) (ud i)) +
        2 * (dot (u t i) (u t j) * dot (u t i) (ud j)) := by
      intro i j
      rw [pow_one, dot_comm (ud i) (u t j)]
      ring
    simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hsym : ∑ i : Fin n, ∑ j : Fin n, dot (u t i) (u t j) * dot (u t i) (ud j) =
        ∑ i : Fin n, ∑ j : Fin n, dot (u t i) (u t j) * dot (u t j) (ud i) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [dot_comm (u t j) (u t i)]
    rw [hsym]
    ring
  simp only [Nat.cast_ofNat] at h1
  simpa only [hval] using h1

private theorem sum_centerRow_inner_swap (f g : Fin n → Fin d → ℝ) :
    ∑ i : Fin n, ∑ a : Fin d, f i a * centerRow g i a =
      ∑ i : Fin n, ∑ a : Fin d, centerRow f i a * g i a := by
  have h1 : ∀ a : Fin d, ∑ i : Fin n, f i a * centerRow g i a =
      ∑ i : Fin n, centerRow f i a * g i a := by
    intro a
    unfold centerRow meanRow
    simp_rw [mul_sub, sub_mul, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun a _ => h1 a

private theorem hasDerivAt_fullFreeCapital (η r invS lc : ℝ) (hr : r ≠ 0)
    (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : ℝ → Fin n → Fin d → ℝ) (x : ℝ → Fin m → ℝ) (ud : Fin n → Fin d → ℝ) (t : ℝ)
    (hxpos : ∀ e, 0 < x t e)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a) (ud i a) t)
    (hx : ∀ e, HasDerivAt (fun s => x s e)
      (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e)) t) :
    HasDerivAt (fun s => fullFreeCapital r invS lc src dst env (u s) (x s))
      ((∑ i : Fin n, ∑ a : Fin d, fullField invS lc src dst env (u t) (x t) i a * ud i a) +
       ∑ e : Fin m, env e * clrMobility η (x t e) *
         (clrCostSlope r (x t e) - centeredGram (u t) (src e) (dst e)) ^ 2) t := by
  have hcu := hasDerivAt_centerRow u ud t hu
  have hdiag : HasDerivAt (fun s => (invS / 2) * ∑ i : Fin n, normSq (centerRow (u s) i))
      (invS * ∑ i : Fin n, dot (centerRow (u t) i) (centerRow ud i)) t := by
    have hs := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
      hasDerivAt_dot (fun s => centerRow (u s) i) (fun s => centerRow (u s) i)
        (centerRow ud i) (centerRow ud i) t (hcu i) (hcu i)).const_mul (invS / 2)
    have hv : (invS / 2) * ∑ i : Fin n, (dot (centerRow ud i) (centerRow (u t) i) +
        dot (centerRow (u t) i) (centerRow ud i)) =
        invS * ∑ i : Fin n, dot (centerRow (u t) i) (centerRow ud i) := by
      have hdup : ∀ i : Fin n, dot (centerRow ud i) (centerRow (u t) i) +
          dot (centerRow (u t) i) (centerRow ud i) = 2 * dot (centerRow (u t) i) (centerRow ud i) := by
        intro i; rw [dot_comm (centerRow ud i) (centerRow (u t) i)]; ring
      simp_rw [hdup, ← Finset.mul_sum]; ring
    unfold normSq
    simpa only [hv] using hs
  have hedge : HasDerivAt (fun s => ∑ e : Fin m, env e * (x s e * centeredGram (u s) (src e) (dst e)))
      (∑ e : Fin m, env e *
        (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e) * centeredGram (u t) (src e) (dst e) +
         x t e * (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
                  dot (centerRow (u t) (src e)) (centerRow ud (dst e))))) t := by
    refine HasDerivAt.fun_sum (u := Finset.univ) fun e _ => ?_
    exact ((hx e).mul (hasDerivAt_dot (fun s => centerRow (u s) (src e))
      (fun s => centerRow (u s) (dst e)) (centerRow ud (src e)) (centerRow ud (dst e))
      t (hcu (src e)) (hcu (dst e)))).const_mul (env e)
  have hcrowd : HasDerivAt (fun s => (lc / 4) * gramFrobSq (u s))
      ((lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i))) t :=
    (hasDerivAt_gramFrobSq u ud t hu).const_mul (lc / 4)
  have hmaint : HasDerivAt (fun s => ∑ e : Fin m, env e * clrCost r (x s e))
      (∑ e : Fin m, env e *
        (clrCostSlope r (x t e) * clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e))) t := by
    refine HasDerivAt.fun_sum (u := Finset.univ) fun e _ => ?_
    exact ((clrCost_hasDerivAt r (x t e) (hxpos e)).comp t (hx e)).const_mul (env e)
  have htot := ((hdiag.fun_add hedge).fun_sub hcrowd).fun_sub hmaint
  have hval :
      (invS * ∑ i : Fin n, dot (centerRow (u t) i) (centerRow ud i)) +
      (∑ e : Fin m, env e *
        (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e) * centeredGram (u t) (src e) (dst e) +
         x t e * (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
                  dot (centerRow (u t) (src e)) (centerRow ud (dst e))))) -
      ((lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i))) -
      (∑ e : Fin m, env e *
        (clrCostSlope r (x t e) * clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e))) =
      (∑ i : Fin n, ∑ a : Fin d, fullField invS lc src dst env (u t) (x t) i a * ud i a) +
      (∑ e : Fin m, env e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - centeredGram (u t) (src e) (dst e)) ^ 2) := by
    have hbond :
        (∑ e : Fin m, env e * (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e) *
          centeredGram (u t) (src e) (dst e))) -
        (∑ e : Fin m, env e * (clrCostSlope r (x t e) *
          clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e))) =
        ∑ e : Fin m, env e * clrMobility η (x t e) *
          (clrCostSlope r (x t e) - centeredGram (u t) (src e) (dst e)) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hclr := clrDrift_eq_mobility_form η r (centeredGram (u t) (src e) (dst e)) (x t e) (hxpos e) hr
      rw [hclr]
      ring
    have hedge_split :
        ∑ e : Fin m, env e *
          (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e) * centeredGram (u t) (src e) (dst e) +
           x t e * (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
                    dot (centerRow (u t) (src e)) (centerRow ud (dst e)))) =
        (∑ e : Fin m, env e * (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e) *
          centeredGram (u t) (src e) (dst e))) +
        (∑ e : Fin m, env e * x t e * (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
          dot (centerRow (u t) (src e)) (centerRow ud (dst e)))) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun e _ => by ring
    have hosc_raw :
        (invS * ∑ i : Fin n, dot (centerRow (u t) i) (centerRow ud i)) +
        (∑ e : Fin m, env e * x t e * (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
          dot (centerRow (u t) (src e)) (centerRow ud (dst e)))) =
        ∑ i : Fin n, ∑ a : Fin d, rawCenteredForce invS src dst env (u t) (x t) i a * centerRow ud i a := by
      have hdiag_rew : invS * ∑ i : Fin n, dot (centerRow (u t) i) (centerRow ud i) =
          ∑ i : Fin n, ∑ a : Fin d, (invS * centerRow (u t) i a) * centerRow ud i a := by
        unfold dot
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => by ring
      have hedge_rew : ∑ e : Fin m, env e * x t e *
          (dot (centerRow ud (src e)) (centerRow (u t) (dst e)) +
           dot (centerRow (u t) (src e)) (centerRow ud (dst e))) =
          ∑ i : Fin n, ∑ a : Fin d,
            (∑ e : Fin m, ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                           (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0))) *
              centerRow ud i a := by
        have hswap : ∑ i : Fin n, ∑ a : Fin d,
              (∑ e : Fin m, ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                             (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0))) *
                centerRow ud i a =
            ∑ e : Fin m, ∑ a : Fin d, ∑ i : Fin n,
              ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
               (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0)) *
                centerRow ud i a := by
          calc ∑ i : Fin n, ∑ a : Fin d,
                (∑ e : Fin m, ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                               (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0))) *
                  centerRow ud i a
              = ∑ i : Fin n, ∑ a : Fin d, ∑ e : Fin m,
                  ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                   (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0)) *
                    centerRow ud i a :=
                Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => Finset.sum_mul ..
            _ = ∑ i : Fin n, ∑ e : Fin m, ∑ a : Fin d,
                  ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                   (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0)) *
                    centerRow ud i a :=
                Finset.sum_congr rfl fun i _ => Finset.sum_comm
            _ = ∑ e : Fin m, ∑ i : Fin n, ∑ a : Fin d,
                  ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                   (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0)) *
                    centerRow ud i a :=
                Finset.sum_comm
            _ = ∑ e : Fin m, ∑ a : Fin d, ∑ i : Fin n,
                  ((if src e = i then env e * x t e * centerRow (u t) (dst e) a else 0) +
                   (if dst e = i then env e * x t e * centerRow (u t) (src e) a else 0)) *
                    centerRow ud i a :=
                Finset.sum_congr rfl fun e _ => Finset.sum_comm
        rw [hswap]
        refine Finset.sum_congr rfl fun e _ => ?_
        unfold dot
        rw [← Finset.sum_add_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        simp_rw [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq,
                 Finset.mem_univ, if_true]
        ring
      rw [hdiag_rew, hedge_rew, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => by unfold rawCenteredForce; ring
    have hosc_cent :
        ∑ i : Fin n, ∑ a : Fin d, rawCenteredForce invS src dst env (u t) (x t) i a * centerRow ud i a =
        ∑ i : Fin n, ∑ a : Fin d, centerRow (rawCenteredForce invS src dst env (u t) (x t)) i a * ud i a :=
      sum_centerRow_inner_swap _ _
    have hcrowd_rew :
        (lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i)) =
        ∑ i : Fin n, ∑ a : Fin d, (lc * ∑ j : Fin n, gram (u t) i j * u t j a) * ud i a := by
      have h1 : (lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i)) =
          ∑ i : Fin n, lc * ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i) := by
        rw [← Finset.mul_sum]; ring
      rw [h1]
      refine Finset.sum_congr rfl fun i _ => ?_
      unfold dot
      calc lc * ∑ j : Fin n, gram (u t) i j * ∑ a : Fin d, u t j a * ud i a
          = lc * ∑ j : Fin n, ∑ a : Fin d, gram (u t) i j * (u t j a * ud i a) := by
            congr 1; exact Finset.sum_congr rfl fun j _ => Finset.mul_sum ..
        _ = lc * ∑ a : Fin d, ∑ j : Fin n, gram (u t) i j * (u t j a * ud i a) := by
            rw [Finset.sum_comm]
        _ = ∑ a : Fin d, lc * ∑ j : Fin n, gram (u t) i j * (u t j a * ud i a) :=
            Finset.mul_sum ..
        _ = ∑ a : Fin d, (lc * ∑ j : Fin n, gram (u t) i j * u t j a) * ud i a := by
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [mul_assoc, Finset.sum_mul, Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
    have hsub :
        (∑ i : Fin n, ∑ a : Fin d, centerRow (rawCenteredForce invS src dst env (u t) (x t)) i a * ud i a) -
        (∑ i : Fin n, ∑ a : Fin d, (lc * ∑ j : Fin n, gram (u t) i j * u t j a) * ud i a) =
        ∑ i : Fin n, ∑ a : Fin d, fullField invS lc src dst env (u t) (x t) i a * ud i a := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => by unfold fullField; ring
    linarith
  simpa only [fullFreeCapital, nonMaintEnergy, hval] using htot

/-- **Theorem 3 — Diagonal-Inclusive Centered Full-Field Free Coherence Capital Ascent.** -/
theorem centered_weighted_free_capital_ascent
    (η r μ invS lc : ℝ) (hη : 0 ≤ η) (hr : r ≠ 0) (hμ : 0 ≤ μ)
    (src dst : Fin m → Fin n) (env : Fin m → ℝ) (henv : ∀ e, 0 ≤ env e)
    (u : ℝ → Fin n → Fin d → ℝ) (x : ℝ → Fin m → ℝ) (t : ℝ)
    (hunit : ∀ i, normSq (u t i) = 1)
    (hxpos : ∀ e, 0 < x t e)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a)
      (μ * tanProj (u t i) (fullField invS lc src dst env (u t) (x t) i) a) t)
    (hx : ∀ e, HasDerivAt (fun s => x s e)
      (clrDrift η r (centeredGram (u t) (src e) (dst e)) (x t e)) t) :
    let A := fullField invS lc src dst env (u t) (x t)
    let rhs :=
      μ * (∑ i : Fin n, normSq (tanProj (u t i) (A i))) +
      ∑ e : Fin m, env e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - centeredGram (u t) (src e) (dst e)) ^ 2
    HasDerivAt (fun s => fullFreeCapital r invS lc src dst env (u s) (x s)) rhs t ∧
    0 ≤ deriv (fun s => fullFreeCapital r invS lc src dst env (u s) (x s)) t := by
  intro A rhs
  let ud : Fin n → Fin d → ℝ := fun i a => μ * tanProj (u t i) (A i) a
  have hF := hasDerivAt_fullFreeCapital η r invS lc hr src dst env u x ud t hxpos hu hx
  have hproj : ∑ i : Fin n, ∑ a : Fin d, A i a * ud i a =
      μ * ∑ i : Fin n, normSq (tanProj (u t i) (A i)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdot : ∑ a : Fin d, A i a * (μ * tanProj (u t i) (A i) a) =
        μ * dot (A i) (tanProj (u t i) (A i)) := by
      unfold dot; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hdot, dot_tanProj_eq_normSq (u t i) (A i) (hunit i)]
  have hhas : HasDerivAt (fun s => fullFreeCapital r invS lc src dst env (u s) (x s)) rhs t := by
    dsimp only [rhs]
    rw [← hproj]
    exact hF
  have hnonneg : 0 ≤ rhs := by
    dsimp only [rhs]
    have h1 : 0 ≤ μ * ∑ i : Fin n, normSq (tanProj (u t i) (A i)) :=
      mul_nonneg hμ (Finset.sum_nonneg fun i _ => normSq_nonneg _)
    have h2 : 0 ≤ ∑ e : Fin m, env e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - centeredGram (u t) (src e) (dst e)) ^ 2 := by
      refine Finset.sum_nonneg fun e _ => ?_
      have hm : 0 ≤ clrMobility η (x t e) :=
        mul_nonneg hη (JointCoherenceConvergence.R0_pos_of_pos (x t e) (hxpos e)).le
      exact mul_nonneg (mul_nonneg (henv e) hm) (sq_nonneg _)
    linarith
  exact ⟨hhas, by rw [hhas.deriv]; exact hnonneg⟩

end CenteredFreeCapitalAscent

/-! ### 4. Convexity-Certified Discrete Full-Field Step Ascent -/

section CertifiedDiscreteAscent

variable {n d m : ℕ}

/-- Convexity lower bound `D_lower(S, S') ≤ F(S') − F(S)`. -/
def stepLowerBound (r invS lc : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u u' : Fin n → Fin d → ℝ) (x x' : Fin m → ℝ) : ℝ :=
  (nonMaintEnergy invS lc src dst env u' x' - nonMaintEnergy invS lc src dst env u x) -
  ∑ e : Fin m, env e * clrCostSlope r (x' e) * (x' e - x e)

private theorem clrCost_convex_bound {r x x' : ℝ} (hr : 0 < r) (hx : 0 < x) (hx' : 0 < x') :
    clrCost r x' - clrCost r x ≤ clrCostSlope r x' * (x' - x) := by
  have hmono := clrCostSlope_strictMonoOn hr
  rcases lt_trichotomy x x' with hlt | rfl | hgt
  · have hcont : ContinuousOn (clrCost r) (Set.Icc x x') := fun y hy =>
      (clrCost_hasDerivAt r y (lt_of_lt_of_le hx hy.1)).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ (clrCost r) (Set.Ioo x x') := fun y hy =>
      (clrCost_hasDerivAt r y (lt_trans hx hy.1)).differentiableAt.differentiableWithinAt
    obtain ⟨c, hc, hderiv⟩ := exists_deriv_eq_slope (clrCost r) hlt hcont hdiff
    have hc_pos : 0 < c := lt_trans hx hc.1
    rw [(clrCost_hasDerivAt r c hc_pos).deriv] at hderiv
    have hsl : clrCostSlope r c ≤ clrCostSlope r x' := (hmono hc_pos hx' hc.2).le
    have hne : x' - x ≠ 0 := sub_ne_zero.mpr hlt.ne'
    have hdiff_eq : clrCost r x' - clrCost r x = clrCostSlope r c * (x' - x) := by
      have := (eq_div_iff hne).mp hderiv
      linarith
    rw [hdiff_eq]
    exact mul_le_mul_of_nonneg_right hsl (sub_nonneg.mpr hlt.le)
  · simp
  · have hcont : ContinuousOn (clrCost r) (Set.Icc x' x) := fun y hy =>
      (clrCost_hasDerivAt r y (lt_of_lt_of_le hx' hy.1)).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ (clrCost r) (Set.Ioo x' x) := fun y hy =>
      (clrCost_hasDerivAt r y (lt_trans hx' hy.1)).differentiableAt.differentiableWithinAt
    obtain ⟨c, hc, hderiv⟩ := exists_deriv_eq_slope (clrCost r) hgt hcont hdiff
    have hc_pos : 0 < c := lt_trans hx' hc.1
    rw [(clrCost_hasDerivAt r c hc_pos).deriv] at hderiv
    have hsl : clrCostSlope r x' ≤ clrCostSlope r c := (hmono hx' hc_pos hc.1).le
    have hne : x - x' ≠ 0 := sub_ne_zero.mpr hgt.ne'
    have hdiff_eq : clrCost r x - clrCost r x' = clrCostSlope r c * (x - x') := by
      have := (eq_div_iff hne).mp hderiv
      linarith
    have hmul : clrCostSlope r x' * (x - x') ≤ clrCostSlope r c * (x - x') :=
      mul_le_mul_of_nonneg_right hsl (sub_nonneg.mpr hgt.le)
    linarith

/-- **Theorem 4a — Certified Discrete Full-Field Step Ascent.** -/
theorem certified_full_field_step_ascent (r invS lc : ℝ) (hr : 0 < r)
    (src dst : Fin m → Fin n) (env : Fin m → ℝ) (henv : ∀ e, 0 ≤ env e) :
    (∀ (u u' : Fin n → Fin d → ℝ) (x x' : Fin m → ℝ),
      (∀ e, 0 < x e) → (∀ e, 0 < x' e) →
      stepLowerBound r invS lc src dst env u u' x x' ≤
        fullFreeCapital r invS lc src dst env u' x' - fullFreeCapital r invS lc src dst env u x) ∧
    (∀ (k : ℕ) (U : ℕ → Fin n → Fin d → ℝ) (X : ℕ → Fin m → ℝ),
      (∀ j ≤ k, ∀ e, 0 < X j e) →
      (∀ j < k, 0 ≤ stepLowerBound r invS lc src dst env (U j) (U (j + 1)) (X j) (X (j + 1))) →
      fullFreeCapital r invS lc src dst env (U 0) (X 0) ≤
        fullFreeCapital r invS lc src dst env (U k) (X k)) := by
  have hstep : ∀ (u u' : Fin n → Fin d → ℝ) (x x' : Fin m → ℝ),
      (∀ e, 0 < x e) → (∀ e, 0 < x' e) →
      stepLowerBound r invS lc src dst env u u' x x' ≤
        fullFreeCapital r invS lc src dst env u' x' - fullFreeCapital r invS lc src dst env u x := by
    intro u u' x x' hx hx'
    unfold stepLowerBound fullFreeCapital
    have hsum : ∑ e : Fin m, env e * (clrCost r (x' e) - clrCost r (x e)) ≤
        ∑ e : Fin m, env e * clrCostSlope r (x' e) * (x' e - x e) := by
      refine Finset.sum_le_sum fun e _ => ?_
      have hc := clrCost_convex_bound hr (hx e) (hx' e)
      have := mul_le_mul_of_nonneg_left hc (henv e)
      linarith
    have hsplit : (∑ e : Fin m, env e * clrCost r (x' e)) - (∑ e : Fin m, env e * clrCost r (x e)) =
        ∑ e : Fin m, env e * (clrCost r (x' e) - clrCost r (x e)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => by ring
    linarith
  refine ⟨hstep, ?_⟩
  intro k U X hpos hcert
  induction k with
  | zero => exact le_refl _
  | succ k ih =>
    have hprev := ih (fun j hj => hpos j (Nat.le_succ_of_le hj)) (fun j hj => hcert j (Nat.lt_succ_of_lt hj))
    have hlast := hstep (U k) (U (k + 1)) (X k) (X (k + 1))
      (hpos k (Nat.le_succ k)) (hpos (k + 1) (le_refl _))
    have hclast := hcert k (Nat.lt_succ_self k)
    linarith

/-- **Theorem 4b — Tolerance-Certified Discrete Trajectory Bound.** -/
theorem certified_full_field_step_ascent_tol (r invS lc tol : ℝ) (hr : 0 < r)
    (src dst : Fin m → Fin n) (env : Fin m → ℝ) (henv : ∀ e, 0 ≤ env e)
    (k : ℕ) (U : ℕ → Fin n → Fin d → ℝ) (X : ℕ → Fin m → ℝ)
    (hpos : ∀ j ≤ k, ∀ e, 0 < X j e)
    (hcert : ∀ j < k, -tol ≤ stepLowerBound r invS lc src dst env (U j) (U (j + 1)) (X j) (X (j + 1))) :
    fullFreeCapital r invS lc src dst env (U 0) (X 0) - (k : ℝ) * tol ≤
      fullFreeCapital r invS lc src dst env (U k) (X k) := by
  have hstep := (@certified_full_field_step_ascent n d m r invS lc hr src dst env henv).1
  induction k with
  | zero => simp
  | succ k ih =>
    have hprev := ih (fun j hj => hpos j (Nat.le_succ_of_le hj)) (fun j hj => hcert j (Nat.lt_succ_of_lt hj))
    have hlast := hstep (U k) (U (k + 1)) (X k) (X (k + 1))
      (hpos k (Nat.le_succ k)) (hpos (k + 1) (le_refl _))
    have hclast := hcert k (Nat.lt_succ_self k)
    push_cast
    linarith

end CertifiedDiscreteAscent

/-! ### 5. Centered Inductive Insertion, Leave-One-Out Centering & Schur Geometry -/

section InductiveSchurGeometry

/-- Parameter-free Schur kernel `(z · z')(1 + b · b') / 2`. -/
def schurKernel {dz db : ℕ} (z z' : Fin dz → ℝ) (b b' : Fin db → ℝ) : ℝ :=
  dot z z' * (1 + dot b b') / 2

/-- Tensor feature map `Φ(z, b) = (z, z ⊗ b) / √2` on `Fin dz ⊕ (Fin dz × Fin db)`. -/
def schurFeature {dz db : ℕ} (z : Fin dz → ℝ) (b : Fin db → ℝ) :
    Fin dz ⊕ (Fin dz × Fin db) → ℝ
  | Sum.inl a => z a / Real.sqrt 2
  | Sum.inr (a, c) => (z a * b c) / Real.sqrt 2

theorem schurKernel_eq_feature_inner {dz db : ℕ} (z z' : Fin dz → ℝ) (b b' : Fin db → ℝ) :
    schurKernel z z' b b' =
      ∑ p : Fin dz ⊕ (Fin dz × Fin db), schurFeature z b p * schurFeature z' b' p := by
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
  have h2 : (Real.sqrt 2) * (Real.sqrt 2) = 2 := Real.mul_self_sqrt (by positivity)
  have hleft : ∑ a : Fin dz, schurFeature z b (Sum.inl a) * schurFeature z' b' (Sum.inl a) =
      dot z z' / 2 := by
    unfold schurFeature dot
    rw [div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [div_mul_div_comm, h2, div_eq_mul_inv]
  have hright : ∑ a : Fin dz, ∑ c : Fin db,
      schurFeature z b (Sum.inr (a, c)) * schurFeature z' b' (Sum.inr (a, c)) =
      (dot z z' * dot b b') / 2 := by
    unfold schurFeature dot
    have hterm : ∀ a : Fin dz, ∀ c : Fin db,
        (z a * b c) / Real.sqrt 2 * ((z' a * b' c) / Real.sqrt 2) =
        ((z a * z' a) * (b c * b' c)) / 2 := by
      intro a c
      rw [div_mul_div_comm, h2]
      ring
    simp_rw [hterm, div_eq_mul_inv, ← Finset.sum_mul, ← Finset.mul_sum]
    congr 1
    rw [Finset.sum_mul]
  rw [hleft, hright]
  unfold schurKernel
  ring

theorem doubleCenter_schur_psd {n dz db : ℕ}
    (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) (w : Fin n → ℝ) :
    0 ≤ ∑ i : Fin n, ∑ j : Fin n,
      w i * w j * doubleCenter (fun p q => schurKernel (z p) (z q) (b p) (b q)) i j := by
  let Φ : Fin n → (Fin dz ⊕ (Fin dz × Fin db)) → ℝ := fun i p => schurFeature (z i) (b i) p
  let Φc : Fin n → (Fin dz ⊕ (Fin dz × Fin db)) → ℝ :=
    fun i p => Φ i p - (∑ k : Fin n, Φ k p) / (n : ℝ)
  have hgram : ∀ i j : Fin n,
      doubleCenter (fun p q => schurKernel (z p) (z q) (b p) (b q)) i j =
      ∑ p : Fin dz ⊕ (Fin dz × Fin db), Φc i p * Φc j p := by
    intro i j
    have hK : ∀ p q : Fin n, schurKernel (z p) (z q) (b p) (b q) =
        ∑ r : Fin dz ⊕ (Fin dz × Fin db), Φ p r * Φ q r :=
      fun p q => schurKernel_eq_feature_inner (z p) (z q) (b p) (b q)
    unfold doubleCenter
    simp_rw [hK]
    dsimp only [Φc]
    have h1 : ∀ r : Fin dz ⊕ (Fin dz × Fin db),
        (Φ i r - (∑ k : Fin n, Φ k r) / ↑n) * (Φ j r - (∑ l : Fin n, Φ l r) / ↑n) =
        Φ i r * Φ j r - Φ i r * ((∑ l : Fin n, Φ l r) / ↑n) -
        ((∑ k : Fin n, Φ k r) / ↑n) * Φ j r +
        ((∑ k : Fin n, Φ k r) * (∑ l : Fin n, Φ l r)) / (↑n * ↑n) := by
      intro r; ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have ha : (∑ k : Fin n, ∑ r, Φ i r * Φ k r) / ↑n =
        ∑ r, Φ i r * ((∑ l : Fin n, Φ l r) / ↑n) := by
      rw [Finset.sum_comm, div_eq_mul_inv, Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [← Finset.mul_sum, div_eq_mul_inv, mul_assoc]
    have hb : (∑ k : Fin n, ∑ r, Φ k r * Φ j r) / ↑n =
        ∑ r, ((∑ k : Fin n, Φ k r) / ↑n) * Φ j r := by
      rw [Finset.sum_comm, div_eq_mul_inv, Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [← Finset.sum_mul, div_eq_mul_inv]; ring
    have hc : (∑ k : Fin n, ∑ l : Fin n, ∑ r, Φ k r * Φ l r) / (↑n * ↑n) =
        ∑ r, ((∑ k : Fin n, Φ k r) * (∑ l : Fin n, Φ l r)) / (↑n * ↑n) := by
      have hswap : ∑ k : Fin n, ∑ l : Fin n, ∑ r, Φ k r * Φ l r =
          ∑ r, (∑ k : Fin n, Φ k r) * (∑ l : Fin n, Φ l r) := by
        calc ∑ k : Fin n, ∑ l : Fin n, ∑ r, Φ k r * Φ l r
            = ∑ k : Fin n, ∑ r, ∑ l : Fin n, Φ k r * Φ l r :=
              Finset.sum_congr rfl fun k _ => Finset.sum_comm
          _ = ∑ r, ∑ k : Fin n, ∑ l : Fin n, Φ k r * Φ l r := Finset.sum_comm
          _ = ∑ r, (∑ k : Fin n, Φ k r) * (∑ l : Fin n, Φ l r) := by
              refine Finset.sum_congr rfl fun r _ => ?_
              simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
      rw [hswap, div_eq_mul_inv, Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => by rw [div_eq_mul_inv]
    rw [ha, hb, hc]
  simp_rw [hgram]
  have hsq : ∑ i : Fin n, ∑ j : Fin n, w i * w j * ∑ p, Φc i p * Φc j p =
      ∑ p : Fin dz ⊕ (Fin dz × Fin db), (∑ i : Fin n, w i * Φc i p) ^ 2 := by
    calc ∑ i : Fin n, ∑ j : Fin n, w i * w j * ∑ p, Φc i p * Φc j p
        = ∑ i : Fin n, ∑ j : Fin n, ∑ p, (w i * Φc i p) * (w j * Φc j p) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => by ring
      _ = ∑ i : Fin n, ∑ p, ∑ j : Fin n, (w i * Φc i p) * (w j * Φc j p) :=
          Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ p, ∑ i : Fin n, ∑ j : Fin n, (w i * Φc i p) * (w j * Φc j p) := Finset.sum_comm
      _ = ∑ p, (∑ i : Fin n, w i * Φc i p) ^ 2 := by
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]
  rw [hsq]
  exact Finset.sum_nonneg fun p _ => sq_nonneg _

/-- Inductive centered query cross-kernel `k_q(j) = (s_q(j) − mean(s_q) − colMean(S, j) + grandMean(S)) / scale`. -/
def inductiveCenteredQuery {n : ℕ} (scale : ℝ) (S : Fin n → Fin n → ℝ)
    (sq : Fin n → ℝ) (j : Fin n) : ℝ :=
  (sq j - (∑ k : Fin n, sq k) / n - (∑ k : Fin n, S k j) / n +
    (∑ k : Fin n, ∑ l : Fin n, S k l) / ((n : ℝ) * n)) / scale

theorem inductiveCenteredQuery_shift_inv {n : ℕ} (hn : 0 < n) (scale cS cq : ℝ)
    (S : Fin n → Fin n → ℝ) (sq : Fin n → ℝ) (j : Fin n) :
    inductiveCenteredQuery scale (fun p q => S p q + cS) (fun k => sq k + cq) j =
      inductiveCenteredQuery scale S sq j := by
  unfold inductiveCenteredQuery
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp_rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  congr 1
  field_simp
  ring

theorem inductiveCenteredQuery_sum_zero {n : ℕ} (hn : 0 < n) (scale : ℝ)
    (S : Fin n → Fin n → ℝ) (sq : Fin n → ℝ) :
    ∑ j : Fin n, inductiveCenteredQuery scale S sq j = 0 := by
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hdiv : ∀ j : Fin n, inductiveCenteredQuery scale S sq j =
      (sq j - (∑ k : Fin n, sq k) / ↑n - (∑ k : Fin n, S k j) / ↑n +
        (∑ k : Fin n, ∑ l : Fin n, S k l) / (↑n * ↑n)) * scale⁻¹ :=
    fun j => div_eq_mul_inv _ _
  simp_rw [hdiv]
  rw [← Finset.sum_mul]
  have hnum : ∑ j : Fin n,
      (sq j - (∑ k : Fin n, sq k) / ↑n - (∑ k : Fin n, S k j) / ↑n +
        (∑ k : Fin n, ∑ l : Fin n, S k l) / (↑n * ↑n)) = 0 := by
    simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
             Fintype.card_fin, nsmul_eq_mul]
    have hswap : ∑ j : Fin n, (∑ k : Fin n, S k j) / ↑n =
        (∑ k : Fin n, ∑ l : Fin n, S k l) / ↑n := by
      have h1 : ∀ j : Fin n, (∑ k : Fin n, S k j) / (n : ℝ) = (∑ k : Fin n, S k j) * (n : ℝ)⁻¹ :=
        fun j => div_eq_mul_inv _ _
      simp_rw [h1]
      rw [← Finset.sum_mul, Finset.sum_comm, div_eq_mul_inv]
    rw [hswap]
    field_simp
    ring
  rw [hnum, zero_mul]

/-- Closed-form leave-one-out self-excluded reference centering formula from `C = doubleCenter S`. -/
def looCenteredFormula {n : ℕ} (scale : ℝ) (S : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  if i = j then 0
  else ((n : ℝ) / (scale * ((n : ℝ) - 1))) *
    (doubleCenter S i j + doubleCenter S i i / ((n : ℝ) - 1))

/-- Direct leave-one-out centering of reference `i` against the remaining `n − 1` references `k ≠ i`. -/
def looCenteredDirect {n : ℕ} (scale : ℝ) (S : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  if i = j then 0
  else
    let rowSum := (∑ k : Fin n, S i k) - S i i
    let colSum := (∑ k : Fin n, S k j) - S i j
    let grandSum := (∑ k : Fin n, ∑ l : Fin n, S k l) - (∑ k : Fin n, S i k) -
      (∑ k : Fin n, S k i) + S i i
    (S i j - rowSum / ((n : ℝ) - 1) - colSum / ((n : ℝ) - 1) +
      grandSum / (((n : ℝ) - 1) * ((n : ℝ) - 1))) / scale

theorem looCentered_eq_direct {n : ℕ} (hn2 : 2 ≤ n) (scale : ℝ) (hscale : scale ≠ 0)
    (S : Fin n → Fin n → ℝ) (hsym : ∀ a b, S a b = S b a) (i j : Fin n) :
    looCenteredFormula scale S i j = looCenteredDirect scale S i j := by
  unfold looCenteredFormula looCenteredDirect
  split_ifs with hij
  · rfl
  · unfold doubleCenter
    have hn_ne : (n : ℝ) ≠ 0 := by
      have : (0 : ℝ) < n := by exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) hn2)
      exact this.ne'
    have hnm1_ne : (n : ℝ) - 1 ≠ 0 := by
      have : (2 : ℝ) ≤ n := by exact_mod_cast hn2
      linarith
    have hrow_eq : ∑ k : Fin n, S k i = ∑ k : Fin n, S i k :=
      Finset.sum_congr rfl fun k _ => hsym k i
    have hcol_eq : ∑ k : Fin n, S j k = ∑ k : Fin n, S k j :=
      Finset.sum_congr rfl fun k _ => hsym j k
    rw [hrow_eq]
    field_simp
    ring

/-- **Theorem 5 — Centered Inductive Insertion, Leave-One-Out Centering & Schur Geometry.** -/
theorem centered_inductive_schur_geometry {n dz db : ℕ} (hn2 : 2 ≤ n) :
    (∀ (z z' : Fin dz → ℝ) (b b' : Fin db → ℝ),
      schurKernel z z' b b' =
        ∑ p : Fin dz ⊕ (Fin dz × Fin db), schurFeature z b p * schurFeature z' b' p) ∧
    (∀ (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) (w : Fin n → ℝ),
      0 ≤ ∑ i : Fin n, ∑ j : Fin n,
        w i * w j * doubleCenter (fun p q => schurKernel (z p) (z q) (b p) (b q)) i j) ∧
    (∀ (scale cS cq : ℝ) (S : Fin n → Fin n → ℝ) (sq : Fin n → ℝ) (j : Fin n),
      inductiveCenteredQuery scale (fun p q => S p q + cS) (fun k => sq k + cq) j =
        inductiveCenteredQuery scale S sq j) ∧
    (∀ (scale : ℝ) (S : Fin n → Fin n → ℝ) (sq : Fin n → ℝ),
      ∑ j : Fin n, inductiveCenteredQuery scale S sq j = 0) ∧
    (∀ (scale : ℝ), scale ≠ 0 → ∀ (S : Fin n → Fin n → ℝ), (∀ a b, S a b = S b a) →
      ∀ i j : Fin n, looCenteredFormula scale S i j = looCenteredDirect scale S i j) := by
  have hn : 0 < n := lt_of_lt_of_le (by decide : 0 < 2) hn2
  exact ⟨schurKernel_eq_feature_inner, doubleCenter_schur_psd,
         inductiveCenteredQuery_shift_inv hn, inductiveCenteredQuery_sum_zero hn,
         fun scale hsc S hsym i j => looCentered_eq_direct hn2 scale hsc S hsym i j⟩

end InductiveSchurGeometry

end

end Molecular3D.FullFieldLattice

#print axioms Molecular3D.FullFieldLattice.centered_full_field_geometry
#print axioms Molecular3D.FullFieldLattice.centered_clr_positive
#print axioms Molecular3D.FullFieldLattice.centered_weighted_free_capital_ascent
#print axioms Molecular3D.FullFieldLattice.certified_full_field_step_ascent
#print axioms Molecular3D.FullFieldLattice.certified_full_field_step_ascent_tol
#print axioms Molecular3D.FullFieldLattice.centered_inductive_schur_geometry
