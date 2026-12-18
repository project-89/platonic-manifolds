import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Sqrt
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
# M3D-18 · Reciprocal Cross-Modal Living Coupled-Oscillator Lattice

PROVEN (Lean 4) under stated mathematical premises, directly extending
`Foundation.Rung0.JointCoherenceAscent` and `Foundation.Rung0.SettledLattice`:

1. **`centered_cross_geometry`:** For independent orthogonal transformations
   `Qu ∈ O(du)`, `Qv ∈ O(dv)`, the centered reciprocal cross-coherence
   `C_×(U, V) = (β / 2) ‖(HU)ᵀ (HV)‖_F²` is gauge-invariant, equals the
   centered-Gram inner product `(β / 2) ⟨H G_U H, H G_V H⟩`, vanishes when
   either sheet is constant, and satisfies the crowding domination bound
   `C_×(U, V) ≤ (ρ / 4)(λ_U ‖G_U‖_F² + λ_V ‖G_V‖_F²)` whenever
   `0 ≤ β ≤ ρ √(λ_U λ_V)`.
2. **`weighted_reciprocal_free_capital_ascent`:** Along any smooth two-sheet
   trajectory `(U, V, x, y)` of unit-sphere oscillators and positive bond
   amplitudes evolving under tangent-projected reciprocal fields and
   envelope-weighted bulk CLR (`clrDrift`), the coupled free coherence capital
   `F = F_U + F_V + C_×` satisfies the exact nonnegative derivative identity
   `dF/dt ≥ 0`, with explicit decomposition into chemical, environmental, and
   reciprocal cross-work contributions.
3. **`certified_reciprocal_step_ascent`:** Using `SettledLattice.clrCostSlope_strictMonoOn`
   and `clrCost_hasDerivAt`, prove convexity `clrCost r x' - clrCost r x ≤ clrCostSlope r x' * (x' - x)`,
   deduce `F(S') - F(S) ≥ D_lower(S, S')`, and prove monotone capital ascent
   across any discrete sequence of positive states passing the certified gate.
4. **`reciprocal_midpoint_equivariance_and_decoupling`:** By induction over
   simultaneous projected midpoint steps, prove joint vertex-permutation
   equivariance, exact `β = 0` molecular decoupling from `(V, L)`, and
   transported-mark equivariance + multiset conservation of edge rank assignment.

These theorems certify the mathematical identities, convexity bounds, and
symmetries of M3D-18; empirical transfer on the 1,011-drug cohort is tested
separately.
-/

namespace Molecular3D.ReciprocalLattice

open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice

noncomputable section

/-! ### Common Euclidean Helpers -/

def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ := ∑ a : Fin d, x a * y a

def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ := dot x x

def matVec {d : ℕ} (Q : Fin d → Fin d → ℝ) (x : Fin d → ℝ) (a : Fin d) : ℝ :=
  ∑ b : Fin d, Q a b * x b

def gram {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) : ℝ := dot (u i) (u j)

def gramFrobSq {n d : ℕ} (u : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, gram u i j ^ 2

def centerRow {n d : ℕ} (u : Fin n → Fin d → ℝ) (i : Fin n) (a : Fin d) : ℝ :=
  u i a - (∑ k : Fin n, u k a) / n

def centeredGram {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) : ℝ :=
  dot (centerRow u i) (centerRow u j)

def doubleCenter {n : ℕ} (M : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  M i j - (∑ k : Fin n, M i k) / n - (∑ k : Fin n, M k j) / n +
    (∑ k : Fin n, ∑ l : Fin n, M k l) / ((n : ℝ) * n)

def crossCoherence {n du dv : ℕ} (β : ℝ) (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) : ℝ :=
  (β / 2) * ∑ a : Fin du, ∑ b : Fin dv, (∑ i : Fin n, centerRow u i a * centerRow v i b) ^ 2

/-! ### 1. Centered Cross-Coherence Geometry & Crowding Domination -/

section CrossGeometry

private theorem dot_comm {d : ℕ} (x y : Fin d → ℝ) : dot x y = dot y x :=
  Finset.sum_congr rfl fun _ _ => mul_comm _ _

private theorem dot_sub_left {d : ℕ} (x y z : Fin d → ℝ) :
    dot (fun a => x a - y a) z = dot x z - dot y z := by
  unfold dot
  simp_rw [sub_mul, Finset.sum_sub_distrib]

private theorem dot_sub_right {d : ℕ} (x y z : Fin d → ℝ) :
    dot x (fun a => y a - z a) = dot x y - dot x z := by
  unfold dot
  simp_rw [mul_sub, Finset.sum_sub_distrib]

private theorem dot_div_left {d : ℕ} (x y : Fin d → ℝ) (r : ℝ) :
    dot (fun a => x a / r) y = dot x y / r := by
  unfold dot
  rw [div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => by ring

private theorem dot_div_right {d : ℕ} (x y : Fin d → ℝ) (r : ℝ) :
    dot x (fun a => y a / r) = dot x y / r := by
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

theorem centeredGram_eq_doubleCenter {n d : ℕ} (u : Fin n → Fin d → ℝ) (i j : Fin n) :
    centeredGram u i j = doubleCenter (gram u) i j := by
  unfold centeredGram centerRow doubleCenter gram
  rw [dot_sub_left, dot_sub_right, dot_sub_right]
  rw [dot_div_left, dot_div_right, dot_div_left, dot_div_right]
  rw [dot_sum_left, dot_sum_right, dot_sum_left]
  simp_rw [dot_sum_right]
  rw [div_div]
  ring

theorem crossCoherence_eq_centeredGram {n du dv : ℕ} (β : ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) :
    crossCoherence β u v =
      (β / 2) * ∑ i : Fin n, ∑ j : Fin n, centeredGram u i j * centeredGram v i j := by
  unfold crossCoherence centeredGram dot
  congr 1
  calc ∑ a : Fin du, ∑ b : Fin dv, (∑ i : Fin n, centerRow u i a * centerRow v i b) ^ 2
      = ∑ a : Fin du, ∑ b : Fin dv, ∑ i : Fin n, ∑ j : Fin n,
          (centerRow u i a * centerRow v i b) * (centerRow u j a * centerRow v j b) := by
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
    _ = ∑ a : Fin du, ∑ i : Fin n, ∑ b : Fin dv, ∑ j : Fin n,
          (centerRow u i a * centerRow v i b) * (centerRow u j a * centerRow v j b) :=
        Finset.sum_congr rfl fun a _ => Finset.sum_comm
    _ = ∑ i : Fin n, ∑ a : Fin du, ∑ b : Fin dv, ∑ j : Fin n,
          (centerRow u i a * centerRow v i b) * (centerRow u j a * centerRow v j b) :=
        Finset.sum_comm
    _ = ∑ i : Fin n, ∑ a : Fin du, ∑ j : Fin n, ∑ b : Fin dv,
          (centerRow u i a * centerRow v i b) * (centerRow u j a * centerRow v j b) :=
        Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => Finset.sum_comm
    _ = ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin du, ∑ b : Fin dv,
          (centerRow u i a * centerRow v i b) * (centerRow u j a * centerRow v j b) :=
        Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ i : Fin n, ∑ j : Fin n,
          (∑ a : Fin du, centerRow u i a * centerRow u j a) *
          (∑ b : Fin dv, centerRow v i b * centerRow v j b) := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => by ring

theorem crossCoherence_ortho_invariant {n du dv : ℕ} (β : ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ)
    (Qu : Fin du → Fin du → ℝ) (Qv : Fin dv → Fin dv → ℝ)
    (hQu : ∀ x y : Fin du → ℝ, dot (matVec Qu x) (matVec Qu y) = dot x y)
    (hQv : ∀ x y : Fin dv → ℝ, dot (matVec Qv x) (matVec Qv y) = dot x y) :
    crossCoherence β (fun i => matVec Qu (u i)) (fun i => matVec Qv (v i)) =
      crossCoherence β u v := by
  rw [crossCoherence_eq_centeredGram, crossCoherence_eq_centeredGram]
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [centeredGram_eq_doubleCenter, centeredGram_eq_doubleCenter,
      centeredGram_eq_doubleCenter, centeredGram_eq_doubleCenter]
  have hgu : gram (fun k => matVec Qu (u k)) = gram u := by
    funext p q; exact hQu (u p) (u q)
  have hgv : gram (fun k => matVec Qv (v k)) = gram v := by
    funext p q; exact hQv (v p) (v q)
  rw [hgu, hgv]

private theorem centerRow_const {n d : ℕ} (hn : 0 < n) (c : Fin d → ℝ) (i : Fin n) (a : Fin d) :
    centerRow (fun _ : Fin n => c) i a = 0 := by
  unfold centerRow
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  field_simp
  ring

private theorem sum_sub_mean_sq_le {n : ℕ} (f : Fin n → ℝ) :
    ∑ i : Fin n, (f i - (∑ k : Fin n, f k) / n) ^ 2 ≤ ∑ i : Fin n, f i ^ 2 := by
  by_cases hn : n = 0
  · subst hn; simp
  · have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
    set μ := (∑ k : Fin n, f k) / n
    have hsum : ∑ i : Fin n, (f i - μ) ^ 2 = (∑ i : Fin n, f i ^ 2) - n * μ ^ 2 := by
      have h1 : ∀ i : Fin n, (f i - μ) ^ 2 = f i ^ 2 - 2 * μ * f i + μ ^ 2 := fun i => by ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
               Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hμ : ∑ k : Fin n, f k = n * μ := by
        dsimp only [μ]
        field_simp [hn_pos.ne']
      rw [hμ]
      ring
    rw [hsum]
    have hnn : 0 ≤ (n : ℝ) * μ ^ 2 := by positivity
    linarith

private theorem doubleCenter_frobSq_le {n : ℕ} (M : Fin n → Fin n → ℝ) :
    ∑ i : Fin n, ∑ j : Fin n, doubleCenter M i j ^ 2 ≤
      ∑ i : Fin n, ∑ j : Fin n, M i j ^ 2 := by
  let M1 : Fin n → Fin n → ℝ := fun i j => M i j - (∑ k : Fin n, M i k) / n
  have hdc : ∀ i j : Fin n, doubleCenter M i j = M1 i j - (∑ k : Fin n, M1 k j) / n := by
    intro i j
    unfold doubleCenter M1
    simp_rw [Finset.sum_sub_distrib]
    have hdiv : ∑ k : Fin n, (∑ l : Fin n, M k l) / (n : ℝ) =
        (∑ k : Fin n, ∑ l : Fin n, M k l) / (n : ℝ) := by
      rw [div_eq_mul_inv, Finset.sum_mul]
      refine Finset.sum_congr rfl fun k _ => by rw [div_eq_mul_inv]
    rw [hdiv, sub_div, div_div]
    ring
  calc ∑ i : Fin n, ∑ j : Fin n, doubleCenter M i j ^ 2
      = ∑ j : Fin n, ∑ i : Fin n, (M1 i j - (∑ k : Fin n, M1 k j) / n) ^ 2 := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
        rw [hdc i j]
    _ ≤ ∑ j : Fin n, ∑ i : Fin n, M1 i j ^ 2 :=
        Finset.sum_le_sum fun j _ => sum_sub_mean_sq_le (fun i => M1 i j)
    _ = ∑ i : Fin n, ∑ j : Fin n, (M i j - (∑ k : Fin n, M i k) / n) ^ 2 := Finset.sum_comm
    _ ≤ ∑ i : Fin n, ∑ j : Fin n, M i j ^ 2 :=
        Finset.sum_le_sum fun i _ => sum_sub_mean_sq_le (fun j => M i j)

/-- **Theorem 1 — Centered Cross-Coherence Geometry & Crowding Domination.**
For `n > 0`, independent orthogonal gauge transformations `Qu ∈ O(du)` and `Qv ∈ O(dv)`,
and coupling scale `0 ≤ β ≤ ρ √(lu lv)` with `ρ, lu, lv ≥ 0`:
1. Exact centered-Gram identity `C_×(U, V) = (β / 2) ⟨H G_U H, H G_V H⟩`,
2. Exact `O(du) × O(dv)` gauge invariance,
3. Exact vanishing whenever either sheet is spatially constant,
4. Exact crowding domination `C_×(U, V) ≤ (ρ / 4)(lu ‖G_U‖_F² + lv ‖G_V‖_F²)`. -/
theorem centered_cross_geometry {n du dv : ℕ} (hn : 0 < n) (β ρ lu lv : ℝ)
    (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hlu : 0 ≤ lu) (hlv : 0 ≤ lv)
    (hscale : β ≤ ρ * Real.sqrt (lu * lv))
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) :
    (crossCoherence β u v =
      (β / 2) * ∑ i : Fin n, ∑ j : Fin n, centeredGram u i j * centeredGram v i j) ∧
    (∀ (Qu : Fin du → Fin du → ℝ) (Qv : Fin dv → Fin dv → ℝ),
      (∀ x y, dot (matVec Qu x) (matVec Qu y) = dot x y) →
      (∀ x y, dot (matVec Qv x) (matVec Qv y) = dot x y) →
      crossCoherence β (fun i => matVec Qu (u i)) (fun i => matVec Qv (v i)) =
        crossCoherence β u v) ∧
    ((∀ c : Fin du → ℝ, crossCoherence β (fun _ => c) v = 0) ∧
     (∀ c : Fin dv → ℝ, crossCoherence β u (fun _ => c) = 0)) ∧
    (crossCoherence β u v ≤ (ρ / 4) * (lu * gramFrobSq u + lv * gramFrobSq v)) := by
  refine ⟨crossCoherence_eq_centeredGram β u v,
          fun Qu Qv hQu hQv => crossCoherence_ortho_invariant β u v Qu Qv hQu hQv,
          ⟨?_, ?_⟩, ?_⟩
  · intro c
    unfold crossCoherence
    have hz : ∑ a : Fin du, ∑ b : Fin dv,
        (∑ i : Fin n, centerRow (fun _ => c) i a * centerRow v i b) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun a _ => Finset.sum_eq_zero fun b _ => ?_
      have hi : ∑ i : Fin n, centerRow (fun _ => c) i a * centerRow v i b = 0 :=
        Finset.sum_eq_zero fun i _ => by rw [centerRow_const hn c i a, zero_mul]
      rw [hi]; ring
    rw [hz, mul_zero]
  · intro c
    unfold crossCoherence
    have hz : ∑ a : Fin du, ∑ b : Fin dv,
        (∑ i : Fin n, centerRow u i a * centerRow (fun _ => c) i b) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun a _ => Finset.sum_eq_zero fun b _ => ?_
      have hi : ∑ i : Fin n, centerRow u i a * centerRow (fun _ => c) i b = 0 :=
        Finset.sum_eq_zero fun i _ => by rw [centerRow_const hn c i b, mul_zero]
      rw [hi]; ring
    rw [hz, mul_zero]
  · rw [crossCoherence_eq_centeredGram]
    set S := ∑ i : Fin n, ∑ j : Fin n, centeredGram u i j * centeredGram v i j
    set Au := ∑ i : Fin n, ∑ j : Fin n, centeredGram u i j ^ 2
    set Av := ∑ i : Fin n, ∑ j : Fin n, centeredGram v i j ^ 2
    have hAu_nn : 0 ≤ Au := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
    have hAv_nn : 0 ≤ Av := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
    have hCS : S ^ 2 ≤ Au * Av := by
      have hprod : S = ∑ p : Fin n × Fin n, centeredGram u p.1 p.2 * centeredGram v p.1 p.2 := by
        simpa [S] using (Fintype.sum_prod_type
          (fun p : Fin n × Fin n => centeredGram u p.1 p.2 * centeredGram v p.1 p.2)).symm
      have hAu_p : Au = ∑ p : Fin n × Fin n, centeredGram u p.1 p.2 ^ 2 := by
        simpa [Au] using (Fintype.sum_prod_type
          (fun p : Fin n × Fin n => centeredGram u p.1 p.2 ^ 2)).symm
      have hAv_p : Av = ∑ p : Fin n × Fin n, centeredGram v p.1 p.2 ^ 2 := by
        simpa [Av] using (Fintype.sum_prod_type
          (fun p : Fin n × Fin n => centeredGram v p.1 p.2 ^ 2)).symm
      rw [hprod, hAu_p, hAv_p]
      exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun p : Fin n × Fin n => centeredGram u p.1 p.2)
        (fun p : Fin n × Fin n => centeredGram v p.1 p.2)
    have hAu_le : Au ≤ gramFrobSq u := by
      unfold gramFrobSq
      have heq : Au = ∑ i : Fin n, ∑ j : Fin n, doubleCenter (gram u) i j ^ 2 :=
        Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
          rw [centeredGram_eq_doubleCenter]
      rw [heq]
      exact doubleCenter_frobSq_le (gram u)
    have hAv_le : Av ≤ gramFrobSq v := by
      unfold gramFrobSq
      have heq : Av = ∑ i : Fin n, ∑ j : Fin n, doubleCenter (gram v) i j ^ 2 :=
        Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
          rw [centeredGram_eq_doubleCenter]
      rw [heq]
      exact doubleCenter_frobSq_le (gram v)
    have hS_le : S ≤ Real.sqrt (gramFrobSq u * gramFrobSq v) := by
      have h1 : S ^ 2 ≤ gramFrobSq u * gramFrobSq v :=
        le_trans hCS (mul_le_mul hAu_le hAv_le hAv_nn (le_trans hAu_nn hAu_le))
      have h2 : S ≤ Real.sqrt (S ^ 2) := by
        rw [Real.sqrt_sq_eq_abs]; exact le_abs_self S
      exact le_trans h2 (Real.sqrt_le_sqrt h1)
    have hGu_nn : 0 ≤ gramFrobSq u := le_trans hAu_nn hAu_le
    have hGv_nn : 0 ≤ gramFrobSq v := le_trans hAv_nn hAv_le
    have hsqrt_prod :
        Real.sqrt (lu * lv) * Real.sqrt (gramFrobSq u * gramFrobSq v) =
          Real.sqrt (lu * gramFrobSq u) * Real.sqrt (lv * gramFrobSq v) := by
      rw [Real.sqrt_mul hlu, Real.sqrt_mul hGu_nn, Real.sqrt_mul hlu, Real.sqrt_mul hlv]
      ring
    have hamgm :
        2 * (Real.sqrt (lu * gramFrobSq u) * Real.sqrt (lv * gramFrobSq v)) ≤
          lu * gramFrobSq u + lv * gramFrobSq v := by
      have hsq : 0 ≤ (Real.sqrt (lu * gramFrobSq u) - Real.sqrt (lv * gramFrobSq v)) ^ 2 :=
        sq_nonneg _
      have ha : Real.sqrt (lu * gramFrobSq u) ^ 2 = lu * gramFrobSq u :=
        Real.sq_sqrt (mul_nonneg hlu hGu_nn)
      have hb : Real.sqrt (lv * gramFrobSq v) ^ 2 = lv * gramFrobSq v :=
        Real.sq_sqrt (mul_nonneg hlv hGv_nn)
      nlinarith
    have hstep1 : β * S ≤ ρ * Real.sqrt (lu * lv) * Real.sqrt (gramFrobSq u * gramFrobSq v) := by
      by_cases hSpos : 0 ≤ S
      · exact mul_le_mul hscale hS_le hSpos (mul_nonneg hρ (Real.sqrt_nonneg _))
      · have hL : β * S ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hβ (le_of_not_ge hSpos)
        have hR : 0 ≤ ρ * Real.sqrt (lu * lv) * Real.sqrt (gramFrobSq u * gramFrobSq v) :=
          mul_nonneg (mul_nonneg hρ (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)
        linarith
    have hstep2 : ρ * (Real.sqrt (lu * lv) * Real.sqrt (gramFrobSq u * gramFrobSq v)) ≤
        (ρ / 2) * (lu * gramFrobSq u + lv * gramFrobSq v) := by
      rw [hsqrt_prod]
      nlinarith
    linarith

end CrossGeometry

/-! ### 2. Envelope-Weighted Reciprocal Free Coherence Capital Ascent -/

section ContinuousAscent

variable {n du dv mu mv : ℕ}

/-- Single-sheet envelope-weighted free coherence capital on `m` undirected edges. -/
def sheetFreeCapital {d m : ℕ} (r lc : ℝ) (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : Fin n → Fin d → ℝ) (x : Fin m → ℝ) : ℝ :=
  (∑ e : Fin m, env e * (x e * dot (u (src e)) (u (dst e)) - clrCost r (x e))) -
    (lc / 4) * gramFrobSq u

/-- Total coupled two-sheet free coherence capital `F = F_U + F_V + C_×`. -/
def totalFreeCapital (r lu lv β : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ)
    (x : Fin mu → ℝ) (y : Fin mv → ℝ) : ℝ :=
  sheetFreeCapital r lu srcU dstU envU u x +
    sheetFreeCapital r lv srcV dstV envV v y +
    crossCoherence β u v

/-- Effective reciprocal field `A_U = K U - λ_U U (Uᵀ U) + β (HV)((HV)ᵀ HU)` on row `i`. -/
def fieldU (lu β : ℝ) (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) (x : Fin mu → ℝ)
    (i : Fin n) (a : Fin du) : ℝ :=
  (∑ e : Fin mu, ((if srcU e = i then envU e * x e * u (dstU e) a else 0) +
                  (if dstU e = i then envU e * x e * u (srcU e) a else 0))) -
    lu * (∑ j : Fin n, gram u i j * u j a) +
    β * (∑ j : Fin n, centeredGram v i j * centerRow u j a)

/-- Effective reciprocal field `A_V = L V - λ_V V (Vᵀ V) + β (HU)((HU)ᵀ HV)` on row `i`. -/
def fieldV (lv β : ℝ) (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) (y : Fin mv → ℝ)
    (i : Fin n) (b : Fin dv) : ℝ :=
  (∑ e : Fin mv, ((if srcV e = i then envV e * y e * v (dstV e) b else 0) +
                  (if dstV e = i then envV e * y e * v (srcV e) b else 0))) -
    lv * (∑ j : Fin n, gram v i j * v j b) +
    β * (∑ j : Fin n, centeredGram u i j * centerRow v j b)

/-- Tangent projection onto the unit sphere `T_z S^{d-1}`: `Π_z(A) = A - (z · A) z`. -/
def tanProj {d : ℕ} (z A : Fin d → ℝ) (a : Fin d) : ℝ :=
  A a - dot z A * z a

private theorem dot_tanProj_eq_normSq {d : ℕ} (z A : Fin d → ℝ) (hz : normSq z = 1) :
    dot A (tanProj z A) = normSq (tanProj z A) := by
  have h1 : dot A (tanProj z A) = normSq A - dot z A ^ 2 := by
    unfold tanProj normSq
    unfold dot
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    have hc : ∑ a : Fin d, A a * ((∑ b : Fin d, z b * A b) * z a) =
        (∑ b : Fin d, z b * A b) * (∑ a : Fin d, z a * A a) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hc, sq]
  have h2 : normSq (tanProj z A) = normSq A - dot z A ^ 2 := by
    unfold tanProj
    unfold normSq dot
    have hexp : ∀ a : Fin d, (A a - (∑ b : Fin d, z b * A b) * z a) *
        (A a - (∑ b : Fin d, z b * A b) * z a) =
        A a * A a - 2 * (∑ b : Fin d, z b * A b) * (z a * A a) +
        (∑ b : Fin d, z b * A b) ^ 2 * (z a * z a) := fun a => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hz' : ∑ a : Fin d, z a * z a = 1 := hz
    rw [hz']
    ring
  rw [h1, h2]

private theorem hasDerivAt_dot {d : ℕ} (x y : ℝ → Fin d → ℝ) (xd yd : Fin d → ℝ) (t : ℝ)
    (hx : ∀ a, HasDerivAt (fun s => x s a) (xd a) t)
    (hy : ∀ a, HasDerivAt (fun s => y s a) (yd a) t) :
    HasDerivAt (fun s => dot (x s) (y s)) (dot xd (y t) + dot (x t) yd) t := by
  unfold dot
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun a _ => (hx a).fun_mul (hy a))
  have heq : ∑ a : Fin d, (xd a * y t a + x t a * yd a) =
      (∑ a : Fin d, xd a * y t a) + ∑ a : Fin d, x t a * yd a := Finset.sum_add_distrib
  simpa only [heq] using hsum

private theorem hasDerivAt_gramFrobSq {d : ℕ} (u : ℝ → Fin n → Fin d → ℝ)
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

private theorem sum_centerRow_zero {d : ℕ} (hn : 0 < n) (u : Fin n → Fin d → ℝ) (a : Fin d) :
    ∑ i : Fin n, centerRow u i a = 0 := by
  unfold centerRow
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  field_simp
  ring

private theorem sum_centeredGram_right_zero {d : ℕ} (hn : 0 < n) (v : Fin n → Fin d → ℝ) (i : Fin n) :
    ∑ j : Fin n, centeredGram v i j = 0 := by
  unfold centeredGram dot
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun b _ => ?_
  rw [← Finset.mul_sum, sum_centerRow_zero hn v b, mul_zero]

private theorem hasDerivAt_crossCoherence (hn : 0 < n) (β : ℝ)
    (u : ℝ → Fin n → Fin du → ℝ) (v : ℝ → Fin n → Fin dv → ℝ)
    (ud : Fin n → Fin du → ℝ) (vd : Fin n → Fin dv → ℝ) (t : ℝ)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a) (ud i a) t)
    (hv : ∀ i b, HasDerivAt (fun s => v s i b) (vd i b) t) :
    HasDerivAt (fun s => crossCoherence β (u s) (v s))
      ((β * ∑ i : Fin n, ∑ a : Fin du, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a) +
       (β * ∑ i : Fin n, ∑ b : Fin dv, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b)) t := by
  have hcu : ∀ i a, HasDerivAt (fun s => centerRow (u s) i a) (centerRow ud i a) t := by
    intro i a
    unfold centerRow
    exact (hu i a).fun_sub ((HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hu k a).div_const (n : ℝ))
  have hcv : ∀ i b, HasDerivAt (fun s => centerRow (v s) i b) (centerRow vd i b) t := by
    intro i b
    unfold centerRow
    exact (hv i b).fun_sub ((HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hv k b).div_const (n : ℝ))
  unfold crossCoherence
  have hraw := (HasDerivAt.fun_sum (u := Finset.univ) fun a _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun b _ =>
      (HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
        (hcu i a).fun_mul (hcv i b)).fun_pow 2).const_mul (β / 2)
  have hval : (β / 2) * ∑ a : Fin du, ∑ b : Fin dv,
        2 * (∑ i : Fin n, centerRow (u t) i a * centerRow (v t) i b) ^ (2 - 1) *
          (∑ i : Fin n, (centerRow ud i a * centerRow (v t) i b +
                         centerRow (u t) i a * centerRow vd i b)) =
      (β * ∑ i : Fin n, ∑ a : Fin du, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a) +
      (β * ∑ i : Fin n, ∑ b : Fin dv, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b) := by
    have hsplit : ∀ a b,
        2 * (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) ^ (2 - 1) *
          (∑ i : Fin n, (centerRow ud i a * centerRow (v t) i b +
                         centerRow (u t) i a * centerRow vd i b)) =
        2 * ((∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              ∑ i : Fin n, centerRow ud i a * centerRow (v t) i b) +
        2 * ((∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              ∑ i : Fin n, centerRow (u t) i a * centerRow vd i b) := by
      intro a b
      rw [pow_one, Finset.sum_add_distrib]
      ring
    simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hUterm : ∑ a : Fin du, ∑ b : Fin dv,
        (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
          (∑ i : Fin n, centerRow ud i a * centerRow (v t) i b) =
        ∑ i : Fin n, ∑ a : Fin du,
          (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a := by
      have h1 : ∀ a : Fin du, ∑ b : Fin dv,
          (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
            (∑ i : Fin n, centerRow ud i a * centerRow (v t) i b) =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * centerRow ud i a := by
        intro a
        calc ∑ b : Fin dv, (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              (∑ i : Fin n, centerRow ud i a * centerRow (v t) i b)
            = ∑ b : Fin dv, ∑ j : Fin n, ∑ i : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow ud i a * centerRow (v t) i b) := by
              refine Finset.sum_congr rfl fun b _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.mul_sum]
          _ = ∑ b : Fin dv, ∑ i : Fin n, ∑ j : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow ud i a * centerRow (v t) i b) :=
              Finset.sum_congr rfl fun b _ => Finset.sum_comm
          _ = ∑ i : Fin n, ∑ b : Fin dv, ∑ j : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow ud i a * centerRow (v t) i b) :=
              Finset.sum_comm
          _ = ∑ i : Fin n, ∑ j : Fin n, ∑ b : Fin dv,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow ud i a * centerRow (v t) i b) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * centerRow ud i a := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun j _ => ?_
              unfold centeredGram dot
              rw [Finset.sum_mul, Finset.sum_mul]
              refine Finset.sum_congr rfl fun b _ => by ring
      have hdrop : ∀ a : Fin du,
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * centerRow ud i a =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a := by
        intro a
        change ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) *
            (ud i a - (∑ k : Fin n, ud k a) / ↑n) =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a
        simp_rw [mul_sub, Finset.sum_sub_distrib]
        have hzero : ∑ i : Fin n,
            (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) *
              ((∑ k : Fin n, ud k a) / ↑n) = 0 := by
          rw [← Finset.sum_mul]
          have hinner : ∑ i : Fin n, ∑ j : Fin n,
              centeredGram (v t) i j * centerRow (u t) j a = 0 := by
            rw [Finset.sum_comm]
            refine Finset.sum_eq_zero fun j _ => ?_
            rw [← Finset.sum_mul]
            have hsym : ∑ i : Fin n, centeredGram (v t) i j = 0 := by
              have hsc : ∀ i : Fin n, centeredGram (v t) i j = centeredGram (v t) j i :=
                fun i => dot_comm _ _
              simp_rw [hsc]
              exact sum_centeredGram_right_zero hn (v t) j
            rw [hsym, zero_mul]
          rw [hinner, zero_mul]
        rw [hzero, sub_zero]
      calc ∑ a : Fin du, ∑ b : Fin dv,
            (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              (∑ i : Fin n, centerRow ud i a * centerRow (v t) i b)
          = ∑ a : Fin du, ∑ i : Fin n,
              (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a :=
            Finset.sum_congr rfl fun a _ => (h1 a).trans (hdrop a)
        _ = ∑ i : Fin n, ∑ a : Fin du,
              (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a :=
            Finset.sum_comm
    have hVterm : ∑ a : Fin du, ∑ b : Fin dv,
        (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
          (∑ i : Fin n, centerRow (u t) i a * centerRow vd i b) =
        ∑ i : Fin n, ∑ b : Fin dv,
          (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b := by
      have h1 : ∀ b : Fin dv, ∑ a : Fin du,
          (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
            (∑ i : Fin n, centerRow (u t) i a * centerRow vd i b) =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * centerRow vd i b := by
        intro b
        calc ∑ a : Fin du, (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              (∑ i : Fin n, centerRow (u t) i a * centerRow vd i b)
            = ∑ a : Fin du, ∑ j : Fin n, ∑ i : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow (u t) i a * centerRow vd i b) := by
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.mul_sum]
          _ = ∑ a : Fin du, ∑ i : Fin n, ∑ j : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow (u t) i a * centerRow vd i b) :=
              Finset.sum_congr rfl fun a _ => Finset.sum_comm
          _ = ∑ i : Fin n, ∑ a : Fin du, ∑ j : Fin n,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow (u t) i a * centerRow vd i b) :=
              Finset.sum_comm
          _ = ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin du,
                (centerRow (u t) j a * centerRow (v t) j b) * (centerRow (u t) i a * centerRow vd i b) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * centerRow vd i b := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun j _ => ?_
              unfold centeredGram dot
              rw [Finset.sum_mul, Finset.sum_mul]
              refine Finset.sum_congr rfl fun a _ => by ring
      have hdrop : ∀ b : Fin dv,
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * centerRow vd i b =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b := by
        intro b
        change ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) *
            (vd i b - (∑ k : Fin n, vd k b) / ↑n) =
          ∑ i : Fin n, (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b
        simp_rw [mul_sub, Finset.sum_sub_distrib]
        have hzero : ∑ i : Fin n,
            (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) *
              ((∑ k : Fin n, vd k b) / ↑n) = 0 := by
          rw [← Finset.sum_mul]
          have hinner : ∑ i : Fin n, ∑ j : Fin n,
              centeredGram (u t) i j * centerRow (v t) j b = 0 := by
            rw [Finset.sum_comm]
            refine Finset.sum_eq_zero fun j _ => ?_
            rw [← Finset.sum_mul]
            have hsym : ∑ i : Fin n, centeredGram (u t) i j = 0 := by
              have hsc : ∀ i : Fin n, centeredGram (u t) i j = centeredGram (u t) j i :=
                fun i => dot_comm _ _
              simp_rw [hsc]
              exact sum_centeredGram_right_zero hn (u t) j
            rw [hsym, zero_mul]
          rw [hinner, zero_mul]
        rw [hzero, sub_zero]
      calc ∑ a : Fin du, ∑ b : Fin dv,
            (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              (∑ i : Fin n, centerRow (u t) i a * centerRow vd i b)
          = ∑ b : Fin dv, ∑ a : Fin du,
            (∑ j : Fin n, centerRow (u t) j a * centerRow (v t) j b) *
              (∑ i : Fin n, centerRow (u t) i a * centerRow vd i b) := Finset.sum_comm
        _ = ∑ b : Fin dv, ∑ i : Fin n,
              (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b :=
            Finset.sum_congr rfl fun b _ => (h1 b).trans (hdrop b)
        _ = ∑ i : Fin n, ∑ b : Fin dv,
              (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b :=
            Finset.sum_comm
    rw [hUterm, hVterm]
    ring
  simp only [Nat.cast_ofNat] at hraw
  simpa only [hval] using hraw

private theorem hasDerivAt_sheetFreeCapital {d m : ℕ} (η r lc : ℝ) (hr : r ≠ 0)
    (src dst : Fin m → Fin n) (env : Fin m → ℝ)
    (u : ℝ → Fin n → Fin d → ℝ) (x : ℝ → Fin m → ℝ)
    (ud : Fin n → Fin d → ℝ) (t : ℝ)
    (hxpos : ∀ e, 0 < x t e)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a) (ud i a) t)
    (hx : ∀ e, HasDerivAt (fun s => x s e) (clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e)) t) :
    HasDerivAt (fun s => sheetFreeCapital r lc src dst env (u s) (x s))
      ((∑ i : Fin n, ∑ a : Fin d,
          ((∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                          (if dst e = i then env e * x t e * u t (src e) a else 0))) -
           lc * (∑ j : Fin n, gram (u t) i j * u t j a)) * ud i a) +
       ∑ e : Fin m, env e * clrMobility η (x t e) *
          (clrCostSlope r (x t e) - dot (u t (src e)) (u t (dst e))) ^ 2) t := by
  unfold sheetFreeCapital
  have hedge : ∀ e : Fin m,
      HasDerivAt (fun s => env e * (x s e * dot (u s (src e)) (u s (dst e)) - clrCost r (x s e)))
        (env e * (clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e) *
                    dot (u t (src e)) (u t (dst e)) +
                  x t e * (dot (ud (src e)) (u t (dst e)) + dot (u t (src e)) (ud (dst e))) -
                  clrCostSlope r (x t e) *
                    clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e))) t := by
    intro e
    have hdot := hasDerivAt_dot (fun s => u s (src e)) (fun s => u s (dst e))
      (ud (src e)) (ud (dst e)) t (hu (src e)) (hu (dst e))
    have hcost := (clrCost_hasDerivAt r (x t e) (hxpos e)).comp t (hx e)
    exact (((hx e).fun_mul hdot).fun_sub hcost).const_mul (env e)
  have h1 := HasDerivAt.fun_sum (u := Finset.univ) fun e _ => hedge e
  have h2 := (hasDerivAt_gramFrobSq u ud t hu).const_mul (lc / 4)
  have htot := h1.fun_sub h2
  have hval :
      (∑ e : Fin m, env e * (clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e) *
          dot (u t (src e)) (u t (dst e)) +
        x t e * (dot (ud (src e)) (u t (dst e)) + dot (u t (src e)) (ud (dst e))) -
        clrCostSlope r (x t e) *
          clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e))) -
      (lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i)) =
      (∑ i : Fin n, ∑ a : Fin d,
        ((∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                        (if dst e = i then env e * x t e * u t (src e) a else 0))) -
         lc * (∑ j : Fin n, gram (u t) i j * u t j a)) * ud i a) +
      ∑ e : Fin m, env e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - dot (u t (src e)) (u t (dst e))) ^ 2 := by
    have hclr : ∀ e : Fin m,
        env e * (clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e) *
            dot (u t (src e)) (u t (dst e)) -
          clrCostSlope r (x t e) *
            clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e)) =
        env e * clrMobility η (x t e) *
          (clrCostSlope r (x t e) - dot (u t (src e)) (u t (dst e))) ^ 2 := by
      intro e
      rw [clrDrift_eq_mobility_form η r (dot (u t (src e)) (u t (dst e))) (x t e) (hxpos e) hr]
      ring
    have hsplit : ∑ e : Fin m, env e * (clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e) *
          dot (u t (src e)) (u t (dst e)) +
        x t e * (dot (ud (src e)) (u t (dst e)) + dot (u t (src e)) (ud (dst e))) -
        clrCostSlope r (x t e) *
          clrDrift η r (dot (u t (src e)) (u t (dst e))) (x t e)) =
      (∑ e : Fin m, env e * x t e * (dot (ud (src e)) (u t (dst e)) + dot (u t (src e)) (ud (dst e)))) +
      (∑ e : Fin m, env e * clrMobility η (x t e) *
          (clrCostSlope r (x t e) - dot (u t (src e)) (u t (dst e))) ^ 2) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      rw [← hclr e]
      ring
    have hosc : ∑ e : Fin m, env e * x t e * (dot (ud (src e)) (u t (dst e)) + dot (u t (src e)) (ud (dst e))) =
        ∑ i : Fin n, ∑ a : Fin d,
          (∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                         (if dst e = i then env e * x t e * u t (src e) a else 0))) * ud i a := by
      have hswap : ∑ i : Fin n, ∑ a : Fin d,
            (∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                           (if dst e = i then env e * x t e * u t (src e) a else 0))) * ud i a =
          ∑ e : Fin m, ∑ a : Fin d, ∑ i : Fin n,
            ((if src e = i then env e * x t e * u t (dst e) a else 0) +
             (if dst e = i then env e * x t e * u t (src e) a else 0)) * ud i a := by
        calc ∑ i : Fin n, ∑ a : Fin d,
              (∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                             (if dst e = i then env e * x t e * u t (src e) a else 0))) * ud i a
            = ∑ i : Fin n, ∑ a : Fin d, ∑ e : Fin m,
                ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                 (if dst e = i then env e * x t e * u t (src e) a else 0)) * ud i a := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => Finset.sum_mul ..
          _ = ∑ i : Fin n, ∑ e : Fin m, ∑ a : Fin d,
                ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                 (if dst e = i then env e * x t e * u t (src e) a else 0)) * ud i a :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ e : Fin m, ∑ i : Fin n, ∑ a : Fin d,
                ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                 (if dst e = i then env e * x t e * u t (src e) a else 0)) * ud i a :=
              Finset.sum_comm
          _ = ∑ e : Fin m, ∑ a : Fin d, ∑ i : Fin n,
                ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                 (if dst e = i then env e * x t e * u t (src e) a else 0)) * ud i a :=
              Finset.sum_congr rfl fun e _ => Finset.sum_comm
      rw [hswap]
      refine Finset.sum_congr rfl fun e _ => ?_
      unfold dot
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      simp_rw [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq,
               Finset.mem_univ, if_true]
      ring
    have hcrowd : (lc / 4) * (4 * ∑ i : Fin n, ∑ j : Fin n, gram (u t) i j * dot (u t j) (ud i)) =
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
    rw [hsplit, hosc, hcrowd]
    have hsub :
        (∑ i : Fin n, ∑ a : Fin d,
          (∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                         (if dst e = i then env e * x t e * u t (src e) a else 0))) * ud i a) -
        (∑ i : Fin n, ∑ a : Fin d, (lc * ∑ j : Fin n, gram (u t) i j * u t j a) * ud i a) =
        ∑ i : Fin n, ∑ a : Fin d,
          ((∑ e : Fin m, ((if src e = i then env e * x t e * u t (dst e) a else 0) +
                          (if dst e = i then env e * x t e * u t (src e) a else 0))) -
           lc * (∑ j : Fin n, gram (u t) i j * u t j a)) * ud i a := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => by ring
    linarith
  simpa only [hval] using htot

/-- **Theorem 2 — Two-Sheet Reciprocal Free Coherence Capital Ascent.**
Along any smooth coupled trajectory `(U, V, x, y)` on unit spheres with positive
bond amplitudes and nonnegative edge envelopes `envU, envV`, mobilities `μu, μv, η ≥ 0`,
and coordination `r ≠ 0`, the joint free coherence capital `F = F_U + F_V + C_×`
has exact nonnegative time derivative:
`dF/dt = μu ‖Π_U A_U‖_F² + μv ‖Π_V A_V‖_F² + η Σ a_e R₀(x_e)(M_r'(x_e) − G_{U,e})² + η Σ b_e R₀(y_e)(M_r'(y_e) − G_{V,e})² ≥ 0`,
together with explicit separation into chemical, environmental, and cross-work derivatives. -/
theorem weighted_reciprocal_free_capital_ascent (hn : 0 < n)
    (η r μu μv lu lv β : ℝ)
    (hη : 0 ≤ η) (hr : r ≠ 0) (hμu : 0 ≤ μu) (hμv : 0 ≤ μv)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ) (henvU : ∀ e, 0 ≤ envU e)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ) (henvV : ∀ e, 0 ≤ envV e)
    (u : ℝ → Fin n → Fin du → ℝ) (v : ℝ → Fin n → Fin dv → ℝ)
    (x : ℝ → Fin mu → ℝ) (y : ℝ → Fin mv → ℝ) (t : ℝ)
    (hunitU : ∀ i, normSq (u t i) = 1)
    (hunitV : ∀ i, normSq (v t i) = 1)
    (hxpos : ∀ e, 0 < x t e)
    (hypos : ∀ e, 0 < y t e)
    (hu : ∀ i a, HasDerivAt (fun s => u s i a)
      (μu * tanProj (u t i) (fieldU lu β srcU dstU envU (u t) (v t) (x t) i) a) t)
    (hv : ∀ i b, HasDerivAt (fun s => v s i b)
      (μv * tanProj (v t i) (fieldV lv β srcV dstV envV (u t) (v t) (y t) i) b) t)
    (hx : ∀ e, HasDerivAt (fun s => x s e)
      (clrDrift η r (dot (u t (srcU e)) (u t (dstU e))) (x t e)) t)
    (hy : ∀ e, HasDerivAt (fun s => y s e)
      (clrDrift η r (dot (v t (srcV e)) (v t (dstV e))) (y t e)) t) :
    let AU := fieldU lu β srcU dstU envU (u t) (v t) (x t)
    let AV := fieldV lv β srcV dstV envV (u t) (v t) (y t)
    let rhs :=
      μu * (∑ i : Fin n, normSq (tanProj (u t i) (AU i))) +
      μv * (∑ i : Fin n, normSq (tanProj (v t i) (AV i))) +
      (∑ e : Fin mu, envU e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - dot (u t (srcU e)) (u t (dstU e))) ^ 2) +
      (∑ e : Fin mv, envV e * clrMobility η (y t e) *
        (clrCostSlope r (y t e) - dot (v t (srcV e)) (v t (dstV e))) ^ 2)
    HasDerivAt (fun s => totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV (u s) (v s) (x s) (y s)) rhs t ∧
    0 ≤ deriv (fun s => totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV (u s) (v s) (x s) (y s)) t ∧
    (deriv (fun s => totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV (u s) (v s) (x s) (y s)) t =
      deriv (fun s => sheetFreeCapital r lu srcU dstU envU (u s) (x s)) t +
      deriv (fun s => sheetFreeCapital r lv srcV dstV envV (v s) (y s)) t +
      deriv (fun s => crossCoherence β (u s) (v s)) t) := by
  intro AU AV rhs
  let ud : Fin n → Fin du → ℝ := fun i a => μu * tanProj (u t i) (AU i) a
  let vd : Fin n → Fin dv → ℝ := fun i b => μv * tanProj (v t i) (AV i) b
  have hFU := hasDerivAt_sheetFreeCapital η r lu hr srcU dstU envU u x ud t hxpos hu hx
  have hFV := hasDerivAt_sheetFreeCapital η r lv hr srcV dstV envV v y vd t hypos hv hy
  have hCX := hasDerivAt_crossCoherence hn β u v ud vd t hu hv
  have htot := (hFU.fun_add hFV).fun_add hCX
  have hUproj : ∑ i : Fin n, ∑ a : Fin du, AU i a * ud i a =
      μu * ∑ i : Fin n, normSq (tanProj (u t i) (AU i)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdot : ∑ a : Fin du, AU i a * (μu * tanProj (u t i) (AU i) a) =
        μu * dot (AU i) (tanProj (u t i) (AU i)) := by
      unfold dot; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hdot, dot_tanProj_eq_normSq (u t i) (AU i) (hunitU i)]
  have hVproj : ∑ i : Fin n, ∑ b : Fin dv, AV i b * vd i b =
      μv * ∑ i : Fin n, normSq (tanProj (v t i) (AV i)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdot : ∑ b : Fin dv, AV i b * (μv * tanProj (v t i) (AV i) b) =
        μv * dot (AV i) (tanProj (v t i) (AV i)) := by
      unfold dot; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by ring
    rw [hdot, dot_tanProj_eq_normSq (v t i) (AV i) (hunitV i)]
  have hcombineU :
      (∑ i : Fin n, ∑ a : Fin du,
        ((∑ e : Fin mu, ((if srcU e = i then envU e * x t e * u t (dstU e) a else 0) +
                         (if dstU e = i then envU e * x t e * u t (srcU e) a else 0))) -
         lu * (∑ j : Fin n, gram (u t) i j * u t j a)) * ud i a) +
      (β * ∑ i : Fin n, ∑ a : Fin du,
        (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a) =
      ∑ i : Fin n, ∑ a : Fin du, AU i a * ud i a := by
    rw [Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    dsimp only [AU, fieldU]
    ring
  have hcombineV :
      (∑ i : Fin n, ∑ b : Fin dv,
        ((∑ e : Fin mv, ((if srcV e = i then envV e * y t e * v t (dstV e) b else 0) +
                         (if dstV e = i then envV e * y t e * v t (srcV e) b else 0))) -
         lv * (∑ j : Fin n, gram (v t) i j * v t j b)) * vd i b) +
      (β * ∑ i : Fin n, ∑ b : Fin dv,
        (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b) =
      ∑ i : Fin n, ∑ b : Fin dv, AV i b * vd i b := by
    rw [Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    dsimp only [AV, fieldV]
    ring
  have hrhs_eq :
      (((∑ i : Fin n, ∑ a : Fin du,
          ((∑ e : Fin mu, ((if srcU e = i then envU e * x t e * u t (dstU e) a else 0) +
                           (if dstU e = i then envU e * x t e * u t (srcU e) a else 0))) -
           lu * (∑ j : Fin n, gram (u t) i j * u t j a)) * ud i a) +
        ∑ e : Fin mu, envU e * clrMobility η (x t e) *
          (clrCostSlope r (x t e) - dot (u t (srcU e)) (u t (dstU e))) ^ 2) +
       ((∑ i : Fin n, ∑ b : Fin dv,
          ((∑ e : Fin mv, ((if srcV e = i then envV e * y t e * v t (dstV e) b else 0) +
                           (if dstV e = i then envV e * y t e * v t (srcV e) b else 0))) -
           lv * (∑ j : Fin n, gram (v t) i j * v t j b)) * vd i b) +
        ∑ e : Fin mv, envV e * clrMobility η (y t e) *
          (clrCostSlope r (y t e) - dot (v t (srcV e)) (v t (dstV e))) ^ 2)) +
      ((β * ∑ i : Fin n, ∑ a : Fin du,
          (∑ j : Fin n, centeredGram (v t) i j * centerRow (u t) j a) * ud i a) +
       (β * ∑ i : Fin n, ∑ b : Fin dv,
          (∑ j : Fin n, centeredGram (u t) i j * centerRow (v t) j b) * vd i b)) = rhs := by
    dsimp only [rhs]
    linarith [hcombineU, hcombineV, hUproj, hVproj]
  have hmain : HasDerivAt
      (fun s => totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV (u s) (v s) (x s) (y s))
      rhs t := by
    unfold totalFreeCapital
    simpa only [hrhs_eq] using htot
  have hnn : 0 ≤ rhs := by
    have h1 : 0 ≤ μu * ∑ i : Fin n, normSq (tanProj (u t i) (AU i)) :=
      mul_nonneg hμu (Finset.sum_nonneg fun i _ => by
        unfold normSq dot; exact Finset.sum_nonneg fun a _ => mul_self_nonneg _)
    have h2 : 0 ≤ μv * ∑ i : Fin n, normSq (tanProj (v t i) (AV i)) :=
      mul_nonneg hμv (Finset.sum_nonneg fun i _ => by
        unfold normSq dot; exact Finset.sum_nonneg fun b _ => mul_self_nonneg _)
    have h3 : 0 ≤ ∑ e : Fin mu, envU e * clrMobility η (x t e) *
        (clrCostSlope r (x t e) - dot (u t (srcU e)) (u t (dstU e))) ^ 2 :=
      Finset.sum_nonneg fun e _ =>
        mul_nonneg (mul_nonneg (henvU e) (clrMobility_nonneg η (x t e) hη (hxpos e))) (sq_nonneg _)
    have h4 : 0 ≤ ∑ e : Fin mv, envV e * clrMobility η (y t e) *
        (clrCostSlope r (y t e) - dot (v t (srcV e)) (v t (dstV e))) ^ 2 :=
      Finset.sum_nonneg fun e _ =>
        mul_nonneg (mul_nonneg (henvV e) (clrMobility_nonneg η (y t e) hη (hypos e))) (sq_nonneg _)
    dsimp only [rhs]
    linarith
  have hdecomp :
      deriv (fun s => totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV (u s) (v s) (x s) (y s)) t =
        deriv (fun s => sheetFreeCapital r lu srcU dstU envU (u s) (x s)) t +
        deriv (fun s => sheetFreeCapital r lv srcV dstV envV (v s) (y s)) t +
        deriv (fun s => crossCoherence β (u s) (v s)) t := by
    rw [hmain.deriv, hFU.deriv, hFV.deriv, hCX.deriv]
    exact hrhs_eq.symm
  exact ⟨hmain, by rw [hmain.deriv]; exact hnn, hdecomp⟩

end ContinuousAscent

/-! ### 3. Convexity-Certified Discrete Ascent Gate -/

section CertifiedStep

variable {n du dv mu mv : ℕ}

/-- Scalar convexity upper bound on maintenance cost increment from `SettledLattice.clrCostSlope_strictMonoOn`. -/
theorem clrCost_sub_le_slope_mul {r x x' : ℝ} (hr : 0 < r) (hx : 0 < x) (hx' : 0 < x') :
    clrCost r x' - clrCost r x ≤ clrCostSlope r x' * (x' - x) := by
  rcases lt_trichotomy x x' with hlt | heq | hgt
  · have hcont : ContinuousOn (clrCost r) (Set.Icc x x') := by
      intro s hs
      have hspos : 0 < s := lt_of_lt_of_le hx hs.1
      exact (clrCost_hasDerivAt r s hspos).continuousAt.continuousWithinAt
    have hderiv : ∀ s ∈ Set.Ioo x x', HasDerivAt (clrCost r) (clrCostSlope r s) s :=
      fun s hs => clrCost_hasDerivAt r s (lt_trans hx hs.1)
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hlt hcont hderiv
    have hc_pos : 0 < c := lt_trans hx hc_mem.1
    have hslope : clrCostSlope r c < clrCostSlope r x' :=
      clrCostSlope_strictMonoOn hr hc_pos hx' hc_mem.2
    have hdiff : 0 < x' - x := sub_pos.mpr hlt
    have hmul : (clrCost r x' - clrCost r x) / (x' - x) ≤ clrCostSlope r x' := by
      rw [← hc_eq]; exact hslope.le
    exact (div_le_iff₀ hdiff).mp hmul
  · subst heq; simp
  · have hcont : ContinuousOn (clrCost r) (Set.Icc x' x) := by
      intro s hs
      have hspos : 0 < s := lt_of_lt_of_le hx' hs.1
      exact (clrCost_hasDerivAt r s hspos).continuousAt.continuousWithinAt
    have hderiv : ∀ s ∈ Set.Ioo x' x, HasDerivAt (clrCost r) (clrCostSlope r s) s :=
      fun s hs => clrCost_hasDerivAt r s (lt_trans hx' hs.1)
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hgt hcont hderiv
    have hc_pos : 0 < c := lt_trans hx' hc_mem.1
    have hslope : clrCostSlope r x' < clrCostSlope r c :=
      clrCostSlope_strictMonoOn hr hx' hc_pos hc_mem.1
    have hdiff : 0 < x - x' := sub_pos.mpr hgt
    have hmul : clrCostSlope r x' ≤ (clrCost r x - clrCost r x') / (x - x') := by
      rw [← hc_eq]; exact hslope.le
    have hmul2 : clrCostSlope r x' * (x - x') ≤ clrCost r x - clrCost r x' :=
      (le_div_iff₀ hdiff).mp hmul
    linarith

/-- Alignment + crowding + cross-coherence energy `B` (total capital excluding maintenance cost). -/
def nonMaintEnergy (lu lv β : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ)
    (x : Fin mu → ℝ) (y : Fin mv → ℝ) : ℝ :=
  (∑ e : Fin mu, envU e * (x e * dot (u (srcU e)) (u (dstU e)))) - (lu / 4) * gramFrobSq u +
  (∑ e : Fin mv, envV e * (y e * dot (v (srcV e)) (v (dstV e)))) - (lv / 4) * gramFrobSq v +
  crossCoherence β u v

/-- Clean 4-tuple state for discrete certification and midpoint equivariance. -/
structure RecipState (n du dv mu mv : ℕ) where
  u : Fin n → Fin du → ℝ
  v : Fin n → Fin dv → ℝ
  x : Fin mu → ℝ
  y : Fin mv → ℝ

def stateLowerBound (r lu lv β : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (s s' : RecipState n du dv mu mv) : ℝ :=
  nonMaintEnergy lu lv β srcU dstU envU srcV dstV envV s'.u s'.v s'.x s'.y -
  nonMaintEnergy lu lv β srcU dstU envU srcV dstV envV s.u s.v s.x s.y -
  (∑ e : Fin mu, envU e * clrCostSlope r (s'.x e) * (s'.x e - s.x e)) -
  (∑ e : Fin mv, envV e * clrCostSlope r (s'.y e) * (s'.y e - s.y e))

def stateCapital (r lu lv β : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (s : RecipState n du dv mu mv) : ℝ :=
  totalFreeCapital r lu lv β srcU dstU envU srcV dstV envV s.u s.v s.x s.y

theorem stateCapital_sub_ge_lowerBound (r lu lv β : ℝ) (hr : 0 < r)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ) (henvU : ∀ e, 0 ≤ envU e)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ) (henvV : ∀ e, 0 ≤ envV e)
    (s s' : RecipState n du dv mu mv)
    (hx : ∀ e, 0 < s.x e) (hx' : ∀ e, 0 < s'.x e)
    (hy : ∀ e, 0 < s.y e) (hy' : ∀ e, 0 < s'.y e) :
    stateLowerBound r lu lv β srcU dstU envU srcV dstV envV s s' ≤
      stateCapital r lu lv β srcU dstU envU srcV dstV envV s' -
      stateCapital r lu lv β srcU dstU envU srcV dstV envV s := by
  have hcap : ∀ st : RecipState n du dv mu mv,
      stateCapital r lu lv β srcU dstU envU srcV dstV envV st =
        nonMaintEnergy lu lv β srcU dstU envU srcV dstV envV st.u st.v st.x st.y -
        (∑ e : Fin mu, envU e * clrCost r (st.x e)) -
        (∑ e : Fin mv, envV e * clrCost r (st.y e)) := by
    intro st
    unfold stateCapital totalFreeCapital sheetFreeCapital nonMaintEnergy
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  rw [hcap s', hcap s]
  unfold stateLowerBound
  have hmu : ∑ e : Fin mu, envU e * (clrCost r (s'.x e) - clrCost r (s.x e)) ≤
      ∑ e : Fin mu, envU e * clrCostSlope r (s'.x e) * (s'.x e - s.x e) := by
    refine Finset.sum_le_sum fun e _ => ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (clrCost_sub_le_slope_mul hr (hx e) (hx' e)) (henvU e)
  have hmv : ∑ e : Fin mv, envV e * (clrCost r (s'.y e) - clrCost r (s.y e)) ≤
      ∑ e : Fin mv, envV e * clrCostSlope r (s'.y e) * (s'.y e - s.y e) := by
    refine Finset.sum_le_sum fun e _ => ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (clrCost_sub_le_slope_mul hr (hy e) (hy' e)) (henvV e)
  have hdiffU : (∑ e : Fin mu, envU e * clrCost r (s'.x e)) -
      (∑ e : Fin mu, envU e * clrCost r (s.x e)) =
      ∑ e : Fin mu, envU e * (clrCost r (s'.x e) - clrCost r (s.x e)) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun e _ => by ring
  have hdiffV : (∑ e : Fin mv, envV e * clrCost r (s'.y e)) -
      (∑ e : Fin mv, envV e * clrCost r (s.y e)) =
      ∑ e : Fin mv, envV e * (clrCost r (s'.y e) - clrCost r (s.y e)) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun e _ => by ring
  linarith

/-- **Theorem 3 — Convexity-Certified Discrete Reciprocal Step Ascent.**
1. For any positive states `s, s'`, `F(s') - F(s) ≥ D_lower(s, s')`.
2. Any trajectory `seq : ℕ → RecipState` of positive states passing the gate
   `0 ≤ D_lower(seq k, seq (k + 1))` at every step has monotone non-decreasing
   free coherence capital (`F(seq 0) ≤ F(seq k)` for every `k`). -/
theorem certified_reciprocal_step_ascent (r lu lv β : ℝ) (hr : 0 < r)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ) (henvU : ∀ e, 0 ≤ envU e)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ) (henvV : ∀ e, 0 ≤ envV e) :
    (∀ s s' : RecipState n du dv mu mv,
      (∀ e, 0 < s.x e) → (∀ e, 0 < s'.x e) → (∀ e, 0 < s.y e) → (∀ e, 0 < s'.y e) →
      stateLowerBound r lu lv β srcU dstU envU srcV dstV envV s s' ≤
        stateCapital r lu lv β srcU dstU envU srcV dstV envV s' -
        stateCapital r lu lv β srcU dstU envU srcV dstV envV s) ∧
    (∀ seq : ℕ → RecipState n du dv mu mv,
      (∀ k e, 0 < (seq k).x e) → (∀ k e, 0 < (seq k).y e) →
      (∀ k, 0 ≤ stateLowerBound r lu lv β srcU dstU envU srcV dstV envV (seq k) (seq (k + 1))) →
      ∀ k, stateCapital r lu lv β srcU dstU envU srcV dstV envV (seq 0) ≤
        stateCapital r lu lv β srcU dstU envU srcV dstV envV (seq k)) := by
  refine ⟨fun s s' hx hx' hy hy' =>
            stateCapital_sub_ge_lowerBound r lu lv β hr srcU dstU envU henvU srcV dstV envV henvV
              s s' hx hx' hy hy', ?_⟩
  intro seq hx hy hgate k
  induction k with
  | zero => exact le_rfl
  | succ m ih =>
    have hstep := stateCapital_sub_ge_lowerBound r lu lv β hr srcU dstU envU henvU srcV dstV envV henvV
      (seq m) (seq (m + 1)) (hx m) (hx (m + 1)) (hy m) (hy (m + 1))
    have hgm := hgate m
    linarith

/-- Tolerance corollary matching the numerical float64 gate `-tol ≤ D_lower(s_k, s_{k+1})`:
cumulative capital satisfies `F(s_0) - k * tol ≤ F(s_k)` for all `k`. -/
theorem certified_reciprocal_step_ascent_tol (r lu lv β tol : ℝ) (hr : 0 < r)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ) (henvU : ∀ e, 0 ≤ envU e)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ) (henvV : ∀ e, 0 ≤ envV e)
    (seq : ℕ → RecipState n du dv mu mv)
    (hx : ∀ k e, 0 < (seq k).x e) (hy : ∀ k e, 0 < (seq k).y e)
    (hgate : ∀ k, -tol ≤ stateLowerBound r lu lv β srcU dstU envU srcV dstV envV (seq k) (seq (k + 1))) :
    ∀ k : ℕ, stateCapital r lu lv β srcU dstU envU srcV dstV envV (seq 0) - (k : ℝ) * tol ≤
      stateCapital r lu lv β srcU dstU envU srcV dstV envV (seq k) := by
  intro k
  induction k with
  | zero => simp
  | succ m ih =>
    have hstep := stateCapital_sub_ge_lowerBound r lu lv β hr srcU dstU envU henvU srcV dstV envV henvV
      (seq m) (seq (m + 1)) (hx m) (hx (m + 1)) (hy m) (hy (m + 1))
    have hgm := hgate m
    push_cast
    linarith

end CertifiedStep

/-! ### 4. Midpoint Equivariance, Exact `β = 0` Decoupling & Transported-Mark Rank Assignment -/

section MidpointAndRank

variable {n du dv mu mv : ℕ}

/-- Row-wise unit sphere normalization matching `U / np.linalg.norm(U, axis=1, keepdims=True)`. -/
def rowNorm {d : ℕ} (z : Fin d → ℝ) (a : Fin d) : ℝ :=
  z a / Real.sqrt (normSq z)

/-- Generalized simultaneous projected update from base `base` using midpoint RHS evaluated at `ev`. -/
def recipApply (η r μu μv lu lv β h : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (base ev : RecipState n du dv mu mv) : RecipState n du dv mu mv where
  u := fun i =>
    rowNorm (fun a => base.u i a +
      h * μu * tanProj (ev.u i) (fieldU lu β srcU dstU envU ev.u ev.v ev.x i) a)
  v := fun i =>
    rowNorm (fun b => base.v i b +
      h * μv * tanProj (ev.v i) (fieldV lv β srcV dstV envV ev.u ev.v ev.y i) b)
  x := fun e => base.x e + h * clrDrift η r (dot (ev.u (srcU e)) (ev.u (dstU e))) (ev.x e)
  y := fun e => base.y e + h * clrDrift η r (dot (ev.v (srcV e)) (ev.v (dstV e))) (ev.y e)

/-- Exact simultaneous projected midpoint step matching `reciprocal_physics.py`. -/
def recipMidpointStep (η r μu μv lu lv β h : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (s : RecipState n du dv mu mv) : RecipState n du dv mu mv :=
  let half := recipApply η r μu μv lu lv β (h / 2) srcU dstU envU srcV dstV envV s s
  recipApply η r μu μv lu lv β h srcU dstU envU srcV dstV envV s half

/-- `k`-step simultaneous midpoint trajectory. -/
def recipMidpointN (η r μu μv lu lv β h : ℝ)
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ) :
    ℕ → RecipState n du dv mu mv → RecipState n du dv mu mv
  | 0, s => s
  | k + 1, s =>
    recipMidpointN η r μu μv lu lv β h srcU dstU envU srcV dstV envV k
      (recipMidpointStep η r μu μv lu lv β h srcU dstU envU srcV dstV envV s)

/-- Vertex permutation action on a two-sheet state `(U, V, x, y)`. -/
def permState (σ : Equiv.Perm (Fin n)) (s : RecipState n du dv mu mv) : RecipState n du dv mu mv where
  u := fun i => s.u (σ i)
  v := fun i => s.v (σ i)
  x := s.x
  y := s.y

private theorem centerRow_perm {d : ℕ} (σ : Equiv.Perm (Fin n)) (u : Fin n → Fin d → ℝ)
    (i : Fin n) (a : Fin d) :
    centerRow (fun k => u (σ k)) i a = centerRow u (σ i) a := by
  unfold centerRow
  congr 2
  exact Equiv.sum_comp σ (fun k => u k a)

private theorem centeredGram_perm {d : ℕ} (σ : Equiv.Perm (Fin n)) (u : Fin n → Fin d → ℝ)
    (i j : Fin n) :
    centeredGram (fun k => u (σ k)) i j = centeredGram u (σ i) (σ j) := by
  unfold centeredGram dot
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [centerRow_perm, centerRow_perm]

private theorem fieldU_perm (lu β : ℝ) (σ : Equiv.Perm (Fin n))
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) (x : Fin mu → ℝ)
    (i : Fin n) (a : Fin du) :
    fieldU lu β (fun e => σ.symm (srcU e)) (fun e => σ.symm (dstU e)) envU
      (fun k => u (σ k)) (fun k => v (σ k)) x i a =
      fieldU lu β srcU dstU envU u v x (σ i) a := by
  unfold fieldU gram
  have h1 : ∑ e : Fin mu,
      ((if σ.symm (srcU e) = i then envU e * x e * u (σ (σ.symm (dstU e))) a else 0) +
       (if σ.symm (dstU e) = i then envU e * x e * u (σ (σ.symm (srcU e))) a else 0)) =
      ∑ e : Fin mu,
      ((if srcU e = σ i then envU e * x e * u (dstU e) a else 0) +
       (if dstU e = σ i then envU e * x e * u (srcU e) a else 0)) := by
    refine Finset.sum_congr rfl fun e _ => ?_
    simp only [Equiv.apply_symm_apply, Equiv.symm_apply_eq]
  have h2 : ∑ j : Fin n, dot (u (σ i)) (u (σ j)) * u (σ j) a =
      ∑ j : Fin n, dot (u (σ i)) (u j) * u j a :=
    Equiv.sum_comp σ (fun j => dot (u (σ i)) (u j) * u j a)
  have h3 : ∑ j : Fin n,
      centeredGram (fun k => v (σ k)) i j * centerRow (fun k => u (σ k)) j a =
      ∑ j : Fin n, centeredGram v (σ i) j * centerRow u j a := by
    have hstep : ∀ j : Fin n,
        centeredGram (fun k => v (σ k)) i j * centerRow (fun k => u (σ k)) j a =
        centeredGram v (σ i) (σ j) * centerRow u (σ j) a := by
      intro j; rw [centeredGram_perm, centerRow_perm]
    simp_rw [hstep]
    exact Equiv.sum_comp σ (fun j => centeredGram v (σ i) j * centerRow u j a)
  rw [h1, h2, h3]

private theorem fieldV_perm (lv β : ℝ) (σ : Equiv.Perm (Fin n))
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (u : Fin n → Fin du → ℝ) (v : Fin n → Fin dv → ℝ) (y : Fin mv → ℝ)
    (i : Fin n) (b : Fin dv) :
    fieldV lv β (fun e => σ.symm (srcV e)) (fun e => σ.symm (dstV e)) envV
      (fun k => u (σ k)) (fun k => v (σ k)) y i b =
      fieldV lv β srcV dstV envV u v y (σ i) b := by
  unfold fieldV gram
  have h1 : ∑ e : Fin mv,
      ((if σ.symm (srcV e) = i then envV e * y e * v (σ (σ.symm (dstV e))) b else 0) +
       (if σ.symm (dstV e) = i then envV e * y e * v (σ (σ.symm (srcV e))) b else 0)) =
      ∑ e : Fin mv,
      ((if srcV e = σ i then envV e * y e * v (dstV e) b else 0) +
       (if dstV e = σ i then envV e * y e * v (srcV e) b else 0)) := by
    refine Finset.sum_congr rfl fun e _ => ?_
    simp only [Equiv.apply_symm_apply, Equiv.symm_apply_eq]
  have h2 : ∑ j : Fin n, dot (v (σ i)) (v (σ j)) * v (σ j) b =
      ∑ j : Fin n, dot (v (σ i)) (v j) * v j b :=
    Equiv.sum_comp σ (fun j => dot (v (σ i)) (v j) * v j b)
  have h3 : ∑ j : Fin n,
      centeredGram (fun k => u (σ k)) i j * centerRow (fun k => v (σ k)) j b =
      ∑ j : Fin n, centeredGram u (σ i) j * centerRow v j b := by
    have hstep : ∀ j : Fin n,
        centeredGram (fun k => u (σ k)) i j * centerRow (fun k => v (σ k)) j b =
        centeredGram u (σ i) (σ j) * centerRow v (σ j) b := by
      intro j; rw [centeredGram_perm, centerRow_perm]
    simp_rw [hstep]
    exact Equiv.sum_comp σ (fun j => centeredGram u (σ i) j * centerRow v j b)
  rw [h1, h2, h3]

private theorem recipApply_perm (η r μu μv lu lv β h : ℝ) (σ : Equiv.Perm (Fin n))
    (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
    (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
    (base ev : RecipState n du dv mu mv) :
    recipApply η r μu μv lu lv β h
      (fun e => σ.symm (srcU e)) (fun e => σ.symm (dstU e)) envU
      (fun e => σ.symm (srcV e)) (fun e => σ.symm (dstV e)) envV
      (permState σ base) (permState σ ev) =
      permState σ (recipApply η r μu μv lu lv β h srcU dstU envU srcV dstV envV base ev) := by
  cases base with
  | mk bu bv bx by_ =>
    cases ev with
    | mk eu ev_ ex ey =>
      unfold recipApply permState
      congr 1
      · funext i a
        have hfu : fieldU lu β (fun e => σ.symm (srcU e)) (fun e => σ.symm (dstU e)) envU
            (fun k => eu (σ k)) (fun k => ev_ (σ k)) ex i =
            fieldU lu β srcU dstU envU eu ev_ ex (σ i) := by
          funext α; exact fieldU_perm lu β σ srcU dstU envU eu ev_ ex i α
        simp only [hfu]
      · funext i b
        have hfv : fieldV lv β (fun e => σ.symm (srcV e)) (fun e => σ.symm (dstV e)) envV
            (fun k => eu (σ k)) (fun k => ev_ (σ k)) ey i =
            fieldV lv β srcV dstV envV eu ev_ ey (σ i) := by
          funext α; exact fieldV_perm lv β σ srcV dstV envV eu ev_ ey i α
        simp only [hfv]
      · funext e
        simp only [Equiv.apply_symm_apply]
      · funext e
        simp only [Equiv.apply_symm_apply]

/-- Canonical strict lexicographic rank order `(score, tieMark)` on `Fin m`. -/
def markedOrder {m : ℕ} (score mark : Fin m → ℝ) (p : Equiv.Perm (Fin m)) : Prop :=
  ∀ r s : Fin m, r < s →
    score (p r) < score (p s) ∨ (score (p r) = score (p s) ∧ mark (p r) < mark (p s))

/-- Unique rank permutation under distinct tie-breaking edge marks. -/
theorem markedOrder_unique {m : ℕ} (score mark : Fin m → ℝ)
    (p q : Equiv.Perm (Fin m))
    (hp : markedOrder score mark p) (hq : markedOrder score mark q) : p = q := by
  have hlt : ∀ r s : Fin m, r < s → p.symm (q r) < p.symm (q s) := by
    intro r s hrs
    by_contra hnot
    rcases eq_or_lt_of_le (le_of_not_gt hnot) with heq | hgt
    · have hqr : q r = q s := p.symm.injective heq.symm
      exact (ne_of_lt hrs) (q.injective hqr)
    · have h1 := hp (p.symm (q s)) (p.symm (q r)) hgt
      simp only [Equiv.apply_symm_apply] at h1
      have h2 := hq r s hrs
      rcases h1 with h1a | ⟨h1e, h1b⟩ <;> rcases h2 with h2a | ⟨h2e, h2b⟩ <;> linarith
  have hmono : StrictMono (fun r : Fin m => p.symm (q r)) := hlt
  have hid : ∀ r : Fin m, p.symm (q r) = r := by
    have hfin : (fun r : Fin m => p.symm (q r)) = id := by
      have hle : ∀ r : Fin m, r ≤ p.symm (q r) := fun r => hmono.id_le r
      have hsum_eq : ∑ r : Fin m, (p.symm (q r) : ℕ) = ∑ r : Fin m, (r : ℕ) :=
        Equiv.sum_comp (q.trans p.symm) (fun r : Fin m => (r : ℕ))
      funext r
      by_contra hne
      have hstrict : (r : ℕ) < (p.symm (q r) : ℕ) := lt_of_le_of_ne (hle r) (Ne.symm (Fin.val_ne_of_ne hne))
      have hgt_sum : ∑ k : Fin m, (k : ℕ) < ∑ k : Fin m, (p.symm (q k) : ℕ) :=
        Finset.sum_lt_sum (fun k _ => hle k) ⟨r, Finset.mem_univ r, hstrict⟩
      omega
    exact fun r => congrFun hfin r
  apply Equiv.ext
  intro r
  have := hid r
  exact (Equiv.symm_apply_eq p).mp this |>.symm

/-- Reassign sorted multiset `vals` onto edges in canonical `(score, mark)` order `p`. -/
def assignByOrder {m : ℕ} (vals : Fin m → ℝ) (p : Equiv.Perm (Fin m)) (e : Fin m) : ℝ :=
  vals (p.symm e)

/-- **Theorem 4 — Midpoint Equivariance, Exact `β = 0` Decoupling & Transported-Mark Rank Assignment.**
1. `k` simultaneous projected midpoint steps commute identically with simultaneous
   vertex relabeling `σ : Equiv.Perm (Fin n)` of `(U, V)` and transported edge endpoints.
2. When `β = 0`, the molecular trajectory `(u_k, x_k)` is identically independent of
   the environmental state, topology, envelope, and crowding `(V, L, y, lv)`.
3. Under any edge relabeling `τ : Equiv.Perm (Fin m)` transporting scores and distinct
   tie-breaking marks, the canonical marked-order rank assignment commutes identically
   with `τ` and preserves exact total mass and squared Frobenius norm. -/
theorem reciprocal_midpoint_equivariance_and_decoupling :
    (∀ (η r μu μv lu lv β h : ℝ) (σ : Equiv.Perm (Fin n))
      (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
      (srcV dstV : Fin mv → Fin n) (envV : Fin mv → ℝ)
      (k : ℕ) (s : RecipState n du dv mu mv),
      recipMidpointN η r μu μv lu lv β h
        (fun e => σ.symm (srcU e)) (fun e => σ.symm (dstU e)) envU
        (fun e => σ.symm (srcV e)) (fun e => σ.symm (dstV e)) envV k (permState σ s) =
      permState σ (recipMidpointN η r μu μv lu lv β h srcU dstU envU srcV dstV envV k s)) ∧
    (∀ (η r μu μv lu lv1 lv2 h : ℝ)
      (srcU dstU : Fin mu → Fin n) (envU : Fin mu → ℝ)
      (srcV1 dstV1 : Fin mv → Fin n) (envV1 : Fin mv → ℝ)
      (srcV2 dstV2 : Fin mv → Fin n) (envV2 : Fin mv → ℝ)
      (k : ℕ) (s1 s2 : RecipState n du dv mu mv),
      s1.u = s2.u → s1.x = s2.x →
      let o1 := recipMidpointN η r μu μv lu lv1 0 h srcU dstU envU srcV1 dstV1 envV1 k s1
      let o2 := recipMidpointN η r μu μv lu lv2 0 h srcU dstU envU srcV2 dstV2 envV2 k s2
      o1.u = o2.u ∧ o1.x = o2.x) ∧
    (∀ {m : ℕ} (score mark vals : Fin m → ℝ) (τ p p' : Equiv.Perm (Fin m)),
      markedOrder score mark p →
      markedOrder (score ∘ τ) (mark ∘ τ) p' →
      (∀ e : Fin m, assignByOrder vals p' e = assignByOrder vals p (τ e)) ∧
      (∑ e : Fin m, assignByOrder vals p e = ∑ e : Fin m, vals e) ∧
      (∑ e : Fin m, assignByOrder vals p e ^ 2 = ∑ e : Fin m, vals e ^ 2)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro η r μu μv lu lv β h σ srcU dstU envU srcV dstV envV k
    induction k with
    | zero => intro s; rfl
    | succ m ih =>
      intro s
      unfold recipMidpointN
      have hstep :
          recipMidpointStep η r μu μv lu lv β h
            (fun e => σ.symm (srcU e)) (fun e => σ.symm (dstU e)) envU
            (fun e => σ.symm (srcV e)) (fun e => σ.symm (dstV e)) envV (permState σ s) =
          permState σ (recipMidpointStep η r μu μv lu lv β h srcU dstU envU srcV dstV envV s) := by
        unfold recipMidpointStep
        rw [recipApply_perm, recipApply_perm]
      rw [hstep, ih]
  · intro η r μu μv lu lv1 lv2 h srcU dstU envU srcV1 dstV1 envV1 srcV2 dstV2 envV2 k
    induction k with
    | zero => intro s1 s2 hu hx; exact ⟨hu, hx⟩
    | succ m ih =>
      intro s1 s2 hu hx
      have hfield0 : ∀ (u : Fin n → Fin du → ℝ) (v1 v2 : Fin n → Fin dv → ℝ) (x : Fin mu → ℝ) i,
          fieldU lu 0 srcU dstU envU u v1 x i = fieldU lu 0 srcU dstU envU u v2 x i := by
        intro u v1 v2 x i
        funext a; unfold fieldU; simp only [zero_mul, add_zero]
      have happly : ∀ (b1 b2 e1 e2 : RecipState n du dv mu mv) (step : ℝ),
          b1.u = b2.u → b1.x = b2.x → e1.u = e2.u → e1.x = e2.x →
          (recipApply η r μu μv lu lv1 0 step srcU dstU envU srcV1 dstV1 envV1 b1 e1).u =
          (recipApply η r μu μv lu lv2 0 step srcU dstU envU srcV2 dstV2 envV2 b2 e2).u ∧
          (recipApply η r μu μv lu lv1 0 step srcU dstU envU srcV1 dstV1 envV1 b1 e1).x =
          (recipApply η r μu μv lu lv2 0 step srcU dstU envU srcV2 dstV2 envV2 b2 e2).x := by
        intro b1 b2 e1 e2 step hbu hbx heu hex
        unfold recipApply
        constructor
        · funext i a
          dsimp only
          rw [hbu, heu, hex, hfield0 e2.u e1.v e2.v e2.x i]
        · funext e
          dsimp only
          rw [hbx, heu, hex]
      have hhalf := happly s1 s2 s1 s2 (h / 2) hu hx hu hx
      have hfull := happly s1 s2 _ _ h hu hx hhalf.1 hhalf.2
      exact ih _ _ hfull.1 hfull.2
  · intro m score mark vals τ p p' hp hp'
    have hcomp : markedOrder (score ∘ τ) (mark ∘ τ) (p.trans τ.symm) := by
      intro r s hrs
      simpa only [Equiv.trans_apply, Function.comp_apply, Equiv.apply_symm_apply] using hp r s hrs
    have hpeq : p' = p.trans τ.symm := markedOrder_unique (score ∘ τ) (mark ∘ τ) p' (p.trans τ.symm) hp' hcomp
    refine ⟨?_, ?_, ?_⟩
    · intro e
      unfold assignByOrder
      rw [hpeq]
      simp only [Equiv.symm_trans_apply, Equiv.symm_symm]
    · unfold assignByOrder
      exact Equiv.sum_comp p.symm vals
    · unfold assignByOrder
      exact Equiv.sum_comp p.symm (fun e => vals e ^ 2)

end MidpointAndRank

end

#print axioms centered_cross_geometry
#print axioms weighted_reciprocal_free_capital_ascent
#print axioms certified_reciprocal_step_ascent
#print axioms certified_reciprocal_step_ascent_tol
#print axioms reciprocal_midpoint_equivariance_and_decoupling

end Molecular3D.ReciprocalLattice
