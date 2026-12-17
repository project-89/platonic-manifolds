import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Arsinh
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# M3D-17 · Graph-Safe Signed Log-Debye, Centered Schur Gram & Consensus Bounds

PROVEN (Lean 4) under stated mathematical premises:

1. **`signed_log_positive_and_error`:** For any positive scale `s > 0` and any
   real power `P : ℝ` (including negative non-Euclidean shortest-path powers),
   the smooth signed logarithmic continuation
   `T_s(P) = log s + arcsinh (P / (2 s))` equals `log ((P + √(P² + 4s²)) / 2)`
   with strictly positive argument, is strictly increasing on all of `ℝ`, and
   satisfies `0 ≤ T_s(P) − log P ≤ s² / P²` whenever `P > 0`.
2. **`centered_schur_feature_gram`:**
   - The full coherence matrix `W = (J + U Uᵀ) / 2` is positive semidefinite.
   - The explicit tensor feature map `Φ(z, b) = (z, z ⊗ b) / √2` realizes
     the parameter-free Schur kernel `(z_i · z_j)(1 + b_i · b_j) / 2`.
   - Double-centering the Schur Gram matrix over reference rows equals the
     Gram matrix of mean-centered tensor features and is therefore PSD.
3. **`consensus_decomposition_bound`:** For any finite pair set of size `m > 0`,
   pair weights `W_e`, and pair contributions `a_e`:
   `∑_e W_e a_e = W̄ (∑_e a_e) + ∑_e (W_e − W̄)(a_e − ā)`,
   with exact Cauchy–Schwarz bound on the pair-specific residual and exact
   vanishing at uniform consensus `W_e ≡ W̄`.

These theorems certify the mathematical identities and positivity guarantees of
M3D-17; empirical predictive performance on the 1,011-drug cohort is tested
separately.
-/

namespace Molecular3D.SchurBridge

noncomputable section

/-! ### 1. Graph-Safe Signed Logarithmic Continuation -/

section SignedLog

/-- Smooth strictly positive continuation argument `(P + √(P² + 4s²)) / 2`. -/
def signedLogArg (s P : ℝ) : ℝ := (P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2

/-- Smooth signed logarithmic continuation `T_s(P) = log s + arsinh(P / (2s))`. -/
def signedLog (s P : ℝ) : ℝ := Real.log s + Real.arsinh (P / (2 * s))

theorem signedLogArg_pos (s P : ℝ) (hs : 0 < s) : 0 < signedLogArg s P := by
  unfold signedLogArg
  have h1 : P ^ 2 < P ^ 2 + 4 * s ^ 2 := by nlinarith
  have h2 : |P| < Real.sqrt (P ^ 2 + 4 * s ^ 2) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg P) h1
  have h3 : -P ≤ |P| := neg_le_abs P
  linarith

theorem signedLog_eq_log_arg (s P : ℝ) (hs : 0 < s) :
    signedLog s P = Real.log (signedLogArg s P) := by
  unfold signedLog signedLogArg Real.arsinh
  have h2s : 0 < 2 * s := by linarith
  have hsq : Real.sqrt (1 + (P / (2 * s)) ^ 2) = Real.sqrt (P ^ 2 + 4 * s ^ 2) / (2 * s) := by
    have hinside : 1 + (P / (2 * s)) ^ 2 = (P ^ 2 + 4 * s ^ 2) / (2 * s) ^ 2 := by
      field_simp
      ring
    rw [hinside, Real.sqrt_div (by positivity), Real.sqrt_sq h2s.le]
  have hinner_pos : 0 < P / (2 * s) + Real.sqrt (1 + (P / (2 * s)) ^ 2) := by
    rw [hsq]
    have harg := signedLogArg_pos s P hs
    unfold signedLogArg at harg
    have hEq : P / (2 * s) + Real.sqrt (P ^ 2 + 4 * s ^ 2) / (2 * s) =
        ((P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2) / s := by
      field_simp
    rw [hEq]
    exact div_pos harg hs
  rw [← Real.log_mul hs.ne' hinner_pos.ne']
  congr 1
  rw [hsq]
  field_simp

theorem signedLog_strictMono (s : ℝ) (hs : 0 < s) : StrictMono (signedLog s) := by
  intro a b hab
  unfold signedLog
  have h2s : 0 < 2 * s := by linarith
  have hdiv : a / (2 * s) < b / (2 * s) := div_lt_div_of_pos_right hab h2s
  have harc : Real.arsinh (a / (2 * s)) < Real.arsinh (b / (2 * s)) :=
    Real.sinhOrderIso.symm.strictMono hdiv
  linarith

/-- **Graph-Safe Signed Log Positivity & Positive-Domain Error Bound.**
For every `s > 0`:
1. `signedLogArg s P > 0` for ALL `P ∈ ℝ`,
2. `signedLog s P = log (signedLogArg s P)` and is strictly increasing on `ℝ`,
3. For `P > 0`, `0 ≤ signedLog s P − log P ≤ s² / P²`. -/
theorem signed_log_positive_and_error (s : ℝ) (hs : 0 < s) :
    (∀ P : ℝ, 0 < signedLogArg s P) ∧
    (∀ P : ℝ, signedLog s P = Real.log (signedLogArg s P)) ∧
    StrictMono (signedLog s) ∧
    (∀ P : ℝ, 0 < P →
      0 ≤ signedLog s P - Real.log P ∧ signedLog s P - Real.log P ≤ s ^ 2 / P ^ 2) := by
  refine ⟨fun P => signedLogArg_pos s P hs, fun P => signedLog_eq_log_arg s P hs,
          signedLog_strictMono s hs, ?_⟩
  intro P hP
  rw [signedLog_eq_log_arg s P hs]
  have harg : 0 < signedLogArg s P := signedLogArg_pos s P hs
  have hge : P ≤ signedLogArg s P := by
    unfold signedLogArg
    have hsq : Real.sqrt (P ^ 2) ≤ Real.sqrt (P ^ 2 + 4 * s ^ 2) :=
      Real.sqrt_le_sqrt (by nlinarith)
    rw [Real.sqrt_sq hP.le] at hsq
    linarith
  have hlow : 0 ≤ Real.log (signedLogArg s P) - Real.log P := by
    have := Real.log_le_log hP hge
    linarith
  have hup : Real.log (signedLogArg s P) - Real.log P ≤ s ^ 2 / P ^ 2 := by
    rw [← Real.log_div harg.ne' hP.ne']
    have hlog := Real.log_le_sub_one_of_pos (div_pos harg hP)
    have hrt : Real.sqrt (P ^ 2 + 4 * s ^ 2) ≤ P + 2 * (s ^ 2 / P) := by
      have hrhs : 0 ≤ P + 2 * (s ^ 2 / P) := by positivity
      have hsq_le : Real.sqrt (P ^ 2 + 4 * s ^ 2) ≤ Real.sqrt ((P + 2 * (s ^ 2 / P)) ^ 2) := by
        apply Real.sqrt_le_sqrt
        have hsq_eq : (P + 2 * (s ^ 2 / P)) ^ 2 = P ^ 2 + 4 * s ^ 2 + (2 * (s ^ 2 / P)) ^ 2 := by
          field_simp
          ring
        rw [hsq_eq]
        nlinarith [sq_nonneg (2 * (s ^ 2 / P))]
      rwa [Real.sqrt_sq hrhs] at hsq_le
    have hrat : signedLogArg s P / P - 1 ≤ s ^ 2 / P ^ 2 := by
      unfold signedLogArg
      have hnum : (P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2 - P ≤ s ^ 2 / P := by linarith
      have hstep : ((P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2 - P) / P ≤ (s ^ 2 / P) / P :=
        div_le_div_of_nonneg_right hnum hP.le
      have hL : ((P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2) / P - 1 =
          ((P + Real.sqrt (P ^ 2 + 4 * s ^ 2)) / 2 - P) / P := by
        field_simp
      have hR : (s ^ 2 / P) / P = s ^ 2 / P ^ 2 := by
        field_simp
      linarith
    linarith
  exact ⟨hlow, hup⟩

end SignedLog

/-! ### 2. Full Coherence PSD & Reference-Centered Schur Feature Gram -/

section CenteredSchur

variable {n d dz db : ℕ}

def dot {k : ℕ} (x y : Fin k → ℝ) : ℝ := ∑ a : Fin k, x a * y a

/-- The full coherence weight matrix `W_{ij} = (1 + u_i · u_j) / 2` is positive semidefinite. -/
theorem coherence_matrix_psd (u : Fin n → Fin d → ℝ) (c : Fin n → ℝ) :
    0 ≤ ∑ i : Fin n, ∑ j : Fin n, c i * c j * ((1 + dot (u i) (u j)) / 2) := by
  have h1 : ∑ i : Fin n, ∑ j : Fin n, c i * c j * ((1 + dot (u i) (u j)) / 2) =
      (1 / 2) * (∑ i : Fin n, c i) ^ 2 +
      (1 / 2) * ∑ a : Fin d, (∑ i : Fin n, c i * u i a) ^ 2 := by
    have hsplit : ∀ i j : Fin n,
        c i * c j * ((1 + dot (u i) (u j)) / 2) =
          (1 / 2) * (c i * c j) + (1 / 2) * ∑ a : Fin d, (c i * u i a) * (c j * u j a) := by
      intro i j
      unfold dot
      have hterm : ∑ a : Fin d, c i * c j * (u i a * u j a) =
          ∑ a : Fin d, (c i * u i a) * (c j * u j a) :=
        Finset.sum_congr rfl fun a _ => by ring
      calc c i * c j * ((1 + ∑ a : Fin d, u i a * u j a) / 2)
          = (1 / 2) * (c i * c j) + (1 / 2) * (c i * c j * ∑ a : Fin d, u i a * u j a) := by ring
        _ = (1 / 2) * (c i * c j) + (1 / 2) * ∑ a : Fin d, c i * c j * (u i a * u j a) := by
            rw [Finset.mul_sum]
        _ = (1 / 2) * (c i * c j) + (1 / 2) * ∑ a : Fin d, (c i * u i a) * (c j * u j a) := by
            rw [hterm]
    simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum]
    congr 1
    · congr 1
      rw [sq, Finset.sum_mul]
    · congr 1
      calc ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin d, (c i * u i a) * (c j * u j a)
          = ∑ i : Fin n, ∑ a : Fin d, ∑ j : Fin n, (c i * u i a) * (c j * u j a) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ a : Fin d, ∑ i : Fin n, ∑ j : Fin n, (c i * u i a) * (c j * u j a) :=
            Finset.sum_comm
        _ = ∑ a : Fin d, (∑ i : Fin n, c i * u i a) ^ 2 := by
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
  rw [h1]
  have ha : 0 ≤ (1 / 2 : ℝ) * (∑ i : Fin n, c i) ^ 2 := by positivity
  have hb : 0 ≤ (1 / 2 : ℝ) * ∑ a : Fin d, (∑ i : Fin n, c i * u i a) ^ 2 :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun a _ => sq_nonneg _)
  linarith

/-- Explicit tensor feature map `Φ(z, b) = (z, z ⊗ b) / √2` on `Fin dz ⊕ (Fin dz × Fin db)`. -/
def schurFeature (z : Fin dz → ℝ) (b : Fin db → ℝ) : Fin dz ⊕ (Fin dz × Fin db) → ℝ
  | Sum.inl a => z a / Real.sqrt 2
  | Sum.inr p => (z p.1 * b p.2) / Real.sqrt 2

/-- Inner product on the Schur feature space `Fin dz ⊕ (Fin dz × Fin db)`. -/
def schurDot (x y : Fin dz ⊕ (Fin dz × Fin db) → ℝ) : ℝ :=
  (∑ a : Fin dz, x (Sum.inl a) * y (Sum.inl a)) +
    ∑ a : Fin dz, ∑ β : Fin db, x (Sum.inr (a, β)) * y (Sum.inr (a, β))

/-- Parameter-free Schur product kernel `(z_i · z_j)(1 + b_i · b_j) / 2`. -/
def schurKernel (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) (i j : Fin n) : ℝ :=
  dot (z i) (z j) * ((1 + dot (b i) (b j)) / 2)

/-- Exact Gram identity: `schurDot (Φ(z_i, b_i)) (Φ(z_j, b_j)) = schurKernel z b i j`. -/
theorem schurFeature_gram_eq (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) (i j : Fin n) :
    schurDot (schurFeature (z i) (b i)) (schurFeature (z j) (b j)) = schurKernel z b i j := by
  unfold schurDot schurFeature schurKernel dot
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have h1 : ∑ a : Fin dz, (z i a / Real.sqrt 2) * (z j a / Real.sqrt 2) =
      (∑ a : Fin dz, z i a * z j a) / 2 := by
    rw [div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [div_mul_div_comm, h2, div_eq_mul_inv]
  have h2sum : ∑ a : Fin dz, ∑ β : Fin db,
      ((z i a * b i β) / Real.sqrt 2) * ((z j a * b j β) / Real.sqrt 2) =
      ((∑ a : Fin dz, z i a * z j a) * (∑ β : Fin db, b i β * b j β)) / 2 := by
    rw [div_eq_mul_inv, Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun β _ => ?_
    rw [div_mul_div_comm, h2, div_eq_mul_inv]
    ring
  rw [h1, h2sum]
  ring

/-- Mean-centered Schur feature vector `Φ̃_i = Φ_i − (1/n) ∑_k Φ_k`. -/
def centeredSchurFeature (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ)
    (i : Fin n) (p : Fin dz ⊕ (Fin dz × Fin db)) : ℝ :=
  schurFeature (z i) (b i) p - (∑ k : Fin n, schurFeature (z k) (b k) p) / n

/-- Double-centered Schur Gram matrix `K̃_{ij} = K_{ij} − μ_i − μ_j + μ`. -/
def centeredSchurKernel (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) (i j : Fin n) : ℝ :=
  schurKernel z b i j -
    (∑ k : Fin n, schurKernel z b i k) / n -
    (∑ k : Fin n, schurKernel z b k j) / n +
    (∑ k : Fin n, ∑ l : Fin n, schurKernel z b k l) / (n * n)

private theorem schurDot_sub_left (x y w : Fin dz ⊕ (Fin dz × Fin db) → ℝ) :
    schurDot (fun p => x p - y p) w = schurDot x w - schurDot y w := by
  unfold schurDot
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  ring

private theorem schurDot_sub_right (x y w : Fin dz ⊕ (Fin dz × Fin db) → ℝ) :
    schurDot x (fun p => y p - w p) = schurDot x y - schurDot x w := by
  unfold schurDot
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  ring

private theorem schurDot_div_left (x y : Fin dz ⊕ (Fin dz × Fin db) → ℝ) (r : ℝ) :
    schurDot (fun p => x p / r) y = schurDot x y / r := by
  unfold schurDot
  have ha : ∑ a : Fin dz, (x (Sum.inl a) / r) * y (Sum.inl a) =
      (∑ a : Fin dz, x (Sum.inl a) * y (Sum.inl a)) * r⁻¹ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hb : ∑ a : Fin dz, ∑ β : Fin db, (x (Sum.inr (a, β)) / r) * y (Sum.inr (a, β)) =
      (∑ a : Fin dz, ∑ β : Fin db, x (Sum.inr (a, β)) * y (Sum.inr (a, β))) * r⁻¹ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun β _ => by ring
  rw [ha, hb, div_eq_mul_inv]
  ring

private theorem schurDot_div_right (x y : Fin dz ⊕ (Fin dz × Fin db) → ℝ) (r : ℝ) :
    schurDot x (fun p => y p / r) = schurDot x y / r := by
  unfold schurDot
  have ha : ∑ a : Fin dz, x (Sum.inl a) * (y (Sum.inl a) / r) =
      (∑ a : Fin dz, x (Sum.inl a) * y (Sum.inl a)) * r⁻¹ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hb : ∑ a : Fin dz, ∑ β : Fin db, x (Sum.inr (a, β)) * (y (Sum.inr (a, β)) / r) =
      (∑ a : Fin dz, ∑ β : Fin db, x (Sum.inr (a, β)) * y (Sum.inr (a, β))) * r⁻¹ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun β _ => by ring
  rw [ha, hb, div_eq_mul_inv]
  ring

private theorem schurDot_sum_left (f : Fin n → Fin dz ⊕ (Fin dz × Fin db) → ℝ)
    (y : Fin dz ⊕ (Fin dz × Fin db) → ℝ) :
    schurDot (fun p => ∑ k : Fin n, f k p) y = ∑ k : Fin n, schurDot (f k) y := by
  unfold schurDot
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_add_distrib]
  congr 1
  · exact Finset.sum_comm
  · calc ∑ a : Fin dz, ∑ β : Fin db, ∑ k : Fin n, f k (Sum.inr (a, β)) * y (Sum.inr (a, β))
        = ∑ a : Fin dz, ∑ k : Fin n, ∑ β : Fin db, f k (Sum.inr (a, β)) * y (Sum.inr (a, β)) :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ k : Fin n, ∑ a : Fin dz, ∑ β : Fin db, f k (Sum.inr (a, β)) * y (Sum.inr (a, β)) :=
          Finset.sum_comm

private theorem schurDot_sum_right (x : Fin dz ⊕ (Fin dz × Fin db) → ℝ)
    (f : Fin n → Fin dz ⊕ (Fin dz × Fin db) → ℝ) :
    schurDot x (fun p => ∑ k : Fin n, f k p) = ∑ k : Fin n, schurDot x (f k) := by
  unfold schurDot
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_add_distrib]
  congr 1
  · exact Finset.sum_comm
  · calc ∑ a : Fin dz, ∑ β : Fin db, ∑ k : Fin n, x (Sum.inr (a, β)) * f k (Sum.inr (a, β))
        = ∑ a : Fin dz, ∑ k : Fin n, ∑ β : Fin db, x (Sum.inr (a, β)) * f k (Sum.inr (a, β)) :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ k : Fin n, ∑ a : Fin dz, ∑ β : Fin db, x (Sum.inr (a, β)) * f k (Sum.inr (a, β)) :=
          Finset.sum_comm

/-- **Centered Schur Feature Gram Identity & PSD Closure.**
The reference-centered Schur Gram matrix equals the exact inner product of
mean-centered tensor features `Φ̃_i`, and is positive semidefinite. -/
theorem centered_schur_feature_gram (z : Fin n → Fin dz → ℝ) (b : Fin n → Fin db → ℝ) :
    (∀ i j : Fin n,
      centeredSchurKernel z b i j =
        schurDot (centeredSchurFeature z b i) (centeredSchurFeature z b j)) ∧
    (∀ c : Fin n → ℝ,
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, c i * c j * centeredSchurKernel z b i j) := by
  have hgram : ∀ i j : Fin n,
      centeredSchurKernel z b i j =
        schurDot (centeredSchurFeature z b i) (centeredSchurFeature z b j) := by
    intro i j
    unfold centeredSchurFeature centeredSchurKernel
    rw [schurDot_sub_left, schurDot_sub_right, schurDot_sub_right]
    rw [schurDot_div_left, schurDot_div_right, schurDot_div_left, schurDot_div_right]
    rw [schurDot_sum_left, schurDot_sum_right, schurDot_sum_left]
    simp_rw [schurDot_sum_right, schurFeature_gram_eq]
    rw [div_div]
    ring
  refine ⟨hgram, ?_⟩
  intro c
  simp_rw [hgram]
  have hquad : ∑ i : Fin n, ∑ j : Fin n,
        c i * c j * schurDot (centeredSchurFeature z b i) (centeredSchurFeature z b j) =
      (∑ a : Fin dz, (∑ i : Fin n, c i * centeredSchurFeature z b i (Sum.inl a)) ^ 2) +
      (∑ a : Fin dz, ∑ β : Fin db,
        (∑ i : Fin n, c i * centeredSchurFeature z b i (Sum.inr (a, β))) ^ 2) := by
    unfold schurDot
    have hsplit : ∀ i j : Fin n,
        c i * c j * ((∑ a : Fin dz, centeredSchurFeature z b i (Sum.inl a) *
                                    centeredSchurFeature z b j (Sum.inl a)) +
                     ∑ a : Fin dz, ∑ β : Fin db,
                       centeredSchurFeature z b i (Sum.inr (a, β)) *
                       centeredSchurFeature z b j (Sum.inr (a, β))) =
        (∑ a : Fin dz, (c i * centeredSchurFeature z b i (Sum.inl a)) *
                       (c j * centeredSchurFeature z b j (Sum.inl a))) +
        (∑ a : Fin dz, ∑ β : Fin db,
          (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
          (c j * centeredSchurFeature z b j (Sum.inr (a, β)))) := by
      intro i j
      rw [mul_add, Finset.mul_sum, Finset.mul_sum]
      congr 1
      · refine Finset.sum_congr rfl fun a _ => by ring
      · refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun β _ => by ring
    simp_rw [hsplit, Finset.sum_add_distrib]
    congr 1
    · calc ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin dz,
            (c i * centeredSchurFeature z b i (Sum.inl a)) *
            (c j * centeredSchurFeature z b j (Sum.inl a))
          = ∑ i : Fin n, ∑ a : Fin dz, ∑ j : Fin n,
            (c i * centeredSchurFeature z b i (Sum.inl a)) *
            (c j * centeredSchurFeature z b j (Sum.inl a)) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ a : Fin dz, ∑ i : Fin n, ∑ j : Fin n,
            (c i * centeredSchurFeature z b i (Sum.inl a)) *
            (c j * centeredSchurFeature z b j (Sum.inl a)) :=
            Finset.sum_comm
        _ = ∑ a : Fin dz, (∑ i : Fin n, c i * centeredSchurFeature z b i (Sum.inl a)) ^ 2 := by
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
    · calc ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin dz, ∑ β : Fin db,
            (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
            (c j * centeredSchurFeature z b j (Sum.inr (a, β)))
          = ∑ i : Fin n, ∑ a : Fin dz, ∑ j : Fin n, ∑ β : Fin db,
            (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
            (c j * centeredSchurFeature z b j (Sum.inr (a, β))) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ a : Fin dz, ∑ i : Fin n, ∑ j : Fin n, ∑ β : Fin db,
            (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
            (c j * centeredSchurFeature z b j (Sum.inr (a, β))) :=
            Finset.sum_comm
        _ = ∑ a : Fin dz, ∑ i : Fin n, ∑ β : Fin db, ∑ j : Fin n,
            (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
            (c j * centeredSchurFeature z b j (Sum.inr (a, β))) :=
            Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ a : Fin dz, ∑ β : Fin db, ∑ i : Fin n, ∑ j : Fin n,
            (c i * centeredSchurFeature z b i (Sum.inr (a, β))) *
            (c j * centeredSchurFeature z b j (Sum.inr (a, β))) :=
            Finset.sum_congr rfl fun a _ => Finset.sum_comm
        _ = ∑ a : Fin dz, ∑ β : Fin db,
            (∑ i : Fin n, c i * centeredSchurFeature z b i (Sum.inr (a, β))) ^ 2 := by
            refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun β _ => ?_
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
  rw [hquad]
  exact add_nonneg
    (Finset.sum_nonneg fun a _ => sq_nonneg _)
    (Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun β _ => sq_nonneg _)

end CenteredSchur

/-! ### 3. Consensus Decomposition & Cauchy–Schwarz Residual Bound -/

section ConsensusBound

variable {m : ℕ}

/-- **Consensus Decomposition & Residual Bound.**
For any `m > 0` pair weights `w` and pair observables `a`, with means `w̄ = (∑ w)/m`,
`ā = (∑ a)/m`:
1. `∑_e w_e a_e = w̄ (∑_e a_e) + ∑_e (w_e − w̄)(a_e − ā)`,
2. `(∑_e (w_e − w̄)(a_e − ā))² ≤ (∑_e (w_e − w̄)²)(∑_e (a_e − ā)²)`,
3. When weights are uniform (`∀ e, w_e = w̄`), the pair-specific residual vanishes identically. -/
theorem consensus_decomposition_bound (hm : 0 < m) (w a : Fin m → ℝ) :
    let wBar : ℝ := (∑ e : Fin m, w e) / m
    let aBar : ℝ := (∑ e : Fin m, a e) / m
    (∑ e : Fin m, w e * a e) =
      wBar * (∑ e : Fin m, a e) + ∑ e : Fin m, (w e - wBar) * (a e - aBar) ∧
    (∑ e : Fin m, (w e - wBar) * (a e - aBar)) ^ 2 ≤
      (∑ e : Fin m, (w e - wBar) ^ 2) * (∑ e : Fin m, (a e - aBar) ^ 2) ∧
    ((∀ e : Fin m, w e = wBar) → ∑ e : Fin m, w e * a e = wBar * ∑ e : Fin m, a e) := by
  intro wBar aBar
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hsum_w : ∑ e : Fin m, (w e - wBar) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp only [wBar]
    field_simp
    ring
  have hdecomp : ∑ e : Fin m, w e * a e =
      wBar * (∑ e : Fin m, a e) + ∑ e : Fin m, (w e - wBar) * (a e - aBar) := by
    have hcov : ∑ e : Fin m, (w e - wBar) * (a e - aBar) =
        (∑ e : Fin m, w e * a e) - wBar * (∑ e : Fin m, a e) -
        aBar * (∑ e : Fin m, (w e - wBar)) := by
      calc ∑ e : Fin m, (w e - wBar) * (a e - aBar)
          = ∑ e : Fin m, (w e * a e - wBar * a e - aBar * (w e - wBar)) :=
            Finset.sum_congr rfl fun e _ => by ring
        _ = (∑ e : Fin m, w e * a e) - (∑ e : Fin m, wBar * a e) -
            (∑ e : Fin m, aBar * (w e - wBar)) := by
            rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]
        _ = (∑ e : Fin m, w e * a e) - wBar * (∑ e : Fin m, a e) -
            aBar * (∑ e : Fin m, (w e - wBar)) := by
            rw [← Finset.mul_sum, ← Finset.mul_sum]
    rw [hcov, hsum_w]
    ring
  have hcs : (∑ e : Fin m, (w e - wBar) * (a e - aBar)) ^ 2 ≤
      (∑ e : Fin m, (w e - wBar) ^ 2) * (∑ e : Fin m, (a e - aBar) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun e => w e - wBar) (fun e => a e - aBar)
  have hconst : (∀ e : Fin m, w e = wBar) → ∑ e : Fin m, w e * a e = wBar * ∑ e : Fin m, a e := by
    intro h
    rw [hdecomp]
    have hzero : ∑ e : Fin m, (w e - wBar) * (a e - aBar) = 0 := by
      refine Finset.sum_eq_zero fun e _ => ?_
      rw [h e]; ring
    rw [hzero, add_zero]
  exact ⟨hdecomp, hcs, hconst⟩

end ConsensusBound

end

#print axioms signed_log_positive_and_error
#print axioms coherence_matrix_psd
#print axioms centered_schur_feature_gram
#print axioms consensus_decomposition_bound

end Molecular3D.SchurBridge
