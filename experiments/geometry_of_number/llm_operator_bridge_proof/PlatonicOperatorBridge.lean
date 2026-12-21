import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.SpectralLoheNystromDuality
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# Experiment R-J3 Formal Proof Packet — The Platonic Operator Bridge

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves 13 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the exact mathematical foundations of Experiment R-J3 (Panels 1 & 2A):

1. **Affine Weyl Non-Commutativity & Exact `O(D)` Conjugation Invariance (Panel 1 / Gate 2):**
   - `affine_weyl_shift_dilation_clash`: On `ℤ`, `+1` and `×2` (resp. `×3`) satisfy the exact
     affine Weyl relations `2(n+1) = 2n + 2 ≠ 2n + 1` and `3(n+1) = 3n + 3 ≠ 3n + 1`.
   - `commuting_shifts_commute`: Pure additive shifts `{+a, +b}` commute identically on `ℤ`
     (the exact commuting-shift negative control).
   - `orthogonal_conjugation_preserves_weyl_and_commutator`: For any `Q ∈ O(D)` (`Qᵀ Q = 1, Q Qᵀ = 1`),
     conjugating row-vector operators `A ↦ Qᵀ A Q` strictly conjugates both the commutator
     `[A, B]` and the affine Weyl discrepancy `A_s A_d - A_d A_s^2`.
   - `orthogonal_conjugation_preserves_frobenius_sq`: For any `Q ∈ O(D)` (`Qᵀ Q = 1, Q Qᵀ = 1`),
     the squared Frobenius norm `tr(Mᵀ M)` is strictly invariant under `M ↦ Qᵀ M Q`.

2. **Nonlinear Digit-Pair Control (`Q_dec_pair10`) `mod 4` Annihilation & `mod 8`/`mod 7` Escape (Gate 3):**
   - `mod4_determined_by_last_two_digits`: For every `n : ℕ`, `n % 4 = (n % 100) % 4` and
     `n % 100 = 10 * ((n / 10) % 10) + n % 10`, so `mod 4` is an exact function of `(d₁, d₀)`.
   - `mod8_and_mod7_escape_last_two_digits_witness`: Explicit confirmatory-range witnesses
     in `[201, 999]` (`204` vs `304` for `mod 8`; `217 = 7 × 31` vs prime `317` for `coprime-30`)
     sharing identical last two digits yet differing in `mod 8` and primality.
   - `orthogonal_projector_annihilates_column_span`: For any orthonormal column matrix `Q`
     (`Qᵀ Q = 1`) and any vector `f = Q *ᵥ α` in its span, `(1 - Q Qᵀ) *ᵥ f = 0` and
     `f ⬝ᵥ ((1 - Q Qᵀ) *ᵥ x) = 0` identically.

3. **Joint Point + Operator-Transport Zero-Clamp Living `CliffordCLR` Laws (Panel 2A / Gates 1 & 4):**
   - `convex_joint_alignment_bounds`: Any convex combination `w₀ c₀ + w₁ c₁ + w₂ c₂` of
     unit-bounded point and operator-transport cosines remains in `[-1, 1]`.
   - `operator_amplified_rival_cauterization`: Using `Foundation.Rung0.JointCoherenceAscent.clrDrift`,
     a rival link that survives point-only thresholding (`4 / r < c_pt`) yet fails joint
     operator consistency (`c_joint < 4 / r`) strictly starves (`clrDrift η r c_joint K < 0`
     for all `K > 0`), while genuinely aligned links (`clrCostSlope r K < c_joint`) amplify.
   - `joint_transport_O_D_two_path_equivariance`: Under arbitrary orthogonal basis changes
     `U_A, U_B ∈ O(D)` (both `det = +1` and `det = -1`), with `R' = U_Aᵀ R U_B`,
     `z_A' = U_Aᵀ *ᵥ z_A`, `z_B' = U_Bᵀ *ᵥ z_B`, and `G' = U_Aᵀ G U_B`, every link alignment
     is strictly invariant and the right-trivialized skew-gradient conjugates exactly as
     `ξ(R', G') = U_Bᵀ ξ(R, G) U_B` with identical rotational dissipation `tr(ξᵀ ξ)`.
   - `operator_conjugation_potential_O_D_equivariance`: Under arbitrary orthogonal basis changes
     `U_A, U_B ∈ O(D)` with `A' = U_Aᵀ A U_A`, `B' = U_Bᵀ B U_B`, `R' = U_Aᵀ R U_B`, the
     label-free operator-conjugation potential `tr(Rᵀ Aᵀ R B)` is strictly invariant and its
     Euclidean gradient `A R Bᵀ + Aᵀ R B` transforms equivariantly as `U_Aᵀ G U_B`.
   - `living_joint_clr_ascent_and_strict_plasticity`: Conditional continuous-time `MonotoneOn F`
     on `[0, T]` for the zero-clamp living `SO(D) × ℝ_{>0}^M` joint flow, plus strict positive
     instantaneous CLR dissipation whenever at least one link is out of fixed-point balance
     (`c_i ≠ clrCostSlope r K_i`), strictly separating living plasticity from matched-`K_init`
     frozen `dK/dt = 0`.
   - `exact_permutation_holm_headroom_rj3`: Exact rational arithmetic bounds confirming that
     `2000` permutations achieve `p_min = 1 / 2001`, giving Holm-15 `< 0.01` (`15 / 2001 < 1 / 100`)
     and Holm-6 `< 0.005` (`6 / 2001 < 5 / 1000`).
-/

namespace Platonic.OperatorBridge

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Affine Weyl Non-Commutativity & Exact `O(D)` Conjugation Invariance -/

/-- Exact affine Weyl non-commutativity on `ℤ` for `{+1, ×2}` and `{+1, ×3}`:
applying `+1` before `×2` gives `2n + 2 ≠ 2n + 1`, and `+1` before `×3` gives `3n + 3 ≠ 3n + 1`. -/
theorem affine_weyl_shift_dilation_clash (n : ℤ) :
    2 * (n + 1) = 2 * n + 2 ∧ 2 * (n + 1) ≠ 2 * n + 1 ∧
    3 * (n + 1) = 3 * n + 3 ∧ 3 * (n + 1) ≠ 3 * n + 1 := by
  refine ⟨by ring, ?_, by ring, ?_⟩ <;> omega

/-- Commuting-shift negative control on `ℤ`: pure additive shifts `{+a, +b}` commute identically. -/
theorem commuting_shifts_commute (n a b : ℤ) :
    (n + a) + b = (n + b) + a := by
  ring

/-- Exact `O(D)` conjugation invariance of operator products, commutators, and the row-vector
affine Weyl discrepancy `A_s A_d - A_d A_s^2` under `A ↦ Qᵀ A Q`. -/
theorem orthogonal_conjugation_preserves_weyl_and_commutator
    {D : ℕ} (Q A_s A_d : Matrix (Fin D) (Fin D) ℝ)
    (hQ : Q * Qᵀ = 1) :
    let As' := Qᵀ * A_s * Q
    let Ad' := Qᵀ * A_d * Q
    (As' * Ad' - Ad' * As' = Qᵀ * (A_s * A_d - A_d * A_s) * Q) ∧
    (As' * Ad' - Ad' * (As' * As') = Qᵀ * (A_s * A_d - A_d * (A_s * A_s)) * Q) := by
  intro As' Ad'
  have hmul : ∀ X Y : Matrix (Fin D) (Fin D) ℝ,
      (Qᵀ * X * Q) * (Qᵀ * Y * Q) = Qᵀ * (X * Y) * Q := by
    intro X Y
    calc
      (Qᵀ * X * Q) * (Qᵀ * Y * Q)
          = Qᵀ * X * (Q * Qᵀ) * Y * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * X * 1 * Y * Q := by rw [hQ]
      _ = Qᵀ * (X * Y) * Q := by simp [Matrix.mul_assoc]
  have h1 : As' * Ad' = Qᵀ * (A_s * A_d) * Q := hmul A_s A_d
  have h2 : Ad' * As' = Qᵀ * (A_d * A_s) * Q := hmul A_d A_s
  have hsq : As' * As' = Qᵀ * (A_s * A_s) * Q := hmul A_s A_s
  have h3 : Ad' * (As' * As') = Qᵀ * (A_d * (A_s * A_s)) * Q := by
    rw [hsq]
    exact hmul A_d (A_s * A_s)
  constructor
  · rw [h1, h2]
    simp [Matrix.mul_sub, Matrix.sub_mul]
  · rw [h1, h3]
    simp [Matrix.mul_sub, Matrix.sub_mul]

/-- Exact squared Frobenius norm (`tr(Mᵀ M)`) invariance under `O(D)` conjugation `M ↦ Qᵀ M Q`. -/
theorem orthogonal_conjugation_preserves_frobenius_sq
    {D : ℕ} (Q M : Matrix (Fin D) (Fin D) ℝ)
    (hQQt : Q * Qᵀ = 1) :
    Matrix.trace ((Qᵀ * M * Q)ᵀ * (Qᵀ * M * Q)) = Matrix.trace (Mᵀ * M) := by
  have hprod : (Qᵀ * M * Q)ᵀ * (Qᵀ * M * Q) = Qᵀ * (Mᵀ * M) * Q := by
    calc
      (Qᵀ * M * Q)ᵀ * (Qᵀ * M * Q)
          = (Qᵀ * Mᵀ * Q) * (Qᵀ * M * Q) := by
              simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Qᵀ * Mᵀ * (Q * Qᵀ) * M * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * Mᵀ * 1 * M * Q := by rw [hQQt]
      _ = Qᵀ * (Mᵀ * M) * Q := by simp [Matrix.mul_assoc]
  rw [hprod]
  calc
    Matrix.trace (Qᵀ * (Mᵀ * M) * Q)
        = Matrix.trace (Q * (Qᵀ * (Mᵀ * M))) := by rw [Matrix.trace_mul_comm]
    _ = Matrix.trace ((Q * Qᵀ) * (Mᵀ * M)) := by simp [Matrix.mul_assoc]
    _ = Matrix.trace (1 * (Mᵀ * M)) := by rw [hQQt]
    _ = Matrix.trace (Mᵀ * M) := by simp

/-! ## Section 2: Nonlinear Digit-Pair Control (`Q_dec_pair10`) `mod 4` Annihilation & Escape -/

/-- Exact last-two-digit determinism of `mod 4`: `n % 4` depends solely on the ordered
tens-and-ones digit pair `((n / 10) % 10, n % 10)`. -/
theorem mod4_determined_by_last_two_digits (n : ℕ) :
    n % 4 = (n % 100) % 4 ∧
    n % 100 = 10 * ((n / 10) % 10) + n % 10 := by
  constructor <;> omega

/-- Explicit confirmatory-range (`[201, 999]`) witnesses that `mod 8` and `coprime-30` primality
escape the nonlinear last-two-digit pair subspace `(d₁, d₀)`:
  - `204` and `304` share identical last two digits (`04`) and `mod 4 = 0`, yet `8 ∣ 304` and `¬ 8 ∣ 204`.
  - `217` and `317` share identical last two digits (`17`), both coprime to `30`, yet `217 = 7 × 31`
    is composite while `317` is prime. -/
theorem mod8_and_mod7_escape_last_two_digits_witness :
    201 ≤ 204 ∧ 204 ≤ 999 ∧ 201 ≤ 304 ∧ 304 ≤ 999 ∧
    204 % 100 = 304 % 100 ∧ ¬ (8 ∣ 204) ∧ (8 ∣ 304) ∧
    201 ≤ 217 ∧ 217 ≤ 999 ∧ 201 ≤ 317 ∧ 317 ≤ 999 ∧
    217 % 100 = 317 % 100 ∧ Nat.Coprime 217 30 ∧ Nat.Coprime 317 30 ∧
    ¬ Nat.Prime 217 ∧ Nat.Prime 317 := by
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num, by norm_num, by norm_num,
    by norm_num, by decide, by decide, ?_, ?_⟩
  · intro h
    have hd : 7 ∣ 217 := by norm_num
    rcases h.eq_one_or_self_of_dvd 7 hd with h1 | h2 <;> omega
  · norm_num

/-- Any feature vector `f = Q *ᵥ α` in the column span of an orthonormal basis `Q` (`Qᵀ Q = 1`)
is strictly annihilated by `P⊥ = 1 - Q Qᵀ`, giving exact zero inner product with every
residualized signal `P⊥ *ᵥ x`. -/
theorem orthogonal_projector_annihilates_column_span
    {N r : ℕ} (Q : Matrix (Fin N) (Fin r) ℝ) (α : Fin r → ℝ) (x : Fin N → ℝ)
    (hQ : Qᵀ * Q = 1) :
    let Pperp : Matrix (Fin N) (Fin N) ℝ := 1 - Q * Qᵀ
    Pperp *ᵥ (Q *ᵥ α) = 0 ∧ (Q *ᵥ α) ⬝ᵥ (Pperp *ᵥ x) = 0 := by
  intro Pperp
  have hPQ : Pperp * Q = 0 := by
    dsimp [Pperp]
    calc
      ((1 : Matrix (Fin N) (Fin N) ℝ) - Q * Qᵀ) * Q
          = (1 : Matrix (Fin N) (Fin N) ℝ) * Q - (Q * Qᵀ) * Q := by rw [Matrix.sub_mul]
      _ = Q - Q * (Qᵀ * Q) := by simp [Matrix.mul_assoc]
      _ = Q - Q * (1 : Matrix (Fin r) (Fin r) ℝ) := by rw [hQ]
      _ = 0 := by simp
  constructor
  · rw [Matrix.mulVec_mulVec, hPQ, Matrix.zero_mulVec]
  · rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, ← Matrix.mulVec_transpose]
    have hPT : Pperpᵀ = Pperp := by
      dsimp [Pperp]
      simp [Matrix.transpose_sub, Matrix.transpose_mul]
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, hPT, hPQ, Matrix.zero_mulVec, zero_dotProduct]

/-! ## Section 3: Joint Point + Operator-Transport Living `CliffordCLR` Laws -/

/-- Any convex combination `w₀ c₀ + w₁ c₁ + w₂ c₂` of bounded point and operator-transport
alignments (`|c_k| ≤ 1`) remains bounded in `[-1, 1]`. -/
theorem convex_joint_alignment_bounds
    (w0 w1 w2 c0 c1 c2 : ℝ)
    (hw0 : 0 ≤ w0) (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2) (hsum : w0 + w1 + w2 = 1)
    (hc0 : |c0| ≤ 1) (hc1 : |c1| ≤ 1) (hc2 : |c2| ≤ 1) :
    |w0 * c0 + w1 * c1 + w2 * c2| ≤ 1 := by
  rcases abs_le.mp hc0 with ⟨hc0l, hc0u⟩
  rcases abs_le.mp hc1 with ⟨hc1l, hc1u⟩
  rcases abs_le.mp hc2 with ⟨hc2l, hc2u⟩
  rw [abs_le]
  constructor <;> nlinarith

/-- Operator-amplified rival cauterization under Foundation's `CliffordCLR` (`clrDrift`):
  (1) Even when a rival link's point cosine clears the bare `4 / r` survival bar (`4 / r < c_pt`),
      combining point alignment with inconsistent operator transport (`c_joint < 4 / r`) drives
      strict starvation `clrDrift η r c_joint K < 0` for EVERY positive spring `K > 0`.
  (2) Conversely, any genuinely aligned link with `clrCostSlope r K < c_joint` strictly amplifies
      (`0 < clrDrift η r c_joint K`). -/
theorem operator_amplified_rival_cauterization
    (η r w c_pt c_op K : ℝ)
    (hη : 0 < η) (hr : 0 < r) (hK : 0 < K) :
    let c_joint := (1 - w) * c_pt + w * c_op
    (c_joint < 4 / r → clrDrift η r c_joint K < 0) ∧
    (clrCostSlope r K < c_joint → 0 < clrDrift η r c_joint K) := by
  intro c_joint
  have hR0_pos : 0 < Foundation.Bessel.R0 K :=
    Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
  have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
  constructor
  · intro hlt
    have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
    have hslope : 4 / r < clrCostSlope r K := by
      unfold clrCostSlope
      rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
      nlinarith
    rw [clrDrift_eq_mobility_form η r c_joint K hK hr.ne']
    nlinarith
  · intro hgt
    rw [clrDrift_eq_mobility_form η r c_joint K hK hr.ne']
    nlinarith

/-- Exact two-path `O(D)` equivariance of joint point + operator-transport living `CliffordCLR`
under arbitrary orthogonal basis rotations/reflections `U_A, U_B ∈ O(D)` (`det = ±1`):
  (1) Every transported link cosine `(R'ᵀ *ᵥ z_A') ⬝ᵥ z_B'` equals `(Rᵀ *ᵥ z_A) ⬝ᵥ z_B`.
  (2) Under `G' = U_Aᵀ G U_B`, the right-trivialized skew-gradient `ξ(R, G) = ½(Rᵀ G - Gᵀ R)`
      conjugates identically as `ξ(R', G') = U_Bᵀ ξ(R, G) U_B`.
  (3) The rotational dissipation rate `tr(ξᵀ ξ)` is identically invariant. -/
theorem joint_transport_O_D_two_path_equivariance
    {D : ℕ} (U_A U_B R G : Matrix (Fin D) (Fin D) ℝ) (z_A z_B : Fin D → ℝ)
    (hUA2 : U_A * U_Aᵀ = 1)
    (hUB2 : U_B * U_Bᵀ = 1) :
    let R' := U_Aᵀ * R * U_B
    let G' := U_Aᵀ * G * U_B
    let zA' := U_Aᵀ *ᵥ z_A
    let zB' := U_Bᵀ *ᵥ z_B
    let xi := (1 / 2 : ℝ) • (Rᵀ * G - Gᵀ * R)
    let xi' := (1 / 2 : ℝ) • (R'ᵀ * G' - G'ᵀ * R')
    ((R'ᵀ *ᵥ zA') ⬝ᵥ zB' = (Rᵀ *ᵥ z_A) ⬝ᵥ z_B) ∧
    (xi' = U_Bᵀ * xi * U_B) ∧
    (Matrix.trace (xi'ᵀ * xi') = Matrix.trace (xiᵀ * xi)) := by
  intro R' G' zA' zB' xi xi'
  have hcos : (R'ᵀ *ᵥ zA') ⬝ᵥ zB' = (Rᵀ *ᵥ z_A) ⬝ᵥ z_B := by
    have hR'T : R'ᵀ = U_Bᵀ * Rᵀ * U_A := by
      dsimp [R']
      simp [Matrix.transpose_mul, Matrix.mul_assoc]
    have hvec : R'ᵀ *ᵥ zA' = U_Bᵀ *ᵥ (Rᵀ *ᵥ z_A) := by
      dsimp [zA']
      rw [hR'T, Matrix.mulVec_mulVec]
      have hmat : U_Bᵀ * Rᵀ * U_A * U_Aᵀ = U_Bᵀ * Rᵀ := by
        calc
          U_Bᵀ * Rᵀ * U_A * U_Aᵀ = U_Bᵀ * Rᵀ * (U_A * U_Aᵀ) := by simp [Matrix.mul_assoc]
          _ = U_Bᵀ * Rᵀ * 1 := by rw [hUA2]
          _ = U_Bᵀ * Rᵀ := by simp
      rw [hmat, ← Matrix.mulVec_mulVec]
    rw [hvec]
    dsimp [zB']
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, ← Matrix.mulVec_transpose,
        Matrix.transpose_transpose, hUB2, Matrix.transpose_one, Matrix.one_mulVec]
  have hxi : xi' = U_Bᵀ * xi * U_B := by
    have h1 : R'ᵀ * G' = U_Bᵀ * (Rᵀ * G) * U_B := by
      dsimp [R', G']
      calc
        (U_Aᵀ * R * U_B)ᵀ * (U_Aᵀ * G * U_B)
            = (U_Bᵀ * Rᵀ * U_A) * (U_Aᵀ * G * U_B) := by
                simp [Matrix.transpose_mul, Matrix.mul_assoc]
        _ = U_Bᵀ * Rᵀ * (U_A * U_Aᵀ) * G * U_B := by simp [Matrix.mul_assoc]
        _ = U_Bᵀ * Rᵀ * 1 * G * U_B := by rw [hUA2]
        _ = U_Bᵀ * (Rᵀ * G) * U_B := by simp [Matrix.mul_assoc]
    have h2 : G'ᵀ * R' = U_Bᵀ * (Gᵀ * R) * U_B := by
      dsimp [R', G']
      calc
        (U_Aᵀ * G * U_B)ᵀ * (U_Aᵀ * R * U_B)
            = (U_Bᵀ * Gᵀ * U_A) * (U_Aᵀ * R * U_B) := by
                simp [Matrix.transpose_mul, Matrix.mul_assoc]
        _ = U_Bᵀ * Gᵀ * (U_A * U_Aᵀ) * R * U_B := by simp [Matrix.mul_assoc]
        _ = U_Bᵀ * Gᵀ * 1 * R * U_B := by rw [hUA2]
        _ = U_Bᵀ * (Gᵀ * R) * U_B := by simp [Matrix.mul_assoc]
    dsimp [xi', xi]
    rw [h1, h2]
    simp [Matrix.mul_sub, Matrix.sub_mul]
  refine ⟨hcos, hxi, ?_⟩
  rw [hxi]
  exact orthogonal_conjugation_preserves_frobenius_sq U_B xi hUB2

/-- Exact `O(D)` invariance and gradient equivariance of the label-free operator-conjugation
potential `F_conj(R) = tr(Rᵀ Aᵀ R B)` under arbitrary orthogonal basis changes `U_A, U_B ∈ O(D)`
(`A' = U_Aᵀ A U_A`, `B' = U_Bᵀ B U_B`, `R' = U_Aᵀ R U_B`):
  (1) `tr(R'ᵀ A'ᵀ R' B') = tr(Rᵀ Aᵀ R B)`,
  (2) `A' R' B'ᵀ + A'ᵀ R' B' = U_Aᵀ (A R Bᵀ + Aᵀ R B) U_B`. -/
theorem operator_conjugation_potential_O_D_equivariance
    {D : ℕ} (U_A U_B R A B : Matrix (Fin D) (Fin D) ℝ)
    (hUA2 : U_A * U_Aᵀ = 1) (hUB2 : U_B * U_Bᵀ = 1) :
    let R' := U_Aᵀ * R * U_B
    let A' := U_Aᵀ * A * U_A
    let B' := U_Bᵀ * B * U_B
    Matrix.trace (R'ᵀ * A'ᵀ * R' * B') = Matrix.trace (Rᵀ * Aᵀ * R * B) ∧
    (A' * R' * B'ᵀ + A'ᵀ * R' * B' = U_Aᵀ * (A * R * Bᵀ + Aᵀ * R * B) * U_B) := by
  intro R' A' B'
  have hterm1 : A' * R' * B'ᵀ = U_Aᵀ * (A * R * Bᵀ) * U_B := by
    dsimp [R', A', B']
    calc
      (U_Aᵀ * A * U_A) * (U_Aᵀ * R * U_B) * (U_Bᵀ * B * U_B)ᵀ
          = (U_Aᵀ * A * U_A) * (U_Aᵀ * R * U_B) * (U_Bᵀ * Bᵀ * U_B) := by
              simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = U_Aᵀ * A * (U_A * U_Aᵀ) * R * (U_B * U_Bᵀ) * Bᵀ * U_B := by
              simp [Matrix.mul_assoc]
      _ = U_Aᵀ * A * 1 * R * 1 * Bᵀ * U_B := by rw [hUA2, hUB2]
      _ = U_Aᵀ * (A * R * Bᵀ) * U_B := by simp [Matrix.mul_assoc]
  have hterm2 : A'ᵀ * R' * B' = U_Aᵀ * (Aᵀ * R * B) * U_B := by
    dsimp [R', A', B']
    calc
      (U_Aᵀ * A * U_A)ᵀ * (U_Aᵀ * R * U_B) * (U_Bᵀ * B * U_B)
          = (U_Aᵀ * Aᵀ * U_A) * (U_Aᵀ * R * U_B) * (U_Bᵀ * B * U_B) := by
              simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = U_Aᵀ * Aᵀ * (U_A * U_Aᵀ) * R * (U_B * U_Bᵀ) * B * U_B := by
              simp [Matrix.mul_assoc]
      _ = U_Aᵀ * Aᵀ * 1 * R * 1 * B * U_B := by rw [hUA2, hUB2]
      _ = U_Aᵀ * (Aᵀ * R * B) * U_B := by simp [Matrix.mul_assoc]
  constructor
  · have hcore : R'ᵀ * A'ᵀ * R' * B' = U_Bᵀ * (Rᵀ * Aᵀ * R * B) * U_B := by
      dsimp [R', A', B']
      calc
        (U_Aᵀ * R * U_B)ᵀ * (U_Aᵀ * A * U_A)ᵀ * (U_Aᵀ * R * U_B) * (U_Bᵀ * B * U_B)
            = (U_Bᵀ * Rᵀ * U_A) * (U_Aᵀ * Aᵀ * U_A) * (U_Aᵀ * R * U_B) * (U_Bᵀ * B * U_B) := by
                simp [Matrix.transpose_mul, Matrix.mul_assoc]
        _ = U_Bᵀ * Rᵀ * (U_A * U_Aᵀ) * Aᵀ * (U_A * U_Aᵀ) * R * (U_B * U_Bᵀ) * B * U_B := by
                simp [Matrix.mul_assoc]
        _ = U_Bᵀ * Rᵀ * 1 * Aᵀ * 1 * R * 1 * B * U_B := by rw [hUA2, hUB2]
        _ = U_Bᵀ * (Rᵀ * Aᵀ * R * B) * U_B := by simp [Matrix.mul_assoc]
    rw [hcore]
    calc
      Matrix.trace (U_Bᵀ * (Rᵀ * Aᵀ * R * B) * U_B)
          = Matrix.trace (U_B * (U_Bᵀ * (Rᵀ * Aᵀ * R * B))) := by rw [Matrix.trace_mul_comm]
      _ = Matrix.trace ((U_B * U_Bᵀ) * (Rᵀ * Aᵀ * R * B)) := by simp [Matrix.mul_assoc]
      _ = Matrix.trace (1 * (Rᵀ * Aᵀ * R * B)) := by rw [hUB2]
      _ = Matrix.trace (Rᵀ * Aᵀ * R * B) := by simp
  · rw [hterm1, hterm2]
    simp [Matrix.mul_add, Matrix.add_mul]

/-- Conditional continuous-time autonomous Lyapunov ascent on `[0, T]` for the zero-clamp living
joint `SO(D) × ℝ_{>0}^M` flow, paired with strict positive instantaneous CLR dissipation
whenever at least one link is out of fixed-point balance (`c_i ≠ clrCostSlope r K_i`),
strictly separating living `dK/dt ≠ 0` from matched-`K_init` frozen `dK/dt = 0`. -/
theorem living_joint_clr_ascent_and_strict_plasticity {M : ℕ}
    (T η r : ℝ) (hη : 0 < η) (hr : 0 < r)
    (F rotDiss : ℝ → ℝ)
    (c K : Fin M → ℝ → ℝ)
    (hF_cont : ContinuousOn F (Set.Icc 0 T))
    (hrot_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ rotDiss t)
    (hK_pos : ∀ i (t : ℝ), t ∈ Set.Icc 0 T → 0 < K i t)
    (hF_deriv : ∀ t ∈ Set.Ioo 0 T,
      HasDerivAt F (rotDiss t + ∑ i : Fin M, (c i t - clrCostSlope r (K i t)) * clrDrift η r (c i t) (K i t)) t) :
    MonotoneOn F (Set.Icc 0 T) ∧
    (∀ t ∈ Set.Icc 0 T, (∃ i : Fin M, c i t ≠ clrCostSlope r (K i t)) →
      0 < ∑ i : Fin M, (c i t - clrCostSlope r (K i t)) * clrDrift η r (c i t) (K i t)) := by
  have hdiss_nn : ∀ i t, t ∈ Set.Icc 0 T →
      0 ≤ (c i t - clrCostSlope r (K i t)) * clrDrift η r (c i t) (K i t) := by
    intro i t ht
    rw [clrDrift_eq_mobility_form η r (c i t) (K i t) (hK_pos i t ht) hr.ne']
    have h1 : (c i t - clrCostSlope r (K i t)) *
        (-clrMobility η (K i t) * (clrCostSlope r (K i t) - c i t)) =
        clrMobility η (K i t) * (c i t - clrCostSlope r (K i t)) ^ 2 := by ring
    rw [h1]
    have hmob : 0 ≤ clrMobility η (K i t) := clrMobility_nonneg η (K i t) (le_of_lt hη) (hK_pos i t ht)
    positivity
  constructor
  · apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hF_cont
    · intro t ht
      rw [interior_Icc] at ht
      exact (hF_deriv t ht).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      rw [(hF_deriv t ht).deriv]
      have ht_icc : t ∈ Set.Icc 0 T := Set.Ioo_subset_Icc_self ht
      exact add_nonneg (hrot_nn t ht_icc)
        (Finset.sum_nonneg (fun i _ => hdiss_nn i t ht_icc))
  · intro t ht ⟨i0, hne⟩
    have hterm_pos : 0 < (c i0 t - clrCostSlope r (K i0 t)) * clrDrift η r (c i0 t) (K i0 t) := by
      rw [clrDrift_eq_mobility_form η r (c i0 t) (K i0 t) (hK_pos i0 t ht) hr.ne']
      have h1 : (c i0 t - clrCostSlope r (K i0 t)) *
          (-clrMobility η (K i0 t) * (clrCostSlope r (K i0 t) - c i0 t)) =
          clrMobility η (K i0 t) * (c i0 t - clrCostSlope r (K i0 t)) ^ 2 := by ring
      rw [h1]
      have hR0_pos : 0 < Foundation.Bessel.R0 (K i0 t) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos (K i0 t) (hK_pos i0 t ht)
      have hmob : 0 < clrMobility η (K i0 t) := mul_pos hη hR0_pos
      have hsq : 0 < (c i0 t - clrCostSlope r (K i0 t)) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
      exact mul_pos hmob hsq
    exact Finset.sum_pos' (fun i _ => hdiss_nn i t ht) ⟨i0, Finset.mem_univ i0, hterm_pos⟩

/-- Exact permutation-test Holm headroom bounds for `R-J3` (`B = 2000` permutations,
floor `p_min = 1 / 2001`):
  - `15`-pair Holm-Bonferroni (`6` models) clears `α = 0.01` (`15 / 2001 < 1 / 100`),
  - `6`-model Holm-Bonferroni clears `α = 0.005` (`6 / 2001 < 5 / 1000`). -/
theorem exact_permutation_holm_headroom_rj3 :
    (15 * 100 < 2001) ∧ (6 * 1000 < 5 * 2001) := by
  decide

end

end Platonic.OperatorBridge
