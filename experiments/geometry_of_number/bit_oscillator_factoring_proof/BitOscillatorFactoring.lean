import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

/-!
# Lean 4 Formal Spine — Experiment `R-J25` (`BitOscillatorFactoring.lean`)

Frontier #2 of the Compact Polynomial-in-`log M` Classical Factoring Program, written directly onto
our main trunk (`research/faithful-gauge-coherence-capital`) and anchored to `Foundation`
(`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`):
- `R-J16` / `R-J17`: left `O(M)` modular rings;
- `R-J24` (`PrimeLatticeFactoring.lean`): escaped `O(M)` size in compact dimension `k ~ O(log M)`,
  confirmed `Foundation.CLR` ridge-softening and `R-J23` reset gains, and verified Lean Thm 3's
  Schnorr–Ducas precision-smoothness cliff (`0%` yield at 44 bits);
- `R-J25` (this module): eliminates the prime-base smoothness bottleneck entirely via a compact
  `O(log M)` carry-coupled binary multiplication oscillator network (`4n - 5` continuous oscillators
  encoding exact `p * q = M` column by column) under living `Foundation.CLR` + `R-J23` uniform reset.

Proves 6 kernel-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only):

1. **`carry_column_telescoping_and_factor_equivalence`:**
   (a) Exact telescoping identity: `∑_{t < 2n} 2^t (S_t(x, y) + c_t - m_t - 2 c_{t+1}) = P(x) * P(y) - M`
       whenever `c_0 = 0` and `c_{2n} = 0`;
   (b) Zero-residual exact factorization: if `2 ≤ n`, `x_i, y_j ∈ {0, 1}`, boundary bits
       `x_0 = y_0 = x_{n-1} = y_{n-1} = 1`, `c_0 = c_{2n} = 0`, and `Δ_t = 0` for all `t < 2n`, then
       `p * q = M`, `1 < p < M`, and `1 < q < M`;
   (c) Non-tautological compact `O(log M)` oscillator count: for every `n ≥ 4` and `2^(2n - 2) ≤ M`,
       `4 * n - 5 < M`.
2. **`factorization_implies_bounded_exact_carries`:**
   Exact converse: for any `n ≥ 1` and bit vectors `x, y : Fin n → ℕ` (`x_i, y_j ≤ 1`) with product
   `M = P(x) * P(y)`, the recursive binary carries `c_0 = 0`, `c_{t+1} = (S_t(x, y) + c_t) / 2`
   satisfy exact boundedness `c_t ≤ n` for all `t`, exact boundary closure `c_{2n} = 0`, and exact
   zero column residual `S_t(x, y) + c_t = m_t + 2 c_{t+1}` for all `t < 2n`.
3. **`swap_symmetry_and_single_bit_flip_barrier`:**
   (a) Exact `ℤ₂` factor-swap degeneracy: `S_t(y, x) = S_t(x, y)` and `Δ_t(y, x, c) = Δ_t(x, y, c)`
       for all `t` (creating exact degenerate ground states `(p, q)` and `(q, p)` and bit-column
       domain-wall glassiness);
   (b) Exact single-bit flip frustration barrier: flipping any single bit `x_k ↦ 1 - x_k` at a zero-
       residual solution with `y_0 = 1` perturbs column `k` by `|Δ_k| = 1`, strictly dropping its
       Lorentzian alignment from `1` to `(σ² - 1) / (σ² + 1) < 1`.
4. **`bit_oscillator_clr_free_capital_ascent_and_wells`:**
   (a) Smooth `U(1)` phase-to-bit map `bitOfPhase θ = (1 - cos θ) / 2 ∈ [0, 1]` (`0 ↦ 0`, `π ↦ 1`,
       `π/2 ↦ 1/2`) paired with harmonic locking alignment `bitAlign θ = cos(2θ) ∈ [-1, 1]`
       having peaks at `0, π` (`deriv = 0`, curvature `-4 < 0`) and half-bit ridge height `2` at `π/2`;
   (b) Continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]` with
       `K > 0`) for the full coupled `(θ^p, θ^q, c, K_bit, K_carry, K_col)` living `Foundation.CLR`
       multiplication network.
5. **`ridge_softening_clause_starvation_and_reset_escape`:**
   (a) Autonomous quantization-ridge softening: at any half-bit ridge (`cos(2θ) ≤ 0`) or half-integer
       carry ridge (`cos(2π c) ≤ 0`), `Foundation.CLR` strictly melts `K` (`drift ≤ -(2 η_K / r) K < 0`);
   (b) **Honest Clause-Starvation Obstruction vs. `R-J23` Zero-Knob Reset:** whenever a column is
       violated beyond width `σ` (`|Δ_t| ≥ σ`), `colAlign σ Δ_t ≤ 0`, so autonomous unreset `CLR`
       decays `K_col` at rate `≤ -(2 η_K / r) K_col < 0` and traps it under the dead-bond Gronwall
       bound `K(t) ≤ ε exp(η_K(1/2 - 2/r) t)` — whereas `R-J23` uniform reset `K ← K*` restores exact
       equilibrium stiffness (`clrDrift η_K r 1 K* = 0`).
6. **`foundation_and_rj24_lineage_anchor_rj25`:**
   Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) + `R-J24` compact-dimension anchor.

## Honest Epistemic Scope
- These theorems prove the exact algebraic, variational, symmetry, and clause-starvation structure of
  compact `O(log M)` carry-coupled bit-oscillator multiplication under living `Foundation.CLR`.
- ZERO claim is made of polynomial-time classical factorization or breaking cryptographic RSA;
  whether living `CLR` + resets flatten or hit an exponential glassy wall across bit lengths is an
  honest, falsifiable empirical question tested in `R-J25`.
-/

namespace Platonic.BitOscillatorFactoring

open scoped BigOperators
open Foundation.Bessel
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

noncomputable section

/-! ## Definitions: Column Convolution, Carry Residuals, Phase-Bit Map & Living Capital -/

/-- Exact integer convolution column sum `S_t(x, y) = ∑_{i + j = t} x_i y_j`. -/
def colSumInt {n : ℕ} (x y : Fin n → ℤ) (t : ℕ) : ℤ :=
  ∑ i : Fin n, ∑ j : Fin n, if i.val + j.val = t then x i * y j else 0

/-- Natural-number convolution column sum for carry existence proofs. -/
def colSumNat {n : ℕ} (x y : Fin n → ℕ) (t : ℕ) : ℕ :=
  ∑ i : Fin n, ∑ j : Fin n, if i.val + j.val = t then x i * y j else 0

/-- Real-valued convolution column sum `S_t(u, v) = ∑_{i + j = t} u_i v_j`. -/
def colSumReal {n : ℕ} (u v : Fin n → ℝ) (t : ℕ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, if i.val + j.val = t then u i * v j else 0

/-- Integer binary value `P(x) = ∑_{i < n} x_i * 2^i`. -/
def binValInt {n : ℕ} (x : Fin n → ℤ) : ℤ :=
  ∑ i : Fin n, x i * (2 : ℤ) ^ i.val

/-- Natural binary value `P(x) = ∑_{i < n} x_i * 2^i`. -/
def binValNat {n : ℕ} (x : Fin n → ℕ) : ℕ :=
  ∑ i : Fin n, x i * 2 ^ i.val

/-- Integer column-`t` carry-conservation residual `Δ_t = S_t(x, y) + c_t - m_t - 2 c_{t+1}`. -/
def colResidualInt {n : ℕ} (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ)
    (m : Fin (2 * n) → ℤ) (t : Fin (2 * n)) : ℤ :=
  colSumInt x y t.val + c ⟨t.val, by omega⟩ - m t - 2 * c ⟨t.val + 1, by omega⟩

/-- Smooth `U(1)` phase-to-bit map `b(θ) = (1 - cos θ) / 2 ∈ [0, 1]`. -/
def bitOfPhase (θ : ℝ) : ℝ := (1 - Real.cos θ) / 2

/-- Harmonic binary-bit locking alignment `c_bit(θ) = cos(2θ) ∈ [-1, 1]` (peaks at `0, π`; ridge at `π/2`). -/
def bitAlign (θ : ℝ) : ℝ := Real.cos (2 * θ)

/-- Harmonic integer carry locking alignment `c_carry(c) = cos(2π c) ∈ [-1, 1]`. -/
def carryAlign (c : ℝ) : ℝ := Real.cos (2 * Real.pi * c)

/-- Smooth bounded Lorentzian column-residual alignment `c_col(σ, Δ) = (σ² - Δ²) / (σ² + Δ²)`. -/
def colAlign (σ Δ : ℝ) : ℝ := (σ ^ 2 - Δ ^ 2) / (σ ^ 2 + Δ ^ 2)

/-- Boundary-extended carry accessor: `c_ext 0 = 0`, `c_ext (2n) = 0`, interior `c (t - 1)` for `1 ≤ t < 2n`. -/
def extCarry {n : ℕ} (c : Fin (2 * n - 1) → ℝ) (idx : ℕ) : ℝ :=
  if h : 1 ≤ idx ∧ idx ≤ 2 * n - 1 then c ⟨idx - 1, by omega⟩ else 0

/-- Continuous real column-`t` residual for phase-encoded factors `(θp, θq)` and interior carries `c`. -/
def colResidualReal {n : ℕ} (m : Fin (2 * n) → ℝ) (θp θq : Fin n → ℝ)
    (c : Fin (2 * n - 1) → ℝ) (t : Fin (2 * n)) : ℝ :=
  colSumReal (fun i => bitOfPhase (θp i)) (fun j => bitOfPhase (θq j)) t.val
  + extCarry c t.val - m t - 2 * extCarry c (t.val + 1)

/-- Living Carry-Coupled Bit-Oscillator Free Coherence Capital (`n` p-bit channels + `n` q-bit channels +
`2n - 1` carry channels + `2n` Lorentzian column-conservation channels). -/
def bitFactorCapital {n : ℕ} (m : Fin (2 * n) → ℝ) (r σ : ℝ)
    (θp θq : Fin n → ℝ) (c : Fin (2 * n - 1) → ℝ)
    (Kp Kq : Fin n → ℝ) (Kc : Fin (2 * n - 1) → ℝ) (Kcol : Fin (2 * n) → ℝ) : ℝ :=
  (∑ i : Fin n, (Kp i * bitAlign (θp i) - clrCost r (Kp i)))
  + (∑ j : Fin n, (Kq j * bitAlign (θq j) - clrCost r (Kq j)))
  + (∑ u : Fin (2 * n - 1), (Kc u * carryAlign (c u) - clrCost r (Kc u)))
  + (∑ t : Fin (2 * n), (Kcol t * colAlign σ (colResidualReal m θp θq c t) - clrCost r (Kcol t)))

/-- Analytic partial gradient `∂F / ∂θp_i` of `bitFactorCapital`. -/
def bitFactorGradP {n : ℕ} (m : Fin (2 * n) → ℝ) (σ : ℝ)
    (θp θq : Fin n → ℝ) (c : Fin (2 * n - 1) → ℝ)
    (Kp : Fin n → ℝ) (Kcol : Fin (2 * n) → ℝ) (i : Fin n) : ℝ :=
  (-2 * Kp i * Real.sin (2 * θp i))
  + ∑ t : Fin (2 * n),
      let Δ := colResidualReal m θp θq c t;
      Kcol t * (-(4 * σ ^ 2 * Δ / (σ ^ 2 + Δ ^ 2) ^ 2)) *
        (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp i) / 2) * bitOfPhase (θq j) else 0)

/-- Analytic partial gradient `∂F / ∂θq_j` of `bitFactorCapital`. -/
def bitFactorGradQ {n : ℕ} (m : Fin (2 * n) → ℝ) (σ : ℝ)
    (θp θq : Fin n → ℝ) (c : Fin (2 * n - 1) → ℝ)
    (Kq : Fin n → ℝ) (Kcol : Fin (2 * n) → ℝ) (j : Fin n) : ℝ :=
  (-2 * Kq j * Real.sin (2 * θq j))
  + ∑ t : Fin (2 * n),
      let Δ := colResidualReal m θp θq c t;
      Kcol t * (-(4 * σ ^ 2 * Δ / (σ ^ 2 + Δ ^ 2) ^ 2)) *
        (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp i) * (Real.sin (θq j) / 2) else 0)

/-- Analytic partial gradient `∂F / ∂c_u` of `bitFactorCapital` (carry `u` corresponds to column index `u + 1`). -/
def bitFactorGradC {n : ℕ} (m : Fin (2 * n) → ℝ) (σ : ℝ)
    (θp θq : Fin n → ℝ) (c : Fin (2 * n - 1) → ℝ)
    (Kc : Fin (2 * n - 1) → ℝ) (Kcol : Fin (2 * n) → ℝ) (u : Fin (2 * n - 1)) : ℝ :=
  (-(2 * Real.pi) * Kc u * Real.sin (2 * Real.pi * c u))
  + ∑ t : Fin (2 * n),
      let Δ := colResidualReal m θp θq c t;
      Kcol t * (-(4 * σ ^ 2 * Δ / (σ ^ 2 + Δ ^ 2) ^ 2)) *
        ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))

/-! ## Theorem 1: Exact Carry-Column Telescoping, Factor Equivalence & Compact `O(log M)` Size -/

private lemma colSumInt_weighted_sum {n : ℕ} (x y : Fin n → ℤ) :
    ∑ t : Fin (2 * n), (2 : ℤ) ^ t.val * colSumInt x y t.val = binValInt x * binValInt y := by
  unfold colSumInt binValInt
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hij : i.val + j.val < 2 * n := by omega
  have hsingle :
      (∑ t : Fin (2 * n), (2 : ℤ) ^ t.val * (if i.val + j.val = t.val then x i * y j else 0)) =
        (2 : ℤ) ^ (i.val + j.val) * (x i * y j) := by
    rw [Finset.sum_eq_single ⟨i.val + j.val, hij⟩]
    · simp
    · intro t _ hne
      have hnv : i.val + j.val ≠ t.val := by
        intro h
        exact hne (Fin.ext h.symm)
      simp [hnv]
    · intro habs; exact False.elim (habs (Finset.mem_univ _))
  rw [hsingle, pow_add]
  ring

private lemma carry_telescope_int {k : ℕ} (c : Fin (k + 1) → ℤ) :
    ∑ t : Fin k, (2 : ℤ) ^ t.val * (c ⟨t.val, by omega⟩ - 2 * c ⟨t.val + 1, by omega⟩) =
      c ⟨0, by omega⟩ - (2 : ℤ) ^ k * c ⟨k, by omega⟩ := by
  induction k with
  | zero => simp
  | succ m ih =>
    rw [Fin.sum_univ_castSucc]
    have hstep :
        (∑ t : Fin m, (2 : ℤ) ^ t.val *
            (c ⟨t.val, by omega⟩ - 2 * c ⟨t.val + 1, by omega⟩)) =
          c ⟨0, by omega⟩ - (2 : ℤ) ^ m * c ⟨m, by omega⟩ := by
      let c' : Fin (m + 1) → ℤ := fun i => c ⟨i.val, by omega⟩
      exact ih c'
    dsimp only [Fin.val_castSucc, Fin.val_last]
    rw [hstep, pow_succ]
    ring

private lemma four_mul_sub_five_lt_pow {n : ℕ} (hn : 4 ≤ n) : 4 * n - 5 < 2 ^ (2 * n - 2) := by
  induction n with
  | zero => omega
  | succ m ih =>
    by_cases hm : 4 ≤ m
    · have h1 := ih hm
      have hpow : 2 ^ (2 * (m + 1) - 2) = 4 * 2 ^ (2 * m - 2) := by
        have heq : 2 * (m + 1) - 2 = (2 * m - 2) + 2 := by omega
        rw [heq, pow_add]
        ring
      have hpos : 64 ≤ 2 ^ (2 * m - 2) := by
        calc (64 : ℕ) = 2 ^ 6 := by norm_num
          _ ≤ 2 ^ (2 * m - 2) := Nat.pow_le_pow_right (by norm_num) (by omega)
      omega
    · have hm3 : m = 3 := by omega
      subst hm3
      norm_num

theorem carry_column_telescoping_and_factor_equivalence :
    (∀ {n : ℕ} (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ) (m : Fin (2 * n) → ℤ),
      c ⟨0, by omega⟩ = 0 →
      c ⟨2 * n, by omega⟩ = 0 →
      ∑ t : Fin (2 * n), (2 : ℤ) ^ t.val * colResidualInt x y c m t =
        binValInt x * binValInt y - binValInt m)
    ∧
    (∀ {n : ℕ} (hn : 2 ≤ n) (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ)
        (m : Fin (2 * n) → ℤ),
      (∀ i, x i = 0 ∨ x i = 1) →
      (∀ j, y j = 0 ∨ y j = 1) →
      x ⟨0, by omega⟩ = 1 →
      y ⟨0, by omega⟩ = 1 →
      x ⟨n - 1, by omega⟩ = 1 →
      y ⟨n - 1, by omega⟩ = 1 →
      c ⟨0, by omega⟩ = 0 →
      c ⟨2 * n, by omega⟩ = 0 →
      (∀ t : Fin (2 * n), colResidualInt x y c m t = 0) →
      let p := binValInt x
      let q := binValInt y
      let M := binValInt m
      p * q = M ∧ 1 < p ∧ p < M ∧ 1 < q ∧ q < M)
    ∧
    (∀ (n M : ℕ), 4 ≤ n → 2 ^ (2 * n - 2) ≤ M → 4 * n - 5 < M) := by
  have htele :
      ∀ {n : ℕ} (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ) (m : Fin (2 * n) → ℤ),
        c ⟨0, by omega⟩ = 0 →
        c ⟨2 * n, by omega⟩ = 0 →
        ∑ t : Fin (2 * n), (2 : ℤ) ^ t.val * colResidualInt x y c m t =
          binValInt x * binValInt y - binValInt m := by
    intro n x y c m hc0 hcN
    have hsplit :
        ∀ t : Fin (2 * n),
          (2 : ℤ) ^ t.val * colResidualInt x y c m t =
            (2 : ℤ) ^ t.val * colSumInt x y t.val
            + (2 : ℤ) ^ t.val * (c ⟨t.val, by omega⟩ - 2 * c ⟨t.val + 1, by omega⟩)
            - m t * (2 : ℤ) ^ t.val := by
      intro t
      unfold colResidualInt
      ring
    simp_rw [hsplit, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    rw [colSumInt_weighted_sum x y, carry_telescope_int c, hc0, hcN]
    unfold binValInt
    ring
  refine ⟨htele, ?_, ?_⟩
  · intro n hn x y c m hx01 hy01 hx0 hy0 hxtop hytop hc0 hcN hres
    dsimp only
    have hprod : binValInt x * binValInt y = binValInt m := by
      have h0 := htele x y c m hc0 hcN
      have hzero : (∑ t : Fin (2 * n), (2 : ℤ) ^ t.val * colResidualInt x y c m t) = 0 := by
        refine Finset.sum_eq_zero fun t _ => ?_
        rw [hres t, mul_zero]
      linarith
    have hge3 : ∀ (z : Fin n → ℤ),
        (∀ i, z i = 0 ∨ z i = 1) →
        z ⟨0, by omega⟩ = 1 →
        z ⟨n - 1, by omega⟩ = 1 →
        3 ≤ binValInt z := by
      intro z hz01 hz0 hztop
      unfold binValInt
      have hne : (⟨0, by omega⟩ : Fin n) ≠ ⟨n - 1, by omega⟩ := by
        intro h
        have hv := congrArg Fin.val h
        dsimp at hv
        omega
      have hnn : ∀ i : Fin n, 0 ≤ z i * (2 : ℤ) ^ i.val := by
        intro i
        rcases hz01 i with h0 | h1
        · simp [h0]
        · rw [h1, one_mul]; positivity
      have hsub : ({⟨0, by omega⟩, ⟨n - 1, by omega⟩} : Finset (Fin n)) ⊆ Finset.univ :=
        Finset.subset_univ _
      have hle := Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => hnn i)
      rw [Finset.sum_pair hne] at hle
      dsimp only at hle
      rw [hz0, hztop, pow_zero] at hle
      have hpow2 : (2 : ℤ) ≤ (2 : ℤ) ^ (n - 1) := by
        have : (2 : ℤ) ^ 1 ≤ (2 : ℤ) ^ (n - 1) :=
          pow_le_pow_right₀ (by norm_num) (by omega)
        simpa using this
      linarith
    have hp3 : 3 ≤ binValInt x := hge3 x hx01 hx0 hxtop
    have hq3 : 3 ≤ binValInt y := hge3 y hy01 hy0 hytop
    refine ⟨hprod, by omega, ?_, by omega, ?_⟩
    · nlinarith
    · nlinarith
  · intro n M hn hM
    exact lt_of_lt_of_le (four_mul_sub_five_lt_pow hn) hM

/-! ## Theorem 2: Exact Converse — Recursive Bounded Carries for Every Binary Factorization -/

/-- Exact recursive binary carry sequence `c_0 = 0`, `c_{t+1} = (S_t(x, y) + c_t) / 2`. -/
def recCarry {n : ℕ} (x y : Fin n → ℕ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => (colSumNat x y t + recCarry x y t) / 2

private lemma colSumNat_le_n {n : ℕ} (x y : Fin n → ℕ) (hx : ∀ i, x i ≤ 1) (hy : ∀ j, y j ≤ 1)
    (t : ℕ) : colSumNat x y t ≤ n := by
  unfold colSumNat
  have hrow : ∀ i : Fin n, (∑ j : Fin n, if i.val + j.val = t then x i * y j else 0) ≤ 1 := by
    intro i
    by_cases hrange : i.val ≤ t ∧ t - i.val < n
    · rw [Finset.sum_eq_single ⟨t - i.val, hrange.2⟩]
      · have heq : i.val + (t - i.val) = t := by omega
        simp only [heq, ↓reduceIte]
        have := Nat.mul_le_mul (hx i) (hy ⟨t - i.val, hrange.2⟩)
        simpa using this
      · intro j _ hne
        have hnv : i.val + j.val ≠ t := by
          intro h
          apply hne
          exact Fin.ext (by dsimp; omega)
        simp [hnv]
      · intro habs; exact False.elim (habs (Finset.mem_univ _))
    · have hzero : (∑ j : Fin n, if i.val + j.val = t then x i * y j else 0) = 0 := by
        refine Finset.sum_eq_zero fun j _ => ?_
        have hnv : i.val + j.val ≠ t := by omega
        simp [hnv]
      omega
  calc (∑ i : Fin n, ∑ j : Fin n, if i.val + j.val = t then x i * y j else 0)
      ≤ ∑ _i : Fin n, 1 := Finset.sum_le_sum fun i _ => hrow i
    _ = n := by simp

private lemma recCarry_le_n {n : ℕ} (x y : Fin n → ℕ) (hx : ∀ i, x i ≤ 1) (hy : ∀ j, y j ≤ 1) :
    ∀ t : ℕ, recCarry x y t ≤ n := by
  intro t
  induction t with
  | zero => simp [recCarry]
  | succ k ih =>
    unfold recCarry
    have hs := colSumNat_le_n x y hx hy k
    omega

private lemma colSumNat_weighted_prefix {n : ℕ} (x y : Fin n → ℕ) (k : ℕ) :
    (∑ t ∈ Finset.range k, 2 ^ t * colSumNat x y t) =
      (∑ t ∈ Finset.range k, 2 ^ t * ((colSumNat x y t + recCarry x y t) % 2))
      + 2 ^ k * recCarry x y k := by
  induction k with
  | zero => simp [recCarry]
  | succ m ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ih]
    have hdiv : colSumNat x y m + recCarry x y m =
        (colSumNat x y m + recCarry x y m) % 2 + 2 * recCarry x y (m + 1) := by
      have hrc : recCarry x y (m + 1) = (colSumNat x y m + recCarry x y m) / 2 := rfl
      rw [hrc]
      omega
    have hstep :
        2 ^ m * recCarry x y m + 2 ^ m * colSumNat x y m =
          2 ^ m * ((colSumNat x y m + recCarry x y m) % 2) + 2 ^ (m + 1) * recCarry x y (m + 1) := by
      rw [pow_succ]
      have hmul := congrArg (fun z => 2 ^ m * z) hdiv
      linarith
    linarith

private lemma colSumNat_weighted_total {n : ℕ} (x y : Fin n → ℕ) :
    ∑ t ∈ Finset.range (2 * n), 2 ^ t * colSumNat x y t = binValNat x * binValNat y := by
  unfold colSumNat binValNat
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hij : i.val + j.val < 2 * n := by omega
  have hsingle :
      (∑ t ∈ Finset.range (2 * n), 2 ^ t * (if i.val + j.val = t then x i * y j else 0)) =
        2 ^ (i.val + j.val) * (x i * y j) := by
    rw [Finset.sum_eq_single (i.val + j.val)]
    · simp
    · intro t _ hne
      simp [Ne.symm hne]
    · intro habs
      exact False.elim (habs (Finset.mem_range.mpr hij))
  rw [hsingle, pow_add]
  ring

private lemma binValNat_lt_two_pow {n : ℕ} (x : Fin n → ℕ) (hx : ∀ i, x i ≤ 1) :
    binValNat x < 2 ^ n := by
  unfold binValNat
  have hle : (∑ i : Fin n, x i * 2 ^ i.val) ≤ ∑ i : Fin n, 2 ^ i.val := by
    refine Finset.sum_le_sum fun i _ => ?_
    have := Nat.mul_le_mul_right (2 ^ i.val) (hx i)
    simpa using this
  have hgeom : (∑ i : Fin n, 2 ^ i.val) + 1 = 2 ^ n := by
    clear hle hx x
    induction n with
    | zero => simp
    | succ m ih =>
      rw [Fin.sum_univ_castSucc]
      dsimp only [Fin.val_castSucc, Fin.val_last]
      rw [pow_succ]
      omega
  omega

private lemma prefix_bits_lt_two_pow (b : ℕ → ℕ) (hb : ∀ t, b t < 2) (k : ℕ) :
    ∑ t ∈ Finset.range k, 2 ^ t * b t < 2 ^ k := by
  induction k with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, pow_succ]
    have hbm : b m ≤ 1 := by have := hb m; omega
    have hmul : 2 ^ m * b m ≤ 2 ^ m := by
      calc 2 ^ m * b m ≤ 2 ^ m * 1 := Nat.mul_le_mul_left _ hbm
        _ = 2 ^ m := mul_one _
    omega

theorem factorization_implies_bounded_exact_carries :
    ∀ {n : ℕ} (x y : Fin n → ℕ),
      (∀ i, x i ≤ 1) →
      (∀ j, y j ≤ 1) →
      let M := binValNat x * binValNat y
      (∀ t : ℕ, recCarry x y t ≤ n) ∧
      recCarry x y (2 * n) = 0 ∧
      (∀ t : ℕ, t < 2 * n →
        colSumNat x y t + recCarry x y t = (M / 2 ^ t) % 2 + 2 * recCarry x y (t + 1)) := by
  intro n x y hx hy
  dsimp only
  set M := binValNat x * binValNat y
  have hM_lt : M < 2 ^ (2 * n) := by
    have hpx := binValNat_lt_two_pow x hx
    have hpy := binValNat_lt_two_pow y hy
    calc M = binValNat x * binValNat y := rfl
      _ < 2 ^ n * 2 ^ n := Nat.mul_lt_mul'' hpx hpy
      _ = 2 ^ (2 * n) := by rw [← pow_add, two_mul]
  have htot : M = (∑ t ∈ Finset.range (2 * n), 2 ^ t * ((colSumNat x y t + recCarry x y t) % 2))
      + 2 ^ (2 * n) * recCarry x y (2 * n) := by
    rw [← colSumNat_weighted_prefix x y (2 * n), colSumNat_weighted_total x y]
  have hc2n : recCarry x y (2 * n) = 0 := by
    by_contra hne
    have hge1 : 1 ≤ recCarry x y (2 * n) := Nat.pos_of_ne_zero hne
    have hge : 2 ^ (2 * n) ≤ 2 ^ (2 * n) * recCarry x y (2 * n) := by
      calc 2 ^ (2 * n) = 2 ^ (2 * n) * 1 := (mul_one _).symm
        _ ≤ 2 ^ (2 * n) * recCarry x y (2 * n) := Nat.mul_le_mul_left _ hge1
    omega
  refine ⟨recCarry_le_n x y hx hy, hc2n, ?_⟩
  intro t ht
  -- Show (M / 2^t) % 2 = (colSumNat x y t + recCarry x y t) % 2 from the binary expansion of M
  set b : ℕ → ℕ := fun u => (colSumNat x y u + recCarry x y u) % 2
  have hb_lt : ∀ u, b u < 2 := fun u => Nat.mod_lt _ (by norm_num)
  have hM_bits : M = ∑ u ∈ Finset.range (2 * n), 2 ^ u * b u := by
    rw [htot, hc2n, mul_zero, add_zero]
  have hbit_eq : (M / 2 ^ t) % 2 = b t := by
    have hsplit :
        M = (∑ u ∈ Finset.range t, 2 ^ u * b u)
          + 2 ^ t * (b t + 2 * ∑ j ∈ Finset.range (2 * n - (t + 1)), 2 ^ j * b (t + 1 + j)) := by
      rw [hM_bits]
      have hlen : 2 * n = t + (2 * n - t) := by omega
      have hlen2 : 2 * n - t = 1 + (2 * n - (t + 1)) := by omega
      conv_lhs => rw [hlen, Finset.sum_range_add]
      rw [hlen2, Finset.sum_range_add, Finset.sum_range_one]
      have htail :
          (∑ j ∈ Finset.range (2 * n - (t + 1)), 2 ^ (t + (1 + j)) * b (t + (1 + j))) =
            2 ^ t * (2 * ∑ j ∈ Finset.range (2 * n - (t + 1)), 2 ^ j * b (t + 1 + j)) := by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        have heq : t + (1 + j) = t + 1 + j := by omega
        rw [heq, pow_add, pow_add, pow_one]
        ring
      rw [htail]
      simp only [add_zero]
      ring
    have hlo_lt : ∑ u ∈ Finset.range t, 2 ^ u * b u < 2 ^ t := prefix_bits_lt_two_pow b hb_lt t
    have hdiv_pos : 0 < 2 ^ t := Nat.pow_pos (by norm_num)
    have hM_div :
        M / 2 ^ t = b t + 2 * ∑ j ∈ Finset.range (2 * n - (t + 1)), 2 ^ j * b (t + 1 + j) := by
      rw [hsplit, Nat.add_mul_div_left _ _ hdiv_pos, Nat.div_eq_of_lt hlo_lt, zero_add]
    rw [hM_div, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (hb_lt t)]
  rw [hbit_eq]
  dsimp only [b, recCarry]
  omega

/-! ## Theorem 3: Exact `ℤ₂` Swap Degeneracy & Single-Bit Flip Frustration Barrier -/

theorem swap_symmetry_and_single_bit_flip_barrier :
    (∀ {n : ℕ} (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ) (m : Fin (2 * n) → ℤ)
        (t : Fin (2 * n)),
      colSumInt y x t.val = colSumInt x y t.val ∧
      colResidualInt y x c m t = colResidualInt x y c m t)
    ∧
    (∀ {n : ℕ} (hn : 1 ≤ n) (x y : Fin n → ℤ) (c : Fin (2 * n + 1) → ℤ)
        (m : Fin (2 * n) → ℤ) (k : Fin n) (σ : ℝ),
      0 < σ →
      (x k = 0 ∨ x k = 1) →
      y ⟨0, by omega⟩ = 1 →
      colResidualInt x y c m ⟨k.val, by omega⟩ = 0 →
      let x' : Fin n → ℤ := Function.update x k (1 - x k)
      let Δ' : ℤ := colResidualInt x' y c m ⟨k.val, by omega⟩
      |Δ'| = 1 ∧
      colAlign σ (Δ' : ℝ) = (σ ^ 2 - 1) / (σ ^ 2 + 1) ∧
      colAlign σ (Δ' : ℝ) < colAlign σ 0) := by
  constructor
  · intro n x y c m t
    have hsum : colSumInt y x t.val = colSumInt x y t.val := by
      unfold colSumInt
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have heq : (j.val + i.val = t.val) ↔ (i.val + j.val = t.val) := by omega
      by_cases h : i.val + j.val = t.val
      · simp [heq.mpr h, h, mul_comm]
      · simp [mt heq.mp h, h]
    refine ⟨hsum, ?_⟩
    unfold colResidualInt
    rw [hsum]
  · intro n hn x y c m k σ hσ hxk hy0 hres0
    dsimp only
    set x' : Fin n → ℤ := Function.update x k (1 - x k)
    have hsum_diff : colSumInt x' y k.val - colSumInt x y k.val = (1 - 2 * x k) * y ⟨0, by omega⟩ := by
      unfold colSumInt
      rw [← Finset.sum_sub_distrib]
      have hterm :
          ∀ i : Fin n,
            (∑ j : Fin n, if i.val + j.val = k.val then x' i * y j else 0) -
            (∑ j : Fin n, if i.val + j.val = k.val then x i * y j else 0) =
            if i = k then (1 - 2 * x k) * y ⟨0, by omega⟩ else 0 := by
        intro i
        by_cases hik : i = k
        · subst hik
          rw [← Finset.sum_sub_distrib]
          rw [Finset.sum_eq_single ⟨0, by omega⟩]
          · simp only [add_zero, ↓reduceIte, x', Function.update_self]
            ring
          · intro j _ hne
            have hjpos : j.val ≠ 0 := by
              intro h0
              exact hne (Fin.ext h0)
            simp [hjpos]
          · intro habs; exact False.elim (habs (Finset.mem_univ _))
        · simp only [hik, ↓reduceIte]
          have hfx : x' i = x i := Function.update_of_ne hik _ x
          simp only [hfx, sub_self]
      simp_rw [hterm]
      simp
    have hΔ' : colResidualInt x' y c m ⟨k.val, by omega⟩ = 1 - 2 * x k := by
      have h1 : colResidualInt x' y c m ⟨k.val, by omega⟩ -
          colResidualInt x y c m ⟨k.val, by omega⟩ =
          colSumInt x' y k.val - colSumInt x y k.val := by
        unfold colResidualInt
        ring
      rw [hsum_diff, hy0, mul_one, hres0, sub_zero] at h1
      exact h1
    have habs : |colResidualInt x' y c m ⟨k.val, by omega⟩| = 1 := by
      rw [hΔ']
      rcases hxk with h0 | h1
      · rw [h0]; norm_num
      · rw [h1]; norm_num
    have hsq : ((colResidualInt x' y c m ⟨k.val, by omega⟩ : ℝ)) ^ 2 = 1 := by
      rw [hΔ']
      rcases hxk with h0 | h1
      · rw [h0]; norm_num
      · rw [h1]; norm_num
    have hcal : colAlign σ (colResidualInt x' y c m ⟨k.val, by omega⟩ : ℝ) =
        (σ ^ 2 - 1) / (σ ^ 2 + 1) := by
      unfold colAlign
      rw [hsq]
    have hcal0 : colAlign σ 0 = 1 := by
      unfold colAlign
      have hden : σ ^ 2 ≠ 0 := by positivity
      field_simp [hden]
      ring
    refine ⟨habs, hcal, ?_⟩
    rw [hcal, hcal0]
    have hden : 0 < σ ^ 2 + 1 := by positivity
    rw [div_lt_one hden]
    linarith

/-! ## Theorem 4: Smooth `U(1)` Bit Wells & Autonomous Living Free Coherence Capital Ascent -/

private lemma hasDerivAt_bitOfPhase (θ : ℝ) :
    HasDerivAt bitOfPhase (Real.sin θ / 2) θ := by
  unfold bitOfPhase
  have h1 := (hasDerivAt_const θ (1 : ℝ)).fun_sub (Real.hasDerivAt_cos θ)
  have h2 := h1.div_const (2 : ℝ)
  convert h2 using 1
  ring

private lemma hasDerivAt_bitAlign (θ : ℝ) :
    HasDerivAt bitAlign (-2 * Real.sin (2 * θ)) θ := by
  unfold bitAlign
  have hlin : HasDerivAt (fun z : ℝ => 2 * z) 2 θ := by
    simpa using (hasDerivAt_id θ).const_mul (2 : ℝ)
  have hc := (Real.hasDerivAt_cos (2 * θ)).comp θ hlin
  convert hc using 1
  ring

private lemma hasDerivAt_colAlign (σ Δ : ℝ) (hσ : 0 < σ) :
    HasDerivAt (fun d => colAlign σ d) (-(4 * σ ^ 2 * Δ / (σ ^ 2 + Δ ^ 2) ^ 2)) Δ := by
  unfold colAlign
  have hden : σ ^ 2 + Δ ^ 2 ≠ 0 := ne_of_gt (by positivity)
  have hnum : HasDerivAt (fun d => σ ^ 2 - d ^ 2) (0 - 2 * Δ) Δ := by
    have h1 := hasDerivAt_const Δ (σ ^ 2)
    have h2 : HasDerivAt (fun d => d ^ 2) (2 * Δ ^ (2 - 1)) Δ := hasDerivAt_pow 2 Δ
    simpa [pow_one] using h1.fun_sub h2
  have hden_d : HasDerivAt (fun d => σ ^ 2 + d ^ 2) (0 + 2 * Δ) Δ := by
    have h1 := hasDerivAt_const Δ (σ ^ 2)
    have h2 : HasDerivAt (fun d => d ^ 2) (2 * Δ ^ (2 - 1)) Δ := hasDerivAt_pow 2 Δ
    simpa [pow_one] using h1.fun_add h2
  have hq := hnum.fun_div hden_d hden
  convert hq using 1
  field_simp [hden]
  ring

private lemma extCarry_eq_sum {n : ℕ} (c : Fin (2 * n - 1) → ℝ) (idx : ℕ) :
    extCarry c idx = ∑ u : Fin (2 * n - 1), if idx = u.val + 1 then c u else 0 := by
  unfold extCarry
  by_cases h : 1 ≤ idx ∧ idx ≤ 2 * n - 1
  · rw [dif_pos h]
    rw [Finset.sum_eq_single ⟨idx - 1, by omega⟩]
    · have heq : idx = (⟨idx - 1, by omega⟩ : Fin (2 * n - 1)).val + 1 := by dsimp; omega
      rw [if_pos heq]
    · intro u _ hne
      have hnv : idx ≠ u.val + 1 := by
        intro heq
        apply hne
        exact Fin.ext (by dsimp; omega)
      rw [if_neg hnv]
    · intro habs; exact False.elim (habs (Finset.mem_univ _))
  · rw [dif_neg h]
    symm
    refine Finset.sum_eq_zero fun u _ => ?_
    have hnv : idx ≠ u.val + 1 := by omega
    rw [if_neg hnv]

theorem bit_oscillator_clr_free_capital_ascent_and_wells :
    (∀ θ : ℝ, 0 ≤ bitOfPhase θ ∧ bitOfPhase θ ≤ 1 ∧
      bitOfPhase 0 = 0 ∧ bitOfPhase Real.pi = 1 ∧ bitOfPhase (Real.pi / 2) = 1 / 2 ∧
      -1 ≤ bitAlign θ ∧ bitAlign θ ≤ 1 ∧
      deriv bitAlign 0 = 0 ∧ deriv (deriv bitAlign) 0 = -4 ∧
      deriv bitAlign Real.pi = 0 ∧ deriv (deriv bitAlign) Real.pi = -4 ∧
      bitAlign 0 - bitAlign (Real.pi / 2) = 2)
    ∧
    (∀ {n : ℕ} (m : Fin (2 * n) → ℝ) (r σ η_x η_K T : ℝ)
        (_hr : 0 < r) (_hσ : 0 < σ) (_hηx : 0 < η_x) (_hηK : 0 < η_K) (_hT : 0 ≤ T)
        (θp θq Kp Kq : ℝ → Fin n → ℝ)
        (c Kc : ℝ → Fin (2 * n - 1) → ℝ)
        (Kcol : ℝ → Fin (2 * n) → ℝ),
      (∀ i, 0 < Kp 0 i) →
      (∀ j, 0 < Kq 0 j) →
      (∀ u, 0 < Kc 0 u) →
      (∀ t, 0 < Kcol 0 t) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ i,
        HasDerivAt (fun τ => θp τ i)
          (η_x * bitFactorGradP m σ (θp s) (θq s) (c s) (Kp s) (Kcol s) i) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ j,
        HasDerivAt (fun τ => θq τ j)
          (η_x * bitFactorGradQ m σ (θp s) (θq s) (c s) (Kq s) (Kcol s) j) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ u,
        HasDerivAt (fun τ => c τ u)
          (η_x * bitFactorGradC m σ (θp s) (θq s) (c s) (Kc s) (Kcol s) u) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ i,
        HasDerivAt (fun τ => Kp τ i) (clrDrift η_K r (bitAlign (θp s i)) (Kp s i)) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ j,
        HasDerivAt (fun τ => Kq τ j) (clrDrift η_K r (bitAlign (θq s j)) (Kq s j)) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ u,
        HasDerivAt (fun τ => Kc τ u) (clrDrift η_K r (carryAlign (c s u)) (Kc s u)) s) →
      (∀ s ∈ Set.Icc (0 : ℝ) T, ∀ t,
        HasDerivAt (fun τ => Kcol τ t)
          (clrDrift η_K r (colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) (Kcol s t)) s) →
      MonotoneOn (fun s => bitFactorCapital m r σ (θp s) (θq s) (c s) (Kp s) (Kq s) (Kc s) (Kcol s))
        (Set.Icc 0 T)) := by
  constructor
  · intro θ
    have hfun1 : deriv bitAlign = fun y => -2 * Real.sin (2 * y) := by
      funext y
      exact (hasDerivAt_bitAlign y).deriv
    have hderiv2 : ∀ y : ℝ, HasDerivAt (deriv bitAlign) (-4 * Real.cos (2 * y)) y := by
      intro y
      rw [hfun1]
      have hlin : HasDerivAt (fun z : ℝ => 2 * z) 2 y := by
        simpa using (hasDerivAt_id y).const_mul (2 : ℝ)
      have hs := ((Real.hasDerivAt_sin (2 * y)).comp y hlin).const_mul (-2 : ℝ)
      convert hs using 1
      ring
    refine ⟨?_, ?_, ?_, ?_, ?_, Real.neg_one_le_cos _, Real.cos_le_one _, ?_, ?_, ?_, ?_, ?_⟩
    · unfold bitOfPhase; linarith [Real.cos_le_one θ]
    · unfold bitOfPhase; linarith [Real.neg_one_le_cos θ]
    · unfold bitOfPhase; simp
    · unfold bitOfPhase; norm_num
    · unfold bitOfPhase; simp
    · rw [(hasDerivAt_bitAlign 0).deriv]; simp
    · rw [(hderiv2 0).deriv]; simp
    · rw [(hasDerivAt_bitAlign Real.pi).deriv, Real.sin_two_pi, mul_zero]
    · rw [(hderiv2 Real.pi).deriv, Real.cos_two_pi, mul_one]
    · unfold bitAlign
      have hpi : 2 * (Real.pi / 2) = Real.pi := by ring
      rw [hpi, mul_zero, Real.cos_zero, Real.cos_pi]
      norm_num
  · intro n m r σ η_x η_K T hr hσ hηx hηK _hT θp θq Kp Kq c Kc Kcol
      hKp0 hKq0 hKc0 hKcol0 hdθp hdθq hdc hdKp hdKq hdKc hdKcol
    have hKp_pos : ∀ i, ∀ s ∈ Set.Icc (0 : ℝ) T, 0 < Kp s i := fun i s hs =>
      (clr_coupling_pos η_K r T hηK.le (fun τ => bitAlign (θp τ i)) (fun τ => Kp τ i)
        (fun τ _ => abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩)
        (fun τ hτ => hdKp τ hτ i) (hKp0 i) s hs).1
    have hKq_pos : ∀ j, ∀ s ∈ Set.Icc (0 : ℝ) T, 0 < Kq s j := fun j s hs =>
      (clr_coupling_pos η_K r T hηK.le (fun τ => bitAlign (θq τ j)) (fun τ => Kq τ j)
        (fun τ _ => abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩)
        (fun τ hτ => hdKq τ hτ j) (hKq0 j) s hs).1
    have hKc_pos : ∀ u, ∀ s ∈ Set.Icc (0 : ℝ) T, 0 < Kc s u := fun u s hs =>
      (clr_coupling_pos η_K r T hηK.le (fun τ => carryAlign (c τ u)) (fun τ => Kc τ u)
        (fun τ _ => abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩)
        (fun τ hτ => hdKc τ hτ u) (hKc0 u) s hs).1
    have hKcol_pos : ∀ t, ∀ s ∈ Set.Icc (0 : ℝ) T, 0 < Kcol s t := fun t s hs =>
      (clr_coupling_pos η_K r T hηK.le
        (fun τ => colAlign σ (colResidualReal m (θp τ) (θq τ) (c τ) t)) (fun τ => Kcol τ t)
        (fun τ _ => by
          have hden : 0 < σ ^ 2 + (colResidualReal m (θp τ) (θq τ) (c τ) t) ^ 2 := by positivity
          rw [abs_le]
          constructor
          · unfold colAlign; rw [le_div_iff₀ hden]; nlinarith
          · unfold colAlign; rw [div_le_iff₀ hden]; nlinarith)
        (fun τ hτ => hdKcol τ hτ t) (hKcol0 t) s hs).1
    have hF_deriv : ∀ s ∈ Set.Icc (0 : ℝ) T,
        HasDerivAt (fun τ => bitFactorCapital m r σ (θp τ) (θq τ) (c τ) (Kp τ) (Kq τ) (Kc τ) (Kcol τ))
          (η_x * (∑ i : Fin n, (bitFactorGradP m σ (θp s) (θq s) (c s) (Kp s) (Kcol s) i) ^ 2)
           + η_x * (∑ j : Fin n, (bitFactorGradQ m σ (θp s) (θq s) (c s) (Kq s) (Kcol s) j) ^ 2)
           + η_x * (∑ u : Fin (2 * n - 1), (bitFactorGradC m σ (θp s) (θq s) (c s) (Kc s) (Kcol s) u) ^ 2)
           + (∑ i : Fin n, clrMobility η_K (Kp s i) * (clrCostSlope r (Kp s i) - bitAlign (θp s i)) ^ 2)
           + (∑ j : Fin n, clrMobility η_K (Kq s j) * (clrCostSlope r (Kq s j) - bitAlign (θq s j)) ^ 2)
           + (∑ u : Fin (2 * n - 1), clrMobility η_K (Kc s u) * (clrCostSlope r (Kc s u) - carryAlign (c s u)) ^ 2)
           + (∑ t : Fin (2 * n), clrMobility η_K (Kcol s t) *
               (clrCostSlope r (Kcol s t) - colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) ^ 2)) s := by
      intro s hs
      set gp := fun i => bitFactorGradP m σ (θp s) (θq s) (c s) (Kp s) (Kcol s) i
      set gq := fun j => bitFactorGradQ m σ (θp s) (θq s) (c s) (Kq s) (Kcol s) j
      set gc := fun u => bitFactorGradC m σ (θp s) (θq s) (c s) (Kc s) (Kcol s) u
      set dθp := fun i => η_x * gp i
      set dθq := fun j => η_x * gq j
      set dc := fun u => η_x * gc u
      have hterm_p : ∀ i : Fin n, HasDerivAt
          (fun τ => Kp τ i * bitAlign (θp τ i) - clrCost r (Kp τ i))
          (Kp s i * (-2 * Real.sin (2 * θp s i) * dθp i)
           + clrMobility η_K (Kp s i) * (clrCostSlope r (Kp s i) - bitAlign (θp s i)) ^ 2) s := by
        intro i
        have hc : HasDerivAt (fun τ => bitAlign (θp τ i)) (-2 * Real.sin (2 * θp s i) * dθp i) s := by
          simpa [Function.comp_def, dθp, gp] using (hasDerivAt_bitAlign (θp s i)).comp s (hdθp s hs i)
        have hcost : HasDerivAt (fun τ => clrCost r (Kp τ i))
            (clrCostSlope r (Kp s i) * clrDrift η_K r (bitAlign (θp s i)) (Kp s i)) s := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (Kp s i) (hKp_pos i s hs)).comp s (hdKp s hs i)
        have hsub := ((hdKp s hs i).fun_mul hc).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r (bitAlign (θp s i)) (Kp s i) (hKp_pos i s hs) hr.ne'
        rw [hmob]; ring
      have hterm_q : ∀ j : Fin n, HasDerivAt
          (fun τ => Kq τ j * bitAlign (θq τ j) - clrCost r (Kq τ j))
          (Kq s j * (-2 * Real.sin (2 * θq s j) * dθq j)
           + clrMobility η_K (Kq s j) * (clrCostSlope r (Kq s j) - bitAlign (θq s j)) ^ 2) s := by
        intro j
        have hc : HasDerivAt (fun τ => bitAlign (θq τ j)) (-2 * Real.sin (2 * θq s j) * dθq j) s := by
          simpa [Function.comp_def, dθq, gq] using (hasDerivAt_bitAlign (θq s j)).comp s (hdθq s hs j)
        have hcost : HasDerivAt (fun τ => clrCost r (Kq τ j))
            (clrCostSlope r (Kq s j) * clrDrift η_K r (bitAlign (θq s j)) (Kq s j)) s := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (Kq s j) (hKq_pos j s hs)).comp s (hdKq s hs j)
        have hsub := ((hdKq s hs j).fun_mul hc).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r (bitAlign (θq s j)) (Kq s j) (hKq_pos j s hs) hr.ne'
        rw [hmob]; ring
      have hterm_c : ∀ u : Fin (2 * n - 1), HasDerivAt
          (fun τ => Kc τ u * carryAlign (c τ u) - clrCost r (Kc τ u))
          (Kc s u * (-(2 * Real.pi) * Real.sin (2 * Real.pi * c s u) * dc u)
           + clrMobility η_K (Kc s u) * (clrCostSlope r (Kc s u) - carryAlign (c s u)) ^ 2) s := by
        intro u
        have hlin : HasDerivAt (fun τ => 2 * Real.pi * c τ u) (2 * Real.pi * dc u) s :=
          (hdc s hs u).const_mul (2 * Real.pi)
        have hc : HasDerivAt (fun τ => carryAlign (c τ u))
            (-(2 * Real.pi) * Real.sin (2 * Real.pi * c s u) * dc u) s := by
          unfold carryAlign
          have hcos := (Real.hasDerivAt_cos (2 * Real.pi * c s u)).comp s hlin
          convert hcos using 1; ring
        have hcost : HasDerivAt (fun τ => clrCost r (Kc τ u))
            (clrCostSlope r (Kc s u) * clrDrift η_K r (carryAlign (c s u)) (Kc s u)) s := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (Kc s u) (hKc_pos u s hs)).comp s (hdKc s hs u)
        have hsub := ((hdKc s hs u).fun_mul hc).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r (carryAlign (c s u)) (Kc s u) (hKc_pos u s hs) hr.ne'
        rw [hmob]; ring
      have hΔ_deriv : ∀ t : Fin (2 * n), HasDerivAt
          (fun τ => colResidualReal m (θp τ) (θq τ) (c τ) t)
          ((∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))
           + (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))
           + (∑ u : Fin (2 * n - 1), dc u *
               ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)))) s := by
        intro t
        have hbp : ∀ i : Fin n, HasDerivAt (fun τ => bitOfPhase (θp τ i))
            ((Real.sin (θp s i) / 2) * dθp i) s := fun i => by
          simpa [Function.comp_def, dθp, gp] using (hasDerivAt_bitOfPhase (θp s i)).comp s (hdθp s hs i)
        have hbq : ∀ j : Fin n, HasDerivAt (fun τ => bitOfPhase (θq τ j))
            ((Real.sin (θq s j) / 2) * dθq j) s := fun j => by
          simpa [Function.comp_def, dθq, gq] using (hasDerivAt_bitOfPhase (θq s j)).comp s (hdθq s hs j)
        have hS : HasDerivAt
            (fun τ => colSumReal (fun i => bitOfPhase (θp τ i)) (fun j => bitOfPhase (θq τ j)) t.val)
            (∑ i : Fin n, ∑ j : Fin n,
              if i.val + j.val = t.val then
                ((Real.sin (θp s i) / 2) * dθp i) * bitOfPhase (θq s j) +
                bitOfPhase (θp s i) * ((Real.sin (θq s j) / 2) * dθq j)
              else 0) s := by
          unfold colSumReal
          refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
          by_cases hij : i.val + j.val = t.val
          · simp only [hij, ↓reduceIte]
            exact (hbp i).fun_mul (hbq j)
          · simp only [hij, ↓reduceIte]
            exact hasDerivAt_const s (0 : ℝ)
        have hce1 : HasDerivAt (fun τ => extCarry (c τ) t.val)
            (∑ u : Fin (2 * n - 1), if t.val = u.val + 1 then dc u else 0) s := by
          have heq : (fun τ => extCarry (c τ) t.val) =
              fun τ => ∑ u : Fin (2 * n - 1), if t.val = u.val + 1 then c τ u else 0 := by
            funext τ; exact extCarry_eq_sum (c τ) t.val
          rw [heq]
          refine HasDerivAt.fun_sum fun u _ => ?_
          by_cases hu : t.val = u.val + 1
          · simp only [hu, ↓reduceIte]; exact hdc s hs u
          · simp only [hu, ↓reduceIte]; exact hasDerivAt_const s (0 : ℝ)
        have hce2 : HasDerivAt (fun τ => extCarry (c τ) (t.val + 1))
            (∑ u : Fin (2 * n - 1), if t.val + 1 = u.val + 1 then dc u else 0) s := by
          have heq : (fun τ => extCarry (c τ) (t.val + 1)) =
              fun τ => ∑ u : Fin (2 * n - 1), if t.val + 1 = u.val + 1 then c τ u else 0 := by
            funext τ; exact extCarry_eq_sum (c τ) (t.val + 1)
          rw [heq]
          refine HasDerivAt.fun_sum fun u _ => ?_
          by_cases hu : t.val + 1 = u.val + 1
          · simp only [hu, ↓reduceIte]; exact hdc s hs u
          · simp only [hu, ↓reduceIte]; exact hasDerivAt_const s (0 : ℝ)
        have hres_d := ((hS.fun_add hce1).sub_const (m t)).fun_sub (hce2.const_mul (2 : ℝ))
        convert hres_d using 1
        have hS_split :
            (∑ i : Fin n, ∑ j : Fin n,
              if i.val + j.val = t.val then
                ((Real.sin (θp s i) / 2) * dθp i) * bitOfPhase (θq s j) +
                bitOfPhase (θp s i) * ((Real.sin (θq s j) / 2) * dθq j)
              else 0) =
            (∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)) +
            (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)) := by
          have h1 : ∀ i j : Fin n,
              (if i.val + j.val = t.val then
                ((Real.sin (θp s i) / 2) * dθp i) * bitOfPhase (θq s j) +
                bitOfPhase (θp s i) * ((Real.sin (θq s j) / 2) * dθq j)
              else 0) =
              (dθp i * (if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)) +
              (dθq j * (if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)) := by
            intro i j
            by_cases hij : i.val + j.val = t.val
            · simp [hij]; ring
            · simp [hij]
          simp_rw [h1, Finset.sum_add_distrib]
          congr 1
          · refine Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]
          · rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => by rw [Finset.mul_sum]
        have hC_split :
            (∑ u : Fin (2 * n - 1), if t.val = u.val + 1 then dc u else 0) -
            2 * (∑ u : Fin (2 * n - 1), if t.val + 1 = u.val + 1 then dc u else 0) =
            ∑ u : Fin (2 * n - 1), dc u *
              ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)) := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun u _ => ?_
          have h12 : ∀ (P Q : Prop) [Decidable P] [Decidable Q] (a : ℝ),
              (if P then a else 0) - 2 * (if Q then a else 0) =
                a * ((if P then (1 : ℝ) else 0) - 2 * (if Q then (1 : ℝ) else 0)) := by
            intro P Q _ _ a
            by_cases hP : P
            · by_cases hQ : Q
              · simp only [hP, hQ, ↓reduceIte]; ring
              · simp only [hP, hQ, ↓reduceIte]; ring
            · by_cases hQ : Q
              · simp only [hP, hQ, ↓reduceIte]; ring
              · simp only [hP, hQ, ↓reduceIte]; ring
          exact h12 (t.val = u.val + 1) (t.val + 1 = u.val + 1) (dc u)
        linarith
      have hterm_col : ∀ t : Fin (2 * n), HasDerivAt
          (fun τ => Kcol τ t * colAlign σ (colResidualReal m (θp τ) (θq τ) (c τ) t) - clrCost r (Kcol τ t))
          (Kcol s t * (-(4 * σ ^ 2 * colResidualReal m (θp s) (θq s) (c s) t /
              (σ ^ 2 + colResidualReal m (θp s) (θq s) (c s) t ^ 2) ^ 2)) *
            ((∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))
             + (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))
             + (∑ u : Fin (2 * n - 1), dc u *
                 ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))))
           + clrMobility η_K (Kcol s t) *
               (clrCostSlope r (Kcol s t) - colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) ^ 2) s := by
        intro t
        have hcal : HasDerivAt (fun τ => colAlign σ (colResidualReal m (θp τ) (θq τ) (c τ) t))
            ((-(4 * σ ^ 2 * colResidualReal m (θp s) (θq s) (c s) t /
                (σ ^ 2 + colResidualReal m (θp s) (θq s) (c s) t ^ 2) ^ 2)) *
              ((∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))
               + (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))
               + (∑ u : Fin (2 * n - 1), dc u *
                   ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))))) s := by
          simpa [Function.comp_def] using
            (hasDerivAt_colAlign σ (colResidualReal m (θp s) (θq s) (c s) t) hσ).comp s (hΔ_deriv t)
        have hcost : HasDerivAt (fun τ => clrCost r (Kcol τ t))
            (clrCostSlope r (Kcol s t) *
              clrDrift η_K r (colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) (Kcol s t)) s := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (Kcol s t) (hKcol_pos t s hs)).comp s (hdKcol s hs t)
        have hsub := ((hdKcol s hs t).fun_mul hcal).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r
          (colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) (Kcol s t) (hKcol_pos t s hs) hr.ne'
        rw [hmob]; ring
      have hsum_p := HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => hterm_p i
      have hsum_q := HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) => hterm_q j
      have hsum_c := HasDerivAt.fun_sum fun u (_ : u ∈ Finset.univ) => hterm_c u
      have hsum_col := HasDerivAt.fun_sum fun t (_ : t ∈ Finset.univ) => hterm_col t
      have htot := ((hsum_p.fun_add hsum_q).fun_add hsum_c).fun_add hsum_col
      -- Algebraic recombination of coordinate gradients
      set wcol : Fin (2 * n) → ℝ := fun t =>
        Kcol s t * (-(4 * σ ^ 2 * colResidualReal m (θp s) (θq s) (c s) t /
          (σ ^ 2 + colResidualReal m (θp s) (θq s) (c s) t ^ 2) ^ 2))
      have hgp_alg :
          η_x * (∑ i : Fin n, (gp i) ^ 2) =
          (∑ i : Fin n, Kp s i * (-2 * Real.sin (2 * θp s i) * dθp i)) +
          (∑ t : Fin (2 * n), wcol t *
            (∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))) := by
        have hswap :
            (∑ t : Fin (2 * n), wcol t *
              (∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))) =
            ∑ i : Fin n, dθp i *
              (∑ t : Fin (2 * n), wcol t * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)) := by
          trans (∑ t : Fin (2 * n), ∑ i : Fin n,
              wcol t * (dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)))
          · refine Finset.sum_congr rfl fun t _ => Finset.mul_sum _ _ _
          · rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun t _ => by ring
        rw [hswap, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hgdef : gp i = (-2 * Kp s i * Real.sin (2 * θp s i)) +
            ∑ t : Fin (2 * n), wcol t *
              (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0) := rfl
        calc η_x * (gp i) ^ 2 = dθp i * gp i := by dsimp [dθp]; ring
          _ = dθp i * ((-2 * Kp s i * Real.sin (2 * θp s i)) +
                ∑ t : Fin (2 * n), wcol t *
                  (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)) := by rw [hgdef]
          _ = Kp s i * (-2 * Real.sin (2 * θp s i) * dθp i) +
                dθp i * ∑ t : Fin (2 * n), wcol t *
                  (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0) := by ring
      have hgq_alg :
          η_x * (∑ j : Fin n, (gq j) ^ 2) =
          (∑ j : Fin n, Kq s j * (-2 * Real.sin (2 * θq s j) * dθq j)) +
          (∑ t : Fin (2 * n), wcol t *
            (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))) := by
        have hswap :
            (∑ t : Fin (2 * n), wcol t *
              (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))) =
            ∑ j : Fin n, dθq j *
              (∑ t : Fin (2 * n), wcol t * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)) := by
          trans (∑ t : Fin (2 * n), ∑ j : Fin n,
              wcol t * (dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)))
          · refine Finset.sum_congr rfl fun t _ => Finset.mul_sum _ _ _
          · rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun t _ => by ring
        rw [hswap, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        have hgdef : gq j = (-2 * Kq s j * Real.sin (2 * θq s j)) +
            ∑ t : Fin (2 * n), wcol t *
              (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0) := rfl
        calc η_x * (gq j) ^ 2 = dθq j * gq j := by dsimp [dθq]; ring
          _ = dθq j * ((-2 * Kq s j * Real.sin (2 * θq s j)) +
                ∑ t : Fin (2 * n), wcol t *
                  (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)) := by rw [hgdef]
          _ = Kq s j * (-2 * Real.sin (2 * θq s j) * dθq j) +
                dθq j * ∑ t : Fin (2 * n), wcol t *
                  (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0) := by ring
      have hgc_alg :
          η_x * (∑ u : Fin (2 * n - 1), (gc u) ^ 2) =
          (∑ u : Fin (2 * n - 1), Kc s u * (-(2 * Real.pi) * Real.sin (2 * Real.pi * c s u) * dc u)) +
          (∑ t : Fin (2 * n), wcol t *
            (∑ u : Fin (2 * n - 1), dc u *
              ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)))) := by
        have hswap :
            (∑ t : Fin (2 * n), wcol t *
              (∑ u : Fin (2 * n - 1), dc u *
                ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)))) =
            ∑ u : Fin (2 * n - 1), dc u *
              (∑ t : Fin (2 * n), wcol t *
                ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))) := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun t _ => by ring
        rw [hswap, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun u _ => ?_
        have hgdef : gc u = (-(2 * Real.pi) * Kc s u * Real.sin (2 * Real.pi * c s u)) +
            ∑ t : Fin (2 * n), wcol t *
              ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)) := rfl
        calc η_x * (gc u) ^ 2 = dc u * gc u := by dsimp [dc]; ring
          _ = dc u * ((-(2 * Real.pi) * Kc s u * Real.sin (2 * Real.pi * c s u)) +
                ∑ t : Fin (2 * n), wcol t *
                  ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))) := by rw [hgdef]
          _ = Kc s u * (-(2 * Real.pi) * Real.sin (2 * Real.pi * c s u) * dc u) +
                dc u * ∑ t : Fin (2 * n), wcol t *
                  ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)) := by ring
      convert htot using 1
      simp only [Finset.sum_add_distrib]
      have hcol_dist :
          (∑ t : Fin (2 * n), wcol t *
            ((∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0))
             + (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0))
             + (∑ u : Fin (2 * n - 1), dc u *
                 ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0))))) =
          (∑ t : Fin (2 * n), wcol t * (∑ i : Fin n, dθp i * (∑ j : Fin n, if i.val + j.val = t.val then (Real.sin (θp s i) / 2) * bitOfPhase (θq s j) else 0)))
          + (∑ t : Fin (2 * n), wcol t * (∑ j : Fin n, dθq j * (∑ i : Fin n, if i.val + j.val = t.val then bitOfPhase (θp s i) * (Real.sin (θq s j) / 2) else 0)))
          + (∑ t : Fin (2 * n), wcol t * (∑ u : Fin (2 * n - 1), dc u * ((if t.val = u.val + 1 then (1 : ℝ) else 0) - 2 * (if t.val + 1 = u.val + 1 then (1 : ℝ) else 0)))) := by
        simp_rw [mul_add, Finset.sum_add_distrib]
      linarith [hgp_alg, hgq_alg, hgc_alg, hcol_dist]
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T) ?_ ?_ ?_
    · exact fun s hs => (hF_deriv s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hF_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hs' := interior_subset hs
      rw [(hF_deriv s hs').deriv]
      have hp1 : 0 ≤ η_x * ∑ i : Fin n, (bitFactorGradP m σ (θp s) (θq s) (c s) (Kp s) (Kcol s) i) ^ 2 :=
        mul_nonneg hηx.le (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have hq1 : 0 ≤ η_x * ∑ j : Fin n, (bitFactorGradQ m σ (θp s) (θq s) (c s) (Kq s) (Kcol s) j) ^ 2 :=
        mul_nonneg hηx.le (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have hc1 : 0 ≤ η_x * ∑ u : Fin (2 * n - 1), (bitFactorGradC m σ (θp s) (θq s) (c s) (Kc s) (Kcol s) u) ^ 2 :=
        mul_nonneg hηx.le (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have hp2 : 0 ≤ ∑ i : Fin n, clrMobility η_K (Kp s i) * (clrCostSlope r (Kp s i) - bitAlign (θp s i)) ^ 2 :=
        Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg hηK.le (div_pos (I1_pos _ (hKp_pos i s hs')) (I0_pos _)).le) (sq_nonneg _)
      have hq2 : 0 ≤ ∑ j : Fin n, clrMobility η_K (Kq s j) * (clrCostSlope r (Kq s j) - bitAlign (θq s j)) ^ 2 :=
        Finset.sum_nonneg fun j _ => mul_nonneg (mul_nonneg hηK.le (div_pos (I1_pos _ (hKq_pos j s hs')) (I0_pos _)).le) (sq_nonneg _)
      have hc2 : 0 ≤ ∑ u : Fin (2 * n - 1), clrMobility η_K (Kc s u) * (clrCostSlope r (Kc s u) - carryAlign (c s u)) ^ 2 :=
        Finset.sum_nonneg fun u _ => mul_nonneg (mul_nonneg hηK.le (div_pos (I1_pos _ (hKc_pos u s hs')) (I0_pos _)).le) (sq_nonneg _)
      have hcol2 : 0 ≤ ∑ t : Fin (2 * n), clrMobility η_K (Kcol s t) *
          (clrCostSlope r (Kcol s t) - colAlign σ (colResidualReal m (θp s) (θq s) (c s) t)) ^ 2 :=
        Finset.sum_nonneg fun t _ => mul_nonneg (mul_nonneg hηK.le (div_pos (I1_pos _ (hKcol_pos t s hs')) (I0_pos _)).le) (sq_nonneg _)
      linarith

/-! ## Theorem 5: Ridge Softening, Clause-Starvation Obstruction & `R-J23` Reset Escape -/

private lemma clrDrift_nonpos_align_le {r η_K K a : ℝ} (hr : 0 < r) (hηK : 0 < η_K) (hK : 0 < K)
    (ha : a ≤ 0) :
    clrDrift η_K r a K ≤ -(2 * η_K / r) * K ∧ -(2 * η_K / r) * K < 0 := by
  unfold clrDrift
  have hR0 : 0 < R0 K := div_pos (I1_pos K hK) (I0_pos K)
  have hmul : a * R0 K ≤ 0 := mul_nonpos_of_nonpos_of_nonneg ha (le_of_lt hR0)
  have hle : η_K * (a * R0 K - 2 * K / r) ≤ -(2 * η_K / r) * K := by
    have h1 : a * R0 K - 2 * K / r ≤ -(2 * K / r) := by linarith
    have h2 := mul_le_mul_of_nonneg_left h1 hηK.le
    have h3 : η_K * -(2 * K / r) = -(2 * η_K / r) * K := by ring
    linarith
  have hneg : -(2 * η_K / r) * K < 0 := by
    have hpos : 0 < (2 * η_K / r) * K := by positivity
    linarith
  exact ⟨hle, hneg⟩

theorem ridge_softening_clause_starvation_and_reset_escape :
    (∀ (r η_K K θ c : ℝ), 0 < r → 0 < η_K → 0 < K →
      (bitAlign θ ≤ 0 → clrDrift η_K r (bitAlign θ) K ≤ -(2 * η_K / r) * K ∧ -(2 * η_K / r) * K < 0) ∧
      (carryAlign c ≤ 0 → clrDrift η_K r (carryAlign c) K ≤ -(2 * η_K / r) * K ∧ -(2 * η_K / r) * K < 0))
    ∧
    (∀ (r η_K K σ Δ : ℝ), 0 < r → 0 < η_K → 0 < K → 0 < σ → σ ≤ |Δ| →
      colAlign σ Δ ≤ 0 ∧
      clrDrift η_K r (colAlign σ Δ) K ≤ -(2 * η_K / r) * K ∧
      -(2 * η_K / r) * K < 0)
    ∧
    (∀ (r η_K ε T : ℝ) (a K : ℝ → ℝ),
      4 < r → 0 < η_K → 0 < ε → 0 ≤ T →
      0 < K 0 → K 0 ≤ ε →
      (∀ t ∈ Set.Icc (0 : ℝ) T, a t ≤ 1) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, 0 < K t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, HasDerivAt K (clrDrift η_K r (a t) (K t)) t) →
      ∀ t ∈ Set.Icc (0 : ℝ) T, K t ≤ ε * Real.exp (η_K * (1 / 2 - 2 / r) * t))
    ∧
    (∀ (r η_K Kstar : ℝ), 0 < r → 0 < η_K → 0 < Kstar → R0 Kstar = 2 * Kstar / r →
      clrDrift η_K r 1 Kstar = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r η_K K θ c hr hηK hK
    exact ⟨fun h => clrDrift_nonpos_align_le hr hηK hK h,
           fun h => clrDrift_nonpos_align_le hr hηK hK h⟩
  · intro r η_K K σ Δ hr hηK hK hσ hviol
    have hsq : σ ^ 2 ≤ Δ ^ 2 := by
      have h1 : σ ^ 2 ≤ |Δ| ^ 2 := by nlinarith
      rwa [sq_abs] at h1
    have hca : colAlign σ Δ ≤ 0 := by
      unfold colAlign
      have hden : 0 < σ ^ 2 + Δ ^ 2 := by positivity
      exact div_nonpos_of_nonpos_of_nonneg (by linarith) hden.le
    have hd := clrDrift_nonpos_align_le hr hηK hK hca
    exact ⟨hca, hd.1, hd.2⟩
  · intro r η_K ε T a K hr hηK _hε hT _hK0pos hK0le ha hKpos hdK t ht
    set α := η_K * (1 / 2 - 2 / r)
    set g : ℝ → ℝ := fun s => K s * Real.exp (-(α * s))
    have hg_deriv : ∀ s ∈ Set.Icc (0 : ℝ) T,
        HasDerivAt g ((clrDrift η_K r (a s) (K s) - α * K s) * Real.exp (-(α * s))) s := by
      intro s hs
      have hexp : HasDerivAt (fun u => Real.exp (-(α * u))) ((-α) * Real.exp (-(α * s))) s := by
        have hlin : HasDerivAt (fun u => -(α * u)) (-α) s :=
          (by simpa using (hasDerivAt_id s).const_mul α : HasDerivAt (fun u => α * u) α s).fun_neg
        have h := (Real.hasDerivAt_exp (-(α * s))).comp s hlin
        convert h using 1; ring
      have hmul := (hdK s hs).fun_mul hexp
      convert hmul using 1; ring
    have hg_anti : AntitoneOn g (Set.Icc 0 T) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T)
        (fun s hs => (hg_deriv s hs).continuousAt.continuousWithinAt)
        (fun s hs => (hg_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt) ?_
      intro s hs
      have hs' := interior_subset hs
      rw [(hg_deriv s hs').deriv]
      have hR := R0_lt_half (hKpos s hs')
      have hRpos : 0 < R0 (K s) := div_pos (I1_pos (K s) (hKpos s hs')) (I0_pos (K s))
      have haR : a s * R0 (K s) ≤ K s / 2 := by
        have h1 : a s * R0 (K s) ≤ 1 * R0 (K s) := mul_le_mul_of_nonneg_right (ha s hs') hRpos.le
        linarith
      have hbr : clrDrift η_K r (a s) (K s) - α * K s ≤ 0 := by
        unfold clrDrift
        have heq : (1 / 2 - 2 / r) * K s = K s / 2 - 2 * K s / r := by ring
        have h1 : a s * R0 (K s) - 2 * K s / r ≤ (1 / 2 - 2 / r) * K s := by linarith
        have h2 := mul_le_mul_of_nonneg_left h1 hηK.le
        dsimp [α]; linarith
      exact mul_nonpos_of_nonpos_of_nonneg hbr (Real.exp_pos _).le
    have hgt_le_g0 : g t ≤ g 0 := hg_anti (Set.left_mem_Icc.mpr hT) ht ht.1
    have hg0 : g 0 = K 0 := by simp [g]
    have hK_le : K t ≤ K 0 * Real.exp (α * t) := by
      have hmul := mul_le_mul_of_nonneg_right (by linarith [hgt_le_g0, hg0] : g t ≤ K 0)
        (Real.exp_pos (α * t)).le
      have hcancel : g t * Real.exp (α * t) = K t := by
        dsimp [g]; rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
      linarith
    have hK0_mul : K 0 * Real.exp (α * t) ≤ ε * Real.exp (α * t) :=
      mul_le_mul_of_nonneg_right hK0le (Real.exp_pos _).le
    linarith
  · intro r η_K Kstar _hr _hηK _hKstar hEq
    unfold clrDrift
    rw [one_mul, hEq, sub_self, mul_zero]

/-! ## Theorem 6: `Foundation` & `R-J24` Compact-Factoring Trunk Lineage Anchor -/

theorem foundation_and_rj24_lineage_anchor_rj25
    {b K M n m : ℕ} (hb : 1 ≤ b) (hK : 0 < K) (hM : 2 ≤ M)
    {K_int K_bar η rEff c : ℝ}
    (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (hη : 0 < η) (hrEff : 0 < rEff) (hc0 : 0 ≤ c) (hsub : c * rEff < 4)
    (g : BondGraph n m) (φ_t : ℝ → Fin n → ℝ) (k_t : ℝ → Fin m → ℝ) (t : ℝ)
    (hpos : ∀ e, 0 < k_t t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ_t s i) (-phaseGrad g (φ_t t) (k_t t) i) t)
    (hk : ∀ e, HasDerivAt (fun s => k_t s e) (clrDrift η rEff (Real.cos (bondDiff g (φ_t t) e)) (k_t t e)) t)
    (r T_spec α k_star : ℝ)
    (hr : 4 < r) (hα : 0 < α)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    Foundation.Bessel.R0 k_star < k_star / 2 ∧
    0 ≤ deriv (fun s => freeCapital g rEff (φ_t s) (k_t s)) t ∧
    kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ) ∧
    0 < subcriticalDecayRate η rEff c ∧
    cliffordCLR_U1 η r⁻¹ k_star = Spine.clr η r⁻¹ 0 k_star ∧
    (∃! k_su2, 0 < k_su2 ∧ cliffordCLR_SU2 η (1 / r) k_su2 = 0) ∧
    (∀ bits : ℕ, 4 ≤ bits → 4 * bits - 5 < 2 ^ (2 * bits - 2)) ∧
    (let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
     let lam_bond : ℝ := η * (2 / r - R0')
     let lam_wall : ℝ := 2 * η / r
     let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
     let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
     let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
     0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
       lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hr_pos : 0 < r := by linarith
  have hasc := joint_coherence_ascent g η rEff hη.le hrEff.ne' φ_t k_t t hpos hφ hk
  have hkirch := kirchhoff_series_conductance_variational_and_dispersion_law hb hKi hKb
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
  have hcl_u1 := cliffordCLR_U1_eq_spine_clr η r⁻¹ k_star
  have hcl_su2 := (cliffordCLR_SU2_existsUnique_iff hη hr_pos).mpr hr
  have hmax := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart2 := hmax.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  refine ⟨R0_lt_half hk_star, hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2,
    fun bits hbits => four_mul_sub_five_lt_pow hbits,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end
end Platonic.BitOscillatorFactoring
