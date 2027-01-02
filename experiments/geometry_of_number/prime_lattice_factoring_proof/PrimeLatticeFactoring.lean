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
# Lean 4 Formal Spine — Experiment `R-J24` (`PrimeLatticeFactoring.lean`)

Written directly onto our main trunk (`research/faithful-gauge-coherence-capital`) and anchored to
`Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`), bridging three prior milestones of this
program:
- `R-X11` (`PrimeTower.lean`): non-compact affine clash forcing the logarithmic prime ruler
  `λ_p = log p` and bounded Lorentzian clash alignment `(σ² - δ²) / (σ² + δ²)`;
- `R-J16` / `R-J17` (`CrtInvariantCompressionWall.lean` / `InfiniteDrumheadRecovery.lean`):
  leaving `O(M)` modular rings for a compact dimension-`(k + 1)` logarithmic prime-base lattice;
- `R-J23` (`DynamicSOUncloaking.lean`): `Foundation.CLR` subcritical softening and zero-knob
  uniform bond-equilibrium reset (`K ← K*`) escaping dead-bond traps.

Proves 6 kernel-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only):

1. **`prime_base_log_clash_to_arithmetic_residue_and_factor_gcd`:**
   (a) Exact logarithmic decomposition `log u(e) - log v(e) - log M = (∑ i, e_i log p_i) - log M`
       for positive/negative smooth products `u(e), v(e)` of an integer exponent vector `e ∈ ℤ^k`;
   (b) Sharp two-sided arithmetic residue bound: `|∑ e_i log p_i - log M| ≤ δ` implies
       `|u(e) - v(e) M| ≤ v(e) M (exp δ - 1)`;
   (c) Exact congruence-of-squares factor extraction: if `M ∣ (X² - Y²)` with `M ∤ (X - Y)` and
       `M ∤ (X + Y)` (`2 ≤ M`), then `d = gcd(|X - Y|, M)` satisfies `d ∣ M ∧ 1 < d ∧ d < M`.
2. **`gf2_parity_kernel_forces_square_congruence`:**
   (a) Any `m + 1` parity vectors over `ZMod 2` in an `m`-dimensional factor base have a nonzero
       kernel dependency `c ≠ 0` with `A c = 0`;
   (b) Whenever a subset `S` has zero `ZMod 2` exponent sum, the integer sum is even (`2 ∣ ∑ e`),
       so the product across `S` is an exact integer square.
3. **`schnorr_precision_smoothness_barrier`:**
   (a) Non-tautological compact dimension separation: for every `M ≥ 16` and every logarithmic
       prime-base dimension `k ≤ 2 * Nat.log 2 M`, the lattice dimension satisfies `k + 1 < M`
       (strictly escaping `O(M)` modular ring size);
   (b) **Honest Obstruction Law (Schnorr–Ducas precision-volume barrier):** for any `u(e) > v(e) M`
       with residue `u(e) - v(e) M ≤ B`, the logarithmic error must satisfy
       `0 < ∑ e_i log p_i - log M ≤ log (1 + B / (v(e) M)) ≤ B / (v(e) M)`, while the denominator
       grows at least exponentially in negative `ℓ₁` weight: `v(e) ≥ 2 ^ (∑_{e_i < 0} |e_i|)`.
4. **`living_prime_lattice_clr_ascent_and_quantization_wells`:**
   (a) Exact alignment bounds for integer quantization `c_int(x) = cos(2π x) ∈ [-1, 1]`
       (`= 1 ↔ ∃ n : ℤ, x = n`) and `R-X11` Lorentzian log-clash `c_log(δ) ∈ (-1, 1]` (`= 1 ↔ δ = 0`);
   (b) Continuous-time autonomous Free Coherence Capital ascent `dF_lat / dt ≥ 0` (`MonotoneOn` on
       `[0, T]` with `K_e(t) > 0` via `Foundation.CLR`);
   (c) Exact integer-well stationary peak (`f'(n) = 0`), negative curvature (`f''(n) = -(2π)² < 0`),
       and half-integer barrier height `2` (`cos(2π n) - cos(2π(n + 1/2)) = 2`).
5. **`ridge_softening_and_equilibrium_reset_lattice_escape`:**
   (a) Autonomous barrier softening: at any half-integer ridge (`cos(2π x_i) ≤ 0`), `Foundation.CLR`
       strictly softens `K_int` with drift `≤ -(2 η_K / r) K_int < 0`, while integer locks
       (`cos(2π x_i) = 1 > 4/r`) maintain positive equilibrium `K*`;
   (b) Exact dead-bond Gronwall trap `K(t) ≤ ε exp(η_K (1/2 - 2/r) t)` without reset vs. exact
       equilibrium restoration under `R-J23`'s uniform reset `K ← K*`.
6. **`foundation_and_prime_tower_lineage_anchor_rj24`:**
   Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) + `R-X11` log-prime anchor.

## Honest Epistemic Scope
- These theorems establish the exact algebraic, variational, and obstruction structure of compact
  logarithmic prime-base lattices under living `Foundation.CLR`.
- Theorem 3 explicitly formalizes the precision-smoothness barrier; ZERO claim is made of
  polynomial-time classical factorization or breaking cryptographic RSA.
-/

namespace Platonic.PrimeLatticeFactoring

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

/-! ## Definitions: Smooth Factor-Base Products, Lorentzian Log Clash & Living Lattice Capital -/

/-- Positive-exponent part of an integer exponent `z`: `z.toNat` if `0 < z`, else `0`. -/
def posPart (z : ℤ) : ℕ := if 0 < z then z.toNat else 0

/-- Negative-exponent magnitude of an integer exponent `z`: `(-z).toNat` if `z < 0`, else `0`. -/
def negPart (z : ℤ) : ℕ := if z < 0 then (-z).toNat else 0

private lemma posPart_sub_negPart (z : ℤ) :
    (posPart z : ℤ) - (negPart z : ℤ) = z := by
  unfold posPart negPart
  by_cases hpos : 0 < z
  · have hnotneg : ¬ z < 0 := not_lt.mpr (le_of_lt hpos)
    simp only [hpos, hnotneg, ↓reduceIte, Nat.cast_zero, sub_zero]
    exact Int.toNat_of_nonneg (le_of_lt hpos)
  · by_cases hneg : z < 0
    · simp only [hpos, hneg, ↓reduceIte, Nat.cast_zero, zero_sub]
      have hnn : 0 ≤ -z := by omega
      have hto : ((-z).toNat : ℤ) = -z := Int.toNat_of_nonneg hnn
      omega
    · have hz : z = 0 := by omega
      simp [hz]

/-- Positive smooth integer `u(p, e) = ∏ i, p_i^(posPart (e i))`. -/
def smoothPos {k : ℕ} (p : Fin k → ℕ) (e : Fin k → ℤ) : ℕ :=
  ∏ i : Fin k, (p i) ^ (posPart (e i))

/-- Negative smooth integer `v(p, e) = ∏ i, p_i^(negPart (e i))`. -/
def smoothNeg {k : ℕ} (p : Fin k → ℕ) (e : Fin k → ℤ) : ℕ :=
  ∏ i : Fin k, (p i) ^ (negPart (e i))

private lemma smoothPos_pos {k : ℕ} (p : Fin k → ℕ) (hp : ∀ i, 2 ≤ p i) (e : Fin k → ℤ) :
    0 < smoothPos p e := by
  unfold smoothPos
  exact Finset.prod_pos (fun i _ => Nat.pow_pos (by have := hp i; omega))

private lemma smoothNeg_pos {k : ℕ} (p : Fin k → ℕ) (hp : ∀ i, 2 ≤ p i) (e : Fin k → ℤ) :
    0 < smoothNeg p e := by
  unfold smoothNeg
  exact Finset.prod_pos (fun i _ => Nat.pow_pos (by have := hp i; omega))

/-- Logarithmic prime-base clash `δ(p, M, x) = (∑ i, x_i * log p_i) - log M`. -/
def logClash {k : ℕ} (p : Fin k → ℕ) (M : ℕ) (x : Fin k → ℝ) : ℝ :=
  (∑ i : Fin k, x i * Real.log (p i : ℝ)) - Real.log (M : ℝ)

/-- Harmonic integer-quantization alignment `c_int(x) = cos(2π x) ∈ [-1, 1]`. -/
def intAlign (x : ℝ) : ℝ := Real.cos (2 * Real.pi * x)

/-- Smooth bounded Lorentzian log-clash alignment from `R-X11`:
`c_log(σ, δ) = (σ² - δ²) / (σ² + δ²) ∈ (-1, 1]`. -/
def logAlign (σ δ : ℝ) : ℝ := (σ ^ 2 - δ ^ 2) / (σ ^ 2 + δ ^ 2)

/-- Living Prime-Base Lattice Free Coherence Capital (`k` integer-quantization `CLR` channels +
`1` logarithmic-clash `CLR` channel + quadratic norm restraint). -/
def primeLatticeCapital {k : ℕ} (p : Fin k → ℕ) (M : ℕ) (r σ μ : ℝ)
    (x : Fin k → ℝ) (K_int : Fin k → ℝ) (K_log : ℝ) : ℝ :=
  (∑ i : Fin k, (K_int i * intAlign (x i) - clrCost r (K_int i)))
  + (K_log * logAlign σ (logClash p M x) - clrCost r K_log)
  - (μ / 2) * ∑ i : Fin k, (x i) ^ 2

/-- Analytic `x_i` partial gradient of `primeLatticeCapital`. -/
def primeLatticeGradX {k : ℕ} (p : Fin k → ℕ) (M : ℕ) (σ μ : ℝ)
    (x : Fin k → ℝ) (K_int : Fin k → ℝ) (K_log : ℝ) (i : Fin k) : ℝ :=
  let δ := logClash p M x;
  (-(2 * Real.pi) * K_int i * Real.sin (2 * Real.pi * x i))
  - K_log * (4 * σ ^ 2 * δ / (σ ^ 2 + δ ^ 2) ^ 2) * Real.log (p i : ℝ)
  - μ * x i

/-! ## Theorem 1: Logarithmic Prime-Base Clash → Arithmetic Residue & Factor Extraction -/

theorem prime_base_log_clash_to_arithmetic_residue_and_factor_gcd :
    (∀ {k : ℕ} (p : Fin k → ℕ) (_hp : ∀ i, 2 ≤ p i) (M : ℕ) (_hM : 2 ≤ M)
        (e : Fin k → ℤ),
      Real.log (smoothPos p e : ℝ) - Real.log (smoothNeg p e : ℝ) - Real.log (M : ℝ) =
        logClash p M (fun i => (e i : ℝ)))
    ∧
    (∀ {k : ℕ} (p : Fin k → ℕ) (_hp : ∀ i, 2 ≤ p i) (M : ℕ) (_hM : 2 ≤ M)
        (e : Fin k → ℤ) (δ : ℝ) (_hδ : 0 ≤ δ),
      |logClash p M (fun i => (e i : ℝ))| ≤ δ →
        |(smoothPos p e : ℝ) - (smoothNeg p e : ℝ) * (M : ℝ)| ≤
          (smoothNeg p e : ℝ) * (M : ℝ) * (Real.exp δ - 1))
    ∧
    (∀ (M : ℕ) (_hM : 2 ≤ M) (X Y : ℤ),
      (M : ℤ) ∣ (X ^ 2 - Y ^ 2) →
      ¬ ((M : ℤ) ∣ (X - Y)) →
      ¬ ((M : ℤ) ∣ (X + Y)) →
      let d := Nat.gcd (X - Y).natAbs M
      d ∣ M ∧ 1 < d ∧ d < M) := by
  have hlog_id :
      ∀ {k : ℕ} (p : Fin k → ℕ) (_hp : ∀ i, 2 ≤ p i) (M : ℕ) (_hM : 2 ≤ M) (e : Fin k → ℤ),
        Real.log (smoothPos p e : ℝ) - Real.log (smoothNeg p e : ℝ) - Real.log (M : ℝ) =
          logClash p M (fun i => (e i : ℝ)) := by
    intro k p hp M _hM e
    have hlog_pos :
        Real.log (smoothPos p e : ℝ) =
          ∑ i : Fin k, (posPart (e i) : ℝ) * Real.log (p i : ℝ) := by
      unfold smoothPos
      rw [Nat.cast_prod, Real.log_prod]
      · refine Finset.sum_congr rfl fun i _ => ?_
        rw [Nat.cast_pow, Real.log_pow]
      · intro i _
        have hpi : (0 : ℝ) < (p i : ℝ) := Nat.cast_pos.mpr (by have := hp i; omega)
        exact ne_of_gt (by rw [Nat.cast_pow]; exact pow_pos hpi _)
    have hlog_neg :
        Real.log (smoothNeg p e : ℝ) =
          ∑ i : Fin k, (negPart (e i) : ℝ) * Real.log (p i : ℝ) := by
      unfold smoothNeg
      rw [Nat.cast_prod, Real.log_prod]
      · refine Finset.sum_congr rfl fun i _ => ?_
        rw [Nat.cast_pow, Real.log_pow]
      · intro i _
        have hpi : (0 : ℝ) < (p i : ℝ) := Nat.cast_pos.mpr (by have := hp i; omega)
        exact ne_of_gt (by rw [Nat.cast_pow]; exact pow_pos hpi _)
    rw [hlog_pos, hlog_neg, ← Finset.sum_sub_distrib]
    unfold logClash
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hsub : ((posPart (e i) : ℝ) - (negPart (e i) : ℝ)) = (e i : ℝ) := by
      have hz := posPart_sub_negPart (e i)
      exact_mod_cast hz
    rw [← sub_mul, hsub]
  refine ⟨hlog_id, ?_, ?_⟩
  · intro k p hp M hM e δ hδ hbound
    set u : ℝ := (smoothPos p e : ℝ)
    set v : ℝ := (smoothNeg p e : ℝ)
    set m : ℝ := (M : ℝ)
    have hu : 0 < u := Nat.cast_pos.mpr (smoothPos_pos p hp e)
    have hv : 0 < v := Nat.cast_pos.mpr (smoothNeg_pos p hp e)
    have hm : 0 < m := Nat.cast_pos.mpr (by omega)
    have hvm : 0 < v * m := mul_pos hv hm
    have hlog_eq : Real.log (u / (v * m)) = logClash p M (fun i => (e i : ℝ)) := by
      rw [Real.log_div (ne_of_gt hu) (ne_of_gt hvm), Real.log_mul (ne_of_gt hv) (ne_of_gt hm)]
      have h1 := hlog_id p hp M hM e
      dsimp only [u, v, m]
      linarith
    have hlo_hi := abs_le.mp hbound
    rw [abs_le]
    by_cases hge : v * m ≤ u
    · have hratio : u / (v * m) ≤ Real.exp δ := by
        rw [← Real.exp_log (div_pos hu hvm), hlog_eq]
        exact Real.exp_le_exp.mpr hlo_hi.2
      have hmul : u ≤ Real.exp δ * (v * m) := (div_le_iff₀ hvm).mp hratio
      have hnn : 0 ≤ v * m * (Real.exp δ - 1) :=
        mul_nonneg (le_of_lt hvm) (by linarith [Real.one_le_exp hδ])
      constructor <;> linarith
    · push Not at hge
      have hlog_inv : Real.log (v * m / u) = -logClash p M (fun i => (e i : ℝ)) := by
        rw [Real.log_div (ne_of_gt hvm) (ne_of_gt hu), ← hlog_eq,
            Real.log_div (ne_of_gt hu) (ne_of_gt hvm)]
        ring
      have hratio : v * m / u ≤ Real.exp δ := by
        rw [← Real.exp_log (div_pos hvm hu), hlog_inv]
        exact Real.exp_le_exp.mpr (by linarith [hlo_hi.1])
      have hmul : v * m ≤ Real.exp δ * u := (div_le_iff₀ hu).mp hratio
      have hexp_ge : 0 ≤ Real.exp δ - 1 := by linarith [Real.one_le_exp hδ]
      have hdiff : v * m - u ≤ v * m * (Real.exp δ - 1) := by
        have h1 : v * m - u ≤ u * (Real.exp δ - 1) := by linarith
        have h2 : u * (Real.exp δ - 1) ≤ v * m * (Real.exp δ - 1) :=
          mul_le_mul_of_nonneg_right (le_of_lt hge) hexp_ge
        linarith
      have hnn : 0 ≤ v * m * (Real.exp δ - 1) := mul_nonneg (le_of_lt hvm) hexp_ge
      constructor <;> linarith
  · intro M hM X Y hdvd hnot_sub hnot_add
    dsimp only
    set d := Nat.gcd (X - Y).natAbs M
    have hd_dvd_M : d ∣ M := Nat.gcd_dvd_right _ _
    have hd_pos : 0 < d := Nat.gcd_pos_of_pos_right _ (by omega)
    have hd_le_M : d ≤ M := Nat.le_of_dvd (by omega) hd_dvd_M
    have hd_ne_M : d ≠ M := by
      intro hEq
      have hM_dvd : M ∣ (X - Y).natAbs := by
        rw [← hEq]
        exact Nat.gcd_dvd_left _ _
      exact hnot_sub (Int.natCast_dvd.mpr hM_dvd)
    have hd_ne_1 : d ≠ 1 := by
      intro hOne
      have hcop : Nat.Coprime M (X - Y).natAbs := by
        rw [Nat.Coprime, Nat.gcd_comm]
        exact hOne
      have hprod_nat : M ∣ (X - Y).natAbs * (X + Y).natAbs := by
        have hfac : X ^ 2 - Y ^ 2 = (X - Y) * (X + Y) := by ring
        rw [hfac] at hdvd
        have hnat := Int.natCast_dvd.mp hdvd
        rwa [Int.natAbs_mul] at hnat
      have hM_dvd_add : M ∣ (X + Y).natAbs := hcop.dvd_of_dvd_mul_left hprod_nat
      exact hnot_add (Int.natCast_dvd.mpr hM_dvd_add)
    exact ⟨hd_dvd_M, by omega, by omega⟩

/-! ## Theorem 2: `GF(2)` Parity Kernel & Guaranteed Square Congruence -/

theorem gf2_parity_kernel_forces_square_congruence :
    (∀ (m : ℕ) (A : (Fin (m + 1) → ZMod 2) →ₗ[ZMod 2] (Fin m → ZMod 2)),
      ∃ c : Fin (m + 1) → ZMod 2, c ≠ 0 ∧ A c = 0)
    ∧
    (∀ {ι : Type*} (S : Finset ι) (e : ι → ℕ),
      ((∑ j ∈ S, e j : ℕ) : ZMod 2) = 0 →
      ∃ q : ℕ, (∑ j ∈ S, e j) = 2 * q ∧
        ∀ p : ℕ, (∏ j ∈ S, p ^ (e j)) = (p ^ q) ^ 2) := by
  constructor
  · intro m A
    have hdom : Module.finrank (ZMod 2) (Fin (m + 1) → ZMod 2) = m + 1 := by simp
    have hcod : Module.finrank (ZMod 2) (Fin m → ZMod 2) = m := by simp
    have hrk := LinearMap.finrank_range_add_finrank_ker A
    have hrange_le : Module.finrank (ZMod 2) (LinearMap.range A) ≤ m := by
      calc Module.finrank (ZMod 2) (LinearMap.range A)
          ≤ Module.finrank (ZMod 2) (Fin m → ZMod 2) := Submodule.finrank_le _
        _ = m := hcod
    have hker_pos : 0 < Module.finrank (ZMod 2) (LinearMap.ker A) := by omega
    have hnt : Nontrivial (LinearMap.ker A) := Module.finrank_pos_iff.mp hker_pos
    obtain ⟨⟨c, hc_mem⟩, hne⟩ := exists_ne (0 : LinearMap.ker A)
    have hc_ne : c ≠ 0 := by
      intro h0
      apply hne
      exact Subtype.ext h0
    exact ⟨c, hc_ne, LinearMap.mem_ker.mp hc_mem⟩
  · intro ι S e hzero
    have hdvd : 2 ∣ (∑ j ∈ S, e j) := (ZMod.natCast_eq_zero_iff _ 2).mp hzero
    obtain ⟨q, hq⟩ := hdvd
    refine ⟨q, hq, ?_⟩
    intro p
    rw [Finset.prod_pow_eq_pow_sum, hq, mul_comm, pow_mul]

/-! ## Theorem 3: Compact Dimension & Honest Schnorr–Ducas Precision-Smoothness Barrier -/

private lemma two_mul_add_one_lt_two_pow (n : ℕ) (hn : 4 ≤ n) : 2 * n + 1 < 2 ^ n := by
  induction n with
  | zero => omega
  | succ m ih =>
    by_cases hm : 4 ≤ m
    · have h1 := ih hm
      have h2 : 2 < 2 ^ m := by
        have : 16 ≤ 2 ^ m := by
          calc (16 : ℕ) = 2 ^ 4 := by norm_num
            _ ≤ 2 ^ m := Nat.pow_le_pow_right (by norm_num) hm
        omega
      rw [pow_succ]
      omega
    · have hm3 : m = 3 := by omega
      subst hm3
      norm_num

theorem schnorr_precision_smoothness_barrier :
    (∀ (M k : ℕ), 16 ≤ M → k ≤ 2 * Nat.log 2 M → k + 1 < M)
    ∧
    (∀ {k : ℕ} (p : Fin k → ℕ) (_hp : ∀ i, 2 ≤ p i) (M : ℕ) (_hM : 2 ≤ M)
        (e : Fin k → ℤ) (B : ℝ) (_hB : 0 < B),
      (smoothNeg p e : ℝ) * (M : ℝ) < (smoothPos p e : ℝ) →
      (smoothPos p e : ℝ) - (smoothNeg p e : ℝ) * (M : ℝ) ≤ B →
      0 < logClash p M (fun i => (e i : ℝ)) ∧
      logClash p M (fun i => (e i : ℝ)) ≤
        Real.log (1 + B / ((smoothNeg p e : ℝ) * (M : ℝ))) ∧
      Real.log (1 + B / ((smoothNeg p e : ℝ) * (M : ℝ))) ≤
        B / ((smoothNeg p e : ℝ) * (M : ℝ)))
    ∧
    (∀ {k : ℕ} (p : Fin k → ℕ) (_hp : ∀ i, 2 ≤ p i) (e : Fin k → ℤ),
      2 ^ (∑ i : Fin k, negPart (e i)) ≤ smoothNeg p e) := by
  refine ⟨?_, ?_, ?_⟩
  · intro M k hM hk
    have hlog4 : 4 ≤ Nat.log 2 M := by
      have h16 : Nat.log 2 16 ≤ Nat.log 2 M := Nat.log_mono_right hM
      have hval : Nat.log 2 16 = 4 := by decide
      omega
    have hpow_le : 2 ^ Nat.log 2 M ≤ M := Nat.pow_log_le_self 2 (by omega)
    have hlt := two_mul_add_one_lt_two_pow (Nat.log 2 M) hlog4
    omega
  · intro k p hp M hM e B hB hgt hle
    set u : ℝ := (smoothPos p e : ℝ)
    set v : ℝ := (smoothNeg p e : ℝ)
    set m : ℝ := (M : ℝ)
    have hu : 0 < u := Nat.cast_pos.mpr (smoothPos_pos p hp e)
    have hv : 0 < v := Nat.cast_pos.mpr (smoothNeg_pos p hp e)
    have hm : 0 < m := Nat.cast_pos.mpr (by omega)
    have hvm : 0 < v * m := mul_pos hv hm
    have hlog_eq : Real.log (u / (v * m)) = logClash p M (fun i => (e i : ℝ)) := by
      have h1 := prime_base_log_clash_to_arithmetic_residue_and_factor_gcd.1 p hp M hM e
      rw [Real.log_div (ne_of_gt hu) (ne_of_gt hvm), Real.log_mul (ne_of_gt hv) (ne_of_gt hm)]
      dsimp only [u, v, m]
      linarith
    have hgt1 : 1 < u / (v * m) := (one_lt_div hvm).mpr hgt
    have hle1 : u / (v * m) ≤ 1 + B / (v * m) := by
      rw [div_le_iff₀ hvm]
      have : (1 + B / (v * m)) * (v * m) = v * m + B := by field_simp [ne_of_gt hvm]
      linarith
    have hpos_log : 0 < logClash p M (fun i => (e i : ℝ)) := by
      rw [← hlog_eq]
      exact Real.log_pos hgt1
    have hle_log : logClash p M (fun i => (e i : ℝ)) ≤ Real.log (1 + B / (v * m)) := by
      rw [← hlog_eq]
      exact Real.log_le_log (div_pos hu hvm) hle1
    have hlog_lin : Real.log (1 + B / (v * m)) ≤ B / (v * m) := by
      have hpos : 0 < 1 + B / (v * m) := by positivity
      have h := Real.log_le_sub_one_of_pos hpos
      linarith
    exact ⟨hpos_log, hle_log, hlog_lin⟩
  · intro k p hp e
    unfold smoothNeg
    rw [← Finset.prod_pow_eq_pow_sum]
    exact Finset.prod_le_prod' (fun i _ => Nat.pow_le_pow_left (hp i) (negPart (e i)))

/-! ## Theorem 4: Living Prime-Base Lattice `CLR` Ascent & Integer-Quantization Wells -/

private lemma hasDerivAt_logAlign (σ δ : ℝ) (hσ : 0 < σ) :
    HasDerivAt (fun d => logAlign σ d) (-(4 * σ ^ 2 * δ / (σ ^ 2 + δ ^ 2) ^ 2)) δ := by
  unfold logAlign
  have hden : σ ^ 2 + δ ^ 2 ≠ 0 := ne_of_gt (by positivity)
  have hnum : HasDerivAt (fun d => σ ^ 2 - d ^ 2) (0 - 2 * δ) δ := by
    have h1 := hasDerivAt_const δ (σ ^ 2)
    have h2 : HasDerivAt (fun d => d ^ 2) (2 * δ ^ (2 - 1)) δ := hasDerivAt_pow 2 δ
    simpa [pow_one] using h1.fun_sub h2
  have hden_d : HasDerivAt (fun d => σ ^ 2 + d ^ 2) (0 + 2 * δ) δ := by
    have h1 := hasDerivAt_const δ (σ ^ 2)
    have h2 : HasDerivAt (fun d => d ^ 2) (2 * δ ^ (2 - 1)) δ := hasDerivAt_pow 2 δ
    simpa [pow_one] using h1.fun_add h2
  have hq := hnum.fun_div hden_d hden
  convert hq using 1
  field_simp [hden]
  ring

theorem living_prime_lattice_clr_ascent_and_quantization_wells :
    (∀ x : ℝ, -1 ≤ intAlign x ∧ intAlign x ≤ 1 ∧
      (intAlign x = 1 ↔ ∃ n : ℤ, x = n))
    ∧
    (∀ σ δ : ℝ, 0 < σ → -1 < logAlign σ δ ∧ logAlign σ δ ≤ 1 ∧
      (logAlign σ δ = 1 ↔ δ = 0))
    ∧
    (∀ (n : ℤ),
      deriv intAlign (n : ℝ) = 0 ∧
      deriv (deriv intAlign) (n : ℝ) = -(2 * Real.pi) ^ 2 ∧
      intAlign (n : ℝ) - intAlign ((n : ℝ) + (1 / 2 : ℝ)) = 2)
    ∧
    (∀ {k : ℕ} (p : Fin k → ℕ) (M : ℕ) (r σ μ η_x η_K T : ℝ)
        (_hr : 0 < r) (_hσ : 0 < σ) (_hηx : 0 < η_x) (_hηK : 0 < η_K) (_hT : 0 ≤ T)
        (x K_int : ℝ → Fin k → ℝ) (K_log : ℝ → ℝ),
      (∀ i, 0 < K_int 0 i) →
      0 < K_log 0 →
      (∀ t ∈ Set.Icc (0 : ℝ) T, ∀ i,
        HasDerivAt (fun s => x s i)
          (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, ∀ i,
        HasDerivAt (fun s => K_int s i)
          (clrDrift η_K r (intAlign (x t i)) (K_int t i)) t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T,
        HasDerivAt K_log
          (clrDrift η_K r (logAlign σ (logClash p M (x t))) (K_log t)) t) →
      MonotoneOn (fun t => primeLatticeCapital p M r σ μ (x t) (K_int t) (K_log t))
        (Set.Icc 0 T)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    refine ⟨Real.neg_one_le_cos _, Real.cos_le_one _, ?_⟩
    unfold intAlign
    rw [Real.cos_eq_one_iff]
    constructor
    · rintro ⟨n, hn⟩
      refine ⟨n, ?_⟩
      have hpi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
      apply mul_left_cancel₀ hpi
      linarith
    · rintro ⟨n, rfl⟩
      exact ⟨n, by ring⟩
  · intro σ δ hσ
    unfold logAlign
    have hden : 0 < σ ^ 2 + δ ^ 2 := by positivity
    refine ⟨?_, ?_, ?_⟩
    · rw [lt_div_iff₀ hden]
      nlinarith
    · rw [div_le_iff₀ hden]
      nlinarith
    · rw [div_eq_iff (ne_of_gt hden)]
      constructor
      · intro h
        have hsq : δ ^ 2 = 0 := by nlinarith
        exact pow_eq_zero_iff (by norm_num) |>.mp hsq
      · intro h; subst h; ring
  · intro n
    have hderiv1 : ∀ y : ℝ, HasDerivAt intAlign (-(2 * Real.pi) * Real.sin (2 * Real.pi * y)) y := by
      intro y
      unfold intAlign
      have hlin : HasDerivAt (fun z : ℝ => 2 * Real.pi * z) (2 * Real.pi) y := by
        simpa using (hasDerivAt_id y).const_mul (2 * Real.pi)
      have hc := (Real.hasDerivAt_cos (2 * Real.pi * y)).comp y hlin
      convert hc using 1
      ring
    have hfun1 : deriv intAlign = fun y => -(2 * Real.pi) * Real.sin (2 * Real.pi * y) := by
      funext y
      exact (hderiv1 y).deriv
    have hderiv2 : ∀ y : ℝ, HasDerivAt (deriv intAlign)
        (-(2 * Real.pi) ^ 2 * Real.cos (2 * Real.pi * y)) y := by
      intro y
      rw [hfun1]
      have hlin : HasDerivAt (fun z : ℝ => 2 * Real.pi * z) (2 * Real.pi) y := by
        simpa using (hasDerivAt_id y).const_mul (2 * Real.pi)
      have hs := ((Real.hasDerivAt_sin (2 * Real.pi * y)).comp y hlin).const_mul (-(2 * Real.pi))
      convert hs using 1
      ring
    have hsin_n : Real.sin (2 * Real.pi * (n : ℝ)) = 0 := by
      have : 2 * Real.pi * (n : ℝ) = ((2 * n : ℤ) : ℝ) * Real.pi := by push_cast; ring
      rw [this]
      exact Real.sin_int_mul_pi (2 * n)
    have hcos_n : Real.cos (2 * Real.pi * (n : ℝ)) = 1 := by
      have : 2 * Real.pi * (n : ℝ) = (n : ℝ) * (2 * Real.pi) := by ring
      rw [this]
      exact Real.cos_int_mul_two_pi n
    have hcos_half : Real.cos (2 * Real.pi * ((n : ℝ) + (1 / 2 : ℝ))) = -1 := by
      have : 2 * Real.pi * ((n : ℝ) + (1 / 2 : ℝ)) = Real.pi + (n : ℝ) * (2 * Real.pi) := by ring
      rw [this, Real.cos_add_int_mul_two_pi, Real.cos_pi]
    refine ⟨?_, ?_, ?_⟩
    · rw [(hderiv1 (n : ℝ)).deriv, hsin_n, mul_zero]
    · rw [(hderiv2 (n : ℝ)).deriv, hcos_n, mul_one]
    · unfold intAlign
      rw [hcos_n, hcos_half]
      norm_num
  · intro k p M r σ μ η_x η_K T hr hσ hηx hηK _hT x K_int K_log
      hKint0 hKlog0 hdx hdKint hdKlog
    have hKint_pos : ∀ i, ∀ t ∈ Set.Icc (0 : ℝ) T, 0 < K_int t i := by
      intro i t ht
      exact (clr_coupling_pos η_K r T hηK.le
        (fun s => intAlign (x s i)) (fun s => K_int s i)
        (fun s _ => abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩)
        (fun s hs => hdKint s hs i) (hKint0 i) t ht).1
    have hKlog_pos : ∀ t ∈ Set.Icc (0 : ℝ) T, 0 < K_log t := by
      intro t ht
      exact (clr_coupling_pos η_K r T hηK.le
        (fun s => logAlign σ (logClash p M (x s))) K_log
        (fun s _ => by
          have hden : 0 < σ ^ 2 + (logClash p M (x s)) ^ 2 := by positivity
          rw [abs_le]
          constructor
          · unfold logAlign; rw [le_div_iff₀ hden]; nlinarith
          · unfold logAlign; rw [div_le_iff₀ hden]; nlinarith)
        hdKlog hKlog0 t ht).1
    have hF_deriv : ∀ t ∈ Set.Icc (0 : ℝ) T,
        HasDerivAt (fun s => primeLatticeCapital p M r σ μ (x s) (K_int s) (K_log s))
          (η_x * (∑ i : Fin k, (primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) ^ 2)
           + (∑ i : Fin k,
               clrMobility η_K (K_int t i) * (clrCostSlope r (K_int t i) - intAlign (x t i)) ^ 2)
           + clrMobility η_K (K_log t) *
               (clrCostSlope r (K_log t) - logAlign σ (logClash p M (x t))) ^ 2) t := by
      intro t ht
      have hint_term : ∀ i, HasDerivAt
          (fun s => K_int s i * intAlign (x s i) - clrCost r (K_int s i))
          (K_int t i * (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) *
              (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i))
           + clrMobility η_K (K_int t i) * (clrCostSlope r (K_int t i) - intAlign (x t i)) ^ 2) t := by
        intro i
        have hc : HasDerivAt (fun s => intAlign (x s i))
            (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) *
              (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i)) t := by
          unfold intAlign
          have hlin : HasDerivAt (fun s => 2 * Real.pi * x s i)
              (2 * Real.pi * (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i)) t :=
            (hdx t ht i).const_mul (2 * Real.pi)
          have hcos := (Real.hasDerivAt_cos (2 * Real.pi * x t i)).comp t hlin
          convert hcos using 1
          ring
        have hcost : HasDerivAt (fun s => clrCost r (K_int s i))
            (clrCostSlope r (K_int t i) * clrDrift η_K r (intAlign (x t i)) (K_int t i)) t := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (K_int t i) (hKint_pos i t ht)).comp t (hdKint t ht i)
        have hsub := ((hdKint t ht i).fun_mul hc).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r (intAlign (x t i)) (K_int t i)
          (hKint_pos i t ht) hr.ne'
        rw [hmob]; ring
      have hsum_int : HasDerivAt
          (fun s => ∑ i : Fin k, (K_int s i * intAlign (x s i) - clrCost r (K_int s i)))
          (∑ i : Fin k,
            (K_int t i * (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) *
                (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i))
             + clrMobility η_K (K_int t i) * (clrCostSlope r (K_int t i) - intAlign (x t i)) ^ 2)) t :=
        HasDerivAt.fun_sum fun i _ => hint_term i
      have hdelta : HasDerivAt (fun s => logClash p M (x s))
          (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
            Real.log (p i : ℝ)) t := by
        unfold logClash
        have hsum_x : HasDerivAt (fun s => ∑ i : Fin k, x s i * Real.log (p i : ℝ))
            (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
              Real.log (p i : ℝ)) t :=
          HasDerivAt.fun_sum fun i _ => (hdx t ht i).mul_const (Real.log (p i : ℝ))
        simpa using hsum_x.sub_const (Real.log (M : ℝ))
      have hclog : HasDerivAt (fun s => logAlign σ (logClash p M (x s)))
          (-(4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
            (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
              Real.log (p i : ℝ))) t := by
        simpa [Function.comp_def] using
          (hasDerivAt_logAlign σ (logClash p M (x t)) hσ).comp t hdelta
      have hlog_term : HasDerivAt
          (fun s => K_log s * logAlign σ (logClash p M (x s)) - clrCost r (K_log s))
          (K_log t * (-(4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
              (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
                Real.log (p i : ℝ)))
           + clrMobility η_K (K_log t) *
               (clrCostSlope r (K_log t) - logAlign σ (logClash p M (x t))) ^ 2) t := by
        have hcost : HasDerivAt (fun s => clrCost r (K_log s))
            (clrCostSlope r (K_log t) * clrDrift η_K r (logAlign σ (logClash p M (x t))) (K_log t)) t := by
          simpa [Function.comp_def] using
            (clrCost_hasDerivAt r (K_log t) (hKlog_pos t ht)).comp t (hdKlog t ht)
        have hsub := ((hdKlog t ht).fun_mul hclog).fun_sub hcost
        convert hsub using 1
        have hmob := clrDrift_eq_mobility_form η_K r (logAlign σ (logClash p M (x t))) (K_log t)
          (hKlog_pos t ht) hr.ne'
        rw [hmob]; ring
      have hnorm_term : HasDerivAt (fun s => (μ / 2) * ∑ i : Fin k, (x s i) ^ 2)
          ((μ / 2) * ∑ i : Fin k, 2 * x t i *
            (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i)) t := by
        have hsq : ∀ i, HasDerivAt (fun s => (x s i) ^ 2)
            (2 * x t i * (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i)) t := by
          intro i
          have h := (hasDerivAt_pow 2 (x t i)).comp t (hdx t ht i)
          convert h using 1
          ring
        exact (HasDerivAt.fun_sum fun i _ => hsq i).const_mul (μ / 2)
      have htot := (hsum_int.fun_add hlog_term).fun_sub hnorm_term
      have hx_alg :
          η_x * (∑ i : Fin k, (primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) ^ 2) =
          (∑ i : Fin k, K_int t i * (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) *
            (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i))) +
          K_log t * (-(4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
            (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
              Real.log (p i : ℝ))) -
          (μ / 2) * ∑ i : Fin k, 2 * x t i *
            (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) := by
        rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
            ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        set g := primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i
        have hg_def : g =
            (-(2 * Real.pi) * K_int t i * Real.sin (2 * Real.pi * x t i))
            - K_log t * (4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
                Real.log (p i : ℝ)
            - μ * x t i := rfl
        calc η_x * g ^ 2
            = (η_x * g) * g := by ring
          _ = (η_x * g) * ((-(2 * Real.pi) * K_int t i * Real.sin (2 * Real.pi * x t i))
                - K_log t * (4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
                    Real.log (p i : ℝ)
                - μ * x t i) := by rw [hg_def]
          _ = K_int t i * (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) * (η_x * g)) +
              K_log t * (-(4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
                (η_x * g * Real.log (p i : ℝ))) -
              μ / 2 * (2 * x t i * (η_x * g)) := by ring
      have htot' : HasDerivAt
          (fun s => primeLatticeCapital p M r σ μ (x s) (K_int s) (K_log s))
          ((∑ i : Fin k,
              (K_int t i * (-(2 * Real.pi) * Real.sin (2 * Real.pi * x t i) *
                  (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i))
               + clrMobility η_K (K_int t i) * (clrCostSlope r (K_int t i) - intAlign (x t i)) ^ 2))
           + (K_log t * (-(4 * σ ^ 2 * logClash p M (x t) / (σ ^ 2 + logClash p M (x t) ^ 2) ^ 2) *
                (∑ i : Fin k, (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) *
                  Real.log (p i : ℝ)))
              + clrMobility η_K (K_log t) *
                  (clrCostSlope r (K_log t) - logAlign σ (logClash p M (x t))) ^ 2)
           - (μ / 2) * ∑ i : Fin k, 2 * x t i *
               (η_x * primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i)) t := htot
      convert htot' using 1
      rw [Finset.sum_add_distrib]
      linarith [hx_alg]
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T) ?_ ?_ ?_
    · exact fun t ht => (hF_deriv t ht).continuousAt.continuousWithinAt
    · exact fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · intro t ht
      have ht' := interior_subset ht
      rw [(hF_deriv t ht').deriv]
      have h1 : 0 ≤ η_x * ∑ i : Fin k,
          (primeLatticeGradX p M σ μ (x t) (K_int t) (K_log t) i) ^ 2 :=
        mul_nonneg (le_of_lt hηx) (Finset.sum_nonneg fun i _ => sq_nonneg _)
      have h2 : 0 ≤ ∑ i : Fin k,
          clrMobility η_K (K_int t i) * (clrCostSlope r (K_int t i) - intAlign (x t i)) ^ 2 := by
        refine Finset.sum_nonneg fun i _ => mul_nonneg ?_ (sq_nonneg _)
        unfold clrMobility
        exact mul_nonneg hηK.le (div_pos (I1_pos _ (hKint_pos i t ht')) (I0_pos _)).le
      have h3 : 0 ≤ clrMobility η_K (K_log t) *
          (clrCostSlope r (K_log t) - logAlign σ (logClash p M (x t))) ^ 2 := by
        refine mul_nonneg ?_ (sq_nonneg _)
        unfold clrMobility
        exact mul_nonneg hηK.le (div_pos (I1_pos _ (hKlog_pos t ht')) (I0_pos _)).le
      linarith

/-! ## Theorem 5: Autonomous Ridge Softening & Equilibrium-Reset Trap Escape -/

theorem ridge_softening_and_equilibrium_reset_lattice_escape :
    (∀ (r η_K K x : ℝ), 0 < r → 0 < η_K → 0 < K → intAlign x ≤ 0 →
      clrDrift η_K r (intAlign x) K ≤ -(2 * η_K / r) * K ∧
      -(2 * η_K / r) * K < 0)
    ∧
    (∀ (r η_K ε T : ℝ) (c K : ℝ → ℝ),
      4 < r → 0 < η_K → 0 < ε → 0 ≤ T →
      0 < K 0 → K 0 ≤ ε →
      (∀ t ∈ Set.Icc (0 : ℝ) T, c t ≤ 1) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, 0 < K t) →
      (∀ t ∈ Set.Icc (0 : ℝ) T, HasDerivAt K (clrDrift η_K r (c t) (K t)) t) →
      ∀ t ∈ Set.Icc (0 : ℝ) T,
        K t ≤ ε * Real.exp (η_K * (1 / 2 - 2 / r) * t))
    ∧
    (∀ (r η_K Kstar : ℝ), 0 < r → 0 < η_K → 0 < Kstar → R0 Kstar = 2 * Kstar / r →
      clrDrift η_K r 1 Kstar = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro r η_K K x hr hηK hK hc_nonpos
    unfold clrDrift
    have hR0 : 0 < R0 K := div_pos (I1_pos K hK) (I0_pos K)
    have hmul : intAlign x * R0 K ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hc_nonpos (le_of_lt hR0)
    have hle : η_K * (intAlign x * R0 K - 2 * K / r) ≤ -(2 * η_K / r) * K := by
      have h1 : intAlign x * R0 K - 2 * K / r ≤ -(2 * K / r) := by linarith
      have h2 := mul_le_mul_of_nonneg_left h1 (le_of_lt hηK)
      have h3 : η_K * -(2 * K / r) = -(2 * η_K / r) * K := by ring
      linarith
    have hneg : -(2 * η_K / r) * K < 0 := by
      have hpos : 0 < (2 * η_K / r) * K := by positivity
      linarith
    exact ⟨hle, hneg⟩
  · intro r η_K ε T c K hr hηK _hε _hT _hK0pos hK0le hc hKpos hdK t ht
    set α := η_K * (1 / 2 - 2 / r)
    set g : ℝ → ℝ := fun s => K s * Real.exp (-(α * s))
    have hg_deriv : ∀ s ∈ Set.Icc (0 : ℝ) T,
        HasDerivAt g ((clrDrift η_K r (c s) (K s) - α * K s) * Real.exp (-(α * s))) s := by
      intro s hs
      have hexp : HasDerivAt (fun u => Real.exp (-(α * u)))
          ((-α) * Real.exp (-(α * s))) s := by
        have hlin : HasDerivAt (fun u => -(α * u)) (-α) s := by
          have h1 : HasDerivAt (fun u => α * u) α s := by
            simpa using (hasDerivAt_id s).const_mul α
          exact h1.fun_neg
        have h := (Real.hasDerivAt_exp (-(α * s))).comp s hlin
        convert h using 1
        ring
      have hmul := (hdK s hs).fun_mul hexp
      convert hmul using 1
      ring
    have hg_anti : AntitoneOn g (Set.Icc 0 T) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T) ?_ ?_ ?_
      · exact fun s hs => (hg_deriv s hs).continuousAt.continuousWithinAt
      · exact fun s hs => (hg_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
      · intro s hs
        have hs' := interior_subset hs
        rw [(hg_deriv s hs').deriv]
        have hR : R0 (K s) < K s / 2 := R0_lt_half (hKpos s hs')
        have hRpos : 0 < R0 (K s) := div_pos (I1_pos (K s) (hKpos s hs')) (I0_pos (K s))
        have hcR : c s * R0 (K s) ≤ K s / 2 := by
          have h1 : c s * R0 (K s) ≤ 1 * R0 (K s) :=
            mul_le_mul_of_nonneg_right (hc s hs') (le_of_lt hRpos)
          linarith
        have hbr : clrDrift η_K r (c s) (K s) - α * K s ≤ 0 := by
          unfold clrDrift
          have heq : (1 / 2 - 2 / r) * K s = K s / 2 - 2 * K s / r := by ring
          have h1 : c s * R0 (K s) - 2 * K s / r ≤ (1 / 2 - 2 / r) * K s := by linarith
          have h2 := mul_le_mul_of_nonneg_left h1 (le_of_lt hηK)
          dsimp [α]
          linarith
        exact mul_nonpos_of_nonpos_of_nonneg hbr (le_of_lt (Real.exp_pos _))
    have hgt_le_g0 : g t ≤ g 0 := hg_anti (Set.left_mem_Icc.mpr _hT) ht ht.1
    have hg0 : g 0 = K 0 := by simp [g]
    have hK_le : K t ≤ K 0 * Real.exp (α * t) := by
      have hmul := mul_le_mul_of_nonneg_right (by linarith [hgt_le_g0, hg0] : g t ≤ K 0)
        (le_of_lt (Real.exp_pos (α * t)))
      have hcancel : g t * Real.exp (α * t) = K t := by
        dsimp [g]
        rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
      linarith
    have hK0_mul : K 0 * Real.exp (α * t) ≤ ε * Real.exp (α * t) :=
      mul_le_mul_of_nonneg_right hK0le (le_of_lt (Real.exp_pos _))
    linarith
  · intro r η_K Kstar _hr _hηK _hKstar hEq
    unfold clrDrift
    rw [one_mul, hEq, sub_self, mul_zero]

/-! ## Theorem 6: `Foundation` & `R-X11..R-J23` Trunk Lineage Anchor -/

theorem foundation_and_prime_tower_lineage_anchor_rj24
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
    (∀ p : ℕ, 2 ≤ p → Real.exp (Real.log (p : ℝ)) = (p : ℝ)) ∧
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
  refine ⟨R0_lt_half hk_star, hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2, ?_,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩
  intro p hp
  exact Real.exp_log (Nat.cast_pos.mpr (by omega))

end
end Platonic.PrimeLatticeFactoring
