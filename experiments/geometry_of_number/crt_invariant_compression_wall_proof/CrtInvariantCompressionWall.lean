import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# CRT Invariant-Subspace Spectral Splitting, Archimedean Crack-Healing & Classical Compression Wall
# (`CrtInvariantCompressionWall.lean`, Experiment `R-J16`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) and proves 10
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) establishing the exact representation-theoretic
and model-reduction obstruction laws for Experiment `R-J16`:

1. **`gcd_preserved_under_unit_multiplication`:**
   For `Nat.Coprime a N`, `Nat.gcd ((a * k) % N) N = Nat.gcd k N` (exact Fourier-stratum
   invariance under every invertible dilation).
2. **`crt_four_block_dimension_partition_and_pocket_bound`:**
   For `p1, p2 ≥ 2`, `1 + (p1 - 1) + (p2 - 1) + (p1 - 1)(p2 - 1) = p1 * p2`, and the
   zero-divisor pocket fraction satisfies `0 < ((p1 - 1) + (p2 - 1)) / (p1 * p2) = 1/p1 + 1/p2 - 2/(p1*p2) < 2/s`
   whenever `s ≤ p1, s ≤ p2` (exact `O(1/√N)` shrinkage on balanced composites).
3. **`weyl_fourier_action_and_zero_offblock_leakage`:**
   Exact unitary DFT conjugation of the position-space Weyl operator `W_a = S_N M_a` on `ZMod N`,
   proving `(Fᴴ * W_a * F) k' k = exp(-2πi k'/N)` when `k = a * k'` and `0` otherwise, and
   exact zero off-block matrix leakage `(Fᴴ * H_pure * F) k' k = 0` whenever
   `Nat.gcd k'.val N ≠ Nat.gcd k.val N` for any pure multi-generator chiral Weyl Hamiltonian.
4. **`low_freq_fourier_truncation_wrap_blindness`:**
   Exact Compression Obstruction Theorem #1: whenever `|k|, |k'| ≤ B` and `(a + 1) * B < N`,
   `((k : ZMod N) = (a : ZMod N) * (k' : ZMod N)) ↔ k = a * k'` over `ℤ` (zero modular
   wraparound on the low-frequency Fourier window `{-B..B}`).
5. **`unit_frequency_krylov_pocket_exclusion`:**
   Exact Compression Obstruction Theorem #2: any operator preserving `Nat.gcd k.val N` strata
   traps every Krylov polynomial `∑ c_m M^m ψ` of a unit-frequency seed (`∀ k, ¬Coprime k N → ψ k = 0`)
   strictly inside the unit block with exact zero overlap on all zero-divisor pockets at every depth.
6. **`zero_divisor_spatial_nyquist_wall`:**
   Exact Compression Obstruction Theorem #3: every nonzero zero-divisor Fourier mode
   (`0 < k < p1 * p2`, `p1 ∣ k ∨ p2 ∣ k`) satisfies `min p1 p2 ≤ min k (p1 * p2 - k)`, lying
   strictly above any low-frequency or spatial-block Nyquist cutoff `B < min p1 p2`.
7. **`smooth_potential_fourier_bridge_coupling`:**
   For distinct odd primes `p1, p2 ≥ 3`, the `±1` Fourier shift induced by `cos(2πx/N)` maps
   the zero-divisor mode `p1` to a unit mode (`Coprime (p1 + 1) (p1 * p2) ∨ Coprime (p1 - 1) (p1 * p2)`),
   algebraically explaining why adding a smooth Archimedean potential heals the CRT spectral crack.
8. **`prime_index2_subgroup_coset_split`:**
   For any odd prime `q` and any quadratic-residue unit `a : (ZMod q)ˣ`, multiplication by `a`
   and `a⁻¹` preserves both nonzero squares and non-squares in `ZMod q` (both nonempty), proving
   that proper-subgroup coset splitting produces decoupled blocks even on prime rings.
9. **`metriplectic_jm_component_laws_rj16`:**
   Component `J`-sector norm/energy orthogonality, nonnegative `M`-sector `Foundation.CLR`
   dissipation sum, and exact `r_c = 4` threshold.
10. **`maxwell_coarse_graining_scale_bridge_rj16`:**
    Direct invocation of `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`.
-/

namespace Platonic.CrtInvariantCompressionWall

open scoped BigOperators Function Matrix ComplexConjugate
open Foundation.Bessel
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.FiniteStepAlternatingCoherenceAscent
open Foundation.Rung0.LivingLLGGyrotropicCoherence
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.HankelRealizationEntanglement
open Foundation.Rung0.ContinuousThoughtAndOscillatorRoutingLaws
open Foundation.Rung0.CoherenceCapitalLohe
open Foundation.Rung0.MaxwellMetriplecticCore
open Foundation.Rung0.SpectralFreeCoherenceCapital
open Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws

noncomputable section

/-- Complex `N`-th root of unity character `exp(2πi m / N)`. -/
def zmodChar (N : ℕ) (m : ℤ) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * (m : ℂ) / (N : ℂ))

private lemma zmodChar_add (N : ℕ) (m₁ m₂ : ℤ) :
    zmodChar N (m₁ + m₂) = zmodChar N m₁ * zmodChar N m₂ := by
  unfold zmodChar
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

private lemma zmodChar_neg (N : ℕ) (m : ℤ) :
    zmodChar N (-m) = starRingEnd ℂ (zmodChar N m) := by
  unfold zmodChar
  rw [← Complex.exp_conj]
  congr 1
  simp [Complex.conj_ofReal, map_ofNat]

private lemma zmodChar_periodic (N : ℕ) (hN : N ≠ 0) (m : ℤ) :
    zmodChar N (m + N) = zmodChar N m := by
  rw [zmodChar_add]
  have h1 : zmodChar N (N : ℤ) = 1 := by
    unfold zmodChar
    have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN
    have harg : 2 * Real.pi * Complex.I * ((N : ℤ) : ℂ) / (N : ℂ) = 2 * Real.pi * Complex.I := by
      push_cast
      field_simp [hNc]
    rw [harg]
    exact Complex.exp_two_pi_mul_I
  rw [h1, mul_one]

private lemma zmodChar_mod (N : ℕ) (hN : N ≠ 0) (m : ℕ) :
    zmodChar N ((m % N : ℕ) : ℤ) = zmodChar N (m : ℤ) := by
  have hdiv : (m : ℤ) = ((m % N : ℕ) : ℤ) + (N : ℤ) * ((m / N : ℕ) : ℤ) := by
    have := Nat.mod_add_div m N
    omega
  conv_rhs => rw [hdiv]
  rw [zmodChar_add]
  have hmul : zmodChar N ((N : ℤ) * ((m / N : ℕ) : ℤ)) = 1 := by
    unfold zmodChar
    have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN
    have harg :
        2 * Real.pi * Complex.I * (((N : ℤ) * ((m / N : ℕ) : ℤ) : ℤ) : ℂ) / (N : ℂ) =
        ((m / N : ℕ) : ℂ) * (2 * Real.pi * Complex.I) := by
      rw [Int.cast_mul, Int.cast_natCast, Int.cast_natCast]
      field_simp [hNc]
    rw [harg]
    exact Complex.exp_nat_mul_two_pi_mul_I (m / N)
  rw [hmul, mul_one]

private lemma zmodChar_zmod_add {N : ℕ} [NeZero N] (x y : ZMod N) :
    zmodChar N ((x + y).val : ℤ) = zmodChar N (x.val : ℤ) * zmodChar N (y.val : ℤ) := by
  rw [ZMod.val_add, zmodChar_mod N (NeZero.ne N), Nat.cast_add, zmodChar_add]

private lemma zmodChar_zmod_mul {N : ℕ} [NeZero N] (x y : ZMod N) :
    zmodChar N ((x * y).val : ℤ) = zmodChar N ((x.val * y.val : ℕ) : ℤ) := by
  rw [ZMod.val_mul, zmodChar_mod N (NeZero.ne N)]

private lemma zmodChar_ne_one_of_pos_lt {N m : ℕ} (hm0 : 0 < m) (hmN : m < N) :
    zmodChar N (m : ℤ) ≠ 1 := by
  unfold zmodChar
  intro h
  rw [Complex.exp_eq_one_iff] at h
  rcases h with ⟨n, hn⟩
  have hpi : (2 : ℂ) * Real.pi * Complex.I ≠ 0 := by
    have hp : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
    exact mul_ne_zero (mul_ne_zero two_ne_zero hp) Complex.I_ne_zero
  have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hrat : ((m : ℤ) : ℂ) / (N : ℂ) = (n : ℂ) := by
    apply mul_left_cancel₀ hpi
    calc (2 * Real.pi * Complex.I) * (((m : ℤ) : ℂ) / (N : ℂ))
        = 2 * Real.pi * Complex.I * ((m : ℤ) : ℂ) / (N : ℂ) := by ring
      _ = (n : ℂ) * (2 * Real.pi * Complex.I) := hn
      _ = (2 * Real.pi * Complex.I) * (n : ℂ) := by ring
  have hmn : ((m : ℤ) : ℂ) = (n : ℂ) * (N : ℂ) := (div_eq_iff hNc).mp hrat
  have hmnZ : (m : ℤ) = n * (N : ℤ) := by exact_mod_cast hmn
  have hn_pos : 0 < n := by nlinarith
  have hn_ge1 : 1 ≤ n := by omega
  nlinarith

private lemma zmod_char_sum_eq_zero {N : ℕ} [NeZero N] (m : ZMod N) (hm : m ≠ 0) :
    ∑ x : ZMod N, zmodChar N ((m * x).val : ℤ) = 0 := by
  have hm_pos : 0 < m.val := Nat.pos_of_ne_zero (fun h0 => hm ((ZMod.val_eq_zero m).mp h0))
  have hm_lt : m.val < N := m.val_lt
  have hne1 : zmodChar N (m.val : ℤ) ≠ 1 := zmodChar_ne_one_of_pos_lt hm_pos hm_lt
  let S : ℂ := ∑ x : ZMod N, zmodChar N ((m * x).val : ℤ)
  have hshift : zmodChar N (m.val : ℤ) * S = S := by
    change zmodChar N (m.val : ℤ) * (∑ x : ZMod N, zmodChar N ((m * x).val : ℤ)) =
      ∑ x : ZMod N, zmodChar N ((m * x).val : ℤ)
    rw [Finset.mul_sum]
    have hstep : ∀ x : ZMod N,
        zmodChar N (m.val : ℤ) * zmodChar N ((m * x).val : ℤ) =
        zmodChar N ((m * (x + 1)).val : ℤ) := by
      intro x
      rw [mul_add, mul_one, zmodChar_zmod_add, mul_comm]
    simp_rw [hstep]
    exact Fintype.sum_equiv (Equiv.addRight (1 : ZMod N)) _ _ (fun _ => rfl)
  have hfac : (zmodChar N (m.val : ℤ) - 1) * S = 0 := by linear_combination hshift
  exact (mul_eq_zero.mp hfac).resolve_left (sub_ne_zero.mpr hne1)

/-- Normalized DFT matrix `F_{x, k} = (1 / √N) exp(2πi x k / N)` on `ZMod N`. -/
def dftMatrix (N : ℕ) [NeZero N] : Matrix (ZMod N) (ZMod N) ℂ :=
  fun x k => ((1 : ℂ) / (Real.sqrt N : ℂ)) * zmodChar N ((x * k).val : ℤ)

/-- Position-space Weyl permutation matrix `(W_a)_{x, y} = 1` iff `x = a * y + 1` in `ZMod N`. -/
def weylPermMatrix (N : ℕ) [NeZero N] (a : (ZMod N)ˣ) : Matrix (ZMod N) (ZMod N) ℂ :=
  fun x y => if x = (a : ZMod N) * y + 1 then 1 else 0

/-- Pure multi-generator chiral Weyl Hamiltonian `H_pure = ∑_g (c_g W_{a_g} + conj(c_g) W_{a_g}ᴴ)`. -/
def pureWeylHamiltonian {N G : ℕ} [NeZero N]
    (gens : Fin G → (ZMod N)ˣ) (coeff : Fin G → ℂ) : Matrix (ZMod N) (ZMod N) ℂ :=
  ∑ g : Fin G,
    (coeff g • weylPermMatrix N (gens g) +
      (starRingEnd ℂ (coeff g)) • (weylPermMatrix N (gens g))ᴴ)

/-- Theorem 1: Invertible modular multiplication preserves `Nat.gcd · N` identically, proving
exact invariance of zero-divisor ideals and the unit stratum `ℤ_Nˣ`. -/
theorem gcd_preserved_under_unit_multiplication {N a k : ℕ} (ha : Nat.Coprime a N) :
    Nat.gcd ((a * k) % N) N = Nat.gcd k N := by
  calc Nat.gcd ((a * k) % N) N
      = Nat.gcd N (a * k) := (Nat.gcd_rec N (a * k)).symm
    _ = Nat.gcd (a * k) N := Nat.gcd_comm N (a * k)
    _ = Nat.gcd k N := ha.gcd_mul_left_cancel k

/-- Theorem 2: Exact 4-block CRT dimension partition `1 + (p1 - 1) + (p2 - 1) + (p1 - 1)(p2 - 1) = p1 * p2`
and exact `O(1 / √N)` shrinkage bound on the zero-divisor pocket fraction. -/
theorem crt_four_block_dimension_partition_and_pocket_bound
    {p1 p2 : ℝ} (hp1 : 2 ≤ p1) (hp2 : 2 ≤ p2) :
    1 + (p1 - 1) + (p2 - 1) + (p1 - 1) * (p2 - 1) = p1 * p2 ∧
    ((p1 - 1) + (p2 - 1)) / (p1 * p2) = 1 / p1 + 1 / p2 - 2 / (p1 * p2) ∧
    0 < ((p1 - 1) + (p2 - 1)) / (p1 * p2) ∧
    ((p1 - 1) + (p2 - 1)) / (p1 * p2) < 1 / p1 + 1 / p2 ∧
    (∀ s : ℝ, 0 < s → s ≤ p1 → s ≤ p2 → ((p1 - 1) + (p2 - 1)) / (p1 * p2) < 2 / s) := by
  have hp1_pos : 0 < p1 := by linarith
  have hp2_pos : 0 < p2 := by linarith
  have hprod_pos : 0 < p1 * p2 := mul_pos hp1_pos hp2_pos
  have hid : ((p1 - 1) + (p2 - 1)) / (p1 * p2) = 1 / p1 + 1 / p2 - 2 / (p1 * p2) := by
    field_simp [hp1_pos.ne', hp2_pos.ne']
    ring
  refine ⟨by ring, hid, ?_, ?_, ?_⟩
  · exact div_pos (by linarith) hprod_pos
  · rw [hid]
    have h2 : 0 < 2 / (p1 * p2) := div_pos (by norm_num) hprod_pos
    linarith
  · intro s hs hsp1 hsp2
    have h1 : 1 / p1 ≤ 1 / s := one_div_le_one_div_of_le hs hsp1
    have h2 : 1 / p2 ≤ 1 / s := one_div_le_one_div_of_le hs hsp2
    have h3 : 0 < 2 / (p1 * p2) := div_pos (by norm_num) hprod_pos
    have hsum : 1 / s + 1 / s = 2 / s := by ring
    rw [hid]
    linarith

/-- Theorem 3: Exact unitary DFT conjugation of `W_a = S_N M_a` on `ZMod N` and exact zero
off-block matrix leakage across distinct `Nat.gcd (·.val) N` CRT strata for every pure
multi-generator chiral Weyl Hamiltonian. -/
theorem weyl_fourier_action_and_zero_offblock_leakage
    {N G : ℕ} [NeZero N] (hN : 2 ≤ N)
    (a : (ZMod N)ˣ) (gens : Fin G → (ZMod N)ˣ) (coeff : Fin G → ℂ) :
    (∀ k' k : ZMod N,
      ((dftMatrix N)ᴴ * weylPermMatrix N a * dftMatrix N) k' k =
        if k = (a : ZMod N) * k' then zmodChar N (-(k'.val : ℤ)) else 0) ∧
    (∀ k' k : ZMod N,
      Nat.gcd k'.val N ≠ Nat.gcd k.val N →
      ((dftMatrix N)ᴴ * pureWeylHamiltonian gens coeff * dftMatrix N) k' k = 0) := by
  have hN0 : N ≠ 0 := by omega
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsqrt_sq : ((Real.sqrt N : ℂ) * (Real.sqrt N : ℂ)) = (N : ℂ) := by
    exact_mod_cast Real.mul_self_sqrt hN_pos.le
  have hW_conj : ∀ (u : (ZMod N)ˣ) (k' k : ZMod N),
      ((dftMatrix N)ᴴ * weylPermMatrix N u * dftMatrix N) k' k =
        if k = (u : ZMod N) * k' then zmodChar N (-(k'.val : ℤ)) else 0 := by
    intro u k' k
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, dftMatrix, weylPermMatrix]
    have hinner : ∀ x : ZMod N,
        (∑ y : ZMod N,
          star ((1 : ℂ) / (Real.sqrt N : ℂ) * zmodChar N ((y * k').val : ℤ)) *
            (if y = (u : ZMod N) * x + 1 then (1 : ℂ) else 0)) =
        ((1 : ℂ) / (Real.sqrt N : ℂ)) * zmodChar N (-(((u : ZMod N) * x + 1) * k').val : ℤ) := by
      intro x
      simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      rw [Complex.star_def, map_mul, map_div₀, map_one, Complex.conj_ofReal, ← zmodChar_neg]
    calc ∑ x : ZMod N,
          (∑ y : ZMod N,
            star ((1 : ℂ) / (Real.sqrt N : ℂ) * zmodChar N ((y * k').val : ℤ)) *
              (if y = (u : ZMod N) * x + 1 then (1 : ℂ) else 0)) *
          ((1 : ℂ) / (Real.sqrt N : ℂ) * zmodChar N ((x * k).val : ℤ))
        = ∑ x : ZMod N,
            (((1 : ℂ) / (Real.sqrt N : ℂ)) *
              zmodChar N (-(((u : ZMod N) * x + 1) * k').val : ℤ)) *
            (((1 : ℂ) / (Real.sqrt N : ℂ)) * zmodChar N ((x * k).val : ℤ)) := by
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [hinner x]
      _ = ((1 : ℂ) / (N : ℂ)) * zmodChar N (-(k'.val : ℤ)) *
            ∑ x : ZMod N, zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => ?_
          have hterm :
              zmodChar N (-(((u : ZMod N) * x + 1) * k').val : ℤ) *
                zmodChar N ((x * k).val : ℤ) =
              zmodChar N (-(k'.val : ℤ)) *
                zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ) := by
            have h1 : ((u : ZMod N) * x + 1) * k' = (u : ZMod N) * k' * x + k' := by ring
            have h2 : x * k = (k - (u : ZMod N) * k') * x + (u : ZMod N) * k' * x := by ring
            rw [h1, h2, zmodChar_neg, zmodChar_zmod_add, map_mul, ← zmodChar_neg, ← zmodChar_neg,
                zmodChar_zmod_add]
            have hcancel :
                zmodChar N (-(((u : ZMod N) * k' * x).val : ℤ)) *
                  zmodChar N ((((u : ZMod N) * k' * x).val : ℤ)) = 1 := by
              rw [← zmodChar_add, neg_add_cancel]
              unfold zmodChar
              simp
            calc (zmodChar N (-(((u : ZMod N) * k' * x).val : ℤ)) *
                    zmodChar N (-(k'.val : ℤ))) *
                  (zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ) *
                    zmodChar N (((u : ZMod N) * k' * x).val : ℤ))
                = (zmodChar N (-(((u : ZMod N) * k' * x).val : ℤ)) *
                    zmodChar N (((u : ZMod N) * k' * x).val : ℤ)) *
                  (zmodChar N (-(k'.val : ℤ)) *
                    zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ)) := by ring
              _ = zmodChar N (-(k'.val : ℤ)) *
                    zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ) := by
                  rw [hcancel, one_mul]
          have hinv : ((1 : ℂ) / (Real.sqrt N : ℂ)) * ((1 : ℂ) / (Real.sqrt N : ℂ)) =
              (1 : ℂ) / (N : ℂ) := by
            rw [one_div_mul_one_div, hsqrt_sq]
          calc (((1 : ℂ) / (Real.sqrt N : ℂ)) *
                  zmodChar N (-(((u : ZMod N) * x + 1) * k').val : ℤ)) *
                (((1 : ℂ) / (Real.sqrt N : ℂ)) * zmodChar N ((x * k).val : ℤ))
              = (((1 : ℂ) / (Real.sqrt N : ℂ)) * ((1 : ℂ) / (Real.sqrt N : ℂ))) *
                  (zmodChar N (-(((u : ZMod N) * x + 1) * k').val : ℤ) *
                    zmodChar N ((x * k).val : ℤ)) := by ring
            _ = ((1 : ℂ) / (N : ℂ)) *
                  (zmodChar N (-(k'.val : ℤ)) *
                    zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ)) := by
                  rw [hinv, hterm]
            _ = ((1 : ℂ) / (N : ℂ)) * zmodChar N (-(k'.val : ℤ)) *
                  zmodChar N (((k - (u : ZMod N) * k') * x).val : ℤ) := by ring
      _ = if k = (u : ZMod N) * k' then zmodChar N (-(k'.val : ℤ)) else 0 := by
          by_cases hkk : k = (u : ZMod N) * k'
          · rw [if_pos hkk, hkk, sub_self]
            have hsum : (∑ _x : ZMod N, zmodChar N (((0 : ZMod N) * _x).val : ℤ)) = (N : ℂ) := by
              simp [zmodChar, ZMod.card]
            rw [hsum]
            have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN0
            field_simp [hNc]
          · rw [if_neg hkk]
            have hne : k - (u : ZMod N) * k' ≠ 0 := sub_ne_zero.mpr hkk
            rw [zmod_char_sum_eq_zero _ hne, mul_zero]
  refine ⟨hW_conj a, ?_⟩
  intro k' k hgcd
  have hunit_gcd : ∀ (u : (ZMod N)ˣ) (x : ZMod N),
      Nat.gcd ((u : ZMod N) * x).val N = Nat.gcd x.val N := by
    intro u x
    have hcop : Nat.Coprime (u : ZMod N).val N := ZMod.val_coe_unit_coprime u
    rw [ZMod.val_mul]
    exact gcd_preserved_under_unit_multiplication hcop
  have hne1 : ∀ u : (ZMod N)ˣ, k ≠ (u : ZMod N) * k' := by
    intro u heq
    apply hgcd
    rw [heq, hunit_gcd u k']
  have hne2 : ∀ u : (ZMod N)ˣ, k' ≠ (u : ZMod N) * k := by
    intro u heq
    apply hgcd
    rw [heq, hunit_gcd u k]
  -- Expand DFT conjugation over the finite generator sum
  have hexp :
      (dftMatrix N)ᴴ * pureWeylHamiltonian gens coeff * dftMatrix N =
      ∑ g : Fin G,
        (coeff g • ((dftMatrix N)ᴴ * weylPermMatrix N (gens g) * dftMatrix N) +
         (starRingEnd ℂ (coeff g)) •
           ((dftMatrix N)ᴴ * weylPermMatrix N (gens g) * dftMatrix N)ᴴ) := by
    unfold pureWeylHamiltonian
    rw [Matrix.mul_sum, Matrix.sum_mul]
    refine Finset.sum_congr rfl fun g _ => ?_
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
        Matrix.mul_smul, Matrix.smul_mul]
    congr 2
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
        Matrix.mul_assoc]
  rw [hexp]
  simp only [Matrix.sum_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.conjTranspose_apply,
             smul_eq_mul]
  refine Finset.sum_eq_zero fun g _ => ?_
  rw [hW_conj (gens g) k' k, hW_conj (gens g) k k', if_neg (hne1 (gens g)), if_neg (hne2 (gens g))]
  simp

/-- Theorem 4 (Compression Obstruction #1 — Low-Frequency Fourier Wrap-Blindness):
On the low-frequency Fourier window `|k|, |k'| ≤ B` with `(a + 1) * B < N`, the modular
congruence `(k : ZMod N) = (a : ZMod N) * (k' : ZMod N)` holds if and only if exact integer
equality `k = a * k'` holds over `ℤ` (zero modular wraparound; the compressed graph is
strictly independent of `N` and its factorization). -/
theorem low_freq_fourier_truncation_wrap_blindness
    {N a B : ℕ} {k k' : ℤ}
    (hk : |k| ≤ (B : ℤ)) (hk' : |k'| ≤ (B : ℤ))
    (hwin : (a + 1) * B < N) :
    ((k : ZMod N) = (a : ZMod N) * (k' : ZMod N)) ↔ k = (a : ℤ) * k' := by
  have hcast : ((a : ZMod N) * (k' : ZMod N)) = (((a : ℤ) * k' : ℤ) : ZMod N) := by
    push_cast; rfl
  rw [hcast, ZMod.intCast_eq_intCast_iff_dvd_sub]
  constructor
  · intro hdvd
    have hdiff_bound : |((a : ℤ) * k' - k)| < (N : ℤ) := by
      have habs_a : |(a : ℤ) * k'| ≤ (a : ℤ) * (B : ℤ) := by
        rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
        exact mul_le_mul_of_nonneg_left hk' (Nat.cast_nonneg a)
      have htri : |(a : ℤ) * k' - k| ≤ |(a : ℤ) * k'| + |k| := abs_sub _ _
      have hwinZ : (a : ℤ) * (B : ℤ) + (B : ℤ) < (N : ℤ) := by
        have : ((a + 1) * B : ℤ) < (N : ℤ) := by exact_mod_cast hwin
        linarith
      linarith
    rcases hdvd with ⟨q, hq⟩
    have hq0 : q = 0 := by
      by_contra hqne
      have hq1 : 1 ≤ |q| := Int.one_le_abs hqne
      have hN0 : 0 ≤ (N : ℤ) := Nat.cast_nonneg N
      have hge : (N : ℤ) ≤ |(N : ℤ) * q| := by
        rw [abs_mul, abs_of_nonneg hN0]
        exact le_mul_of_one_le_right hN0 hq1
      rw [← hq] at hge
      linarith
    rw [hq0, mul_zero] at hq
    linarith
  · intro heq
    rw [heq, sub_self]
    exact dvd_zero _

/-- Theorem 5 (Compression Obstruction #2 — Exact Unit-Frequency Krylov Pocket Exclusion):
Any Fourier-basis matrix `M` with zero off-stratum leakage traps every iterate `M^m ψ` and
every Krylov polynomial `∑ c_m M^m ψ` of a unit-frequency seed strictly inside the unit block,
giving exact zero projection onto all zero-divisor pockets at every Krylov depth `L`. -/
theorem unit_frequency_krylov_pocket_exclusion
    {N L : ℕ} [NeZero N] (M : Matrix (ZMod N) (ZMod N) ℂ)
    (hblock : ∀ k' k : ZMod N, Nat.gcd k'.val N ≠ Nat.gcd k.val N → M k' k = 0)
    (ψ : ZMod N → ℂ) (hψ : ∀ k : ZMod N, ¬ Nat.Coprime k.val N → ψ k = 0) :
    (∀ m : ℕ, ∀ k : ZMod N, ¬ Nat.Coprime k.val N →
      ((fun v => M *ᵥ v)^[m] ψ) k = 0) ∧
    (∀ c : Fin L → ℂ, ∀ k : ZMod N, ¬ Nat.Coprime k.val N →
      (∑ m : Fin L, c m • ((fun v => M *ᵥ v)^[m.val] ψ)) k = 0) := by
  have hstep : ∀ v : ZMod N → ℂ, (∀ k : ZMod N, ¬ Nat.Coprime k.val N → v k = 0) →
      ∀ k' : ZMod N, ¬ Nat.Coprime k'.val N → (M *ᵥ v) k' = 0 := by
    intro v hv k' hk'
    simp only [Matrix.mulVec, dotProduct]
    refine Finset.sum_eq_zero fun k _ => ?_
    by_cases hcop : Nat.Coprime k.val N
    · have hne : Nat.gcd k'.val N ≠ Nat.gcd k.val N := by
        intro heq
        apply hk'
        unfold Nat.Coprime at hcop ⊢
        rw [heq, hcop]
      rw [hblock k' k hne, zero_mul]
    · rw [hv k hcop, mul_zero]
  have hiter : ∀ m : ℕ, ∀ k : ZMod N, ¬ Nat.Coprime k.val N →
      ((fun v => M *ᵥ v)^[m] ψ) k = 0 := by
    intro m
    induction m with
    | zero => exact hψ
    | succ m ih =>
      intro k hk
      rw [Function.iterate_succ_apply']
      exact hstep _ ih k hk
  refine ⟨hiter, ?_⟩
  intro c k hk
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_eq_zero fun m _ => ?_
  rw [hiter m.val k hk, mul_zero]

/-- Theorem 6 (Compression Obstruction #3 — Zero-Divisor Spatial Nyquist Wall):
Every nonzero Fourier mode in the zero-divisor pockets (`0 < k < p1 * p2`, `p1 ∣ k ∨ p2 ∣ k`)
has circular frequency distance `min k (p1 * p2 - k) ≥ min p1 p2`, lying strictly above any
low-frequency or coarse-block Nyquist cutoff `B < min p1 p2`. -/
theorem zero_divisor_spatial_nyquist_wall
    {p1 p2 k : ℕ} (hk0 : 0 < k) (hkN : k < p1 * p2) (hdiv : p1 ∣ k ∨ p2 ∣ k) :
    min p1 p2 ≤ k ∧ min p1 p2 ≤ p1 * p2 - k ∧
    (∀ B : ℕ, B < min p1 p2 → B < min k (p1 * p2 - k)) := by
  have hge : ∀ d m : ℕ, d ∣ m → 0 < m → d ≤ m := fun d m hd hm => Nat.le_of_dvd hm hd
  have h1 : min p1 p2 ≤ k := by
    rcases hdiv with h | h
    · exact le_trans (min_le_left p1 p2) (hge p1 k h hk0)
    · exact le_trans (min_le_right p1 p2) (hge p2 k h hk0)
  have h2 : min p1 p2 ≤ p1 * p2 - k := by
    have hrem_pos : 0 < p1 * p2 - k := by omega
    rcases hdiv with h | h
    · have hd : p1 ∣ p1 * p2 - k := Nat.dvd_sub (dvd_mul_right p1 p2) h
      exact le_trans (min_le_left p1 p2) (hge p1 _ hd hrem_pos)
    · have hd : p2 ∣ p1 * p2 - k := Nat.dvd_sub (dvd_mul_left p2 p1) h
      exact le_trans (min_le_right p1 p2) (hge p2 _ hd hrem_pos)
  refine ⟨h1, h2, ?_⟩
  intro B hB
  exact lt_of_lt_of_le hB (le_min h1 h2)

/-- Theorem 7 (Archimedean Crack-Healing Fourier Bridge):
For distinct odd primes `p1, p2 ≥ 3`, shifting the zero-divisor Fourier mode `p1` by `±1`
(as induced by the smooth harmonic potential `cos(2πx/N)`) lands directly in the unit block
`ℤ_{p1*p2}ˣ` on at least one side (`Coprime (p1 + 1) (p1 * p2) ∨ Coprime (p1 - 1) (p1 * p2)`),
coupling the decoupled CRT pockets back into a single chaotic spectrum. -/
theorem smooth_potential_fourier_bridge_coupling
    {p1 p2 : ℕ} (hp1 : Nat.Prime p1) (hp2 : Nat.Prime p2) (h31 : 3 ≤ p1) (h32 : 3 ≤ p2) :
    Nat.Coprime (p1 + 1) p1 ∧ Nat.Coprime (p1 - 1) p1 ∧
    (Nat.Coprime (p1 + 1) (p1 * p2) ∨ Nat.Coprime (p1 - 1) (p1 * p2)) := by
  have hcop_plus1 : Nat.Coprime (p1 + 1) p1 := by
    rw [Nat.coprime_comm]
    exact hp1.coprime_iff_not_dvd.mpr fun hd => by
      have h1 : p1 ∣ 1 := (Nat.dvd_add_right (dvd_refl p1)).mp hd
      have := Nat.le_of_dvd one_pos h1
      omega
  have hcop_minus1 : Nat.Coprime (p1 - 1) p1 := by
    rw [Nat.coprime_comm]
    exact hp1.coprime_iff_not_dvd.mpr fun hd => by
      have hlt : p1 - 1 < p1 := by omega
      have hpos : 0 < p1 - 1 := by omega
      have := Nat.le_of_dvd hpos hd
      omega
  refine ⟨hcop_plus1, hcop_minus1, ?_⟩
  by_cases hd : p2 ∣ (p1 + 1)
  · right
    have hnot : ¬ p2 ∣ (p1 - 1) := by
      intro hd2
      have hsub : p2 ∣ (p1 + 1) - (p1 - 1) := Nat.dvd_sub hd hd2
      have heq : (p1 + 1) - (p1 - 1) = 2 := by omega
      rw [heq] at hsub
      have := Nat.le_of_dvd (by norm_num) hsub
      omega
    have hcop2 : Nat.Coprime (p1 - 1) p2 := (hp2.coprime_iff_not_dvd.mpr hnot).symm
    exact hcop_minus1.mul_right hcop2
  · left
    have hcop2 : Nat.Coprime (p1 + 1) p2 := (hp2.coprime_iff_not_dvd.mpr hd).symm
    exact hcop_plus1.mul_right hcop2

/-- Theorem 8 (Prime Index-2 Subgroup Coset Splitting):
For any odd prime `q` and any quadratic-residue unit `a : (ZMod q)ˣ`, multiplication by `a`
and `a⁻¹` preserves both nonzero squares and non-squares in `ZMod q` (and both sets are
nonempty), proving that proper-subgroup coset splitting yields decoupled blocks even on prime rings. -/
theorem prime_index2_subgroup_coset_split
    {q : ℕ} [Fact (Nat.Prime q)] (hq : q ≠ 2) (a : (ZMod q)ˣ) (ha : IsSquare (a : ZMod q)) :
    (∀ x : ZMod q, IsSquare ((a : ZMod q) * x) ↔ IsSquare x) ∧
    (∀ x : ZMod q, IsSquare (((a⁻¹ : (ZMod q)ˣ) : ZMod q) * x) ↔ IsSquare x) ∧
    (∃ x : ZMod q, x ≠ 0 ∧ IsSquare x) ∧
    (∃ y : ZMod q, y ≠ 0 ∧ ¬ IsSquare y) := by
  have ha_inv : IsSquare (((a⁻¹ : (ZMod q)ˣ) : ZMod q)) := by
    rcases ha with ⟨r, hr⟩
    have hr0 : r ≠ 0 := by
      intro h0
      rw [h0, mul_zero] at hr
      exact a.ne_zero hr
    refine ⟨r⁻¹, ?_⟩
    have hinv : ((a⁻¹ : (ZMod q)ˣ) : ZMod q) = (a : ZMod q)⁻¹ := by
      rw [Units.val_inv_eq_inv_val]
    rw [hinv, hr, mul_inv]
  have hmul_sq : ∀ (u : (ZMod q)ˣ), IsSquare (u : ZMod q) →
      ∀ x : ZMod q, IsSquare ((u : ZMod q) * x) ↔ IsSquare x := by
    intro u hu x
    constructor
    · intro hux
      have hu_inv : IsSquare (((u⁻¹ : (ZMod q)ˣ) : ZMod q)) := by
        rcases hu with ⟨r, hr⟩
        refine ⟨r⁻¹, ?_⟩
        rw [Units.val_inv_eq_inv_val, hr, mul_inv]
      have hprod := hu_inv.mul hux
      have hcancel : (((u⁻¹ : (ZMod q)ˣ) : ZMod q) * ((u : ZMod q) * x)) = x := by
        rw [← mul_assoc]
        have : (((u⁻¹ : (ZMod q)ˣ) : ZMod q) * (u : ZMod q)) = 1 := by
          exact_mod_cast Units.inv_mul u
        rw [this, one_mul]
      rwa [hcancel] at hprod
    · intro hx
      exact hu.mul hx
  refine ⟨hmul_sq a ha, hmul_sq a⁻¹ ha_inv, ⟨1, one_ne_zero, IsSquare.one⟩, ?_⟩
  rcases FiniteField.exists_nonsquare (F := ZMod q) (by
    rw [ZMod.ringChar_zmod_n]
    exact hq) with ⟨y, hy⟩
  refine ⟨y, ?_, hy⟩
  intro hy0
  rw [hy0] at hy
  exact hy IsSquare.zero

/-- Theorem 9: Component laws for the `J + M` metriplectic split (exact `J`-sector norm/energy
orthogonality, nonnegative `M`-sector `Foundation.CLR` dissipation sum, and `r_c = 4` threshold). -/
theorem metriplectic_jm_component_laws_rj16
    {n m : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (hH : Hᴴ = H) (ψ : Fin n → ℂ)
    {η r : ℝ} (hη : 0 < η) (hr_pos : 0 < r) (c K : Fin m → ℝ) (hK : ∀ e, 0 < K e) :
    dotProduct (star ψ) ((-Complex.I) • (H *ᵥ ψ)) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) ψ = 0 ∧
    dotProduct (star ψ) (H *ᵥ ((-Complex.I) • (H *ᵥ ψ))) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) (H *ᵥ ψ) = 0 ∧
    0 ≤ ∑ e : Fin m, η * Foundation.Bessel.R0 (K e) *
      (c e - 2 * K e / (r * Foundation.Bessel.R0 (K e))) ^ 2 ∧
    (r ≤ 4 → ∀ ce k : ℝ, ce ≤ 1 → 0 < k → clrDrift η r ce k < 0) ∧
    (4 < r → ∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r 1 Kstar = 0) := by
  have hH_sym : ∀ u v : Fin n → ℂ, dotProduct (star (H *ᵥ u)) v = dotProduct (star u) (H *ᵥ v) := by
    intro u v
    calc dotProduct (star (H *ᵥ u)) v
        = dotProduct (star u ᵥ* Hᴴ) v := by rw [Matrix.star_mulVec]
      _ = dotProduct (star u ᵥ* H) v := by rw [hH]
      _ = dotProduct (star u) (H *ᵥ v) := (Matrix.dotProduct_mulVec (star u) H v).symm
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [dotProduct_smul, star_smul, smul_dotProduct, hH_sym ψ ψ]
    simp only [smul_eq_mul, star_neg, Complex.star_def, Complex.conj_I, neg_neg]
    ring
  · rw [Matrix.mulVec_smul, dotProduct_smul, star_smul, smul_dotProduct, hH_sym ψ (H *ᵥ ψ)]
    simp only [smul_eq_mul, star_neg, Complex.star_def, Complex.conj_I, neg_neg]
    ring
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (mul_nonneg hη.le (R0_pos_of_pos (K e) (hK e)).le) (sq_nonneg _)
  · intro hr4 ce k hce hk
    have h4r : 1 ≤ 4 / r := (one_le_div hr_pos).mpr hr4
    exact clrDrift_neg_of_le_four_div hη hr_pos (le_trans hce h4r) hk
  · intro hr4
    exact (clr_resting_existsUnique_iff hη hr_pos).mpr ((div_lt_one hr_pos).mpr hr4)

/-- Theorem 10: Direct Maxwell Multi-Scale Equal-Block Bridge
(`Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`). -/
theorem maxwell_coarse_graining_scale_bridge_rj16
    {K M : ℕ} (hK : 0 < K) (hM : 2 ≤ M)
    (r T_spec α η k_intra k_star : ℝ)
    (h u : Fin K → Fin 3 → ℝ) (hu : ∀ c, vecNormSq (u c) = 1)
    (k_macro : Fin (strictPairs K).card → ℝ)
    (hr : 4 < r) (hα : 0 < α) (hη : 0 < η)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    let hM_pos : 0 < M := by omega
    let x_lift : Fin (K * M) → Fin 3 → ℝ := fun i => u (blockOf hM_pos i)
    let hx_lift : ∀ i, vecNormSq (x_lift i) = 1 := fun i => hu (blockOf hM_pos i)
    let h_lift : Fin (K * M) → Fin 3 → ℝ := fun i => h (blockOf hM_pos i)
    let k_lift := liftedBlockK hM_pos k_intra k_macro
    let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
    let lam_bond : ℝ := η * (2 / r - R0')
    let lam_wall : ℝ := 2 * η / r
    let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
    let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
    let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
    participationRatio (gramMatrix x_lift) = participationRatio (gramMatrix u) ∧
    renyi2Entropy (gramDensity x_lift) = renyi2Entropy (gramDensity u) ∧
    s2SpectralFreeCap r0Profile (completeGraph (K * M)) r T_spec h_lift x_lift hx_lift k_lift =
      (∑ e : Fin (strictPairs K).card,
        ((M : ℝ) ^ 2) * (k_macro e * dotProduct (u ((completeGraph K).src e)) (u ((completeGraph K).dst e)) -
          profileCost0 r0Profile r (k_macro e))) +
      (∑ c : Fin K, dotProduct ((M : ℝ) • h c) (u c)) +
      T_spec * Real.log (participationRatio (gramMatrix u)) +
      ((K * (M * (M - 1) / 2) : ℕ) : ℝ) * (k_intra - profileCost0 r0Profile r k_intra) ∧
    (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
      lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hM_pos : 0 < M := by omega
  have hr_pos : 0 < r := by linarith
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hpart1.2.1, hpart1.2.2.1, hpart1.2.2.2.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.CrtInvariantCompressionWall
