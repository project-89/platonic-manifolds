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
# Lean 4 Formal Spine — Experiment `R-J26` (`CrtGaugeFold.lean`)

Frontier #3 of the Compact Polynomial-in-`log M` Classical Factoring Program, written directly onto
our main trunk (`research/faithful-gauge-coherence-capital`) and anchored to `Foundation`
(`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`):
- `R-J16` / `R-J17`: established linear Fourier compression walls and nonlocal Weyl screening on `O(M)` rings;
- `R-J24` (`PrimeLatticeFactoring.lean`): escaped `O(M)` size via compact prime-base lattices and confirmed
  the Schnorr–Ducas precision-smoothness cliff;
- `R-J25` (`BitOscillatorFactoring.lean`): eliminated prime-base smoothness via compact `4n - 5` carry-coupled
  bit oscillators, proved & confirmed clause starvation + `R-J23` reset / dual-sign memory rescue, and verified
  the exponential binary spin-glass barrier;
- `R-J26` (this module): eliminates both prime bases and carry chains, testing compact `O(log M)` nonlinear
  living gauge folds directly on the CRT product manifold `ℤ/Mℤ ≅ ℤ/pℤ × ℤ/qℤ` and proving the exact
  **Blind Multi-Harmonic Coset-Orthogonality Screening Theorem** alongside the positive oracle-gauge
  living `Foundation.CLR` seam-tearing law.

Proves 6 kernel-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only):

1. **`crt_polynomial_decoupling_and_seam_locking`:**
   (a) Exact CRT decoupling for every iterated quadratic polynomial map `x ↦ (x^2 + c) mod (p * q)`
       and modular exponentiation `a^t mod (p * q)`: both projections evolve identically to independent
       maps modulo `p` and modulo `q`;
   (b) Exact invariant CRT `p`-seam locking: once two trajectories agree modulo `p`, they remain
       permanently synchronized modulo `p` for every future iterate `t : ℕ`;
   (c) Exact non-Archimedean `gcd` factor extraction: whenever primes `p ≠ q` satisfy `x % p = y % p`
       and `x % q ≠ y % q`, `Nat.gcd (Int.natAbs ((x : ℤ) - (y : ℤ))) (p * q) = p`.
2. **`blind_multiharmonic_coset_orthogonality_screening`:**
   Exact **Archimedean Blind Multi-Harmonic Screening Theorem** (extending `R-J16`'s linear Nyquist wall
   to ALL blind nonlinear trigonometric/polynomial gauge potentials of bandwidth `< min(p, q)`):
   (a) For every `p, q ≥ 1`, every base residue `x0`, and every integer frequency `ξ : ℤ` with
       `¬ ((q : ℤ) ∣ ξ)` (in particular every `1 ≤ ξ.natAbs < q`), the complex character sum,
       real cosine sum, and real sine sum over the `p`-coset `{x0 + k * p | k ∈ Fin q}` vanish identically;
   (b) Consequently, for EVERY blind multi-harmonic real gauge potential
       `V(x) = a0 + ∑ ξ ∈ S, (a ξ * cos(2π ξ x / (pq)) + b ξ * sin(2π ξ x / (pq)))`
       whose harmonic support `S` satisfies `∀ ξ ∈ S, ¬ ((q : ℤ) ∣ ξ)`, the `p`-coset mean
       `(1 / q) ∑_{k < q} V(x0 + k * p)` equals `a0` identically (zero coset bias!).
3. **`crt_seam_pair_density_and_birthday_barrier`:**
   (a) Exact `p`-seam density bound: for `2 ≤ p`, `2 ≤ q`, the fraction of nonzero residues modulo `p * q`
       that lie on the `p`-seam (`q - 1` out of `p * q - 1`) satisfies `(q - 1) / (p * q - 1) < 1 / p`;
   (b) Compact birthday union bound: with `L` probes satisfying `L * L < p`, `(L * (L - 1) / 2) / p < 1 / 2`;
   (c) Non-tautological compact `O(log M)` dimension separation: `8 ≤ b ∧ 2^(b - 1) ≤ M ∧ L ≤ 2 * b → L < M`.
4. **`living_crt_gauge_fold_free_capital_ascent`:**
   (a) Continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]` with `K > 0`)
       for a compact graph of `L` living `U(1)` gauge oscillators `(θ, K)` under `Foundation.CLR` +
       gauge-folded pairwise coherence `cos(θ_u - θ_v - α_e)`;
   (b) Exact oracle-gauge CRT seam tearing & `R-J23` equilibrium: aligned intra-coset bonds lock at
       `clrDrift η_K r 1 K* = 0`, frustrated cross-coset bonds (`cos ≤ 0`) melt strictly at rate
       `≤ -(2 η_K / r) * K < 0`, and `R-J23` reset `K ← K*` restores exact equilibrium stiffness.
5. **`oracle_harmonic_contrast_vs_blind_screening_separation`:**
   Direct constructive separation on the zero-difference `p`-seam `{k * p | k ∈ Fin q}` (`1 ≤ p, q`):
   the oracle `p`-folded harmonic `ξ = q` achieves exact coset mean `+1`, whereas EVERY blind nonzero
   harmonic `1 ≤ ξ.natAbs < q` achieves exact coset mean `0` — an exact `1 - 0 = 1` separation gap.
6. **`foundation_and_compact_trilogy_anchor_rj26`:**
   Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) + compact `O(log M)` trilogy anchor.

## Honest Epistemic Scope
- These theorems prove the exact algebraic decoupling, Archimedean coset-orthogonality screening wall,
  oracle-vs-blind `1 vs 0` coherence gap, birthday collision density, and living `Foundation.CLR`
  Lyapunov ascent of compact `O(log M)` CRT gauge folds.
- ZERO claim is made of sub-exponential or polynomial-time classical factoring; rather, Theorem 2 proves
  why blind smooth/multi-harmonic classical gauge folds cannot see the CRT seam below bandwidth `min(p, q)`.
-/

namespace Platonic.CrtGaugeFold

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

/-! ## Definitions: Iterated Polynomial Maps, Multi-Harmonic Potentials & Living Gauge Capital -/

/-- Iterated quadratic map `x ↦ (x^2 + c) mod M`. -/
def iterQuad (M c : ℕ) : ℕ → ℕ → ℕ
  | 0, x => x % M
  | t + 1, x => ((iterQuad M c t x) * (iterQuad M c t x) + c) % M

/-- Blind multi-harmonic real gauge potential on `ℤ/Mℤ` supported on frequency set `S : Finset ℤ`. -/
def multiHarmonicPot (M : ℕ) (S : Finset ℤ) (a0 : ℝ) (a b : ℤ → ℝ) (x : ℕ) : ℝ :=
  a0 + ∑ ξ ∈ S,
    (a ξ * Real.cos (2 * Real.pi * (ξ : ℝ) * (x : ℝ) / (M : ℝ)) +
     b ξ * Real.sin (2 * Real.pi * (ξ : ℝ) * (x : ℝ) / (M : ℝ)))

/-- Compact living `U(1)` gauge-folded Free Coherence Capital on `E` edges over `L` oscillators. -/
def gaugeFoldCapital {L E : ℕ} (r : ℝ)
    (src dst : Fin E → Fin L) (alpha : Fin E → ℝ)
    (θ : Fin L → ℝ) (K : Fin E → ℝ) : ℝ :=
  ∑ e : Fin E, (K e * Real.cos (θ (src e) - θ (dst e) - alpha e) - clrCost r (K e))

/-- Edgewise phase gradient contribution on node `i` for the gauge-folded capital. -/
def gaugeNodeGrad {L E : ℕ} (src dst : Fin E → Fin L) (alpha : Fin E → ℝ)
    (θ : Fin L → ℝ) (K : Fin E → ℝ) (i : Fin L) : ℝ :=
  ∑ e : Fin E,
    ((if src e = i then -K e * Real.sin (θ (src e) - θ (dst e) - alpha e) else 0) +
     (if dst e = i then  K e * Real.sin (θ (src e) - θ (dst e) - alpha e) else 0))

/-! ## Helper Lemmas: Modular Reduction, Exact `gcd`, Complex Root-of-Unity Orthogonality -/

private lemma mod_mul_left_mod (p q x : ℕ) : (x % (p * q)) % p = x % p :=
  Nat.mod_mod_of_dvd x (dvd_mul_right p q)

private lemma mod_mul_right_mod (p q x : ℕ) : (x % (p * q)) % q = x % q :=
  Nat.mod_mod_of_dvd x (dvd_mul_left q p)

private lemma iterQuad_mod_left (p q c : ℕ) :
    ∀ (t x : ℕ), (iterQuad (p * q) c t x) % p = iterQuad p (c % p) t (x % p)
  | 0, x => by
    simp only [iterQuad, mod_mul_left_mod, Nat.mod_mod]
  | t + 1, x => by
    have ih := iterQuad_mod_left p q c t x
    simp only [iterQuad]
    rw [mod_mul_left_mod]
    calc (iterQuad (p * q) c t x * iterQuad (p * q) c t x + c) % p
        = ((iterQuad (p * q) c t x * iterQuad (p * q) c t x) % p + c % p) % p := Nat.add_mod _ _ _
      _ = ((iterQuad (p * q) c t x % p * (iterQuad (p * q) c t x % p)) % p + c % p) % p := by
            rw [Nat.mul_mod]
      _ = ((iterQuad p (c % p) t (x % p) * iterQuad p (c % p) t (x % p)) % p + (c % p) % p) % p := by
            rw [ih, Nat.mod_mod]
      _ = (iterQuad p (c % p) t (x % p) * iterQuad p (c % p) t (x % p) + c % p) % p :=
            (Nat.add_mod _ _ _).symm

private lemma iterQuad_mod_right (p q c : ℕ) :
    ∀ (t x : ℕ), (iterQuad (p * q) c t x) % q = iterQuad q (c % q) t (x % q)
  | 0, x => by
    simp only [iterQuad, mod_mul_right_mod, Nat.mod_mod]
  | t + 1, x => by
    have ih := iterQuad_mod_right p q c t x
    simp only [iterQuad]
    rw [mod_mul_right_mod]
    calc (iterQuad (p * q) c t x * iterQuad (p * q) c t x + c) % q
        = ((iterQuad (p * q) c t x * iterQuad (p * q) c t x) % q + c % q) % q := Nat.add_mod _ _ _
      _ = ((iterQuad (p * q) c t x % q * (iterQuad (p * q) c t x % q)) % q + c % q) % q := by
            rw [Nat.mul_mod]
      _ = ((iterQuad q (c % q) t (x % q) * iterQuad q (c % q) t (x % q)) % q + (c % q) % q) % q := by
            rw [ih, Nat.mod_mod]
      _ = (iterQuad q (c % q) t (x % q) * iterQuad q (c % q) t (x % q) + c % q) % q :=
            (Nat.add_mod _ _ _).symm

private lemma dvd_natAbs_sub_iff_mod_eq {d x y : ℕ} :
    d ∣ Int.natAbs ((x : ℤ) - (y : ℤ)) ↔ x % d = y % d := by
  rw [← Int.natCast_dvd]
  constructor
  · intro h
    have hneg : (d : ℤ) ∣ ((y : ℤ) - (x : ℤ)) := by
      have : (y : ℤ) - (x : ℤ) = -((x : ℤ) - (y : ℤ)) := by ring
      rw [this]; exact dvd_neg.mpr h
    have hmod : (x : ℤ) ≡ (y : ℤ) [ZMOD (d : ℤ)] := Int.modEq_iff_dvd.mpr hneg
    exact Int.natCast_modEq_iff.mp hmod
  · intro h
    have hmod : (x : ℤ) ≡ (y : ℤ) [ZMOD (d : ℤ)] := Int.natCast_modEq_iff.mpr h
    have hneg : (d : ℤ) ∣ ((y : ℤ) - (x : ℤ)) := Int.modEq_iff_dvd.mp hmod
    have : (x : ℤ) - (y : ℤ) = -((y : ℤ) - (x : ℤ)) := by ring
    rw [this]; exact dvd_neg.mpr hneg

private lemma gcd_diff_pq_eq_p {p q x y : ℕ}
    (hp : p.Prime) (hq : q.Prime) (hpq : p ≠ q)
    (hxp : x % p = y % p) (hxq : x % q ≠ y % q) :
    Nat.gcd (Int.natAbs ((x : ℤ) - (y : ℤ))) (p * q) = p := by
  set D := Int.natAbs ((x : ℤ) - (y : ℤ))
  have hdp : p ∣ D := dvd_natAbs_sub_iff_mod_eq.mpr hxp
  have hndq : ¬ q ∣ D := fun h => hxq (dvd_natAbs_sub_iff_mod_eq.mp h)
  have hcop_q : Nat.Coprime D q := (hq.coprime_iff_not_dvd.mpr hndq).symm
  have _hp := hp
  have _hpq := hpq
  have hcancel : Nat.gcd D (p * q) = Nat.gcd D p := by
    rw [Nat.gcd_comm, Nat.Coprime.gcd_mul_right_cancel p hcop_q.symm, Nat.gcd_comm]
  rw [hcancel, Nat.gcd_eq_right hdp]

private lemma complex_exp_coset_sum_zero {p q x0 : ℕ} {ξ : ℤ}
    (hp : 1 ≤ p) (hq : 1 ≤ q) (hndvd : ¬ ((q : ℤ) ∣ ξ)) :
    ∑ k : Fin q,
      Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) * ((x0 + k.val * p : ℕ) : ℂ) /
        ((p * q : ℕ) : ℂ)) = 0 := by
  have hpR : (p : ℂ) ≠ 0 := by exact_mod_cast (show p ≠ 0 by omega)
  have hqR : (q : ℂ) ≠ 0 := by exact_mod_cast (show q ≠ 0 by omega)
  set w : ℂ := Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) / (q : ℂ))
  set pref : ℂ := Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) * (x0 : ℂ) / ((p * q : ℕ) : ℂ))
  have hterm : ∀ k : Fin q,
      Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) * ((x0 + k.val * p : ℕ) : ℂ) /
        ((p * q : ℕ) : ℂ)) = pref * w ^ k.val := by
    intro k
    rw [← Complex.exp_nat_mul, ← Complex.exp_add]
    congr 1
    push_cast
    field_simp [hpR, hqR]
  simp_rw [hterm]
  rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun k => w ^ k) q]
  have hw_ne_one : w ≠ 1 := by
    intro hw1
    rw [Complex.exp_eq_one_iff] at hw1
    rcases hw1 with ⟨n, hn⟩
    have hpi : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
      simp [Real.pi_ne_zero, Complex.I_ne_zero]
    have h1 : (2 * Real.pi * Complex.I : ℂ) * ((ξ : ℂ) / (q : ℂ)) =
        (2 * Real.pi * Complex.I : ℂ) * (n : ℂ) := by
      calc (2 * Real.pi * Complex.I : ℂ) * ((ξ : ℂ) / (q : ℂ))
          = 2 * Real.pi * Complex.I * (ξ : ℂ) / (q : ℂ) := by ring
        _ = (n : ℂ) * (2 * Real.pi * Complex.I) := hn
        _ = (2 * Real.pi * Complex.I) * (n : ℂ) := by ring
    have h2 : (ξ : ℂ) / (q : ℂ) = (n : ℂ) := mul_left_cancel₀ hpi h1
    have h3 : (ξ : ℂ) = (n : ℂ) * (q : ℂ) := (div_eq_iff hqR).mp h2
    have h4 : ξ = n * (q : ℤ) := by exact_mod_cast h3
    exact hndvd ⟨n, by linarith⟩
  have hw_pow : w ^ q = 1 := by
    rw [← Complex.exp_nat_mul]
    have harg : (q : ℂ) * (2 * Real.pi * Complex.I * (ξ : ℂ) / (q : ℂ)) =
        (ξ : ℂ) * (2 * Real.pi * Complex.I) := by
      field_simp [hqR]
    rw [harg, Complex.exp_int_mul_two_pi_mul_I]
  rw [geom_sum_eq hw_ne_one, hw_pow, sub_self, zero_div, mul_zero]

private lemma real_cos_sin_coset_sum_zero {p q x0 : ℕ} {ξ : ℤ}
    (hp : 1 ≤ p) (hq : 1 ≤ q) (hndvd : ¬ ((q : ℤ) ∣ ξ)) :
    (∑ k : Fin q, Real.cos (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 0) ∧
    (∑ k : Fin q, Real.sin (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 0) := by
  have hC := complex_exp_coset_sum_zero (x0 := x0) hp hq hndvd
  have hterm : ∀ k : Fin q,
      Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) * ((x0 + k.val * p : ℕ) : ℂ) / ((p * q : ℕ) : ℂ)) =
        (Real.cos (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) : ℂ) +
        (Real.sin (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) : ℂ) * Complex.I := by
    intro k
    have harg : (2 * Real.pi * Complex.I * (ξ : ℂ) * ((x0 + k.val * p : ℕ) : ℂ) / ((p * q : ℕ) : ℂ)) =
        (((2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ) : ℝ) : ℂ) * Complex.I) := by
      push_cast; ring
    rw [harg, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp_rw [hterm] at hC
  constructor
  · have hre := congrArg Complex.re hC
    simp only [Complex.re_sum, Complex.add_re, Complex.ofReal_re, Complex.mul_re,
      Complex.ofReal_im, Complex.I_re, Complex.I_im, mul_zero, zero_mul, sub_zero, add_zero,
      Complex.zero_re] at hre
    exact hre
  · have him := congrArg Complex.im hC
    simp only [Complex.im_sum, Complex.add_im, Complex.ofReal_im, Complex.mul_im,
      Complex.ofReal_re, Complex.I_re, Complex.I_im, mul_one, mul_zero, add_zero, zero_add,
      Complex.zero_im] at him
    exact him

private lemma two_mul_lt_two_pow_sub_one : ∀ b : ℕ, 8 ≤ b → 2 * b < 2 ^ (b - 1) := by
  intro b hb
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hb
  induction k with
  | zero => norm_num
  | succ k ih =>
    have h1 : 2 * (8 + k) < 2 ^ (8 + k - 1) := ih (by omega)
    have h2 : 8 + (k + 1) - 1 = (8 + k - 1) + 1 := by omega
    rw [h2, pow_succ]
    omega

/-! ## Public Theorems (6 Kernel-Checked Declarations) -/

/-- **Theorem 1 (`crt_polynomial_decoupling_and_seam_locking`):**
Exact Chinese Remainder Theorem decoupling of quadratic polynomial dynamics `x ↦ (x^2 + c) mod (p*q)`
and modular exponentiation `a^t mod (p*q)`, exact forward-invariance of the `p`-seam once two probes
agree modulo `p`, and exact non-Archimedean `gcd` extraction of `p` when locked on `p` and split on `q`. -/
theorem crt_polynomial_decoupling_and_seam_locking
    (p q c a : ℕ) (hp : p.Prime) (hq : q.Prime) (hpq : p ≠ q) :
    (∀ t x : ℕ,
      (iterQuad (p * q) c t x) % p = iterQuad p (c % p) t (x % p) ∧
      (iterQuad (p * q) c t x) % q = iterQuad q (c % q) t (x % q) ∧
      (a ^ t % (p * q)) % p = a ^ t % p ∧
      (a ^ t % (p * q)) % q = a ^ t % q) ∧
    (∀ t x y : ℕ, x % p = y % p →
      (iterQuad (p * q) c t x) % p = (iterQuad (p * q) c t y) % p) ∧
    (∀ x y : ℕ, x % p = y % p → x % q ≠ y % q →
      Nat.gcd (Int.natAbs ((x : ℤ) - (y : ℤ))) (p * q) = p) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t x
    exact ⟨iterQuad_mod_left p q c t x, iterQuad_mod_right p q c t x,
      mod_mul_left_mod p q (a ^ t), mod_mul_right_mod p q (a ^ t)⟩
  · intro t x y hxy
    rw [iterQuad_mod_left p q c t x, iterQuad_mod_left p q c t y, hxy]
  · intro x y hxp hxq
    exact gcd_diff_pq_eq_p hp hq hpq hxp hxq

/-- **Theorem 2 (`blind_multiharmonic_coset_orthogonality_screening`):**
**Exact Archimedean Blind Multi-Harmonic Screening Wall.**
For every composite `M = p * q` (`1 ≤ p, q`) and every `p`-coset `{x0 + k * p | k ∈ Fin q}`:
(a) Every complex exponential, real cosine, and real sine mode with frequency `ξ` not divisible by `q`
    (in particular every nonzero mode `1 ≤ ξ.natAbs < q`) sums identically to `0` over the `p`-coset;
(b) Consequently, ANY blind multi-harmonic gauge potential `multiHarmonicPot (p*q) S a0 a b` whose
    harmonics avoid multiples of `q` (e.g. bandwidth `< min(p, q)`) has `p`-coset mean identically
    equal to `a0` — zero average contrast between `p`-seam pairs and the global background. -/
theorem blind_multiharmonic_coset_orthogonality_screening
    (p q x0 : ℕ) (hp : 1 ≤ p) (hq : 1 ≤ q) :
    (∀ ξ : ℤ, ¬ ((q : ℤ) ∣ ξ) →
      (∑ k : Fin q, Complex.exp (2 * Real.pi * Complex.I * (ξ : ℂ) * ((x0 + k.val * p : ℕ) : ℂ) /
        ((p * q : ℕ) : ℂ)) = 0) ∧
      (∑ k : Fin q, Real.cos (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 0) ∧
      (∑ k : Fin q, Real.sin (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 0)) ∧
    (∀ (S : Finset ℤ) (a0 : ℝ) (a b : ℤ → ℝ),
      (∀ ξ ∈ S, ¬ ((q : ℤ) ∣ ξ)) →
      (1 / (q : ℝ)) * ∑ k : Fin q, multiHarmonicPot (p * q) S a0 a b (x0 + k.val * p) = a0) := by
  constructor
  · intro ξ hndvd
    have hcs := real_cos_sin_coset_sum_zero (x0 := x0) hp hq hndvd
    exact ⟨complex_exp_coset_sum_zero (x0 := x0) hp hq hndvd, hcs.1, hcs.2⟩
  · intro S a0 a b hS
    have hq_pos : (q : ℝ) ≠ 0 := by exact_mod_cast (show q ≠ 0 by omega)
    have hsum :
        ∑ k : Fin q, multiHarmonicPot (p * q) S a0 a b (x0 + k.val * p) =
          (q : ℝ) * a0 +
          ∑ ξ ∈ S, ∑ k : Fin q,
            (a ξ * Real.cos (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) +
             b ξ * Real.sin (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ))) := by
      unfold multiHarmonicPot
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        Finset.sum_comm]
    have hzero : ∑ ξ ∈ S, ∑ k : Fin q,
        (a ξ * Real.cos (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) +
         b ξ * Real.sin (2 * Real.pi * (ξ : ℝ) * ((x0 + k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ))) = 0 := by
      apply Finset.sum_eq_zero
      intro ξ hξ
      have hcs := real_cos_sin_coset_sum_zero (x0 := x0) hp hq (hS ξ hξ)
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hcs.1, hcs.2]
      ring
    rw [hsum, hzero, add_zero]
    field_simp [hq_pos]

/-- **Theorem 3 (`crt_seam_pair_density_and_birthday_barrier`):**
Exact combinatorial seam density and birthday barrier on `ℤ/(p*q)ℤ`:
(a) Among all `p*q - 1` nonzero residues modulo `p*q` (`2 ≤ p, q`), the `p`-seam fraction satisfies
    `(q - 1) / (p * q - 1) < 1 / p`;
(b) For any `L` compact probes with `L * L < p`, the union-bound pair hit expectation satisfies
    `(L * (L - 1) / 2 : ℝ) / p < 1 / 2` (quantifying the `Ω(√p) = Ω(M^{1/4})` blind birthday wall);
(c) Non-tautological compact `O(log M)` oscillator count: for every `b ≥ 8`, `2^(b - 1) ≤ M`, and
    `L ≤ 2 * b`, `L < M`. -/
theorem crt_seam_pair_density_and_birthday_barrier
    (p q L b M : ℕ) (hp : 2 ≤ p) (hq : 2 ≤ q) :
    (((q - 1 : ℕ) : ℝ) / ((p * q - 1 : ℕ) : ℝ) < 1 / (p : ℝ)) ∧
    (L * L < p → (((L * (L - 1) / 2 : ℕ) : ℝ) / (p : ℝ) < 1 / 2)) ∧
    (8 ≤ b → 2 ^ (b - 1) ≤ M → L ≤ 2 * b → L < M) := by
  refine ⟨?_, ?_, ?_⟩
  · have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast (show 0 < p by omega)
    have hpq_gt : 1 < p * q := by nlinarith
    have hden_pos : (0 : ℝ) < ((p * q - 1 : ℕ) : ℝ) := by
      exact_mod_cast (show 0 < p * q - 1 by omega)
    rw [div_lt_div_iff₀ hden_pos hp_pos, one_mul]
    have hnat : (q - 1) * p < p * q - 1 := by
      zify [show 1 ≤ q by omega, show 1 ≤ p * q by omega]
      nlinarith
    exact_mod_cast hnat
  · intro hL2
    have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast (show 0 < p by omega)
    rw [div_lt_div_iff₀ hp_pos (by norm_num : (0 : ℝ) < 2), one_mul]
    have h2 : 2 * (L * (L - 1) / 2) ≤ L * (L - 1) := Nat.mul_div_le (L * (L - 1)) 2
    have hle : L * (L - 1) ≤ L * L := Nat.mul_le_mul_left L (Nat.sub_le L 1)
    have hlt : (L * (L - 1) / 2) * 2 < p := by omega
    exact_mod_cast hlt
  · intro hb hM hL
    have hlt := two_mul_lt_two_pow_sub_one b hb
    omega

/-- **Theorem 4 (`living_crt_gauge_fold_free_capital_ascent`):**
(a) Continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]` with `K > 0`)
    for the compact `L`-oscillator living `Foundation.CLR` gauge-folded system `(θ(t), K(t))`;
(b) Exact uncloaked oracle-gauge CRT seam tearing & `R-J23` equilibrium: intra-coset aligned bonds
    (`c = 1`) lock stably at `clrDrift η_K r 1 K* = 0` (`R0 K* = 2 K* / r`), frustrated cross-coset
    bonds (`c ≤ 0`) melt strictly at rate `≤ -(2 η_K / r) * K < 0`, and `R-J23` reset `K ← K*` restores
    exact equilibrium stiffness. -/
theorem living_crt_gauge_fold_free_capital_ascent
    {L E : ℕ} {r η_θ η_K T : ℝ}
    (hr : 4 < r) (hηθ : 0 < η_θ) (hηK : 0 < η_K) (_hT : 0 ≤ T)
    (src dst : Fin E → Fin L) (alpha : Fin E → ℝ)
    (θ : ℝ → Fin L → ℝ) (K : ℝ → Fin E → ℝ)
    (hθ_diff : ∀ t ∈ Set.Icc (0 : ℝ) T, ∀ i : Fin L,
      HasDerivAt (fun s => θ s i) (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) i) t)
    (hK_diff : ∀ t ∈ Set.Icc (0 : ℝ) T, ∀ e : Fin E,
      HasDerivAt (fun s => K s e)
        (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e)) t)
    (hK_pos : ∀ t ∈ Set.Icc (0 : ℝ) T, ∀ e : Fin E, 0 < K t e) :
    MonotoneOn (fun t => gaugeFoldCapital r src dst alpha (θ t) (K t)) (Set.Icc 0 T) ∧
    (∀ Kstar : ℝ, 0 < Kstar → R0 Kstar = 2 * Kstar / r → clrDrift η_K r 1 Kstar = 0) ∧
    (∀ c Kval : ℝ, c ≤ 0 → 0 < Kval →
      clrDrift η_K r c Kval ≤ -(2 * η_K / r) * Kval ∧
      clrDrift η_K r c Kval < 0) := by
  have hr_pos : 0 < r := by linarith
  have hF_deriv : ∀ t ∈ Set.Icc (0 : ℝ) T,
      HasDerivAt (fun s => gaugeFoldCapital r src dst alpha (θ s) (K s))
        (∑ e : Fin E,
          (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) *
              Real.cos (θ t (src e) - θ t (dst e) - alpha e) +
            K t e * (-Real.sin (θ t (src e) - θ t (dst e) - alpha e) *
              (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
               η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e))) -
            (2 / r) * (K t e / R0 (K t e)) *
              clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e))) t := by
    intro t ht
    unfold gaugeFoldCapital
    apply HasDerivAt.fun_sum
    intro e _
    have harg : HasDerivAt (fun s => θ s (src e) - θ s (dst e) - alpha e)
        (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
         η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e)) t :=
      ((hθ_diff t ht (src e)).sub (hθ_diff t ht (dst e))).sub_const (alpha e)
    have hmul := (hK_diff t ht e).mul harg.cos
    have hcost := (clrCost_hasDerivAt r (K t e) (hK_pos t ht e)).comp t (hK_diff t ht e)
    convert hmul.sub hcost using 1
    unfold clrCostSlope
    ring
  refine ⟨?_, ?_, ?_⟩
  · apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    · exact fun t ht => (hF_deriv t ht).continuousAt.continuousWithinAt
    · exact fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · intro t ht
      have ht' : t ∈ Set.Icc (0 : ℝ) T := interior_subset ht
      rw [(hF_deriv t ht').deriv]
      have hsplit :
          (∑ e : Fin E,
            (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) *
                Real.cos (θ t (src e) - θ t (dst e) - alpha e) +
              K t e * (-Real.sin (θ t (src e) - θ t (dst e) - alpha e) *
                (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
                 η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e))) -
              (2 / r) * (K t e / R0 (K t e)) *
                clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e))) =
          (∑ i : Fin L, η_θ * (gaugeNodeGrad src dst alpha (θ t) (K t) i) ^ 2) +
          (∑ e : Fin E,
            (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e)) ^ 2 /
              (η_K * R0 (K t e))) := by
        have hK_part : ∀ e : Fin E,
            clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) *
                Real.cos (θ t (src e) - θ t (dst e) - alpha e) -
              (2 / r) * (K t e / R0 (K t e)) *
                clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) =
            (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e)) ^ 2 /
              (η_K * R0 (K t e)) := by
          intro e
          have hr0 : 0 < R0 (K t e) := div_pos (I1_pos _ (hK_pos t ht' e)) (I0_pos _)
          unfold clrDrift
          field_simp [hηK.ne', hr0.ne', hr_pos.ne']
        have hθ_part :
            (∑ e : Fin E,
              K t e * (-Real.sin (θ t (src e) - θ t (dst e) - alpha e) *
                (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
                 η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e)))) =
            ∑ i : Fin L, η_θ * (gaugeNodeGrad src dst alpha (θ t) (K t) i) ^ 2 := by
          have h1 : ∀ i : Fin L,
              η_θ * (gaugeNodeGrad src dst alpha (θ t) (K t) i) ^ 2 =
              ∑ e : Fin E,
                (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) i) *
                  ((if src e = i then -K t e * Real.sin (θ t (src e) - θ t (dst e) - alpha e) else 0) +
                   (if dst e = i then  K t e * Real.sin (θ t (src e) - θ t (dst e) - alpha e) else 0)) := by
            intro i
            rw [← Finset.mul_sum]
            unfold gaugeNodeGrad
            ring
          simp_rw [h1]
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro e _
          simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero,
            Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
          ring
        calc (∑ e : Fin E,
              (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) *
                  Real.cos (θ t (src e) - θ t (dst e) - alpha e) +
                K t e * (-Real.sin (θ t (src e) - θ t (dst e) - alpha e) *
                  (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
                   η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e))) -
                (2 / r) * (K t e / R0 (K t e)) *
                  clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e)))
            = (∑ e : Fin E,
                K t e * (-Real.sin (θ t (src e) - θ t (dst e) - alpha e) *
                  (η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (src e) -
                   η_θ * gaugeNodeGrad src dst alpha (θ t) (K t) (dst e)))) +
              (∑ e : Fin E,
                (clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e) *
                    Real.cos (θ t (src e) - θ t (dst e) - alpha e) -
                  (2 / r) * (K t e / R0 (K t e)) *
                    clrDrift η_K r (Real.cos (θ t (src e) - θ t (dst e) - alpha e)) (K t e))) := by
              rw [← Finset.sum_add_distrib]
              apply Finset.sum_congr rfl
              intro e _; ring
          _ = _ := by
              rw [hθ_part]
              congr 1
              apply Finset.sum_congr rfl
              intro e _; exact hK_part e
      rw [hsplit]
      apply add_nonneg
      · exact Finset.sum_nonneg fun i _ => mul_nonneg hηθ.le (sq_nonneg _)
      · exact Finset.sum_nonneg fun e _ =>
          div_nonneg (sq_nonneg _) (mul_nonneg hηK.le (div_pos (I1_pos _ (hK_pos t ht' e)) (I0_pos _)).le)
  · intro Kstar _hKstar hEq
    unfold clrDrift
    rw [one_mul, hEq, sub_self, mul_zero]
  · intro c Kval hc hKval
    have hr0_pos : 0 < R0 Kval := div_pos (I1_pos Kval hKval) (I0_pos Kval)
    have hterm : c * R0 Kval ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hc hr0_pos.le
    have hle : clrDrift η_K r c Kval ≤ -(2 * η_K / r) * Kval := by
      unfold clrDrift
      have h1 : c * R0 Kval - 2 * Kval / r ≤ -(2 * Kval / r) := by linarith
      have h2 := mul_le_mul_of_nonneg_left h1 hηK.le
      have h3 : η_K * -(2 * Kval / r) = -(2 * η_K / r) * Kval := by ring
      linarith
    have hneg : -(2 * η_K / r) * Kval < 0 := by
      have hpos : 0 < (2 * η_K / r) * Kval := by positivity
      linarith
    exact ⟨hle, lt_of_le_of_lt hle hneg⟩

/-- **Theorem 5 (`oracle_harmonic_contrast_vs_blind_screening_separation`):**
Direct constructive `1 vs 0` separation on the `p`-seam `{k * p | k ∈ Fin q}` (`1 ≤ p, q`):
the oracle `p`-folded harmonic `ξ = q` yields exact coset coherence `+1`, whereas EVERY blind nonzero
harmonic `1 ≤ ξ.natAbs < q` yields exact coset coherence `0`. -/
theorem oracle_harmonic_contrast_vs_blind_screening_separation
    (p q : ℕ) (hp : 1 ≤ p) (hq : 1 ≤ q) :
    ((1 / (q : ℝ)) * ∑ k : Fin q,
        Real.cos (2 * Real.pi * (q : ℝ) * ((k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 1) ∧
    (∀ ξ : ℤ, 1 ≤ ξ.natAbs → ξ.natAbs < q →
      (1 / (q : ℝ)) * ∑ k : Fin q,
        Real.cos (2 * Real.pi * (ξ : ℝ) * ((k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 0) := by
  have hp_ne : (p : ℝ) ≠ 0 := by exact_mod_cast (show p ≠ 0 by omega)
  have hq_ne : (q : ℝ) ≠ 0 := by exact_mod_cast (show q ≠ 0 by omega)
  constructor
  · have hcos1 : ∀ k : Fin q,
        Real.cos (2 * Real.pi * (q : ℝ) * ((k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ)) = 1 := by
      intro k
      have harg : 2 * Real.pi * (q : ℝ) * ((k.val * p : ℕ) : ℝ) / ((p * q : ℕ) : ℝ) =
          (k.val : ℝ) * (2 * Real.pi) := by
        push_cast
        field_simp [hp_ne, hq_ne]
      rw [harg, Real.cos_nat_mul_two_pi]
    simp_rw [hcos1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    field_simp [hq_ne]
  · intro ξ hpos hlt
    have hndvd : ¬ ((q : ℤ) ∣ ξ) := by
      intro ⟨m, hm⟩
      have habs : ξ.natAbs = q * m.natAbs := by
        have := congrArg Int.natAbs hm
        simpa [Int.natAbs_mul] using this
      have hm_pos : 1 ≤ m.natAbs := by
        by_contra h0
        have hm0 : m.natAbs = 0 := by omega
        rw [hm0, mul_zero] at habs
        omega
      have hge : q ≤ ξ.natAbs := by nlinarith
      omega
    have h0 := (real_cos_sin_coset_sum_zero (x0 := 0) hp hq hndvd).1
    have hsimp : ∀ k : Fin q, ((0 + k.val * p : ℕ) : ℝ) = ((k.val * p : ℕ) : ℝ) := by
      intro k; simp
    simp_rw [hsimp] at h0
    rw [h0, mul_zero]

/-- **Theorem 6 (`foundation_and_compact_trilogy_anchor_rj26`):**
Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) + compact `O(log M)` probe-count
lineage anchor tying `R-J26` directly onto the unified `JointCoherenceAscent`, `Kirchhoff`,
`CliffordCLR`, and `MaxwellOrganogenesisAndScaleLaws` trunk. -/
theorem foundation_and_compact_trilogy_anchor_rj26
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
    (∀ bits : ℕ, 8 ≤ bits → 2 * bits < 2 ^ (bits - 1)) ∧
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
    fun bits hbits => two_mul_lt_two_pow_sub_one bits hbits,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.CrtGaugeFold
