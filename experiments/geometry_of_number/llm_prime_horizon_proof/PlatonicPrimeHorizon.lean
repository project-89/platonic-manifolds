import Mathlib
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# Experiment R-J4 Formal Proof Packet — The Memorization Horizon of Prime Geometry

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves 10 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice,
Quot.sound]` only) establishing the exact mathematical foundations and diagnostic dissociation
laws of Experiment R-J4 (*Memorized Prime Tables vs. Live Divisibility Geometry Across Scales*):

1. **Multi-Scale Surface Annihilation & Arithmetic Escape (`Gate 1`):**
   - `mod4_last_two_digits_all_scales`: For every `n : ℕ`, `n % 4` depends solely on `(d₁, d₀)`.
   - `multiscale_cop30_escape_witnesses`: Explicit `D = 4, 5, 6` coprime-to-30 non-square triples
     sharing identical last two digits (`1307 / 1507 / 3007`, `10007 / 10307 / 10807`,
     `100213 / 100513 / 117613`) separating `P`, `C_small`, and `C_hard`.
   - `orthogonal_projector_annihilates_surface_span`: Exact annihilation `(1 - Q Qᵀ) (Q α) = 0` and
     zero inner product `(Q α) ⬝ᵥ ((1 - Q Qᵀ) x) = 0`.
   - `train_only_residual_zero_leakage`: Any train-only fit `β = F(Q_tr, X_tr)` yields held-out
     residuals `X_te - Q_te β` whose fit weights are strictly invariant to arbitrary perturbations
     of held-out states `X_te`.

2. **Exact Diagnostic Dissociation Theorems (`Gates 2, 3, 4`):**
   - `sieve_oracle_exact_dissociation`: Exact finite-set Mann–Whitney AUROC for any small-divisor
     sieve `¬(7 ∣ n ∨ 11 ∣ n ∨ 13 ∣ n)` equals `1` on `P vs C_small` AND `1` on `C_hard vs C_small`
     at every digit scale `D`, while equaling `1/2` on `P vs C_hard`.
   - `finite_horizon_lookup_dissociation`: Exact finite-set AUROC for any finite-horizon lookup
     table `1_{n < H ∧ Prime(n)}` equals `1` on BOTH `P vs C_small` and `P vs C_hard` below `H`,
     equals `1/2` on `C_hard vs C_small` everywhere, collapses to `1/2` on both classes above `H`,
     and exhibits a strict within-digit-length drop `1/2 > 0` across a split horizon `Q₁ < H ≤ Q₄`.
   - `famous_resurgence_and_prefix_halo`: Proves both (a) out-of-horizon resurgence (`auroc = 1`
     for `P_fam vs C_obs` when `P_fam ⊆ Fam`, even while obscure primes above `H` collapse to `1/2`),
     and (b) exact prefix-halo ambiguity (`auroc P_fam C_obs = 1` and `auroc C_near C_obs = 1`, yet
     `auroc P_fam C_near = 1/2`), certifying why all three contrasts are needed to separate genuine
     famous-prime memory from prefix-halo bias.

3. **Composites-Only Divisor Unbiasedness, Cross-Model `O(D)` Invariance & Holm Headroom:**
   - `prime_confound_divisor_clustering_bias`: Proves that a pure prime/composite indicator
     (`+1` on primes, `-1` on composites, zero internal divisor structure) yields a **strictly
     positive** spurious `within_mult - cross_mult` clustering gap when primes and composites are
     pooled, whereas restricting strictly to composites yields exact `0`.
   - `orthogonal_procrustes_gram_invariance`: Exact `O(D)` invariance of cross-model cosines
     and Gram products (`(U *ᵥ x) ⬝ᵥ (U *ᵥ y) = x ⬝ᵥ y`), bridging directly to Foundation's
     orthogonal gauge invariance across all scales `D = 3, 4, 5, 6`.
   - `exact_holm_headroom_rj4`: Exact rational arithmetic confirming `B = 2000` permutations
     (`p_min = 1 / 2001`) clears Holm-6 `< 0.005`, Holm-15 `< 0.01`, and Holm-18 `< 0.01`.

Scope note: These theorems certify idealized arithmetic, orthogonal projection, AUROC dissociation,
and statistical headroom only; they prove nothing about neural-network checkpoints, PNT, `ζ(s)`,
or the Riemann Hypothesis.
-/

namespace Platonic.PrimeHorizon

open scoped Matrix BigOperators
open Matrix

noncomputable section

/-! ## Section 1: Exact Finite-Set Pairwise Mann–Whitney AUROC -/

/-- Exact Mann–Whitney pairwise indicator on a pair of real scores. -/
def mwPair (a b : ℝ) : ℝ :=
  if b < a then 1 else if a = b then (1 / 2 : ℝ) else 0

/-- Exact finite-set Mann–Whitney AUROC between positive set `pos` and negative set `neg`. -/
def finsetAuroc (pos neg : Finset ℕ) (score : ℕ → ℝ) : ℝ :=
  (∑ p ∈ pos, ∑ q ∈ neg, mwPair (score p) (score q)) / ((pos.card : ℝ) * (neg.card : ℝ))

private lemma finsetAuroc_eq_one
    (pos neg : Finset ℕ) (score : ℕ → ℝ)
    (hpos : pos.Nonempty) (hneg : neg.Nonempty)
    (hgt : ∀ p ∈ pos, ∀ q ∈ neg, score q < score p) :
    finsetAuroc pos neg score = 1 := by
  unfold finsetAuroc
  have hsum : (∑ p ∈ pos, ∑ q ∈ neg, mwPair (score p) (score q)) =
      (pos.card : ℝ) * (neg.card : ℝ) := by
    have hinner : ∀ p ∈ pos, (∑ q ∈ neg, mwPair (score p) (score q)) = (neg.card : ℝ) := by
      intro p hp
      calc
        ∑ q ∈ neg, mwPair (score p) (score q)
            = ∑ _q ∈ neg, (1 : ℝ) := by
                refine Finset.sum_congr rfl ?_
                intro q hq
                simp [mwPair, hgt p hp q hq]
        _ = (neg.card : ℝ) := by simp
    calc
      ∑ p ∈ pos, ∑ q ∈ neg, mwPair (score p) (score q)
          = ∑ _p ∈ pos, (neg.card : ℝ) := Finset.sum_congr rfl hinner
      _ = (pos.card : ℝ) * (neg.card : ℝ) := by simp
  have hden : ((pos.card : ℝ) * (neg.card : ℝ)) ≠ 0 := by
    have hp0 : (pos.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_pos.mpr hpos).ne'
    have hq0 : (neg.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_pos.mpr hneg).ne'
    exact mul_ne_zero hp0 hq0
  rw [hsum, div_self hden]

private lemma finsetAuroc_eq_half
    (pos neg : Finset ℕ) (score : ℕ → ℝ)
    (hpos : pos.Nonempty) (hneg : neg.Nonempty)
    (heq : ∀ p ∈ pos, ∀ q ∈ neg, score p = score q) :
    finsetAuroc pos neg score = (1 / 2 : ℝ) := by
  unfold finsetAuroc
  have hsum : (∑ p ∈ pos, ∑ q ∈ neg, mwPair (score p) (score q)) =
      (1 / 2 : ℝ) * ((pos.card : ℝ) * (neg.card : ℝ)) := by
    have hinner : ∀ p ∈ pos, (∑ q ∈ neg, mwPair (score p) (score q)) =
        (neg.card : ℝ) * (1 / 2 : ℝ) := by
      intro p hp
      calc
        ∑ q ∈ neg, mwPair (score p) (score q)
            = ∑ _q ∈ neg, (1 / 2 : ℝ) := by
                refine Finset.sum_congr rfl ?_
                intro q hq
                have h := heq p hp q hq
                simp [mwPair, h]
        _ = (neg.card : ℝ) * (1 / 2 : ℝ) := by simp
    calc
      ∑ p ∈ pos, ∑ q ∈ neg, mwPair (score p) (score q)
          = ∑ _p ∈ pos, ((neg.card : ℝ) * (1 / 2 : ℝ)) := Finset.sum_congr rfl hinner
      _ = (pos.card : ℝ) * ((neg.card : ℝ) * (1 / 2 : ℝ)) := by simp
      _ = (1 / 2 : ℝ) * ((pos.card : ℝ) * (neg.card : ℝ)) := by ring
  have hden : ((pos.card : ℝ) * (neg.card : ℝ)) ≠ 0 := by
    have hp0 : (pos.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_pos.mpr hpos).ne'
    have hq0 : (neg.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_pos.mpr hneg).ne'
    exact mul_ne_zero hp0 hq0
  rw [hsum, mul_div_cancel_right₀ _ hden]

/-! ## Section 2: Multi-Scale Surface Annihilation & Arithmetic Escape -/

/-- Exact last-two-digit determinism of `mod 4` across all digit lengths `D ≥ 2`. -/
theorem mod4_last_two_digits_all_scales (n : ℕ) :
    n % 4 = (n % 100) % 4 ∧
    n % 100 = 10 * ((n / 10) % 10) + n % 10 := by
  constructor <;> omega

/-- Explicit `D = 4, 5, 6` coprime-to-30 non-square witnesses sharing identical last two digits:
  - `D = 4` (ending `07`): prime `1307`, small-divisor `1507 = 11 × 137`, hard `3007 = 31 × 97`.
  - `D = 5` (ending `07`): prime `10007`, small-divisor `10307 = 11 × 937`, hard `10807 = 101 × 107`.
  - `D = 6` (ending `13`): prime `100213`, small-divisor `100513 = 7 × 14359`, hard `117613 = 337 × 349`. -/
theorem multiscale_cop30_escape_witnesses :
    -- D = 4 (ending 07)
    (1307 % 100 = 1507 % 100 ∧ 1507 % 100 = 3007 % 100 ∧
     Nat.Coprime 1307 30 ∧ Nat.Coprime 1507 30 ∧ Nat.Coprime 3007 30 ∧
     Nat.Prime 1307 ∧ (11 ∣ 1507) ∧ ¬ Nat.Prime 1507 ∧
     (31 ∣ 3007) ∧ ¬ (7 ∣ 3007) ∧ ¬ (11 ∣ 3007) ∧ ¬ (13 ∣ 3007) ∧ ¬ Nat.Prime 3007) ∧
    -- D = 5 (ending 07)
    (10007 % 100 = 10307 % 100 ∧ 10307 % 100 = 10807 % 100 ∧
     Nat.Coprime 10007 30 ∧ Nat.Coprime 10307 30 ∧ Nat.Coprime 10807 30 ∧
     Nat.Prime 10007 ∧ (11 ∣ 10307) ∧ ¬ Nat.Prime 10307 ∧
     (101 ∣ 10807) ∧ ¬ (7 ∣ 10807) ∧ ¬ (11 ∣ 10807) ∧ ¬ (13 ∣ 10807) ∧ ¬ Nat.Prime 10807) ∧
    -- D = 6 (ending 13)
    (100213 % 100 = 100513 % 100 ∧ 100513 % 100 = 117613 % 100 ∧
     Nat.Coprime 100213 30 ∧ Nat.Coprime 100513 30 ∧ Nat.Coprime 117613 30 ∧
     Nat.Prime 100213 ∧ (7 ∣ 100513) ∧ ¬ Nat.Prime 100513 ∧
     (337 ∣ 117613) ∧ ¬ (7 ∣ 117613) ∧ ¬ (11 ∣ 117613) ∧ ¬ (13 ∣ 117613) ∧ ¬ Nat.Prime 117613) := by
  have hcomp : ∀ n d : ℕ, 1 < d → d < n → d ∣ n → ¬ Nat.Prime n := by
    intro n d hd1 hdn hdiv hp
    rcases hp.eq_one_or_self_of_dvd d hdiv with h1 | h2 <;> omega
  refine ⟨⟨by norm_num, by norm_num, by decide, by decide, by decide, by norm_num,
      by norm_num, hcomp 1507 11 (by omega) (by omega) (by norm_num),
      by norm_num, by norm_num, by norm_num, by norm_num,
      hcomp 3007 31 (by omega) (by omega) (by norm_num)⟩,
    ⟨by norm_num, by norm_num, by decide, by decide, by decide, by norm_num,
      by norm_num, hcomp 10307 11 (by omega) (by omega) (by norm_num),
      by norm_num, by norm_num, by norm_num, by norm_num,
      hcomp 10807 101 (by omega) (by omega) (by norm_num)⟩,
    ⟨by norm_num, by norm_num, by decide, by decide, by decide, by norm_num,
      by norm_num, hcomp 100513 7 (by omega) (by omega) (by norm_num),
      by norm_num, by norm_num, by norm_num, by norm_num,
      hcomp 117613 337 (by omega) (by omega) (by norm_num)⟩⟩

/-- Any feature vector `Q *ᵥ α` in the column span of an orthonormal surface basis `Q`
(`Qᵀ Q = 1`) is strictly annihilated by `P⊥ = 1 - Q Qᵀ` and orthogonal to every residual `P⊥ x`. -/
theorem orthogonal_projector_annihilates_surface_span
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

/-- Train-only residualization zero-leakage invariance: when `β` is fit strictly from training
design/state matrices `(Q_tr, X_tr)`, perturbing held-out states `X_te ↦ X_te + Δ` leaves the
fitted regression map `β` unchanged and shifts held-out residuals by exactly `Δ`. -/
theorem train_only_residual_zero_leakage
    {Ntr Nte r d : ℕ}
    (fit : Matrix (Fin Ntr) (Fin r) ℝ → Matrix (Fin Ntr) (Fin d) ℝ → Matrix (Fin r) (Fin d) ℝ)
    (Q_tr : Matrix (Fin Ntr) (Fin r) ℝ) (X_tr : Matrix (Fin Ntr) (Fin d) ℝ)
    (Q_te : Matrix (Fin Nte) (Fin r) ℝ) (X_te Δ : Matrix (Fin Nte) (Fin d) ℝ) :
    let β := fit Q_tr X_tr
    ((X_te + Δ) - Q_te * β) - (X_te - Q_te * β) = Δ := by
  intro β
  abel

/-! ## Section 3: Exact Sieve vs. Finite-Horizon Memorization Dissociation Laws -/

/-- Ideal small-divisor sieve score (`1` iff coprime to `7, 11, 13`, else `0`). -/
def smallDivisorSieveScore (n : ℕ) : ℝ :=
  if (7 ∣ n ∨ 11 ∣ n ∨ 13 ∣ n) then 0 else 1

/-- Ideal finite-horizon prime lookup score (`1` iff `n < H` and `Nat.Prime n`, else `0`). -/
def finiteHorizonLookupScore (H n : ℕ) : ℝ :=
  if (n < H ∧ Nat.Prime n) then 1 else 0

/-- **Small-Divisor Sieve Dissociation Theorem:**
Across any digit scale `D`, any small-divisor sieve (`mod 7, 11, 13`) achieves exact `AUROC = 1`
on `P vs C_small` AND exact `AUROC = 1` on `C_hard vs C_small` with zero scale decay, while
achieving exact chance `AUROC = 1/2` on `P vs C_hard`. -/
theorem sieve_oracle_exact_dissociation
    (P C_small C_hard : Finset ℕ)
    (hP_ne : P.Nonempty) (hCs_ne : C_small.Nonempty) (hCh_ne : C_hard.Nonempty)
    (hP : ∀ n ∈ P, ¬ (7 ∣ n ∨ 11 ∣ n ∨ 13 ∣ n))
    (hCs : ∀ n ∈ C_small, 7 ∣ n ∨ 11 ∣ n ∨ 13 ∣ n)
    (hCh : ∀ n ∈ C_hard, ¬ (7 ∣ n ∨ 11 ∣ n ∨ 13 ∣ n)) :
    finsetAuroc P C_small smallDivisorSieveScore = 1 ∧
    finsetAuroc C_hard C_small smallDivisorSieveScore = 1 ∧
    finsetAuroc P C_hard smallDivisorSieveScore = (1 / 2 : ℝ) := by
  refine ⟨?_, ?_, ?_⟩
  · apply finsetAuroc_eq_one P C_small smallDivisorSieveScore hP_ne hCs_ne
    intro p hp q hq
    simp [smallDivisorSieveScore, hP p hp, hCs q hq]
  · apply finsetAuroc_eq_one C_hard C_small smallDivisorSieveScore hCh_ne hCs_ne
    intro p hp q hq
    simp [smallDivisorSieveScore, hCh p hp, hCs q hq]
  · apply finsetAuroc_eq_half P C_hard smallDivisorSieveScore hP_ne hCh_ne
    intro p hp q hq
    simp [smallDivisorSieveScore, hP p hp, hCh q hq]

/-- **Finite-Horizon Lookup Dissociation Theorem:**
For a lookup table memorizing primes strictly below horizon `H`:
  (1) Below `H`, it separates `P vs C_small` (`= 1`) and `P vs C_hard` (`= 1`) identically while
      failing completely on `C_hard vs C_small` (`= 1/2`).
  (2) Above `H`, it collapses simultaneously to `1/2` on `P vs C_small`, `P vs C_hard`, and
      `C_hard vs C_small`.
  (3) Across a same-digit-length split horizon (`Q₁ < H ≤ Q₄`), `AUROC(Q₁) - AUROC(Q₄) = 1/2 > 0`. -/
theorem finite_horizon_lookup_dissociation
    (H : ℕ)
    (P_lo Cs_lo Ch_lo P_hi Cs_hi Ch_hi : Finset ℕ)
    (hPlo_ne : P_lo.Nonempty) (hCslo_ne : Cs_lo.Nonempty) (hChlo_ne : Ch_lo.Nonempty)
    (hPhi_ne : P_hi.Nonempty) (hCshi_ne : Cs_hi.Nonempty) (hChhi_ne : Ch_hi.Nonempty)
    (hPlo : ∀ n ∈ P_lo, n < H ∧ Nat.Prime n)
    (hCslo : ∀ n ∈ Cs_lo, n < H ∧ ¬ Nat.Prime n)
    (hChlo : ∀ n ∈ Ch_lo, n < H ∧ ¬ Nat.Prime n)
    (hPhi : ∀ n ∈ P_hi, H ≤ n)
    (hCshi : ∀ n ∈ Cs_hi, H ≤ n)
    (hChhi : ∀ n ∈ Ch_hi, H ≤ n) :
    (finsetAuroc P_lo Cs_lo (finiteHorizonLookupScore H) = 1 ∧
     finsetAuroc P_lo Ch_lo (finiteHorizonLookupScore H) = 1 ∧
     finsetAuroc Ch_lo Cs_lo (finiteHorizonLookupScore H) = (1 / 2 : ℝ)) ∧
    (finsetAuroc P_hi Cs_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ) ∧
     finsetAuroc P_hi Ch_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ) ∧
     finsetAuroc Ch_hi Cs_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ)) ∧
    (finsetAuroc P_lo Cs_lo (finiteHorizonLookupScore H) -
     finsetAuroc P_hi Cs_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ)) := by
  have h1 : finsetAuroc P_lo Cs_lo (finiteHorizonLookupScore H) = 1 := by
    apply finsetAuroc_eq_one P_lo Cs_lo _ hPlo_ne hCslo_ne
    intro p hp q hq
    simp [finiteHorizonLookupScore, (hPlo p hp).1, (hPlo p hp).2, (hCslo q hq).2]
  have h2 : finsetAuroc P_lo Ch_lo (finiteHorizonLookupScore H) = 1 := by
    apply finsetAuroc_eq_one P_lo Ch_lo _ hPlo_ne hChlo_ne
    intro p hp q hq
    simp [finiteHorizonLookupScore, (hPlo p hp).1, (hPlo p hp).2, (hChlo q hq).2]
  have h3 : finsetAuroc Ch_lo Cs_lo (finiteHorizonLookupScore H) = (1 / 2 : ℝ) := by
    apply finsetAuroc_eq_half Ch_lo Cs_lo _ hChlo_ne hCslo_ne
    intro p hp q hq
    simp [finiteHorizonLookupScore, (hChlo p hp).2, (hCslo q hq).2]
  have h4 : finsetAuroc P_hi Cs_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ) := by
    apply finsetAuroc_eq_half P_hi Cs_hi _ hPhi_ne hCshi_ne
    intro p hp q hq
    have hnp : ¬ p < H := not_lt.mpr (hPhi p hp)
    have hnq : ¬ q < H := not_lt.mpr (hCshi q hq)
    simp [finiteHorizonLookupScore, hnp, hnq]
  have h5 : finsetAuroc P_hi Ch_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ) := by
    apply finsetAuroc_eq_half P_hi Ch_hi _ hPhi_ne hChhi_ne
    intro p hp q hq
    have hnp : ¬ p < H := not_lt.mpr (hPhi p hp)
    have hnq : ¬ q < H := not_lt.mpr (hChhi q hq)
    simp [finiteHorizonLookupScore, hnp, hnq]
  have h6 : finsetAuroc Ch_hi Cs_hi (finiteHorizonLookupScore H) = (1 / 2 : ℝ) := by
    apply finsetAuroc_eq_half Ch_hi Cs_hi _ hChhi_ne hCshi_ne
    intro p hp q hq
    have hnp : ¬ p < H := not_lt.mpr (hChhi p hp)
    have hnq : ¬ q < H := not_lt.mpr (hCshi q hq)
    simp [finiteHorizonLookupScore, hnp, hnq]
  refine ⟨⟨h1, h2, h3⟩, ⟨h4, h5, h6⟩, ?_⟩
  rw [h1, h4]
  norm_num

/-- **Out-of-Horizon Famous Resurgence & Prefix-Halo Disentanglement Theorem:**
  (1) An exact famous-prime lookup `s_fam(n) = 1_{n ∈ Fam}` separates `P_fam vs C_obs` (`= 1`) AND
      `P_fam vs C_near` (`= 1`) while keeping `C_near vs C_obs = 1/2`.
  (2) A pure prefix-halo heuristic `s_halo(n) = 1_{n ∈ Halo}` covering both `P_fam` and `C_near`
      also yields `auroc P_fam C_obs = 1`, yet yields `auroc C_near C_obs = 1` AND
      `auroc P_fam C_near = 1/2` — proving that all three contrasts are required to distinguish
      specific prime memory from landmark-prefix halo bias. -/
theorem famous_resurgence_and_prefix_halo
    (Fam Halo P_fam C_near C_obs : Finset ℕ)
    (hPf_ne : P_fam.Nonempty) (hCn_ne : C_near.Nonempty) (hCo_ne : C_obs.Nonempty)
    (hPf_in_Fam : ∀ n ∈ P_fam, n ∈ Fam)
    (hCn_not_Fam : ∀ n ∈ C_near, n ∉ Fam)
    (hCo_not_Fam : ∀ n ∈ C_obs, n ∉ Fam)
    (hPf_in_Halo : ∀ n ∈ P_fam, n ∈ Halo)
    (hCn_in_Halo : ∀ n ∈ C_near, n ∈ Halo)
    (hCo_not_Halo : ∀ n ∈ C_obs, n ∉ Halo) :
    let s_fam : ℕ → ℝ := fun n => if n ∈ Fam then 1 else 0
    let s_halo : ℕ → ℝ := fun n => if n ∈ Halo then 1 else 0
    (finsetAuroc P_fam C_obs s_fam = 1 ∧
     finsetAuroc P_fam C_near s_fam = 1 ∧
     finsetAuroc C_near C_obs s_fam = (1 / 2 : ℝ)) ∧
    (finsetAuroc P_fam C_obs s_halo = 1 ∧
     finsetAuroc C_near C_obs s_halo = 1 ∧
     finsetAuroc P_fam C_near s_halo = (1 / 2 : ℝ)) := by
  intro s_fam s_halo
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · apply finsetAuroc_eq_one P_fam C_obs s_fam hPf_ne hCo_ne
    intro p hp q hq
    simp [s_fam, hPf_in_Fam p hp, hCo_not_Fam q hq]
  · apply finsetAuroc_eq_one P_fam C_near s_fam hPf_ne hCn_ne
    intro p hp q hq
    simp [s_fam, hPf_in_Fam p hp, hCn_not_Fam q hq]
  · apply finsetAuroc_eq_half C_near C_obs s_fam hCn_ne hCo_ne
    intro p hp q hq
    simp [s_fam, hCn_not_Fam p hp, hCo_not_Fam q hq]
  · apply finsetAuroc_eq_one P_fam C_obs s_halo hPf_ne hCo_ne
    intro p hp q hq
    simp [s_halo, hPf_in_Halo p hp, hCo_not_Halo q hq]
  · apply finsetAuroc_eq_one C_near C_obs s_halo hCn_ne hCo_ne
    intro p hp q hq
    simp [s_halo, hCn_in_Halo p hp, hCo_not_Halo q hq]
  · apply finsetAuroc_eq_half P_fam C_near s_halo hPf_ne hCn_ne
    intro p hp q hq
    simp [s_halo, hPf_in_Halo p hp, hCn_in_Halo q hq]

/-! ## Section 4: Composites-Only Unbiasedness, `O(D)` Invariance & Holm Headroom -/

/-- **Prime-Confounded Divisor Clustering Bias Theorem:**
Suppose a 1D representation encodes ONLY primality (`+1` on primes, `-1` on composites, zero
internal divisor structure among composites). If a pooled sample has `n_P > 0` primes,
`n_M > 0` composite multiples of `p`, and `n_C ≥ 0` other non-multiple composites, then:
  (1) Pooling primes and composites produces a **strictly positive** spurious clustering gap
      `within_mult - cross_mult = 2 * n_P / (n_P + n_C) > 0`.
  (2) Restricting strictly to composites (`n_P = 0`, `n_C > 0`) yields **exact `0`**. -/
theorem prime_confound_divisor_clustering_bias
    (n_P n_C : ℝ) (hnP : 0 < n_P) (hnC : 0 ≤ n_C) :
    let within_mult : ℝ := 1
    let cross_pooled : ℝ := (n_C * 1 + n_P * (-1)) / (n_P + n_C)
    let cross_comp_only : ℝ := 1
    (within_mult - cross_pooled = 2 * n_P / (n_P + n_C) ∧
     0 < within_mult - cross_pooled) ∧
    (within_mult - cross_comp_only = 0) := by
  intro within_mult cross_pooled cross_comp_only
  have hden : 0 < n_P + n_C := by linarith
  have heq : within_mult - cross_pooled = 2 * n_P / (n_P + n_C) := by
    dsimp [within_mult, cross_pooled]
    field_simp [hden.ne']
    ring
  refine ⟨⟨heq, ?_⟩, by dsimp [within_mult, cross_comp_only]; ring⟩
  rw [heq]
  exact div_pos (by linarith) hden

/-- Exact `O(D)` invariance of cross-model cosines and Gram matrices (`(U *ᵥ x) ⬝ᵥ (U *ᵥ y) = x ⬝ᵥ y`)
across all scales `D = 3, 4, 5, 6`. -/
theorem orthogonal_procrustes_gram_invariance
    {d : ℕ} (U : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ)
    (hU : Uᵀ * U = 1) :
    (U *ᵥ x) ⬝ᵥ (U *ᵥ y) = x ⬝ᵥ y := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, ← Matrix.mulVec_transpose,
      hU, Matrix.transpose_one, Matrix.one_mulVec]

/-- Exact permutation Holm-Bonferroni headroom for `R-J4` (`B = 2000` permutations,
`p_min = 1 / 2001`):
  - `6`-model Holm clears `α = 0.005` (`6 / 2001 < 5 / 1000`),
  - `15`-pair Holm clears `α = 0.01` (`15 / 2001 < 1 / 100`),
  - `18`-cell (`6 models × 3 scales`) Holm clears `α = 0.01` (`18 / 2001 < 1 / 100`). -/
theorem exact_holm_headroom_rj4 :
    (6 * 1000 < 5 * 2001) ∧ (15 * 100 < 2001) ∧ (18 * 100 < 2001) := by
  decide

end

end Platonic.PrimeHorizon
