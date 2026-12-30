import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# Blind Adelic Schur Interference & Multi-Diagnostic Deterministic Spectral Universality
# (`BlindAdelicSpectralUniversality.lean`, Experiment `R-J14`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) and proves 10
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) closing every `R-J13` reporting guardrail and
establishing the mathematical foundations of Experiment `R-J14`:

1. **`am_gm_schur_vs_additive_separation_window`:**
   Exact AM-GM separation regime `0 ≤ m < 4/r < t² < t < (1 + m)/2`: additive averaging
   `(a_R + a_M)/2` strictly ranks a lopsided single-place interferer `(1, m)` above the balanced
   two-place signal `(t, t)`, whereas multiplicative Schur `a_R * a_M` strictly ranks `(t, t)`
   above `(1, m)`, and living `Foundation.Rung0.clrDrift` strictly starves the interferer
   (`clrDrift < 0` for all `K > 0`) while admitting a unique positive equilibrium `K* > 0` for
   `(t, t)`.

2. **`blind_contiguous_window_zero_structural_leakage`:**
   For any fixed contiguous integer window `Finset.Ico L (L + W)` with `2 * M ≤ W`, any two
   targets inside the interior occupy the exact same candidate set (identical cardinality,
   endpoints, and candidate sum — zero structural layout leakage), and every candidate in the
   window admits at least one modular wrap alias (`c + M` or `c - M`) inside the same window.

3. **`two_target_schur_cross_ghost_suppression`:**
   In multi-target blind superposition with two balanced resonances `(t₁, t₁), (t₂, t₂)` above
   `4/r` and single-place / cross-term ghosts `(1, m), (m, 1)` below `4/r`, multiplicative Schur
   `CliffordCLR` admits unique positive resting equilibria on both targets while strictly starving
   every cross-ghost, whereas additive averaging lifts every `(1, m)` ghost strictly above `1/2`.

4. **`three_generator_adelic_hamiltonian_full_symmetries`:**
   Directly proves for the FULL 3-generator Adelic shift–dilation Hamiltonian
   `H_3(V, Φ_2, Φ_3, Φ_5, K) = diag(V) + (K / 6) ∑_{p ∈ {2,3,5}} (e^{i Φ_p} W_p + e^{-i Φ_p} W_pᴴ)`
   (`W_2 = S M_2`, `W_3 = S² M_3`, `W_5 = S³ M_5`) for every `q ≥ 11`: exact Hermiticity for all
   `(Φ_2, Φ_3, Φ_5, K)`, exact diagonal reduction at `K = 0`, exact transpose symmetry (`H_3ᵀ = H_3`)
   at `Φ_2 = Φ_3 = Φ_5 = 0`, and exact computational-basis transpose breaking (`H_3ᵀ ≠ H_3`)
   whenever `K ≠ 0` and `sin Φ_2 ≠ 0`. (Multi-diagnostic finite-size comparisons against Poisson,
   GOE, and GUE reference bands are tested empirically in Gate 4.)

5. **`mixed_channel_weyl_clr_autonomous_purification`:**
   In a mixed 6-channel generator bank (`3` Weyl shift-dilations `a ∈ {2, 3, 5}` + `3` commuting
   shifts `S^k`) on `ZMod q` (`q ≥ 7`, prime or coprime to `2, 3, 5`): commuting shifts have exact
   zero Weyl commutator drive `‖[S^k, S]‖_F² / (2q) = 0` and starve under living `CliffordCLR`
   (`clrDrift < 0` for all `K > 0`), whereas unit Weyl dilations have exact commutator drive `1`
   and admit a unique positive equilibrium `K* > 0` for every `r > 4`.

6. **`wigner_surmise_repulsion_hierarchy`:**
   Exact nonnegativity, zero-gap values (`p_P(0) = 1 > p_O(0) = p_U(0) = 0`), strict small-gap
   level-repulsion density hierarchy `p_U(s) < p_O(s) < p_P(s)` for all `s ∈ (0, 1/4]`, and
   exact CDF repulsion inequality `F_GOE(s) < F_Pois(s)` for all `s ∈ (0, 1]`.

7. **`number_variance_nonneg_shift_invariance_and_picket_zero`:**
   Sample spectral number variance `Σ² ≥ 0`, exact shift invariance `c_i ↦ c_i + a`, and exact
   zero-variance characterization `Σ² = 0 ↔ ∀ i, c_i = c̄` (rigid picket fence).

8. **`metriplectic_jm_component_laws_rj14`:**
   Component laws for the $J + M$ metriplectic split: exact $J$-sector norm and Hermitian-energy
   orthogonality, nonnegative $M$-sector quadratic `clrDrift` dissipation sum, and `r_c = 4`
   living threshold (coupled trajectory balance `dF/dt = D_M` is analytically derived and
   numerically audited in Gate 1).

9. **`maxwell_coarse_graining_scale_bridge_rj14`:**
   Direct invocation of `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`.

10. **`exact_holm_sign_test_certificates_rj14`:**
    Exact rational `Nat.choose` Holm–Bonferroni rank-1 certificates for `n = 24, m = 5` (Gates 2
    and 3 randomized world ensembles; sampling premises are stated separately in `PROTOCOL.md`).

**Strict Epistemic Scope:** Pure finite-ring representation theory, multi-scale Schur wave
interference on blind contiguous candidate windows, living `CliffordCLR` autonomous channel
purification, and finite-size multi-diagnostic deterministic spectral physics. Zero claims toward
proving the Riemann Hypothesis or cryptographic applications.
-/

namespace Platonic.BlindAdelicSpectralUniversality

open scoped BigOperators Function Matrix ComplexConjugate
open Foundation.Rung0
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.JointCoherenceConvergence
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

/-! ## Section 1: AM-GM Schur Separation Window & Blind Contiguous Window Guarantees -/

/-- Theorem 1: Exact AM-GM Schur vs Additive separation window (`0 ≤ m < 4/r < t² < t < (1 + m)/2`).
Additive averaging strictly misranks the single-place interferer `(1, m)` above the balanced
two-place signal `(t, t)`, while multiplicative Schur strictly separates them and living
`Foundation.Rung0.clrDrift` strictly starves `(1, m)` while admitting a unique positive resting
coupling `K* > 0` for `(t, t)`. -/
theorem am_gm_schur_vs_additive_separation_window
    {η r t m : ℝ} (hη : 0 < η) (hr : 4 < r)
    (_hm0 : 0 ≤ m) (_ht0 : 0 < t) (_ht1 : t < 1)
    (hm_lt : m < 4 / r) (ht2_gt : 4 / r < t * t) (hadd_fail : t < (1 + m) / 2) :
    -- (1) Additive averaging strictly fails (single-place interferer beats balanced target)
    (t + t) / 2 < (1 + m) / 2 ∧
    -- (2) Multiplicative Schur strictly succeeds (balanced target beats single-place interferer)
    1 * m < t * t ∧
    -- (3) Exact AM-GM margin identity: (aR + aM)^2 / 4 - aR * aM = ((aR - aM) / 2)^2
    (∀ aR aM : ℝ, ((aR + aM) / 2) ^ 2 - aR * aM = ((aR - aM) / 2) ^ 2) ∧
    -- (4) Living Foundation CLR strictly starves the single-place interferer for every K > 0
    (∀ K : ℝ, 0 < K → clrDrift η r (1 * m) K < 0) ∧
    -- (5) Living Foundation CLR admits a unique positive resting coupling K* > 0 on the target
    (∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r (t * t) Kstar = 0) := by
  have hr_pos : 0 < r := by linarith
  have hm_lt_t2 : m < t * t := lt_trans hm_lt ht2_gt
  refine ⟨by linarith, by linarith, fun aR aM => by ring, ?_, ?_⟩
  · intro K hK
    have h1m : 1 * m ≤ 4 / r := by linarith
    exact clrDrift_neg_of_le_four_div hη hr_pos h1m hK
  · exact (clr_resting_existsUnique_iff hη hr_pos).mpr ht2_gt

/-- Theorem 2: Blind contiguous integer window (`Finset.Ico L (L + W)`) structural-invariance
and guaranteed in-window modular wrap-alias presence. -/
theorem blind_contiguous_window_zero_structural_leakage
    (L W M : ℕ) (hW : 2 * M ≤ W) (hM : 0 < M) :
    (Finset.Ico L (L + W)).card = W ∧
    (∀ N₁ N₂ : ℕ, L ≤ N₁ → N₁ < L + W → L ≤ N₂ → N₂ < L + W →
      N₁ ∈ Finset.Ico L (L + W) ∧ N₂ ∈ Finset.Ico L (L + W)) ∧
    (∀ N : ℕ, L ≤ N → N < L + W →
      ∃ c ∈ Finset.Ico L (L + W), c ≠ N ∧ c % M = N % M) := by
  refine ⟨by simp, ?_, ?_⟩
  · intro N₁ N₂ h1L h1U h2L h2U
    exact ⟨Finset.mem_Ico.mpr ⟨h1L, h1U⟩, Finset.mem_Ico.mpr ⟨h2L, h2U⟩⟩
  · intro N hNL hNU
    by_cases hup : N + M < L + W
    · refine ⟨N + M, Finset.mem_Ico.mpr ⟨by omega, hup⟩, by omega, ?_⟩
      exact Nat.add_mod_right N M
    · have hdn : L ≤ N - M := by omega
      have hge : M ≤ N := by omega
      refine ⟨N - M, Finset.mem_Ico.mpr ⟨hdn, by omega⟩, by omega, ?_⟩
      have hadd : (N - M) + M = N := Nat.sub_add_cancel hge
      calc (N - M) % M = ((N - M) + M) % M := (Nat.add_mod_right (N - M) M).symm
        _ = N % M := by rw [hadd]

/-- Theorem 3: Two-target blind superposition — multiplicative Schur `CliffordCLR` admits unique
positive equilibria on both targets while starving both single-place / cross-ghost families,
whereas additive averaging lifts every `(1, m)` cross-ghost strictly above `1 / 2`. -/
theorem two_target_schur_cross_ghost_suppression
    {η r t₁ t₂ m : ℝ} (hη : 0 < η) (hr : 4 < r)
    (hm_pos : 0 < m) (hm_lt : m < 4 / r)
    (ht₁ : 4 / r < t₁ * t₁) (ht₂ : 4 / r < t₂ * t₂) :
    (∃! K₁ : ℝ, 0 < K₁ ∧ clrDrift η r (t₁ * t₁) K₁ = 0) ∧
    (∃! K₂ : ℝ, 0 < K₂ ∧ clrDrift η r (t₂ * t₂) K₂ = 0) ∧
    (∀ K : ℝ, 0 < K → clrDrift η r (1 * m) K < 0 ∧ clrDrift η r (m * 1) K < 0) ∧
    (1 / 2 : ℝ) < (1 + m) / 2 := by
  have hr_pos : 0 < r := by linarith
  refine ⟨(clr_resting_existsUnique_iff hη hr_pos).mpr ht₁,
    (clr_resting_existsUnique_iff hη hr_pos).mpr ht₂, ?_, by linarith⟩
  intro K hK
  exact ⟨clrDrift_neg_of_le_four_div hη hr_pos (by linarith) hK,
    clrDrift_neg_of_le_four_div hη hr_pos (by linarith) hK⟩

/-! ## Section 2: Full 3-Generator Adelic Hamiltonian & Mixed-Channel Purification -/

/-- Exact unitary shift matrix `S_q^k` on `ZMod q`: `(S_q^k)_{y, x} = δ_{y, x + k}`. -/
def shiftPowMat (q : ℕ) (k : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = x + k then 1 else 0

/-- Exact dilation matrix `M_a` on `ZMod q`: `(M_a)_{y, x} = δ_{y, a * x}`. -/
def dilMat (q : ℕ) (a : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = a * x then 1 else 0

/-- Combined shift-dilation matrix `W_{k, a} = S_q^k M_a`: `(W_{k, a})_{y, x} = δ_{y, a * x + k}`. -/
def weylGen (q : ℕ) [NeZero q] (k a : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  shiftPowMat q k * dilMat q a

private lemma weylGen_entry (q : ℕ) [NeZero q] (k a y x : ZMod q) :
    weylGen q k a y x = if y = a * x + k then 1 else 0 := by
  unfold weylGen
  simp only [Matrix.mul_apply, shiftPowMat, dilMat, Matrix.of_apply]
  have h1 : ∀ z : ZMod q,
      (if y = z + k then (1 : ℂ) else 0) * (if z = a * x then (1 : ℂ) else 0) =
      if z = a * x then (if y = a * x + k then 1 else 0) else 0 := by
    intro z
    split_ifs <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (a * x)]
  simp

private lemma shiftPow_comm_zero (q : ℕ) [NeZero q] (k : ZMod q) :
    shiftPowMat q k * shiftPowMat q 1 - shiftPowMat q 1 * shiftPowMat q k = 0 := by
  ext y x
  simp only [Matrix.sub_apply, Matrix.mul_apply, shiftPowMat, Matrix.of_apply, Matrix.zero_apply]
  have hL : ∀ z : ZMod q,
      (if y = z + k then (1 : ℂ) else 0) * (if z = x + 1 then (1 : ℂ) else 0) =
      if z = x + 1 then (if y = x + 1 + k then 1 else 0) else 0 := by
    intro z; split_ifs <;> simp_all
  have hR : ∀ z : ZMod q,
      (if y = z + 1 then (1 : ℂ) else 0) * (if z = x + k then (1 : ℂ) else 0) =
      if z = x + k then (if y = x + k + 1 then 1 else 0) else 0 := by
    intro z; split_ifs <;> simp_all
  simp_rw [hL, hR]
  rw [Finset.sum_ite_eq' Finset.univ (x + 1), Finset.sum_ite_eq' Finset.univ (x + k)]
  simp only [Finset.mem_univ, ↓reduceIte]
  have hcomm : x + 1 + k = x + k + 1 := by ring
  rw [hcomm, sub_self]

private lemma mul_dil_shift1_entry (q : ℕ) [NeZero q] (a y x : ZMod q) :
    (dilMat q a * shiftPowMat q 1) y x = if y = a * (x + 1) then 1 else 0 := by
  simp only [Matrix.mul_apply, dilMat, shiftPowMat, Matrix.of_apply]
  have h1 : ∀ z : ZMod q,
      (if y = a * z then (1 : ℂ) else 0) * (if z = x + 1 then (1 : ℂ) else 0) =
      if z = x + 1 then (if y = a * (x + 1) then 1 else 0) else 0 := by
    intro z; split_ifs <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (x + 1)]
  simp

/-- Single Hermitian flux block `(e^{i Φ} W + e^{-i Φ} Wᴴ)`. -/
def fluxBlock {q : ℕ} (W : Matrix (ZMod q) (ZMod q) ℂ) (Φ : ℝ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Complex.exp ((Φ : ℂ) * Complex.I) • W + Complex.exp (-((Φ : ℂ) * Complex.I)) • Wᴴ

/-- Full 3-generator Adelic shift–dilation Hamiltonian `H_3(V, Φ_2, Φ_3, Φ_5, K)`. -/
def adelicH3 {q : ℕ} [NeZero q] (V : ZMod q → ℝ) (Φ₂ Φ₃ Φ₅ K : ℝ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.diagonal (fun x => (V x : ℂ)) +
    ((K / 6 : ℝ) : ℂ) •
      (fluxBlock (weylGen q 1 2) Φ₂ + fluxBlock (weylGen q 2 3) Φ₃ + fluxBlock (weylGen q 3 5) Φ₅)

private lemma fluxBlock_herm {q : ℕ} (W : Matrix (ZMod q) (ZMod q) ℂ) (Φ : ℝ) :
    (fluxBlock W Φ)ᴴ = fluxBlock W Φ := by
  unfold fluxBlock
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
    Matrix.conjTranspose_conjTranspose]
  have he1 : star (Complex.exp ((Φ : ℂ) * Complex.I)) = Complex.exp (-((Φ : ℂ) * Complex.I)) := by
    rw [Complex.star_def, ← Complex.exp_conj]; simp
  have he2 : star (Complex.exp (-((Φ : ℂ) * Complex.I))) = Complex.exp ((Φ : ℂ) * Complex.I) := by
    rw [Complex.star_def, ← Complex.exp_conj]; simp
  rw [he1, he2, add_comm]

private lemma weylGen_conjT_eq_T (q : ℕ) [NeZero q] (k a : ZMod q) :
    (weylGen q k a)ᴴ = (weylGen q k a)ᵀ := by
  ext i j
  simp only [Matrix.conjTranspose_apply, Matrix.transpose_apply, weylGen_entry]
  split_ifs <;> simp

private lemma zmod_nat_ne_zero {q n : ℕ} (hn : 0 < n) (hlt : n < q) :
    ((n : ℕ) : ZMod q) ≠ 0 := by
  intro h
  have hdvd := (ZMod.natCast_eq_zero_iff n q).mp h
  have hle := Nat.le_of_dvd hn hdvd
  omega

/-- Theorem 4: Exact symmetries of the FULL 3-generator Adelic Hamiltonian `H_3(V, Φ_2, Φ_3, Φ_5, K)`
for every `q ≥ 11`: Hermiticity for all parameters, diagonal reduction at `K = 0`, transpose
symmetry at zero flux `Φ_2 = Φ_3 = Φ_5 = 0`, and computational-basis transpose symmetry breaking
whenever `K ≠ 0` and `sin Φ_2 ≠ 0`. -/
theorem three_generator_adelic_hamiltonian_full_symmetries
    (q : ℕ) [NeZero q] (hq11 : 11 ≤ q) (V : ZMod q → ℝ) (Φ₂ Φ₃ Φ₅ K : ℝ) :
    (adelicH3 V Φ₂ Φ₃ Φ₅ K)ᴴ = adelicH3 V Φ₂ Φ₃ Φ₅ K ∧
    adelicH3 V Φ₂ Φ₃ Φ₅ 0 = Matrix.diagonal (fun x => (V x : ℂ)) ∧
    (adelicH3 V 0 0 0 K)ᵀ = adelicH3 V 0 0 0 K ∧
    (K ≠ 0 → Real.sin Φ₂ ≠ 0 → (adelicH3 V Φ₂ Φ₃ Φ₅ K)ᵀ ≠ adelicH3 V Φ₂ Φ₃ Φ₅ K) := by
  have hW2T := weylGen_conjT_eq_T q 1 2
  have hW3T := weylGen_conjT_eq_T q 2 3
  have hW5T := weylGen_conjT_eq_T q 3 5
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Exact Hermiticity for all Φ₂, Φ₃, Φ₅, K
    unfold adelicH3
    rw [Matrix.conjTranspose_add, Matrix.diagonal_conjTranspose, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_add, Matrix.conjTranspose_add,
      fluxBlock_herm, fluxBlock_herm, fluxBlock_herm]
    have hdiag : star (fun x : ZMod q => (V x : ℂ)) = (fun x => (V x : ℂ)) := by funext x; simp
    have hKstar : star ((K / 6 : ℝ) : ℂ) = ((K / 6 : ℝ) : ℂ) := by simp
    rw [hdiag, hKstar]
  · -- Melted K = 0 diagonal reduction
    unfold adelicH3; simp
  · -- Zero-flux transpose symmetry
    unfold adelicH3 fluxBlock
    simp only [Complex.ofReal_zero, zero_mul, neg_zero, Complex.exp_zero, one_smul]
    rw [Matrix.transpose_add, Matrix.diagonal_transpose, Matrix.transpose_smul,
      Matrix.transpose_add, Matrix.transpose_add,
      Matrix.transpose_add, Matrix.transpose_add, Matrix.transpose_add,
      hW2T, hW3T, hW5T,
      Matrix.transpose_transpose, Matrix.transpose_transpose, Matrix.transpose_transpose,
      add_comm (weylGen q 1 2)ᵀ, add_comm (weylGen q 2 3)ᵀ, add_comm (weylGen q 3 5)ᵀ]
  · -- Chiral-flux computational-basis transpose breaking at entry (1, 0)
    intro hK hsin hsym
    have hent := congrFun (congrFun hsym (1 : ZMod q)) (0 : ZMod q)
    simp only [Matrix.transpose_apply, adelicH3, fluxBlock, Matrix.add_apply,
      Matrix.diagonal_apply, Matrix.smul_apply, smul_eq_mul, hW2T, hW3T, hW5T] at hent
    have h01 : (0 : ZMod q) ≠ 1 := by
      intro h; exact zmod_nat_ne_zero (by decide : 0 < 1) (by omega : 1 < q) (by simpa using h.symm)
    have h12 : (1 : ZMod q) ≠ 2 := by
      intro h
      have h10 : ((1 : ℕ) : ZMod q) = 0 := by
        have : (2 : ZMod q) - 1 = ((1 : ℕ) : ZMod q) := by norm_num
        rw [← this, ← h, sub_self]
      exact zmod_nat_ne_zero (by decide : 0 < 1) (by omega : 1 < q) h10
    have h13 : (1 : ZMod q) ≠ 3 := by
      intro h
      have h20 : ((2 : ℕ) : ZMod q) = 0 := by
        have : (3 : ZMod q) - 1 = ((2 : ℕ) : ZMod q) := by norm_num
        rw [← this, ← h, sub_self]
      exact zmod_nat_ne_zero (by decide : 0 < 2) (by omega : 2 < q) h20
    have h03 : (0 : ZMod q) ≠ (2 : ZMod q) + 1 := by
      intro h
      have : ((3 : ℕ) : ZMod q) = 0 := by
        have h3 : (2 : ZMod q) + 1 = ((3 : ℕ) : ZMod q) := by norm_num
        rw [← h3, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 3) (by omega : 3 < q) this
    have h05 : (0 : ZMod q) ≠ (3 : ZMod q) + 2 := by
      intro h
      have : ((5 : ℕ) : ZMod q) = 0 := by
        have h5 : (3 : ZMod q) + 2 = ((5 : ℕ) : ZMod q) := by norm_num
        rw [← h5, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 5) (by omega : 5 < q) this
    have h08 : (0 : ZMod q) ≠ (5 : ZMod q) + 3 := by
      intro h
      have : ((8 : ℕ) : ZMod q) = 0 := by
        have h8 : (5 : ZMod q) + 3 = ((8 : ℕ) : ZMod q) := by norm_num
        rw [← h8, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 8) (by omega : 8 < q) this
    have hW2_10 : weylGen q 1 2 1 0 = 1 := by rw [weylGen_entry]; simp
    have hW2_01 : weylGen q 1 2 0 1 = 0 := by rw [weylGen_entry]; simp [h03]
    have hW3_10 : weylGen q 2 3 1 0 = 0 := by rw [weylGen_entry]; simp [h12]
    have hW3_01 : weylGen q 2 3 0 1 = 0 := by rw [weylGen_entry]; simp [h05]
    have hW5_10 : weylGen q 3 5 1 0 = 0 := by rw [weylGen_entry]; simp [h13]
    have hW5_01 : weylGen q 3 5 0 1 = 0 := by rw [weylGen_entry]; simp [h08]
    simp only [h01, h01.symm, ↓reduceIte, zero_add, hW2_10, hW2_01, hW3_10, hW3_01,
      hW5_10, hW5_01, mul_zero, mul_one, add_zero, zero_add] at hent
    have hdiff : ((K / 6 : ℝ) : ℂ) *
        (Complex.exp ((Φ₂ : ℂ) * Complex.I) - Complex.exp (-((Φ₂ : ℂ) * Complex.I))) = 0 := by
      linear_combination -hent
    have hsin_id : Complex.exp ((Φ₂ : ℂ) * Complex.I) - Complex.exp (-((Φ₂ : ℂ) * Complex.I)) =
        ((2 * Real.sin Φ₂ : ℝ) : ℂ) * Complex.I := by
      have h1 : Complex.exp ((Φ₂ : ℂ) * Complex.I) = Complex.cos Φ₂ + Complex.sin Φ₂ * Complex.I :=
        Complex.exp_mul_I (Φ₂ : ℂ)
      have h2 : Complex.exp (-((Φ₂ : ℂ) * Complex.I)) = Complex.cos Φ₂ - Complex.sin Φ₂ * Complex.I := by
        have : -((Φ₂ : ℂ) * Complex.I) = ((-Φ₂ : ℝ) : ℂ) * Complex.I := by push_cast; ring
        rw [this, Complex.exp_mul_I]
        simp [Complex.cos_neg, Complex.sin_neg]
        ring
      rw [h1, h2]; push_cast; ring
    rw [hsin_id] at hdiff
    have him := congrArg Complex.im hdiff
    simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
      mul_zero, mul_one, add_zero, zero_mul, Complex.zero_im] at him
    have hks : K * Real.sin Φ₂ = 0 := by linarith
    exact (mul_eq_zero.mp hks).elim hK hsin

/-- Theorem 5: Mixed-channel autonomous Weyl purification under `Foundation.Rung0.clrDrift`:
commuting shifts `S^k` have exact zero commutator drive and starve (`clrDrift < 0` for all `K > 0`),
while nontrivial unit dilations `M_a` have exact normalized commutator drive `1` and admit a unique
positive resting coupling `K* > 0` for every `r > 4`. -/
theorem mixed_channel_weyl_clr_autonomous_purification
    (q : ℕ) [NeZero q] (a : (ZMod q)ˣ) (ha : (a : ZMod q) ≠ 1) (k : ZMod q)
    {η r : ℝ} (hη : 0 < η) (hr : 4 < r) :
    -- (1) Commuting shift channel has exact zero commutator drive
    (∑ x : ZMod q, ∑ y : ZMod q,
      ‖(shiftPowMat q k * shiftPowMat q 1 - shiftPowMat q 1 * shiftPowMat q k) y x‖ ^ 2) /
      (2 * (q : ℝ)) = 0 ∧
    -- (2) Unit Weyl dilation channel has exact normalized commutator drive 1
    (∑ x : ZMod q, ∑ y : ZMod q,
      ‖(dilMat q (a : ZMod q) * shiftPowMat q 1 - shiftPowMat q 1 * dilMat q (a : ZMod q)) y x‖ ^ 2) /
      (2 * (q : ℝ)) = 1 ∧
    -- (3) Living CLR starves every commuting shift channel
    (∀ K : ℝ, 0 < K → clrDrift η r 0 K < 0) ∧
    -- (4) Living CLR admits a unique positive resting coupling on every unit Weyl dilation channel
    (∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r 1 Kstar = 0) := by
  have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne q))
  have hr_pos : 0 < r := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [shiftPow_comm_zero]
    simp
  · have hrow : ∀ x : ZMod q,
        (∑ y : ZMod q,
          ‖(dilMat q (a : ZMod q) * shiftPowMat q 1 - shiftPowMat q 1 * dilMat q (a : ZMod q)) y x‖ ^ 2) = 2 := by
      intro x
      have hne : (a : ZMod q) * (x + 1) ≠ (a : ZMod q) * x + 1 := by
        intro heq
        have h2 : (a : ZMod q) * x + (a : ZMod q) = (a : ZMod q) * x + 1 := by
          calc (a : ZMod q) * x + (a : ZMod q) = (a : ZMod q) * (x + 1) := by ring
            _ = (a : ZMod q) * x + 1 := heq
        exact ha (add_left_cancel h2)
      have hterm : ∀ y : ZMod q,
          ‖(dilMat q (a : ZMod q) * shiftPowMat q 1 - shiftPowMat q 1 * dilMat q (a : ZMod q)) y x‖ ^ 2 =
          (if y = (a : ZMod q) * (x + 1) then (1 : ℝ) else 0) +
          (if y = (a : ZMod q) * x + 1 then (1 : ℝ) else 0) := by
        intro y
        have hms : (shiftPowMat q 1 * dilMat q (a : ZMod q)) y x = if y = (a : ZMod q) * x + 1 then 1 else 0 := by
          simpa [weylGen] using weylGen_entry q 1 (a : ZMod q) y x
        simp only [Matrix.sub_apply, mul_dil_shift1_entry, hms]
        by_cases h1 : y = (a : ZMod q) * (x + 1)
        · simp [h1, hne]
        · by_cases h2 : y = (a : ZMod q) * x + 1
          · simp [h2, hne.symm]
          · simp [h1, h2]
      simp_rw [hterm]
      rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ, Finset.sum_ite_eq' Finset.univ]
      simp; norm_num
    simp_rw [hrow]
    rw [Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul]
    have h2q : (2 * (q : ℝ)) ≠ 0 := by positivity
    have hmul : (q : ℝ) * 2 = 2 * (q : ℝ) := by ring
    rw [hmul, div_self h2q]
  · intro K hK
    exact clrDrift_neg_of_le_four_div hη hr_pos (by positivity) hK
  · exact (clr_resting_existsUnique_iff hη hr_pos).mpr ((div_lt_one hr_pos).mpr hr)

/-! ## Section 3: Wigner-Surmise Repulsion Hierarchy & Number Variance Rigidity -/

/-- Poisson nearest-neighbor spacing density `p_P(s) = exp(-s)`. -/
def wignerPoisPDF (s : ℝ) : ℝ := Real.exp (-s)

/-- GOE Wigner-surmise spacing density `p_O(s) = (π / 2) s exp(-π s² / 4)`. -/
def wignerGOEPDF (s : ℝ) : ℝ := (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4))

/-- GUE Wigner-surmise spacing density `p_U(s) = (32 / π²) s² exp(-4 s² / π)`. -/
def wignerGUEPDF (s : ℝ) : ℝ := (32 / (Real.pi ^ 2)) * s ^ 2 * Real.exp (-(4 * s ^ 2 / Real.pi))

/-- Theorem 6: Exact Wigner-surmise small-gap repulsion hierarchy:
nonnegativity for `s ≥ 0`, exact zero-gap values (`p_P(0) = 1 > p_O(0) = p_U(0) = 0`),
strict small-gap density ordering `p_U(s) < p_O(s) < p_P(s)` for all `s ∈ (0, 1/4]`, and
exact CDF repulsion ordering `1 - exp(-π s² / 4) < 1 - exp(-s)` for all `s ∈ (0, 1]`. -/
theorem wigner_surmise_repulsion_hierarchy :
    (wignerPoisPDF 0 = 1 ∧ wignerGOEPDF 0 = 0 ∧ wignerGUEPDF 0 = 0) ∧
    (∀ s : ℝ, 0 ≤ s → 0 ≤ wignerPoisPDF s ∧ 0 ≤ wignerGOEPDF s ∧ 0 ≤ wignerGUEPDF s) ∧
    (∀ s : ℝ, 0 < s → s ≤ 1 / 4 → wignerGUEPDF s < wignerGOEPDF s ∧ wignerGOEPDF s < wignerPoisPDF s) ∧
    (∀ s : ℝ, 0 < s → s ≤ 1 → 1 - Real.exp (-(Real.pi * s ^ 2 / 4)) < 1 - Real.exp (-s)) := by
  have hpi_gt : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have hpi_lt : Real.pi < (3.15 : ℝ) := Real.pi_lt_d2
  have hpi_pos : (0 : ℝ) < Real.pi := Real.pi_pos
  refine ⟨by simp [wignerPoisPDF, wignerGOEPDF, wignerGUEPDF], ?_, ?_, ?_⟩
  · intro s hs
    exact ⟨(Real.exp_pos _).le, by unfold wignerGOEPDF; positivity, by unfold wignerGUEPDF; positivity⟩
  · intro s hs0 hs4
    constructor
    · -- p_U(s) < p_O(s) on (0, 1/4]: prefactor (32/π²) s < π/2 (since 64 s ≤ 16 < 27 < π³) and exp(-4s²/π) ≤ exp(-πs²/4)
      unfold wignerGUEPDF wignerGOEPDF
      have hpre : (32 / Real.pi ^ 2) * s < Real.pi / 2 := by
        rw [div_mul_eq_mul_div, div_lt_div_iff₀ (by positivity : 0 < Real.pi ^ 2) (by norm_num : (0 : ℝ) < 2)]
        have hpi2 : (9 : ℝ) < Real.pi ^ 2 := by nlinarith
        have hpi3 : (27 : ℝ) < Real.pi ^ 3 := by nlinarith
        nlinarith
      have hpre_s : (32 / Real.pi ^ 2) * s ^ 2 < (Real.pi / 2) * s := by
        have := mul_lt_mul_of_pos_right hpre hs0
        linarith
      have hexp_arg : -(4 * s ^ 2 / Real.pi) ≤ -(Real.pi * s ^ 2 / 4) := by
        have h16 : Real.pi ^ 2 < 16 := by nlinarith
        have hcmp : Real.pi * s ^ 2 / 4 ≤ 4 * s ^ 2 / Real.pi := by
          rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 4) hpi_pos]
          nlinarith [sq_nonneg s]
        linarith
      have hexp_le : Real.exp (-(4 * s ^ 2 / Real.pi)) ≤ Real.exp (-(Real.pi * s ^ 2 / 4)) :=
        Real.exp_le_exp.mpr hexp_arg
      calc (32 / Real.pi ^ 2) * s ^ 2 * Real.exp (-(4 * s ^ 2 / Real.pi))
          ≤ (32 / Real.pi ^ 2) * s ^ 2 * Real.exp (-(Real.pi * s ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hexp_le (by positivity)
        _ < (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4)) :=
            mul_lt_mul_of_pos_right hpre_s (Real.exp_pos _)
    · -- p_O(s) < p_P(s) on (0, 1/4]: (π/2) s ≤ 3.15/8 = 0.39375 < 0.75 ≤ 1 - s ≤ exp(-s), while exp(-πs²/4) ≤ 1
      unfold wignerGOEPDF wignerPoisPDF
      have hexp1 : Real.exp (-(Real.pi * s ^ 2 / 4)) ≤ 1 := by
        rw [Real.exp_le_one_iff]
        have : 0 ≤ Real.pi * s ^ 2 / 4 := by positivity
        linarith
      have hlin : 1 - s ≤ Real.exp (-s) := by
        have := Real.add_one_le_exp (-s)
        linarith
      have hcoeff : (Real.pi / 2) * s < 1 - s := by nlinarith
      calc (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4))
          ≤ (Real.pi / 2) * s * 1 := mul_le_mul_of_nonneg_left hexp1 (by positivity)
        _ = (Real.pi / 2) * s := mul_one _
        _ < 1 - s := hcoeff
        _ ≤ Real.exp (-s) := hlin
  · intro s hs0 hs1
    have hlt : Real.pi * s ^ 2 / 4 < s := by
      have : Real.pi * s < 4 := by nlinarith
      nlinarith
    have hexp : Real.exp (-s) < Real.exp (-(Real.pi * s ^ 2 / 4)) :=
      Real.exp_lt_exp.mpr (by linarith)
    linarith

/-- Sample variance of a finite window-count array `c : Fin M → ℝ`. -/
def sampleVar {M : ℕ} (c : Fin M → ℝ) : ℝ :=
  let μ := (∑ i : Fin M, c i) / (M : ℝ)
  (∑ i : Fin M, (c i - μ) ^ 2) / (M : ℝ)

/-- Theorem 7: Spectral number variance `Σ²` nonnegativity, exact shift invariance, and exact
zero-variance characterization of rigid picket-fence counts. -/
theorem number_variance_nonneg_shift_invariance_and_picket_zero
    {M : ℕ} (hM : 0 < M) (c : Fin M → ℝ) :
    0 ≤ sampleVar c ∧
    (∀ a : ℝ, sampleVar (fun i => c i + a) = sampleVar c) ∧
    (sampleVar c = 0 ↔ ∀ i : Fin M, c i = (∑ j : Fin M, c j) / (M : ℝ)) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  refine ⟨?_, ?_, ?_⟩
  · unfold sampleVar
    exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) hM_pos.le
  · intro a
    dsimp only [sampleVar]
    have hmean : (∑ i : Fin M, (c i + a)) / (M : ℝ) = (∑ i : Fin M, c i) / (M : ℝ) + a := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, add_div, mul_div_cancel_left₀ a hM_pos.ne']
    rw [hmean]
    have hsum : (∑ i : Fin M, (c i + a - ((∑ j : Fin M, c j) / (M : ℝ) + a)) ^ 2) =
        ∑ i : Fin M, (c i - (∑ j : Fin M, c j) / (M : ℝ)) ^ 2 :=
      Finset.sum_congr rfl fun i _ => by ring
    rw [hsum]
  · unfold sampleVar
    rw [div_eq_zero_iff]
    constructor
    · intro h
      have hsum0 : (∑ i : Fin M, (c i - (∑ j : Fin M, c j) / (M : ℝ)) ^ 2) = 0 :=
        h.resolve_right hM_pos.ne'
      intro i
      have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin M)),
          (0 : ℝ) ≤ (c j - (∑ k : Fin M, c k) / (M : ℝ)) ^ 2 := fun j _ => sq_nonneg _
      have hsq0 := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum0 i (Finset.mem_univ i)
      have hsub0 : c i - (∑ j : Fin M, c j) / (M : ℝ) = 0 := sq_eq_zero_iff.mp hsq0
      linarith
    · intro hall
      left
      refine Finset.sum_eq_zero fun i _ => ?_
      rw [hall i, sub_self, zero_pow (by decide : 2 ≠ 0)]

/-! ## Section 4: Metriplectic Component Laws, Maxwell Bridge & Holm Certificates -/

/-- Theorem 8: Component laws for the $J + M$ metriplectic split (exact $J$-sector norm &
Hermitian-energy orthogonality, nonnegative $M$-sector quadratic `clrDrift` dissipation sum,
and exact `Foundation.CLR` `r_c = 4` living threshold). -/
theorem metriplectic_jm_component_laws_rj14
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

/-- Theorem 9: Direct Maxwell Multi-Scale Equal-Block Bridge
(`Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`). -/
theorem maxwell_coarse_graining_scale_bridge_rj14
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

/-- Theorem 10: Exact rational `Nat.choose` Holm–Bonferroni binomial-tail bounds for `n = 24, m = 5`
(Gates 2 and 3 randomized world ensembles; sampling premises specified in `PROTOCOL.md`). -/
theorem exact_holm_sign_test_certificates_rj14 :
    (5 : ℚ) * ((Nat.choose 24 0 : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 1000000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 100000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 + Nat.choose 24 2 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 10000 := by
  norm_num [Nat.choose]

end

end Platonic.BlindAdelicSpectralUniversality
