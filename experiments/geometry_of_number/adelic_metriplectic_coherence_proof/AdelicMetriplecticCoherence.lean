import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# Adelic Metriplectic Coherence Ascent — Non-Commuting Shift–Dilation Symmetry Breaking,
# Archimedean ⊙ Modular Carry-Holonomy Schur Intersection, and Deterministic `Poisson → GOE → GUE`
# Spectral Universality (`AdelicMetriplecticCoherence.lean`, Experiment `R-J13`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`, including
`Foundation.Rung0_Substrate.CLR`, `Foundation.Rung0_Substrate.SettledLattice`, and
`Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws`) and proves 12 machine-checked
declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) spanning pure finite-ring representation theory, multi-scale Schur wave intersection,
and deterministic random-matrix spectral physics:

1. **`weyl_shift_dilation_commutator_and_normalizer_law`:**
   Exact unitary shift `S_q` and unit dilation `M_a` on `ZMod q`, exact Weyl non-commutation
   `a * (x + 1) = a * x + a`, exact Frobenius commutator norm squared `‖M_a S_q - S_q M_a‖_F² = 2 q`
   for every unit `a ≠ 1`, and the exact affine-normalizer theorem characterizing linear dilations
   among general permutations (`π 0 = 0 ∧ (∀ x, π (x + 1) = π x + a) ↔ ∀ x, π x = a * x`).

2. **`quadratic_reciprocity_prime_recruitment_witness_ladder`:**
   Pure Artin-orbit / Legendre-symbol symmetry-breaking witness ladder (zero product-chaining penalty!)
   across `q ∈ {3, 7, 23, 71, 311, 479}` showing sequentially that `{2, 3, 5, 7, 11, 13}` each break
   a surviving skew-symmetric quadratic-residue subgroup where all earlier primes and composites sit
   inside `Q_q` (`-1 ∉ Q_q` for `q ≡ 3 mod 4`), paired with the honest scrambled-order counterexample
   at `q = 11` where composite `6` is a quadratic non-residue (`(6/11) = -1`) and can ignite early
   if arrival order is scrambled without irreducibility.

3. **`artin_subgroup_closure_composite_zero_gain_and_clr_starvation`:**
   For any subgroup `H ≤ (ZMod q)ˣ`, closure `a, b ∈ H → a * b ∈ H` yields zero subgroup expansion
   (`Subgroup.closure (insert (a * b) H) = H`), zero orbit merging, and strictly negative
   `Foundation.Rung0.CLR.clrDrift η r 0 K < 0` for all `K > 0`.

4. **`schur_hadamard_rank_lift_and_bilinear_alias_annihilation`:**
   Explicit `Fin 4` rank-2 PSD Schur rank-lift witness (`det(A + B) = 0` vs `det(A ⊙ B) = 1`),
   paired with exact Archimedean `⊙` Modular alias annihilation (`a_R * a_M = 1 ↔ a_R = 1 ∧ a_M = 1`,
   strictly zeroing single-place decoys `(1, 0)` and `(0, 1)` where additive averaging leaves `1/2`).

5. **`archimedean_modular_carry_cocycle_and_wrap_separation`:**
   Exact carry-cocycle holonomy separating out-of-horizon modular wrap aliases `N + k M ≡ N (mod M)`
   (`k ≠ 0, N + k M > 0`): uncoupled modular combs see exact equivalence, while Archimedean log-carry
   `log(N + k M) - log N = log(1 + k M / N) ≠ 0` obeys explicit strict lower bounds for `k ≥ 1` and `k ≤ -1`.

6. **`adelic_schur_clr_starvation_of_both_decoys`:**
   Rooted in `Foundation.Rung0.CLR.clrDrift` + `SettledLattice.R0_lt_half`: whenever either place
   falls below `4 / r`, Schur-intersected drive `a_R * a_M < 4 / r` forces `clrDrift < 0` for all `K > 0`,
   while exact two-place closure `a_R = a_M = 1` ignites (`clrDrift > 0` for `2 K / r < R0 K`).

7. **`quadratic_gauss_sum_magnitude_and_dft_unitarity`:**
   General theorem for EVERY odd `q ≥ 1`: exact unitarity of the `q × q` DFT matrix `F_qᴴ * F_q = 1`,
   and the exact quadratic Gauss-chirp magnitude identity `‖∑_{x ∈ ZMod q} exp(2π i x² / q)‖² = q`.

8. **`adelic_weyl_hamiltonian_hermitian_trs_and_chiral_flux_symmetry_breaking`:**
   For every odd `q ≥ 5`, real diagonal potential `V`, and single Weyl generator `W = S_q M_2`:
   `H(Φ, K) = diag(V) + (K/2)(e^{iΦ} W + e^{-iΦ} Wᴴ)` is strictly Hermitian for all `Φ, K`,
   purely diagonal at `K = 0`, strictly transpose-symmetric (`Hᵀ = H`) at `Φ = 0`,
   and strictly breaks computational-basis transpose symmetry (`Hᵀ ≠ H`) whenever `K ≠ 0` and
   `sin Φ ≠ 0`. (Multi-generator finite-size gap-ratio comparisons against GOE/GUE ensemble
   reference bands are tested empirically in Gate 4.)

9. **`metriplectic_jm_orthogonal_flow_and_clr_phase_transition`:**
   Component laws for the metriplectic split: exact $J$-sector norm and Hermitian-energy
   orthogonality for any Hermitian generator `H`, nonnegative quadratic `clrDrift` dissipation
   sum for arbitrary alignments `c`, and exact `Foundation.CLR` `r_c = 4` living threshold
   separating subcritical melting (`r ≤ 4 → clrDrift < 0`) from supercritical positive equilibrium
   (`r > 4 → ∃ K* > 0, clrDrift = 0`). (The coupled trajectory chain-rule `dF/dt = D_M` linking
   `c_e = ⟨ψ, H_e ψ⟩` is an analytical derivation numerically audited in Gate 1.)

10. **`consecutive_gap_ratio_bounds_and_picket_fence_characterization`:**
    Exact bounds `0 < ⟨r⟩ ≤ 1`, exact positive affine invariance `λ ↦ α λ + β` (`α > 0`), and
    exact rigid picket-fence characterization `⟨r⟩ = 1 ↔ ∀ i, Δ_i = Δ_0`.

11. **`maxwell_adelic_coarse_graining_bridge`:**
    Direct invocation of `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`.

12. **`sign_test_holm_rank1_bounds_rj13`:**
    Exact finite rational `Nat.choose` binomial-tail bounds (`n = 24, m = 5` used in Gates 2–3
    randomized world ensembles, and `n = 16, m = 5` pure combinatorial bound; statistical sampling
    premises are specified separately in `PROTOCOL.md`).

**Strict Epistemic Scope:** Pure finite-ring representation theory, multi-scale wave interference,
and deterministic random-matrix spectral physics. Zero claims toward proving the Riemann Hypothesis
or cryptographic applications.
-/

namespace Platonic.AdelicMetriplecticCoherence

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

/-- Structurally recursive fast modular exponentiation (reduces directly in the Lean kernel). -/
def powModAux (base mod : ℕ) : ℕ → ℕ → ℕ
  | _, 0 => 1
  | 0, _ => 1
  | f + 1, e =>
      let half := powModAux base mod f (e / 2)
      let sq := (half * half) % mod
      if e % 2 = 0 then sq else (sq * (base % mod)) % mod

/-- Exact modular exponentiation `base ^ exp % mod` (computable, structurally recursive). -/
def powMod (base exp mod : ℕ) : ℕ :=
  if mod ≤ 1 then 0 else powModAux base mod exp exp

/-- Euler-criterion quadratic residue predicate on odd prime `q`. -/
def isQRNat (a q : ℕ) : Bool :=
  decide (powMod a ((q - 1) / 2) q = 1)

/-- Euler-criterion quadratic non-residue predicate on odd prime `q`. -/
def isQNRNat (a q : ℕ) : Bool :=
  decide (powMod a ((q - 1) / 2) q = q - 1)

noncomputable section

/-! ## Section 1: Weyl Shift–Dilation Algebra, Normalizer Theorem & Frobenius Curvature -/

/-- Exact unitary shift matrix `S_q` on `ZMod q`: `(S_q)_{y, x} = δ_{y, x + 1}`. -/
def shiftMat (q : ℕ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = x + 1 then 1 else 0

/-- Exact unitary dilation matrix `M_a` on `ZMod q`: `(M_a)_{y, x} = δ_{y, a * x}`. -/
def dilMat (q : ℕ) (a : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = a * x then 1 else 0

private lemma shiftMat_unitary (q : ℕ) [NeZero q] :
    (shiftMat q)ᴴ * shiftMat q = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, shiftMat, Matrix.of_apply,
    Matrix.one_apply]
  have h1 : ∀ x : ZMod q,
      star (if x = i + 1 then (1 : ℂ) else 0) * (if x = j + 1 then (1 : ℂ) else 0) =
      if x = i + 1 then (if i + 1 = j + 1 then 1 else 0) else 0 := by
    intro x
    split_ifs with hxi hxj hij <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (i + 1)]
  simp only [Finset.mem_univ, ↓reduceIte]
  by_cases hij : i = j
  · subst hij; simp
  · have hne : i + 1 ≠ j + 1 := fun h => hij (add_right_cancel h)
    simp [hij, hne]

private lemma dilMat_unitary (q : ℕ) [NeZero q] (a : (ZMod q)ˣ) :
    (dilMat q (a : ZMod q))ᴴ * dilMat q (a : ZMod q) = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, dilMat, Matrix.of_apply,
    Matrix.one_apply]
  have h1 : ∀ x : ZMod q,
      star (if x = (a : ZMod q) * i then (1 : ℂ) else 0) *
        (if x = (a : ZMod q) * j then (1 : ℂ) else 0) =
      if x = (a : ZMod q) * i then (if (a : ZMod q) * i = (a : ZMod q) * j then 1 else 0) else 0 := by
    intro x
    split_ifs with hxi hxj hij <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ ((a : ZMod q) * i)]
  simp only [Finset.mem_univ, ↓reduceIte]
  by_cases hij : i = j
  · subst hij; simp
  · have hne : (a : ZMod q) * i ≠ (a : ZMod q) * j := fun h => by
      have hmul := congrArg (fun z => (↑a⁻¹ : ZMod q) * z) h
      simp only [← mul_assoc, Units.inv_mul, one_mul] at hmul
      exact hij hmul
    simp [hij, hne]

private lemma mul_dil_shift_entry (q : ℕ) [NeZero q] (a : ZMod q) (y x : ZMod q) :
    (dilMat q a * shiftMat q) y x = if y = a * (x + 1) then 1 else 0 := by
  simp only [Matrix.mul_apply, dilMat, shiftMat, Matrix.of_apply]
  have h1 : ∀ z : ZMod q,
      (if y = a * z then (1 : ℂ) else 0) * (if z = x + 1 then (1 : ℂ) else 0) =
      if z = x + 1 then (if y = a * (x + 1) then 1 else 0) else 0 := by
    intro z
    split_ifs <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (x + 1)]
  simp

private lemma mul_shift_dil_entry (q : ℕ) [NeZero q] (a : ZMod q) (y x : ZMod q) :
    (shiftMat q * dilMat q a) y x = if y = a * x + 1 then 1 else 0 := by
  simp only [Matrix.mul_apply, shiftMat, dilMat, Matrix.of_apply]
  have h1 : ∀ z : ZMod q,
      (if y = z + 1 then (1 : ℂ) else 0) * (if z = a * x then (1 : ℂ) else 0) =
      if z = a * x then (if y = a * x + 1 then 1 else 0) else 0 := by
    intro z
    split_ifs <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (a * x)]
  simp

/-- Theorem 1: Exact unitary shift–dilation Weyl algebra, exact Frobenius commutator curvature
`‖M_a S_q - S_q M_a‖_F² = 2 q` for every unit `a ≠ 1`, and exact affine-normalizer separation
among general permutations on `ZMod q`. -/
theorem weyl_shift_dilation_commutator_and_normalizer_law
    (q : ℕ) [NeZero q] (a : (ZMod q)ˣ) (ha : (a : ZMod q) ≠ 1) :
    (shiftMat q)ᴴ * shiftMat q = 1 ∧
    (dilMat q (a : ZMod q))ᴴ * dilMat q (a : ZMod q) = 1 ∧
    (∀ x : ZMod q, (a : ZMod q) * (x + 1) = (a : ZMod q) * x + (a : ZMod q)) ∧
    (∑ x : ZMod q, ∑ y : ZMod q,
      ‖(dilMat q (a : ZMod q) * shiftMat q - shiftMat q * dilMat q (a : ZMod q)) y x‖ ^ 2) =
      2 * (q : ℝ) ∧
    (∀ π : ZMod q → ZMod q,
      (π 0 = 0 ∧ ∀ x : ZMod q, π (x + 1) = π x + (a : ZMod q)) ↔
      (∀ x : ZMod q, π x = (a : ZMod q) * x)) := by
  refine ⟨shiftMat_unitary q, dilMat_unitary q a, fun x => by ring, ?_, ?_⟩
  · have hrow : ∀ x : ZMod q,
        (∑ y : ZMod q,
          ‖(dilMat q (a : ZMod q) * shiftMat q - shiftMat q * dilMat q (a : ZMod q)) y x‖ ^ 2) = 2 := by
      intro x
      have hne : (a : ZMod q) * (x + 1) ≠ (a : ZMod q) * x + 1 := by
        intro heq
        have h2 : (a : ZMod q) * x + (a : ZMod q) = (a : ZMod q) * x + 1 := by
          calc (a : ZMod q) * x + (a : ZMod q) = (a : ZMod q) * (x + 1) := by ring
            _ = (a : ZMod q) * x + 1 := heq
        exact ha (add_left_cancel h2)
      have hterm : ∀ y : ZMod q,
          ‖(dilMat q (a : ZMod q) * shiftMat q - shiftMat q * dilMat q (a : ZMod q)) y x‖ ^ 2 =
          (if y = (a : ZMod q) * (x + 1) then (1 : ℝ) else 0) +
          (if y = (a : ZMod q) * x + 1 then (1 : ℝ) else 0) := by
        intro y
        simp only [Matrix.sub_apply, mul_dil_shift_entry, mul_shift_dil_entry]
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
    ring
  · intro π
    constructor
    · rintro ⟨h0, hstep⟩ x
      have hnat : ∀ n : ℕ, π (n : ZMod q) = (a : ZMod q) * (n : ZMod q) := by
        intro n
        induction n with
        | zero => simp [h0]
        | succ n ih =>
            push_cast
            rw [hstep, ih]
            ring
      have hcast : ((x.val : ℕ) : ZMod q) = x := ZMod.natCast_zmod_val x
      rw [← hcast]
      exact hnat x.val
    · intro hlin
      refine ⟨by rw [hlin 0, mul_zero], fun x => by rw [hlin (x + 1), hlin x]; ring⟩

/-! ## Section 2: Pure Artin-Orbit Quadratic-Reciprocity Prime Recruitment & Subgroup Closure -/

private lemma powModAux_eq_mod (base mod : ℕ) (hm : 1 < mod) :
    ∀ f e : ℕ, e ≤ f → powModAux base mod f e = base ^ e % mod := by
  intro f
  induction f with
  | zero =>
      intro e he
      have he0 : e = 0 := by omega
      subst he0
      simp [powModAux, Nat.mod_eq_of_lt hm]
  | succ f ih =>
      intro e he
      cases e with
      | zero => simp [powModAux, Nat.mod_eq_of_lt hm]
      | succ e' =>
          simp only [powModAux]
          have hle : (e' + 1) / 2 ≤ f := by omega
          rw [ih ((e' + 1) / 2) hle]
          have hsq : base ^ ((e' + 1) / 2) % mod * (base ^ ((e' + 1) / 2) % mod) % mod =
              base ^ (2 * ((e' + 1) / 2)) % mod := by
            rw [← Nat.mul_mod, ← pow_add, two_mul]
          rw [hsq]
          split_ifs with heven
          · have h2 : 2 * ((e' + 1) / 2) = e' + 1 := by omega
            rw [h2]
          · rw [← Nat.mul_mod, ← pow_succ]
            have h2 : 2 * ((e' + 1) / 2) + 1 = e' + 1 := by omega
            rw [h2]

private lemma powMod_eq_mod (base exp mod : ℕ) (hm : 1 < mod) :
    powMod base exp mod = base ^ exp % mod := by
  unfold powMod
  have hnot : ¬ (mod ≤ 1) := by omega
  simp only [hnot, ↓reduceIte]
  exact powModAux_eq_mod base mod hm exp exp le_rfl

/-- Theorem 2: Pure zero-`relChain` Quadratic-Reciprocity Prime Recruitment Witness Ladder
(`q ∈ {3, 7, 23, 71, 311, 479}` recruiting `{2, 3, 5, 7, 11, 13}` while every earlier prime &
composite stays inside the quadratic-residue subgroup `Q_q` with `-1 ∉ Q_q`), paired with the
honest scrambled-order counterexample `q = 11, d = 6` (`isQNRNat 6 11 = true`). -/
theorem quadratic_reciprocity_prime_recruitment_witness_ladder :
    -- Every witness clock satisfies q ≡ 3 (mod 4), so (-1)^((q-1)/2) = -1 ∉ Q_q
    (∀ q ∈ ([3, 7, 23, 71, 311, 479] : List ℕ), q % 4 = 3 ∧ isQNRNat (q - 1) q = true) ∧
    -- Exact Euler-criterion bridge to standard exponentiation
    (∀ a q : ℕ, 1 < q → (isQRNat a q = true ↔ a ^ ((q - 1) / 2) % q = 1)) ∧
    (∀ a q : ℕ, 1 < q → (isQNRNat a q = true ↔ a ^ ((q - 1) / 2) % q = q - 1)) ∧
    -- Rung 1 (q = 3): p = 2 breaks symmetry
    isQNRNat 2 3 = true ∧
    -- Rung 2 (q = 7): 2 and composite 4 are QR; p = 3 breaks symmetry
    (isQRNat 2 7 = true ∧ isQRNat 4 7 = true ∧ isQNRNat 3 7 = true) ∧
    -- Rung 3 (q = 23): {2, 3} and composites {4, 6} are QR; p = 5 breaks symmetry
    (isQRNat 2 23 = true ∧ isQRNat 3 23 = true ∧ isQRNat 4 23 = true ∧ isQRNat 6 23 = true ∧
      isQNRNat 5 23 = true) ∧
    -- Rung 4 (q = 71): {2, 3, 5} and composites {4, 6, 8, 9, 10} are QR; p = 7 breaks symmetry
    ((∀ g ∈ ([2, 3, 4, 5, 6, 8, 9, 10] : List ℕ), isQRNat g 71 = true) ∧ isQNRNat 7 71 = true) ∧
    -- Rung 5 (q = 311): {2, 3, 5, 7} and composites {4, 6, 8, 9, 10} are QR; p = 11 breaks symmetry
    ((∀ g ∈ ([2, 3, 4, 5, 6, 7, 8, 9, 10] : List ℕ), isQRNat g 311 = true) ∧ isQNRNat 11 311 = true) ∧
    -- Rung 6 (q = 479): {2, 3, 5, 7, 11} and composites {4, 6, 8, 9, 10, 12} are QR; p = 13 breaks symmetry
    ((∀ g ∈ ([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] : List ℕ), isQRNat g 479 = true) ∧
      isQNRNat 13 479 = true) ∧
    -- Honest scrambled-order counterexample: on q = 11, composite 6 is QNR and can ignite early!
    (11 % 4 = 3 ∧ isQNRNat 6 11 = true) := by
  refine ⟨by decide, ?_, ?_, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
  · intro a q hq
    simp only [isQRNat, decide_eq_true_eq, powMod_eq_mod a ((q - 1) / 2) q hq]
  · intro a q hq
    simp only [isQNRNat, decide_eq_true_eq, powMod_eq_mod a ((q - 1) / 2) q hq]

/-- Theorem 3: Subgroup closure makes every composite product of active generators contribute
exact zero orbit-merging gain (`closure (insert (a * b) H) = H`) and strictly negative living
`Foundation.Rung0.CLR.clrDrift` (`< 0` for all `K > 0`). -/
theorem artin_subgroup_closure_composite_zero_gain_and_clr_starvation
    {q : ℕ} (H : Subgroup (ZMod q)ˣ) (a b : (ZMod q)ˣ) (ha : a ∈ H) (hb : b ∈ H)
    {η r : ℝ} (hη : 0 < η) (hr : 4 < r) :
    a * b ∈ H ∧
    Subgroup.closure (insert (a * b) (H : Set (ZMod q)ˣ)) = H ∧
    (∀ K : ℝ, 0 < K → clrDrift η r 0 K < 0) := by
  have hab : a * b ∈ H := H.mul_mem ha hb
  refine ⟨hab, ?_, ?_⟩
  · apply le_antisymm
    · rw [Subgroup.closure_le]
      intro x hx
      rcases Set.mem_insert_iff.mp hx with rfl | hxH
      · exact hab
      · exact hxH
    · intro x hx
      exact Subgroup.subset_closure (Set.mem_insert_of_mem _ hx)
  · intro K hK
    unfold clrDrift
    have hr_pos : 0 < r := by linarith
    have hneg : 0 * Foundation.Bessel.R0 K - 2 * K / r < 0 := by
      rw [zero_mul, zero_sub, neg_lt_zero]
      positivity
    exact mul_neg_of_pos_of_neg hη hneg

/-! ## Section 3: Schur/Hadamard Rank Lift, Carry-Cocycle Holonomy & Two-Place `CLR` Starvation -/

/-- Rank-2 PSD matrix `A_schur` on `Fin 4` (2×2 block ones). -/
def schurMatA : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1, 1, 0, 0;
     1, 1, 0, 0;
     0, 0, 1, 1;
     0, 0, 1, 1]

/-- Rank-2 PSD matrix `B_schur` on `Fin 4` (strided 2×2 block ones). -/
def schurMatB : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1, 0, 1, 0;
     0, 1, 0, 1;
     1, 0, 1, 0;
     0, 1, 0, 1]

/-- Entrywise Schur / Hadamard product of matrices. -/
def hadamardMul {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => A i j * B i j

/-- Theorem 4: Exact `Fin 4` Schur/Hadamard rank lift (`det(A + B) = 0` with explicit nullvector
`![1, -1, -1, 1]` vs `A ⊙ B = 1, det = 1`), plus exact Archimedean `⊙` Modular alias annihilation
strictly beating additive averaging `(a_R + a_M) / 2` on single-place decoys. -/
theorem schur_hadamard_rank_lift_and_bilinear_alias_annihilation :
    (schurMatA + schurMatB) *ᵥ ![1, -1, -1, 1] = 0 ∧
    Matrix.det (schurMatA + schurMatB) = 0 ∧
    hadamardMul schurMatA schurMatB = 1 ∧
    Matrix.det (hadamardMul schurMatA schurMatB) = 1 ∧
    (∀ aR aM : ℝ, 0 ≤ aR → aR ≤ 1 → 0 ≤ aM → aM ≤ 1 →
      (aR * aM = 1 ↔ aR = 1 ∧ aM = 1) ∧
      aR * aM ≤ min aR aM) ∧
    ((1 : ℝ) * 0 = 0 ∧ ((1 : ℝ) + 0) / 2 = 1 / 2 ∧
     (0 : ℝ) * 1 = 0 ∧ ((0 : ℝ) + 1) / 2 = 1 / 2) := by
  have hhad : hadamardMul schurMatA schurMatB = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [hadamardMul, schurMatA, schurMatB]
  have hnull : (schurMatA + schurMatB) *ᵥ ![1, -1, -1, 1] = 0 := by
    ext i
    fin_cases i <;>
      simp [schurMatA, schurMatB, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
  have hdet0 : Matrix.det (schurMatA + schurMatB) = 0 := by
    by_contra hne
    have hmul : (schurMatA + schurMatB)⁻¹ *ᵥ ((schurMatA + schurMatB) *ᵥ ![1, -1, -1, 1]) = 0 := by
      rw [hnull, Matrix.mulVec_zero]
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr hne),
      Matrix.one_mulVec] at hmul
    have h0 := congrFun hmul 0
    simp at h0
  refine ⟨hnull, hdet0, hhad, by rw [hhad, Matrix.det_one], ?_, by norm_num⟩
  intro aR aM haR0 haR1 haM0 haM1
  constructor
  · constructor
    · intro hprod
      have h1 : aR ≤ 1 := haR1
      have h2 : 1 ≤ aR := by nlinarith
      have h3 : aM ≤ 1 := haM1
      have h4 : 1 ≤ aM := by nlinarith
      exact ⟨le_antisymm h1 h2, le_antisymm h3 h4⟩
    · rintro ⟨rfl, rfl⟩; ring
  · rw [le_min_iff]
    exact ⟨by nlinarith, by nlinarith⟩

/-- Theorem 5: Exact Archimedean–Modular Carry-Cocycle Holonomy separating out-of-horizon
modular wrap aliases `N + k M ≡ N (mod M)` (`k ≠ 0`). -/
theorem archimedean_modular_carry_cocycle_and_wrap_separation
    {M N : ℕ} (hM : 2 ≤ M) (hN : 0 < N) (k : ℤ) (hk : k ≠ 0)
    (hpos : (0 : ℝ) < (N : ℝ) + (k : ℝ) * (M : ℝ)) :
    (((N : ℤ) + k * (M : ℤ) : ℤ) : ZMod M) = (N : ZMod M) ∧
    Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ)) - Real.log (N : ℝ) =
      Real.log (1 + (k : ℝ) * (M : ℝ) / (N : ℝ)) ∧
    Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ)) - Real.log (N : ℝ) ≠ 0 ∧
    ((1 : ℤ) ≤ k → Real.log (1 + (M : ℝ) / (N : ℝ)) ≤
      Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ)) - Real.log (N : ℝ)) ∧
    (k ≤ (-1 : ℤ) → (M : ℝ) < (N : ℝ) →
      Real.log (1 + (M : ℝ) / ((N : ℝ) - (M : ℝ))) ≤
      Real.log (N : ℝ) - Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ))) := by
  have hNr : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hMr : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (by omega : 0 < M)
  have hratio : ((N : ℝ) + (k : ℝ) * (M : ℝ)) / (N : ℝ) = 1 + (k : ℝ) * (M : ℝ) / (N : ℝ) := by
    field_simp [hNr.ne']
  have hlog_eq : Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ)) - Real.log (N : ℝ) =
      Real.log (1 + (k : ℝ) * (M : ℝ) / (N : ℝ)) := by
    rw [← Real.log_div hpos.ne' hNr.ne', hratio]
  refine ⟨?_, hlog_eq, ?_, ?_, ?_⟩
  · push_cast
    simp
  · intro heq
    have hlog0 : Real.log ((N : ℝ) + (k : ℝ) * (M : ℝ)) = Real.log (N : ℝ) := sub_eq_zero.mp heq
    have harg := Real.log_injOn_pos (Set.mem_Ioi.mpr hpos) (Set.mem_Ioi.mpr hNr) hlog0
    have hkm0 : (k : ℝ) * (M : ℝ) = 0 := by linarith
    have hk0 : (k : ℝ) = 0 := (mul_eq_zero.mp hkm0).resolve_right hMr.ne'
    exact hk (Int.cast_eq_zero.mp hk0)
  · intro hk1
    rw [hlog_eq]
    have hkr : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk1
    have h1 : 0 < 1 + (M : ℝ) / (N : ℝ) := by positivity
    have hle : 1 + (M : ℝ) / (N : ℝ) ≤ 1 + (k : ℝ) * (M : ℝ) / (N : ℝ) := by
      have : (M : ℝ) ≤ (k : ℝ) * (M : ℝ) := by nlinarith
      have hdiv := div_le_div_of_nonneg_right this hNr.le
      linarith
    exact Real.log_le_log h1 hle
  · intro hkm1 hMN
    have hkr : (k : ℝ) ≤ (-1 : ℝ) := by exact_mod_cast hkm1
    have hNM_pos : 0 < (N : ℝ) - (M : ℝ) := by linarith
    have h1 : (N : ℝ) + (k : ℝ) * (M : ℝ) ≤ (N : ℝ) - (M : ℝ) := by nlinarith
    have hdiv_le : (N : ℝ) / ((N : ℝ) - (M : ℝ)) ≤ (N : ℝ) / ((N : ℝ) + (k : ℝ) * (M : ℝ)) :=
      div_le_div_of_nonneg_left hNr.le hpos h1
    have hsimp : (N : ℝ) / ((N : ℝ) - (M : ℝ)) = 1 + (M : ℝ) / ((N : ℝ) - (M : ℝ)) := by
      field_simp [hNM_pos.ne']; ring
    rw [← Real.log_div hNr.ne' hpos.ne', ← hsimp]
    exact Real.log_le_log (div_pos hNr hNM_pos) hdiv_le

/-- Theorem 6: Rooted in `Foundation.Rung0.CLR.clrDrift`: Schur-intersected two-place drive
`a_R * a_M` strictly starves both real-only and modular-only decoys (`clrDrift < 0` for all `K > 0`)
while exact two-place closure `(1, 1)` ignites (`clrDrift > 0`). -/
theorem adelic_schur_clr_starvation_of_both_decoys
    {η r : ℝ} (hη : 0 < η) (hr : 4 < r) :
    (∀ aR aM : ℝ, 0 ≤ aR → aR ≤ 1 → 0 ≤ aM → aM ≤ 1 →
      (aR < 4 / r ∨ aM < 4 / r) →
      ∀ K : ℝ, 0 < K → clrDrift η r (aR * aM) K < 0) ∧
    (∀ K : ℝ, 0 < K → 2 * K / r < Foundation.Bessel.R0 K → 0 < clrDrift η r (1 * 1) K) := by
  have hr_pos : 0 < r := by linarith
  constructor
  · intro aR aM haR0 haR1 haM0 haM1 hor K hK
    have hprod_lt : aR * aM < 4 / r := by
      rcases hor with hR | hM
      · calc aR * aM ≤ aR * 1 := mul_le_mul_of_nonneg_left haM1 haR0
          _ = aR := mul_one aR
          _ < 4 / r := hR
      · calc aR * aM ≤ 1 * aM := mul_le_mul_of_nonneg_right haR1 haM0
          _ = aM := one_mul aM
          _ < 4 / r := hM
    have hR0_pos := R0_pos_of_pos K hK
    have hR0_half := R0_lt_half hK
    have h1 := mul_lt_mul_of_pos_right hprod_lt hR0_pos
    have h2 := mul_lt_mul_of_pos_left hR0_half (by positivity : 0 < 4 / r)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · intro K _hK hR0
    unfold clrDrift
    rw [one_mul, one_mul]
    exact mul_pos hη (by linarith)

/-! ## Section 4: General DFT Unitarity & Odd-`q` Quadratic Gauss-Chirp Magnitude Theorem -/

/-- Root-of-unity phase `ω_q(m) = exp(2π i m / q)`. -/
def omegaPhase (q : ℕ) (m : ZMod q) : ℂ :=
  Complex.exp (((2 * Real.pi * (m.val : ℝ) / (q : ℝ)) : ℝ) * Complex.I)

/-- Normalized `q × q` discrete Fourier matrix `(F_q)_{k, x} = ω_q(k * x) / √q`. -/
def dftMat (q : ℕ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun k x => omegaPhase q (k * x) / (Real.sqrt (q : ℝ) : ℂ)

private lemma omegaPhase_add (q : ℕ) [NeZero q] (a b : ZMod q) :
    omegaPhase q (a + b) = omegaPhase q a * omegaPhase q b := by
  unfold omegaPhase
  rw [← Complex.exp_add]
  have hq : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne q)
  have hmod : (a + b).val = (a.val + b.val) % q := ZMod.val_add a b
  have hdiv : a.val + b.val = q * ((a.val + b.val) / q) + (a.val + b.val) % q :=
    (Nat.div_add_mod (a.val + b.val) q).symm
  set k : ℕ := (a.val + b.val) / q
  let n : ℤ := (k : ℤ)
  have hdiff : (((a + b).val : ℝ) * (2 * Real.pi / (q : ℝ))) =
      ((a.val : ℝ) * (2 * Real.pi / (q : ℝ)) + (b.val : ℝ) * (2 * Real.pi / (q : ℝ))) +
      (-n : ℤ) * (2 * Real.pi) := by
    have hcast : (a.val : ℝ) + (b.val : ℝ) = (q : ℝ) * ((n : ℤ) : ℝ) + ((a + b).val : ℝ) := by
      have hnatR : ((a.val + b.val : ℕ) : ℝ) = ((q * k + (a.val + b.val) % q : ℕ) : ℝ) := by
        exact_mod_cast hdiv
      rw [hmod]
      push_cast [n] at hnatR ⊢
      linarith
    field_simp [hq]
    push_cast [n] at hcast ⊢
    linarith
  have harg : ((((2 * Real.pi * ((a + b).val : ℝ) / (q : ℝ)) : ℝ) : ℂ) * Complex.I) =
      ((((2 * Real.pi * (a.val : ℝ) / (q : ℝ)) : ℝ) : ℂ) * Complex.I +
       (((2 * Real.pi * (b.val : ℝ) / (q : ℝ)) : ℝ) : ℂ) * Complex.I) +
      ((-n : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
    have hrew : (2 * Real.pi * ((a + b).val : ℝ) / (q : ℝ)) =
        (2 * Real.pi * (a.val : ℝ) / (q : ℝ)) + (2 * Real.pi * (b.val : ℝ) / (q : ℝ)) +
        ((-n : ℤ) : ℝ) * (2 * Real.pi) := by
      have := hdiff
      ring_nf at this ⊢
      linarith
    rw [hrew]
    push_cast
    ring
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

private lemma omegaPhase_zero (q : ℕ) : omegaPhase q 0 = 1 := by
  unfold omegaPhase
  simp

private lemma star_omegaPhase (q : ℕ) [NeZero q] (a : ZMod q) :
    star (omegaPhase q a) = omegaPhase q (-a) := by
  have hmul : omegaPhase q a * omegaPhase q (-a) = 1 := by
    rw [← omegaPhase_add, add_neg_cancel, omegaPhase_zero]
  have hnorm : star (omegaPhase q a) * omegaPhase q a = 1 := by
    unfold omegaPhase
    rw [Complex.star_def, ← Complex.exp_conj]
    simp only [map_mul, Complex.conj_ofReal, Complex.conj_I, mul_neg]
    rw [← Complex.exp_add]
    simp
  calc star (omegaPhase q a)
      = star (omegaPhase q a) * (omegaPhase q a * omegaPhase q (-a)) := by rw [hmul, mul_one]
    _ = (star (omegaPhase q a) * omegaPhase q a) * omegaPhase q (-a) := by rw [mul_assoc]
    _ = omegaPhase q (-a) := by rw [hnorm, one_mul]

private lemma omegaPhase_ne_one_of_ne_zero (q : ℕ) [NeZero q] {d : ZMod q} (hd : d ≠ 0) :
    omegaPhase q d ≠ 1 := by
  unfold omegaPhase
  intro h1
  rw [Complex.exp_eq_one_iff] at h1
  rcases h1 with ⟨n, hn⟩
  have him : (2 * Real.pi * (d.val : ℝ) / (q : ℝ)) = (n : ℝ) * (2 * Real.pi) := by
    have := congrArg Complex.im hn
    simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
      mul_one, zero_mul, add_zero, Complex.intCast_re, Complex.intCast_im] at this
    simpa [mul_comm, mul_left_comm, mul_assoc] using this
  have h2pi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne q))
  have hd_pos : 0 < d.val := Nat.pos_of_ne_zero (fun h0 => hd ((ZMod.val_eq_zero d).mp h0))
  have hd_lt : d.val < q := ZMod.val_lt d
  have hdiv : (d.val : ℝ) / (q : ℝ) = (n : ℝ) := by
    have hmul : (2 * Real.pi) * ((d.val : ℝ) / (q : ℝ)) = (2 * Real.pi) * (n : ℝ) := by
      ring_nf at him ⊢
      linarith
    exact mul_left_cancel₀ h2pi hmul
  have hn_gt : (0 : ℝ) < (n : ℝ) := by rw [← hdiv]; exact div_pos (Nat.cast_pos.mpr hd_pos) hq_pos
  have hn_lt : (n : ℝ) < 1 := by
    rw [← hdiv, div_lt_one hq_pos]
    exact_mod_cast hd_lt
  have h1 : (0 : ℤ) < n := Int.cast_pos.mp hn_gt
  have h2 : n < (1 : ℤ) := by exact_mod_cast hn_lt
  omega

private lemma sum_omegaPhase_mul (q : ℕ) [NeZero q] (d : ZMod q) :
    (∑ x : ZMod q, omegaPhase q (d * x)) = if d = 0 then (q : ℂ) else 0 := by
  by_cases hd : d = 0
  · subst hd
    simp only [zero_mul, omegaPhase_zero, ↓reduceIte, Finset.sum_const, Finset.card_univ,
      ZMod.card, nsmul_eq_mul, mul_one]
  · simp only [hd, ↓reduceIte]
    set S := ∑ x : ZMod q, omegaPhase q (d * x)
    have hshift : omegaPhase q d * S = S := by
      dsimp only [S]
      rw [Finset.mul_sum]
      have hterm : ∀ x : ZMod q, omegaPhase q d * omegaPhase q (d * x) = omegaPhase q (d * (x + 1)) := by
        intro x
        rw [← omegaPhase_add]
        congr 1; ring
      simp_rw [hterm]
      exact Equiv.sum_comp (Equiv.addRight (1 : ZMod q)) (fun y => omegaPhase q (d * y))
    have hfac : (omegaPhase q d - 1) * S = 0 := by
      rw [sub_mul, one_mul, hshift, sub_self]
    have hne : omegaPhase q d - 1 ≠ 0 := sub_ne_zero.mpr (omegaPhase_ne_one_of_ne_zero q hd)
    exact (mul_eq_zero.mp hfac).resolve_left hne

/-- Theorem 7: Exact DFT unitarity `F_qᴴ * F_q = 1` and exact general quadratic Gauss-chirp
magnitude identity `‖∑_{x ∈ ZMod q} exp(2π i x² / q)‖² = q` for EVERY odd integer `q ≥ 1`. -/
theorem quadratic_gauss_sum_magnitude_and_dft_unitarity
    (q : ℕ) [NeZero q] (hodd : Odd q) :
    (dftMat q)ᴴ * dftMat q = 1 ∧
    ‖∑ x : ZMod q, omegaPhase q (x * x)‖ ^ 2 = (q : ℝ) := by
  have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne q))
  have hsq : (Real.sqrt (q : ℝ) : ℂ) * (Real.sqrt (q : ℝ) : ℂ) = (q : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt hq_pos.le, Complex.ofReal_natCast]
  constructor
  · ext i j
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, dftMat, Matrix.of_apply,
      Matrix.one_apply]
    have hterm : ∀ k : ZMod q,
        star (omegaPhase q (k * i) / (Real.sqrt (q : ℝ) : ℂ)) *
          (omegaPhase q (k * j) / (Real.sqrt (q : ℝ) : ℂ)) =
        omegaPhase q ((j - i) * k) / (q : ℂ) := by
      intro k
      rw [star_div₀, star_omegaPhase, Complex.star_def, Complex.conj_ofReal]
      rw [div_mul_div_comm, hsq, ← omegaPhase_add]
      congr 2; ring
    simp_rw [hterm, ← Finset.sum_div]
    rw [sum_omegaPhase_mul]
    by_cases hij : i = j
    · subst hij
      simp only [sub_self, ↓reduceIte]
      exact div_self (Nat.cast_ne_zero.mpr (NeZero.ne q))
    · have hne : j - i ≠ 0 := sub_ne_zero.mpr (Ne.symm hij)
      simp [hij, hne]
  · set G : ℂ := ∑ x : ZMod q, omegaPhase q (x * x)
    have hnormC : ((‖G‖ ^ 2 : ℝ) : ℂ) = G * star G := by
      rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    have hexpand : G * star G = (q : ℂ) := by
      dsimp only [G]
      rw [star_sum, Finset.sum_mul_sum]
      have hterm : ∀ x y : ZMod q,
          omegaPhase q (x * x) * star (omegaPhase q (y * y)) =
          omegaPhase q ((x - y) * (x - y) + (2 * (x - y)) * y) := by
        intro x y
        rw [star_omegaPhase, ← omegaPhase_add]
        congr 1; ring
      simp_rw [hterm]
      -- Change variables: for each y, sum over d = x - y (bijection on ZMod q)
      have hchg : (∑ x : ZMod q, ∑ y : ZMod q,
            omegaPhase q ((x - y) * (x - y) + (2 * (x - y)) * y)) =
          ∑ d : ZMod q, omegaPhase q (d * d) * (∑ y : ZMod q, omegaPhase q ((2 * d) * y)) := by
        rw [Finset.sum_comm]
        have hinner : ∀ y : ZMod q,
            (∑ x : ZMod q, omegaPhase q ((x - y) * (x - y) + (2 * (x - y)) * y)) =
            ∑ d : ZMod q, omegaPhase q (d * d) * omegaPhase q ((2 * d) * y) := by
          intro y
          have heq := Equiv.sum_comp (Equiv.subRight y)
            (fun d : ZMod q => omegaPhase q (d * d + (2 * d) * y))
          simpa only [Equiv.subRight_apply, omegaPhase_add] using heq
        simp_rw [hinner]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun d _ => ?_
        rw [← Finset.mul_sum]
      rw [hchg]
      have h2unit : ∀ d : ZMod q, (2 : ZMod q) * d = 0 ↔ d = 0 := by
        intro d
        constructor
        · intro h2d
          rcases hodd with ⟨m, rfl⟩
          have h2inv : (2 : ZMod (2 * m + 1)) * ((m + 1 : ℕ) : ZMod (2 * m + 1)) = 1 := by
            have hnat : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
            have hcast : ((2 * (m + 1) : ℕ) : ZMod (2 * m + 1)) = 1 := by
              rw [hnat, Nat.cast_add, ZMod.natCast_self, zero_add, Nat.cast_one]
            simpa [Nat.cast_mul] using hcast
          have h2inv' : ((m + 1 : ℕ) : ZMod (2 * m + 1)) * 2 = 1 := by
            simpa [mul_comm] using h2inv
          calc d = 1 * d := (one_mul d).symm
            _ = (((m + 1 : ℕ) : ZMod (2 * m + 1)) * 2) * d := by rw [h2inv']
            _ = ((m + 1 : ℕ) : ZMod (2 * m + 1)) * (2 * d) := by rw [mul_assoc]
            _ = 0 := by rw [h2d, mul_zero]
        · intro hd0; rw [hd0, mul_zero]
      have hsum_d : ∀ d : ZMod q,
          omegaPhase q (d * d) * (∑ y : ZMod q, omegaPhase q ((2 * d) * y)) =
          if d = 0 then (q : ℂ) else 0 := by
        intro d
        rw [sum_omegaPhase_mul]
        by_cases hd : d = 0
        · subst hd; simp [omegaPhase_zero]
        · have h2ne : (2 : ZMod q) * d ≠ 0 := fun h => hd ((h2unit d).mp h)
          simp [hd, h2ne]
      simp_rw [hsum_d]
      rw [Finset.sum_ite_eq' Finset.univ (0 : ZMod q)]
      simp
    have hre := congrArg Complex.re (hnormC.trans hexpand)
    simpa only [Complex.ofReal_re, Complex.natCast_re] using hre

/-! ## Section 5: Adelic Weyl Hamiltonian (`Poisson → GOE → GUE` Symmetries) & `CLR` Switch -/

/-- Adelic shift–dilation Hermitian Hamiltonian with chiral Peierls gauge flux `Φ` and living
coupling `K`: `H(Φ, K) = diag(V) + (K / 2) (e^{i Φ} W + e^{-i Φ} Wᴴ)`. -/
def adelicH {q : ℕ} (V : ZMod q → ℝ) (W : Matrix (ZMod q) (ZMod q) ℂ) (Φ K : ℝ) :
    Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.diagonal (fun x => (V x : ℂ)) +
    ((K / 2 : ℝ) : ℂ) •
      (Complex.exp ((Φ : ℂ) * Complex.I) • W + Complex.exp (-((Φ : ℂ) * Complex.I)) • Wᴴ)

/-- Theorem 8: Exact Hermiticity for all `(Φ, K)`, diagonal reduction at `K = 0`,
exact transpose symmetry (`Hᵀ = H`) at `Φ = 0`, and computational-basis transpose symmetry
breaking (`Hᵀ ≠ H`) for every `q ≥ 5`, `K ≠ 0`, `sin Φ ≠ 0` on the single Weyl generator `W = S_q M_2`. -/
theorem adelic_weyl_hamiltonian_hermitian_trs_and_chiral_flux_symmetry_breaking
    (q : ℕ) [NeZero q] (hq5 : 5 ≤ q) (V : ZMod q → ℝ) (Φ K : ℝ) :
    let W := shiftMat q * dilMat q (2 : ZMod q)
    (adelicH V W Φ K)ᴴ = adelicH V W Φ K ∧
    adelicH V W Φ 0 = Matrix.diagonal (fun x => (V x : ℂ)) ∧
    (adelicH V W 0 K)ᵀ = adelicH V W 0 K ∧
    (K ≠ 0 → Real.sin Φ ≠ 0 → (adelicH V W Φ K)ᵀ ≠ adelicH V W Φ K) := by
  intro W
  have hWreal : ∀ i j : ZMod q, star (W i j) = W i j := by
    intro i j
    dsimp only [W]
    rw [mul_shift_dil_entry]
    split_ifs <;> simp
  have hWconjT : Wᴴ = Wᵀ := by
    ext i j
    simp only [Matrix.conjTranspose_apply, Matrix.transpose_apply, hWreal]
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Exact Hermiticity for all Φ, K
    unfold adelicH
    rw [Matrix.conjTranspose_add, Matrix.diagonal_conjTranspose, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_conjTranspose]
    have hdiag : star (fun x : ZMod q => (V x : ℂ)) = (fun x => (V x : ℂ)) := by
      funext x; simp
    have hKstar : star ((K / 2 : ℝ) : ℂ) = ((K / 2 : ℝ) : ℂ) := by simp
    have he1 : star (Complex.exp ((Φ : ℂ) * Complex.I)) = Complex.exp (-((Φ : ℂ) * Complex.I)) := by
      rw [Complex.star_def, ← Complex.exp_conj]
      simp
    have he2 : star (Complex.exp (-((Φ : ℂ) * Complex.I))) = Complex.exp ((Φ : ℂ) * Complex.I) := by
      rw [Complex.star_def, ← Complex.exp_conj]
      simp
    rw [hdiag, hKstar, he1, he2, add_comm (Complex.exp (-((Φ : ℂ) * Complex.I)) • Wᴴ)]
  · -- Melted K = 0 diagonal integrability
    unfold adelicH
    simp
  · -- Zero-flux Φ = 0 real-symmetric TRS invariance (GOE class)
    unfold adelicH
    simp only [Complex.ofReal_zero, zero_mul, neg_zero, Complex.exp_zero, one_smul]
    rw [Matrix.transpose_add, Matrix.diagonal_transpose, Matrix.transpose_smul,
      Matrix.transpose_add, hWconjT, Matrix.transpose_transpose, add_comm Wᵀ W]
  · -- Chiral flux sin Φ ≠ 0, K ≠ 0 breaks complex-conjugation TRS (GUE class)
    intro hK hsin hsym
    have hent := congrFun (congrFun hsym (1 : ZMod q)) (0 : ZMod q)
    simp only [Matrix.transpose_apply, adelicH, Matrix.add_apply, Matrix.diagonal_apply,
      Matrix.smul_apply, hWconjT, smul_eq_mul] at hent
    have h01_ne : (0 : ZMod q) ≠ 1 := by
      intro h01
      have hval := congrArg ZMod.val h01
      have hlt : 1 < q := by omega
      rw [ZMod.val_zero, ZMod.val_one'' (by omega)] at hval
      omega
    have hW10 : W 1 0 = 1 := by
      dsimp only [W]; rw [mul_shift_dil_entry]; simp
    have hW01 : W 0 1 = 0 := by
      dsimp only [W]; rw [mul_shift_dil_entry]
      have hne3 : (0 : ZMod q) ≠ (2 : ZMod q) + 1 := by
        intro h3
        have hcast : ((3 : ℕ) : ZMod q) = 0 := by
          have : (2 : ZMod q) + 1 = ((3 : ℕ) : ZMod q) := by norm_num
          rw [← this, ← h3]
        have hdvd := (ZMod.natCast_eq_zero_iff 3 q).mp hcast
        have hle := Nat.le_of_dvd (by decide : 0 < 3) hdvd
        omega
      simp [hne3]
    simp only [h01_ne, h01_ne.symm, ↓reduceIte, zero_add, hW10, hW01, mul_zero, mul_one,
      add_zero, zero_add] at hent
    have hdiff : ((K / 2 : ℝ) : ℂ) *
        (Complex.exp ((Φ : ℂ) * Complex.I) - Complex.exp (-((Φ : ℂ) * Complex.I))) = 0 := by
      linear_combination -hent
    have hsin_id : Complex.exp ((Φ : ℂ) * Complex.I) - Complex.exp (-((Φ : ℂ) * Complex.I)) =
        ((2 * Real.sin Φ : ℝ) : ℂ) * Complex.I := by
      have h1 : Complex.exp ((Φ : ℂ) * Complex.I) = Complex.cos Φ + Complex.sin Φ * Complex.I :=
        Complex.exp_mul_I (Φ : ℂ)
      have h2 : Complex.exp (-((Φ : ℂ) * Complex.I)) = Complex.cos Φ - Complex.sin Φ * Complex.I := by
        have : -((Φ : ℂ) * Complex.I) = ((-Φ : ℝ) : ℂ) * Complex.I := by push_cast; ring
        rw [this, Complex.exp_mul_I]
        simp [Complex.cos_neg, Complex.sin_neg]
        ring
      rw [h1, h2]
      push_cast
      ring
    rw [hsin_id] at hdiff
    have him := congrArg Complex.im hdiff
    simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
      mul_zero, mul_one, add_zero, zero_mul, Complex.zero_im] at him
    have hks : K * Real.sin Φ = 0 := by linarith
    exact (mul_eq_zero.mp hks).elim hK hsin

/-- Theorem 9: Component laws for the $J + M$ metriplectic split — exact $J$-sector norm and
Hermitian-energy orthogonality for any Hermitian operator `H`, nonnegative quadratic `clrDrift`
dissipation sum for arbitrary alignments `c`, and exact `Foundation.CLR` `r_c = 4` threshold
separating subcritical melting (`r ≤ 4`) from supercritical positive equilibrium (`r > 4`). -/
theorem metriplectic_jm_orthogonal_flow_and_clr_phase_transition
    {n m : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (hH : Hᴴ = H) (ψ : Fin n → ℂ)
    {η r : ℝ} (hη : 0 < η) (hr_pos : 0 < r) (c K : Fin m → ℝ) (hK : ∀ e, 0 < K e) :
    -- (1a) Exact J-sector norm orthogonality
    dotProduct (star ψ) ((-Complex.I) • (H *ᵥ ψ)) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) ψ = 0 ∧
    -- (1b) Exact J-sector Hermitian-energy orthogonality
    dotProduct (star ψ) (H *ᵥ ((-Complex.I) • (H *ᵥ ψ))) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) (H *ᵥ ψ) = 0 ∧
    -- (2) Nonnegative M-sector quadratic dissipation sum
    0 ≤ ∑ e : Fin m, η * Foundation.Bessel.R0 (K e) *
      (c e - 2 * K e / (r * Foundation.Bessel.R0 (K e))) ^ 2 ∧
    -- (3) Exact subcritical melting: r ≤ 4 forces clrDrift < 0 for every K > 0 and c ≤ 1
    (r ≤ 4 → ∀ ce k : ℝ, ce ≤ 1 → 0 < k → clrDrift η r ce k < 0) ∧
    -- (4) Exact supercritical ignition: 4 < r guarantees a positive equilibrium K* > 0 at c = 1
    (4 < r → ∃ Kstar : ℝ, 0 < Kstar ∧ clrDrift η r 1 Kstar = 0) := by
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
    have hR0_pos := R0_pos_of_pos k hk
    have hR0_half := R0_lt_half hk
    have h1 : ce * Foundation.Bessel.R0 k ≤ Foundation.Bessel.R0 k := by nlinarith
    have h2 : k / 2 ≤ 2 * k / r := by
      rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hr_pos]
      nlinarith
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · intro hr4
    have h4r : 4 / r < (1 : ℝ) := (div_lt_one hr_pos).mpr hr4
    obtain ⟨Kstar, ⟨hKpos, hzero⟩, -⟩ := (clr_resting_existsUnique_iff hη hr_pos).mpr h4r
    exact ⟨Kstar, hKpos, hzero⟩

/-! ## Section 6: Spectral Consecutive Gap-Ratio Bounds, Maxwell Bridge & Holm Bounds -/

/-- Consecutive spectral gap ratio for strictly increasing spacings `Δ : Fin (m + 1) → ℝ`. -/
def gapRatioAt {m : ℕ} (Δ : Fin (m + 1) → ℝ) (i : Fin m) : ℝ :=
  min (Δ i.castSucc) (Δ i.succ) / max (Δ i.castSucc) (Δ i.succ)

/-- Mean consecutive spectral gap ratio `⟨r⟩`. -/
def meanGapRatio {m : ℕ} (Δ : Fin (m + 1) → ℝ) : ℝ :=
  (∑ i : Fin m, gapRatioAt Δ i) / (m : ℝ)

/-- Theorem 10: Exact bounds `0 < ⟨r⟩ ≤ 1`, exact positive affine invariance `λ ↦ α λ + β`
(`α > 0`), and exact rigid picket-fence characterization `⟨r⟩ = 1 ↔ ∀ i, Δ i = Δ 0`. -/
theorem consecutive_gap_ratio_bounds_and_picket_fence_characterization
    {m : ℕ} (hm : 0 < m) (Δ : Fin (m + 1) → ℝ) (hΔ : ∀ i, 0 < Δ i) :
    0 < meanGapRatio Δ ∧
    meanGapRatio Δ ≤ 1 ∧
    (∀ α : ℝ, 0 < α → meanGapRatio (fun i => α * Δ i) = meanGapRatio Δ) ∧
    (meanGapRatio Δ = 1 ↔ ∀ i : Fin (m + 1), Δ i = Δ 0) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hterm_pos : ∀ i : Fin m, 0 < gapRatioAt Δ i := fun i =>
    div_pos (lt_min (hΔ i.castSucc) (hΔ i.succ)) (lt_max_of_lt_left (hΔ i.castSucc))
  have hterm_le : ∀ i : Fin m, gapRatioAt Δ i ≤ 1 := fun i =>
    (div_le_one (lt_max_of_lt_left (hΔ i.castSucc))).mpr (min_le_max)
  have hterm_eq1 : ∀ i : Fin m, gapRatioAt Δ i = 1 ↔ Δ i.castSucc = Δ i.succ := by
    intro i
    have hmax_pos : 0 < max (Δ i.castSucc) (Δ i.succ) := lt_max_of_lt_left (hΔ i.castSucc)
    rw [gapRatioAt, div_eq_one_iff_eq hmax_pos.ne']
    constructor
    · intro h
      have h1 : Δ i.castSucc ≤ Δ i.succ := by
        calc Δ i.castSucc ≤ max (Δ i.castSucc) (Δ i.succ) := le_max_left _ _
          _ = min (Δ i.castSucc) (Δ i.succ) := h.symm
          _ ≤ Δ i.succ := min_le_right _ _
      have h2 : Δ i.succ ≤ Δ i.castSucc := by
        calc Δ i.succ ≤ max (Δ i.castSucc) (Δ i.succ) := le_max_right _ _
          _ = min (Δ i.castSucc) (Δ i.succ) := h.symm
          _ ≤ Δ i.castSucc := min_le_left _ _
      exact le_antisymm h1 h2
    · intro h; rw [h, min_self, max_self]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold meanGapRatio
    exact div_pos (Finset.sum_pos (fun i _ => hterm_pos i)
      ⟨⟨0, hm⟩, Finset.mem_univ _⟩) hm_pos
  · unfold meanGapRatio
    rw [div_le_one hm_pos]
    calc (∑ i : Fin m, gapRatioAt Δ i) ≤ ∑ _i : Fin m, (1 : ℝ) :=
          Finset.sum_le_sum fun i _ => hterm_le i
      _ = (m : ℝ) := by simp
  · intro α hα
    unfold meanGapRatio
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold gapRatioAt
    rw [← mul_min_of_nonneg _ _ hα.le, ← mul_max_of_nonneg _ _ hα.le,
      mul_div_mul_left _ _ hα.ne']
  · constructor
    · intro hmean
      unfold meanGapRatio at hmean
      have hsum : (∑ i : Fin m, gapRatioAt Δ i) = (m : ℝ) := (div_eq_one_iff_eq hm_pos.ne').mp hmean
      have hdiff0 : (∑ i : Fin m, (1 - gapRatioAt Δ i)) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, mul_one, hsum, sub_self]
      have hall1 : ∀ i : Fin m, gapRatioAt Δ i = 1 := by
        intro i
        have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin m)), 0 ≤ 1 - gapRatioAt Δ j :=
          fun j _ => sub_nonneg.mpr (hterm_le j)
        have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hdiff0 i (Finset.mem_univ i)
        linarith
      have hstep : ∀ i : Fin m, Δ i.castSucc = Δ i.succ := fun i => (hterm_eq1 i).mp (hall1 i)
      intro ⟨k, hk⟩
      induction k with
      | zero => rfl
      | succ k ih =>
          have hlt : k < m := by omega
          have h1 : Δ ⟨k + 1, hk⟩ = Δ ⟨k, by omega⟩ := (hstep ⟨k, hlt⟩).symm
          exact h1.trans (ih (by omega))
    · intro hall
      unfold meanGapRatio
      have h1 : ∀ i : Fin m, gapRatioAt Δ i = 1 := fun i =>
        (hterm_eq1 i).mpr ((hall i.castSucc).trans (hall i.succ).symm)
      simp_rw [h1]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
        div_self hm_pos.ne']

/-- Theorem 11: Direct Maxwell Multi-Scale Equal-Block Bridge
(`Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`). -/
theorem maxwell_adelic_coarse_graining_bridge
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
    (∀ i : Fin (K * M),
      tangentProjVec (x_lift i) (specFreeField (completeGraph (K * M)) T_spec h_lift x_lift k_lift i) =
        (1 / (M : ℝ)) • tangentProjVec (u (blockOf hM_pos i))
          (macroMetaGradF M T_spec h u k_macro (blockOf hM_pos i))) ∧
    (∀ e : Fin (strictPairs (K * M)).card,
      ∀ hne : blockOf hM_pos ((completeGraph (K * M)).src e) ≠
              blockOf hM_pos ((completeGraph (K * M)).dst e),
        let c₁ := blockOf hM_pos ((completeGraph (K * M)).src e)
        let c₂ := blockOf hM_pos ((completeGraph (K * M)).dst e)
        let eM := (strictPairsEquiv K).symm (mkStrictPair c₁ c₂ hne)
        vecProfileClr r0Profile η r (x_lift ((completeGraph (K * M)).src e))
          (x_lift ((completeGraph (K * M)).dst e)) (k_lift e) =
          Spine.clr η r⁻¹ (vecBondAngle (u c₁) (u c₂)) (k_macro eM)) ∧
    (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
      lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hM_pos : 0 < M := by omega
  have hr_pos : 0 < r := by linarith
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hpart1.2.1, hpart1.2.2.1, hpart1.2.2.2.1, hpart1.2.2.2.2.1, hpart1.2.2.2.2.2.1,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

/-- Theorem 12: Exact finite rational `Nat.choose` binomial-tail bounds (`n = 24, m = 5` and
`n = 16, m = 5`). Statistical sampling premises are specified separately in `PROTOCOL.md`. -/
theorem sign_test_holm_rank1_bounds_rj13 :
    (5 : ℚ) * ((Nat.choose 24 0 : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 1000000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 100000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 + Nat.choose 24 2 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 10000 ∧
    (5 : ℚ) * ((Nat.choose 16 0 : ℚ) / (2 ^ 16 : ℚ)) < (1 : ℚ) / 10000 ∧
    (5 : ℚ) * (((Nat.choose 16 0 + Nat.choose 16 1 : ℕ) : ℚ) / (2 ^ 16 : ℚ)) < (2 : ℚ) / 1000 ∧
    (5 : ℚ) * (((Nat.choose 16 0 + Nat.choose 16 1 + Nat.choose 16 2 : ℕ) : ℚ) / (2 ^ 16 : ℚ)) < (2 : ℚ) / 100 := by
  norm_num [Nat.choose]

end

end Platonic.AdelicMetriplecticCoherence
