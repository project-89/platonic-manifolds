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
# R-J1 Panel 1 Formal Proof Packet — Zero-Clamp Adiabatic Bridge & Variational `env`-Gated Blind De-Mixing

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves 13 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the exact mathematical foundations of Experiment R-J1 Panel 1:

1. **Variational Envelope-Gated Foundation CLR (`gatedClrDrift η env r c K := env * clrDrift η r c K`):**
   - `gated_clr_zero_premature_starvation`: Distant pairs with `env = 0` experience identically zero
     CLR drift (eliminating R-X16's premature long-range starvation), while aligned pairs (`clrCostSlope r K < c`)
     strictly amplify (`0 < gatedClrDrift`) for EVERY `env > 0` — even when `0 < env < 4 / r`.
   - `gated_clr_dichotomy_any_pos_env`: At any `env > 0`, unaligned pairs (`c ≤ c_max < 4 / r`)
     strictly starve (`gatedClrDrift < 0`) while aligned pairs (`clrCostSlope r K < c`) strictly amplify.
   - `gated_clr_dissipation_nonneg`: Nonnegative variational dissipation `env * (c - clrCostSlope r K) * gatedClrDrift ≥ 0`.

2. **Exact Mirror `Ω ↦ -Ω` Equivariance & Symmetric Force Cancellation:**
   - `waveProp_transpose_and_group`: Orthogonality and additive group law of `exp(t • Ω)` on `so(D)`.
   - `mirror_wave_exact_equivariance`: For a faithful crystal `Q_k = exp(n_k • A) q₀` (`Aᵀ = -A`) and its
     mirror twin `Q'_k = exp((S - n_k) • A) q₀`, evaluating the mirror branch at `-Ω` reproduces the
     exact pairwise wave alignment of the forward branch at `+Ω` (`c'(−Ω) = c(+Ω)` identically).
   - `symmetric_mirror_zero_deriv_at_origin`: Any even differentiable objective `s ↦ f s + f (-s)`
     has identically zero first derivative at `s = 0` (the continuous Lie-algebra analog of Euler's
     `Demix.lean::antisym_inv_vanish`, formalizing why frozen equal-weight mirror clashes stall at `Ω = 0`).

3. **Fixed-Point-Free Galois Affine Automorphisms, Involution Orbits & Exact Coherent Twin Lock:**
   - `galois_affine_bijective_fixed_point_free_z30`: `n ↦ (7 n + 1) mod 30` on `Fin 30` is bijective and fixed-point-free.
   - `galois_affine_involution_fpf_z30`: `n ↦ (11 n + 5) mod 30` on `Fin 30` is a bijective, fixed-point-free
     involution (`f (f n) = n`), partitioning `Z_30` into 15 disjoint 2-cycles so rival-invariant held sets
     exist cleanly outside any contiguous 7-site seed patch with zero periodic comb aliasing.
   - `galois_affine_bijective_fixed_point_free_z42`: `n ↦ (5 n + 1) mod 42` on `Fin 42` is bijective and fixed-point-free.
   - `galois_wave_exact_lock`: Under `Q'_k = exp((m n_k + b) • A) q₀`, carrier `Ω_m = (m / a) • A`
     achieves exact pairwise lock `⟨Q'_j, exp((x_j - x_i) Ω_m) Q'_i⟩ = ‖q₀‖²`, proving both branches
     of the 50/50 Galois clash are equally 100% coherent.

4. **Tier-1 Pure Physical Cliff Separation, Conditional Autonomous Ascent & Rank-1 Null Holm Bounds:**
   - `tier1_gap_exact_branch_separation`: Whenever winning-branch scores lie in `[hi, top]`, rival-branch
     scores lie in `[bot, lo]`, and both internal spreads sit strictly below `hi - lo`, every cross-branch
     gap strictly exceeds every within-branch gap.
   - `zero_clamp_gated_autonomous_ascent`: Conditional continuous-time `MonotoneOn F_tot (Set.Icc T_auto T_end)`
     under the assumed chain-rule derivative decomposition with nonnegative geometric/carrier dissipation
     and positive `env`-gated Foundation CLR springs.
   - `sign_test_holm_rank1_bounds_rj1`: Exact `Nat.choose` conservative rank-1 (first-step multiplier `m`,
     no-ties) null binomial tail bounds for `n = 24` Holm-4 (`0.001` at `21/24`, `0.01` at `20/24`, `0.05` at
     `19/24`) and Holm-3 (`0.001` at `21/24`, `0.05` at `18/24`) — NOT statistical power under an alternative.
-/

namespace Platonic.BlindWaveDemix

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Variational Envelope-Gated Foundation CLR -/

/-- Variational envelope-gated Foundation CLR drift corresponding to
`F_wave = ∑ env_{ij} (K_{ij} c_{ij} - Φ_r(K_{ij}))`. -/
def gatedClrDrift (η env r c K : ℝ) : ℝ :=
  env * clrDrift η r c K

/-- Zero Premature Starvation & Active-From-Onset Amplification:
Under variational `env`-gated Foundation CLR (`η > 0, r > 0, K > 0`):
  (1) Distant pairs outside the reach window (`env = 0`) experience zero drift (`gatedClrDrift = 0`).
  (2) Any aligned pair (`clrCostSlope r K < c`) strictly amplifies (`0 < gatedClrDrift`) for EVERY
      `env > 0` — even when `0 < env < 4 / r`. -/
theorem gated_clr_zero_premature_starvation (η r c K : ℝ)
    (hη : 0 < η) (hr : 0 < r) (hK : 0 < K) :
    gatedClrDrift η 0 r c K = 0 ∧
    (∀ env : ℝ, 0 < env → clrCostSlope r K < c → 0 < gatedClrDrift η env r c K) := by
  constructor
  · simp [gatedClrDrift]
  · intro env henv hgt
    unfold gatedClrDrift
    have hR0_pos : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    have hdrift : 0 < clrDrift η r c K := by
      rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
      nlinarith
    exact mul_pos henv hdrift

/-- Exact Active-From-Onset Dichotomy at ANY `env > 0`:
  (1) Unaligned / rival pairs (`c ≤ c_max < 4 / r`) strictly starve (`gatedClrDrift < 0`).
  (2) Aligned pairs (`clrCostSlope r K < c`) strictly amplify (`0 < gatedClrDrift`). -/
theorem gated_clr_dichotomy_any_pos_env (η env r : ℝ)
    (hη : 0 < η) (henv : 0 < env) (hr : 0 < r) :
    (∀ c_max c K : ℝ, c_max < 4 / r → c ≤ c_max → 0 < K → gatedClrDrift η env r c K < 0) ∧
    (∀ c K : ℝ, 0 < K → clrCostSlope r K < c → 0 < gatedClrDrift η env r c K) := by
  constructor
  · intro c_max c K hthr hc hK
    unfold gatedClrDrift
    have hR0_pos : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
    have hslope_gt : 4 / r < clrCostSlope r K := by
      unfold clrCostSlope
      rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
      nlinarith
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    have hdrift : clrDrift η r c K < 0 := by
      rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
      nlinarith
    exact mul_neg_of_pos_of_neg henv hdrift
  · intro c K hK hgt
    exact (gated_clr_zero_premature_starvation η r c K hη hr hK).2 env henv hgt

/-- Pointwise Variational Dissipation Nonnegativity for `env`-gated Foundation CLR (`env ≥ 0`). -/
lemma gated_clr_dissipation_nonneg (η env r c K : ℝ)
    (hη : 0 ≤ η) (_henv : 0 ≤ env) (hr : 0 < r) (hK : 0 < K) :
    0 ≤ env * (c - clrCostSlope r K) * gatedClrDrift η env r c K := by
  unfold gatedClrDrift
  rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
  have h1 : env * (c - clrCostSlope r K) * (env * (-clrMobility η K * (clrCostSlope r K - c))) =
      env ^ 2 * clrMobility η K * (c - clrCostSlope r K) ^ 2 := by ring
  rw [h1]
  have hmob : 0 ≤ clrMobility η K := clrMobility_nonneg η K hη hK
  positivity

/-! ## Section 2: Mirror `Ω ↦ -Ω` Equivariance & Symmetric Origin Cancellation -/

/-- Real matrix exponential propagator `exp(t • Ω)` on `so(D)`. -/
def waveProp {D : ℕ} (t : ℝ) (Ω : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  NormedSpace.exp (t • Ω)

/-- Skew-symmetric matrix exponential orthogonality and additive group law. -/
lemma waveProp_transpose_and_group {D : ℕ} (Ω : Matrix (Fin D) (Fin D) ℝ) (hΩ : Ωᵀ = -Ω) (s t : ℝ) :
    (waveProp t Ω)ᵀ = waveProp (-t) Ω ∧
    waveProp (s + t) Ω = waveProp s Ω * waveProp t Ω := by
  unfold waveProp
  constructor
  · rw [← Matrix.exp_transpose, Matrix.transpose_smul, hΩ, smul_neg, neg_smul]
  · have hcomm : Commute (s • Ω) (t • Ω) := by
      unfold Commute SemiconjBy
      simp [smul_smul, mul_comm]
    rw [add_smul]
    exact Matrix.exp_add_of_commute _ _ hcomm

private lemma dot_mulVec_adj {D : ℕ} (M : Matrix (Fin D) (Fin D) ℝ) (u v : Fin D → ℝ) :
    dot (M.mulVec u) v = dot u (Mᵀ.mulVec v) := by
  unfold dot
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun c _ => ?_
  ring

private lemma dot_symm_local {D : ℕ} (u v : Fin D → ℝ) : dot u v = dot v u := by
  unfold dot
  exact Finset.sum_congr rfl fun i _ => mul_comm (u i) (v i)

/-- Exact Mirror Wave Equivariance (`Ω ↦ -Ω`):
For a faithful crystal `Q_k = exp(n_k • A) q₀` (`Aᵀ = -A`) and its mirror reflection
`Q'_k = exp((S - n_k) • A) q₀` coupled to linear positions `x_k = a * n_k` via ANY skew-symmetric
carrier `Ω` commuting with `A` (in particular any carrier in the Cartan subalgebra of `A`),
evaluating the mirror branch at `-Ω` reproduces the EXACT pairwise alignment of the forward branch at `+Ω`. -/
theorem mirror_wave_exact_equivariance {W D : ℕ}
    (A Ω : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ = -A) (hΩ : Ωᵀ = -Ω)
    (hcomm : Commute A Ω) (q₀ : Fin D → ℝ) (a S : ℝ) (n : Fin W → ℝ) (i j : Fin W) :
    let x : Fin W → ℝ := fun k => a * n k
    let Q : Fin W → Fin D → ℝ := fun k => (waveProp (n k) A).mulVec q₀
    let Q' : Fin W → Fin D → ℝ := fun k => (waveProp (S - n k) A).mulVec q₀
    dot (Q' j) ((waveProp (x j - x i) (-Ω)).mulVec (Q' i)) =
      dot (Q j) ((waveProp (x j - x i) Ω).mulVec (Q i)) := by
  intro x Q Q'
  have hLHS_adj :
      dot (Q' j) ((waveProp (x j - x i) (-Ω)).mulVec (Q' i)) =
      dot q₀ (((waveProp (S - n j) A)ᵀ * (waveProp (x j - x i) (-Ω) * waveProp (S - n i) A)).mulVec q₀) := by
    show dot ((waveProp (S - n j) A).mulVec q₀)
      ((waveProp (x j - x i) (-Ω)).mulVec ((waveProp (S - n i) A).mulVec q₀)) = _
    rw [dot_mulVec_adj, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  have hRHS_adj :
      dot (Q j) ((waveProp (x j - x i) Ω).mulVec (Q i)) =
      dot q₀ (((waveProp (n j) A)ᵀ * (waveProp (x j - x i) Ω * waveProp (n i) A)).mulVec q₀) := by
    show dot ((waveProp (n j) A).mulVec q₀)
      ((waveProp (x j - x i) Ω).mulVec ((waveProp (n i) A).mulVec q₀)) = _
    rw [dot_mulVec_adj, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [hLHS_adj, hRHS_adj]
  have h_comm_exp : ∀ (s t : ℝ) (M : Matrix (Fin D) (Fin D) ℝ), Commute A M →
      waveProp s A * waveProp t M = waveProp t M * waveProp s A := by
    intro s t M hAM
    unfold waveProp
    have h1 : Commute (s • A) (t • M) := (hAM.smul_left s).smul_right t
    rw [← Matrix.exp_add_of_commute _ _ h1, add_comm, Matrix.exp_add_of_commute _ _ h1.symm]
  have hcomm_neg : Commute A (-Ω) := hcomm.neg_right
  -- Simplify RHS matrix to exp((n_i - n_j) • A + (x_j - x_i) • Ω)
  have hR_mat :
      (waveProp (n j) A)ᵀ * (waveProp (x j - x i) Ω * waveProp (n i) A) =
      NormedSpace.exp ((n i - n j) • A + (x j - x i) • Ω) := by
    rw [(waveProp_transpose_and_group A hA 0 (n j)).1]
    rw [← h_comm_exp (n i) (x j - x i) Ω hcomm]
    rw [← Matrix.mul_assoc, ← (waveProp_transpose_and_group A hA (-n j) (n i)).2]
    have h1 : -n j + n i = n i - n j := by ring
    rw [h1]
    unfold waveProp
    have hc : Commute ((n i - n j) • A) ((x j - x i) • Ω) := (hcomm.smul_left _).smul_right _
    exact (Matrix.exp_add_of_commute _ _ hc).symm
  -- Simplify LHS matrix to exp(-((n_i - n_j) • A + (x_j - x_i) • Ω))
  have hL_mat :
      (waveProp (S - n j) A)ᵀ * (waveProp (x j - x i) (-Ω) * waveProp (S - n i) A) =
      (NormedSpace.exp ((n i - n j) • A + (x j - x i) • Ω))ᵀ := by
    rw [(waveProp_transpose_and_group A hA 0 (S - n j)).1]
    rw [← h_comm_exp (S - n i) (x j - x i) (-Ω) hcomm_neg]
    rw [← Matrix.mul_assoc, ← (waveProp_transpose_and_group A hA (-(S - n j)) (S - n i)).2]
    have h1 : -(S - n j) + (S - n i) = -(n i - n j) := by ring
    rw [h1]
    unfold waveProp
    have hc : Commute ((-(n i - n j)) • A) ((x j - x i) • (-Ω)) := (hcomm_neg.smul_left _).smul_right _
    rw [← Matrix.exp_add_of_commute _ _ hc, ← Matrix.exp_transpose]
    congr 1
    rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_smul, hA, hΩ]
    simp only [smul_neg, neg_smul]
  rw [hL_mat, hR_mat, ← dot_mulVec_adj, dot_symm_local]

/-- Exact Zero Derivative of Symmetric Mirror Sum at the Origin:
Any differentiable objective `f` combined symmetrically with its mirror reflection `s ↦ f s + f (-s)`
has identically zero derivative at `s = 0` (the continuous Lie-algebra analog of `antisym_inv_vanish`). -/
theorem symmetric_mirror_zero_deriv_at_origin (f : ℝ → ℝ) (f' : ℝ)
    (hf : HasDerivAt f f' 0) :
    HasDerivAt (fun s => f s + f (-s)) 0 0 := by
  have hf0 : HasDerivAt f f' (-(0 : ℝ)) := by simpa using hf
  have hneg : HasDerivAt (fun s : ℝ => f (-s)) (-f') 0 := by
    convert hf0.comp (0 : ℝ) (hasDerivAt_neg (0 : ℝ)) using 1
    ring
  have hsum : HasDerivAt (fun s : ℝ => f s + f (-s)) (f' + -f') 0 := hf.add hneg
  convert hsum using 1
  ring

/-! ## Section 3: Fixed-Point-Free Galois Affine Automorphisms & Exact Twin Lock -/

/-- `n ↦ (7 n + 1) mod 30` on `Fin 30` is bijective and has ZERO fixed points. -/
theorem galois_affine_bijective_fixed_point_free_z30 :
    let f : Fin 30 → Fin 30 := fun n => ⟨(7 * n.val + 1) % 30, Nat.mod_lt _ (by decide)⟩
    Function.Bijective f ∧ (∀ n : Fin 30, f n ≠ n) := by
  intro f
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · have hinj : ∀ a b : Fin 30, f a = f b → a = b := by decide
    exact hinj
  · have hsurj : ∀ y : Fin 30, ∃ x : Fin 30, f x = y := by decide
    exact hsurj
  · decide

/-- `n ↦ (11 n + 5) mod 30` on `Fin 30` is a bijective, fixed-point-free Galois involution
(`f (f n) = n`), partitioning `Fin 30` into 15 disjoint 2-cycles for rival-invariant held splits. -/
theorem galois_affine_involution_fpf_z30 :
    let f : Fin 30 → Fin 30 := fun n => ⟨(11 * n.val + 5) % 30, Nat.mod_lt _ (by decide)⟩
    Function.Bijective f ∧ (∀ n : Fin 30, f n ≠ n) ∧ (∀ n : Fin 30, f (f n) = n) := by
  intro f
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · have hinj : ∀ a b : Fin 30, f a = f b → a = b := by decide
    exact hinj
  · have hsurj : ∀ y : Fin 30, ∃ x : Fin 30, f x = y := by decide
    exact hsurj
  · decide
  · decide

/-- `n ↦ (5 n + 1) mod 42` on `Fin 42` is bijective and has ZERO fixed points. -/
theorem galois_affine_bijective_fixed_point_free_z42 :
    let f : Fin 42 → Fin 42 := fun n => ⟨(5 * n.val + 1) % 42, Nat.mod_lt _ (by decide)⟩
    Function.Bijective f ∧ (∀ n : Fin 42, f n ≠ n) := by
  intro f
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · have hinj : ∀ a b : Fin 42, f a = f b → a = b := by decide
    exact hinj
  · have hsurj : ∀ y : Fin 42, ∃ x : Fin 42, f x = y := by decide
    exact hsurj
  · decide

/-- Exact Galois Rival Wave Lock:
For any skew-symmetric compact crystal `Q'_k = exp((m * n_k + b) • A) q₀` (`Aᵀ = -A`) coupled to
linear positions `x_k = a * n_k` (`a ≠ 0`), the rescaled carrier `Ω_m = (m / a) • A` achieves exact
pairwise crystal alignment `⟨Q'_j, exp((x_j - x_i) Ω_m) Q'_i⟩ = ⟨q₀, q₀⟩`, proving the affine Galois
twin branch is 100% as coherent as the identity branch. -/
theorem galois_wave_exact_lock {W D : ℕ}
    (A : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ = -A) (q₀ : Fin D → ℝ)
    (a m b : ℝ) (ha : a ≠ 0) (n : Fin W → ℝ) (i j : Fin W) :
    let x : Fin W → ℝ := fun k => a * n k
    let Q' : Fin W → Fin D → ℝ := fun k => (waveProp (m * n k + b) A).mulVec q₀
    let Ω_m : Matrix (Fin D) (Fin D) ℝ := (m / a) • A
    dot (Q' j) ((waveProp (x j - x i) Ω_m).mulVec (Q' i)) = dot q₀ q₀ := by
  intro x Q' Ω_m
  have hΩ_step : (x j - x i) • Ω_m = (m * (n j - n i)) • A := by
    show (a * n j - a * n i) • ((m / a) • A) = _
    rw [smul_smul]
    congr 1
    field_simp [ha]
  have h1 : waveProp (x j - x i) Ω_m = waveProp (m * (n j - n i)) A := by
    unfold waveProp; rw [hΩ_step]
  have hQ_lhs :
      dot (Q' j) ((waveProp (x j - x i) Ω_m).mulVec (Q' i)) =
      dot q₀ (((waveProp (m * n j + b) A)ᵀ * (waveProp (x j - x i) Ω_m * waveProp (m * n i + b) A)).mulVec q₀) := by
    show dot ((waveProp (m * n j + b) A).mulVec q₀)
      ((waveProp (x j - x i) Ω_m).mulVec ((waveProp (m * n i + b) A).mulVec q₀)) = _
    rw [dot_mulVec_adj, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [hQ_lhs, h1]
  have ht := (waveProp_transpose_and_group A hA 0 (m * n j + b)).1
  have hg1 := (waveProp_transpose_and_group A hA (m * (n j - n i)) (m * n i + b)).2
  have hg2 := (waveProp_transpose_and_group A hA (-(m * n j + b)) (m * (n j - n i) + (m * n i + b))).2
  rw [ht, ← hg1, ← hg2]
  have hexp : -(m * n j + b) + (m * (n j - n i) + (m * n i + b)) = 0 := by ring
  rw [hexp]
  unfold waveProp
  simp

/-! ## Section 4: Tier-1 Pure Physical Cliff Separation, Autonomous Ascent & Rank-1 Null Holm Bounds -/

/-- Tier-1 Pure Physical Cliff Separation:
If winning-branch candidate scores all lie in `[hi, top]`, rival-branch scores all lie in `[bot, lo]`,
and both within-branch spreads sit strictly below the cross-branch gap `hi - lo`, then EVERY cross-branch
difference strictly exceeds EVERY within-branch difference — guaranteeing the unique largest adjacent
sorted gap falls cleanly between the two branches with zero threshold tuning. -/
theorem tier1_gap_exact_branch_separation {M : ℕ}
    (score : Fin M → ℝ) (inWin : Fin M → Prop) (bot lo hi top : ℝ)
    (hwin : ∀ u, inWin u → hi ≤ score u ∧ score u ≤ top)
    (hriv : ∀ u, ¬ inWin u → bot ≤ score u ∧ score u ≤ lo)
    (hgap_hi : top - hi < hi - lo)
    (hgap_lo : lo - bot < hi - lo) :
    (∀ u v, inWin u → ¬ inWin v → hi - lo ≤ score u - score v) ∧
    (∀ u v, inWin u → inWin v → score u - score v < hi - lo) ∧
    (∀ u v, ¬ inWin u → ¬ inWin v → score u - score v < hi - lo) := by
  refine ⟨?_, ?_, ?_⟩
  · intro u v hu hv
    have h1 := (hwin u hu).1
    have h2 := (hriv v hv).2
    linarith
  · intro u v hu hv
    have h1 := (hwin u hu).2
    have h2 := (hwin v hv).1
    linarith
  · intro u v hu hv
    have h1 := (hriv u hu).2
    have h2 := (hriv v hv).1
    linarith

/-- Conditional Zero-Clamp Autonomous Ascent Theorem (`env`-gated Foundation CLR):
On any post-schedule zero-clamp, zero-external-work interval `[T_auto, T_end]` satisfying the assumed
chain-rule derivative decomposition with nonnegative geometric/carrier dissipation, nonnegative pair
envelopes `env t i j ≥ 0`, and positive `env`-gated Foundation CLR springs, total Free Coherence Capital
is nondecreasing (`MonotoneOn F_tot (Set.Icc T_auto T_end)`). -/
theorem zero_clamp_gated_autonomous_ascent {E_ar E_fi W : ℕ}
    (r η_ar η_fi η_w w_scale T_auto T_end : ℝ)
    (hr : 0 < r) (hη_ar : 0 ≤ η_ar) (hη_fi : 0 ≤ η_fi) (hη_w : 0 ≤ η_w) (hw : 0 ≤ w_scale)
    (F_tot D_geom D_Om : ℝ → ℝ)
    (c_ar K_ar : ℝ → Fin E_ar → ℝ)
    (c_fi K_fi : ℝ → Fin E_fi → ℝ)
    (env_w c_w K_w : ℝ → Fin W → Fin W → ℝ)
    (hD_geom : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_geom t)
    (hD_Om : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_Om t)
    (hK_ar_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_ar t e)
    (hK_fi_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_fi t e)
    (henv_nn : ∀ t ∈ Set.Icc T_auto T_end, ∀ i j, 0 ≤ env_w t i j)
    (hK_w_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ i j, i ≠ j → 0 < K_w t i j)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_tot
      (D_geom t + D_Om t
        + ∑ e : Fin E_ar, (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e)
        + ∑ e : Fin E_fi, (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e)
        + (1 / 2 : ℝ) * w_scale *
            ∑ i : Fin W, ∑ j : Fin W,
              if i = j then 0
              else env_w t i j * (c_w t i j - clrCostSlope r (K_w t i j)) *
                gatedClrDrift η_w (env_w t i j) r (c_w t i j) (K_w t i j)) t) :
    MonotoneOn F_tot (Set.Icc T_auto T_end) := by
  have hcont : ContinuousOn F_tot (Set.Icc T_auto T_end) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc T_auto T_end), 0 ≤ deriv F_tot t := by
    intro t ht
    have hmem : t ∈ Set.Icc T_auto T_end := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 := hD_geom t hmem
    have h2 := hD_Om t hmem
    have h3 : 0 ≤ ∑ e : Fin E_ar,
        (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e) :=
      Finset.sum_nonneg fun e _ => by
        have hg := gated_clr_dissipation_nonneg η_ar 1 r (c_ar t e) (K_ar t e) hη_ar (by norm_num) hr (hK_ar_pos t hmem e)
        simpa [gatedClrDrift] using hg
    have h4 : 0 ≤ ∑ e : Fin E_fi,
        (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e) :=
      Finset.sum_nonneg fun e _ => by
        have hg := gated_clr_dissipation_nonneg η_fi 1 r (c_fi t e) (K_fi t e) hη_fi (by norm_num) hr (hK_fi_pos t hmem e)
        simpa [gatedClrDrift] using hg
    have h5 : 0 ≤ (1 / 2 : ℝ) * w_scale *
        ∑ i : Fin W, ∑ j : Fin W,
          if i = j then 0
          else env_w t i j * (c_w t i j - clrCostSlope r (K_w t i j)) *
            gatedClrDrift η_w (env_w t i j) r (c_w t i j) (K_w t i j) := by
      refine mul_nonneg (by positivity) ?_
      refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
      by_cases hij : i = j
      · simp [hij]
      · simp only [hij, ↓reduceIte]
        exact gated_clr_dissipation_nonneg η_w (env_w t i j) r (c_w t i j) (K_w t i j)
          hη_w (henv_nn t hmem i j) hr (hK_w_pos t hmem i j hij)
    linarith
  exact monotoneOn_of_deriv_nonneg (convex_Icc T_auto T_end) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

/-- Exact Combinatorial Conservative Rank-1 Null Holm Sign-Test Bounds (`n = 24`, no ties):
Verifies conservative first-step (rank-1 multiplier `m`, no-ties) null binomial tail bounds —
NOT statistical power under an alternative distribution (later step-down ranks carry multipliers `< m`):
  - Holm-4: `21/24` clears `0.001`, `20/24` clears `0.01`, `19/24` clears `0.05` at rank 1.
  - Holm-3: `21/24` clears `0.001`, `18/24` clears `0.05` at rank 1. -/
theorem sign_test_holm_rank1_bounds_rj1 :
    (4 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (3 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (3 * (Nat.choose 24 18 + Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) := by
  decide

end
end Platonic.BlindWaveDemix
