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
# Lean 4 Failure Diagnosis of Experiment `R-J20` (`OppositeWorldFailureAnalysis.lean`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) and proves 8
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) explaining the exact mathematical mechanisms
behind Experiment `R-J20`'s sealed `4×`-clutter conductance failure (`g4_dc32_4x_recovery_and_uncloaking`),
its boundary-capture forensics, its `SO(8)` vs. `SO(2)^4` concentration law, and its static-baseline
scope boundaries:

1. **`captured_vertex_energy_deficit_and_dead_bond_trap`:**
   Explains why captured electrode vertices (`g4_dc32_r1`, `r2`) remain permanently trapped even
   at `T = 880` and why forming captures (`g4_dc32_r4`: `0.0114 → 0.432`) worsen rather than fade:
   (a) globally, a sheet-locked vertex (`d_s ≥ 2` aligned bonds at `K*` plus 1 dead clutter wire
   at `ε`, omitting the other `d_c - 1` dead clutter wires whose maintenance costs cancel
   identically up to `O(ε d_c)` alignment terms) has strictly higher Free Coherence Capital than
   the 1-wire captured state; (b) locally, in the exact dead-sheet-bond limit (`K_s = 0`) with the
   captured wire at `K*`, ANY smooth `O(D)` curve `U(τ)` through the captured frame `U(0)` with
   nonzero velocity `U'(0) ≠ 0` has exact zero first derivative and strictly negative second
   derivative `-(K* / D) ‖U'(0)‖_F² < 0` (a strict local maximum with zero restoring torque from
   dead bonds); and (c) inside the capture basin (`c_sheet ≤ 4/r`, `c_wire > 4/r`,
   `0 < K_wire < K_*(c_wire)`), `Foundation.CLR` simultaneously drives every sheet bond strictly
   downward (`clrDrift < 0`) and the captured clutter wire strictly upward (`clrDrift > 0`).
2. **`boundary_vs_bulk_force_snr_quadratic_law`:**
   Static frozen-snapshot (`K_s = K_c`, pre-aligned sheet neighbors) mean-field handicap law
   consistent with `R-J20`'s rim-first detachment ordering (`13/384` rim vs `0/1152` bulk at `4×`,
   where `x ∈ {0, 7, 8, 15}` have `d_s = 5` and bulk columns have `d_s = 8`, with `x ∈ {7, 8}`
   also carrying 3 frustrated seam wires and clutter degree fluctuating `18–51` around mean `32`):
   (a) exact Frobenius cosine identity `cos²Θ(α I + E, I) = 1 / (1 + ‖E‖_F² / (α² D))` for any
   traceless field `E`, coinciding with the exact `O(D)` polar-factor alignment for isotropic
   skew-tangent clutter (`Eᵀ = -E`, `Eᵀ E = σ² I`); (b) exact equivalence with `Foundation.CLR`'s
   `4 / r` floor: `cos²Θ > (4/r)² ↔ SNR := α² D / ‖E‖_F² > 16 / (r² - 16)` (`= 16 / 9` at `r = 5`);
   and (c) under `α = d_s K_s / D` and `‖E‖_F² = d_c K_c² / D`, exact `SNR = (d_s² / d_c)(K_s / K_c)²`,
   giving a `64/25 = 2.56×` relative bulk-over-rim handicap (`8²/32 = 2 > 16/9 > 25/32 = 5²/32`).
   **Scope caveat:** This static Frobenius law is a relative-vulnerability measure, NOT a sharp
   dynamical pass/fail threshold for `R-J20` — in the sealed archive `0/384` rim sites detached at
   `2×` (`SNR = 1.56 < 16/9`) and `3×` (`SNR = 1.04 < 16/9`), and only `3.4%` (`13/384`) detached
   at `4×`, because nonlinear `O(D)` polar projection beats linear Frobenius cosine on non-skew
   Haar clutter (`0.843` vs `0.782` at Rim `2×`) and living `CLR` evaporates clutter (`K_c < K_s`)
   dynamically while frames settle.
3. **`series_path_exact_effective_conductance_lower_bound`:**
   Closes `R-J20` Theorem 8(2)'s unit-drop restriction by proving the exact Rayleigh / Cauchy–Schwarz
   series-path lower bound for **every** pinned potential `V` (including the exact relaxed harmonic
   potential defining DC effective conductance `G_eff`): any active simple path `e_0, …, e_{ℓ-1}`
   from a `0`-volt pin to a `1`-volt pin forces `(∑ t, (k (e_t))⁻¹)⁻¹ ≤ ∑ e, k e * (V(src e) - V(dst e))²`.
   For a single captured electrode wire at `K*` reaching the opposite electrode in `ℓ ≤ 8` healthy
   `K*` hops (`G_hom = (48/15) K*`), this forces `G_eff / G_hom ≥ 5/128 > 0.039 ≫ 10⁻³` even with
   `K_seam ≡ 0` and every other clutter wire identically zero.
4. **`dead_end_detached_leaf_zero_conductance_contribution`:**
   Explains why captured dead-end interior leaves in `r1` and `r4` carried `0%` of the leak current:
   for any unpinned vertex `w` attached to the active network by at most one nonzero bond `e_* = (w, u)`,
   setting `V'(w) = V(u)` preserves all pin boundary values and strictly drops Dirichlet energy by
   `k e_* * (V w - V u)²`; hence at any harmonic minimizer (`k e_* > 0`), `V w = V u` and the leaf
   wire dissipates identically zero power.
5. **`abelian_torus_linear_vs_nonabelian_quadratic_concentration`:**
   Proves the exact trace-concentration law separating linear `1/(2k) = 1/D` torus scaling from
   `1/D²` scaling (taken as input from `R-J20` Thm 7): (a) for `k ≥ 1` uncorrelated zero-mean angle
   cosines with second moment `1/2`, the normalized trace of `SO(2)^k ⊂ SO(2k)` has exact second
   moment `1 / (2k) = 1 / D`; (b) constructs the explicit finite family `torusC4Mat : (Fin k → Fin 4) → Mat(2k)`
   of commuting orthogonal matrices (`Uᵀ U = I`, `U₁ U₂ = U₂ U₁`) with exact discrete mean-squared
   normalized trace `1 / (2k)`; and (c) proves `1 / (2k) = 1 / D² ↔ 2k = D²` (`k = 32, 2k = 64`
   for `D = 8`).
6. **`bipartite_triangle_free_blindness_and_noisy_holonomy_amplification`:**
   Characterizes structural regimes where one-pass local 3-cycle holonomy fails or degrades:
   (a) on any bipartite buried graph (such as a standard 2D `NN` square or 3D `NN` cubic lattice),
   zero buried edges belong to a pure buried 3-cycle; (b) in a small-angle scalar noise model of
   three uncorrelated zero-mean edge perturbations of variance `σ²`, triangle holonomy amplifies
   variance exactly `3×` (`E[(ξ₁ + ξ₂ - ξ₃)²] = 3 σ²`); and (c) proves the exact orthogonal
   Frobenius triangle bound `‖W₁ W₂ W₃ - I‖_F ≤ ‖W₁ - I‖_F + ‖W₂ - I‖_F + ‖W₃ - I‖_F`.
7. **`sheet_locked_basin_positive_invariance_and_capture_race`:**
   Continuous-time `Foundation.CLR` ODE invariance and decay bounds under supplied alignment
   inequalities (no time-step discretization, separatrix, or SNR law is formalized here):
   (a) subcritical clutter (`c ≤ c_lo < 4/r`) decays exponentially; (b) once a sheet bond maintains
   `c ≥ c_hi > 4/r` with `K(0) ≥ K_*(c_hi)`, `[K_*(c_hi), ∞)` is positively invariant
   (`∀ t ∈ [0, T], K_*(c_hi) ≤ K(t)`), preventing dead-bond starvation; and (c) conversely, any
   bond held subcritical (`c ≤ c_bad < 4/r`) decays exponentially toward zero.
8. **`foundation_failure_analysis_bridge_rj20`:**
   Direct `Foundation` anchor bundling separate upstream invocations of `CliffordMotherPrimitive`,
   `JointCoherenceAscent` (`U(1)` ascent), `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`,
   and Rung-2 Module 92.
-/

namespace Platonic.OppositeWorldFailureAnalysis

open scoped BigOperators Function Matrix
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

/-- Real Frobenius inner product `∑ a b, A a b * B a b = (Aᵀ * B).trace`. -/
def frobInner {D : ℕ} (A B : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ a : Fin D, ∑ b : Fin D, A a b * B a b

/-- Squared Frobenius norm `‖A‖_F² = ∑ a b, (A a b)²`. -/
def frobNormSq {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  frobInner A A

/-- Frobenius norm `‖A‖_F = √(∑ a b, (A a b)²)`. -/
def frobNorm {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  Real.sqrt (frobNormSq A)

private lemma frobInner_eq_trace {D : ℕ} (A B : Matrix (Fin D) (Fin D) ℝ) :
    frobInner A B = (Aᵀ * B).trace := by
  unfold frobInner
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

private lemma frobNormSq_nonneg {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) :
    0 ≤ frobNormSq A := by
  unfold frobNormSq frobInner
  exact Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => mul_self_nonneg (A a b)

private lemma frobNormSq_pos_of_ne_zero {D : ℕ} {A : Matrix (Fin D) (Fin D) ℝ} (hA : A ≠ 0) :
    0 < frobNormSq A := by
  have hex : ∃ a b : Fin D, A a b ≠ 0 := by
    by_contra hall
    push Not at hall
    apply hA
    ext a b
    exact hall a b
  obtain ⟨a0, b0, hab0⟩ := hex
  unfold frobNormSq frobInner
  have hsq : 0 < A a0 b0 * A a0 b0 := mul_self_pos.mpr hab0
  have hrow : 0 < ∑ b : Fin D, A a0 b * A a0 b :=
    Finset.sum_pos' (fun b _ => mul_self_nonneg _) ⟨b0, Finset.mem_univ b0, hsq⟩
  exact Finset.sum_pos' (fun a _ => Finset.sum_nonneg fun b _ => mul_self_nonneg _)
    ⟨a0, Finset.mem_univ a0, hrow⟩

private lemma frobInner_mul_right_orth {D : ℕ} {Q A B : Matrix (Fin D) (Fin D) ℝ}
    (hQ : Q * Qᵀ = 1) :
    frobInner (A * Q) (B * Q) = frobInner A B := by
  rw [frobInner_eq_trace, frobInner_eq_trace, Matrix.transpose_mul, Matrix.mul_assoc,
    Matrix.trace_mul_comm Qᵀ, Matrix.mul_assoc, Matrix.mul_assoc, hQ, Matrix.mul_one]

private lemma frobNorm_triangle {D : ℕ} (A B : Matrix (Fin D) (Fin D) ℝ) :
    frobNorm (A + B) ≤ frobNorm A + frobNorm B := by
  unfold frobNorm
  have hA : 0 ≤ frobNormSq A := frobNormSq_nonneg A
  have hB : 0 ≤ frobNormSq B := frobNormSq_nonneg B
  have hcs : frobInner A B ≤ Real.sqrt (frobNormSq A) * Real.sqrt (frobNormSq B) := by
    have hsq : (frobInner A B) ^ 2 ≤ frobNormSq A * frobNormSq B := by
      have h1 : (∑ p : Fin D × Fin D, A p.1 p.2 * B p.1 p.2) ^ 2 ≤
          (∑ p : Fin D × Fin D, (A p.1 p.2) ^ 2) * (∑ p : Fin D × Fin D, (B p.1 p.2) ^ 2) :=
        Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin D × Fin D))
          (fun p => A p.1 p.2) (fun p => B p.1 p.2)
      have hL : (∑ p : Fin D × Fin D, A p.1 p.2 * B p.1 p.2) = frobInner A B := by
        rw [Fintype.sum_prod_type]; rfl
      have hRA : (∑ p : Fin D × Fin D, (A p.1 p.2) ^ 2) = frobNormSq A := by
        rw [Fintype.sum_prod_type]; unfold frobNormSq frobInner; simp only [sq]
      have hRB : (∑ p : Fin D × Fin D, (B p.1 p.2) ^ 2) = frobNormSq B := by
        rw [Fintype.sum_prod_type]; unfold frobNormSq frobInner; simp only [sq]
      rw [hL, hRA, hRB] at h1
      exact h1
    have hle := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_mul hA, Real.sqrt_sq_eq_abs] at hle
    exact le_trans (le_abs_self _) hle
  have hexp : frobNormSq (A + B) = frobNormSq A + 2 * frobInner A B + frobNormSq B := by
    unfold frobNormSq frobInner
    simp only [Matrix.add_apply]
    have hpt : ∀ a b : Fin D, (A a b + B a b) * (A a b + B a b) =
        A a b * A a b + 2 * (A a b * B a b) + B a b * B a b := fun a b => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hle_sq : frobNormSq (A + B) ≤ (Real.sqrt (frobNormSq A) + Real.sqrt (frobNormSq B)) ^ 2 := by
    rw [hexp]
    have hsqA : Real.sqrt (frobNormSq A) ^ 2 = frobNormSq A := Real.sq_sqrt hA
    have hsqB : Real.sqrt (frobNormSq B) ^ 2 = frobNormSq B := Real.sq_sqrt hB
    nlinarith
  exact (Real.sqrt_le_iff).mpr ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), hle_sq⟩

/-- Graph Dirichlet energy `∑ e, k e * (V (src e) - V (dst e))²`. -/
def dirichletEnergy {n m : ℕ} (g : BondGraph n m) (k : Fin m → ℝ) (V : Fin n → ℝ) : ℝ :=
  ∑ e : Fin m, k e * (V (g.src e) - V (g.dst e)) ^ 2

private lemma fin_sum_telescope : ∀ (ℓ : ℕ) (f : Fin (ℓ + 1) → ℝ),
    ∑ t : Fin ℓ, (f t.succ - f t.castSucc) = f (Fin.last ℓ) - f 0
  | 0, f => by simp
  | ℓ + 1, f => by
    rw [Fin.sum_univ_castSucc]
    have ih := fin_sum_telescope ℓ (fun i => f i.castSucc)
    have hcast : ∀ t : Fin ℓ,
        f t.castSucc.succ - f t.castSucc.castSucc =
          f t.succ.castSucc - f t.castSucc.castSucc := by
      intro t; rfl
    simp_rw [hcast]
    rw [ih]
    have hlast : (Fin.last ℓ).castSucc = (Fin.last ℓ).castSucc := rfl
    simp only [Fin.succ_last, Fin.castSucc_zero]
    ring

/-! ### Theorem 1: Captured-Vertex Global Capital Deficit & Local Dead-Bond Trap -/

/-- Theorem 1: Captured-Vertex Energy Deficit & Permanent Local Dead-Bond Trap.
Explains why captured electrode vertices (`g4_dc32_r1`, `r2`) stay permanently trapped and why
forming captures (`g4_dc32_r4`) actively worsen over time:
(1) Global Capital Deficit: comparing `d_s ≥ 2` aligned sheet bonds at `K*` (plus 1 dead clutter
    wire at `ε`) against the 1-wire captured state (1 aligned clutter wire at `K*` plus `d_s` dead
    sheet bonds at `ε`; the other `d_c - 1` dead clutter wires are omitted as their maintenance
    costs cancel identically up to `O(ε d_c)` alignment terms), Free Coherence Capital strictly
    favors the sheet-locked state whenever `ε * (1 - c_c) ≤ (d_s - 1) * surplus(ε)` (or whenever
    `c_s ≤ c_c` and `ε > 0`);
(2) Local `O(D)` Trapping Basin: once the `d_s` sheet bonds have decayed to `0` while the
    captured clutter wire stays at `K* > 0`, ANY smooth orthogonal curve `U : ℝ → O(D)` through
    the captured frame `U(0)` with nonzero velocity `U'(0) ≠ 0` has exact first derivative `0`
    and exact strictly negative second derivative `-(K* / D) ‖U'(0)‖_F² < 0`;
(3) Positive-Feedback Growth inside the Capture Basin: when `c_sheet ≤ 4/r` and `c_wire > 4/r`
    with `0 < K_wire < K_*(c_wire)`, `Foundation.CLR` simultaneously drives every sheet bond
    strictly downward (`clrDrift < 0`) and the captured clutter wire strictly upward (`clrDrift > 0`). -/
theorem captured_vertex_energy_deficit_and_dead_bond_trap
    {r K_star ε : ℝ} (hr : 4 < r) (hKs : 0 < K_star) (hrest : clrCostSlope r K_star = 1)
    (hε : 0 < ε) (hεK : ε < K_star) :
    let surplus := (K_star - clrCost r K_star) - (ε - clrCost r ε)
    -- (1) Positive single-bond surplus & global Free-Capital deficit of 1-wire capture (d_s ≥ 2)
    (0 < surplus ∧
      ∀ (d_s : ℕ) (c_s c_c : ℝ), 2 ≤ d_s → c_s ≤ 1 → -1 ≤ c_c →
        let F_sheet := (d_s : ℝ) * (K_star - clrCost r K_star) + (ε * c_c - clrCost r ε)
        let F_cap := (K_star - clrCost r K_star) + (d_s : ℝ) * (ε * c_s - clrCost r ε)
        F_sheet - F_cap = ((d_s : ℝ) - 1) * surplus + ε * ((d_s : ℝ) * (1 - c_s) - (1 - c_c)) ∧
        (ε * (1 - c_c) ≤ ((d_s : ℝ) - 1) * surplus → F_cap < F_sheet ∨
          (ε * (1 - c_c) = ((d_s : ℝ) - 1) * surplus ∧ c_s = 1)) ∧
        (c_s ≤ c_c → F_cap < F_sheet)) ∧
    -- (2) Local O(D) trapping basin: ANY smooth curve on O(D) through U(0) with U'(0) ≠ 0
    --     has exact 0 first derivative and strictly negative second derivative -(K*/D)‖U'(0)‖_F² < 0
    (∀ {D : ℕ}, 0 < D → ∀ (U U' : ℝ → Matrix (Fin D) (Fin D) ℝ)
      (U''0 : Matrix (Fin D) (Fin D) ℝ),
      (∀ τ, (U τ)ᵀ * U τ = 1) →
      U' 0 ≠ 0 →
      (∀ τ a b, HasDerivAt (fun s => U s a b) (U' τ a b) τ) →
      (∀ a b, HasDerivAt (fun s => U' s a b) (U''0 a b) 0) →
      let F_wire := fun τ => (K_star / (D : ℝ)) * ((U τ)ᵀ * U 0).trace
      let F_wire' := fun τ => (K_star / (D : ℝ)) * ((U' τ)ᵀ * U 0).trace
      HasDerivAt F_wire 0 0 ∧
      HasDerivAt F_wire' (-(K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 ∧
      -(K_star / (D : ℝ)) * frobNormSq (U' 0) < 0) ∧
    -- (3) Positive-feedback capture growth inside the capture basin (explaining r4 worsening!)
    (∀ {η c_sheet c_wire K_wire K_wire_eq k_s : ℝ},
      0 < η → 0 < k_s → 0 < K_wire → 0 < K_wire_eq →
      c_sheet ≤ 4 / r → clrCostSlope r K_wire_eq = c_wire → K_wire < K_wire_eq →
      clrDrift η r c_sheet k_s < 0 ∧ 0 < clrDrift η r c_wire K_wire) := by
  intro surplus
  have hr_pos : 0 < r := by linarith
  have hU : ∀ x, 0 < x → HasDerivAt (clrCost r) (clrCostSlope r x) x :=
    fun x hx => clrCost_hasDerivAt r x hx
  have hs : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr_pos
  have hsurp_pos : 0 < surplus := by
    have hlt := bondEnergy_lt_of_ne hU hs hKs hε hrest (ne_of_lt hεK)
    unfold bondEnergy at hlt
    dsimp only [surplus]
    linarith
  refine ⟨⟨hsurp_pos, ?_⟩, ?_, ?_⟩
  · intro d_s c_s c_c hds hcs hcc
    have hds_r : (2 : ℝ) ≤ (d_s : ℝ) := by exact_mod_cast hds
    refine ⟨by dsimp only [surplus]; ring, ?_, ?_⟩
    · intro hle
      have hdiff_eq :
          ((d_s : ℝ) * (K_star - clrCost r K_star) + (ε * c_c - clrCost r ε)) -
            ((K_star - clrCost r K_star) + (d_s : ℝ) * (ε * c_s - clrCost r ε)) =
          ((d_s : ℝ) - 1) * surplus + ε * ((d_s : ℝ) * (1 - c_s) - (1 - c_c)) := by
        dsimp only [surplus]; ring
      by_cases hcs_lt : c_s < 1
      · left
        have hpos1 : 0 < ε * ((d_s : ℝ) * (1 - c_s)) :=
          mul_pos hε (mul_pos (by linarith) (by linarith))
        linarith
      · have hcs_eq : c_s = 1 := le_antisymm hcs (not_lt.mp hcs_lt)
        by_cases hstrict : ε * (1 - c_c) < ((d_s : ℝ) - 1) * surplus
        · left; rw [hcs_eq] at hdiff_eq ⊢; linarith
        · right; exact ⟨le_antisymm hle (not_lt.mp hstrict), hcs_eq⟩
    · intro hsc
      have hdiff_eq :
          ((d_s : ℝ) * (K_star - clrCost r K_star) + (ε * c_c - clrCost r ε)) -
            ((K_star - clrCost r K_star) + (d_s : ℝ) * (ε * c_s - clrCost r ε)) =
          ((d_s : ℝ) - 1) * surplus + ε * (((d_s : ℝ) - 1) * (1 - c_s) + (c_c - c_s)) := by
        dsimp only [surplus]; ring
      have h1 : 0 < ((d_s : ℝ) - 1) * surplus := mul_pos (by linarith) hsurp_pos
      have h2 : 0 ≤ ε * (((d_s : ℝ) - 1) * (1 - c_s) + (c_c - c_s)) :=
        mul_nonneg hε.le (add_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith))
      linarith
  · intro D hD U U' U''0 hU_orth hU'ne hderU hderU'
    have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
    have htr_eq : ∀ (M : Matrix (Fin D) (Fin D) ℝ),
        (Mᵀ * U 0).trace = ∑ a : Fin D, ∑ b : Fin D, M b a * U 0 b a := by
      intro M
      simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
    have htr_deriv : ∀ (f : ℝ → Matrix (Fin D) (Fin D) ℝ) (M0 : Matrix (Fin D) (Fin D) ℝ),
        (∀ a b, HasDerivAt (fun τ => f τ a b) (M0 a b) 0) →
        HasDerivAt (fun τ => (K_star / (D : ℝ)) * ((f τ)ᵀ * U 0).trace)
          ((K_star / (D : ℝ)) * (M0ᵀ * U 0).trace) 0 := by
      intro f M0 hfg
      have hsum : HasDerivAt (fun τ => ∑ a : Fin D, ∑ b : Fin D, f τ b a * U 0 b a)
          (∑ a : Fin D, ∑ b : Fin D, M0 b a * U 0 b a) 0 := by
        refine HasDerivAt.fun_sum fun a _ => HasDerivAt.fun_sum fun b _ => ?_
        simpa using (hfg b a).mul_const (U 0 b a)
      have hmul := hsum.const_mul (K_star / (D : ℝ))
      simpa only [← htr_eq] using hmul
    -- Differentiate the exact O(D) constraint ((U τ)ᵀ * U τ) a a = 1 twice
    have hcol_norm : ∀ (a : Fin D) (τ : ℝ), ∑ c : Fin D, U τ c a * U τ c a = 1 := by
      intro a τ
      have h1 := congrFun (congrFun (hU_orth τ) a) a
      simpa [Matrix.mul_apply, Matrix.transpose_apply] using h1
    have hcol_d1 : ∀ (a : Fin D) (τ : ℝ),
        ∑ c : Fin D, (U' τ c a * U τ c a + U τ c a * U' τ c a) = 0 := by
      intro a τ
      have hd_g : HasDerivAt (fun s => ∑ c : Fin D, U s c a * U s c a)
          (∑ c : Fin D, (U' τ c a * U τ c a + U τ c a * U' τ c a)) τ := by
        refine HasDerivAt.fun_sum fun c _ => ?_
        exact (hderU τ c a).mul (hderU τ c a)
      have hd_c : HasDerivAt (fun s => ∑ c : Fin D, U s c a * U s c a) 0 τ := by
        have hfun : (fun s => ∑ c : Fin D, U s c a * U s c a) = fun _ => (1 : ℝ) :=
          funext (hcol_norm a)
        rw [hfun]
        exact hasDerivAt_const τ (1 : ℝ)
      exact hd_g.unique hd_c
    have hcol_d2 : ∀ (a : Fin D),
        ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) = 0 := by
      intro a
      have hd_g : HasDerivAt (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a))
          (∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a))) 0 := by
        refine HasDerivAt.fun_sum fun c _ => ?_
        have h1 := (hderU' c a).mul (hderU 0 c a)
        have h2 := (hderU 0 c a).mul (hderU' c a)
        convert h1.add h2 using 1
        ring
      have hd_c : HasDerivAt (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a)) 0 0 := by
        have hfun : (fun s => ∑ c : Fin D, (U' s c a * U s c a + U s c a * U' s c a)) =
            fun _ => (0 : ℝ) := funext (hcol_d1 a)
        rw [hfun]
        exact hasDerivAt_const 0 (0 : ℝ)
      exact hd_g.unique hd_c
    have htr1 : ((U' 0)ᵀ * U 0).trace = 0 := by
      have hsum0 : ∑ a : Fin D, ∑ c : Fin D, (U' 0 c a * U 0 c a + U 0 c a * U' 0 c a) = 0 :=
        Finset.sum_eq_zero fun a _ => hcol_d1 a 0
      have h2tr : ∑ a : Fin D, ∑ c : Fin D, (U' 0 c a * U 0 c a + U 0 c a * U' 0 c a) =
          2 * ((U' 0)ᵀ * U 0).trace := by
        rw [htr_eq]
        have hpt : ∀ a c : Fin D, U' 0 c a * U 0 c a + U 0 c a * U' 0 c a =
            2 * (U' 0 c a * U 0 c a) := fun a c => by ring
        simp_rw [hpt, ← Finset.mul_sum]
      linarith
    have htr2 : (U''0ᵀ * U 0).trace = -frobNormSq (U' 0) := by
      have hsum0 : ∑ a : Fin D, ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) = 0 :=
        Finset.sum_eq_zero fun a _ => hcol_d2 a
      have hsplit : ∑ a : Fin D, ∑ c : Fin D, (2 * (U''0 c a * U 0 c a) + 2 * (U' 0 c a * U' 0 c a)) =
          2 * (U''0ᵀ * U 0).trace + 2 * frobNormSq (U' 0) := by
        rw [htr_eq]
        unfold frobNormSq frobInner
        simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun a c => U' 0 c a * U' 0 c a)]
      linarith
    have hd1 : HasDerivAt (fun τ => (K_star / (D : ℝ)) * ((U τ)ᵀ * U 0).trace) 0 0 := by
      have h := htr_deriv U (U' 0) (hderU 0)
      rw [htr1, mul_zero] at h
      exact h
    have hd2 : HasDerivAt (fun τ => (K_star / (D : ℝ)) * ((U' τ)ᵀ * U 0).trace)
        (-(K_star / (D : ℝ)) * frobNormSq (U' 0)) 0 := by
      have h := htr_deriv U' U''0 hderU'
      rw [htr2] at h
      convert h using 1
      ring
    have hneg : -(K_star / (D : ℝ)) * frobNormSq (U' 0) < 0 := by
      have h1 : 0 < K_star / (D : ℝ) := div_pos hKs hD_pos
      have h2 : 0 < frobNormSq (U' 0) := frobNormSq_pos_of_ne_zero hU'ne
      nlinarith
    exact ⟨hd1, hd2, hneg⟩
  · intro η c_sheet c_wire K_wire K_wire_eq k_s hη hks hKw hKweq hcs_le hrest_w hKw_lt
    refine ⟨clrDrift_neg_of_le_four_div hη hr_pos hcs_le hks, ?_⟩
    rw [clrDrift_eq_mobility_form η r c_wire K_wire hKw hr_pos.ne']
    unfold clrMobility
    have hR0 : 0 < R0 K_wire := div_pos (I1_pos K_wire hKw) (I0_pos K_wire)
    have hsl : clrCostSlope r K_wire < clrCostSlope r K_wire_eq :=
      hs (Set.mem_Ioi.mpr hKw) (Set.mem_Ioi.mpr hKweq) hKw_lt
    rw [hrest_w] at hsl
    nlinarith [mul_pos hη hR0]

/-! ### Theorem 2: Boundary vs. Bulk Force-SNR Quadratic Law (`2.56×` Rim Handicap) -/

/-- Theorem 2: Boundary vs. Bulk Static Mean-Field Force-SNR Handicap Law.
A frozen-snapshot (`K_s = K_c`, pre-aligned sheet neighbors) mean-field handicap model consistent
with `R-J20`'s rim-first detachment ordering (`d_s = 5` on `x ∈ {0, 7, 8, 15}` vs `d_s = 8` in
bulk; seam columns `x ∈ {7, 8}` also carry 3 frustrated seam wires, and clutter degree fluctuates
`18–51` around mean `32` at `4×`):
(1) Exact Frobenius cosine identity for `S + E = α I_D + E` with traceless noise `E.trace = 0`,
    plus exact coincidence with the true `O(D)` polar-factor alignment `c = (1/D) Tr((U*)ᵀ I_D)`
    whenever `E` is an isotropic skew-tangent field (`Eᵀ = -E`, `Eᵀ E = σ² I_D`);
(2) Exact equivalence with `Foundation.CLR`'s survival cutoff `4 / r`: alignment clears `4 / r`
    iff `SNR := α² D / ‖E‖_F² > 16 / (r² - 16)` (`= 16 / 9` at `r = 5`);
(3) Under `α = d_s K_s / D` and isotropic clutter scale `‖E‖_F² = d_c K_c² / D`, proves
    `SNR = (d_s² / d_c) (K_s / K_c)²`, exact `64/25 = 2.56×` bulk-over-boundary handicap, and
    the static snapshot inequality `5²/32 < 16/9 < 8²/32`.
Scope caveat: this static Frobenius cutoff is a relative-vulnerability measure, NOT a sharp
dynamical pass/fail threshold (`R-J20` had `0/384` rim detachments at `2×` and `3×` despite rim
SNR `1.56` and `1.04 < 16/9`, and `13/384` at `4×`), because nonlinear `O(D)` polar projection
outperforms linear Frobenius cosine on non-skew Haar clutter and living `CLR` evaporates clutter
dynamically while frames settle. -/
theorem boundary_vs_bulk_force_snr_quadratic_law
    {D : ℕ} (hD : 0 < D) {α : ℝ} (hα : 0 < α)
    (E : Matrix (Fin D) (Fin D) ℝ) (hEtr : E.trace = 0) :
    let I_D : Matrix (Fin D) (Fin D) ℝ := 1
    let G := α • I_D + E
    -- (1) Exact Frobenius Pythagorean identity, cosine-squared alignment formula, and exact
    --     coincidence with the O(D) polar-factor alignment for isotropic skew-tangent clutter
    (frobNormSq G = α ^ 2 * (D : ℝ) + frobNormSq E ∧
      frobInner G I_D = α * (D : ℝ) ∧
      (frobInner G I_D) ^ 2 / (frobNormSq G * frobNormSq I_D) =
        1 / (1 + frobNormSq E / (α ^ 2 * (D : ℝ))) ∧
      (∀ {σ : ℝ}, Eᵀ = -E → Eᵀ * E = (σ ^ 2) • I_D →
        let U_star := (Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ • G
        U_starᵀ * U_star = I_D ∧
        ((U_starᵀ * I_D).trace / (D : ℝ)) ^ 2 =
          1 / (1 + frobNormSq E / (α ^ 2 * (D : ℝ))))) ∧
    -- (2) Exact Foundation.CLR 4/r survival cutoff equivalence (r > 4, nonzero clutter E)
    (∀ {r : ℝ}, 4 < r → 0 < frobNormSq E →
      let snr := (α ^ 2 * (D : ℝ)) / frobNormSq E
      ((4 / r) ^ 2 < 1 / (1 + frobNormSq E / (α ^ 2 * (D : ℝ))) ↔
        16 / (r ^ 2 - 16) < snr)) ∧
    -- (3) Exact quadratic degree SNR law & R-J20 4x bulk-vs-boundary phase split (r = 5)
    (∀ {d_s d_c K_s K_c : ℝ}, 0 < d_c → 0 < K_c →
      (((d_s * K_s / (D : ℝ)) ^ 2 * (D : ℝ)) / (d_c * K_c ^ 2 / (D : ℝ)) =
        (d_s ^ 2 / d_c) * (K_s / K_c) ^ 2) ∧
      ((8 : ℝ) ^ 2 / d_c) / ((5 : ℝ) ^ 2 / d_c) = 64 / 25 ∧
      (16 : ℝ) / ((5 : ℝ) ^ 2 - 16) < (8 : ℝ) ^ 2 / 32 ∧
      (5 : ℝ) ^ 2 / 32 < (16 : ℝ) / ((5 : ℝ) ^ 2 - 16)) := by
  intro I_D G
  have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hD_ne : (D : ℝ) ≠ 0 := hD_pos.ne'
  have hα_ne : α ≠ 0 := hα.ne'
  have htrI : frobNormSq I_D = (D : ℝ) := by
    rw [frobNormSq, frobInner_eq_trace]
    simp [I_D, Matrix.trace, Matrix.diag_apply]
  have hIE : frobInner I_D E = 0 := by
    rw [frobInner_eq_trace]
    simpa [I_D] using hEtr
  have hEI : frobInner E I_D = 0 := by
    rw [frobInner_eq_trace]
    simpa [I_D, Matrix.trace_transpose] using hEtr
  have hG_norm : frobNormSq G = α ^ 2 * (D : ℝ) + frobNormSq E := by
    unfold frobNormSq frobInner
    have hpt : ∀ a b : Fin D, G a b * G a b =
        α ^ 2 * (I_D a b * I_D a b) + 2 * α * (I_D a b * E a b) + E a b * E a b := by
      intro a b; dsimp only [G]; simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    have h1 : (∑ a : Fin D, ∑ b : Fin D, I_D a b * I_D a b) = (D : ℝ) := htrI
    have h2 : (∑ a : Fin D, ∑ b : Fin D, I_D a b * E a b) = 0 := hIE
    rw [h1, h2]
    ring
  have hG_in : frobInner G I_D = α * (D : ℝ) := by
    unfold frobInner
    have hpt : ∀ a b : Fin D, G a b * I_D a b = α * (I_D a b * I_D a b) + E a b * I_D a b := by
      intro a b; dsimp only [G]; simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    have h1 : (∑ a : Fin D, ∑ b : Fin D, I_D a b * I_D a b) = (D : ℝ) := htrI
    have h2 : (∑ a : Fin D, ∑ b : Fin D, E a b * I_D a b) = 0 := hEI
    rw [h1, h2]
    ring
  have hsig_pos : 0 < α ^ 2 * (D : ℝ) := mul_pos (sq_pos_of_pos hα) hD_pos
  have hcos_eq : (frobInner G I_D) ^ 2 / (frobNormSq G * frobNormSq I_D) =
      1 / (1 + frobNormSq E / (α ^ 2 * (D : ℝ))) := by
    rw [hG_in, hG_norm, htrI]
    have hden1 : α ^ 2 * (D : ℝ) + frobNormSq E ≠ 0 := by linarith [frobNormSq_nonneg E]
    have hden2 : 1 + frobNormSq E / (α ^ 2 * (D : ℝ)) ≠ 0 := by
      have : 0 ≤ frobNormSq E / (α ^ 2 * (D : ℝ)) := div_nonneg (frobNormSq_nonneg E) hsig_pos.le
      linarith
    field_simp [hD_ne, hα_ne, hden1, hden2]
  have hpolar : ∀ {σ : ℝ}, Eᵀ = -E → Eᵀ * E = (σ ^ 2) • I_D →
      let U_star := (Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ • G
      U_starᵀ * U_star = I_D ∧
      ((U_starᵀ * I_D).trace / (D : ℝ)) ^ 2 =
        1 / (1 + frobNormSq E / (α ^ 2 * (D : ℝ))) := by
    intro σ hEskew hEiso U_star
    have hrad_pos : 0 < α ^ 2 + σ ^ 2 := by positivity
    have hsq_pos : 0 < Real.sqrt (α ^ 2 + σ ^ 2) := Real.sqrt_pos.mpr hrad_pos
    have hGTG : Gᵀ * G = (α ^ 2 + σ ^ 2) • I_D := by
      dsimp only [G, I_D]
      rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one, hEskew]
      have hEE : -E * E = (σ ^ 2) • (1 : Matrix (Fin D) (Fin D) ℝ) := by
        simpa [I_D, hEskew] using hEiso
      calc (α • (1 : Matrix (Fin D) (Fin D) ℝ) + -E) * (α • 1 + E)
          = (α • (1 : Matrix (Fin D) (Fin D) ℝ)) * (α • 1) +
            (α • (1 : Matrix (Fin D) (Fin D) ℝ)) * E +
            (-E) * (α • (1 : Matrix (Fin D) (Fin D) ℝ)) + (-E) * E := by
              rw [add_mul, mul_add, mul_add]; abel
        _ = (α ^ 2) • (1 : Matrix (Fin D) (Fin D) ℝ) + α • E + -(α • E) + (σ ^ 2) • 1 := by
              simp only [hEE, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one,
                smul_smul, smul_neg, sq]
        _ = (α ^ 2 + σ ^ 2) • (1 : Matrix (Fin D) (Fin D) ℝ) := by
              rw [add_smul]; abel
    have horth : U_starᵀ * U_star = I_D := by
      dsimp only [U_star]
      rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, hGTG, smul_smul, smul_smul]
      have hcoef : (Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ * (Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ * (α ^ 2 + σ ^ 2) = 1 := by
        have hsq : Real.sqrt (α ^ 2 + σ ^ 2) ^ 2 = α ^ 2 + σ ^ 2 := Real.sq_sqrt hrad_pos.le
        field_simp [hsq_pos.ne']
        linarith
      rw [hcoef, one_smul]
    have hEnorm : frobNormSq E = σ ^ 2 * (D : ℝ) := by
      rw [frobNormSq, frobInner_eq_trace, hEiso, Matrix.trace_smul, smul_eq_mul]
      simp [I_D, Matrix.trace, Matrix.diag_apply]
    have htrU : (U_starᵀ * I_D).trace = (Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ * (α * (D : ℝ)) := by
      dsimp only [U_star]
      rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul, ← frobInner_eq_trace, hG_in]
    refine ⟨horth, ?_⟩
    rw [htrU, hEnorm]
    have hsq : Real.sqrt (α ^ 2 + σ ^ 2) ^ 2 = α ^ 2 + σ ^ 2 := Real.sq_sqrt hrad_pos.le
    have hden : 1 + σ ^ 2 * (D : ℝ) / (α ^ 2 * (D : ℝ)) ≠ 0 := by
      have : 0 ≤ σ ^ 2 * (D : ℝ) / (α ^ 2 * (D : ℝ)) := by positivity
      linarith
    have h1 : (((Real.sqrt (α ^ 2 + σ ^ 2))⁻¹ * (α * (D : ℝ))) / (D : ℝ)) ^ 2 =
        α ^ 2 / (α ^ 2 + σ ^ 2) := by
      rw [div_pow, mul_pow, inv_pow, hsq]
      field_simp [hD_ne, hrad_pos.ne']
    rw [h1]
    field_simp [hD_ne, hα_ne, hrad_pos.ne', hden]
  refine ⟨⟨hG_norm, hG_in, hcos_eq, hpolar⟩, ?_, ?_⟩
  · intro r hr hEpos snr
    have hr_pos : 0 < r := by linarith
    have hr2_pos : 0 < r ^ 2 - 16 := by nlinarith
    have hsnr_pos : 0 < snr := div_pos hsig_pos hEpos
    have hrecip : frobNormSq E / (α ^ 2 * (D : ℝ)) = 1 / snr := by
      dsimp only [snr]; field_simp [hsig_pos.ne', hEpos.ne']
    rw [hrecip]
    constructor
    · intro hlt
      have h1 : (4 / r) ^ 2 * (1 + 1 / snr) < 1 := by
        rwa [lt_div_iff₀ (by positivity)] at hlt
      have h2 : 16 * (snr + 1) < r ^ 2 * snr := by
        have h1' : (16 / r ^ 2) * ((snr + 1) / snr) < 1 := by
          have : (4 / r) ^ 2 * (1 + 1 / snr) = (16 / r ^ 2) * ((snr + 1) / snr) := by
            field_simp [hr_pos.ne', hsnr_pos.ne']; ring
          linarith
        have hden : 0 < r ^ 2 * snr := mul_pos (sq_pos_of_pos hr_pos) hsnr_pos
        have hrew : (16 / r ^ 2) * ((snr + 1) / snr) = 16 * (snr + 1) / (r ^ 2 * snr) := by
          field_simp [hr_pos.ne', hsnr_pos.ne']
        rw [hrew, div_lt_one hden] at h1'
        exact h1'
      rw [div_lt_iff₀ hr2_pos]
      linarith
    · intro hlt
      rw [div_lt_iff₀ hr2_pos] at hlt
      have hden : 0 < r ^ 2 * snr := mul_pos (sq_pos_of_pos hr_pos) hsnr_pos
      have h1 : 16 * (snr + 1) / (r ^ 2 * snr) < 1 := (div_lt_one hden).mpr (by linarith)
      have hrew : (4 / r) ^ 2 * (1 + 1 / snr) = 16 * (snr + 1) / (r ^ 2 * snr) := by
        field_simp [hr_pos.ne', hsnr_pos.ne']; ring
      rw [lt_div_iff₀ (by positivity), hrew]
      exact h1
  · intro d_s d_c K_s K_c hdc hKc
    refine ⟨?_, ?_, by norm_num, by norm_num⟩
    · field_simp [hD_ne, hdc.ne', hKc.ne']
    · field_simp [hdc.ne']; norm_num

/-! ### Theorem 3: Exact Series-Path Effective Conductance Lower Bound (Closing `R-J20` Thm 8(2)) -/

/-- Theorem 3: Rayleigh / Cauchy–Schwarz Series-Path Lower Bound on Exact Relaxed Conductance.
Closes `R-J20` Theorem 8(2)'s unit-drop restriction: for **every** potential `V` pinned at `0` on
`u 0` and `1` on `u (Fin.last ℓ)` (including the exact relaxed harmonic minimizer defining DC
effective conductance `G_eff`), ANY active simple path of `ℓ ≥ 1` edges with positive conductances
`k (path t) > 0` forces `(∑ t, (k (path t))⁻¹)⁻¹ ≤ dirichletEnergy g k V`.
Concretely, a single captured electrode wire at `K*` joined to the opposite electrode by at most
`ℓ ≤ 8` healthy `K*` hops forces `G_eff / G_hom ≥ 5/128 > 0.039 ≫ 10⁻³` even if `K_seam ≡ 0`. -/
theorem series_path_exact_effective_conductance_lower_bound
    {n m ℓ : ℕ} (hℓ : 0 < ℓ) (g : BondGraph n m) (k : Fin m → ℝ)
    (hk_nn : ∀ e, 0 ≤ k e)
    (path : Fin ℓ → Fin m) (hpath_inj : Function.Injective path)
    (u : Fin (ℓ + 1) → Fin n)
    (hconnect : ∀ t : Fin ℓ,
      (g.src (path t) = u t.castSucc ∧ g.dst (path t) = u t.succ) ∨
      (g.src (path t) = u t.succ ∧ g.dst (path t) = u t.castSucc))
    (hk_pos : ∀ t : Fin ℓ, 0 < k (path t))
    (V : Fin n → ℝ) (hV0 : V (u 0) = 0) (hV1 : V (u (Fin.last ℓ)) = 1) :
    (∑ t : Fin ℓ, (k (path t))⁻¹)⁻¹ ≤ dirichletEnergy g k V ∧
    (∀ K_star : ℝ, 0 < K_star → (∀ t : Fin ℓ, K_star ≤ k (path t)) →
      K_star / (ℓ : ℝ) ≤ dirichletEnergy g k V ∧
      (ℓ ≤ 8 → (5 : ℝ) / 128 ≤ dirichletEnergy g k V / ((48 / 15 : ℝ) * K_star))) := by
  -- Step 1: Telescoping voltage drop along the path equals 1
  have htele : ∑ t : Fin ℓ, (V (u t.succ) - V (u t.castSucc)) = 1 := by
    have h := fin_sum_telescope ℓ (fun i => V (u i))
    rw [hV1, hV0, sub_zero] at h
    exact h
  -- Step 2: Cauchy-Schwarz along the series path
  have hR_pos : 0 < ∑ t : Fin ℓ, (k (path t))⁻¹ := by
    refine Finset.sum_pos (fun t _ => inv_pos.mpr (hk_pos t)) ?_
    exact Finset.univ_nonempty_iff.mpr ⟨⟨0, hℓ⟩⟩
  have hcs : (1 : ℝ) ^ 2 ≤
      (∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2) *
        (∑ t : Fin ℓ, (k (path t))⁻¹) := by
    have h1 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun t : Fin ℓ => Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc)))
      (fun t : Fin ℓ => (Real.sqrt (k (path t)))⁻¹)
    have hlhs : ∑ t : Fin ℓ,
        (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) *
          (Real.sqrt (k (path t)))⁻¹ = 1 := by
      have hpt : ∀ t : Fin ℓ,
          (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) *
            (Real.sqrt (k (path t)))⁻¹ = V (u t.succ) - V (u t.castSucc) := by
        intro t
        have hsqne : Real.sqrt (k (path t)) ≠ 0 := (Real.sqrt_pos.mpr (hk_pos t)).ne'
        field_simp [hsqne]
      simp_rw [hpt]
      exact htele
    have hr1 : ∀ t : Fin ℓ,
        (Real.sqrt (k (path t)) * (V (u t.succ) - V (u t.castSucc))) ^ 2 =
          k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 := by
      intro t
      rw [mul_pow, Real.sq_sqrt (hk_pos t).le]
    have hr2 : ∀ t : Fin ℓ, ((Real.sqrt (k (path t)))⁻¹) ^ 2 = (k (path t))⁻¹ := by
      intro t
      rw [inv_pow, Real.sq_sqrt (hk_pos t).le]
    rw [hlhs] at h1
    simp_rw [hr1, hr2] at h1
    exact h1
  -- Step 3: Path Dirichlet energy ≤ total graph Dirichlet energy (all edge terms ≥ 0)
  have hpath_le :
      ∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 ≤ dirichletEnergy g k V := by
    have hrew : ∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 =
        ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2 := by
      refine Finset.sum_congr rfl fun t _ => ?_
      rcases hconnect t with ⟨hs, hd⟩ | ⟨hs, hd⟩
      · rw [hs, hd]; ring
      · rw [hs, hd]
    rw [hrew]
    unfold dirichletEnergy
    have hsub : Finset.image path Finset.univ ⊆ Finset.univ := Finset.subset_univ _
    calc ∑ t : Fin ℓ, k (path t) * (V (g.src (path t)) - V (g.dst (path t))) ^ 2
        = ∑ e ∈ Finset.image path Finset.univ, k e * (V (g.src e) - V (g.dst e)) ^ 2 := by
          rw [Finset.sum_image (fun a _ b _ hab => hpath_inj hab)]
      _ ≤ ∑ e : Fin m, k e * (V (g.src e) - V (g.dst e)) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub (fun e _ _ => mul_nonneg (hk_nn e) (sq_nonneg _))
  have hmain : (∑ t : Fin ℓ, (k (path t))⁻¹)⁻¹ ≤ dirichletEnergy g k V := by
    have h1 : (∑ t : Fin ℓ, (k (path t))⁻¹)⁻¹ ≤
        ∑ t : Fin ℓ, k (path t) * (V (u t.succ) - V (u t.castSucc)) ^ 2 := by
      rw [inv_le_iff_one_le_mul₀' hR_pos]
      simpa [mul_comm] using hcs
    exact le_trans h1 hpath_le
  refine ⟨hmain, ?_⟩
  intro K_star hKs hkKs
  have hℓ_pos : (0 : ℝ) < (ℓ : ℝ) := by exact_mod_cast hℓ
  have hR_le : ∑ t : Fin ℓ, (k (path t))⁻¹ ≤ (ℓ : ℝ) / K_star := by
    calc ∑ t : Fin ℓ, (k (path t))⁻¹
        ≤ ∑ _t : Fin ℓ, K_star⁻¹ :=
          Finset.sum_le_sum fun t _ => (inv_le_inv₀ (hk_pos t) hKs).mpr (hkKs t)
      _ = (ℓ : ℝ) * K_star⁻¹ := by simp
      _ = (ℓ : ℝ) / K_star := by rw [div_eq_mul_inv]
  have hK_div_le : K_star / (ℓ : ℝ) ≤ dirichletEnergy g k V := by
    have hinv : ((ℓ : ℝ) / K_star)⁻¹ ≤ (∑ t : Fin ℓ, (k (path t))⁻¹)⁻¹ :=
      (inv_le_inv₀ (div_pos hℓ_pos hKs) hR_pos).mpr hR_le
    rw [inv_div] at hinv
    exact le_trans hinv hmain
  refine ⟨hK_div_le, ?_⟩
  intro hℓ8
  have hℓ8_r : (ℓ : ℝ) ≤ 8 := by exact_mod_cast hℓ8
  have hGhom_pos : 0 < (48 / 15 : ℝ) * K_star := by positivity
  rw [le_div_iff₀ hGhom_pos]
  have h1 : (5 : ℝ) / 128 * ((48 / 15 : ℝ) * K_star) = K_star / 8 := by ring
  rw [h1]
  have h2 : K_star / 8 ≤ K_star / (ℓ : ℝ) :=
    div_le_div_of_nonneg_left hKs.le hℓ_pos hℓ8_r
  exact le_trans h2 hK_div_le

/-! ### Theorem 4: Dead-End Detached Interior Leaf Carries Zero Harmonic Current -/

/-- Theorem 4: Zero Harmonic Conductance Contribution of an Unpinned 1-Wire Captured Leaf.
Explains why detached dead-end clutter leaves in `g4_dc32_r1` and `r4` carried `0%` of the leak
current while captured electrode vertices carried `100%`: if an unpinned vertex `w` has at most
one active incident wire `e_* = (w, u)` (all other edges touching `w` have `k e = 0`), setting
`V' = Function.update V w (V u)` preserves every pin potential (`v ≠ w`) and strictly reduces
Dirichlet energy by `k e_* * (V w - V u)²`. Hence at any harmonic minimizer (`k e_* > 0`),
`V w = V u` and the leaf wire dissipates identically zero power. -/
theorem dead_end_detached_leaf_zero_conductance_contribution
    {n m : ℕ} (g : BondGraph n m) (k : Fin m → ℝ)
    (w u : Fin n) (hwu : w ≠ u) (e_star : Fin m)
    (he_conn : (g.src e_star = w ∧ g.dst e_star = u) ∨ (g.src e_star = u ∧ g.dst e_star = w))
    (hdead : ∀ e : Fin m, e ≠ e_star → (g.src e = w ∨ g.dst e = w) → k e = 0)
    (V : Fin n → ℝ) :
    let V' := Function.update V w (V u)
    (∀ v : Fin n, v ≠ w → V' v = V v) ∧
    dirichletEnergy g k V - dirichletEnergy g k V' = k e_star * (V w - V u) ^ 2 ∧
    (0 < k e_star →
      (∀ W : Fin n → ℝ, (∀ v ≠ w, W v = V v) → dirichletEnergy g k V ≤ dirichletEnergy g k W) →
      V w = V u ∧ k e_star * (V w - V u) ^ 2 = 0) := by
  intro V'
  have hkeep : ∀ v : Fin n, v ≠ w → V' v = V v := fun v hv => Function.update_of_ne hv _ V
  have hVw : V' w = V u := Function.update_self w (V u) V
  have hVu : V' u = V u := hkeep u hwu.symm
  have hdiff : dirichletEnergy g k V - dirichletEnergy g k V' = k e_star * (V w - V u) ^ 2 := by
    unfold dirichletEnergy
    rw [← Finset.sum_sub_distrib]
    have hpt : ∀ e : Fin m,
        k e * (V (g.src e) - V (g.dst e)) ^ 2 - k e * (V' (g.src e) - V' (g.dst e)) ^ 2 =
          if e = e_star then k e_star * (V w - V u) ^ 2 else 0 := by
      intro e
      by_cases he : e = e_star
      · subst he
        simp only [ite_true]
        rcases he_conn with ⟨hs, hd⟩ | ⟨hs, hd⟩
        · rw [hs, hd, hVw, hVu]; ring
        · rw [hs, hd, hVw, hVu]; ring
      · simp only [he, ite_false]
        by_cases htouch : g.src e = w ∨ g.dst e = w
        · rw [hdead e he htouch]; ring
        · push Not at htouch
          rw [hkeep (g.src e) htouch.1, hkeep (g.dst e) htouch.2]; ring
    simp_rw [hpt]
    simp
  refine ⟨hkeep, hdiff, ?_⟩
  intro hkp hmin
  have hle : dirichletEnergy g k V ≤ dirichletEnergy g k V' := hmin V' hkeep
  have hsq_le : k e_star * (V w - V u) ^ 2 ≤ 0 := by linarith
  have hsq_nn : 0 ≤ (V w - V u) ^ 2 := sq_nonneg _
  have hsq_eq : (V w - V u) ^ 2 = 0 := by nlinarith
  have heq : V w = V u := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq_eq)
  exact ⟨heq, by rw [heq]; ring⟩

/-! ### Theorem 5: Abelian Torus `1/D` vs. Non-Abelian `1/D²` Concentration (`C_4^k ⊂ SO(2k)`) -/

/-- Exact `2×2` quarter-turn rotation matrix `q ∈ {0, 1, 2, 3}` (angles `0, π/2, π, 3π/2`). -/
def rot2Quarter (q : Fin 4) : Matrix (Fin 2) (Fin 2) ℝ :=
  match q.val with
  | 0 => ![![1, 0], ![0, 1]]
  | 1 => ![![0, -1], ![1, 0]]
  | 2 => ![![-1, 0], ![0, -1]]
  | _ => ![![0, 1], ![-1, 0]]

/-- Block-diagonal `2k × 2k` real matrix from `k` independent `2×2` blocks. -/
def blockDiag2 {k : ℕ} (X : Fin k → Matrix (Fin 2) (Fin 2) ℝ) :
    Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ :=
  Matrix.of fun i j =>
    if i.val / 2 = j.val / 2 then
      X ⟨i.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
        ⟨i.val % 2, Nat.mod_lt _ (by omega)⟩
        ⟨j.val % 2, Nat.mod_lt _ (by omega)⟩
    else 0

/-- Block-diagonal `2k × 2k` Abelian torus matrix in `C_4^k ⊂ SO(2)^k ⊂ SO(2k)`. -/
def torusC4Mat {k : ℕ} (q : Fin k → Fin 4) : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ :=
  blockDiag2 (fun b => rot2Quarter (q b))

private lemma rot2Quarter_orth (q : Fin 4) :
    (rot2Quarter q)ᵀ * rot2Quarter q = 1 := by
  fin_cases q <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [rot2Quarter, Matrix.mul_apply, Fin.sum_univ_two]

private lemma rot2Quarter_comm (q1 q2 : Fin 4) :
    rot2Quarter q1 * rot2Quarter q2 = rot2Quarter q2 * rot2Quarter q1 := by
  fin_cases q1 <;> fin_cases q2 <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [rot2Quarter, Matrix.mul_apply, Fin.sum_univ_two]

private def quarterCos (q : Fin 4) : ℝ :=
  match q.val with
  | 0 => 1
  | 1 => 0
  | 2 => -1
  | _ => 0

private lemma rot2Quarter_diag_sum (q : Fin 4) :
    rot2Quarter q 0 0 + rot2Quarter q 1 1 = 2 * quarterCos q := by
  fin_cases q <;> norm_num [rot2Quarter, quarterCos]

private lemma sum_quarterCos : ∑ q : Fin 4, quarterCos q = 0 := by
  rw [Fin.sum_univ_four]; norm_num [quarterCos]

private lemma sum_quarterCos_sq : ∑ q : Fin 4, (quarterCos q) ^ 2 = 2 := by
  rw [Fin.sum_univ_four]; norm_num [quarterCos]

private lemma blockDiag2_mul {k : ℕ}
    (A B : Fin k → Matrix (Fin 2) (Fin 2) ℝ) :
    blockDiag2 A * blockDiag2 B = blockDiag2 (fun b => A b * B b) := by
  ext i j
  rw [Matrix.mul_apply]
  unfold blockDiag2
  simp only [Matrix.of_apply]
  by_cases hij : i.val / 2 = j.val / 2
  · rw [if_pos hij]
    let b : Fin k := ⟨i.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
    let e0 : Fin (2 * k) := ⟨2 * b.val, by omega⟩
    let e1 : Fin (2 * k) := ⟨2 * b.val + 1, by omega⟩
    have honly : ∀ t : Fin (2 * k), t ≠ e0 → t ≠ e1 →
        (if i.val / 2 = t.val / 2 then
            A ⟨i.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
              ⟨i.val % 2, Nat.mod_lt _ (by omega)⟩
              ⟨t.val % 2, Nat.mod_lt _ (by omega)⟩
          else 0) *
        (if t.val / 2 = j.val / 2 then
            B ⟨t.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
              ⟨t.val % 2, Nat.mod_lt _ (by omega)⟩
              ⟨j.val % 2, Nat.mod_lt _ (by omega)⟩
          else 0) = 0 := by
      intro t ht0 ht1
      have hne : i.val / 2 ≠ t.val / 2 := by
        intro heq
        have : t.val = 2 * b.val ∨ t.val = 2 * b.val + 1 := by
          change t.val = 2 * (i.val / 2) ∨ t.val = 2 * (i.val / 2) + 1
          omega
        rcases this with h | h
        · exact ht0 (Fin.ext h)
        · exact ht1 (Fin.ext h)
      simp [hne]
    have he01 : e0 ≠ e1 := by intro h; have := congrArg Fin.val h; dsimp [e0, e1] at this; omega
    rw [Finset.sum_eq_add e0 e1 he01 (fun t _ hne => honly t hne.1 hne.2)
      (fun h => absurd (Finset.mem_univ e0) h) (fun h => absurd (Finset.mem_univ e1) h)]
    have hd0 : e0.val / 2 = i.val / 2 := by dsimp [e0, b]; omega
    have hd1 : e1.val / 2 = i.val / 2 := by dsimp [e1, b]; omega
    have hd0j : e0.val / 2 = j.val / 2 := by omega
    have hd1j : e1.val / 2 = j.val / 2 := by omega
    have hm0 : e0.val % 2 = 0 := by dsimp [e0]; omega
    have hm1 : e1.val % 2 = 1 := by dsimp [e1]; omega
    have hidx0 : (⟨e0.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 0 := Fin.ext hm0
    have hidx1 : (⟨e1.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 1 := Fin.ext hm1
    have hbi0 : (⟨e0.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩ : Fin k) = b := Fin.ext hd0
    have hbi1 : (⟨e1.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩ : Fin k) = b := Fin.ext hd1
    rw [if_pos hd0.symm, if_pos hd0j, if_pos hd1.symm, if_pos hd1j]
    simp only [hidx0, hidx1, hbi0, hbi1, Matrix.mul_apply, Fin.sum_univ_two]
    rfl
  · simp only [hij, ite_false]
    refine Finset.sum_eq_zero fun t _ => ?_
    by_cases h1 : i.val / 2 = t.val / 2
    · have h2 : t.val / 2 ≠ j.val / 2 := by omega
      simp [h2]
    · simp [h1]

private lemma blockDiag2_transpose {k : ℕ} (A : Fin k → Matrix (Fin 2) (Fin 2) ℝ) :
    (blockDiag2 A)ᵀ = blockDiag2 (fun b => (A b)ᵀ) := by
  ext i j
  unfold blockDiag2
  simp only [Matrix.transpose_apply, Matrix.of_apply]
  by_cases h : j.val / 2 = i.val / 2
  · have h' : i.val / 2 = j.val / 2 := h.symm
    rw [if_pos h, if_pos h']
    have hb : (⟨j.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩ : Fin k) =
        ⟨i.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩ := Fin.ext h
    rw [hb]
  · have h' : i.val / 2 ≠ j.val / 2 := fun hh => h hh.symm
    rw [if_neg h, if_neg h']

private lemma blockDiag2_one {k : ℕ} :
    blockDiag2 (fun _ : Fin k => (1 : Matrix (Fin 2) (Fin 2) ℝ)) = 1 := by
  ext i j
  unfold blockDiag2
  simp only [Matrix.of_apply]
  by_cases hij : i = j
  · subst hij; rw [if_pos rfl, Matrix.one_apply_eq, Matrix.one_apply_eq]
  · rw [Matrix.one_apply_ne hij]
    by_cases hd : i.val / 2 = j.val / 2
    · simp only [hd, ite_true]
      have hmne : (⟨i.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) ≠
          ⟨j.val % 2, Nat.mod_lt _ (by omega)⟩ := by
        intro h
        apply hij
        have h1 := congrArg Fin.val h
        dsimp at h1
        exact Fin.ext (by omega)
      exact Matrix.one_apply_ne hmne
    · rw [if_neg hd]

/-- Theorem 5: Abelian Torus `O(1/D)` vs. Quadratic `O(1/D²)` Trace Concentration.
Proves the exact linear `1 / (2k) = 1 / D` trace-variance law for `SO(2)^k ⊂ SO(2k)` and compares
it against `1 / D²` scaling (taken as input from `R-J20` Thm 7):
(1) Abstract `SO(2)^k` torus law: `k ≥ 1` uncorrelated zero-mean angle cosines with second moment
    `1/2` give exact normalized-trace second moment `1 / (2k) = 1 / D`;
(2) Explicit finite commuting orthogonal family `torusC4Mat : (Fin k → Fin 4) → Mat(2k)`:
    every element is orthogonal (`Uᵀ U = 1`), every pair commutes, and its exact discrete average
    squared normalized trace equals `1 / (2k)` (group closure and `det = 1` are not separately asserted);
(3) Exact dimension-squaring law: `1 / (2k) = 1 / D² ↔ 2k = D²` (concretely `D = 8 → k = 32, 2k = 64`). -/
theorem abelian_torus_linear_vs_nonabelian_quadratic_concentration :
    -- (1) Abstract SO(2)^k torus law: E[((1/k) ∑ cos θ_b)²] = 1 / (2k)
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      {k : ℕ}, 0 < k → ∀ (f : Fin k → Ω → ℝ),
      (∀ a b, MeasureTheory.Integrable (fun ω => f a ω * f b ω) μ) →
      (∀ a, ∫ ω, f a ω * f a ω ∂μ = 1 / 2) →
      (∀ a b, a ≠ b → ∫ ω, f a ω * f b ω ∂μ = 0) →
      ∫ ω, (((1 : ℝ) / (k : ℝ)) * ∑ b : Fin k, f b ω) ^ 2 ∂μ = 1 / (2 * (k : ℝ))) ∧
    -- (2) Zero-assumption finite Abelian subgroup C_4^k ⊂ SO(2)^k ⊂ SO(2k) witness
    (∀ {k : ℕ}, 0 < k →
      (∀ q : Fin k → Fin 4, (torusC4Mat q)ᵀ * torusC4Mat q = 1) ∧
      (∀ q1 q2 : Fin k → Fin 4, torusC4Mat q1 * torusC4Mat q2 = torusC4Mat q2 * torusC4Mat q1) ∧
      (∑ q : Fin k → Fin 4, (((1 : ℝ) / (2 * (k : ℝ))) * (torusC4Mat q).trace) ^ 2) /
        ((4 : ℝ) ^ k) = 1 / (2 * (k : ℝ))) ∧
    -- (3) Exact dimension-squaring law (SO(D) vs SO(2)^k; D = 8 -> k = 32, D_torus = 64)
    (∀ {D k : ℕ}, 0 < D → 0 < k →
      (1 / (2 * (k : ℝ)) = 1 / ((D : ℝ) ^ 2) ↔ (2 * k : ℝ) = (D : ℝ) ^ 2)) ∧
    ((1 : ℝ) / (2 * 32) = 1 / (8 : ℝ) ^ 2) := by
  refine ⟨?_, ?_, ?_, by norm_num⟩
  · -- Part (1): Abstract SO(2)^k second moment = 1 / (2k)
    intro Ω _ μ k hk f hint hdiag hoff
    have hk_ne : (k : ℝ) ≠ 0 := by positivity
    have hpt : ∀ ω : Ω,
        (((1 : ℝ) / (k : ℝ)) * ∑ b : Fin k, f b ω) ^ 2 =
          (1 / (k : ℝ) ^ 2) * ∑ a : Fin k, ∑ b : Fin k, f a ω * f b ω := by
      intro ω
      rw [mul_pow, sq (∑ b : Fin k, f b ω), Finset.sum_mul_sum]
      ring
    simp_rw [hpt]
    rw [MeasureTheory.integral_const_mul]
    have hint_row : ∀ a : Fin k,
        MeasureTheory.Integrable (fun ω => ∑ b : Fin k, f a ω * f b ω) μ :=
      fun a => MeasureTheory.integrable_finsetSum Finset.univ (fun b _ => hint a b)
    rw [MeasureTheory.integral_finsetSum Finset.univ (fun a _ => hint_row a)]
    have hrow : ∀ a : Fin k,
        ∫ ω, (∑ b : Fin k, f a ω * f b ω) ∂μ = 1 / 2 := by
      intro a
      rw [MeasureTheory.integral_finsetSum Finset.univ (fun b _ => hint a b)]
      rw [Finset.sum_eq_single a]
      · exact hdiag a
      · intro b _ hba; exact hoff a b hba.symm
      · intro ha; exact absurd (Finset.mem_univ a) ha
    simp_rw [hrow]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  · -- Part (2): Explicit finite Abelian subgroup C_4^k ⊂ SO(2)^k ⊂ SO(2k)
    intro k hk
    have hk_ne : (k : ℝ) ≠ 0 := by positivity
    have htr_mat : ∀ q : Fin k → Fin 4,
        (torusC4Mat q).trace = ∑ b : Fin k, 2 * quarterCos (q b) := by
      intro q
      simp only [Matrix.trace, Matrix.diag_apply]
      let f : Fin (2 * k) → ℝ := fun i => torusC4Mat q i i
      have hpair : ∑ i : Fin (2 * k), f i =
          ∑ b : Fin k, (f ⟨2 * b.val, by omega⟩ + f ⟨2 * b.val + 1, by omega⟩) := by
        let e : Fin k × Fin 2 ≃ Fin (2 * k) :=
          { toFun := fun p => ⟨2 * p.1.val + p.2.val, by omega⟩
            invFun := fun i => (⟨i.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩,
              ⟨i.val % 2, Nat.mod_lt _ (by omega)⟩)
            left_inv := fun p => by
              ext <;> dsimp
              · have := p.2.isLt; omega
              · have := p.2.isLt; omega
            right_inv := fun i => by ext; dsimp; omega }
        rw [← Equiv.sum_comp e f, Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Fin.sum_univ_two]
        rfl
      rw [show (∑ i : Fin (2 * k), torusC4Mat q i i) = ∑ i : Fin (2 * k), f i from rfl, hpair]
      refine Finset.sum_congr rfl fun b _ => ?_
      dsimp only [f, torusC4Mat, blockDiag2]
      simp only [Matrix.of_apply, ite_true]
      have hd0 : (2 * b.val) / 2 = b.val := by omega
      have hd1 : (2 * b.val + 1) / 2 = b.val := by omega
      have hm0 : (2 * b.val) % 2 = 0 := by omega
      have hm1 : (2 * b.val + 1) % 2 = 1 := by omega
      have h0 : (⟨(2 * b.val) / 2, Nat.div_lt_of_lt_mul (by omega)⟩ : Fin k) = b := Fin.ext hd0
      have h1 : (⟨(2 * b.val + 1) / 2, Nat.div_lt_of_lt_mul (by omega)⟩ : Fin k) = b := Fin.ext hd1
      have r0 : (⟨(2 * b.val) % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 0 := Fin.ext hm0
      have r1 : (⟨(2 * b.val + 1) % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 1 := Fin.ext hm1
      rw [h0, h1, r0, r1]
      exact rot2Quarter_diag_sum (q b)
    refine ⟨?_, ?_, ?_⟩
    · intro q
      unfold torusC4Mat
      rw [blockDiag2_transpose, blockDiag2_mul]
      simp only [rot2Quarter_orth]
      exact blockDiag2_one
    · intro q1 q2
      unfold torusC4Mat
      rw [blockDiag2_mul, blockDiag2_mul]
      congr 1
      funext b
      exact rot2Quarter_comm (q1 b) (q2 b)
    · -- Exact discrete second moment over all 4^k elements of C_4^k
      have hrew : ∀ q : Fin k → Fin 4,
          (((1 : ℝ) / (2 * (k : ℝ))) * (torusC4Mat q).trace) ^ 2 =
            (1 / (k : ℝ) ^ 2) * ∑ a : Fin k, ∑ b : Fin k, quarterCos (q a) * quarterCos (q b) := by
        intro q
        rw [htr_mat q, ← Finset.mul_sum]
        have h1 : (1 : ℝ) / (2 * (k : ℝ)) * (2 * ∑ b : Fin k, quarterCos (q b)) =
            (1 / (k : ℝ)) * ∑ b : Fin k, quarterCos (q b) := by field_simp [hk_ne]
        rw [h1, mul_pow, sq (∑ b : Fin k, quarterCos (q b)), Finset.sum_mul_sum]
        ring
      simp_rw [hrew]
      rw [← Finset.mul_sum, Finset.sum_comm]
      have hpair_sum : ∀ a : Fin k,
          ∑ q : Fin k → Fin 4, ∑ b : Fin k, quarterCos (q a) * quarterCos (q b) =
            (2 : ℝ) * (4 : ℝ) ^ (k - 1) := by
        intro a
        rw [Finset.sum_comm]
        rw [Finset.sum_eq_single a]
        · let split : (Fin k → Fin 4) ≃ Fin 4 × ({x : Fin k // x ≠ a} → Fin 4) :=
            { toFun := fun q => (q a, fun x => q x.1)
              invFun := fun p i => if h : i = a then p.1 else p.2 ⟨i, h⟩
              left_inv := fun q => by funext i; by_cases h : i = a <;> simp [h]
              right_inv := fun p => by
                ext
                · simp
                · rename_i x; simp [x.2] }
          rw [← Equiv.sum_comp split.symm, Fintype.sum_prod_type]
          have hsub_card : Fintype.card {x : Fin k // x ≠ a} = k - 1 := by
            have h1 : Fintype.card {x : Fin k // x ≠ a} = Fintype.card (Fin k) - Fintype.card {x : Fin k // x = a} :=
              Fintype.card_subtype_compl (fun x : Fin k => x = a)
            have h2 : Fintype.card {x : Fin k // x = a} = 1 := Fintype.card_unique
            rw [h1, h2, Fintype.card_fin]
          have hcard : Fintype.card ({x : Fin k // x ≠ a} → Fin 4) = 4 ^ (k - 1) := by
            rw [Fintype.card_fun, Fintype.card_fin, hsub_card]
          have hpt : ∀ (qa : Fin 4) (rest : {x : Fin k // x ≠ a} → Fin 4),
              quarterCos (split.symm (qa, rest) a) * quarterCos (split.symm (qa, rest) a) =
                (quarterCos qa) ^ 2 := by
            intro qa rest; simp [split, sq]
          simp_rw [hpt]
          simp only [Finset.sum_const, Finset.card_univ, hcard, nsmul_eq_mul]
          rw [← Finset.mul_sum, sum_quarterCos_sq]
          push_cast; ring
        · intro b _ hba
          let split : (Fin k → Fin 4) ≃ Fin 4 × ({x : Fin k // x ≠ a} → Fin 4) :=
            { toFun := fun q => (q a, fun x => q x.1)
              invFun := fun p i => if h : i = a then p.1 else p.2 ⟨i, h⟩
              left_inv := fun q => by funext i; by_cases h : i = a <;> simp [h]
              right_inv := fun p => by
                ext
                · simp
                · rename_i x; simp [x.2] }
          rw [← Equiv.sum_comp split.symm, Fintype.sum_prod_type]
          have hpt : ∀ (qa : Fin 4) (rest : {x : Fin k // x ≠ a} → Fin 4),
              quarterCos (split.symm (qa, rest) a) * quarterCos (split.symm (qa, rest) b) =
                quarterCos qa * quarterCos (rest ⟨b, hba⟩) := by
            intro qa rest; simp [split, hba]
          simp_rw [hpt, ← Finset.mul_sum, ← Finset.sum_mul, sum_quarterCos, zero_mul]
        · intro ha; exact absurd (Finset.mem_univ a) ha
      simp_rw [hpair_sum]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have h4k : (4 : ℝ) ^ k = 4 * (4 : ℝ) ^ (k - 1) := by
        cases k with
        | zero => omega
        | succ m => simp [pow_succ]; ring
      have h4ne : (4 : ℝ) ^ (k - 1) ≠ 0 := by positivity
      rw [h4k]
      field_simp [hk_ne, h4ne]
      ring
  · -- Part (3): 1 / (2k) = 1 / D² ↔ 2k = D²
    intro D k hD hk
    have hD2 : (D : ℝ) ^ 2 ≠ 0 := by positivity
    have h2k : 2 * (k : ℝ) ≠ 0 := by positivity
    constructor
    · intro h
      have h1 : (D : ℝ) ^ 2 = 2 * (k : ℝ) := by
        have := (div_eq_div_iff h2k hD2).mp h
        linarith
      exact_mod_cast h1.symm
    · intro h
      rw [div_eq_div_iff h2k hD2]
      have h' : 2 * (k : ℝ) = (D : ℝ) ^ 2 := by exact_mod_cast h
      linarith

/-! ### Theorem 6: Bipartite Triangle-Free Blindness & `3×` Noisy-Triangle Variance Amplification -/

/-- Theorem 6: Structural Failure Regimes of One-Pass Local Triangle-Holonomy Classifiers.
Characterizes regimes where local 3-cycle consistency fails or degrades (does not formalize the
noise-free `NN+NNN` triangle coverage or clutter false-positive rate):
(1) Bipartite Triangle-Free Blindness: on any bipartite buried graph (e.g., 2D `NN` square or 3D
    `NN` cubic lattice), ZERO buried edges can participate in a pure buried triangle;
(2) Small-Angle `3×` Noisy-Triangle Variance Amplification: around a 3-edge loop with independent
    zero-mean scalar edge errors of variance `σ²` (a small-angle linear model for `SO(D)`),
    holonomy error variance is exactly `3 σ²`;
(3) Exact Orthogonal Frobenius Triangle Bound: `‖W₁ W₂ W₃ - I‖_F ≤ ‖W₁ - I‖_F + ‖W₂ - I‖_F + ‖W₃ - I‖_F`. -/
theorem bipartite_triangle_free_blindness_and_noisy_holonomy_amplification :
    -- (1) Bipartite buried manifold has zero pure buried triangles
    (∀ {n m : ℕ} (g : BondGraph n m) (χ : Fin n → Bool) (isBuried : Fin m → Bool),
      (∀ e, isBuried e = true → χ (g.src e) ≠ χ (g.dst e)) →
      ∀ (u v w : Fin n) (e1 e2 e3 : Fin m),
        ((g.src e1 = u ∧ g.dst e1 = v) ∨ (g.src e1 = v ∧ g.dst e1 = u)) →
        ((g.src e2 = v ∧ g.dst e2 = w) ∨ (g.src e2 = w ∧ g.dst e2 = v)) →
        ((g.src e3 = w ∧ g.dst e3 = u) ∨ (g.src e3 = u ∧ g.dst e3 = w)) →
        ¬ (isBuried e1 = true ∧ isBuried e2 = true ∧ isBuried e3 = true)) ∧
    -- (2) Exact 3x variance amplification around a noisy 3-cycle
    (∀ {Ω : Type} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
      (ξ1 ξ2 ξ3 : Ω → ℝ) (σsq : ℝ),
      MeasureTheory.Integrable (fun ω => ξ1 ω * ξ1 ω) μ →
      MeasureTheory.Integrable (fun ω => ξ2 ω * ξ2 ω) μ →
      MeasureTheory.Integrable (fun ω => ξ3 ω * ξ3 ω) μ →
      MeasureTheory.Integrable (fun ω => ξ1 ω * ξ2 ω) μ →
      MeasureTheory.Integrable (fun ω => ξ1 ω * ξ3 ω) μ →
      MeasureTheory.Integrable (fun ω => ξ2 ω * ξ3 ω) μ →
      (∫ ω, ξ1 ω * ξ1 ω ∂μ = σsq) →
      (∫ ω, ξ2 ω * ξ2 ω ∂μ = σsq) →
      (∫ ω, ξ3 ω * ξ3 ω ∂μ = σsq) →
      (∫ ω, ξ1 ω * ξ2 ω ∂μ = 0) →
      (∫ ω, ξ1 ω * ξ3 ω ∂μ = 0) →
      (∫ ω, ξ2 ω * ξ3 ω ∂μ = 0) →
      ∫ ω, (ξ1 ω + ξ2 ω - ξ3 ω) ^ 2 ∂μ = 3 * σsq) ∧
    -- (3) Exact orthogonal Frobenius triangle bound for 3-edge holonomy
    (∀ {D : ℕ} (W1 W2 W3 : Matrix (Fin D) (Fin D) ℝ),
      W1ᵀ * W1 = 1 → W2ᵀ * W2 = 1 → W3 * W3ᵀ = 1 →
      frobNorm (W1 * W2 * W3 - 1) ≤ frobNorm (W1 - 1) + frobNorm (W2 - 1) + frobNorm (W3 - 1)) := by
  refine ⟨?_, ?_, ?_⟩
  · -- Part (1): Pure Bool pigeonhole on 3 vertices
    intro n m g χ isBuried hbip u v w e1 e2 e3 h1 h2 h3 ⟨hb1, hb2, hb3⟩
    have huv : χ u ≠ χ v := by
      have h := hbip e1 hb1
      rcases h1 with ⟨hs, hd⟩ | ⟨hs, hd⟩
      · rwa [hs, hd] at h
      · rw [hs, hd] at h; exact h.symm
    have hvw : χ v ≠ χ w := by
      have h := hbip e2 hb2
      rcases h2 with ⟨hs, hd⟩ | ⟨hs, hd⟩
      · rwa [hs, hd] at h
      · rw [hs, hd] at h; exact h.symm
    have hwu : χ w ≠ χ u := by
      have h := hbip e3 hb3
      rcases h3 with ⟨hs, hd⟩ | ⟨hs, hd⟩
      · rwa [hs, hd] at h
      · rw [hs, hd] at h; exact h.symm
    cases hu : χ u <;> cases hv : χ v <;> cases hw : χ w <;> simp_all
  · -- Part (2): E[(ξ1 + ξ2 - ξ3)²] = 3 σ²
    intro Ω _ μ ξ1 ξ2 ξ3 σsq i11 i22 i33 i12 i13 i23 v1 v2 v3 c12 c13 c23
    have i11_22 : MeasureTheory.Integrable (fun ω => ξ1 ω * ξ1 ω + ξ2 ω * ξ2 ω) μ := i11.add i22
    have i_diag : MeasureTheory.Integrable (fun ω => (ξ1 ω * ξ1 ω + ξ2 ω * ξ2 ω) + ξ3 ω * ξ3 ω) μ :=
      i11_22.add i33
    have j12 : MeasureTheory.Integrable (fun ω => 2 * (ξ1 ω * ξ2 ω)) μ := i12.const_mul 2
    have j13 : MeasureTheory.Integrable (fun ω => 2 * (ξ1 ω * ξ3 ω)) μ := i13.const_mul 2
    have j23 : MeasureTheory.Integrable (fun ω => 2 * (ξ2 ω * ξ3 ω)) μ := i23.const_mul 2
    have j12_13 : MeasureTheory.Integrable (fun ω => 2 * (ξ1 ω * ξ2 ω) - 2 * (ξ1 ω * ξ3 ω)) μ :=
      j12.sub j13
    have i_off : MeasureTheory.Integrable
        (fun ω => (2 * (ξ1 ω * ξ2 ω) - 2 * (ξ1 ω * ξ3 ω)) - 2 * (ξ2 ω * ξ3 ω)) μ :=
      j12_13.sub j23
    have h1 : ∫ ω, (ξ1 ω * ξ1 ω + ξ2 ω * ξ2 ω) ∂μ = 2 * σsq := by
      rw [MeasureTheory.integral_add i11 i22, v1, v2]; ring
    have h2 : ∫ ω, ((ξ1 ω * ξ1 ω + ξ2 ω * ξ2 ω) + ξ3 ω * ξ3 ω) ∂μ = 3 * σsq := by
      rw [MeasureTheory.integral_add i11_22 i33, h1, v3]; ring
    have h3 : ∫ ω, (2 * (ξ1 ω * ξ2 ω) - 2 * (ξ1 ω * ξ3 ω)) ∂μ = 0 := by
      rw [MeasureTheory.integral_sub j12 j13,
          MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul, c12, c13]; ring
    have h4 : ∫ ω, ((2 * (ξ1 ω * ξ2 ω) - 2 * (ξ1 ω * ξ3 ω)) - 2 * (ξ2 ω * ξ3 ω)) ∂μ = 0 := by
      rw [MeasureTheory.integral_sub j12_13 j23,
          h3, MeasureTheory.integral_const_mul, c23]; ring
    have hexp : (fun ω => (ξ1 ω + ξ2 ω - ξ3 ω) ^ 2) =
        fun ω => ((ξ1 ω * ξ1 ω + ξ2 ω * ξ2 ω) + ξ3 ω * ξ3 ω) +
          ((2 * (ξ1 ω * ξ2 ω) - 2 * (ξ1 ω * ξ3 ω)) - 2 * (ξ2 ω * ξ3 ω)) := by
      funext ω; ring
    rw [hexp, MeasureTheory.integral_add i_diag i_off, h2, h4, add_zero]
  · -- Part (3): Orthogonal Frobenius triangle inequality
    intro D W1 W2 W3 _hW1 hW2 hW3
    let A : Matrix (Fin D) (Fin D) ℝ := (W1 - 1) * (W2 * W3)
    let B : Matrix (Fin D) (Fin D) ℝ := (W2 - 1) * W3
    let C : Matrix (Fin D) (Fin D) ℝ := W3 - 1
    have hdecomp : W1 * W2 * W3 - 1 = A + B + C := by
      dsimp only [A, B, C]; noncomm_ring
    have hW23 : (W2 * W3) * (W2 * W3)ᵀ = 1 := by
      have hW2r : W2 * W2ᵀ = 1 := mul_eq_one_comm.mp hW2
      rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc W3 W3ᵀ W2ᵀ,
        hW3, Matrix.one_mul, hW2r]
    have hnormA : frobNorm A = frobNorm (W1 - 1) := by
      dsimp only [A]; unfold frobNorm frobNormSq; rw [frobInner_mul_right_orth hW23]
    have hnormB : frobNorm B = frobNorm (W2 - 1) := by
      dsimp only [B]; unfold frobNorm frobNormSq; rw [frobInner_mul_right_orth hW3]
    have htr1 : frobNorm (A + B + C) ≤ frobNorm (A + B) + frobNorm C := frobNorm_triangle (A + B) C
    have htr2 : frobNorm (A + B) ≤ frobNorm A + frobNorm B := frobNorm_triangle A B
    rw [hdecomp]
    linarith [htr1, htr2, hnormA, hnormB]

/-! ### Theorem 7: Sheet-Locked Positive Invariance & Early-Time Capture Race -/

private lemma clr_subcritical_exponential_decay
    {r η c_max T : ℝ} (hr : 4 < r) (hη : 0 < η) (hc : c_max < 4 / r) (hT : 0 ≤ T)
    (K c : ℝ → ℝ) (hK_pos : ∀ s ∈ Set.Icc 0 T, 0 < K s)
    (hc_le : ∀ s ∈ Set.Icc 0 T, c s ≤ c_max)
    (hODE : ∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η r (c s) (K s)) s) :
    let γ_ext := η * (2 / r - max c_max 0 / 2)
    0 < γ_ext ∧ ∀ t ∈ Set.Icc 0 T, K t ≤ K 0 * Real.exp (-γ_ext * t) := by
  intro γ_ext
  have hr_pos : 0 < r := by linarith
  have hγ_pos : 0 < γ_ext := by
    dsimp only [γ_ext]
    have hmax : max c_max 0 < 4 / r := max_lt hc (div_pos (by norm_num) hr_pos)
    have hhalf : (4 / r) / 2 = 2 / r := by ring
    have hdiff : 0 < 2 / r - max c_max 0 / 2 := by linarith
    exact mul_pos hη hdiff
  refine ⟨hγ_pos, ?_⟩
  intro t ht
  let g : ℝ → ℝ := fun s => K s * Real.exp (γ_ext * s)
  have hderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt g
      ((clrDrift η r (c s) (K s) + γ_ext * K s) * Real.exp (γ_ext * s)) s := by
    intro s hs
    have h1 := hODE s hs
    have h2 : HasDerivAt (fun x => Real.exp (γ_ext * x)) (γ_ext * Real.exp (γ_ext * s)) s := by
      have hm : HasDerivAt (fun x => γ_ext * x) γ_ext s := by
        simpa using (hasDerivAt_id s).const_mul γ_ext
      have hcomp := (Real.hasDerivAt_exp (γ_ext * s)).comp s hm
      convert hcomp using 1
      ring
    convert h1.mul h2 using 1
    ring
  have hnonpos : ∀ s ∈ Set.Icc 0 T,
      (clrDrift η r (c s) (K s) + γ_ext * K s) * Real.exp (γ_ext * s) ≤ 0 := by
    intro s hs
    have hKs : 0 < K s := hK_pos s hs
    have hR0_pos : 0 < R0 (K s) := div_pos (I1_pos (K s) hKs) (I0_pos (K s))
    have hR0_half : R0 (K s) < K s / 2 := R0_lt_half hKs
    have hcs_le_max : c s ≤ max c_max 0 := le_trans (hc_le s hs) (le_max_left _ _)
    have hmax_nn : 0 ≤ max c_max 0 := le_max_right _ _
    have hterm : c s * R0 (K s) ≤ max c_max 0 * (K s / 2) := by
      calc c s * R0 (K s)
          ≤ max c_max 0 * R0 (K s) := mul_le_mul_of_nonneg_right hcs_le_max hR0_pos.le
        _ ≤ max c_max 0 * (K s / 2) := mul_le_mul_of_nonneg_left hR0_half.le hmax_nn
    have hdrift : clrDrift η r (c s) (K s) + γ_ext * K s ≤ 0 := by
      unfold clrDrift
      dsimp only [γ_ext]
      have halg : c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s =
          c s * R0 (K s) - max c_max 0 * (K s / 2) := by ring
      have h1 : c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s ≤ 0 := by
        rw [halg]; linarith
      have h2 : η * (c s * R0 (K s) - 2 * K s / r) + η * (2 / r - max c_max 0 / 2) * K s =
          η * (c s * R0 (K s) - 2 * K s / r + (2 / r - max c_max 0 / 2) * K s) := by ring
      rw [h2]
      exact mul_nonpos_of_nonneg_of_nonpos hη.le h1
    exact mul_nonpos_of_nonpos_of_nonneg hdrift (Real.exp_pos _).le
  have hcont : ContinuousOn g (Set.Icc 0 T) :=
    fun s hs => (hderiv s hs).continuousAt.continuousWithinAt
  have hanti : AntitoneOn g (Set.Icc 0 T) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hcont
      (fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt)
      (fun s hs => by
        rw [(hderiv s (interior_subset hs)).deriv]
        exact hnonpos s (interior_subset hs))
  have hgt_le : g t ≤ g 0 := hanti (Set.left_mem_Icc.mpr hT) ht ht.1
  dsimp only [g] at hgt_le
  rw [mul_zero, Real.exp_zero, mul_one] at hgt_le
  calc K t = (K t * Real.exp (γ_ext * t)) * Real.exp (-γ_ext * t) := by
        rw [mul_assoc, ← Real.exp_add]
        have : γ_ext * t + -γ_ext * t = 0 := by ring
        rw [this, Real.exp_zero, mul_one]
    _ ≤ K 0 * Real.exp (-γ_ext * t) :=
        mul_le_mul_of_nonneg_right hgt_le (Real.exp_pos _).le

/-- Theorem 7: Continuous-Time `Foundation.CLR` Positive Invariance & Subcritical Decay Bounds.
Establishes ODE retention vs. starvation bounds under supplied alignment inequalities (no time-step
discretization, dynamical separatrix, or SNR threshold is formalized here):
(1) Subcritical clutter (`c ≤ c_lo < 4/r`) decays exponentially;
(2) Supercritical sheet non-starvation: once a sheet bond maintains `c(s) ≥ c_hi > 4/r` on `[0, T]`
    with equilibrium `K_hi > 0` (`clrCostSlope r K_hi = c_hi`), any `C¹` trajectory has strictly
    positive drift whenever `0 < K(s) < K_hi` AND cannot drop below `K_hi` once `K(0) ≥ K_hi`
    (positive invariance of `[K_hi, ∞)`);
(3) Subcritical starvation bound: conversely, any bond held below `c_bad < 4/r` on `[0, T]` decays
    exponentially toward zero. -/
theorem sheet_locked_basin_positive_invariance_and_capture_race
    {r η c_lo c_hi c_bad K_hi T : ℝ}
    (hr : 4 < r) (hη : 0 < η) (hT : 0 ≤ T)
    (hcl : c_lo < 4 / r) (hcb : c_bad < 4 / r)
    (hKhi : 0 < K_hi) (hrest_hi : clrCostSlope r K_hi = c_hi) :
    -- (1) Subcritical clutter exponential extinction
    (∀ (K_c c_c : ℝ → ℝ),
      (∀ s ∈ Set.Icc 0 T, 0 < K_c s) →
      (∀ s ∈ Set.Icc 0 T, c_c s ≤ c_lo) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K_c (clrDrift η r (c_c s) (K_c s)) s) →
      let γ_c := η * (2 / r - max c_lo 0 / 2)
      0 < γ_c ∧ ∀ t ∈ Set.Icc 0 T, K_c t ≤ K_c 0 * Real.exp (-γ_c * t)) ∧
    -- (2) Supercritical sheet non-starvation: positive drift below K_hi & positive invariance of [K_hi, ∞)
    (∀ (K_s c_s : ℝ → ℝ),
      (∀ s ∈ Set.Icc 0 T, 0 < K_s s) →
      (∀ s ∈ Set.Icc 0 T, c_hi ≤ c_s s) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K_s (clrDrift η r (c_s s) (K_s s)) s) →
      (∀ s ∈ Set.Icc 0 T, K_s s < K_hi → 0 < clrDrift η r (c_s s) (K_s s)) ∧
      (K_hi ≤ K_s 0 → ∀ t ∈ Set.Icc 0 T, K_hi ≤ K_s t)) ∧
    -- (3) Boundary capture race: subcritical sheet bonds decay exponentially toward dead-bond trap
    (∀ (K_b c_b : ℝ → ℝ),
      (∀ s ∈ Set.Icc 0 T, 0 < K_b s) →
      (∀ s ∈ Set.Icc 0 T, c_b s ≤ c_bad) →
      (∀ s ∈ Set.Icc 0 T, HasDerivAt K_b (clrDrift η r (c_b s) (K_b s)) s) →
      let γ_b := η * (2 / r - max c_bad 0 / 2)
      0 < γ_b ∧ ∀ t ∈ Set.Icc 0 T, K_b t ≤ K_b 0 * Real.exp (-γ_b * t)) := by
  have hr_pos : 0 < r := by linarith
  have hs : StrictMonoOn (clrCostSlope r) (Set.Ioi 0) := clrCostSlope_strictMonoOn hr_pos
  refine ⟨?_, ?_, ?_⟩
  · intro K_c c_c hKp hcle hODE
    exact clr_subcritical_exponential_decay hr hη hcl hT K_c c_c hKp hcle hODE
  · intro K_s c_s hKp hcge hODE
    have hpos_below : ∀ s ∈ Set.Icc 0 T, K_s s < K_hi → 0 < clrDrift η r (c_s s) (K_s s) := by
      intro s hs_mem hlt
      have hKsp : 0 < K_s s := hKp s hs_mem
      rw [clrDrift_eq_mobility_form η r (c_s s) (K_s s) hKsp hr_pos.ne']
      unfold clrMobility
      have hR0 : 0 < R0 (K_s s) := div_pos (I1_pos _ hKsp) (I0_pos _)
      have hsl : clrCostSlope r (K_s s) < clrCostSlope r K_hi :=
        hs (Set.mem_Ioi.mpr hKsp) (Set.mem_Ioi.mpr hKhi) hlt
      rw [hrest_hi] at hsl
      have hcs : c_hi ≤ c_s s := hcge s hs_mem
      nlinarith [mul_pos hη hR0]
    refine ⟨hpos_below, ?_⟩
    intro h0 t ht
    by_contra hlt
    push Not at hlt
    have hcont : ContinuousOn K_s (Set.Icc 0 t) :=
      fun s hs_m => (hODE s ⟨hs_m.1, le_trans hs_m.2 ht.2⟩).continuousAt.continuousWithinAt
    let S := {s ∈ Set.Icc 0 t | K_hi ≤ K_s s}
    have hS_ne : S.Nonempty := ⟨0, ⟨le_rfl, ht.1⟩, h0⟩
    have hS_closed : IsClosed S := by
      have h1 : S = Set.Icc 0 t ∩ K_s ⁻¹' Set.Ici K_hi := rfl
      rw [h1]
      exact hcont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
    have hS_comp : IsCompact S :=
      isCompact_Icc.of_isClosed_subset hS_closed (fun _ hx => hx.1)
    obtain ⟨s0, hs0_mem, hs0_max⟩ := hS_comp.exists_isMaxOn hS_ne continuousOn_id
    have hs0_lt_t : s0 < t := by
      rcases eq_or_lt_of_le hs0_mem.1.2 with rfl | hst
      · linarith [hs0_mem.2]
      · exact hst
    have hbelow_all : ∀ s ∈ Set.Ioo s0 t, K_s s < K_hi := by
      intro s hs_oo
      by_contra hge
      push Not at hge
      have hmem : s ∈ S := ⟨⟨le_trans hs0_mem.1.1 hs_oo.1.le, hs_oo.2.le⟩, hge⟩
      have hle : s ≤ s0 := hs0_max hmem
      linarith [hs_oo.1]
    have hcont_sub : ContinuousOn K_s (Set.Icc s0 t) :=
      hcont.mono (fun s hs_m => ⟨le_trans hs0_mem.1.1 hs_m.1, hs_m.2⟩)
    obtain ⟨ξ, hξ_oo, hξ_slope⟩ := exists_hasDerivAt_eq_slope K_s
      (fun s => clrDrift η r (c_s s) (K_s s)) hs0_lt_t hcont_sub
      (fun s hs_oo => hODE s ⟨le_trans hs0_mem.1.1 hs_oo.1.le, le_trans hs_oo.2.le ht.2⟩)
    have hξ_Icc : ξ ∈ Set.Icc 0 T :=
      ⟨le_trans hs0_mem.1.1 hξ_oo.1.le, le_trans hξ_oo.2.le ht.2⟩
    have hdrift_pos : 0 < clrDrift η r (c_s ξ) (K_s ξ) :=
      hpos_below ξ hξ_Icc (hbelow_all ξ hξ_oo)
    have hden : 0 < t - s0 := sub_pos.mpr hs0_lt_t
    have hslope_neg : (K_s t - K_s s0) / (t - s0) < 0 :=
      div_neg_of_neg_of_pos (by linarith [hs0_mem.2]) hden
    linarith
  · intro K_b c_b hKp hcle hODE
    exact clr_subcritical_exponential_decay hr hη hcb hT K_b c_b hKp hcle hODE

/-! ### Theorem 8: Direct Joint Foundation Bridge (`CliffordMotherPrimitive` + Module 92) -/

/-- Theorem 8: Direct `Foundation` Anchor (`CliffordMotherPrimitive` + Module 92).
Bundles separate upstream invocations of `Foundation.Rung0.CliffordMotherPrimitive`,
`JointCoherenceAscent` (the `U(1)` joint ascent theorem, distinct from `SO(8)`), `SettledLattice`,
`MaxwellOrganogenesisAndScaleLaws`, and Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`)
anchoring this proof packet onto `Foundation` `e62d4f1b`. -/
theorem foundation_failure_analysis_bridge_rj20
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
  exact ⟨R0_lt_half hk_star, hasc.2, hkirch.2.1.1, hdec.1, hcl_u1, hcl_su2,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.OppositeWorldFailureAnalysis
