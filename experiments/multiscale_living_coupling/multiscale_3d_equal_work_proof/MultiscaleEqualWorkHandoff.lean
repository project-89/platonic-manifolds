import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

namespace Platonic.MultiscaleEqualWorkHandoff

open Foundation.Bessel
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open scoped BigOperators

noncomputable section

-- ============================================================================
-- Helper definitions for FSAL stepping, packed SoA memory/cost, and scatter
-- ============================================================================

/-- Reference single-step map using an explicit force evaluation `F s` at the start
and end of the step (abstracting uncached Velocity-Verlet + midpoint CLR). -/
def stepRef {S F : Type*} (force : S → F) (advance : S → F → S) (s : S) : S :=
  advance s (force s)

/-- Cached FSAL (First-Same-As-Last) state-and-force step: advances using the cached
force `f` and refreshes the cache to `force s'`. -/
def stepFSAL {S F : Type*} (force : S → F) (advance : S → F → S) (sf : S × F) : S × F :=
  let s' := advance sf.1 sf.2
  (s', force s')

/-- Exact persistent byte count for a 3-level packed Struct-of-Arrays (SoA) 3D octree
on cubic side `L = 16 * n₂` (`n₁ = 4 * n₂`, `L³ = 4096 * n₂³`). -/
def packedSparseBytes (c₀ c₁ c₂ c_f : ℝ) (n₂ M E : ℕ) : ℝ :=
  c₀ * (M : ℝ) + c₁ * (64 * (n₂ : ℝ) ^ 3) + c₂ * ((n₂ : ℝ) ^ 3) + c_f * (E : ℝ)

/-- Exact dense persistent byte count for a 3D lattice of side `L = 16 * n₂`. -/
def denseStateBytes (c_d : ℝ) (n₂ : ℕ) : ℝ :=
  c_d * (4096 * (n₂ : ℝ) ^ 3)

/-- Exact sparse-to-dense persistent byte ratio for side `L = 16 * n₂`. -/
def sparseMemRatio (c₀ c₁ c₂ c_f c_d : ℝ) (n₂ M E : ℕ) : ℝ :=
  packedSparseBytes c₀ c₁ c₂ c_f n₂ M E / denseStateBytes c_d n₂

/-- Exact upper-envelope memory ratio for a localized disturbance (`M ≤ M_max`,
`E ≤ E₀ + 3 * n₂³`) as a function of `n₂ = L / 16`. -/
def localizedMemBound (c₀ c₁ c₂ c_f c_d : ℝ) (M_max E₀ : ℕ) (n₂ : ℕ) : ℝ :=
  (c₁ / (64 * c_d) + (c₂ + 3 * c_f) / (4096 * c_d))
    + (c₀ * (M_max : ℝ) + c_f * (E₀ : ℝ)) / (4096 * c_d * (n₂ : ℝ) ^ 3)

/-- Exact asymptotic coarse-metadata memory floor as `n₂ → ∞`. -/
def coarseMemFloor (c₁ c₂ c_f c_d : ℝ) : ℝ :=
  c₁ / (64 * c_d) + (c₂ + 3 * c_f) / (4096 * c_d)

/-- Per-step amortized sparse runtime cost model for fixed active block count `M`
and `L = 16 * n₂` (`n₁³ = 64 n₂³`). -/
def amortizedSparseStepCost (a b₀ b₁ c_ad K_ad : ℝ) (M n₂ : ℕ) : ℝ :=
  (a + c_ad / K_ad) * (M : ℝ) + b₀ + (b₁ + c_ad / K_ad) * (64 * (n₂ : ℝ) ^ 3)

/-- Per-step dense runtime cost model `d * L³ = d * 4096 * n₂³`. -/
def denseStepCost (d : ℝ) (n₂ : ℕ) : ℝ :=
  d * (4096 * (n₂ : ℝ) ^ 3)

/-- Packed SoA scatter-accumulated cell force from directed face buckets:
each directed face `e` adds `+Φ e` to `src e` and `-Φ e` to `dst e`. -/
def scatterFaceForce {N E : ℕ} (src dst : Fin E → Fin N) (Φ : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if src e = i then Φ e else 0)
    - (∑ e : Fin E, if dst e = i then Φ e else 0)

-- ============================================================================
-- Theorem 1: Exact FSAL Force-Reuse Invariance (Fair Dense & Static Baselines)
-- ============================================================================

/-- **Theorem 1 (`thm1_fsal_velocity_verlet_exact`).**
For any state space `S`, force map `force : S → F`, and single-step update
`advance : S → F → S` with no topological mutation between steps, iterating the
FSAL (First-Same-As-Last) cached-force stepper from `(s₀, force s₀)` produces the
exact same state trajectory and exact cached force at every step `n : ℕ` as
recomputing `force` from scratch at the start of every step.

Scope: Exact algebraic identity in exact arithmetic; floating-point agreement
between FSAL and non-FSAL dense baselines is verified empirically in Gate 1. -/
theorem thm1_fsal_velocity_verlet_exact
    {S F : Type*} (force : S → F) (advance : S → F → S) (s₀ : S) (n : ℕ) :
    ((stepFSAL force advance)^[n] (s₀, force s₀))
      = ((stepRef force advance)^[n] s₀, force ((stepRef force advance)^[n] s₀)) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, Function.iterate_succ_apply']
    rfl

-- ============================================================================
-- Theorem 2: Moving-Window Adaptive Work vs. Static Trajectory-Envelope Work
-- ============================================================================

/-- **Theorem 2 (`thm2_moving_window_beats_static_envelope`).**
Suppose a moving disturbance sweeps a trajectory union of `U` spatial blocks over
horizon `T > 0`, while a dynamic adaptive mesh holds at most `B` active blocks per
step with amortized per-step remesh overhead `δ`. Whenever `0 < B + δ < U`, any
static covering mesh with work `W_st ≥ T * U` incurs strictly greater work than any
adaptive rollout with `0 < W_ad ≤ T * (B + δ)`, with exact work-reduction lower bound
`W_st / W_ad ≥ U / (B + δ) > 1`. -/
theorem thm2_moving_window_beats_static_envelope
    {T U B δ W_ad W_st : ℝ}
    (hT : 0 < T) (hBd_pos : 0 < B + δ) (hGap : B + δ < U)
    (hWad_pos : 0 < W_ad) (hWad_le : W_ad ≤ T * (B + δ)) (hWst_ge : T * U ≤ W_st) :
    W_ad < W_st ∧ U / (B + δ) ≤ W_st / W_ad ∧ 1 < U / (B + δ) := by
  have hTBd_pos : 0 < T * (B + δ) := mul_pos hT hBd_pos
  have hTBd_lt_TU : T * (B + δ) < T * U := mul_lt_mul_of_pos_left hGap hT
  have hWad_lt_Wst : W_ad < W_st := lt_of_le_of_lt hWad_le (lt_of_lt_of_le hTBd_lt_TU hWst_ge)
  have hRatio_gt_one : 1 < U / (B + δ) := (one_lt_div hBd_pos).2 hGap
  have hRatio_le : U / (B + δ) ≤ W_st / W_ad := by
    rw [div_le_div_iff₀ hBd_pos hWad_pos]
    have h1 : U * W_ad ≤ U * (T * (B + δ)) := by
      have hU_nonneg : 0 ≤ U := le_of_lt (lt_trans hBd_pos hGap)
      exact mul_le_mul_of_nonneg_left hWad_le hU_nonneg
    have h2 : U * (T * (B + δ)) = (T * U) * (B + δ) := by ring
    have h3 : (T * U) * (B + δ) ≤ W_st * (B + δ) :=
      mul_le_mul_of_nonneg_right hWst_ge (le_of_lt hBd_pos)
    linarith
  exact ⟨hWad_lt_Wst, hRatio_le, hRatio_gt_one⟩

-- ============================================================================
-- Theorem 3: Equal-Work Static Coverage Deficit (Finite-Set Pigeonhole Law)
-- ============================================================================

/-- **Theorem 3 (`thm3_equal_work_static_coverage_deficit`).**
Let `U : Finset α` be the finite set of spatial blocks visited by a moving wave, and
let `S : Finset α` be ANY static refined block set restricted to an equal-work budget
`S.card ≤ B` with `B < U.card`. Then:
1. At least `U.card - B` visited blocks (`≥ 1`) are permanently unrefined (`∉ S`).
2. If every visited block `b ∈ U` carries dwell load `dwell b ≥ τ > 0`, the total
   permanently unrefined dwell load is at least `((U.card - B : ℕ) : ℝ) * τ > 0`.

Scope: Pure combinatorial set-coverage obstruction; mapping unrefined dwell load to
nonlinear 3D phase RMS error is verified empirically in Gate 2. -/
theorem thm3_equal_work_static_coverage_deficit
    {α : Type*} [DecidableEq α] (U S : Finset α) (B : ℕ) (dwell : α → ℝ) (τ : ℝ)
    (hBudget : S.card ≤ B) (hStrict : B < U.card)
    (hτ : 0 < τ) (hDwell : ∀ b ∈ U, τ ≤ dwell b) :
    U.card - B ≤ (U \ S).card
      ∧ 0 < (U \ S).card
      ∧ (((U.card - B : ℕ) : ℝ) * τ ≤ ∑ b ∈ U \ S, dwell b)
      ∧ 0 < ∑ b ∈ U \ S, dwell b := by
  have hInter : (U ∩ S).card ≤ B := le_trans (Finset.card_le_card Finset.inter_subset_right) hBudget
  have hDecomp : (U \ S).card + (U ∩ S).card = U.card := Finset.card_sdiff_add_card_inter U S
  have hCard_ge : U.card - B ≤ (U \ S).card := by omega
  have hCard_pos : 0 < (U \ S).card := by omega
  have hSum_ge_card : ((U \ S).card : ℝ) * τ ≤ ∑ b ∈ U \ S, dwell b := by
    calc
      ((U \ S).card : ℝ) * τ = ∑ _b ∈ U \ S, τ := by simp
      _ ≤ ∑ b ∈ U \ S, dwell b := by
        refine Finset.sum_le_sum ?_
        intro b hb
        exact hDwell b (Finset.mem_sdiff.mp hb).1
  have hCast_le : (((U.card - B : ℕ) : ℝ)) ≤ ((U \ S).card : ℝ) := Nat.cast_le.mpr hCard_ge
  have hLower_le : (((U.card - B : ℕ) : ℝ) * τ) ≤ ∑ b ∈ U \ S, dwell b :=
    le_trans (mul_le_mul_of_nonneg_right hCast_le (le_of_lt hτ)) hSum_ge_card
  have hDiff_pos : (0 : ℝ) < ((U.card - B : ℕ) : ℝ) := by
    exact_mod_cast (Nat.sub_pos_of_lt hStrict)
  have hSum_pos : 0 < ∑ b ∈ U \ S, dwell b := lt_of_lt_of_le (mul_pos hDiff_pos hτ) hLower_le
  exact ⟨hCard_ge, hCard_pos, hLower_le, hSum_pos⟩

-- ============================================================================
-- Theorem 4: Exact Packed SoA Persistent Memory Identity & Monotonicity in M
-- ============================================================================

/-- **Theorem 4 (`thm4_packed_soa_persistent_memory_ratio`).**
For a 3-level packed SoA 3D octree of side `L = 16 * n₂` (`n₂ ≥ 1`, `n₁ = 4 * n₂`,
`L³ = 4096 * n₂³`) with `M` active packed `L0` blocks (`c₀ > 0` bytes each), `L1`
metadata `c₁`, `L2` supercube arrays `c₂`, `E` packed face entries (`c_f` bytes each),
and dense state `c_d * L³` (`c_d > 0`):
1. The exact persistent byte ratio decomposes identically as
   `sparseMemRatio = (c₀ / (64 * c_d)) * (M / (64 * n₂³)) + c₁ / (64 * c_d)
                     + c₂ / (4096 * c_d) + (c_f * E) / (4096 * c_d * n₂³)`.
2. For fixed `n₂, E`, `sparseMemRatio` is strictly increasing in active `L0` count `M`. -/
theorem thm4_packed_soa_persistent_memory_ratio
    {c₀ c₁ c₂ c_f c_d : ℝ} {n₂ M M' E : ℕ}
    (hc₀ : 0 < c₀) (hc_d : 0 < c_d) (hn₂ : 1 ≤ n₂) (hM : M < M') :
    sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
      = (c₀ / (64 * c_d)) * ((M : ℝ) / (64 * (n₂ : ℝ) ^ 3))
        + c₁ / (64 * c_d)
        + c₂ / (4096 * c_d)
        + (c_f * (E : ℝ)) / (4096 * c_d * (n₂ : ℝ) ^ 3)
    ∧ sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
        < sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M' E := by
  have hn₂_pos : (0 : ℝ) < (n₂ : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn₂)
  have hn₂_ne : (n₂ : ℝ) ≠ 0 := ne_of_gt hn₂_pos
  have hc_d_ne : c_d ≠ 0 := ne_of_gt hc_d
  have hDen_pos : 0 < denseStateBytes c_d n₂ := by
    unfold denseStateBytes
    positivity
  have hId :
      sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
        = (c₀ / (64 * c_d)) * ((M : ℝ) / (64 * (n₂ : ℝ) ^ 3))
          + c₁ / (64 * c_d)
          + c₂ / (4096 * c_d)
          + (c_f * (E : ℝ)) / (4096 * c_d * (n₂ : ℝ) ^ 3) := by
    unfold sparseMemRatio packedSparseBytes denseStateBytes
    field_simp [hc_d_ne, hn₂_ne]
    ring
  have hMono :
      sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
        < sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M' E := by
    unfold sparseMemRatio packedSparseBytes
    refine div_lt_div_of_pos_right ?_ hDen_pos
    have hM_lt : (M : ℝ) < (M' : ℝ) := Nat.cast_lt.mpr hM
    have hMul : c₀ * (M : ℝ) < c₀ * (M' : ℝ) := mul_lt_mul_of_pos_left hM_lt hc₀
    linarith
  exact ⟨hId, hMono⟩

-- ============================================================================
-- Theorem 5: Cubic Volume Scaling & Coarse-Floor Memory Asymptote
-- ============================================================================

/-- **Theorem 5 (`thm5_cubic_volume_scaling_memory_asymptote`).**
For any localized 3D disturbance with active block count `M ≤ M_max` and active face
count `E ≤ E₀ + 3 * n₂³` (bounded local faces `E₀` plus at most `3 n₂³` inter-supercube
`L2↔L2` faces), on positive byte weights `c₀, c_f, c_d > 0` with `c₀ * M_max + c_f * E₀ > 0`:
1. `sparseMemRatio ≤ localizedMemBound` for every `n₂ ≥ 1`.
2. `localizedMemBound` strictly decreases as cubic volume grows (`1 ≤ n₂ < n₂'`).
3. `localizedMemBound` stays strictly above `coarseMemFloor` with exact cubic gap
   `(c₀ * M_max + c_f * E₀) / (4096 * c_d * n₂³)`. -/
theorem thm5_cubic_volume_scaling_memory_asymptote
    {c₀ c₁ c₂ c_f c_d : ℝ} {n₂ n₂' M M_max E E₀ : ℕ}
    (hc₀ : 0 ≤ c₀) (hc_f : 0 ≤ c_f) (hc_d : 0 < c_d)
    (hNum : 0 < c₀ * (M_max : ℝ) + c_f * (E₀ : ℝ))
    (hn₂ : 1 ≤ n₂) (hn_lt : n₂ < n₂')
    (hM : M ≤ M_max) (hE : E ≤ E₀ + 3 * n₂ ^ 3) :
    sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
      ≤ localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂
    ∧ localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂'
        < localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂
    ∧ coarseMemFloor c₁ c₂ c_f c_d
        < localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂ := by
  have hn₂_pos : (0 : ℝ) < (n₂ : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn₂)
  have hn₂'_pos : (0 : ℝ) < (n₂' : ℝ) := by exact_mod_cast (lt_trans (lt_of_lt_of_le Nat.zero_lt_one hn₂) hn_lt)
  have hn₂_ne : (n₂ : ℝ) ≠ 0 := ne_of_gt hn₂_pos
  have hc_d_ne : c_d ≠ 0 := ne_of_gt hc_d
  have hDen_pos : 0 < 4096 * c_d * (n₂ : ℝ) ^ 3 := by positivity
  have hDen'_pos : 0 < 4096 * c_d * (n₂' : ℝ) ^ 3 := by positivity
  have hBound :
      sparseMemRatio c₀ c₁ c₂ c_f c_d n₂ M E
        ≤ localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂ := by
    have hM_le : (M : ℝ) ≤ (M_max : ℝ) := Nat.cast_le.mpr hM
    have hE_le : (E : ℝ) ≤ (E₀ : ℝ) + 3 * (n₂ : ℝ) ^ 3 := by exact_mod_cast hE
    have hSparse_le :
        packedSparseBytes c₀ c₁ c₂ c_f n₂ M E
          ≤ c₀ * (M_max : ℝ) + c₁ * (64 * (n₂ : ℝ) ^ 3) + c₂ * ((n₂ : ℝ) ^ 3)
            + c_f * ((E₀ : ℝ) + 3 * (n₂ : ℝ) ^ 3) := by
      unfold packedSparseBytes
      have h1 : c₀ * (M : ℝ) ≤ c₀ * (M_max : ℝ) := mul_le_mul_of_nonneg_left hM_le hc₀
      have h2 : c_f * (E : ℝ) ≤ c_f * ((E₀ : ℝ) + 3 * (n₂ : ℝ) ^ 3) :=
        mul_le_mul_of_nonneg_left hE_le hc_f
      linarith
    have hEq :
        (c₀ * (M_max : ℝ) + c₁ * (64 * (n₂ : ℝ) ^ 3) + c₂ * ((n₂ : ℝ) ^ 3)
          + c_f * ((E₀ : ℝ) + 3 * (n₂ : ℝ) ^ 3)) / denseStateBytes c_d n₂
          = localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂ := by
      unfold denseStateBytes localizedMemBound
      field_simp [hc_d_ne, hn₂_ne]
      ring
    unfold sparseMemRatio
    rw [← hEq]
    have hDenEq : 0 < denseStateBytes c_d n₂ := by unfold denseStateBytes; positivity
    exact div_le_div_of_nonneg_right hSparse_le (le_of_lt hDenEq)
  have hPow_lt : (n₂ : ℝ) ^ 3 < (n₂' : ℝ) ^ 3 := by
    have hCast : (n₂ : ℝ) < (n₂' : ℝ) := Nat.cast_lt.mpr hn_lt
    exact pow_lt_pow_left₀ hCast (le_of_lt hn₂_pos) (by norm_num)
  have hDen_lt : 4096 * c_d * (n₂ : ℝ) ^ 3 < 4096 * c_d * (n₂' : ℝ) ^ 3 :=
    mul_lt_mul_of_pos_left hPow_lt (by positivity)
  have hStrictDec :
      localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂'
        < localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂ := by
    unfold localizedMemBound
    have hFrac :
        (c₀ * (M_max : ℝ) + c_f * (E₀ : ℝ)) / (4096 * c_d * (n₂' : ℝ) ^ 3)
          < (c₀ * (M_max : ℝ) + c_f * (E₀ : ℝ)) / (4096 * c_d * (n₂ : ℝ) ^ 3) :=
      div_lt_div_of_pos_left hNum hDen_pos hDen_lt
    linarith
  have hAboveFloor :
      coarseMemFloor c₁ c₂ c_f c_d < localizedMemBound c₀ c₁ c₂ c_f c_d M_max E₀ n₂ := by
    unfold coarseMemFloor localizedMemBound
    have hGap_pos : 0 < (c₀ * (M_max : ℝ) + c_f * (E₀ : ℝ)) / (4096 * c_d * (n₂ : ℝ) ^ 3) :=
      div_pos hNum hDen_pos
    linarith
  exact ⟨hBound, hStrictDec, hAboveFloor⟩

-- ============================================================================
-- Theorem 6: Amortized Wall-Clock Speedup Volume-Scaling & Threshold Law
-- ============================================================================

/-- **Theorem 6 (`thm6_amortized_speedup_volume_scaling`).**
Under the linear work-and-adaptation cost model `denseStepCost` vs.
`amortizedSparseStepCost` with fixed active block count `M`, strictly positive
fixed overhead `(a + c_ad / K_ad) * M + b₀ > 0`, and positive coarse-step margin
`γ * (b₁ + c_ad / K_ad) < 64 * d`:
1. The speedup ratio `denseStepCost / amortizedSparseStepCost` strictly increases as
   volume side grows (`1 ≤ n₂ < n₂'`).
2. Whenever `64 * (n₂ : ℝ) ^ 3 * (64 * d - γ * (b₁ + c_ad / K_ad))
   ≥ γ * ((a + c_ad / K_ad) * M + b₀)`, the speedup ratio is guaranteed to be `≥ γ`. -/
theorem thm6_amortized_speedup_volume_scaling
    {d a b₀ b₁ c_ad K_ad γ : ℝ} {M n₂ n₂' : ℕ}
    (hd : 0 < d) (hb₁ : 0 ≤ b₁) (hc_ad : 0 ≤ c_ad) (hK_ad : 0 < K_ad)
    (hFix : 0 < (a + c_ad / K_ad) * (M : ℝ) + b₀)
    (hn₂ : 1 ≤ n₂) (hn_lt : n₂ < n₂')
    (hThresh :
      γ * ((a + c_ad / K_ad) * (M : ℝ) + b₀)
        ≤ 64 * (n₂ : ℝ) ^ 3 * (64 * d - γ * (b₁ + c_ad / K_ad))) :
    denseStepCost d n₂ / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂
      < denseStepCost d n₂' / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂'
    ∧ γ ≤ denseStepCost d n₂ / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂ := by
  have hn₂_pos : (0 : ℝ) < (n₂ : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn₂)
  have hn₂'_pos : (0 : ℝ) < (n₂' : ℝ) := by exact_mod_cast (lt_trans (lt_of_lt_of_le Nat.zero_lt_one hn₂) hn_lt)
  have hCoarse_nn : 0 ≤ b₁ + c_ad / K_ad := add_nonneg hb₁ (div_nonneg hc_ad (le_of_lt hK_ad))
  have hS1_pos : 0 < amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂ := by
    unfold amortizedSparseStepCost
    have h1 : 0 ≤ (b₁ + c_ad / K_ad) * (64 * (n₂ : ℝ) ^ 3) := mul_nonneg hCoarse_nn (by positivity)
    linarith
  have hS2_pos : 0 < amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂' := by
    unfold amortizedSparseStepCost
    have h1 : 0 ≤ (b₁ + c_ad / K_ad) * (64 * (n₂' : ℝ) ^ 3) := mul_nonneg hCoarse_nn (by positivity)
    linarith
  have hPow_lt : (n₂ : ℝ) ^ 3 < (n₂' : ℝ) ^ 3 := by
    have hCast : (n₂ : ℝ) < (n₂' : ℝ) := Nat.cast_lt.mpr hn_lt
    exact pow_lt_pow_left₀ hCast (le_of_lt hn₂_pos) (by norm_num)
  have hInc :
      denseStepCost d n₂ / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂
        < denseStepCost d n₂' / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂' := by
    rw [div_lt_div_iff₀ hS1_pos hS2_pos]
    unfold denseStepCost amortizedSparseStepCost
    have hDiff :
        d * (4096 * (n₂' : ℝ) ^ 3)
            * ((a + c_ad / K_ad) * (M : ℝ) + b₀ + (b₁ + c_ad / K_ad) * (64 * (n₂ : ℝ) ^ 3))
          - d * (4096 * (n₂ : ℝ) ^ 3)
            * ((a + c_ad / K_ad) * (M : ℝ) + b₀ + (b₁ + c_ad / K_ad) * (64 * (n₂' : ℝ) ^ 3))
          = 4096 * d * ((n₂' : ℝ) ^ 3 - (n₂ : ℝ) ^ 3) * ((a + c_ad / K_ad) * (M : ℝ) + b₀) := by
      ring
    have hPos :
        0 < 4096 * d * ((n₂' : ℝ) ^ 3 - (n₂ : ℝ) ^ 3) * ((a + c_ad / K_ad) * (M : ℝ) + b₀) := by
      have hSub : 0 < (n₂' : ℝ) ^ 3 - (n₂ : ℝ) ^ 3 := sub_pos.mpr hPow_lt
      positivity
    linarith
  have hGe : γ ≤ denseStepCost d n₂ / amortizedSparseStepCost a b₀ b₁ c_ad K_ad M n₂ := by
    rw [le_div_iff₀ hS1_pos]
    unfold denseStepCost amortizedSparseStepCost
    linarith
  exact ⟨hInc, hGe⟩

-- ============================================================================
-- Theorem 7: Exact Packed SoA Directed Face-Bucket Momentum Conservation
-- ============================================================================

/-- **Theorem 7 (`thm7_packed_face_bucket_momentum_conservation`).**
For ANY finite number of cells `N`, ANY finite packed face bucket of `E` directed
faces `(src, dst : Fin E → Fin N)`, and ANY face flux vector `Φ : Fin E → ℝ`,
the total discrete force summed across all cells vanishes identically:
`∑ i : Fin N, scatterFaceForce src dst Φ i = 0`.

Scope: Certifies exact Newton third-law / discrete momentum conservation across all
19 vectorized SoA face buckets (`l0_l0`, `l0_c1`, `l0_c2`, `c1_l0`, `c2_l0`, `cc_*`)
in exact arithmetic; floating-point residual `<= 1e-11` is verified in Gate 1. -/
theorem thm7_packed_face_bucket_momentum_conservation
    {N E : ℕ} (src dst : Fin E → Fin N) (Φ : Fin E → ℝ) :
    ∑ i : Fin N, scatterFaceForce src dst Φ i = 0 := by
  unfold scatterFaceForce
  rw [Finset.sum_sub_distrib]
  have hSrc :
      ∑ i : Fin N, ∑ e : Fin E, (if src e = i then Φ e else 0) = ∑ e : Fin E, Φ e := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl ?_
    intro e _
    simp
  have hDst :
      ∑ i : Fin N, ∑ e : Fin E, (if dst e = i then Φ e else 0) = ∑ e : Fin E, Φ e := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl ?_
    intro e _
    simp
  rw [hSrc, hDst, sub_self]

-- ============================================================================
-- Theorem 8: Operational Equal-Work Pareto Dominance & Foundation CLR Bridge
-- ============================================================================

/-- **Theorem 8 (`thm8_equal_work_pareto_and_foundation_clr_bridge`).**
Direct bridge tying Foundation's `U(1)` Bessel/CLR response and stiffness primitives to
operational equal-work Pareto dominance:
1. For any positive coupling `K > 0`, Foundation's exact response satisfies `R_U1 K > 0`,
   the stiffness weight satisfies `log(I0 K) > 0`, and `√(log(I0 K)) > 0`.
2. Whenever a static control spends at least as much work (`W_ad ≤ W_st`), at least as
   much mean memory (`M_ad ≤ M_st`), and strictly more final memory (`F_ad < F_st`),
   while Adaptive achieves strictly lower phase error (`ε_ad < ε_st`), Adaptive strictly
   Pareto-dominates Static under EVERY nonnegative linear scalarization
   `w_W * W + w_M * M + w_F * F + w_ε * ε` with `w_ε > 0`. -/
theorem thm8_equal_work_pareto_and_foundation_clr_bridge
    {K W_ad W_st M_ad M_st F_ad F_st ε_ad ε_st w_W w_M w_F w_ε : ℝ}
    (hK : 0 < K)
    (hW : W_ad ≤ W_st) (hM : M_ad ≤ M_st) (hF : F_ad < F_st) (hε : ε_ad < ε_st)
    (hwW : 0 ≤ w_W) (hwM : 0 ≤ w_M) (hwF : 0 ≤ w_F) (hwε : 0 < w_ε) :
    0 < R_U1 K
      ∧ 0 < Real.log (I0 K)
      ∧ 0 < Real.sqrt (Real.log (I0 K))
      ∧ w_W * W_ad + w_M * M_ad + w_F * F_ad + w_ε * ε_ad
          < w_W * W_st + w_M * M_st + w_F * F_st + w_ε * ε_st := by
  have hR_pos : 0 < R_U1 K := by
    rw [R_U1_eq_R0]
    exact R0_pos_of_pos K hK
  have hI0_gt_one : 1 < I0 K := by
    have hI0_zero : I0 0 = 1 := by
      unfold I0
      simp [Real.pi_ne_zero]
    have hDeriv : ∀ x : ℝ, HasDerivAt I0 (I1 x) x := hasDerivAt_I0
    have hMono : StrictMonoOn I0 (Set.Ici 0) := by
      refine strictMonoOn_of_deriv_pos (convex_Ici 0) ?_ ?_
      · exact fun x _ => (hDeriv x).continuousAt.continuousWithinAt
      · intro x hx
        rw [interior_Ici] at hx
        rw [(hDeriv x).deriv]
        have hR0 : 0 < R0 x := R0_pos_of_pos x hx
        have hI0p : 0 < I0 x := I0_pos x
        have hEq : I1 x = R0 x * I0 x := by
          unfold R0
          field_simp [ne_of_gt hI0p]
        rw [hEq]
        exact mul_pos hR0 hI0p
    have hLt : I0 0 < I0 K := hMono Set.self_mem_Ici (le_of_lt hK) hK
    rwa [hI0_zero] at hLt
  have hLog_pos : 0 < Real.log (I0 K) := Real.log_pos hI0_gt_one
  have hSqrt_pos : 0 < Real.sqrt (Real.log (I0 K)) := Real.sqrt_pos.mpr hLog_pos
  have hPareto :
      w_W * W_ad + w_M * M_ad + w_F * F_ad + w_ε * ε_ad
        < w_W * W_st + w_M * M_st + w_F * F_st + w_ε * ε_st := by
    have h1 : w_W * W_ad ≤ w_W * W_st := mul_le_mul_of_nonneg_left hW hwW
    have h2 : w_M * M_ad ≤ w_M * M_st := mul_le_mul_of_nonneg_left hM hwM
    have h3 : w_F * F_ad ≤ w_F * F_st := mul_le_mul_of_nonneg_left (le_of_lt hF) hwF
    have h4 : w_ε * ε_ad < w_ε * ε_st := mul_lt_mul_of_pos_left hε hwε
    linarith
  exact ⟨hR_pos, hLog_pos, hSqrt_pos, hPareto⟩

end

end Platonic.MultiscaleEqualWorkHandoff
