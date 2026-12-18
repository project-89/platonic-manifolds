import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.SettledLattice

/-!
# R-X10 Formal Proof Packet — Faithful Crystals: InfoNCE Self-Distinguishability,
# Non-Abelian 3D Symmetry Collapse, and Unified 3-Sector Living Coherence Ascent

Proves the algebraic, geometric, thermodynamic, and continuous-time foundations of Experiment
R-X10 (`faithful_crystal`), unifying:
1. Non-Abelian collapse of the 3D tetrahedron (`A_4`) and 3D cube (`S_4`) symmetry groups in any
   commuting group (including `SO(2)`), paired with explicit constructive `SO(3)` witnesses.
2. Exact global `O(D)` invariance, Nematic collision-vs-antipodal blindness, and the exact
   analytical inverse-temperature bound `β > log((N-1)/(m-1)) / (1 - c_max)` proving that
   InfoNCE Boltzmann self-distinguishability strictly penalizes every quotient-shadow collapse
   relative to any `c_max`-separated faithful crystal.
3. Exact closed-form derivative of the InfoNCE self-contrastive potential and unified 3-sector
   (`Space Q + SO(D) Gauge R + Foundation CLR K + Centering + Nematic + InfoNCE`) continuous-time
   Free Coherence Capital ascent (`dF/dt ≥ 0`).
4. Online betrayal cauterization via Foundation's `4/r` critical death line (`SettledLattice`).

## Honest Scope & Hard Boundaries
- All differential identities hold pointwise along smooth curves satisfying the stated tangent
  velocity equations; discrete RK2/Cayley step error is verified numerically in Gate 1.
- The thermodynamic shadow-gap theorem compares configurations globally on InfoNCE potential;
  global convergence from random initializations under corrupted observations is an empirical
  measurement tested in Splits A–C, not a theorem proved here.
- `betrayal_cauterization_neg_drift` certifies instantaneous negative bond drift `K̇_e < 0`
  whenever post-shock alignment satisfies `c_e ≤ 4/r`; survival of the surrounding crystal under
  multi-edge online betrayal shocks is tested empirically in Split B (Gate 4).
-/

namespace Platonic.FaithfulCrystal

open scoped Matrix BigOperators
open Matrix Foundation.Rung0 Foundation.Rung0.JointCoherenceAscent Foundation.Rung0.SettledLattice

/-! ## Section 1: Non-Abelian 3D Symmetry Groups (`A_4` & `S_4`) — Abelian Collapse & `SO(3)` Witnesses -/

/-- **ABELIAN COLLAPSE OF THE 3D TETRAHEDRON GROUP `A_4`.**
In any group `G`, if `a` and `b` satisfy the `A_4` presentation `a^3 = 1`, `b^2 = 1`, `(a*b)^3 = 1`
AND commute (`a * b = b * a`), then `b = 1` (collapsing `A_4` to its Abelianization `Z_3`). -/
theorem a4_abelian_collapse {G : Type*} [Group G] (a b : G)
    (ha : a ^ 3 = 1) (hb : b ^ 2 = 1) (hab : (a * b) ^ 3 = 1) (hcomm : a * b = b * a) :
    b = 1 := by
  have hmul : (a * b) ^ 3 = a ^ 3 * b ^ 3 := Commute.mul_pow hcomm 3
  rw [hab, ha, one_mul] at hmul
  have hb3 : b ^ 3 = 1 := hmul.symm
  have hb_eq : b ^ 3 = b ^ 2 * b := by rw [pow_succ]
  rw [hb3, hb, one_mul] at hb_eq
  exact hb_eq.symm

/-- **ABELIAN COLLAPSE OF THE 3D CUBE GROUP `S_4`.**
In any group `G`, if `g₁, g₂` satisfy the `S_4` generator relations `g₁^4 = 1`, `g₂^4 = 1`,
`(g₁ * g₂)^3 = 1` AND commute (`g₁ * g₂ = g₂ * g₁`), then `g₁ * g₂ = 1` (hence `g₂ = g₁⁻¹`,
collapsing the 24-element cube rotation group onto a single cyclic subgroup). -/
theorem s4_abelian_collapse {G : Type*} [Group G] (g₁ g₂ : G)
    (h1 : g₁ ^ 4 = 1) (h2 : g₂ ^ 4 = 1) (h12 : (g₁ * g₂) ^ 3 = 1) (hcomm : g₁ * g₂ = g₂ * g₁) :
    g₁ * g₂ = 1 := by
  have h4 : (g₁ * g₂) ^ 4 = 1 := by
    rw [Commute.mul_pow hcomm 4, h1, h2, one_mul]
  have hsplit : (g₁ * g₂) ^ 4 = (g₁ * g₂) ^ 3 * (g₁ * g₂) := by rw [pow_succ]
  rw [h4, h12, one_mul] at hsplit
  exact hsplit.symm

/-- Explicit 3D tetrahedron 120-degree axis-cycling generator `Ra3 ∈ SO(3)`. -/
def Ra3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 0, 1; 1, 0, 0; 0, 1, 0]

/-- Explicit 3D tetrahedron 180-degree x-axis flip generator `Rb3 ∈ SO(3)`. -/
def Rb3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![1, 0, 0; 0, -1, 0; 0, 0, -1]

theorem a4_so3_Ra_ortho : Ra3ᵀ * Ra3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Ra3, Matrix.mul_apply, Fin.sum_univ_three]

theorem a4_so3_Ra_det : Ra3.det = 1 := by
  simp [Ra3, Matrix.det_fin_three]

theorem a4_so3_Rb_ortho : Rb3ᵀ * Rb3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Rb3, Matrix.mul_apply, Fin.sum_univ_three]

theorem a4_so3_Rb_det : Rb3.det = 1 := by
  simp [Rb3, Matrix.det_fin_three]

theorem a4_so3_relations :
    Ra3 ^ 3 = 1 ∧ Rb3 ^ 2 = 1 ∧ (Ra3 * Rb3) ^ 3 = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Ra3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Rb3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Ra3, Rb3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]

theorem a4_so3_nonabelian : Ra3 * Rb3 ≠ Rb3 * Ra3 := by
  intro h
  have h02 := congr_fun (congr_fun h 0) 2
  simp [Ra3, Rb3, Matrix.mul_apply, Fin.sum_univ_three] at h02
  norm_num at h02

/-- Explicit 3D cube 90-degree x-rotation generator `Rx3 ∈ SO(3)`. -/
def Rx3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![1, 0, 0; 0, 0, -1; 0, 1, 0]

/-- Explicit 3D cube 90-degree y-rotation generator `Ry3 ∈ SO(3)`. -/
def Ry3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 0, 1; 0, 1, 0; -1, 0, 0]

theorem s4_so3_Rx_ortho : Rx3ᵀ * Rx3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Rx3, Matrix.mul_apply, Fin.sum_univ_three]

theorem s4_so3_Rx_det : Rx3.det = 1 := by
  simp [Rx3, Matrix.det_fin_three]

theorem s4_so3_Ry_ortho : Ry3ᵀ * Ry3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Ry3, Matrix.mul_apply, Fin.sum_univ_three]

theorem s4_so3_Ry_det : Ry3.det = 1 := by
  simp [Ry3, Matrix.det_fin_three]

theorem s4_so3_relations :
    Rx3 ^ 4 = 1 ∧ Ry3 ^ 4 = 1 ∧ (Rx3 * Ry3) ^ 3 = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Rx3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Ry3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Rx3, Ry3, pow_succ, pow_zero, Matrix.mul_apply, Fin.sum_univ_three]

theorem s4_so3_nonabelian : Rx3 * Ry3 ≠ Ry3 * Rx3 := by
  intro h
  have h01 := congr_fun (congr_fun h 0) 1
  simp [Rx3, Ry3, Matrix.mul_apply, Fin.sum_univ_three] at h01

/-! ## Section 2: InfoNCE Boltzmann Self-Distinguishability — Invariance & Shadow-Collapse Penalty Gap -/

/-- Euclidean inner product on `Fin D → ℝ`. -/
def vdot {D : ℕ} (u v : Fin D → ℝ) : ℝ := ∑ d : Fin D, u d * v d

/-- Squared Euclidean norm on `Fin D → ℝ`. -/
def vnormSq {D : ℕ} (u : Fin D → ℝ) : ℝ := vdot u u

theorem vnormSq_nonneg {D : ℕ} (u : Fin D → ℝ) : 0 ≤ vnormSq u := by
  unfold vnormSq vdot
  exact Finset.sum_nonneg fun d _ => mul_self_nonneg (u d)

/-- Frobenius squared norm on `D × D` real matrices. -/
def frobSq {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ i : Fin D, ∑ j : Fin D, (A i j) ^ 2

theorem frobSq_nonneg {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : 0 ≤ frobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Orthogonal matrices preserve Euclidean inner products. -/
theorem vdot_ortho_inv {D : ℕ} (O : Matrix (Fin D) (Fin D) ℝ)
    (hO : Oᵀ * O = 1) (u v : Fin D → ℝ) :
    vdot (O *ᵥ u) (O *ᵥ v) = vdot u v := by
  have hEntry : ∀ a b : Fin D, ∑ d : Fin D, O d a * O d b = if a = b then 1 else 0 := by
    intro a b
    have h := congr_fun (congr_fun hO a) b
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h
  unfold vdot
  simp only [Matrix.mulVec, dotProduct]
  calc ∑ d : Fin D, (∑ a : Fin D, O d a * u a) * (∑ b : Fin D, O d b * v b)
      = ∑ d : Fin D, ∑ a : Fin D, ∑ b : Fin D, (O d a * u a) * (O d b * v b) := by
          refine Finset.sum_congr rfl fun d _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _
    _ = ∑ a : Fin D, ∑ b : Fin D, (∑ d : Fin D, O d a * O d b) * (u a * v b) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun b _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun d _ => by ring
    _ = ∑ a : Fin D, ∑ b : Fin D, (if a = b then 1 else 0) * (u a * v b) := by
          refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by rw [hEntry a b]
    _ = ∑ a : Fin D, u a * v a := by
          refine Finset.sum_congr rfl fun a _ => ?_
          simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]

/-- Nematic quartic repulsion `⟨u, v⟩²` cannot distinguish a site collision (`v = u`) from an
antipodal pair (`v = -u`). -/
theorem nematic_blind_to_collision_vs_antipodal {D : ℕ} (u : Fin D → ℝ) (hu : vdot u u = 1) :
    (vdot u u) ^ 2 = (vdot u (-u)) ^ 2 := by
  have hneg : vdot u (-u) = -vdot u u := by
    simp only [vdot, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib]
  rw [hneg, hu]
  norm_num

/-- Boltzmann self-contrast strictly separates a collision (`v = u`) from an antipodal pair
(`v = -u`) at every positive inverse temperature `β > 0`. -/
theorem infonce_separates_collision_from_antipodal {D : ℕ} (u : Fin D → ℝ) (hu : vdot u u = 1)
    {β : ℝ} (hβ : 0 < β) :
    Real.exp (β * vdot u (-u)) < Real.exp (β * vdot u u) := by
  have hneg : vdot u (-u) = -1 := by
    have : vdot u (-u) = -vdot u u := by
      simp only [vdot, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib]
    rw [this, hu]
  rw [hneg, hu]
  apply Real.exp_lt_exp.mpr
  linarith

/-- Normalized Boltzmann self-contrast partition sum for site `i`. -/
noncomputable def infoncePartition {N D : ℕ} (β : ℝ) (Q : Fin N → Fin D → ℝ) (i : Fin N) : ℝ :=
  (∑ j : Fin N, Real.exp (β * vdot (Q i) (Q j))) / (N : ℝ)

/-- Unnormalized Boltzmann self-contrast sum for site `i`. -/
noncomputable def infonceSum {N D : ℕ} (β : ℝ) (Q : Fin N → Fin D → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, Real.exp (β * vdot (Q i) (Q j))

/-- InfoNCE self-distinguishability potential:
`V_InfoNCE(Q; β) = (γ_d / β) ∑_i log((1/N) ∑_j exp(β ⟨Q_i, Q_j⟩))`. -/
noncomputable def infoncePotential {N D : ℕ} (γ_d β : ℝ) (Q : Fin N → Fin D → ℝ) : ℝ :=
  (γ_d / β) * ∑ i : Fin N, Real.log (infoncePartition β Q i)

theorem infonceSum_pos {N D : ℕ} [NeZero N] (β : ℝ) (Q : Fin N → Fin D → ℝ) (i : Fin N) :
    0 < infonceSum β Q i := by
  unfold infonceSum
  exact Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩

theorem infoncePartition_pos {N D : ℕ} [NeZero N] (β : ℝ) (Q : Fin N → Fin D → ℝ) (i : Fin N) :
    0 < infoncePartition β Q i := by
  unfold infoncePartition
  have hN : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  exact div_pos (infonceSum_pos β Q i) hN

/-- **GLOBAL `O(D)` INVARIANCE OF InfoNCE SELF-DISTINGUISHABILITY.** -/
theorem infoncePotential_ortho_inv {N D : ℕ} (γ_d β : ℝ) (O : Matrix (Fin D) (Fin D) ℝ)
    (hO : Oᵀ * O = 1) (Q : Fin N → Fin D → ℝ) :
    infoncePotential γ_d β (fun i => O *ᵥ Q i) = infoncePotential γ_d β Q := by
  unfold infoncePotential infoncePartition
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 2
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [vdot_ortho_inv O hO]

/-- **COLLISION CLUSTER LOWER BOUND.**
If site `i` belongs to a collapsed shadow cluster `S` of `m` sites all satisfying `⟨Q_i, Q_j⟩ = 1`,
then `infonceSum β Q i ≥ m * exp(β)`. -/
theorem infonce_site_collision_lower_bound {N D : ℕ} (β : ℝ) (Q : Fin N → Fin D → ℝ)
    (i : Fin N) (S : Finset (Fin N)) (hS : ∀ j ∈ S, vdot (Q i) (Q j) = 1) :
    (S.card : ℝ) * Real.exp β ≤ infonceSum β Q i := by
  unfold infonceSum
  calc (S.card : ℝ) * Real.exp β
      = ∑ _j ∈ S, Real.exp β := by rw [Finset.sum_const, nsmul_eq_mul]
    _ = ∑ j ∈ S, Real.exp (β * vdot (Q i) (Q j)) := by
          refine Finset.sum_congr rfl fun j hj => by rw [hS j hj, mul_one]
    _ ≤ ∑ j ∈ Finset.univ, Real.exp (β * vdot (Q i) (Q j)) :=
          Finset.sum_le_univ_sum_of_nonneg fun j => (Real.exp_pos _).le

/-- **SEPARATED CRYSTAL UPPER BOUND.**
If site `i` is unit-norm (`⟨Q_i, Q_i⟩ = 1`) and separated from every distinct site
(`⟨Q_i, Q_j⟩ ≤ c_max` for all `j ≠ i`) at `β > 0`, then
`infonceSum β Q i ≤ exp(β) + (N - 1) * exp(β * c_max)`. -/
theorem infonce_site_separated_upper_bound {N D : ℕ} [NeZero N] {β c_max : ℝ} (hβ : 0 < β)
    (Q : Fin N → Fin D → ℝ) (i : Fin N)
    (hunit : vdot (Q i) (Q i) = 1) (hsep : ∀ j : Fin N, j ≠ i → vdot (Q i) (Q j) ≤ c_max) :
    infonceSum β Q i ≤ Real.exp β + ((N - 1 : ℕ) : ℝ) * Real.exp (β * c_max) := by
  unfold infonceSum
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  rw [hunit, mul_one]
  have hcard : (Finset.univ.erase i).card = N - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
  have hrest : ∑ j ∈ Finset.univ.erase i, Real.exp (β * vdot (Q i) (Q j)) ≤
      ((N - 1 : ℕ) : ℝ) * Real.exp (β * c_max) := by
    calc ∑ j ∈ Finset.univ.erase i, Real.exp (β * vdot (Q i) (Q j))
        ≤ ∑ _j ∈ Finset.univ.erase i, Real.exp (β * c_max) := by
            refine Finset.sum_le_sum fun j hj => Real.exp_le_exp.mpr ?_
            exact mul_le_mul_of_nonneg_left (hsep j (Finset.ne_of_mem_erase hj)) hβ.le
      _ = ((Finset.univ.erase i).card : ℝ) * Real.exp (β * c_max) := by
            rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((N - 1 : ℕ) : ℝ) * Real.exp (β * c_max) := by rw [hcard]
  linarith

/-- **EXACT SITE-LEVEL SHADOW-COLLAPSE PENALTY GAP.**
Whenever `(N - 1) * exp(β * (c_max - 1)) < (m - 1)` (equivalently `β > log((N-1)/(m-1)) / (1 - c_max)`),
every site in a colliding shadow cluster of size `m ≥ 2` has strictly higher Boltzmann self-contrast
partition sum than any unit-norm `c_max`-separated crystal site. -/
theorem infonce_shadow_site_strictly_higher {N D : ℕ} [NeZero N] {β c_max : ℝ} (hβ : 0 < β)
    (Q_sep Q_sh : Fin N → Fin D → ℝ) (i : Fin N) (m : ℕ)
    (hunit : vdot (Q_sep i) (Q_sep i) = 1)
    (hsep : ∀ j : Fin N, j ≠ i → vdot (Q_sep i) (Q_sep j) ≤ c_max)
    (S : Finset (Fin N)) (hcard : m ≤ S.card) (hS : ∀ j ∈ S, vdot (Q_sh i) (Q_sh j) = 1)
    (hgap : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c_max - 1)) < (m : ℝ) - 1) :
    infoncePartition β Q_sep i < infoncePartition β Q_sh i := by
  have hN : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  unfold infoncePartition
  apply div_lt_div_of_pos_right _ hN
  change infonceSum β Q_sep i < infonceSum β Q_sh i
  have hup := infonce_site_separated_upper_bound hβ Q_sep i hunit hsep
  have hlo := infonce_site_collision_lower_bound β Q_sh i S hS
  have hm_le : (m : ℝ) ≤ (S.card : ℝ) := Nat.cast_le.mpr hcard
  have hexp_pos : 0 < Real.exp β := Real.exp_pos β
  have hmul_gap : ((N - 1 : ℕ) : ℝ) * Real.exp (β * c_max) < ((m : ℝ) - 1) * Real.exp β := by
    have hsplit : Real.exp (β * c_max) = Real.exp (β * (c_max - 1)) * Real.exp β := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hsplit, ← mul_assoc]
    exact mul_lt_mul_of_pos_right hgap hexp_pos
  have hlt : Real.exp β + ((N - 1 : ℕ) : ℝ) * Real.exp (β * c_max) < (m : ℝ) * Real.exp β := by
    linarith
  have hle_S : (m : ℝ) * Real.exp β ≤ (S.card : ℝ) * Real.exp β :=
    mul_le_mul_of_nonneg_right hm_le hexp_pos.le
  linarith

/-- **GLOBAL CRYSTAL-VS-SHADOW THERMODYNAMIC DOMINANCE THEOREM.**
If every site of a faithful crystal `Q_sep` is unit-norm and `c_max`-separated, while every site
of a quotient shadow `Q_sh` belongs to a colliding cluster of size at least `m ≥ 2`, then at any
`γ_d > 0` and `β > 0` satisfying `(N - 1) * exp(β * (c_max - 1)) < m - 1`, the faithful crystal has
strictly lower InfoNCE penalty than the quotient shadow (hence strictly higher Free Coherence Capital
at equal edge alignment). -/
theorem infonce_total_crystal_beats_shadow {N D : ℕ} [NeZero N] {γ_d β c_max : ℝ}
    (hγd : 0 < γ_d) (hβ : 0 < β) (m : ℕ)
    (Q_sep Q_sh : Fin N → Fin D → ℝ)
    (hunit : ∀ i : Fin N, vdot (Q_sep i) (Q_sep i) = 1)
    (hsep : ∀ i j : Fin N, j ≠ i → vdot (Q_sep i) (Q_sep j) ≤ c_max)
    (hsh : ∀ i : Fin N, ∃ S : Finset (Fin N), m ≤ S.card ∧ ∀ j ∈ S, vdot (Q_sh i) (Q_sh j) = 1)
    (hgap : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c_max - 1)) < (m : ℝ) - 1) :
    infoncePotential γ_d β Q_sep < infoncePotential γ_d β Q_sh := by
  unfold infoncePotential
  apply mul_lt_mul_of_pos_left _ (div_pos hγd hβ)
  apply Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty
  intro i _
  obtain ⟨S, hcard, hS⟩ := hsh i
  exact Real.log_lt_log (infoncePartition_pos β Q_sep i)
    (infonce_shadow_site_strictly_higher hβ Q_sep Q_sh i m (hunit i) (hsep i) S hcard hS hgap)

/-! ## Section 3: Exact InfoNCE Derivative & Unified 3-Sector Living Coherence Ascent -/

/-- Row-normalized Boltzmann contrast weight `p_{ij}(Q; β)`. -/
noncomputable def infonceWeight {N D : ℕ} (β : ℝ) (Q : Fin N → Fin D → ℝ) (i j : Fin N) : ℝ :=
  Real.exp (β * vdot (Q i) (Q j)) / infonceSum β Q i

/-- Exact time derivative of the InfoNCE self-distinguishability potential along smooth site curves. -/
theorem infoncePotential_hasDerivAt {N D : ℕ} [NeZero N] (γ_d β : ℝ) (hβ : β ≠ 0)
    (Q : ℝ → Fin N → Fin D → ℝ) (vQ : Fin N → Fin D → ℝ) (t : ℝ)
    (hQ : ∀ i d, HasDerivAt (fun s => Q s i d) (vQ i d) t) :
    HasDerivAt (fun s => infoncePotential γ_d β (Q s))
      (∑ i : Fin N, ∑ d : Fin D,
        γ_d * (∑ j : Fin N, (infonceWeight β (Q t) i j + infonceWeight β (Q t) j i) * Q t j d) * vQ i d) t := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hdot : ∀ i j : Fin N,
      HasDerivAt (fun s => vdot (Q s i) (Q s j))
        (∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t :=
    fun i j => HasDerivAt.fun_sum fun d _ => (hQ i d).mul (hQ j d)
  have hexp : ∀ i j : Fin N,
      HasDerivAt (fun s => Real.exp (β * vdot (Q s i) (Q s j)))
        (Real.exp (β * vdot (Q t i) (Q t j)) * (β * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d))) t :=
    fun i j => ((hdot i j).const_mul β).exp
  have hpart : ∀ i : Fin N,
      HasDerivAt (fun s => infoncePartition β (Q s) i)
        ((∑ j : Fin N, Real.exp (β * vdot (Q t i) (Q t j)) *
          (β * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d))) / (N : ℝ)) t :=
    fun i => (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hexp i j).div_const (N : ℝ)
  have hlog : ∀ i : Fin N,
      HasDerivAt (fun s => Real.log (infoncePartition β (Q s) i))
        (β * ∑ j : Fin N, infonceWeight β (Q t) i j *
          ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t := by
    intro i
    have h := (hpart i).log (infoncePartition_pos β (Q t) i).ne'
    convert h using 1
    unfold infoncePartition infonceWeight
    have hSpos : infonceSum β (Q t) i ≠ 0 := (infonceSum_pos β (Q t) i).ne'
    have hNne : (N : ℝ) ≠ 0 := hN_pos.ne'
    rw [div_div_div_cancel_right₀ hNne]
    unfold infonceSum
    rw [Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hlog i).const_mul (γ_d / β)
  convert htot using 1
  symm
  calc (γ_d / β) * ∑ i : Fin N, β * ∑ j : Fin N, infonceWeight β (Q t) i j *
          ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)
      = γ_d * ∑ i : Fin N, ∑ j : Fin N, infonceWeight β (Q t) i j *
          ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) := by
            rw [← Finset.mul_sum]
            have hbc : (γ_d / β) * β = γ_d := div_mul_cancel₀ γ_d hβ
            rw [← mul_assoc, hbc]
    _ = γ_d * ((∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, infonceWeight β (Q t) i j * Q t j d * vQ i d) +
               (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, infonceWeight β (Q t) i j * Q t i d * vQ j d)) := by
            congr 1
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
    _ = γ_d * ((∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, infonceWeight β (Q t) i j * Q t j d * vQ i d) +
               (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, infonceWeight β (Q t) j i * Q t j d * vQ i d)) := by
            congr 2
            rw [Finset.sum_comm]
    _ = ∑ i : Fin N, ∑ d : Fin D,
          γ_d * (∑ j : Fin N, (infonceWeight β (Q t) i j + infonceWeight β (Q t) j i) * Q t j d) * vQ i d := by
            rw [← Finset.sum_add_distrib, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_add_distrib]
            have hmerge :
                ∑ j : Fin N, ((∑ d : Fin D, infonceWeight β (Q t) i j * Q t j d * vQ i d) +
                              (∑ d : Fin D, infonceWeight β (Q t) j i * Q t j d * vQ i d)) =
                ∑ j : Fin N, ∑ d : Fin D,
                  (infonceWeight β (Q t) i j + infonceWeight β (Q t) j i) * Q t j d * vQ i d := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun d _ => by ring
            rw [hmerge, Finset.sum_comm, Finset.mul_sum]
            refine Finset.sum_congr rfl fun d _ => ?_
            simp only [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun j _ => by ring

/-- Labeled relational edge `(src, dst, op)`. -/
structure RelEdge (N M_op : ℕ) where
  src : Fin N
  dst : Fin N
  op : Fin M_op

/-- Gauge-twisted edge alignment `c_e = ⟨Q_dst, R_op Q_src⟩`. -/
def edgeAlign {N D M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ) (e : Fin E) : ℝ :=
  vdot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)

/-- Operator cross-covariance `M_a = ∑_{e: op=a} K_e Q_dst Q_srcᵀ`. -/
def opCrossCov {N D M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : Matrix (Fin D) (Fin D) ℝ :=
  Matrix.of fun i j => ∑ e : Fin E, if (edges e).op = a then K e * Q (edges e).dst i * Q (edges e).src j else 0

/-- Skew-symmetric gauge angular velocity `Ω = ½(M Rᵀ - R Mᵀ)`. -/
noncomputable def gaugeSkew {D : ℕ} (M R : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  ((1 : ℝ) / 2) • (M * Rᵀ - R * Mᵀ)

theorem gaugeSkew_skew {D : ℕ} (M R : Matrix (Fin D) (Fin D) ℝ) :
    (gaugeSkew M R)ᵀ = -gaugeSkew M R := by
  ext i j
  simp only [gaugeSkew, Matrix.transpose_smul, Matrix.transpose_sub, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.neg_apply, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul]
  ring

/-- Tangent projection of an ambient gradient `g` onto `T_q S^(D-1)`. -/
def tangProj {D : ℕ} (q g : Fin D → ℝ) : Fin D → ℝ :=
  fun d => g d - vdot q g * q d

theorem dot_eq_normSq_tangProj {D : ℕ} (q g : Fin D → ℝ) (hq : vdot q q = 1) :
    vdot g (tangProj q g) = vnormSq (tangProj q g) := by
  have h1 : vdot g (tangProj q g) = vdot g g - (vdot q g) ^ 2 := by
    unfold vdot tangProj
    calc ∑ d : Fin D, g d * (g d - (∑ k : Fin D, q k * g k) * q d)
        = (∑ d : Fin D, g d * g d) - (∑ k : Fin D, q k * g k) * (∑ d : Fin D, q d * g d) := by
            rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
      _ = (∑ d : Fin D, g d * g d) - (∑ d : Fin D, q d * g d) ^ 2 := by ring
  have h2 : vnormSq (tangProj q g) = vdot g g - (vdot q g) ^ 2 := by
    unfold vnormSq vdot tangProj
    set c := ∑ k : Fin D, q k * g k
    calc ∑ d : Fin D, (g d - c * q d) * (g d - c * q d)
        = (∑ d : Fin D, g d * g d) - 2 * c * (∑ d : Fin D, q d * g d) +
          c ^ 2 * (∑ d : Fin D, q d * q d) := by
            simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun d _ => by ring
      _ = (∑ d : Fin D, g d * g d) - 2 * c * c + c ^ 2 * 1 := by
            have hqq : ∑ d : Fin D, q d * q d = 1 := hq
            rw [hqq]
      _ = (∑ d : Fin D, g d * g d) - c ^ 2 := by ring
  rw [h1, h2]

/-- Single-operator gauge trace ascent identity: `d/dt Tr(Rᵀ M) = η_R ‖Ω‖_F²`. -/
theorem gauge_trace_ascent {D : ℕ} (R : ℝ → Matrix (Fin D) (Fin D) ℝ)
    (M : Matrix (Fin D) (Fin D) ℝ) (η_R t : ℝ)
    (hR : ∀ i j, HasDerivAt (fun s => R s i j) (((η_R • gaugeSkew M (R t)) * R t) i j) t) :
    HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s i j * M i j)
      (η_R * frobSq (gaugeSkew M (R t))) t := by
  have hsum : HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s i j * M i j)
      (∑ i : Fin D, ∑ j : Fin D, (((η_R • gaugeSkew M (R t)) * R t) i j) * M i j) t :=
    HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (hR i j).mul_const (M i j)
  convert hsum using 1
  set A := M * (R t)ᵀ
  set Ω := gaugeSkew M (R t)
  have hLHS : ∑ i : Fin D, ∑ j : Fin D, (((η_R • Ω) * R t) i j) * M i j =
      η_R * ∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    calc ∑ j : Fin D, (((η_R • Ω) * R t) i j) * M i j
        = ∑ j : Fin D, ∑ k : Fin D, (η_R * Ω i k * R t k j) * M i j := by
            refine Finset.sum_congr rfl fun j _ => ?_
            simp only [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul]
      _ = ∑ k : Fin D, ∑ j : Fin D, (η_R * Ω i k * R t k j) * M i j := Finset.sum_comm
      _ = η_R * ∑ k : Fin D, Ω i k * A i k := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun k _ => ?_
            simp only [A, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
  have hskew : ∀ i k : Fin D, Ω k i = -Ω i k := by
    intro i k
    have h := congr_fun (congr_fun (gaugeSkew_skew M (R t)) i) k
    simpa [Matrix.transpose_apply, Matrix.neg_apply] using h
  have hAt : ∑ i : Fin D, ∑ k : Fin D, Ω i k * A k i = -∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k := by
    rw [Finset.sum_comm]
    have : ∑ k : Fin D, ∑ i : Fin D, Ω i k * A k i =
        ∑ k : Fin D, ∑ i : Fin D, -(Ω k i * A k i) := by
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
      rw [hskew k i]; ring
    rw [this]
    simp only [Finset.sum_neg_distrib]
  have hΩ_def : ∀ i k : Fin D, Ω i k = (1 / 2 : ℝ) * (A i k - A k i) := by
    intro i k
    simp only [Ω, gaugeSkew, A, Matrix.smul_apply, Matrix.sub_apply, Matrix.mul_apply,
      Matrix.transpose_apply, smul_eq_mul]
    congr 1; congr 1
    refine Finset.sum_congr rfl fun j _ => by ring
  have hFrob : frobSq Ω = ∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k := by
    unfold frobSq
    have h1 : ∑ i : Fin D, ∑ k : Fin D, (Ω i k) ^ 2 =
        (1 / 2 : ℝ) * ((∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k) -
          (∑ i : Fin D, ∑ k : Fin D, Ω i k * A k i)) := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [sq, hΩ_def i k]; ring
    rw [h1, hAt]; ring
  rw [hLHS, hFrob]

/-- Ambient Euclidean gradient on site `i` including Gauge transport, Dipole centering, Nematic
quartic spreading, and InfoNCE Boltzmann self-distinguishability. -/
noncomputable def siteGradInfoNCE {N D M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (γ₁ γ₂ γ_d β : ℝ) (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : Fin E → ℝ) (i : Fin N) : Fin D → ℝ :=
  fun d =>
    (∑ e : Fin E, if (edges e).dst = i then K e * (R (edges e).op *ᵥ Q (edges e).src) d else 0) +
    (∑ e : Fin E, if (edges e).src = i then K e * ((R (edges e).op)ᵀ *ᵥ Q (edges e).dst) d else 0) -
    γ₁ * (∑ j : Fin N, Q j d) -
    γ₂ * (∑ j : Fin N, vdot (Q i) (Q j) * Q j d) -
    γ_d * (∑ j : Fin N, (infonceWeight β Q i j + infonceWeight β Q j i) * Q j d)

/-- Total 3-Sector + InfoNCE Free Coherence Capital functional `F_InfoNCE(Q, R, K)`. -/
noncomputable def freeCapitalInfoNCE {N D M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (r γ₁ γ₂ γ_d β : ℝ) (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, (K e * edgeAlign edges Q R e - clrCost r (K e))) -
  (γ₁ / 2) * (∑ d : Fin D, (∑ i : Fin N, Q i d) ^ 2) -
  (γ₂ / 4) * (∑ i : Fin N, ∑ j : Fin N, (vdot (Q i) (Q j)) ^ 2) -
  infoncePotential γ_d β Q

/-- **UNIFIED 3-SECTOR + InfoNCE CONTINUOUS-TIME FREE COHERENCE CAPITAL ASCENT THEOREM.**
Along smooth trajectories of unit-sphere sites `Q(t)`, gauge operators `R(t)`, and positive
Foundation CLR bonds `K(t)` governed by the coupled Space + Gauge + CLR + InfoNCE flow,
`dF_InfoNCE/dt` equals the exact non-negative sum of squares across all three living sectors. -/
theorem unified_infonce_space_gauge_clr_ascent {N D M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r η_R η_K γ₁ γ₂ γ_d β : ℝ)
    (hr : 0 < r) (hηR : 0 ≤ η_R) (hηK : 0 ≤ η_K) (hβ : β ≠ 0)
    (Q : ℝ → Fin N → Fin D → ℝ)
    (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hunit : ∀ i, vdot (Q t i) (Q t i) = 1)
    (hKpos : ∀ e, 0 < K t e)
    (hQ : ∀ i d, HasDerivAt (fun s => Q s i d)
      (tangProj (Q t i) (siteGradInfoNCE edges γ₁ γ₂ γ_d β (Q t) (R t) (K t) i) d) t)
    (hR : ∀ a i j, HasDerivAt (fun s => R s a i j)
      (((η_R • gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)) * R t a) i j) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t) :
    let vQ := fun i => tangProj (Q t i) (siteGradInfoNCE edges γ₁ γ₂ γ_d β (Q t) (R t) (K t) i)
    let Ω := fun a => gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)
    let Fdot :=
      (∑ i : Fin N, vnormSq (vQ i)) +
      (∑ a : Fin M_op, η_R * frobSq (Ω a)) +
      (∑ e : Fin E, clrMobility η_K (K t e) * (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2)
    HasDerivAt (fun s => freeCapitalInfoNCE edges r γ₁ γ₂ γ_d β (Q s) (R s) (K s)) Fdot t ∧
    0 ≤ Fdot := by
  intro vQ Ω Fdot
  have hAlign : HasDerivAt (fun s => ∑ e : Fin E, K s e * edgeAlign edges (Q s) (R s) e)
      (∑ e : Fin E,
        (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
         K t e * ∑ d : Fin D, ∑ l : Fin D,
           (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
            Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l))) t := by
    refine HasDerivAt.fun_sum fun e _ => ?_
    have hc : HasDerivAt (fun s => edgeAlign edges (Q s) (R s) e)
        (∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) t := by
      have hterm : ∀ d l : Fin D,
          HasDerivAt (fun s => Q s (edges e).dst d * R s (edges e).op d l * Q s (edges e).src l)
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) t := by
        intro d l
        have h12 := (hQ (edges e).dst d).mul (hR (edges e).op d l)
        have h123 := h12.mul (hQ (edges e).src l)
        convert h123 using 1
        simp only [Pi.mul_apply, vQ, Ω]
        ring
      have hsum_dl := HasDerivAt.fun_sum (u := Finset.univ) fun d _ =>
        HasDerivAt.fun_sum (u := Finset.univ) fun l _ => hterm d l
      convert hsum_dl using 1
      ext s
      simp only [edgeAlign, vdot, Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
    exact (hK e).mul hc

  have hMaint : HasDerivAt (fun s => ∑ e : Fin E, clrCost r (K s e))
      (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t :=
    HasDerivAt.fun_sum fun e _ => by
      simpa [Function.comp_def] using (clrCost_hasDerivAt r (K t e) (hKpos e)).comp t (hK e)

  have hDip : HasDerivAt (fun s => (γ₁ / 2) * ∑ d : Fin D, (∑ i : Fin N, Q s i d) ^ 2)
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) t := by
    have hsum_d : ∀ d : Fin D,
        HasDerivAt (fun s => ∑ i : Fin N, Q s i d) (∑ i : Fin N, vQ i d) t :=
      fun d => HasDerivAt.fun_sum fun i _ => hQ i d
    have hsq : ∀ d : Fin D,
        HasDerivAt (fun s => (∑ i : Fin N, Q s i d) ^ 2)
          (2 * (∑ j : Fin N, Q t j d) * (∑ i : Fin N, vQ i d)) t := by
      intro d
      convert (hsum_d d).pow 2 using 1
      ring
    have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun d _ => hsq d).const_mul (γ₁ / 2)
    convert htot using 1
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    simp only [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

  have hNem : HasDerivAt (fun s => (γ₂ / 4) * ∑ i : Fin N, ∑ j : Fin N, (vdot (Q s i) (Q s j)) ^ 2)
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) t := by
    have hdot : ∀ i j : Fin N,
        HasDerivAt (fun s => vdot (Q s i) (Q s j))
          (∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t :=
      fun i j => HasDerivAt.fun_sum fun d _ => (hQ i d).mul (hQ j d)
    have hsq : ∀ i j : Fin N,
        HasDerivAt (fun s => (vdot (Q s i) (Q s j)) ^ 2)
          (2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t := by
      intro i j
      convert (hdot i j).pow 2 using 1
      ring
    have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
      HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hsq i j).const_mul (γ₂ / 4)
    convert htot using 1
    symm
    have hsym :
        ∑ i : Fin N, ∑ j : Fin N,
          vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
        2 * ∑ i : Fin N, ∑ d : Fin D, (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by
      have hsplit :
          ∑ i : Fin N, ∑ j : Fin N,
            vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
          (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * vQ i d * Q t j d) +
          (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * Q t i d * vQ j d) := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun d _ => by ring
      have hcomm_dot : ∀ i j : Fin N, vdot (Q t i) (Q t j) = vdot (Q t j) (Q t i) := by
        intro i j; simp only [vdot]; refine Finset.sum_congr rfl fun d _ => mul_comm _ _
      have h2nd :
          ∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * Q t i d * vQ j d =
          ∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * vQ i d * Q t j d := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun d _ => by rw [hcomm_dot j i]; ring
      rw [hsplit, h2nd, ← two_mul]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => by ring
    calc (γ₂ / 4) * ∑ i : Fin N, ∑ j : Fin N,
            2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)
        = (γ₂ / 2) * ∑ i : Fin N, ∑ j : Fin N,
            vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) := by
            have h2 : ∑ i : Fin N, ∑ j : Fin N,
                2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
              2 * ∑ i : Fin N, ∑ j : Fin N,
                vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) := by
              simp only [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ =>
                Finset.sum_congr rfl fun j _ => by ring
            rw [h2]; ring
      _ = (γ₂ / 2) * (2 * ∑ i : Fin N, ∑ d : Fin D,
            (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) := by rw [hsym]
      _ = ∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by
            have hcancel : (γ₂ / 2) * (2 * ∑ i : Fin N, ∑ d : Fin D,
                (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) =
              γ₂ * ∑ i : Fin N, ∑ d : Fin D,
                (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by ring
            rw [hcancel]
            simp only [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun d _ =>
              Finset.sum_congr rfl fun j _ => by ring

  have hInfo := infoncePotential_hasDerivAt γ_d β hβ Q vQ t hQ

  have hEdgeDiff : HasDerivAt
      (fun s => ∑ e : Fin E, (K s e * edgeAlign edges (Q s) (R s) e - clrCost r (K s e)))
      ((∑ e : Fin E,
        (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
         K t e * ∑ d : Fin D, ∑ l : Fin D,
           (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
            Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l))) -
       (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e))) t := by
    have hsub := hAlign.sub hMaint
    convert hsub using 1
    ext s
    simp only [Pi.sub_apply, Finset.sum_sub_distrib]

  have hF := ((hEdgeDiff.sub hDip).sub hNem).sub hInfo

  have hSite_part :
      (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
         (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) -
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D,
        γ_d * (∑ j : Fin N, (infonceWeight β (Q t) i j + infonceWeight β (Q t) j i) * Q t j d) * vQ i d) =
      ∑ i : Fin N, vnormSq (vQ i) := by
    have hdst :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l =
        ∑ i : Fin N, ∑ d : Fin D,
          (∑ e : Fin E, if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D, vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l =
          ∑ i : Fin N, ∑ d : Fin D,
            (if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d := by
        intro e
        have hite :
            ∑ i : Fin N, ∑ d : Fin D,
              (if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d =
            ∑ d : Fin D, K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d * vQ (edges e).dst d := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun d _ => ?_
          simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite]
        simp only [Matrix.mulVec, dotProduct, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => by rw [Finset.sum_mul]
    have hsrc :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l =
        ∑ i : Fin N, ∑ d : Fin D,
          (∑ e : Fin E, if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) d else 0) * vQ i d := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D, Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l =
          ∑ i : Fin N, ∑ l : Fin D,
            (if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l else 0) * vQ i l := by
        intro e
        have hite :
            ∑ i : Fin N, ∑ l : Fin D,
              (if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l else 0) * vQ i l =
            ∑ l : Fin D, K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l * vQ (edges e).src l := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => ?_
          simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite, Finset.sum_comm]
        simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun d _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => by rw [Finset.sum_mul]
    have hsplit :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) =
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) := by
      simp only [Finset.sum_add_distrib, mul_add]
    rw [hsplit, hdst, hsrc]
    calc _ = ∑ i : Fin N, vdot (siteGradInfoNCE edges γ₁ γ₂ γ_d β (Q t) (R t) (K t) i) (vQ i) := by
            simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [vdot, siteGradInfoNCE]
            refine Finset.sum_congr rfl fun d _ => by ring
      _ = ∑ i : Fin N, vnormSq (vQ i) :=
            Finset.sum_congr rfl fun i _ =>
              dot_eq_normSq_tangProj (Q t i) (siteGradInfoNCE edges γ₁ γ₂ γ_d β (Q t) (R t) (K t) i) (hunit i)

  have hGauge_part :
      ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
        Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
      ∑ a : Fin M_op, η_R * frobSq (Ω a) := by
    have hgroup :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
        ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
          (((η_R • Ω a) * R t a) d l) * opCrossCov edges (Q t) (K t) a d l := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D,
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
          ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
            (((η_R • Ω a) * R t a) d l) *
              (if (edges e).op = a then K t e * Q t (edges e).dst d * Q t (edges e).src l else 0) := by
        intro e
        have hite :
            ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
              (((η_R • Ω a) * R t a) d l) *
                (if (edges e).op = a then K t e * Q t (edges e).dst d * Q t (edges e).src l else 0) =
            ∑ d : Fin D, ∑ l : Fin D,
              (((η_R • Ω (edges e).op) * R t (edges e).op) d l) *
                (K t e * Q t (edges e).dst d * Q t (edges e).src l) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun d _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => ?_
          simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite]
        simp only [Finset.mul_sum]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [opCrossCov, Matrix.of_apply, Finset.mul_sum]
    rw [hgroup]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hgt := gauge_trace_ascent (fun s => R s a) (opCrossCov edges (Q t) (K t) a) η_R t (hR a)
    have hdir : HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s a i j * opCrossCov edges (Q t) (K t) a i j)
        (∑ i : Fin D, ∑ j : Fin D, (((η_R • Ω a) * R t a) i j) * opCrossCov edges (Q t) (K t) a i j) t :=
      HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (hR a i j).mul_const _
    exact hdir.unique hgt

  have hCLR_part :
      (∑ e : Fin E, clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e) -
      (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) =
      ∑ e : Fin E, clrMobility η_K (K t e) * (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (edgeAlign edges (Q t) (R t) e) (K t e) (hKpos e) hr.ne']
    ring

  have htotal_eq :
      ((∑ e : Fin E,
        (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
         K t e * ∑ d : Fin D, ∑ l : Fin D,
           (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
            Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l))) -
       (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e))) -
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D,
        γ_d * (∑ j : Fin N, (infonceWeight β (Q t) i j + infonceWeight β (Q t) j i) * Q t j d) * vQ i d) =
      Fdot := by
    have hsplit3 :
        ∑ e : Fin E,
          (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
           K t e * ∑ d : Fin D, ∑ l : Fin D,
             (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
              Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
              Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) =
        (∑ e : Fin E, clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l) := by
      simp only [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hinner :
          ∑ d : Fin D, ∑ l : Fin D,
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) =
          (∑ d : Fin D, ∑ l : Fin D,
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) +
          (∑ d : Fin D, ∑ l : Fin D,
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l) := by
        simp only [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      rw [hinner]; ring
    rw [hsplit3]
    linarith [hSite_part, hGauge_part, hCLR_part]

  rw [htotal_eq] at hF
  refine ⟨hF, ?_⟩
  apply add_nonneg
  · apply add_nonneg
    · exact Finset.sum_nonneg fun i _ => vnormSq_nonneg (vQ i)
    · exact Finset.sum_nonneg fun a _ => mul_nonneg hηR (frobSq_nonneg (Ω a))
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (clrMobility_nonneg η_K (K t e) hηK (hKpos e)) (sq_nonneg _)

/-- **ONLINE BETRAYAL CAUTERIZATION BELOW FOUNDATION'S `4/r` DEATH LINE.**
Direct corollary of `Foundation.Rung0.SettledLattice.clrDrift_neg_of_le_four_div`: if a previously
healthy bond at ANY positive strength `K_e > 0` is betrayed so its alignment drops to `c_e ≤ 4/r`,
its instantaneous CLR velocity immediately turns strictly negative (`K̇_e < 0`). -/
theorem betrayal_cauterization_neg_drift {η r c k : ℝ}
    (hη : 0 < η) (hr : 0 < r) (hc : c ≤ 4 / r) (hk : 0 < k) :
    clrDrift η r c k < 0 :=
  clrDrift_neg_of_le_four_div hη hr hc hk

/-- **UNIQUE POSITIVE RESTING BOND ABOVE `4/r`.**
Direct corollary of `Foundation.Rung0.SettledLattice.clr_resting_existsUnique_iff`. -/
theorem truth_resting_above_death_line {η r c : ℝ} (hη : 0 < η) (hr : 0 < r) :
    (∃! k, 0 < k ∧ clrDrift η r c k = 0) ↔ 4 / r < c :=
  clr_resting_existsUnique_iff hη hr

end Platonic.FaithfulCrystal
