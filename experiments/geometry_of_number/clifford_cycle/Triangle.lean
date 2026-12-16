import Foundation.Rung0_Substrate.SpineTriad
import Foundation.Rung0_Substrate.SpectralLoheNystromDuality
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

/-! An arithmetic triple read in one shared complex frame. The first operand
occupies the link slot. This is a state-dependent substitution at the level
of the score. No fixed-link force law is imported for the shared state. -/

namespace GeometryOfNumber

open Foundation.Rung0.CliffordMotherPrimitive
open Foundation.Rung0.SpineTriad
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

noncomputable section

def productBond (a b c : ℂ) : ℝ :=
  cliffordBond traceCl02 (complexToCl02 a) (complexToCl02 c) (complexToCl02 b)

theorem productBond_eq_triad (a b c : ℂ) :
    productBond a b c = (triTerm 1 c a b).re := by
  unfold productBond cliffordBond triTerm
  rw [reverse_complexToCl02, ← map_mul, ← map_mul, traceCl02_complexToCl02, one_mul]
  rfl

theorem productBond_eq_real (a b c : ℂ) :
    productBond a b c = (star c * a * b).re := by
  rw [productBond_eq_triad]
  unfold triTerm
  rw [one_mul]
  rfl

/-- This works off equilibrium. Rephase by an exact unit assignment on any
product triple, with no restriction on the current three complex states. -/
theorem productBond_rephase (a b c x y z : ℂ) (hm : x * y = z) (hu : star z * z = 1) :
    productBond (x * a) (y * b) (z * c) = productBond a b c := by
  rw [productBond_eq_real, productBond_eq_real, star_mul]
  have h : star z * x * y = 1 := by rw [mul_assoc, hm, hu]
  congr 1
  calc
    _ = (star z * x * y) * (star c * a * b) := by ring
    _ = _ := by rw [h, one_mul]

/-- Using the same coupling, coordination, rate and maintenance function,
the local free contribution and alignment-driven coupling drift agree. -/
theorem productBond_drift_rephase (a b c x y z : ℂ) (hm : x * y = z)
    (hu : star z * z = 1) (η r K : ℝ) (U : ℝ → ℝ) :
    let old := productBond a b c
    let alt := productBond (x * a) (y * b) (z * c)
    K * alt - U K = K * old - U K ∧
    alignedCliffordCLR_U1 η r alt K = alignedCliffordCLR_U1 η r old K := by
  simp only [productBond_rephase a b c x y z hm hu, and_self]

/-- Powers of two in the three-element subgroup of units modulo seven. -/
def residue (i : Fin 3) : ℕ := 2 ^ i.val

theorem residue_cycle :
    Function.Injective residue ∧
    ∀ i j : Fin 3, residue i * residue j % 7 = residue (i + j) := by
  change (∀ i j, residue i = residue j → i = j) ∧ _
  decide

def phase (u : ℂ) (i : Fin 3) := u ^ i.val

theorem phase_product {u : ℂ} (hc : u ^ 3 = 1) (i j : Fin 3) :
    phase u i * phase u j = phase u (i + j) := by
  unfold phase
  rw [← pow_add]
  have h : i.val + j.val = (i + j).val ∨ i.val + j.val = (i + j).val + 3 := by
    rw [Fin.val_add]
    omega
  rcases h with h|h
  · rw [h]
  · rw [h, pow_add, hc, mul_one]

theorem phase_unit {u : ℂ} (hu : star u * u = 1) (i : Fin 3) :
    star (phase u i) * phase u i = 1 := by
  unfold phase
  rw [star_pow, ← mul_pow, hu, one_pow]

theorem cycle_bond_perfect {u : ℂ} (hc : u ^ 3 = 1) (hu : star u * u = 1)
    (i j : Fin 3) :
    productBond (phase u i) (phase u j) (phase u (i + j)) = 1 := by
  rw [productBond_eq_real, mul_assoc, phase_product hc, phase_unit hu, Complex.one_re]

def turn : ℂ := ⟨-1/2, Real.sqrt 3 / 2⟩

theorem turn_conditions : turn ^ 3 = 1 ∧ star turn * turn = 1 ∧ turn ≠ 1 := by
  have hr := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 3)
  have h3 := congrArg (fun x : ℝ => x * Real.sqrt 3) hr
  refine ⟨?_, ?_, ?_⟩
  · apply Complex.ext <;> norm_num [turn, pow_succ, Complex.mul_re, Complex.mul_im] <;>
      nlinarith
  · apply Complex.ext <;> norm_num [turn, Complex.star_def, Complex.mul_re, Complex.mul_im] <;>
      nlinarith
  · intro he
    have h := congrArg Complex.re he
    norm_num [turn] at h

def phaseGram (u : ℂ) : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun i j => (star (phase u i) * phase u j).re

theorem phaseGram_collapsed : phaseGram 1 = Matrix.of (fun _ _ => (1 : ℝ)) := by
  ext i j
  simp [phaseGram, phase]

theorem phaseGram_triangle {u : ℂ} (hc : u ^ 3 = 1) (hu : star u * u = 1)
    (hne : u ≠ 1) :
    phaseGram u = Matrix.of (fun i j => if i = j then (1 : ℝ) else -1/2) := by
  have hs : star u = u^2 := by
    calc
      _ = star u * u ^ 3 := by rw [hc, mul_one]
      _ = _ := by rw [show u ^ 3 = u * u ^ 2 by ring, ← mul_assoc, hu, one_mul]
  have hz : u^2 + u + 1 = 0 := by
    apply (mul_eq_zero.mp (show (u^2+u+1)*(u-1) = 0 by
      linear_combination hc)).resolve_right
    exact sub_ne_zero.mpr hne
  have hr : u.re = -1/2 := by
    have h := congrArg Complex.re hz
    rw [← hs, Complex.add_re, Complex.add_re, Complex.star_def, Complex.conj_re,
      Complex.one_re, Complex.zero_re] at h
    linarith
  have hd : (u^2).re = -1/2 := by rw [← hs, Complex.star_def, Complex.conj_re, hr]
  ext i j
  simp only [phaseGram, Matrix.of_apply]
  by_cases e : i = j
  · rw [if_pos e, e, phase_unit hu, Complex.one_re]
  have h4 : (u^2)^2 = u := by
    calc
      _ = u^3*u := by ring
      _ = _ := by rw [hc, one_mul]
  have him : u.im * u.im = 3/4 := by
    have h := hd
    rw [pow_two, Complex.mul_re, hr] at h
    linarith
  have him' : (u^2).im * (u^2).im = 3/4 := by
    rw [← hs, Complex.star_def, Complex.conj_im, neg_mul_neg, him]
  rw [if_neg e]
  fin_cases i <;> fin_cases j <;> first | exact (e rfl).elim |
    norm_num [phase, star_pow, hs, h4, hd, hr, him, him']

theorem effective_dimensions :
    participationRatio (phaseGram 1) = 1 ∧ participationRatio (phaseGram turn) = 2 := by
  rw [phaseGram_collapsed, phaseGram_triangle turn_conditions.1 turn_conditions.2.1
    turn_conditions.2.2]
  norm_num [participationRatio, Matrix.trace, Foundation.Rung0.ZeroNNFrontier.frobSq,
    Fin.sum_univ_succ, show (0 : Fin 3) ≠ 2 by decide,
    show (1 : Fin 3) ≠ 2 by decide, show (2 : Fin 3) ≠ 1 by decide]

/-- The whole landscape agrees under the nontrivial rotation pattern,
including on arbitrary unsolved configurations. -/
theorem triangle_rephase (s : Fin 3 → ℂ) (i j : Fin 3) (η r K : ℝ) (U : ℝ → ℝ) :
    let y := fun a => phase turn a * s a
    let old := productBond (s i) (s j) (s (i + j))
    let alt := productBond (y i) (y j) (y (i + j))
    K * alt - U K = K * old - U K ∧
    alignedCliffordCLR_U1 η r alt K = alignedCliffordCLR_U1 η r old K := by
  exact productBond_drift_rephase _ _ _ _ _ _ (phase_product turn_conditions.1 i j)
    (phase_unit turn_conditions.2.1 (i+j)) η r K U

end
end GeometryOfNumber
