import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# M3D-11 · A stretch can leave bending stiffness undetermined

PROVEN (Lean 4) for the following local model. Let s measure axial
displacement and b the sideways displacement of the middle atom.
Take an axial energy A and its supplied axial force F. Adding a quadratic
bend term leaves the entire collinear trace unchanged. A sideways probe
distinguishes the coefficients. This arithmetic example assumes the force
formula and makes no claim about a particular electronic calculation.
-/

namespace Molecular3D.Response

noncomputable section

def energy (A : ℝ → ℝ) (k s b : ℝ) := A s + k * b ^ 2 / 2

def force (F : ℝ → ℝ) (k s b : ℝ) := (F s, -k * b)

/-- All axial probes agree in energy and both force components. -/
theorem axial_trace (A F : ℝ → ℝ) (k₁ k₂ s : ℝ) :
    energy A k₁ s 0 = energy A k₂ s 0 ∧ force F k₁ s 0 = force F k₂ s 0 := by
  simp [energy, force]

/-- Centered energy curvature recovers the signed bending coefficient. -/
theorem bend_energy (A : ℝ → ℝ) (k h : ℝ) (hh : h ≠ 0) :
    (energy A k 0 h - 2 * energy A k 0 0 + energy A k 0 (-h)) / h ^ 2 = k := by
  apply (div_eq_iff (pow_ne_zero 2 hh)).mpr
  unfold energy
  ring

/-- The negative centered slope of the transverse force gives the same value. -/
theorem bend_force (F : ℝ → ℝ) (k h : ℝ) (hh : h ≠ 0) :
    -((force F k 0 h).2 - (force F k 0 (-h)).2) / (2 * h) = k := by
  apply (div_eq_iff (mul_ne_zero two_ne_zero hh)).mpr
  simp only [force]
  ring

end

#print axioms axial_trace
#print axioms bend_energy
#print axioms bend_force

end Molecular3D.Response
