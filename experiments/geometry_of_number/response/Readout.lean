import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

/-! A local response in a normalized directed reader.
This is a measurement on a snapshot. No learning law is assumed. -/
namespace GeometryOfNumber

open Matrix

/-- One component of a normalized linear readout, with numerator a and
total mass m. The probe changes these by b and n per unit amplitude. -/
theorem normalized_probe_deriv (a b m n : ℝ) (hm : 0 < m) :
    HasDerivAt (fun t : ℝ => (a + t * b) / (m + t * n))
      ((b - (a / m) * n) / m) 0 := by
  have h := hasDerivAt_id' (0 : ℝ)
  have hq := ((h.mul_const b).const_add a).div ((h.mul_const n).const_add m)
    (by simpa using hm.ne')
  convert hq using 1
  simp only [one_mul, zero_mul, add_zero]
  field_simp

/-- Two complementary weights on each pair. Swapping p with 1-p reverses
the preferred direction without changing the pair total. -/
noncomputable def directedTriangle (p : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, p, 1-p; 1-p, 0, p; p, 1-p, 0]

/-- The observer shifts mass between the last two sites, keeping total mass one. -/
noncomputable def siteInput (s : ℝ) : Fin 3 → ℝ := ![1/3, 1/3+s, 1/3-s]

noncomputable def siteRead (p s : ℝ) : Fin 3 → ℝ :=
  let z := siteInput s ᵥ* directedTriangle p
  fun j => z j / (∑ i, z i)

theorem siteRead_uniform (p : ℝ) : siteRead p 0 = siteInput 0 := by
  ext i
  fin_cases i <;> norm_num [siteRead, siteInput, directedTriangle, vecMul, dotProduct,
    Fin.sum_univ_succ] <;> ring_nf

theorem first_site_read (p s : ℝ) : siteRead p s 0 = 1/3 + s * (1-2*p) := by
  norm_num [siteRead, siteInput, directedTriangle, vecMul, dotProduct, Fin.sum_univ_succ]
  ring_nf

/-- Exact equality of the full unperturbed output, opposite slopes at site zero. -/
theorem same_read_opposite_response :
    siteRead (3/4) 0 = siteRead (1/4) 0 ∧
    HasDerivAt (fun s => siteRead (3/4) s 0) (-1/2) 0 ∧
    HasDerivAt (fun s => siteRead (1/4) s 0) (1/2) 0 := by
  constructor
  · rw [siteRead_uniform, siteRead_uniform]
  simp only [first_site_read]
  have h := hasDerivAt_id' (0 : ℝ)
  constructor
  · convert (h.mul_const (1-2*(3/4))).const_add (1/3) using 1
    norm_num
  · convert (h.mul_const (1-2*(1/4))).const_add (1/3) using 1
    norm_num

end GeometryOfNumber
