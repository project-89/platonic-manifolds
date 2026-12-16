import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Data.Nat.Factorization.Defs
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
/-! A prescribed phase perturbation, its exact readout and its limits.
The coefficient is supplied to the path. No settling law is assumed. -/
namespace GeometryOfNumber

open Complex
open scoped ComplexConjugate

/-- Probe parameter s is real. At s = 0 the path starts at z for every m. -/
noncomputable def probePhase (z : ℂ) (m s : ℝ) : ℂ :=
  z * Complex.exp (I * (m : ℂ) * (s : ℂ))

theorem probePhase_tangent (z : ℂ) (m : ℝ) :
    HasDerivAt (probePhase z m) (I * (m : ℂ) * z) 0 := by
  have h := (((hasDerivAt_id' (0 : ℝ)).ofReal_comp.const_mul (I * (m : ℂ))).cexp.const_mul z)
  unfold probePhase
  simpa [mul_comm z] using h

/-- A phase-sensitive readout returns the prescribed angular speed. -/
theorem probePhase_recover {z : ℂ} (hz : ‖z‖ = 1) (m : ℝ) :
    -I * conj z * deriv (probePhase z m) 0 = (m : ℂ) := by
  have hu : conj z * z = 1 := by
    rw [← normSq_eq_conj_mul_self, normSq_eq_norm_sq, hz, one_pow, ofReal_one]
  rw [(probePhase_tangent z m).deriv]
  calc
    _ = -(I * I) * (conj z * z) * m := by ring
    _ = (m : ℂ) := by rw [I_mul_I, hu, neg_neg, one_mul, one_mul]

/-- A coordinated probe leaves the entire complex product check fixed, even
away from exact agreement. The real score is its real part. -/
theorem probePhase_triad (a b c : ℂ) (x y s : ℝ) :
    conj (probePhase c (x + y) s) * probePhase a x s * probePhase b y s =
    conj c * a * b := by
  have h : conj (Complex.exp (I * ((x + y : ℝ) : ℂ) * s)) *
      Complex.exp (I * (x : ℂ) * s) * Complex.exp (I * (y : ℂ) * s) = 1 := by
    rw [← exp_conj, ← Complex.exp_add, ← Complex.exp_add]
    simp only [map_mul, map_add, conj_I, conj_ofReal, ofReal_add]
    convert Complex.exp_zero using 2
    ring
  unfold probePhase
  rw [map_mul]
  linear_combination (conj c * a * b) * h

/-- For positive naturals the supplied factorization column is additive
on products. Its coordinated probe is therefore invisible to every triad. -/
theorem probePhase_factorization (a b c : ℂ) {u v : ℕ} (hu : u ≠ 0) (hv : v ≠ 0)
    (p : ℕ) (s : ℝ) :
    conj (probePhase c ((u * v).factorization p : ℝ) s) *
      probePhase a (u.factorization p : ℝ) s * probePhase b (v.factorization p : ℝ) s =
    conj c * a * b := by
  rw [Nat.factorization_mul hu hv, Finsupp.add_apply, Nat.cast_add, probePhase_triad]

/-- A differentiable path of steps closing after a fixed positive number
of repetitions has zero tangent. This also covers composite periods. -/
theorem closed_step_tangent_zero {u : ℝ → ℂ} {du : ℂ} {s : ℝ} {n : ℕ}
    (hn : n ≠ 0) (hclose : ∀ t, u t ^ n = 1) (h : HasDerivAt u du s) :
    du = 0 := by
  have hne : u s ≠ 0 := by
    intro heq
    simpa [heq, zero_pow hn] using hclose s
  have hc : (fun t => u t ^ n) = fun _ => (1 : ℂ) := funext hclose
  have hp := h.fun_pow n
  rw [hc] at hp
  have hz := hp.unique (hasDerivAt_const s (1 : ℂ))
  exact (mul_eq_zero.mp hz).resolve_left
    (mul_ne_zero (Nat.cast_ne_zero.mpr hn) (pow_ne_zero _ hne))

end GeometryOfNumber
