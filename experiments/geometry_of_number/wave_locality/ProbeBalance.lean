/-
Local and shared internal springs for a paired probe. Conditional analytic
facts at one instant. No assumptions about integration or forecasting skill.
-/
import Foundation.Rung0_Substrate.CLR

namespace ProbeBalance
noncomputable section

def base (k b d : ℝ) := k * (Real.sqrt (1+b*d^2) - 1) / b

def pull (k b d z : ℝ) := Real.exp (-z) * (k*d / Real.sqrt (1+b*d^2))

def energy (k b c d z : ℝ) := Real.exp (-z) * base k b d + c*z^2/2

theorem spring (k b t w : ℝ) (d : ℝ → ℝ) (hb : 0 < b)
    (hd : HasDerivAt d w t) :
    HasDerivAt (fun s => base k b (d s))
      ((k*d t / Real.sqrt (1+b*(d t)^2))*w) t := by
  have hpos : 0 < 1+b*(d t)^2 := by positivity
  have h := (((hd.pow 2).const_mul b).const_add 1).sqrt hpos.ne'
  apply (((h.sub_const 1).const_mul k).div_const b).congr_deriv
  simp only [Pi.pow_apply]
  field_simp
  ring

/-- Differential port for a single edge, also used for a common internal variable. -/
theorem port (k b c t w q : ℝ) (d z : ℝ → ℝ) (hb : 0 < b)
    (hd : HasDerivAt d w t) (hz : HasDerivAt z q t) :
    HasDerivAt (fun s => energy k b c (d s) (z s))
      (pull k b (d t) (z t)*w +
       (c*z t - Real.exp (-(z t)) * base k b (d t))*q) t := by
  have he := (hz.neg.exp).mul (spring k b t w d hb hd)
  exact (he.add (((hz.pow 2).const_mul c).div_const 2)).congr_deriv
    (by simp only [pull, Pi.neg_apply]; ring)

theorem local_loss (c τ z drive q : ℝ) (h : c*τ*q = drive - c*z) :
    (c*z-drive)*q = -c*τ*q^2 := by
  linear_combination q * h

/-- The update for one common z uses the mean drive across n edges. -/
theorem shared_loss {n : ℕ} (c τ z q : ℝ) (drive : Fin n → ℝ)
    (h : (n:ℝ)*c*τ*q = (∑ i, drive i) - (n:ℝ)*c*z) :
    (∑ i, (c*z-drive i)*q) = -(n:ℝ)*c*τ*q^2 := by
  rw [← Finset.sum_mul, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  linear_combination q * h

/-- Mechanical power from the springs cancels between kinetic and stored energy. -/
theorem join_balance (kin pot : ℝ → ℝ) (t split drag work loss : ℝ)
    (hk : HasDerivAt kin (work-drag-split) t)
    (hp : HasDerivAt pot (split-loss) t) :
    HasDerivAt (fun t => kin t + pot t) (work-drag-loss) t :=
  (hk.add hp).congr_deriv (by ring)

/-- Opposite probe signs do not remove residual strain in nonlinear springs. -/
theorem odd_cubic (x a : ℝ) (ha : a ≠ 0) :
    ((x+a)^3 - (x-a)^3)/(2*a) = 3*x^2 + a^2 := by
  field_simp
  ring

end
end ProbeBalance

#print axioms ProbeBalance.spring
#print axioms ProbeBalance.port
#print axioms ProbeBalance.local_loss
#print axioms ProbeBalance.shared_loss
#print axioms ProbeBalance.join_balance
#print axioms ProbeBalance.odd_cubic
