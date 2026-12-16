import Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow

/-!
# Mixed instantaneous phase velocity of two equal pulses

The weights are one at the instant of observation. Their later evolution
does not enter this calculation.
-/

open Foundation.GeometryOfNumber Matrix

namespace Platonic.Interaction
noncomputable section

variable {n m : ℕ} {a b j : Fin n}

def pulse (a : Fin n) (u : ℝ) (i : Fin n) : ℝ := if a = i then u else 0

def mixed (T : Rows n m) (a b j : Fin n) (u : ℝ) : ℝ :=
  let v := fun x => -productGrad T x (fun _ => 1) j
  v (pulse a u + pulse b u) - v (pulse a u) - v (pulse b u)

def excess (s t : ℝ) := Real.sin (s + t) - Real.sin s - Real.sin t

/-- With the observed site in an operand slot, the remaining two slots
have opposite signs. The sine terms cancel even if those slots coincide. -/
theorem opposite (hab : a ≠ b) (y z : Fin n) (u : ℝ) :
    excess (pulse a u y - pulse a u z) (pulse b u y - pulse b u z) = 0 := by
  by_cases hay : a = y <;> by_cases haz : a = z
  · subst y z
    simp [excess]
  · subst y
    by_cases hbz : b = z
    · subst z
      simp [pulse, hab, hab.symm, excess]
    · simp [pulse, hab.symm, hbz, excess]
  · subst z
    by_cases hby : b = y
    · subst y
      simp [pulse, hab, hab.symm, excess]
    · simp [pulse, hab.symm, hby, excess]
  · simp [pulse, hay, haz, excess]

/-- With the observed site in the result slot, both input orders count. -/
theorem together (hab : a ≠ b) (x y : Fin n) (u : ℝ) :
    excess (pulse a u x + pulse a u y) (pulse b u x + pulse b u y) =
    pulse a 1 x * pulse b 1 y * excess u u +
    pulse b 1 x * pulse a 1 y * excess u u := by
  by_cases hax : a = x
  · subst x
    by_cases hby : b = y
    · subst y
      simp [pulse, hab, hab.symm]
    · simp [pulse, hab.symm, hby, excess]
  · by_cases hay : a = y
    · subst y
      by_cases hbx : b = x
      · subst x
        simp [pulse, hab, hab.symm]
      · simp [pulse, hab.symm, hbx, excess]
    · simp [pulse, hax, hay, excess]

def angle (i : Fin n) (u : ℝ) (x y z : Fin n) :=
  pulse i u x + pulse i u y - pulse i u z

theorem row (hab : a ≠ b) (haj : a ≠ j) (hbj : b ≠ j) (x y z : Fin n) (u : ℝ) :
    -angle j 1 x y z * excess (angle a u x y z) (angle b u x y z) =
    pulse a 1 x * pulse b 1 y * pulse j (excess u u) z +
    pulse b 1 x * pulse a 1 y * pulse j (excess u u) z := by
  have ha (v : ℝ) : pulse a v j = 0 := if_neg haj
  have hb (v : ℝ) : pulse b v j = 0 := if_neg hbj
  by_cases hjx : j = x
  · rw [← hjx]
    simp only [angle, ha, hb, zero_add, opposite hab, mul_zero, zero_mul]
  by_cases hjy : j = y
  · rw [← hjy]
    simp only [angle, ha, hb, add_zero, opposite hab, mul_zero, zero_mul]
  have hx : pulse j 1 x = 0 := if_neg hjx
  have hy : pulse j 1 y = 0 := if_neg hjy
  by_cases hjz : j = z
  · rw [← hjz]
    simp only [angle, ha, hb, hx, hy, sub_zero, together hab]
    simp [pulse]
  · have hz (v : ℝ) : pulse j v z = 0 := if_neg hjz
    simp [angle, hx, hy, hz]

theorem rows (T : Rows n m) (hab : a ≠ b) (haj : a ≠ j) (hbj : b ≠ j) (u : ℝ) :
    mixed T a b j u =
    ∑ e, (pulse a 1 (T e).2.1 * pulse b 1 (T e).2.2 * pulse j (excess u u) (T e).1 +
          pulse b 1 (T e).2.1 * pulse a 1 (T e).2.2 * pulse j (excess u u) (T e).1) := by
  have expand (x : Fin n → ℝ) : productGrad T x (fun _ => 1) j =
      ∑ e, angle j 1 (T e).2.1 (T e).2.2 (T e).1 *
        (1 * Real.sin ((incidence T *ᵥ x) e)) := rfl
  simp only [mixed, expand, mulVec_add, Pi.add_apply]
  simp only [incidence_apply, one_mul,
    ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [← row hab haj hbj]
  simp only [excess, angle, mul_sub, neg_mul]

theorem selectPair (a b : Fin n) (f : Fin n → Fin n → ℝ) :
    (∑ x, ∑ y, pulse a 1 x * pulse b 1 y * f x y) = f a b := by
  simp_rw [mul_comm (pulse a 1 _) (pulse b 1 _), mul_assoc]
  simp [pulse, ite_mul]

theorem exactInteraction (T : Rows n m) (op : Fin n → Fin n → Fin n)
    (full : Function.Bijective (fun e => (T e).2))
    (answers : ∀ e, (T e).1 = op (T e).2.1 (T e).2.2)
    (comm : op a b = op b a) (hab : a ≠ b) (haj : a ≠ j) (hbj : b ≠ j) (u : ℝ) :
    mixed T a b j u = if j = op a b then 2 * (Real.sin (2 * u) - 2 * Real.sin u) else 0 := by
  rw [rows T hab haj hbj]
  simp only [answers]
  let p := Equiv.ofBijective _ full
  refine (p.sum_comp (fun q => pulse a 1 q.1 * pulse b 1 q.2 * pulse j (excess u u) (op q.1 q.2) +
    pulse b 1 q.1 * pulse a 1 q.2 * pulse j (excess u u) (op q.1 q.2))).trans ?_
  simp only [Fintype.sum_prod_type, Finset.sum_add_distrib]
  rw [selectPair a b (fun x y => pulse j (excess u u) (op x y)),
      selectPair b a (fun x y => pulse j (excess u u) (op x y)), ← comm]
  unfold pulse
  split <;> simp [excess, two_mul, sub_sub]

#print axioms opposite
#print axioms together
#print axioms row
#print axioms rows
#print axioms selectPair
#print axioms exactInteraction

end
end Platonic.Interaction
