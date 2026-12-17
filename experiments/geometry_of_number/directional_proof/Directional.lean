import Orientation

/-!
# Robustness of a directional read after reset

The error budget is a bound on each *normalized output*, with all combinations
of errors allowed. The target channel has already been multiplied by its true
sign. The error in that channel therefore has the same symmetric bound.
-/

namespace Platonic.Directional
open Platonic.Orientation
noncomputable section

variable {ι : Type*} {m r e f : ℝ}

/-- The target is supplied. Require the correct sign beyond the floor. -/
def known (m e f : ℝ) : Prop :=
  ∀ u : ℝ, |u| ≤ e → f < m + u

/-- Only the cues are supplied. Also beat every other eligible site by more
than the floor. The function x lists their clean outputs, excluding the target. -/
def blind (m : ℝ) (x : ι → ℝ) (e f : ℝ) : Prop :=
  ∀ (u : ℝ) (v : ι → ℝ), |u| ≤ e → (∀ i, |v i| ≤ e) →
    f < m + u ∧ ∀ i, |x i + v i| + f < m + u

theorem known_iff (he : 0 ≤ e) : known m e f ↔ f + e < m := by
  constructor
  · intro h
    have hmin := h (-e) (by rw [abs_neg, abs_of_nonneg he])
    linarith
  · intro hm u hu
    linarith [(abs_le.mp hu).1]

/-- The bound is sharp. Push the target down and one maximizer away from
zero. If all competitors vanish, the positive direction attains the maximum. -/
theorem blind_iff (x : ι → ℝ) (he : 0 ≤ e) (hr : ∀ i, |x i| ≤ r)
    (attained : ∃ j, |x j| = r) :
    blind m x e f ↔ r + f + 2 * e < m := by
  obtain ⟨j, hj⟩ := attained
  constructor
  · intro h
    have hex : ∃ d : ℝ, |d| ≤ e ∧ |x j + d| = r + e := by
      rw [← hj]
      rcases le_total 0 (x j) with hpos | hneg
      · exact ⟨e, (abs_of_nonneg he).le, by rw [abs_of_nonneg (add_nonneg hpos he),
          abs_of_nonneg hpos]⟩
      · exact ⟨-e, by rw [abs_neg, abs_of_nonneg he], by
          rw [abs_of_nonpos (by linarith : x j + -e ≤ 0), abs_of_nonpos hneg]
          ring⟩
    obtain ⟨d, hd, hv⟩ := hex
    have hw := (h (-e) (fun _ => d) (by rw [abs_neg, abs_of_nonneg he]) (fun _ => hd)).2 j
    rw [hv] at hw
    linarith
  · intro hm u v hu hv
    have hlo := (abs_le.mp hu).1
    constructor
    · linarith [abs_nonneg (x j)]
    · intro i
      linarith [abs_add_le (x i) (v i), hr i, hv i]

#print axioms known_iff
#print axioms blind_iff

/-- Encode the two possible writes by opposite unit signs. -/
def sign (s : Bool) : ℝ := if s then 1 else -1

/-- Simultaneous sign reversal alone forces this representation on the
four corners. It does not imply that the two histories evolved independently. -/
theorem mirror_expansion (y : Bool → Bool → ℝ)
    (odd : ∀ s t, y (!s) (!t) = - y s t) (s t : Bool) :
    y s t = (y true true + y true false) / 2 * sign s +
      (y true true - y true false) / 2 * sign t := by
  have h₁ : y false false = -y true true := odd true true
  have h₂ : y false true = -y true false := odd true false
  cases s <;> cases t <;> simp [sign, h₁, h₂] <;> ring

/-- Worst signed target across both signs of the competing write. -/
theorem separation (A B p : ℝ) :
    (∀ s t, p < sign s * (A * sign s + B * sign t)) ↔ p < A - |B| := by
  constructor
  · intro h
    have h₁ := h true true
    have h₂ := h true false
    simp [sign] at h₁ h₂
    rw [lt_sub_comm, abs_lt]
    constructor <;> linarith
  · intro h s t
    rw [lt_sub_comm, abs_lt] at h
    cases s <;> cases t <;> simp [sign] <;> linarith

#print axioms mirror_expansion
#print axioms separation

variable {n : ℕ} (op : Fin n → Fin n → Fin n) (K : Weights n)
    (a b c : Fin n) (h : ℝ)

/-- For a commutative operation with (x ⋆ y) ⋆ y = x, each site other than
the product has zero transverse output after a reset and the paired probes.
This holds even if its strengths carry other memories. -/
theorem silent (hc : ∀ i j, op i j = op j i) (undo : ∀ i j, op (op i j) j = i)
    (hab : a ≠ b) (ab : op a b = c) (j : Fin n) (hj : j ≠ c) :
    velocity op K (turn a b h) j = 0 := by
  have hja : op j a ≠ b := fun eq => hj ((undo j a).symm.trans (by rw [eq, hc b a, ab]))
  have hjb : op j b ≠ a := fun eq => hj ((undo j b).symm.trans (by rw [eq, ab]))
  have hL (y : Fin n) : (turn a b h (op j y) * star (turn a b h y)).imK = 0 := by
    by_cases ha : y = a
    · subst y
      simp [Quaternion.imK_mul, turn, hja, hab]
    by_cases hb : y = b
    · subst y
      simp [Quaternion.imK_mul, turn, hjb, hab.symm]
    simp [Quaternion.imK_mul, turn, ha, hb]
  have hR (x : Fin n) : (star (turn a b h x) * turn a b h (op x j)).imK = 0 := by
    rw [hc x j]
    by_cases ha : x = a
    · subst x
      simp [Quaternion.imK_mul, turn, hja, hab]
    by_cases hb : x = b
    · subst x
      simp [Quaternion.imK_mul, turn, hjb, hab.symm]
    simp [Quaternion.imK_mul, turn, ha, hb]
  unfold velocity
  rw [output a b h (fun x y => if op x y = j then K x y else 0)]
  have ba := (hc b a).trans ab
  simp only [ab, ba, if_neg hj.symm, hL, hR, mul_zero, Finset.sum_const_zero, sub_self,
    zero_mul, add_zero]

/-- The experiment excludes the cue sites. An extra eligible site is needed
for the two-channel worst case to be attainable. -/
theorem triangle_blind (hc : ∀ i j, op i j = op j i) (undo : ∀ i j, op (op i j) j = i)
    (hab : a ≠ b) (ab : op a b = c) (hs : Real.sin h ≠ 0) (he : 0 ≤ e)
    (extra : ∃ j, j ≠ a ∧ j ≠ b ∧ j ≠ c) (s : Bool) :
    blind (sign s * (velocity op K (turn a b h) c / Real.sin h ^ 2))
      (fun j : {i // i ≠ a ∧ i ≠ b ∧ i ≠ c} =>
        velocity op K (turn a b h) j.val / Real.sin h ^ 2) e f ↔
      f + 2 * e < sign s * circulation K a b c := by
  obtain ⟨j, hj⟩ := extra
  have ca : op c a = b := by rw [← ab, hc a b, undo]
  have bc : op b c = a := by rw [hc b c, ← ab, undo]
  rw [triangle op K a b c h hc hab ab bc ca, mul_div_cancel_right₀ _ (pow_ne_zero _ hs)]
  let x (k : {i // i ≠ a ∧ i ≠ b ∧ i ≠ c}) :=
    velocity op K (turn a b h) k.val / Real.sin h ^ 2
  have zero (k) : |x k| = 0 := by
    unfold x
    rw [silent op K a b c h hc undo hab ab k.val k.property.2.2, zero_div, abs_zero]
  rw [blind_iff x he (fun k => (zero k).le) ⟨⟨j, hj⟩, zero _⟩, zero_add]

#print axioms silent
#print axioms triangle_blind

end
end Platonic.Directional
