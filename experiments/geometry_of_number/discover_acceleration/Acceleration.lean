import Question

/-!
R-X4, post-run explanation. One equally weighted vote per member of a finite
population, with a binary target and binary question. The velocity calculation
is local to the initial instant on the clamped branch.
-/

namespace Platonic.Acceleration

variable {W : Type}

def vote (goal reply : Bool) : ℤ := if reply = goal then 1 else -1

def score (s : Finset W) (t q : W → Bool) : ℤ := ∑ i ∈ s, vote (t i) (q i)

def Aligned (s : Finset W) (t q : W → Bool) : Prop :=
  (∀ i ∈ s, q i = t i) ∨ (∀ i ∈ s, (!q i) = t i)

def Disputed (s : Finset W) (t : W → Bool) : Prop :=
  ∀ b : Bool, ∃ i ∈ s, t i = b

theorem reverse_score (s : Finset W) (t q : W → Bool) :
    score s t (fun i => !q i) = -score s t q := by
  unfold score
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  change vote (t i) (!q i) = -vote (t i) (q i)
  cases t i <;> cases q i <;> decide

theorem upper (s : Finset W) (t q : W → Bool) : score s t q ≤ s.card := by
  calc
    _ ≤ ∑ _i ∈ s, (1 : ℤ) := by
      apply Finset.sum_le_sum
      intro i _
      unfold vote
      split <;> decide
    _ = _ := by simp

theorem copies (s : Finset W) (t q : W → Bool) (h : ∀ i ∈ s, q i = t i) :
    score s t q = s.card := by
  calc
    _ = ∑ _i ∈ s, (1 : ℤ) := by
      apply Finset.sum_congr rfl
      intro i hi
      simp [vote, h i hi]
    _ = _ := by simp

theorem loss (s : Finset W) (t q : W → Bool) (bad : ¬∀ i ∈ s, q i = t i) :
    score s t q + 2 ≤ s.card := by
  classical
  push Not at bad
  obtain ⟨i, hi, mismatch⟩ := bad
  have bound := upper (s.erase i) t q
  have same : score (s.erase i) t q + vote (t i) (q i) = score s t q :=
    Finset.sum_erase_add s (fun j => vote (t j) (q j)) hi
  rw [show vote (t i) (q i) = -1 by simp [vote, mismatch]] at same
  have cards := Finset.card_erase_add_one hi
  omega

/-- All non-extremal scores lose at least two votes in magnitude. -/
theorem gap (s : Finset W) (t q : W → Bool) (bad : ¬Aligned s t q) :
    |score s t q| + 2 ≤ s.card := by
  have left := loss s t q (fun h => bad (.inl h))
  have right := loss s t (fun i => !q i) (fun h => bad (.inr h))
  rw [reverse_score] at right
  rw [← le_sub_iff_add_le, abs_le]
  omega

theorem full_iff_aligned (s : Finset W) (t q : W → Bool) :
    |score s t q| = s.card ↔ Aligned s t q := by
  constructor
  · intro full
    by_contra bad
    have := gap s t q bad
    omega
  · rintro (same | inverted)
    · rw [copies s t q same]
      simp
    · have h := copies s t (fun i => !q i) inverted
      rw [reverse_score] at h
      rw [← abs_neg, h]
      simp

/-- Under disagreement on the target, a successful binary decoder cannot
be constant. Thus the only possibilities are identity and negation. -/
theorem aligned_iff_forecast (s : Finset W) (t q : W → Bool) (openT : Disputed s t) :
    Aligned s t q ↔ Question.Forecast (fun i => i ∈ s) q t := by
  constructor
  · rintro (same | inverted)
    · exact ⟨id, same⟩
    · exact ⟨Bool.not, inverted⟩
  · rintro ⟨read, correct⟩
    have different : read false ≠ read true := by
      intro eq
      have constant : ∀ b, read b = read true := by rintro (_|_) <;> first | exact eq | rfl
      obtain ⟨i, hi, fi⟩ := openT false
      obtain ⟨j, hj, tj⟩ := openT true
      have bad : false = true := by
        rw [← fi, ← tj, ← correct i hi, ← correct j hj, constant, constant (q j)]
      contradiction
    have branches : ∀ a b : Bool, a ≠ b →
        (a = false ∧ b = true) ∨ (a = true ∧ b = false) := by decide
    rcases branches _ _ different with ⟨a,b⟩ | ⟨a,b⟩
    · left
      intro i hi
      rw [← correct i hi]
      cases q i <;> simp [a,b]
    · right
      intro i hi
      rw [← correct i hi]
      cases q i <;> simp [a,b]

theorem full_iff_forecast (s : Finset W) (t q : W → Bool) (openT : Disputed s t) :
    |score s t q| = s.card ↔ Question.Forecast (fun i => i ∈ s) q t :=
  (full_iff_aligned s t q).trans (aligned_iff_forecast s t q openT)

theorem nonseparator_gap (s : Finset W) (t q : W → Bool) (openT : Disputed s t)
    (bad : ¬Question.Forecast (fun i => i ∈ s) q t) :
    |score s t q| + 2 ≤ s.card :=
  gap s t q (fun aligned => bad ((aligned_iff_forecast s t q openT).mp aligned))

noncomputable section

def drive (a : ℝ) (b : Bool) : ℝ := if b then Real.sin a else -Real.sin a

/-- Each world is incident to one answer oscillator. Its contribution
enters the yes velocity with a plus sign or the no velocity with a minus sign. -/
def port (answer : Bool) (k : ℝ → ℝ) (x : Bool → ℝ → ℝ) (y : ℝ → ℝ)
    (b : Bool) (u : ℝ) : ℝ :=
  if answer = b then k u * Real.sin (y u - x b u) else 0

def velocity (s : Finset W) (q : W → Bool) (k : W → ℝ → ℝ)
    (x : Bool → ℝ → ℝ) (y : W → ℝ → ℝ) (b : Bool) (u : ℝ) : ℝ :=
  ∑ i ∈ s, port (q i) (k i) x (y i) b u

def contrast (s : Finset W) (q : W → Bool) (k : W → ℝ → ℝ)
    (x : Bool → ℝ → ℝ) (y : W → ℝ → ℝ) (u : ℝ) : ℝ :=
  velocity s q k x y true u - velocity s q k x y false u

theorem initially_quiet (s : Finset W) (q : W → Bool) (k : W → ℝ → ℝ)
    (x : Bool → ℝ → ℝ) (y : W → ℝ → ℝ) (hx : ∀ b, x b 0 = 0)
    (hy : ∀ i ∈ s, y i 0 = 0) (b : Bool) : velocity s q k x y b 0 = 0 := by
  apply Finset.sum_eq_zero
  intro i hi
  simp [port, hy i hi, hx]

/-- The bond derivative is multiplied by sin(0), so any differentiable
bond law with unit starting strength has this same initial contribution. -/
theorem single_derivative (target answer : Bool) (a dk : ℝ)
    (k : ℝ → ℝ) (x : Bool → ℝ → ℝ) (y : ℝ → ℝ)
    (hk : k 0 = 1) (hx : ∀ b, x b 0 = 0) (hy : y 0 = 0)
    (hk' : HasDerivAt k dk 0) (hx' : ∀ b, HasDerivAt (x b) 0 0)
    (hy' : HasDerivAt y (drive a target) 0) :
    HasDerivAt (fun u => port answer k x y true u - port answer k x y false u)
      ((vote target answer : ℝ) * Real.sin a) 0 := by
  have d := hk'.mul (hy'.sub (hx' answer)).sin
  cases target <;> cases answer <;>
    first | simpa [port, vote, hk, hx, hy, drive] using! d
          | simpa [port, vote, hk, hx, hy, drive] using! d.neg

theorem acceleration (s : Finset W) (t q : W → Bool) (a : ℝ)
    (dk : W → ℝ) (k : W → ℝ → ℝ) (x : Bool → ℝ → ℝ) (y : W → ℝ → ℝ)
    (hk : ∀ i ∈ s, k i 0 = 1) (hx : ∀ b, x b 0 = 0) (hy : ∀ i ∈ s, y i 0 = 0)
    (hk' : ∀ i ∈ s, HasDerivAt (k i) (dk i) 0) (hx' : ∀ b, HasDerivAt (x b) 0 0)
    (hy' : ∀ i ∈ s, HasDerivAt (y i) (drive a (t i)) 0) :
    HasDerivAt (contrast s q k x y) ((score s t q : ℝ) * Real.sin a) 0 := by
  have d := HasDerivAt.fun_sum (u := s) (fun i hi =>
    single_derivative (t i) (q i) a (dk i) (k i) x (y i)
      (hk i hi) hx (hy i hi) (hk' i hi) hx' (hy' i hi))
  simpa only [contrast, velocity, score, Int.cast_sum, Finset.sum_mul,
    Finset.sum_sub_distrib] using! d

theorem acceleration_iff (s : Finset W) (t q : W → Bool) (openT : Disputed s t)
    (a : ℝ) (nonzero : Real.sin a ≠ 0) (f : ℝ → ℝ)
    (initial : HasDerivAt f ((score s t q : ℝ) * Real.sin a) 0) :
    |deriv f 0| = (s.card : ℝ) * |Real.sin a| ↔
      Question.Forecast (fun i => i ∈ s) q t := by
  rw [initial.deriv, abs_mul, ← full_iff_forecast s t q openT, ← Int.cast_abs]
  constructor
  · intro h
    have e := mul_right_cancel₀ (abs_ne_zero.mpr nonzero) h
    exact_mod_cast e
  · intro h
    rw [h]
    simp

theorem acceleration_gap (s : Finset W) (t q : W → Bool) (openT : Disputed s t)
    (a : ℝ) (f : ℝ → ℝ) (initial : HasDerivAt f ((score s t q : ℝ) * Real.sin a) 0)
    (bad : ¬Question.Forecast (fun i => i ∈ s) q t) :
    |deriv f 0| + 2 * |Real.sin a| ≤ (s.card : ℝ) * |Real.sin a| := by
  rw [initial.deriv, abs_mul, ← Int.cast_abs, ← add_mul]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  exact_mod_cast nonseparator_gap s t q openT bad

end

#print axioms reverse_score
#print axioms upper
#print axioms copies
#print axioms loss
#print axioms gap
#print axioms full_iff_aligned
#print axioms aligned_iff_forecast
#print axioms full_iff_forecast
#print axioms nonseparator_gap
#print axioms initially_quiet
#print axioms single_derivative
#print axioms acceleration
#print axioms acceleration_iff
#print axioms acceleration_gap

end Platonic.Acceleration
