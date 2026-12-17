import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
On a path, choosing a new orientation at each site removes all edge reflections.
An edge numbered j joins parent j to child j+1. Site 0 is clamped.
All scalar operations, including the RK4 updates, are exact real arithmetic.
-/

namespace Platonic.SignChain

noncomputable section

abbrev Signs := ℕ → Bool

/-- A true bit reflects the neighbor's angle. -/
def spin (bit : Bool) : ℝ := if bit then -1 else 1

def plain : Signs := fun _ => false

/-- The orientation at site i multiplies the signs of the preceding i edges. -/
def frame (s : Signs) (i : ℕ) : ℝ := ∏ j ∈ Finset.range i, spin (s j)

theorem root (s : Signs) : frame s 0 = 1 := by simp [frame]

theorem next_frame (s : Signs) (j : ℕ) :
    frame s (j+1) = spin (s j) * frame s j := by
  rw [frame, Finset.prod_range_succ, mul_comm, frame]

theorem unit_frame (s : Signs) (j : ℕ) : frame s j = 1 ∨ frame s j = -1 := by
  induction j with
  | zero => exact Or.inl (root s)
  | succ j ih =>
    rw [next_frame]
    rcases ih with hv | hv <;> cases h : s j <;> simp [hv, spin]

theorem frame_back (s : Signs) (j : ℕ) :
    spin (s j) * frame s (j+1) = frame s j := by
  rw [next_frame]
  cases s j <;> simp [spin]

abbrev State := (ℕ → ℝ) × (ℕ → ℝ)

/-- First component is the site angle, second is strength per edge.
Components beyond the path are unused and have zero velocity. -/
def orient (s : Signs) (u : State) : State :=
  (fun i => frame s i * u.1 i, u.2)

def delta (s : Signs) (u : State) (j : ℕ) :=
  spin (s j) * u.1 j - u.1 (j+1)

def push (s : Signs) (u : State) (j : ℕ) :=
  u.2 j * Real.sin (delta s u j)

def drift (R : ℝ → ℝ) (η : ℝ) (s : Signs) (u : State) (j : ℕ) :=
  η * (R (u.2 j) * Real.cos (delta s u j) - u.2 j / 4)

theorem delta_frame (s : Signs) (u : State) (j : ℕ) :
    delta s (orient s u) j = frame s (j+1) * delta plain u j := by
  simp only [delta, orient, next_frame, plain, spin, Bool.false_eq_true, if_false]
  ring

theorem alignment (s : Signs) (u : State) (j : ℕ) :
    Real.cos (delta s (orient s u) j) = Real.cos (delta plain u j) := by
  rw [delta_frame]
  rcases unit_frame s (j+1) with h | h <;> simp [h]

theorem child_push (s : Signs) (u : State) (j : ℕ) :
    push s (orient s u) j = frame s (j+1) * push plain u j := by
  unfold push
  rw [delta_frame]
  rcases unit_frame s (j+1) with h | h <;> simp [h, orient]

theorem parent_push (s : Signs) (u : State) (j : ℕ) :
    spin (s j) * push s (orient s u) j = frame s j * push plain u j := by
  rw [child_push, ← mul_assoc, frame_back]

theorem bond_drift (R : ℝ → ℝ) (η : ℝ) (s : Signs) (u : State) (j : ℕ) :
    drift R η s (orient s u) j = drift R η plain u j := by
  unfold drift
  rw [alignment]
  rfl

def capital (L : ℕ) (U : ℝ → ℝ) (s : Signs) (u : State) : ℝ :=
  ∑ j ∈ Finset.range L, (u.2 j * Real.cos (delta s u j) - U (u.2 j))

theorem capital_frame (L : ℕ) (U : ℝ → ℝ) (s : Signs) (u : State) :
    capital L U s (orient s u) = capital L U plain u := by
  unfold capital
  apply Finset.sum_congr rfl
  intro j _
  rw [alignment]
  rfl

def angular (L : ℕ) (s : Signs) (u : State) : ℕ → ℝ
  | 0 => 0
  | j+1 =>
    (if j < L then push s u j else 0) -
    (if j+1 < L then spin (s (j+1)) * push s u (j+1) else 0)

def field (L : ℕ) (R : ℝ → ℝ) (η : ℝ) (s : Signs) (u : State) : State :=
  (angular L s u, fun j => if j < L then drift R η s u j else 0)

theorem field_frame (L : ℕ) (R : ℝ → ℝ) (η : ℝ) (s : Signs) (u : State) :
    field L R η s (orient s u) = orient s (field L R η plain u) := by
  refine Prod.ext ?_ ?_
  · funext i
    cases i with
    | zero => simp [field, angular, orient]
    | succ j =>
      change angular L s (orient s u) (j+1) = frame s (j+1) * angular L plain u (j+1)
      rw [angular, angular, parent_push, child_push]
      simp [plain, spin, mul_sub, mul_ite]
  · funext j
    simp only [field, bond_drift]
    rfl

def move (u : State) (h : ℝ) (v : State) : State :=
  (fun i => u.1 i + h * v.1 i, fun j => u.2 j + h * v.2 j)

theorem move_frame (s : Signs) (u : State) (h : ℝ) (v : State) :
    move (orient s u) h (orient s v) = orient s (move u h v) := by
  refine Prod.ext ?_ rfl
  funext i
  simp only [move, orient]
  ring

def rk4 (F : State → State) (h : ℝ) (u : State) : State :=
  let a := F u
  let b := F (move u (h/2) a)
  let c := F (move u (h/2) b)
  let d := F (move u h c)
  move (move (move (move u (h/6) a) (h/3) b) (h/3) c) (h/6) d

theorem rk4_frame (L : ℕ) (R : ℝ → ℝ) (η : ℝ) (s : Signs) (h : ℝ) (u : State) :
    rk4 (field L R η s) h (orient s u) = orient s (rk4 (field L R η plain) h u) := by
  simp only [rk4, field_frame, move_frame]

def start (a : ℝ) (K : ℕ → ℝ) : State :=
  (fun i => if i = 0 then a else 0, K)

theorem start_frame (s : Signs) (a : ℝ) (K : ℕ → ℝ) :
    orient s (start a K) = start a K := by
  refine Prod.ext ?_ rfl
  funext i
  cases i <;> simp [orient, start, root]

def run (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) : ℕ → State
  | 0 => start a K
  | n+1 => rk4 (field L R η s) h (run L R η h a K s n)

theorem run_frame (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) (n : ℕ) :
    run L R η h a K s n = orient s (run L R η h a K plain n) := by
  induction n with
  | zero => simp only [run, start_frame]
  | succ n ih => rw [run, ih, rk4_frame, run]

theorem terminal (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) (n : ℕ) :
    (run L R η h a K s n).1 L =
      (∏ j ∈ Finset.range L, spin (s j)) * (run L R η h a K plain n).1 L := by
  rw [run_frame]
  rfl

theorem identical_bonds (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) (n : ℕ) :
    (run L R η h a K s n).2 = (run L R η h a K plain n).2 := by
  rw [run_frame]
  rfl

def parity (s : Signs) : ℕ → Bool
  | 0 => false
  | n+1 => s n ^^ parity s n

theorem frame_parity (s : Signs) (L : ℕ) : frame s L = spin (parity s L) := by
  induction L with
  | zero => simp [parity, spin, root]
  | succ j ih =>
    rw [next_frame, ih, parity]
    cases s j <;> cases parity s j <;> simp [spin]

theorem normalized (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) (n : ℕ)
    (nz : (run L R η h a K plain n).1 L ≠ 0) :
    (run L R η h a K s n).1 L / (run L R η h a K plain n).1 L = spin (parity s L) := by
  rw [← frame_parity, div_eq_iff nz]
  exact terminal L R η h a K s n

variable {I : Type}

theorem sum_loss (A : Finset I) (q : I → ℝ)
    (unit : ∀ i ∈ A, q i = 1 ∨ q i = -1)
    (miss : ¬∀ i ∈ A, q i = 1) : (∑ i ∈ A, q i) + 2 ≤ (A.card : ℝ) := by
  classical
  push Not at miss
  obtain ⟨j, hj, neg⟩ := miss
  have hj' := (unit j hj).resolve_left neg
  have bound : (∑ i ∈ A.erase j, q i) ≤ ((A.erase j).card : ℝ) := by
    calc
      _ ≤ ∑ _i ∈ A.erase j, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro i hi
        rcases unit i (Finset.mem_of_mem_erase hi) with h | h <;> norm_num [h]
      _ = _ := by simp
  have same := Finset.sum_erase_add A q hj
  have count : ((A.erase j).card : ℝ) + 1 = (A.card : ℝ) := by
    exact_mod_cast Finset.card_erase_add_one hj
  linarith

def mean (A : Finset I) (q : I → ℝ) : ℝ := (∑ i ∈ A, q i) / A.card

/-- A tolerance small enough to detect a single dissenting row cannot create a false match. -/
theorem mean_test (A : Finset I) (nonempty : A.Nonempty) (q : I → ℝ)
    (unit : ∀ i ∈ A, q i = 1 ∨ q i = -1)
    (ε : ℝ) (nonneg : 0 ≤ ε) (tight : ε * A.card < 2) :
    1 - ε ≤ |mean A q| ↔ (∀ i ∈ A, q i = 1) ∨ (∀ i ∈ A, q i = -1) := by
  have pos : (0 : ℝ) < A.card := by exact_mod_cast Finset.card_pos.mpr nonempty
  constructor
  · intro h
    by_contra! bad
    have no_pos : ¬∀ i ∈ A, q i = 1 := by
      obtain ⟨i, hi, he⟩ := bad.1
      exact fun hc => he (hc i hi)
    have no_neg : ¬∀ i ∈ A, -q i = 1 := by
      obtain ⟨i, hi, he⟩ := bad.2
      intro hc
      apply he
      linarith [hc i hi]
    have top := sum_loss A q unit no_pos
    have bot := sum_loss A (fun i => -q i) (by
      intro i hi
      rcases unit i hi with hv | hv <;> simp [hv]) no_neg
    rw [Finset.sum_neg_distrib] at bot
    rw [mean, abs_div, abs_of_pos pos, le_div_iff₀ pos] at h
    rcases le_total 0 (∑ i ∈ A, q i) with hp | hn
    · rw [abs_of_nonneg hp] at h
      linarith
    · rw [abs_of_nonpos hn] at h
      linarith
  · rintro (hp | hn)
    · have same : (∑ i ∈ A, q i) = ∑ _i ∈ A, (1 : ℝ) := Finset.sum_congr rfl hp
      simp [mean, same, div_self pos.ne', nonneg]
    · have same : (∑ i ∈ A, q i) = ∑ _i ∈ A, (-1 : ℝ) := Finset.sum_congr rfl hn
      simp [mean, same, neg_div, div_self pos.ne', nonneg]

/-- The pair probe is an exact disagreement test at a nonzero reference. -/
theorem pair_test (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (s : Signs) (n : ℕ)
    (nz : (run 2 R η h a K plain n).1 2 ≠ 0) :
    (1 - (run 2 R η h a K s n).1 2 / (run 2 R η h a K plain n).1 2) / 2 =
      if s 0 = s 1 then 0 else 1 := by
  rw [normalized _ _ _ _ _ _ _ _ nz]
  simp only [parity]
  cases s 0 <;> cases s 1 <;> norm_num [spin]

/-- Apply the saturation test to equally weighted, matched, independently reset chains. -/
theorem panel_test (A : Finset I) (nonempty : A.Nonempty) (s : I → Signs)
    (L : ℕ) (R : ℝ → ℝ) (η h a : ℝ) (K : ℕ → ℝ) (n : ℕ)
    (nz : (run L R η h a K plain n).1 L ≠ 0)
    (ε : ℝ) (nonneg : 0 ≤ ε) (tight : ε * A.card < 2) :
    1 - ε ≤ |mean A (fun i => (run L R η h a K (s i) n).1 L /
        (run L R η h a K plain n).1 L)| ↔
      (∀ i ∈ A, parity (s i) L = false) ∨ (∀ i ∈ A, parity (s i) L = true) := by
  simp only [normalized _ _ _ _ _ _ _ _ nz]
  have unit : ∀ i ∈ A, spin (parity (s i) L) = 1 ∨ spin (parity (s i) L) = -1 := by
    intro i _
    cases parity (s i) L <;> simp [spin]
  rw [mean_test A nonempty (fun i => spin (parity (s i) L)) unit ε nonneg tight]
  have plus (b : Bool) : spin b = 1 ↔ b = false := by cases b <;> norm_num [spin]
  have minus (b : Bool) : spin b = -1 ↔ b = true := by cases b <;> norm_num [spin]
  simp only [plus, minus]

end

#print axioms root
#print axioms next_frame
#print axioms unit_frame
#print axioms frame_back
#print axioms delta_frame
#print axioms alignment
#print axioms child_push
#print axioms parent_push
#print axioms bond_drift
#print axioms capital_frame
#print axioms field_frame
#print axioms move_frame
#print axioms rk4_frame
#print axioms start_frame
#print axioms run_frame
#print axioms terminal
#print axioms identical_bonds
#print axioms frame_parity
#print axioms normalized
#print axioms sum_loss
#print axioms mean_test
#print axioms pair_test
#print axioms panel_test

end Platonic.SignChain
