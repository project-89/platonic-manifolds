import Discovery

/-!
R-X5. Identify the set of compatible families for one fixed six-bit table.
One reliable query reads one coordinate. The reader may branch after any
reply, including when it asks for a coordinate it has read before.
-/

namespace Platonic.UnknownRules
open Platonic.Discovery Platonic.Discovery.Edge

/-- Free always admits the observed table. Report membership in the two
smaller families, in the order tags and nonempty tags. -/
abbrev Verdict := Bool × Bool

def report (w : World) : Verdict :=
  (!parity w, !parity w && decide (w ≠ allNo))

theorem tags_iff (w : World) :
    (report w).1 = true ↔ ∃ s, profiles s = w := by
  rw [realizable_iff]
  simp [report]

theorem nonempty_iff (w : World) :
    (report w).2 = true ↔ (∃ s, profiles s = w) ∧ w ≠ allNo := by
  rw [realizable_iff]
  simp [report]

theorem free_alone (w : World) :
    report w = (false, false) ↔ parity w = true := by
  cases h : parity w <;> simp [report, h]

theorem free_and_tags (w : World) :
    report w = (true, false) ↔ w = allNo := by
  constructor
  · intro h
    by_contra ne
    simp [report, ne] at h
  · rintro rfl
    decide

theorem all_three (w : World) :
    report w = (true, true) ↔ parity w = false ∧ w ≠ allNo := by
  simp [report]

def Agrees (seen : Finset Edge) (w v : World) : Prop :=
  ∀ e ∈ seen, v e = w e

/-- All extensions of the transcript lead to the same complete report. -/
def Settled (seen : Finset Edge) (w : World) : Prop :=
  ∀ v, Agrees seen w v → report v = report w

theorem must_read_cycle {seen : Finset Edge} {w : World} (h : Settled seen w) :
    cycle ⊆ seen := by
  intro e inside
  by_contra missing
  have alt : Agrees seen w (addBits w (unit e)) := by
    intro i hi
    have ne : i ≠ e := fun eq => missing (eq ▸ hi)
    simp [addBits, unit, ne]
  have diff := congrArg Prod.fst (h _ alt)
  simp [report, parity_add, parity_unit, inside] at diff

theorem all_no_needs_everything {seen : Finset Edge} (h : Settled seen allNo) :
    seen = Finset.univ := by
  apply Finset.eq_univ_of_forall
  intro e
  by_contra missing
  have alt : Agrees seen allNo (unit e) := by
    intro i hi
    have ne : i ≠ e := fun eq => missing (eq ▸ hi)
    simp [unit, allNo, ne]
  have wrong := (free_and_tags _).mp ((h _ alt).trans ((free_and_tags _).mpr rfl))
  have atBit := congrFun wrong e
  simp [unit, allNo] at atBit

/-- With a fixed table, all the loop answers and one observed yes are
enough. With no observed yes the report needs all six coordinates. -/
theorem stopping_iff (seen : Finset Edge) (w : World) :
    Settled seen w ↔ cycle ⊆ seen ∧ (seen = Finset.univ ∨ ∃ e ∈ seen, w e = true) := by
  constructor
  · intro h
    refine ⟨must_read_cycle h, ?_⟩
    by_cases yes : ∃ e ∈ seen, w e = true
    · exact Or.inr yes
    push Not at yes
    have agrees : Agrees seen w allNo := fun e he => by simp [allNo, Bool.not_eq_true _ |>.mp (yes e he)]
    have zero := (free_and_tags w).mp ((h _ agrees).symm.trans ((free_and_tags _).mpr rfl))
    exact Or.inl (all_no_needs_everything (zero ▸ h))
  · rintro ⟨sub, full | ⟨e, readBit, yes⟩⟩ v agree
    · have eq : v = w := funext fun i => agree i (by simp [full])
      rw [eq]
    · have equal := parity_congr (u := v) (v := w) (fun i hi => agree i (sub hi))
      have vw : v e = true := (agree e readBit).trans yes
      have wn : w ≠ allNo := by rintro rfl; contradiction
      have vn : v ≠ allNo := by rintro rfl; contradiction
      simp [report, equal, wn, vn]

/-- A partial transcript rules out the tag family precisely when
the entire cycle was seen and its parity was odd. -/
theorem tags_possible (seen : Finset Edge) (w : World) :
    (∃ v, Fits seen w v) ↔ (cycle ⊆ seen → parity w = false) := by
  constructor
  · rintro ⟨v, valid, same⟩ sub
    exact (parity_congr (v := v) (fun i hi => (same i (sub hi)).symm)).trans valid
  · intro promise
    cases bit : parity w
    · exact ⟨w, bit, fun _ _ => rfl⟩
    have missing : ¬cycle ⊆ seen := fun sub => by rw [promise sub] at bit; contradiction
    obtain ⟨e, inside, out⟩ := Finset.not_subset.mp missing
    refine ⟨addBits w (unit e), by simp [parity_add, bit, parity_unit, inside], ?_⟩
    intro i hi
    have ne : i ≠ e := fun eq => out (eq ▸ hi)
    simp [addBits, unit, ne]

/-- If no yes was read, nonempty needs a bit that can still change
while preserving the tag constraint. -/
theorem nonempty_possible (seen : Finset Edge) (w : World) :
    (∃ v, Fits seen w v ∧ v ≠ allNo) ↔
    (∃ v, Fits seen w v) ∧ ((∃ e ∈ seen, w e = true) ∨
      ∃ e, e ∉ seen ∧ ¬Forced seen e) := by
  constructor
  · rintro ⟨v, ⟨valid, agree⟩, different⟩
    refine ⟨⟨v, valid, agree⟩, ?_⟩
    by_cases yes : ∃ e ∈ seen, w e = true
    · exact Or.inl yes
    push Not at yes
    have same : ∀ e ∈ seen, v e = allNo e := by
      intro e he
      rw [agree e he]
      exact Bool.not_eq_true _ |>.mp (yes e he)
    obtain ⟨e, ne⟩ : ∃ e, v e ≠ allNo e := by
      by_contra! eq
      exact different (funext eq)
    exact Or.inr ⟨e, fun h => ne (same e h), fun force =>
      ne (forced_equal force valid (show parity allNo = false from rfl) same)⟩
  · rintro ⟨⟨v, fit⟩, yes | ⟨e, out, free⟩⟩
    · obtain ⟨e, readBit, bit⟩ := yes
      refine ⟨v, fit, ?_⟩
      rintro rfl
      have bad := (fit.2 e readBit).trans bit
      contradiction
    by_cases ne : v ≠ allNo
    · exact ⟨v, fit, ne⟩
    obtain ⟨u, good, flip⟩ := unforced_pair seen e out free fit
    refine ⟨u, good, ?_⟩
    intro eq
    rw [eq, not_ne_iff.mp ne] at flip
    contradiction

/-- With just one unread cycle coordinate, five no replies already
exclude nonempty. The full report is still unknown. -/
theorem five_no (t : Edge) (onLoop : t ∈ cycle) :
    let seen := Finset.univ.erase t
    (¬∃ v, Fits seen allNo v ∧ v ≠ allNo) ∧ ¬Settled seen allNo := by
  intro seen
  constructor
  · rw [nonempty_possible]
    rintro ⟨_, ⟨_, _, no⟩ | ⟨e, missing, free⟩⟩
    · contradiction
    have eq : e = t := by simpa [seen] using missing
    subst e
    exact free ⟨onLoop, by simp [seen]⟩
  · intro settled
    have seenAll := all_no_needs_everything settled
    have bad : t ∈ seen := by rw [seenAll]; exact Finset.mem_univ _
    exact Finset.notMem_erase t _ bad

inductive Tree where
  | leaf (result : Verdict)
  | ask (e : Edge) (no yes : Tree)
open Tree

def output : Tree → World → Verdict
  | leaf r, _ => r
  | ask e a b, w => if w e then output b w else output a w

def trace : Tree → World → List Edge
  | leaf _, _ => []
  | ask e a b, w => e :: (if w e then trace b w else trace a w)

def Correct (p : Tree) : Prop := ∀ w, output p w = report w

def cost (p : Tree) (w : World) : ℕ := (trace p w).length

theorem same_output (p : Tree) (w v : World)
    (same : Agrees (trace p w).toFinset w v) : output p v = output p w := by
  induction p with
  | leaf r => rfl
  | ask e a b ih₀ ih₁ =>
    have eq := same e (by simp [trace])
    cases bit : w e
    · simp only [output, eq, bit, Bool.false_eq_true, ↓reduceIte]
      exact ih₀ (fun i hi => same i (by simp [trace, bit, hi]))
    · simp only [output, eq, bit, ↓reduceIte]
      exact ih₁ (fun i hi => same i (by simp [trace, bit, hi]))

theorem trace_settled {p : Tree} (correct : Correct p) (w : World) :
    Settled (trace p w).toFinset w := by
  intro v same
  rw [← correct v, ← correct w]
  exact same_output p w v same

theorem four_required {p : Tree} (correct : Correct p) (w : World) :
    4 ≤ cost p w := by
  rw [← cycle_card]
  exact (Finset.card_le_card (must_read_cycle (trace_settled correct w))).trans
    (List.toFinset_card_le _)

theorem six_required {p : Tree} (correct : Correct p) :
    6 ≤ cost p allNo := by
  have h := List.toFinset_card_le (l := trace p allNo)
  rw [all_no_needs_everything (trace_settled correct allNo)] at h
  exact h

/-- The answer with both off-cycle bits set. -/
def both : World := addBits (unit e16) (unit e25)

theorem five_required {p : Tree} (correct : Correct p) (w : World)
    (zeros : ∀ e ∈ cycle, w e = false) : 5 ≤ cost p w := by
  have solved := trace_settled correct w
  by_contra tooFew
  have eq := Finset.eq_of_subset_of_card_le (must_read_cycle solved)
    ((List.toFinset_card_le _).trans (show cost p w ≤ cycle.card from by rw [cycle_card]; omega))
  have last := ((stopping_iff _ _).mp solved).2
  rw [← eq] at last
  rcases last with full | ⟨e, he, yes⟩
  · exact (by decide : cycle ≠ Finset.univ) full
  · rw [zeros e he] at yes
    contradiction

/-- For the first off-cycle coordinate asked along the zero transcript,
the other singleton still follows that transcript up to this question. -/
theorem one_extra (p : Tree) :
    e16 ∈ trace p (unit e25) ∨ e25 ∈ trace p (unit e16) ∨ e16 ∉ trace p allNo := by
  induction p with
  | leaf r => simp [trace]
  | ask e a b ih _ =>
    by_cases left : e = e16
    · exact Or.inl (by simp [trace, left])
    by_cases right : e = e25
    · exact Or.inr (Or.inl (by simp [trace, right]))
    simpa [trace, unit, allNo, left, right, Ne.symm left, Ne.symm right] using ih

theorem singleton_required {p : Tree} (correct : Correct p) (t : Edge) :
    t ∈ (trace p (unit t)).toFinset := by
  have solved := trace_settled correct (unit t)
  by_contra missed
  have same : Agrees (trace p (unit t)).toFinset (unit t) allNo := by
    intro e he
    have ne : e ≠ t := fun eq => missed (eq ▸ he)
    simp [unit, allNo, ne]
  have eq := (free_and_tags _).mp ((solved _ same).symm.trans ((free_and_tags _).mpr rfl))
  have bad := congrFun eq t
  simp [unit, allNo] at bad

theorem both_read {p : Tree} (correct : Correct p) (w : World)
    (a : e16 ∈ (trace p w).toFinset) (b : e25 ∈ (trace p w).toFinset) :
    6 ≤ cost p w := by
  have sub := must_read_cycle (trace_settled correct w)
  have full : (trace p w).toFinset = Finset.univ := by
    apply Finset.eq_univ_of_forall
    intro e
    cases e
    · exact a
    · exact b
    all_goals exact sub (by decide)
  have bound := List.toFinset_card_le (trace p w)
  rw [full] at bound
  exact bound

theorem costly_singleton {p : Tree} (correct : Correct p) :
    ∃ t, (t = e16 ∨ t = e25) ∧ 6 ≤ cost p (unit t) := by
  rcases one_extra p with left | right | neither
  · exact ⟨e25, Or.inr rfl, both_read correct _ (List.mem_toFinset.mpr left)
      (singleton_required correct _)⟩
  · exact ⟨e16, Or.inl rfl, both_read correct _ (singleton_required correct _)
      (List.mem_toFinset.mpr right)⟩
  · have full := all_no_needs_everything (trace_settled correct allNo)
    exact (neither (List.mem_toFinset.mp (by rw [full]; exact Finset.mem_univ _))).elim

def bill (t : Edge) (w : World) : ℕ :=
  4 + (if w = allNo then 2 else 0) +
    (if w = unit e16 then 1 else 0) + (if w = unit e25 then 1 else 0) +
    (if w = both then 1 else 0) + (if w = unit t then 1 else 0)

theorem table_count : Fintype.card World = 64 := by
  simp [World, show Fintype.card Edge = 6 by decide]

theorem total_bill (t : Edge) : ∑ w, bill t w = 262 := by
  simp only [bill, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ,
    ↓reduceIte, Finset.sum_const, Finset.card_univ, table_count]
  decide

theorem pointwise_bill {p : Tree} (correct : Correct p) (t : Edge)
    (off : t = e16 ∨ t = e25) (hi : 6 ≤ cost p (unit t)) (w : World) :
    bill t w ≤ cost p w := by
  by_cases zero : w = allNo
  · subst w
    rcases off with rfl | rfl <;> exact six_required correct
  by_cases special : w = unit t
  · subst w
    rcases off with rfl | rfl <;> exact hi
  by_cases a : w = unit e16
  · subst w
    rw [bill, if_neg special]
    exact five_required correct _ (by decide)
  by_cases b : w = unit e25
  · subst w
    rw [bill, if_neg special]
    exact five_required correct _ (by decide)
  by_cases c : w = both
  · subst w
    rw [bill, if_neg special]
    exact five_required correct _ (by decide)
  simp only [bill, if_neg zero, if_neg special, if_neg a, if_neg b, if_neg c, Nat.add_zero]
  exact four_required correct w

theorem total_required {p : Tree} (correct : Correct p) :
    262 ≤ ∑ w, cost p w := by
  obtain ⟨t, off, hi⟩ := costly_singleton correct
  rw [← total_bill t]
  exact Finset.sum_le_sum (fun w _ => pointwise_bill correct t off hi w)

def readBit (e : Edge) (next : Bool → Tree) : Tree := ask e (next false) (next true)

/-- Read the cycle first. Only if all four replies are no, look for
a yes on the remaining two coordinates, stopping at the first yes. -/
def optimal : Tree :=
  readBit e34 fun a => readBit e14 fun b => readBit e12 fun c => readBit e23 fun d =>
    if a ^^ b ^^ c ^^ d then leaf (false, false)
    else if a || b || c || d then leaf (true, true)
    else ask e16 (ask e25 (leaf (true, false)) (leaf (true, true))) (leaf (true, true))

def make (a b c d e f : Bool) : World
  | e16 => a
  | e25 => b
  | e34 => c
  | e14 => d
  | e12 => e
  | e23 => f

set_option maxHeartbeats 1200000 in
theorem optimal_table (w : World) :
    output optimal w = report w ∧ cost optimal w = bill e25 w ∧ cost optimal w ≤ 6 := by
  have cases64 : ∀ a b c d e f : Bool,
      output optimal (make a b c d e f) = report (make a b c d e f) ∧
      cost optimal (make a b c d e f) = bill e25 (make a b c d e f) ∧
      cost optimal (make a b c d e f) ≤ 6 := by decide
  have η : make (w e16) (w e25) (w e34) (w e14) (w e12) (w e23) = w := by
    funext e
    cases e <;> rfl
  exact η ▸ cases64 (w e16) (w e25) (w e34) (w e14) (w e12) (w e23)

theorem optimal_correct : Correct optimal := fun w => (optimal_table w).1

theorem optimal_worst : (∀ w, cost optimal w ≤ 6) ∧ cost optimal allNo = 6 :=
  ⟨fun w => (optimal_table w).2.2, le_antisymm (optimal_table allNo).2.2
    (six_required optimal_correct)⟩

theorem optimal_total : ∑ w, cost optimal w = 262 := by
  rw [← total_bill e25]
  exact Finset.sum_congr rfl (fun w _ => (optimal_table w).2.1)
#print axioms tags_iff
#print axioms nonempty_iff
#print axioms free_alone
#print axioms free_and_tags
#print axioms all_three
#print axioms must_read_cycle
#print axioms all_no_needs_everything
#print axioms stopping_iff
#print axioms tags_possible
#print axioms nonempty_possible
#print axioms five_no
#print axioms same_output
#print axioms trace_settled
#print axioms four_required
#print axioms six_required
#print axioms five_required
#print axioms one_extra
#print axioms singleton_required
#print axioms both_read
#print axioms costly_singleton
#print axioms table_count
#print axioms total_bill
#print axioms pointwise_bill
#print axioms total_required
#print axioms optimal_table
#print axioms optimal_correct
#print axioms optimal_worst
#print axioms optimal_total

end Platonic.UnknownRules
