import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Card

/-!
R-X6. The candidate rule and the positive records are fixed.
Queries name rows the rule would admit. The world is complete (none)
or excludes exactly one row (some x) from an unseen set S.
-/

namespace Platonic.ExceptionSearch

variable {α : Type} [DecidableEq α]

def allowed (w : Option α) (x : α) : Bool := decide (w ≠ some x)

/-- The rows, their order, repetitions and every coordinate are held fixed.
Include each row's membership in case the observer also verifies its label. -/
def record {ι β : Type} (rows : ι → α) (bits : α → β) (w : Option α) :=
  fun j => (bits (rows j), allowed w (rows j))

theorem records_agree {ι β : Type} (rows : ι → α) (bits : α → β)
    {x : α} (hx : ∀ j, rows j ≠ x) :
    record rows bits none = record rows bits (some x) := by
  funext j
  simp [record, allowed, Ne.symm (hx j)]

theorem cannot_identify {ι β : Type} (rows : ι → α) (bits : α → β)
    (read : (ι → β × Bool) → Option α) {x : α} (hx : ∀ j, rows j ≠ x)
    (hfull : read (record rows bits none) = none) :
    read (record rows bits (some x)) ≠ some x := by
  rw [← records_agree rows bits hx, hfull]
  simp

theorem unseen_count {predicted known : Finset α} (sub : known ⊆ predicted)
    (np : predicted.card = 32) (nk : known.card = 17) :
    (predicted \ known).card = 15 := by
  rw [Finset.card_sdiff_of_subset sub, np, nk]

theorem compatible {ι β : Type} (rows : ι → α) (bits : α → β)
    {predicted known : Finset α} (seen : ∀ j, rows j ∈ known)
    {x : α} (hx : x ∈ predicted \ known) :
    record rows bits none = record rows bits (some x) := by
  apply records_agree
  intro j e
  exact (Finset.mem_sdiff.mp hx).2 (e ▸ seen j)

inductive Tree (α : Type) where
  | stop (verdict : Option α)
  | ask (row : α) (yes no : Tree α)

def run : Tree α → Option α → Option α
  | .stop v, _ => v
  | .ask y yes no, w => if w = some y then run no w else run yes w

def cost : Tree α → Option α → ℕ
  | .stop _, _ => 0
  | .ask y yes no, w => 1 + if w = some y then cost no w else cost yes w

/-- Repeated questions still cost one. Only first visits increase coverage. -/
def covered : Tree α → ℕ → Finset α
  | .stop _, _ => ∅
  | .ask _ _ _, 0 => ∅
  | .ask y yes _, b+1 => insert y (covered yes b)

/-- Count to the first negative reply or to termination, whichever comes first.
For exact readers and promised holes, must_query rules out premature termination. -/
def delay : Tree α → α → ℕ
  | .stop _, _ => 0
  | .ask y yes _, x => if x = y then 1 else 1 + delay yes x

def Exact (S : Finset α) (t : Tree α) : Prop :=
  run t none = none ∧ ∀ x ∈ S, run t (some x) = some x

theorem budget (t : Tree α) (b : ℕ) : (covered t b).card ≤ b := by
  induction t generalizing b with
  | stop => simp [covered]
  | ask y yes no ih _ =>
    cases b with
    | zero => simp [covered]
    | succ b => exact (Finset.card_insert_le _ _).trans (Nat.succ_le_succ (ih b))

theorem delay_le_cost (t : Tree α) (x : α) : delay t x ≤ cost t (some x) := by
  induction t with
  | stop => simp [delay, cost]
  | ask y yes no ih _ =>
    by_cases e : x = y
    · simp [delay, cost, e]
    · simp [delay, cost, e, ih]

theorem delay_le_full (t : Tree α) (x : α) : delay t x ≤ cost t none := by
  induction t with
  | stop => simp [delay, cost]
  | ask y yes no ih _ =>
    by_cases e : x = y <;> simp [delay, cost, e, ih]

/-- Before the first differing reply, both worlds take the same branches. -/
theorem unqueried {t : Tree α} {x : α} {b : ℕ} (h : x ∉ covered t b)
    (hd : delay t x ≤ b) : run t (some x) = run t none := by
  induction t generalizing b with
  | stop => rfl
  | ask y yes no ih _ =>
    cases b with
    | zero => simp [delay] at hd
              split at hd <;> omega
    | succ b =>
      simp only [covered, Finset.mem_insert, not_or] at h
      simp only [delay, if_neg h.1] at hd
      simpa [run, h.1] using ih h.2 (by omega)

theorem must_query {S : Finset α} {t : Tree α} (h : Exact S t)
    {x : α} (hx : x ∈ S) {b : ℕ} (hd : delay t x ≤ b) : x ∈ covered t b := by
  by_contra missing
  have e := unqueried missing hd
  rw [h.2 x hx, h.1] at e
  cases e

theorem detected_iff {S : Finset α} {t : Tree α} (h : Exact S t)
    {x : α} (hx : x ∈ S) (b : ℕ) : delay t x ≤ b ↔ x ∈ covered t b := by
  refine ⟨must_query h hx, ?_⟩
  clear h
  induction t generalizing b with
  | stop => simp [covered]
  | ask y yes no ih _ =>
    cases b with
    | zero => simp [covered]
    | succ b =>
      intro e
      by_cases he : x = y
      · simp [delay, he]
      · have mem : x ∈ covered yes b := by simpa [covered, he] using e
        simp only [delay, if_neg he]
        have limit := ih b mem
        omega

theorem exhaust {S : Finset α} {t : Tree α} (h : Exact S t) :
    S ⊆ covered t (cost t none) :=
  fun x hx => must_query h hx (delay_le_full t x)

theorem full_required {S : Finset α} {t : Tree α} (h : Exact S t) :
    S.card ≤ cost t none :=
  (Finset.card_le_card (exhaust h)).trans (budget _ _)

theorem found_bound {S : Finset α} {t : Tree α} (h : Exact S t) (b : ℕ) :
    (S.filter (fun x => delay t x ≤ b)).card ≤ b := by
  refine (Finset.card_le_card (t := covered t b) ?_).trans (budget t b)
  intro x hx
  obtain ⟨hs, ht⟩ := Finset.mem_filter.mp hx
  exact must_query h hs ht

theorem sum_one (s : Finset α) : ∑ _x ∈ s, (1 : ℕ) = s.card := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s hx ih => rw [Finset.sum_insert hx, ih, Finset.card_insert_of_notMem hx, Nat.add_comm]

/-- Count the still-undetected worlds once for each question they have to wait. -/
theorem delay_required {S : Finset α} {t : Tree α} (h : Exact S t) :
    ∑ b ∈ Finset.range S.card, (S.card - b) ≤ ∑ x ∈ S, delay t x := by
  calc
    _ ≤ ∑ b ∈ Finset.range S.card, ∑ x ∈ S, if b < delay t x then 1 else 0 := by
      refine Finset.sum_le_sum fun b _ => ?_
      rw [← Finset.sum_filter]
      rw [sum_one]
      have partition := Finset.card_filter_add_card_filter_not
        (s := S) (fun x => delay t x ≤ b)
      simp only [not_le] at partition
      have limit := found_bound h b
      omega
    _ = ∑ x ∈ S, ∑ b ∈ Finset.range S.card, if b < delay t x then 1 else 0 :=
      Finset.sum_comm
    _ ≤ _ := by
      refine Finset.sum_le_sum fun x _ => ?_
      rw [← Finset.sum_filter]
      rw [sum_one]
      refine (Finset.card_le_card (t := Finset.range (delay t x)) ?_).trans_eq
        (Finset.card_range _)
      exact fun b hb => Finset.mem_range.mpr (Finset.mem_filter.mp hb).2

theorem triangular : ∑ b ∈ Finset.range 15, (15 - b) = 120 := by
  simp [Finset.sum_range_succ]

theorem fifteen_required {S : Finset α} {t : Tree α} (h : Exact S t)
    (n : S.card = 15) :
    15 ≤ cost t none ∧ 120 ≤ ∑ x ∈ S, delay t x ∧
    135 ≤ cost t none + ∑ x ∈ S, cost t (some x) := by
  have full := full_required h
  have wait := delay_required h
  rw [n] at full wait
  rw [triangular] at wait
  exact ⟨full, wait, Nat.add_le_add full
    (wait.trans (Finset.sum_le_sum (fun x _ => delay_le_cost t x)))⟩

/-- A fixed order of membership queries, stopping at the first rejection. -/
def scan : List α → Tree α
  | [] => .stop none
  | x :: xs => .ask x (scan xs) (.stop (some x))

theorem scan_full (xs : List α) :
    run (scan xs) none = none ∧ cost (scan xs) none = xs.length := by
  induction xs with
  | nil => simp [run, cost, scan]
  | cons x xs ih => simp [run, cost, scan, ih.1, ih.2, Nat.add_comm]

theorem scan_missing {xs : List α} {x : α} (hx : x ∈ xs) :
    run (scan xs) (some x) = some x ∧
    cost (scan xs) (some x) = delay (scan xs) x ∧
    delay (scan xs) x = xs.idxOf x + 1 := by
  induction xs with
  | nil => simp at hx
  | cons y ys ih =>
    by_cases e : x = y
    · simp [scan, delay, run, cost, e]
    · have hy : x ∈ ys := by simpa [e] using hx
      obtain ⟨hr, hc, hd⟩ := ih hy
      simp [scan, run, cost, delay, e, hr, hc, hd, Ne.symm e, Nat.add_comm]

theorem scan_exact (xs : List α) : Exact xs.toFinset (scan xs) := by
  refine ⟨(scan_full xs).1, fun x hx => ?_⟩
  exact (scan_missing (List.mem_toFinset.mp hx)).1

theorem scan_sum {xs : List α} (hn : xs.Nodup) :
    ∑ x ∈ xs.toFinset, delay (scan xs) x =
    ∑ b ∈ Finset.range xs.length, (xs.length - b) := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨hy, hu⟩ := List.nodup_cons.mp hn
    have splitSum :
        ∑ x ∈ ys.toFinset, delay (scan (y :: ys)) x =
        ∑ x ∈ ys.toFinset, (1 + delay (scan ys) x) := by
      refine Finset.sum_congr rfl fun x hx => ?_
      have e : x ≠ y := by
        rintro rfl
        exact hy (List.mem_toFinset.mp hx)
      simp [delay, scan, e]
    rw [List.toFinset_cons, Finset.sum_insert (by simpa using hy), splitSum,
      Finset.sum_add_distrib, sum_one, List.toFinset_card_of_nodup hu, ih hu,
      List.length_cons, Finset.sum_range_succ']
    simp [scan, delay]
    omega

theorem fifteen_attained {S : Finset α} (n : S.card = 15) :
    ∃ t, Exact S t ∧ cost t none = 15 ∧ (∑ x ∈ S, delay t x) = 120 ∧
      cost t none + (∑ x ∈ S, cost t (some x)) = 135 := by
  let xs := S.toList
  have hS : xs.toFinset = S := Finset.toList_toFinset _
  have len : xs.length = 15 := by simpa [xs] using n
  have valid := scan_exact xs
  have total := scan_sum (Finset.nodup_toList S)
  change ∑ x ∈ xs.toFinset, delay (scan xs) x =
    ∑ b ∈ Finset.range xs.length, (xs.length - b) at total
  rw [hS] at valid
  rw [hS, len, triangular] at total
  have full := (scan_full xs).2.trans len
  refine ⟨scan xs, valid, full, total, ?_⟩
  have no_extra : ∑ x ∈ S, cost (scan xs) (some x) = ∑ x ∈ S, delay (scan xs) x := by
    refine Finset.sum_congr rfl fun x hx => ?_
    rw [← hS] at hx
    exact (scan_missing (List.mem_toFinset.mp hx)).2.1
  rw [full, no_extra, total]

#print axioms records_agree
#print axioms cannot_identify
#print axioms unseen_count
#print axioms compatible
#print axioms budget
#print axioms delay_le_cost
#print axioms delay_le_full
#print axioms unqueried
#print axioms must_query
#print axioms detected_iff
#print axioms exhaust
#print axioms full_required
#print axioms found_bound
#print axioms sum_one
#print axioms delay_required
#print axioms triangular
#print axioms fifteen_required
#print axioms scan_full
#print axioms scan_missing
#print axioms scan_exact
#print axioms scan_sum
#print axioms fifteen_attained

end Platonic.ExceptionSearch
