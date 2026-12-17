import BlindRules
import Mathlib.Data.Finset.SymmDiff

/-!
Post-run explanation of short-sample affine parity fits. A support is a set
of columns. The empty support counts in the pairing but is removed when
reporting the nontrivial hypotheses available to the reader.
-/

namespace Platonic.SmallSample
open Discovery BlindRules
open scoped symmDiff

/-- Pairing supports by symmetric difference adds their tests by XOR. -/
theorem bit_diff (s t : Finset Edge) (w : World) :
    bit (s ∆ t) w = (bit s w ^^ bit t w) := by
  have combine (u v : Finset Edge) :
      (bit (u ∪ v) w ^^ bit (u ∩ v) w) = (bit u w ^^ bit v w) := by
    letI : Std.Commutative Bool.xor := ⟨Bool.xor_comm⟩
    unfold bit
    exact Finset.fold_union_inter
  have un : s ∆ t ∪ (s ∩ t) = s ∪ t := by
    ext e
    simp only [Finset.mem_symmDiff, Finset.mem_inter, Finset.mem_union]
    tauto
  have dis : s ∆ t ∩ (s ∩ t) = ∅ := by
    ext e
    simp only [Finset.mem_symmDiff, Finset.mem_inter, Finset.notMem_empty]
    tauto
  have h := combine (s ∆ t) (s ∩ t)
  rw [un, dis, show bit ∅ w = false by simp [bit], Bool.xor_false] at h
  rw [← combine]
  exact (by decide : ∀ a b c : Bool, a = (b ^^ c) → b = (a ^^ c)) _ _ _ h

/-- Retain the tests whose value is unchanged from the reference row. -/
def kept (a : World) (rows : Finset World) : Finset (Finset Edge) :=
  Finset.univ.filter fun s => ∀ v ∈ rows, bit s (addBits v a) = false

theorem mem_kept (a : World) (rows : Finset World) (s : Finset Edge) :
    s ∈ kept a rows ↔ ∀ v ∈ rows, bit s (addBits v a) = false := by
  simp [kept]

theorem empty_kept (a : World) (rows : Finset World) : ∅ ∈ kept a rows := by
  simp [mem_kept, bit]

theorem closed (a : World) (rows : Finset World) (s t : Finset Edge)
    (hs : s ∈ kept a rows) (ht : t ∈ kept a rows) : s ∆ t ∈ kept a rows := by
  rw [mem_kept] at *
  intro v hv
  rw [bit_diff, hs v hv, ht v hv]
  rfl

/-- A new row preserves every surviving support or discards exactly half. -/
theorem step (a v : World) (rows : Finset World) :
    (kept a rows).card = (kept a (insert v rows)).card ∨
      (kept a rows).card = 2 * (kept a (insert v rows)).card := by
  let good := fun s => bit s (addBits v a) = false
  have split : kept a (insert v rows) = (kept a rows).filter good := by
    ext s
    simp [mem_kept, good, and_comm]
  rw [split]
  by_cases survivesAll : ∀ s ∈ kept a rows, good s
  · left
    rw [Finset.filter_true_of_mem survivesAll]
  right
  push Not at survivesAll
  obtain ⟨t, ht, changed⟩ := survivesAll
  have one : bit t (addBits v a) = true := by simpa [good] using changed
  have same : ((kept a rows).filter good).card =
      ((kept a rows).filter fun s => ¬good s).card := by
    apply Finset.card_bij' (fun s _ => s ∆ t) (fun s _ => s ∆ t)
    · intro s h
      obtain ⟨hs, ok⟩ := Finset.mem_filter.mp h
      exact Finset.mem_filter.mpr ⟨closed a rows s t hs ht, by simpa [good,bit_diff,one] using ok⟩
    · intro s h
      obtain ⟨hs, bad⟩ := Finset.mem_filter.mp h
      exact Finset.mem_filter.mpr ⟨closed a rows s t hs ht, by simpa [good,bit_diff,one] using bad⟩
    · exact fun s _ => symmDiff_symmDiff_cancel_right t s
    · exact fun s _ => symmDiff_symmDiff_cancel_right t s
  have total := Finset.card_filter_add_card_filter_not (s := kept a rows) good
  omega

/-- Each informative row can remove at most one binary degree of freedom. -/
theorem dimension (a : World) (rows : Finset World) :
    ∃ d : ℕ, (kept a rows).card = 2 ^ d ∧ 6 ≤ d + rows.card ∧ d ≤ 6 := by
  induction rows using Finset.induction_on with
  | empty =>
    refine ⟨6, ?_, by simp, le_rfl⟩
    simp [kept, Fintype.card_finset, show Fintype.card Edge = 6 by decide]
  | @insert v rows fresh ih =>
    obtain ⟨d, size, low, high⟩ := ih
    rw [Finset.card_insert_of_notMem fresh]
    rcases step a v rows with unchanged | half
    · exact ⟨d, unchanged.symm.trans size, by omega, high⟩
    cases d with
    | zero =>
      rw [pow_zero] at size
      omega
    | succ d =>
      rw [pow_succ] at size
      exact ⟨d, by omega, by omega, by omega⟩

/-- A test is reported when it has a nonempty support and is constant. -/
def fits (train : Finset World) : Finset (Finset Edge) :=
  Finset.univ.filter fun s => s.Nonempty ∧ ∃ b : Bool, train ⊆ rowsAt s b

theorem fits_iff (train : Finset World) (s : Finset Edge) :
    s ∈ fits train ↔ s.Nonempty ∧ ∃ b, train ⊆ rowsAt s b := by
  simp [fits]

theorem fits_via_reference (train : Finset World) (a : World) (ha : a ∈ train) :
    fits train = (kept a (train.erase a)).erase ∅ := by
  ext s
  rw [fits_iff, Finset.mem_erase, mem_kept, ← first_row _ _ ha, Finset.nonempty_iff_ne_empty]
  constructor
  · exact fun h => ⟨h.1, fun v hv => h.2 v (Finset.mem_of_mem_erase hv)⟩
  · rintro ⟨ne, keptAll⟩
    refine ⟨ne, fun v hv => ?_⟩
    by_cases eq : v = a
    · simp [eq, bit_add]
    · exact keptAll v (Finset.mem_erase.mpr ⟨eq, hv⟩)

/-- Cardinality with the empty support removed. The reference row is free. -/
theorem count (train : Finset World) :
    ∃ d : ℕ, (fits train).card + 1 = 2 ^ d ∧ 6 ≤ d + (train.card - 1) ∧ d ≤ 6 := by
  by_cases h : train.Nonempty
  · obtain ⟨a, ha⟩ := h
    rw [fits_via_reference train a ha, Finset.card_erase_of_mem (empty_kept ..)]
    obtain ⟨d, card, lo, hi⟩ := dimension a (train.erase a)
    rw [Finset.card_erase_of_mem ha] at lo
    have pos := Finset.card_pos.mpr (show (kept a (train.erase a)).Nonempty from
      ⟨∅, empty_kept ..⟩)
    exact ⟨d, by omega, lo, hi⟩
  · rw [Finset.not_nonempty_iff_eq_empty.mp h]
    have all : fits ∅ = (Finset.univ : Finset (Finset Edge)).erase ∅ := by
      ext s
      simp [fits_iff, Finset.nonempty_iff_ne_empty]
    rw [all, Finset.card_erase_of_mem (Finset.mem_univ _)]
    refine ⟨6, ?_, by simp, le_rfl⟩
    simp [Fintype.card_finset, show Fintype.card Edge = 6 by decide]

theorem lower_bound (train : Finset World) :
    2 ^ (6 - (train.card - 1)) ≤ (fits train).card + 1 := by
  obtain ⟨d, h, lo, _⟩ := count train
  rw [h]
  exact Nat.pow_le_pow_right (by decide) (by omega)

theorem unavoidable (train : Finset World) (short : train.card ≤ 6) :
    ∃ s : Finset Edge, s.Nonempty ∧ ∃ b, train ⊆ rowsAt s b := by
  have h := lower_bound train
  have two : 2 ^ 1 ≤ (fits train).card + 1 :=
    le_trans (Nat.pow_le_pow_right (by decide) (show 1 ≤ 6 - (train.card - 1) by omega)) h
  rw [pow_one] at two
  obtain ⟨s, hs⟩ := Finset.card_pos.mp (show 0 < (fits train).card by omega)
  exact ⟨s, (fits_iff _ _).mp hs⟩

/-- Six rows with a prescribed unique fit. At the pivot the two flips
cancel, producing the all-no reference. All other coordinates vary freely
over the remaining single-coordinate probes, with the pivot compensating. -/
def probe (s : Finset Edge) (p i : Edge) : World :=
  if i ∈ s then addBits (unit i) (unit p) else unit i

def sample (s : Finset Edge) (p : Edge) : Finset World :=
  Finset.univ.image (probe s p)

theorem probe_size (s : Finset Edge) (p : Edge) : (sample s p).card = 6 := by
  have elsewhere (i e : Edge) (ne : e ≠ p) : probe s p i e = decide (e = i) := by
    simp [probe, addBits, unit, ne, apply_ite (fun w : World => w e)]
  have inj : Function.Injective (probe s p) := by
    intro i j eq
    by_cases hi : i = p
    · by_cases hj : j = p
      · exact hi.trans hj.symm
      · have clash := congrFun eq j
        rw [elsewhere _ _ hj, elsewhere _ _ hj] at clash
        simp [hi, hj] at clash
    · have same := congrFun eq i
      rw [elsewhere _ _ hi, elsewhere _ _ hi] at same
      simpa using same.symm
  unfold sample
  rw [Finset.card_image_of_injective _ inj, Finset.card_univ]
  decide

theorem sample_fit (s : Finset Edge) (p : Edge) (hp : p ∈ s) :
    sample s p ⊆ rowsAt s false := by
  intro v hv
  obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hv
  refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
  by_cases hi : i ∈ s <;> simp [probe, hi, bit_add, bit_unit, hp]

theorem only_fit (s : Finset Edge) (p : Edge) (hp : p ∈ s) (t : Finset Edge)
    (nt : t.Nonempty) (b : Bool) (sub : sample s p ⊆ rowsAt t b) :
    t = s ∧ b = false := by
  have read (i : Edge) : bit t (probe s p i) = b :=
    (Finset.mem_filter.mp (sub (Finset.mem_image_of_mem _ (Finset.mem_univ i)))).2
  have hb : b = false := by simpa [probe, hp, bit_add] using (read p).symm
  subst b
  have pivot : p ∈ t := by
    by_contra out
    obtain ⟨i, hi⟩ := nt
    have contrary := read i
    by_cases si : i ∈ s <;> simp [probe, si, bit_add, bit_unit, out, hi] at contrary
  refine ⟨?_, rfl⟩
  ext i
  have value := read i
  by_cases si : i ∈ s <;> simp [probe, si, bit_add, bit_unit, pivot] at value ⊢ <;> exact value

theorem sharp (s : Finset Edge) (ns : s.Nonempty) :
    ∃ train : Finset World, ∃ v : World, train.card = 6 ∧ fits train = {s} ∧
      (insert v train).card = 7 ∧ fits (insert v train) = ∅ := by
  obtain ⟨p, hp⟩ := ns
  have outside : unit p ∉ rowsAt s false := by simp [rowsAt, bit_unit, hp]
  have fresh : unit p ∉ sample s p := fun h => outside (sample_fit s p hp h)
  refine ⟨sample s p, unit p, probe_size _ _, ?_,
    by rw [Finset.card_insert_of_notMem fresh, probe_size], ?_⟩
  · ext t
    rw [fits_iff, Finset.mem_singleton]
    constructor
    · rintro ⟨nt, b, sub⟩
      exact (only_fit s p hp t nt b sub).1
    · rintro rfl
      exact ⟨⟨p, hp⟩, false, sample_fit _ _ hp⟩
  · rw [Finset.eq_empty_iff_forall_notMem]
    intro t ht
    obtain ⟨nt, b, sub⟩ := (fits_iff _ _).mp ht
    obtain ⟨added, old⟩ := Finset.insert_subset_iff.mp sub
    obtain ⟨rfl, rfl⟩ := only_fit s p hp t nt b old
    exact outside added

#print axioms bit_diff
#print axioms mem_kept
#print axioms empty_kept
#print axioms closed
#print axioms step
#print axioms dimension
#print axioms fits_iff
#print axioms fits_via_reference
#print axioms count
#print axioms lower_bound
#print axioms unavoidable
#print axioms probe_size
#print axioms sample_fit
#print axioms only_fit
#print axioms sharp

end Platonic.SmallSample
