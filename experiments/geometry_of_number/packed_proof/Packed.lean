import Std

/-!
# A hidden carry changes the generators

An inventory consists of all nonzero bit quadruples. The same labels index
all nonzero pairs of digits below four. Products use ordinary addition of
exponents in the respective boxes, without reducing a sum modulo the base.
-/

namespace Platonic.Packed

abbrev Slot := Nat × Nat × Nat × Nat
abbrev DigitPair := Nat × Nat

def bits (x : Slot) : Prop :=
  x.1 < 2 ∧ x.2.1 < 2 ∧ x.2.2.1 < 2 ∧ x.2.2.2 < 2 ∧
  0 < x.1 + x.2.1 + x.2.2.1 + x.2.2.2

def digits (p : DigitPair) : Prop := p.1 < 4 ∧ p.2 < 4 ∧ 0 < p.1 + p.2

def pack (x : Slot) : DigitPair := (x.1 + 2*x.2.1, x.2.2.1 + 2*x.2.2.2)

def unpack (p : DigitPair) : Slot := (p.1 % 2, p.1 / 2, p.2 % 2, p.2 / 2)

theorem bit_round_trip (x : Slot) (h : bits x) : digits (pack x) ∧ unpack (pack x) = x := by
  rcases x with ⟨a,b,c,d⟩
  simp only [bits, digits, pack, unpack, Prod.mk.injEq] at *
  omega

theorem digit_round_trip (p : DigitPair) (h : digits p) :
    bits (unpack p) ∧ pack (unpack p) = p := by
  rcases p with ⟨a,b⟩
  simp only [bits, digits, pack, unpack, Prod.mk.injEq] at *
  omega

#print axioms bit_round_trip
#print axioms digit_round_trip

abbrev Rows := Slot → Slot → Slot → Prop

def bitRow (x y z : Slot) : Prop :=
  bits x ∧ bits y ∧ bits z ∧
  x.1 + y.1 = z.1 ∧ x.2.1 + y.2.1 = z.2.1 ∧
  x.2.2.1 + y.2.2.1 = z.2.2.1 ∧ x.2.2.2 + y.2.2.2 = z.2.2.2

def packedRow (x y z : Slot) : Prop :=
  bits x ∧ bits y ∧ bits z ∧
  (pack x).1 + (pack y).1 = (pack z).1 ∧ (pack x).2 + (pack y).2 = (pack z).2

def compatible (view full : Rows) : Prop := ∀ x y z, view x y z → full x y z

theorem preserves_rows : compatible bitRow packedRow := by
  intro x y z h
  refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
  simp only [pack]
  have e := h.2.2.2
  omega

def one : Slot := (1,0,0,0)
def high : Slot := (0,1,0,0)

def generator (full : Rows) (z : Slot) : Prop := bits z ∧ ¬ ∃ x y, full x y z

theorem high_is_generator : generator bitRow high := by
  refine ⟨by unfold bits; decide, ?_⟩
  rintro ⟨x,y,h⟩
  simp only [bitRow, high, bits] at h
  omega

theorem carry : packedRow one one high ∧ ¬ bitRow one one high := by
  unfold packedRow bitRow bits
  decide

theorem high_is_composite : ¬ generator packedRow high := by
  intro h
  exact h.2 ⟨one,one,carry.1⟩

#print axioms preserves_rows
#print axioms high_is_generator
#print axioms carry
#print axioms high_is_composite

/-- Any visible subset of the bit rows admits two completions with
opposite verdicts on the very same slot. The observation retains only
positive visible facts, so absence of a row does not certify its falsity. -/
theorem indistinguishable (view : Rows) (h : compatible view bitRow)
    {Observation : Type} (observe : Rows → Observation) (read : Observation → Slot → Prop) :
    ¬ ∀ full : Rows, (full = bitRow ∨ full = packedRow) → compatible view full →
      (read (observe view) high ↔ generator full high) := by
  intro correct
  have h' : compatible view packedRow := fun x y z hv => preserves_rows x y z (h x y z hv)
  exact high_is_composite ((correct packedRow (.inr rfl) h').mp ((correct bitRow (.inl rfl) h).mpr high_is_generator))

#print axioms indistinguishable

end Platonic.Packed
