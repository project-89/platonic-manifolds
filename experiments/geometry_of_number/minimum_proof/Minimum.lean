import AdaptiveSquare

/-!
# The minimum number of queries

Every product of two labels can be read from one square and the known
supports. Three fixed singleton squares recover the whole table. Two
arbitrary product questions can leave the binary table ambiguous even
when the second question depends on the first reply.
-/

namespace Platonic.Minimum
open Platonic.Packed Platonic.Square Platonic.AdaptiveSquare

def addBits (x y : Slot) : Slot :=
  (x.1+y.1, x.2.1+y.2.1, x.2.2.1+y.2.2.1, x.2.2.2+y.2.2.2)

def small (z : Slot) : Bool :=
  decide (z.1 < 2 ∧ z.2.1 < 2 ∧ z.2.2.1 < 2 ∧ z.2.2.2 < 2)

def bitSum (x y : Slot) : Reply :=
  let t := addBits x y
  if small t then some t else none

def encode (l : Slot) (b : Bool) (x : Slot) : Slot :=
  if b then swapHigh (arrange l x) else arrange l x

def decode (l : Slot) (b : Bool) (z : Slot) : Slot :=
  arrange l (if b then swapHigh z else z)

def addDigits (x y : Slot) : DigitPair :=
  ((pack x).1 + (pack y).1, (pack x).2 + (pack y).2)

def packedSum (l : Slot) (b : Bool) (x y : Slot) : Reply :=
  let t := addDigits (encode l b x) (encode l b y)
  if t.1 < 4 ∧ t.2 < 4 then some (decode l b (unpack t)) else none

def product (w : World) (x y : Slot) : Reply :=
  match w with
  | none => bitSum x y
  | some (l,b) => packedSum l b x y

theorem bijection (l : Slot) (hl : l ∈ lows) (b : Bool) (x : Slot) :
    encode l b (decode l b x) = x ∧ decode l b (encode l b x) = x ∧
    (bits x → bits (encode l b x)) := by
  have valid : bits x → bits (encode l b x) := by
    intro hx
    have hv := (arrangement l hl x hx).1
    cases b
    · exact hv
    · exact (high_swap _ hv).1
  refine ⟨?_, ?_, valid⟩ <;>
    simp only [lows,List.mem_cons,List.not_mem_nil,or_false] at hl <;>
    rcases hl with rfl|rfl|rfl|rfl|rfl|rfl <;> cases b <;> rfl

theorem sum_iff (l : Slot) (hl : l ∈ lows) (b : Bool) (x y z : Slot)
    (hx : bits x) (hy : bits y) :
    packedSum l b x y = some z ↔
      packedRow (encode l b x) (encode l b y) (encode l b z) := by
  have u := (bijection l hl b x).2.2 hx
  have v := (bijection l hl b y).2.2 hy
  let t := addDigits (encode l b x) (encode l b y)
  change (if t.1 < 4 ∧ t.2 < 4 then some (decode l b (unpack t)) else none) = _ ↔ _
  constructor
  · intro h
    split at h
    · rename_i bound
      have pos := (bit_round_trip _ u).1.2.2
      have ht : digits t := ⟨bound.1,bound.2,by
        simp only [t,addDigits]
        omega⟩
      obtain ⟨good,e⟩ := digit_round_trip _ ht
      cases Option.some.inj h
      rw [(bijection l hl b _).1]
      exact ⟨u,v,good,congrArg Prod.fst e.symm,congrArg Prod.snd e.symm⟩
    · contradiction
  · intro row
    have e : t = pack (encode l b z) := Prod.ext row.2.2.2.1 row.2.2.2.2
    obtain ⟨good,back⟩ := bit_round_trip _ row.2.2.1
    rw [e,if_pos ⟨good.1,good.2.1⟩,back,(bijection l hl b _).2.1]

/-- The executable mixed product is exactly the full table's unique reply. -/
theorem row_iff {w : World} (hw : w ∈ worlds) {x y : Slot} (hx : bits x)
    (hy : bits y) (z : Slot) : product w x y = some z ↔ full w x y z := by
  rcases w with _|⟨l,b⟩
  · change bitSum x y = some z ↔ bitRow x y z
    change (if small (addBits x y) then some (addBits x y) else none) = some z ↔ bitRow x y z
    constructor
    · intro hit
      split at hit
      · rename_i bound
        cases Option.some.inj hit
        simp only [small,decide_eq_true_eq] at bound
        refine ⟨hx,hy,⟨bound.1,bound.2.1,bound.2.2.1,bound.2.2.2,?_⟩,rfl,rfl,rfl,rfl⟩
        simp only [addBits]
        have pos := hx.2.2.2.2
        omega
      · contradiction
    · rintro ⟨_,_,hz,h1,h2,h3,h4⟩
      have e : addBits x y = z := Prod.ext h1 (Prod.ext h2 (Prod.ext h3 h4))
      have good : small z = true := decide_eq_true ⟨hz.1,hz.2.1,hz.2.2.1,hz.2.2.2.1⟩
      simp [e,good]
  · have hl := (mem l b).mp hw
    cases b <;> exact sum_iff l hl _ x y z hx hy

theorem no_row_iff {w : World} (hw : w ∈ worlds) {x y : Slot} (hx : bits x)
    (hy : bits y) : product w x y = none ↔ ¬ ∃ z, full w x y z := by
  simp only [← row_iff hw hx hy]
  cases product w x y <;> simp

def overlap (x y : Slot) : Slot :=
  (x.1*y.1,x.2.1*y.2.1,x.2.2.1*y.2.2.1,x.2.2.2*y.2.2.2)

def residual (x y : Slot) : Slot :=
  ((x.1+y.1)%2,(x.2.1+y.2.1)%2,(x.2.2.1+y.2.2.1)%2,(x.2.2.2+y.2.2.2)%2)

def empty (x : Slot) := x == (0,0,0,0)

/-- Disjoint products need no query. Pad them by asking a fixed legal square. -/
def ask (x y : Slot) : Slot := if empty (overlap x y) then one else overlap x y

/-- The common bits carry. Add each remaining bit only once and reject overflow. -/
def finish (x y : Slot) (a : Reply) : Reply :=
  if empty (overlap x y) then some (addBits x y)
  else a.bind fun z => bitSum z (residual x y)

def reduces (x y : Slot) : Bool :=
  slots.contains (ask x y) &&
  worlds.all fun w => product w x y == finish x y (answer w (ask x y))

set_option maxHeartbeats 12000000 in
theorem all_reductions : slots.all (fun x => slots.all (reduces x)) = true := by decide

/-- Every mixed question can be simulated with one legal square,
chosen independently of the hidden world. -/
theorem reduction {x y : Slot} (hx : bits x) (hy : bits y) :
    bits (ask x y) ∧ ∀ w ∈ worlds,
      product w x y = finish x y (answer w (ask x y)) := by
  have h := List.all_eq_true.mp (List.all_eq_true.mp all_reductions x
    ((slot_iff x).mpr hx)) y ((slot_iff y).mpr hy)
  simp only [reduces,Bool.and_eq_true,List.contains_iff_mem,slot_iff,
    List.all_eq_true,beq_iff_eq] at h
  exact h

theorem square_reply {x : Slot} (hx : bits x) {w : World} (hw : w ∈ worlds) :
    product w x x = answer w x := by
  have h := answer_sound w hw x hx
  cases e : answer w x <;> rw [e] at h
  · exact (no_row_iff hw hx hx).mpr h
  · exact (row_iff hw hx hx _).mpr h

/-- After two absent squares, both matchings of some low pair are still possible. -/
theorem two_misses {u v : Slot} (hu : bits u) (hv : bits v) :
    ∃ l ∈ lows, ∀ b : Bool, answer (some (l,b)) u = none ∧
      answer (some (l,b)) v = none := by
  have h : slots.all (fun x => slots.all fun y =>
      lows.any fun l => !(fits l x) && !(fits l y)) = true := by decide
  obtain ⟨l,hl,e⟩ := List.any_eq_true.mp (List.all_eq_true.mp
    (List.all_eq_true.mp h u ((slot_iff u).mpr hu)) v ((slot_iff v).mpr hv))
  simp only [Bool.and_eq_true,Bool.not_eq_true'] at e
  exact ⟨l,hl,fun b => by simp [answer,e.1,e.2]⟩

abbrev Query := Slot × Slot

def legal (q : Query) : Prop := bits q.1 ∧ bits q.2

def first (w : World) (q : Query) := product w q.1 q.2

def pairTrace (q : Query) (f : Reply → Query) (w : World) : Reply × Reply :=
  let a := first w q
  (a,first w (f a))

/-- On the binary path, two arbitrary products still leave at least two
packed tables with exactly the same answers as the binary table. -/
theorem collision {q : Query} (hq : legal q) {f : Reply → Query}
    (hf : legal (f (first none q))) :
    ∃ l ∈ lows, ∀ b : Bool,
      pairTrace q f (some (l,b)) = pairTrace q f none := by
  obtain ⟨h₁,r₁⟩ := reduction hq.1 hq.2
  obtain ⟨h₂,r₂⟩ := reduction hf.1 hf.2
  obtain ⟨l,hl,h⟩ := two_misses h₁ h₂
  refine ⟨l,hl,?_⟩
  intro b
  have hw := (mem l b).mpr hl
  have e : first (some (l,b)) q = first none q := by
    unfold first
    rw [r₁ _ hw,r₁ _ family.2.2,(h b).1]
    rfl
  simp only [pairTrace,e,Prod.mk.injEq,true_and]
  exact (r₂ _ hw).trans ((congrArg _ (h b).2).trans (r₂ _ family.2.2).symm)

/-- All deterministic readers of the two replies fail on some world.
The first question is fixed and the second is an arbitrary function of the
first answer. A fixed script is a constant function. -/
theorem two_insufficient {q : Query} (hq : legal q) {f : Reply → Query}
    (hf : legal (f (first none q))) (read : Reply × Reply → Rows) :
    ¬ ∀ w ∈ worlds, read (pairTrace q f w) = full w := by
  obtain ⟨l,hl,h⟩ := collision hq hf
  have hw := (mem l false).mpr hl
  intro ok
  exact full_distinct _ _ hw family.2.2 (by simp)
    ((ok _ hw).symm.trans ((congrArg read (h false)).trans (ok _ family.2.2)))

abbrev Triple := Reply × Reply × Reply

def squares (w : World) : Triple := (answer w one,answer w high,answer w third)

def identifyThree (t : Triple) : Option World :=
  worlds.find? (fun w => squares w == t)

/-- A fixed legal script recovers every key, binary included.
An outer none would denote a failure to identify. -/
theorem three_sufficient :
    bits one ∧ bits high ∧ bits third ∧
      ∀ w ∈ worlds, identifyThree (squares w) = some w := by
  have correct : worlds.all (fun w => identifyThree (squares w) == some w) = true := by decide
  exact ⟨by unfold bits; decide, by unfold bits; decide, by unfold bits; decide,
    fun w hw => beq_iff_eq.mp (List.all_eq_true.mp correct w hw)⟩

theorem three_products (w : World) (hw : w ∈ worlds) :
    identifyThree (product w one one,product w high high,product w third third) = some w := by
  obtain ⟨ha,hb,hc,ok⟩ := three_sufficient
  rw [square_reply ha hw,square_reply hb hw,square_reply hc hw]
  exact ok w hw

#print axioms bijection
#print axioms sum_iff
#print axioms row_iff
#print axioms no_row_iff
#print axioms all_reductions
#print axioms reduction
#print axioms square_reply
#print axioms two_misses
#print axioms collision
#print axioms two_insufficient
#print axioms three_sufficient
#print axioms three_products
end Platonic.Minimum
