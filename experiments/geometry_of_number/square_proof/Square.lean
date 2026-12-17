import Packed

/-!
# One square question

Positive products are the full table on nonempty subsets of four ingredients,
with multiplication allowed only on disjoint supports. In a packed completion
two ingredients occupy low positions. The others occupy high positions.
-/

namespace Platonic.Square
open Platonic.Packed

def size (x : Slot) := x.1 + x.2.1 + x.2.2.1 + x.2.2.2

def slots : List Slot :=
  [(1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1),
   (1,1,0,0), (1,0,1,0), (1,0,0,1), (0,1,1,0), (0,1,0,1), (0,0,1,1),
   (1,1,1,0), (1,1,0,1), (1,0,1,1), (0,1,1,1), (1,1,1,1)]

def lows : List Slot :=
  [(1,1,0,0), (1,0,1,0), (1,0,0,1), (0,1,1,0), (0,1,0,1), (0,0,1,1)]

theorem inventory : slots.Nodup ∧ slots.length = 15 ∧ lows.Nodup ∧ lows.length = 6 ∧
    lows = slots.filter (fun x => size x == 2) := by decide

theorem slot_iff (x : Slot) : x ∈ slots ↔ bits x := by
  constructor
  · intro h
    simp only [slots, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
      unfold bits <;> decide
  · rcases x with ⟨a,b,c,d⟩
    simp only [bits]
    rintro ⟨ha,hb,hc,hd,h⟩
    have two (n : Nat) (hn : n < 2) : n = 0 ∨ n = 1 := by omega
    rcases two a ha with rfl|rfl <;> rcases two b hb with rfl|rfl <;>
      rcases two c hc with rfl|rfl <;> rcases two d hd with rfl|rfl <;>
      first | decide | omega

theorem low_iff (l : Slot) : l ∈ lows ↔ bits l ∧ size l = 2 := by
  rw [inventory.2.2.2.2, List.mem_filter, slot_iff, beq_iff_eq]

/-- The visible indecomposables can be found by checking for an observed decomposition. -/
theorem primitive_iff (x : Slot) (hx : bits x) : generator bitRow x ↔ size x = 1 := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hne
    apply h.2
    by_cases a : x.1 = 1
    · refine ⟨(1,0,0,0), (0,x.2), ?_⟩
      simp only [bitRow, bits, size] at *
      omega
    by_cases b : x.2.1 = 1
    · refine ⟨(0,1,0,0), (0,0,x.2.2), ?_⟩
      simp only [bitRow, bits, size] at *
      omega
    refine ⟨(0,0,1,0), (0,0,0,1), ?_⟩
    simp only [bitRow, bits, size] at *
    omega
  · intro h
    refine ⟨hx, ?_⟩
    rintro ⟨u,v,r⟩
    simp only [bitRow, bits, size] at *
    omega

theorem binary_absent (x : Slot) : ¬ ∃ z, bitRow x x z := by
  rintro ⟨z,h⟩
  simp only [bitRow,bits] at h
  omega

/-- Positions two and four are the high bits of the original packing. -/
theorem packed_square (x : Slot) (hx : bits x) :
    (∃ z, packedRow x x z) ↔ x.2.1 = 0 ∧ x.2.2.2 = 0 := by
  constructor
  · rintro ⟨z,h⟩
    simp only [packedRow, bits, pack] at h
    omega
  · intro h
    refine ⟨(0,x.1,0,x.2.2.1), ?_⟩
    simp only [packedRow, bits, pack] at *
    omega

/-- Each low pair has a representative involution sending it to positions one and three. -/
def arrange (l x : Slot) : Slot :=
  let (a,b,c,d) := x
  match l with
  | (1,1,0,0) => (a,c,b,d)
  | (1,0,1,0) => (a,b,c,d)
  | (1,0,0,1) => (a,b,d,c)
  | (0,1,1,0) => (b,a,c,d)
  | (0,1,0,1) => (b,a,d,c)
  | (0,0,1,1) => (d,b,c,a)
  | _ => x

def completion (l : Slot) : Rows := fun x y z =>
  packedRow (arrange l x) (arrange l y) (arrange l z)

def fits (l x : Slot) : Bool :=
  decide (x.1 ≤ l.1 ∧ x.2.1 ≤ l.2.1 ∧ x.2.2.1 ≤ l.2.2.1 ∧ x.2.2.2 ≤ l.2.2.2)

theorem arrangement (l : Slot) (hl : l ∈ lows) (x : Slot) (hx : bits x) :
    bits (arrange l x) ∧ arrange l (arrange l x) = x ∧
    (((arrange l x).2.1 = 0 ∧ (arrange l x).2.2.2 = 0) ↔ fits l x = true) := by
  rcases x with ⟨a,b,c,d⟩
  simp only [lows, List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl|rfl|rfl|rfl|rfl|rfl <;>
    refine ⟨?_, rfl, ?_⟩ <;> simp only [arrange, fits, bits, decide_eq_true_eq] at * <;> omega

theorem permutes_rows (l : Slot) (hl : l ∈ lows) {x y z : Slot} (h : bitRow x y z) :
    bitRow (arrange l x) (arrange l y) (arrange l z) := by
  rcases x with ⟨a,b,c,d⟩
  rcases y with ⟨e,f,g,i⟩
  rcases z with ⟨p,q,r,s⟩
  simp only [lows, List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl|rfl|rfl|rfl|rfl|rfl <;>
    simp only [arrange, bitRow, bits] at * <;> omega

theorem all_preserve (l : Slot) (hl : l ∈ lows) : compatible bitRow (completion l) := by
  intro x y z h
  exact preserves_rows _ _ _ (permutes_rows l hl h)

theorem square_iff (l : Slot) (hl : l ∈ lows) (x : Slot) (hx : bits x) :
    (∃ z, completion l x x z) ↔ fits l x = true := by
  obtain ⟨h,_,hf⟩ := arrangement l hl x hx
  rw [← hf, ← packed_square _ h]
  constructor
  · rintro ⟨z,hz⟩
    exact ⟨arrange l z,hz⟩
  · rintro ⟨z,hz⟩
    refine ⟨arrange l z, ?_⟩
    unfold completion
    rw [(arrangement l hl z hz.2.2.1).2.1]
    exact hz

/-- Swap the two high bits to represent the other pairing for the same low positions. -/
def swapHigh (x : Slot) : Slot := (x.1, x.2.2.2, x.2.2.1, x.2.1)

def other (l : Slot) : Rows := fun x y z =>
  packedRow (swapHigh (arrange l x)) (swapHigh (arrange l y)) (swapHigh (arrange l z))

theorem high_swap (x : Slot) (hx : bits x) :
    bits (swapHigh x) ∧ swapHigh (swapHigh x) = x := by
  refine ⟨?_, rfl⟩
  simp only [bits, swapHigh] at *
  omega

theorem other_preserves (l : Slot) (hl : l ∈ lows) : compatible bitRow (other l) := by
  intro x y z h
  apply preserves_rows
  have rearranged := permutes_rows l hl h
  clear h hl
  generalize arrange l x = a, arrange l y = b, arrange l z = c at *
  simp only [bitRow, bits, swapHigh] at *
  omega

theorem other_square_iff (l : Slot) (hl : l ∈ lows) (x : Slot) (hx : bits x) :
    (∃ z, other l x x z) ↔ fits l x = true := by
  obtain ⟨h,_,hf⟩ := arrangement l hl x hx
  have swap := packed_square (swapHigh (arrange l x)) (high_swap _ h).1
  simp only [swapHigh] at swap
  rw [← hf, And.comm, ← swap]
  constructor
  · rintro ⟨z,hz⟩
    exact ⟨swapHigh (arrange l z),hz⟩
  · rintro ⟨z,hz⟩
    obtain ⟨hb,hs⟩ := high_swap z hz.2.2.1
    refine ⟨arrange l (swapHigh z), ?_⟩
    unfold other
    rw [(arrangement l hl _ hb).2.1, hs]
    exact hz

/-- Number of possible low pairs for which a fixed query gives a product. -/
def hits (x : Slot) : Nat := lows.countP (fun l => fits l x)

/-- All packed low choices are possible for the same positive view.
A query can use the entire view but has no input identifying its completion. -/
theorem hits_by_size (x : Slot) (hx : bits x) :
    hits x = if size x = 1 then 3 else if size x = 2 then 1 else 0 := by
  have h : slots.all (fun y =>
      decide (hits y = if size y = 1 then 3 else if size y = 2 then 1 else 0)) = true := by
    decide
  exact of_decide_eq_true ((List.all_eq_true.mp h) x ((slot_iff x).mpr hx))

/-- A partial view suffices when each nonsingleton still occurs as an output. -/
theorem optimal_query (view : Rows) (hv : compatible view bitRow)
    (cover : ∀ x, bits x → 1 < size x → ∃ a b, view a b x)
    (choose : Rows → Slot) (hx : bits (choose view)) :
    hits (choose view) ≤ 3 ∧
    (hits (choose view) = 3 ↔ generator view (choose view)) := by
  have h : generator view (choose view) ↔ size (choose view) = 1 := by
    constructor
    · intro g
      have hp : 0 < size (choose view) := hx.2.2.2.2
      have hn : ¬ 1 < size (choose view) := fun k => g.2 (cover _ hx k)
      omega
    · intro hs
      refine ⟨hx, ?_⟩
      rintro ⟨a,b,r⟩
      exact ((primitive_iff _ hx).mpr hs).2 ⟨a,b,hv _ _ _ r⟩
  rw [hits_by_size _ hx, h]
  by_cases h₁ : size (choose view) = 1
  · simp [h₁]
  · by_cases h₂ : size (choose view) = 2 <;> simp [h₁, h₂]

/-- A less frequent positive reply to a two-ingredient query identifies the low pair. -/
theorem pair_identifies_lows (l : Slot) (hl : l ∈ lows) (x : Slot) (hx : bits x)
    (hs : size x = 2) :
    ((∃ z, completion l x x z) ∨ (∃ z, other l x x z)) ↔ l = x := by
  rw [square_iff l hl x hx, other_square_iff l hl x hx, or_self]
  have h := ((low_iff _).mp hl).2
  rcases l with ⟨a,b,c,d⟩
  rcases x with ⟨e,f,g,i⟩
  simp only [fits, decide_eq_true_eq, Prod.mk.injEq, size] at *
  omega

/-- Three of fifteen possible questions work for each fixed packed inventory. -/
theorem uniform_queries (l : Slot) (hl : l ∈ lows) : slots.countP (fits l) = 3 := by
  have h : lows.all (fun p => decide (slots.countP (fits p) = 3)) = true := by decide
  exact of_decide_eq_true ((List.all_eq_true.mp h) l hl)

/-- Every query can receive exactly the same certified negative reply in both families. -/
theorem shared_absence (x : Slot) (hx : bits x) :
    (¬ ∃ z, bitRow x x z) ∧
      ∃ l ∈ lows, compatible bitRow (completion l) ∧ ¬ ∃ z, completion l x x z := by
  have h : slots.all (fun y => lows.any (fun p => !(fits p y))) = true := by decide
  obtain ⟨l,hl,ha⟩ := List.any_eq_true.mp (List.all_eq_true.mp h x ((slot_iff x).mpr hx))
  refine ⟨binary_absent x, l, hl, all_preserve l hl, ?_⟩
  rw [square_iff l hl x hx]
  simpa using ha

/-- A certified negative says that the queried square is absent from the full table. -/
def reply (full : Rows) (x : Slot) : Option Slot → Prop
  | none   => ¬ ∃ z, full x x z
  | some z => full x x z

/-- The reader sees the common positive products, its query and the certified reply.
True means the packed family. Any total reader must fail on at least one completion. -/
theorem no_certain_choice (view : Rows) (hv : compatible view bitRow)
    (choose : Rows → Slot) (hx : bits (choose view))
    (read : Rows → Slot → Option Slot → Bool) :
    ¬ ∀ ans, (reply bitRow (choose view) ans → read view (choose view) ans = false) ∧
      (∀ l ∈ lows, compatible view (completion l) →
        reply (completion l) (choose view) ans → read view (choose view) ans = true) := by
  intro correct
  obtain ⟨hb,l,hl,hc,hp⟩ := shared_absence (choose view) hx
  have b := (correct none).1 hb
  have p := (correct none).2 l hl (fun x y z h => hc x y z (hv x y z h)) hp
  rw [b] at p
  contradiction

/-- A concrete positive reply leaves the status of a different ingredient open. -/
theorem positive_ambiguous :
    let left := completion (1,0,1,0)
    let right := completion (1,0,0,1)
    compatible bitRow left ∧ compatible bitRow right ∧
    reply left one (some high) ∧ reply right one (some high) ∧
    generator left (0,0,1,0) ∧ ¬ generator right (0,0,1,0) := by
  refine ⟨all_preserve _ (by decide), all_preserve _ (by decide), carry.1, carry.1,
    ⟨by unfold bits; decide, ?_⟩, ?_⟩
  · rintro ⟨x,y,h⟩
    simp only [completion, arrange, packedRow, bits, pack] at h
    omega
  · intro h
    apply h.2
    refine ⟨(0,0,0,1),(0,0,0,1), ?_⟩
    unfold completion packedRow bits
    decide

#print axioms inventory
#print axioms slot_iff
#print axioms low_iff
#print axioms primitive_iff
#print axioms binary_absent
#print axioms packed_square
#print axioms arrangement
#print axioms permutes_rows
#print axioms all_preserve
#print axioms square_iff
#print axioms high_swap
#print axioms other_preserves
#print axioms other_square_iff
#print axioms hits_by_size
#print axioms optimal_query
#print axioms pair_identifies_lows
#print axioms uniform_queries
#print axioms shared_absence
#print axioms no_certain_choice
#print axioms positive_ambiguous

end Platonic.Square
