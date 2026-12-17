import Square

/-!
# What can be identified with two square queries?

Fix the visible positive products and their labels throughout. There is one
binary inventory and there are twelve packed inventories. Each square returns
its product label or certified absence in the complete finite box.
-/

namespace Platonic.AdaptiveSquare
open Platonic.Packed Platonic.Square

abbrev World := Option (Slot × Bool)
abbrev Reply := Option Slot
abbrev Follow := Reply → Slot

/-- The binary box, then both high-bit matchings for each low pair. -/
def worlds : List World :=
  none :: lows.flatMap (fun l => [some (l,false), some (l,true)])

def full : World → Rows
  | none => bitRow
  | some (l,false) => completion l
  | some (l,true) => other l

/-- In arranged coordinates, doubling sends each low bit to its own high bit. -/
def answer (w : World) (x : Slot) : Reply :=
  match w with
  | none => none
  | some (l,b) =>
    if fits l x then
      let u := arrange l x
      let v : Slot := (0,u.1,0,u.2.2.1)
      some (arrange l (if b then swapHigh v else v))
    else none

def trace (x : Slot) (f : Follow) (w : World) : Reply × Reply :=
  let a := answer w x
  (a,answer w (f a))

/-- A unique compatible world permits a safe commitment to the full inventory. -/
def uniqueKey (x : Slot) (f : Follow) (w : World) : Bool :=
  worlds.all (fun v => v == w || trace x f v != trace x f w)

def count (x : Slot) (f : Follow) := worlds.countP (uniqueKey x f)

/-- If the first reply is absent, a follow-up policy has one fixed second
question on that entire branch. Grant it every positive first reply for free. -/
def grant (x y : Slot) (w : World) : Bool :=
  (answer w x).isSome || uniqueKey x (fun _ => y) w

def checked (x y : Slot) : Bool :=
  decide (count x (fun _ => y) ≤ 6) &&
  decide (worlds.countP (grant x y) ≤ 8) &&
  !(grant x y none)


theorem family : worlds.Nodup ∧ worlds.length = 13 ∧ none ∈ worlds := by decide

theorem mem (l : Slot) (b : Bool) : some (l,b) ∈ worlds ↔ l ∈ lows := by
  cases b <;> simp [worlds]

theorem agrees (w : World) (hw : w ∈ worlds) : compatible bitRow (full w) := by
  rcases w with _|⟨l,b⟩
  · exact fun _ _ _ h => h
  · have hl := (mem l b).mp hw
    cases b
    · exact all_preserve l hl
    · exact other_preserves l hl

def doubleLow (u : Slot) : Slot := (0,u.1,0,u.2.2.1)

/-- Both matchings return exactly the high partner(s) of the low input. -/
theorem both_answers (l : Slot) (hl : l ∈ lows) (x : Slot) (hx : bits x)
    (hit : fits l x = true) :
    completion l x x (arrange l (doubleLow (arrange l x))) ∧
    other l x x (arrange l (swapHigh (doubleLow (arrange l x)))) := by
  obtain ⟨hu,_,hf⟩ := arrangement l hl x hx
  obtain ⟨ha,hb⟩ := hf.mpr hit
  have row : packedRow (arrange l x) (arrange l x) (doubleLow (arrange l x)) := by
    simp only [packedRow,bits,doubleLow,pack] at *
    omega
  have fixed : swapHigh (arrange l x) = arrange l x := by
    unfold swapHigh
    rw [ha, hb]
    exact Prod.ext rfl (Prod.ext ha.symm (Prod.ext rfl hb.symm))
  obtain ⟨hs,invol⟩ := high_swap _ row.2.2.1
  unfold completion other
  rw [(arrangement l hl _ row.2.2.1).2.1, (arrangement l hl _ hs).2.1, invol, fixed]
  exact ⟨row,row⟩

theorem answer_sound (w : World) (hw : w ∈ worlds) (x : Slot) (hx : bits x) :
    reply (full w) x (answer w x) := by
  rcases w with _|⟨l,b⟩
  · exact binary_absent x
  · have hl := (mem l b).mp hw
    by_cases h : fits l x = true
    · obtain ⟨oneRow, twoRow⟩ := both_answers l hl x hx h
      cases b <;> simp only [answer, h, if_true, Bool.false_eq_true, if_false, reply, full]
      · exact oneRow
      · exact twoRow
    · cases b <;> simp only [answer, h, reply, full]
      · exact fun r => h ((square_iff l hl x hx).mp r)
      · exact fun r => h ((other_square_iff l hl x hx).mp r)

theorem pinned_row {x a b : Slot} (ha : packedRow x x a) (hb : packedRow x x b) :
    a = b := by
  have hp : pack a = pack b :=
    Prod.ext (ha.2.2.2.1.symm.trans hb.2.2.2.1) (ha.2.2.2.2.symm.trans hb.2.2.2.2)
  have hu := congrArg unpack hp
  rwa [(bit_round_trip a ha.2.2.1).2,(bit_round_trip b hb.2.2.1).2] at hu

theorem square_unique {w : World} (hw : w ∈ worlds) {x a b : Slot}
    (ha : full w x x a) (hb : full w x x b) : a = b := by
  rcases w with _|⟨l,s⟩
  · exact (binary_absent x ⟨a,ha⟩).elim
  · have hl := (mem l s).mp hw
    have inj : ∀ u v, arrange l u = arrange l v → u = v := by
      rintro ⟨_,_,_,_⟩ ⟨_,_,_,_⟩
      simp only [lows,List.mem_cons,List.not_mem_nil,or_false] at hl
      rcases hl with rfl|rfl|rfl|rfl|rfl|rfl <;> simp [arrange] <;> grind
    apply inj
    cases s
    · exact pinned_row ha hb
    · exact congrArg swapHigh (pinned_row ha hb)

theorem exact_answer (w : World) (hw : w ∈ worlds) (x : Slot) (hx : bits x) (a : Reply) :
    reply (full w) x a ↔ answer w x = a := by
  have h := answer_sound w hw x hx
  constructor
  · intro r
    cases e : answer w x <;> rw [e] at h <;> cases a
    · rfl
    · exact (h ⟨_,r⟩).elim
    · exact (r ⟨_,h⟩).elim
    · exact congrArg some (square_unique hw h r)
  · intro e
    rwa [e] at h

/-- Different inventory keys always disagree on at least one square. -/
theorem distinct (u v : World) (hu : u ∈ worlds) (hv : v ∈ worlds) (hne : u ≠ v) :
    ∃ x, bits x ∧ answer u x ≠ answer v x := by
  have all : worlds.all (fun a => worlds.all fun b =>
    a == b || slots.any (fun x => answer a x != answer b x)) = true := by decide
  have someHit := (List.all_eq_true.mp ((List.all_eq_true.mp all) u hu)) v hv
  rw [Bool.or_eq_true,beq_iff_eq] at someHit
  obtain ⟨x,hx,hit⟩ := List.any_eq_true.mp (someHit.resolve_left hne)
  exact ⟨x,(slot_iff x).mp hx,bne_iff_ne.mp hit⟩

theorem full_distinct (u v : World) (hu : u ∈ worlds) (hv : v ∈ worlds) (hne : u ≠ v) :
    full u ≠ full v := by
  obtain ⟨x,hx,ne⟩ := distinct u v hu hv hne
  intro e
  have h := answer_sound u hu x hx
  rw [e] at h
  exact ne ((exact_answer v hv x hx _).mp h).symm

/-- A reader may abstain. A binary identification is some none. -/
abbrev Reader := Reply × Reply → Option World

def safe (x : Slot) (f : Follow) (r : Reader) : Prop :=
  ∀ w ∈ worlds, ∀ v, r (trace x f w) = some v → v = w

def issued (x : Slot) (f : Follow) (r : Reader) (w : World) : Bool :=
  (r (trace x f w)).isSome

def score (x : Slot) (f : Follow) (r : Reader) : Nat :=
  worlds.countP (issued x f r)

theorem unique_iff (x : Slot) (f : Follow) (w : World) :
    uniqueKey x f w = true ↔ ∀ v ∈ worlds, trace x f v = trace x f w → v = w := by
  simp only [uniqueKey,List.all_eq_true,Bool.or_eq_true,beq_iff_eq,bne_iff_ne]
  constructor
  · intro h v hv e
    exact (h v hv).resolve_right (fun k => k e)
  · intro h v hv
    by_cases e : trace x f v = trace x f w
    · exact .inl (h v hv e)
    · exact .inr e

theorem safe_unique {x : Slot} {f : Follow} {r : Reader} (hr : safe x f r)
    (w : World) (hw : w ∈ worlds) (h : issued x f r w = true) : uniqueKey x f w = true := by
  apply (unique_iff x f w).mpr
  intro v hv e
  cases ha : r (trace x f w) with
  | none => simp [issued,ha] at h
  | some a => exact (hr v hv a (e ▸ ha)).symm.trans (hr w hw a ha)

/-- Return a unique compatible inventory when possible. -/
def identify (x : Slot) (f : Follow) : Reader := fun t =>
  worlds.find? (fun w => trace x f w == t && uniqueKey x f w)

theorem identify_safe (x : Slot) (f : Follow) : safe x f (identify x f) := by
  intro w hw v h
  have hv := List.find?_some h
  rw [Bool.and_eq_true,beq_iff_eq] at hv
  exact ((unique_iff x f v).mp hv.2 w hw hv.1.symm).symm

theorem identify_count (x : Slot) (f : Follow) : score x f (identify x f) = count x f := by
  apply List.countP_congr
  intro w hw
  refine ⟨safe_unique (identify_safe x f) w hw, ?_⟩
  intro h
  unfold issued
  cases e : identify x f (trace x f w) with
  | none =>
    have bad := List.find?_eq_none.mp e w hw
    simp [h] at bad
  | some => rfl

theorem count_mono {p q : World → Bool} (l : List World)
    (h : ∀ w ∈ l, p w = true → q w = true) : l.countP p ≤ l.countP q := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih =>
    have ha := h a (by simp)
    have tail := ih (fun w hw => h w (List.mem_cons_of_mem _ hw))
    rw [List.countP_cons,List.countP_cons]
    by_cases a1 : p a = true
    · rw [if_pos a1,if_pos (ha a1)]
      omega
    · rw [if_neg a1]
      omega

theorem bound_count {x : Slot} {f : Follow} {r : Reader} (hr : safe x f r) :
    score x f r ≤ count x f :=
  count_mono worlds (safe_unique hr)

/-- All policies with the same action on an absence see exactly the same
transcript collisions on that branch. -/
theorem grant_bounds (x : Slot) (f : Follow) (w : World)
    (h : uniqueKey x f w = true) : grant x (f none) w = true := by
  rw [grant,Bool.or_eq_true]
  cases hw : answer w x with
  | some => exact .inl rfl
  | none =>
    right
    apply (unique_iff _ _ _).mpr
    intro v hv eq
    apply (unique_iff _ _ _).mp h v hv
    simp only [trace, Prod.mk.injEq] at eq
    simp only [trace, eq.1, hw, eq.2]

/- Kernel evaluation of the fixed-policy and positive-reply-grant bounds
over all fifteen by fifteen legal query pairs, including repeats. -/
set_option maxHeartbeats 10000000 in
theorem table : slots.all (fun x => slots.all (checked x)) = true := by decide

def third : Slot := (0,0,1,0)

def follow (a : Reply) : Slot := if a == some high then third else high

theorem achieved : count one (fun _ => high) = 6 ∧ count one follow = 8 := by decide

theorem table_at {x y : Slot} (hx : bits x) (hy : bits y) :
    count x (fun _ => y) ≤ 6 ∧
    worlds.countP (grant x y) ≤ 8 ∧ grant x y none = false := by
  have h := List.all_eq_true.mp (List.all_eq_true.mp table x ((slot_iff x).mpr hx))
    y ((slot_iff y).mpr hy)
  simp only [checked,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at h
  exact ⟨h.1.1,h.1.2,h.2⟩

theorem fixed_bound {x y : Slot} (hx : bits x) (hy : bits y) (r : Reader)
    (hr : safe x (fun _ => y) r) : score x (fun _ => y) r ≤ 6 :=
  Nat.le_trans (bound_count hr) (table_at hx hy).1

theorem adaptive_bound {x : Slot} (hx : bits x) (f : Follow) (hf : ∀ a, bits (f a))
    (r : Reader) (hr : safe x f r) : score x f r ≤ 8 := by
  apply Nat.le_trans (bound_count hr)
  exact Nat.le_trans (count_mono worlds (fun w _ => grant_bounds x f w))
    (table_at hx (hf none)).2.1

theorem no_binary {x : Slot} (hx : bits x) (f : Follow) (hf : ∀ a, bits (f a))
    (r : Reader) (hr : safe x f r) : r (trace x f none) = none := by
  cases e : r (trace x f none) with
  | none => rfl
  | some a =>
    have h : issued x f r none = true := by simp [issued,e]
    have no := (table_at hx (hf none)).2.2
    rw [grant_bounds x f none (safe_unique hr none family.2.2 h)] at no
    contradiction

/-- Both bounds are attained with the same first question. After a hit
A squared gives B, query C instead of B. In every other branch query B. -/
theorem sharp :
    bits one ∧ bits high ∧ (∀ a, bits (follow a)) ∧
    safe one (fun _ => high) (identify one (fun _ => high)) ∧
    safe one follow (identify one follow) ∧
    score one (fun _ => high) (identify one (fun _ => high)) = 6 ∧
    score one follow (identify one follow) = 8 := by
  refine ⟨?_, ?_, ?_, identify_safe _ _, identify_safe _ _, ?_⟩
  · unfold bits one
    decide
  · unfold bits high
    decide
  · intro a
    unfold follow
    split <;> unfold bits <;> decide
  · rw [identify_count,identify_count]
    exact achieved

#print axioms family
#print axioms mem
#print axioms agrees
#print axioms both_answers
#print axioms answer_sound
#print axioms pinned_row
#print axioms square_unique
#print axioms exact_answer
#print axioms distinct
#print axioms full_distinct
#print axioms unique_iff
#print axioms safe_unique
#print axioms identify_safe
#print axioms identify_count
#print axioms count_mono
#print axioms bound_count
#print axioms grant_bounds
#print axioms table
#print axioms achieved
#print axioms table_at
#print axioms fixed_bound
#print axioms adaptive_bound
#print axioms no_binary
#print axioms sharp
end Platonic.AdaptiveSquare
