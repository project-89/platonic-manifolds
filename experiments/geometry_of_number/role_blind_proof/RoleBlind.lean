/-!
Disjoint union as a relation with the product role erased. The observer sees
anonymous events. Binary signatures appear only in the proof. No injective
coding or full table of events is assumed to be learned by the observer.
-/

namespace Platonic.RoleBlind

variable {I S : Type}

abbrev Bits (I : Type) := I → Bool

/-- Zero parity is symmetric in the three members. -/
def Even (a b c : Bits I) : Prop := ∀ i, (a i ^^ b i) = c i

/-- Disjoint union, with c designated as the result. -/
def Join (a b c : Bits I) : Prop :=
  ∀ i, (a i && b i) = false ∧ (a i || b i) = c i

/-- The unordered event with all three possible choices of result. -/
def Event (a b c : Bits I) : Prop := Join a b c ∨ Join b c a ∨ Join c a b

theorem event_even {a b c : Bits I} (h : Event a b c) : Even a b c := by
  have bits : ∀ p q r : Bool,
      (((p && q) = false ∧ (p || q) = r) ∨
       ((q && r) = false ∧ (q || r) = p) ∨
       ((r && p) = false ∧ (r || p) = q)) → (p ^^ q) = r := by decide
  intro i
  apply bits
  rcases h with h | h | h
  · exact .inl (h i)
  · exact .inr (.inl (h i))
  · exact .inr (.inr (h i))

/-- Each inner signature occurs exactly twice and cancels. -/
theorem cancel {a b c x y z : Bits I}
    (h₁ : Even a x y) (h₂ : Even b x z) (h₃ : Even c y z) : Even a b c := by
  have bits : ∀ p q r i j k : Bool,
      (p ^^ i) = j → (q ^^ i) = k → (r ^^ j) = k → (p ^^ q) = r := by decide
  exact fun i => bits _ _ _ _ _ _ (h₁ i) (h₂ i) (h₃ i)

/-- The three visible events determine the third member for a pair *known*
to extend to a true event. The true relation may include held-out events. -/
theorem witness_forces (F : S → Bits I) (inj : Function.Injective F)
    (T : S → S → S → Prop)
    (even : ∀ p q r, T p q r → Even (F p) (F q) (F r))
    {a b c d x y z : S} (h₁ : T a x y) (h₂ : T b x z) (h₃ : T c y z)
    (known : T a b d) : c = d := by
  have h := cancel (even _ _ _ h₁) (even _ _ _ h₂) (even _ _ _ h₃)
  apply inj
  funext i
  exact (h i).symm.trans (even _ _ _ known i)

/-- The disjoint-union instance. No numerical labels enter the observation. -/
theorem completion (F : S → Bits I) (inj : Function.Injective F)
    {a b c d x y z : S} (h₁ : Event (F a) (F x) (F y))
    (h₂ : Event (F b) (F x) (F z)) (h₃ : Event (F c) (F y) (F z))
    (known : Event (F a) (F b) (F d)) : c = d :=
  witness_forces F inj (fun p q r => Event (F p) (F q) (F r))
    (fun _ _ _ => event_even) h₁ h₂ h₃ known

/-- A witness need not certify that a pair belongs to *any* event.
The three singletons x,y,z and the three doubletons a,b,c are distinct.
The latter intersect pairwise without containment. -/
theorem invalid_pair :
    ∃ a b c x y z : Bits (Fin 3),
      [a,b,c,x,y,z].Nodup ∧
      (∀ v ∈ [a,b,c,x,y,z], ∃ i, v i = true) ∧
      Event a x y ∧ Event b x z ∧ Event c y z ∧ ¬ ∃ d, Event a b d := by
  let x : Bits (Fin 3) := fun i => decide (i = 0)
  let y : Bits (Fin 3) := fun i => decide (i = 1)
  let z : Bits (Fin 3) := fun i => decide (i = 2)
  let a : Bits (Fin 3) := fun i => x i || y i
  let b : Bits (Fin 3) := fun i => x i || z i
  let c : Bits (Fin 3) := fun i => y i || z i
  refine ⟨a,b,c,x,y,z,?_,?_,Or.inr (Or.inl ?_),Or.inr (Or.inl ?_),Or.inr (Or.inl ?_),?_⟩
  · let repr := fun v : Bits (Fin 3) => (v 0, v 1, v 2)
    apply List.Pairwise.of_map (S := (· ≠ ·)) repr (fun _ _ h e => h (congrArg repr e))
    change ([repr a, repr b, repr c, repr x, repr y, repr z]).Nodup
    unfold repr a b c x y z
    decide
  · intro v hv
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl
    all_goals try exact ⟨0, rfl⟩
    all_goals try exact ⟨1, rfl⟩
    exact ⟨2, rfl⟩
  · unfold Join a x y
    decide
  · unfold Join b x z
    decide
  · unfold Join c y z
    decide
  · rintro ⟨d,h | h | h⟩
    · exact Bool.noConfusion (h 0).1
    · exact Bool.noConfusion (h 2).2
    · have hh := (h 1).2
      simp [a,b,x,y,z] at hh

/-! ## Changing the root

The symbols are nonempty sides of cuts on I. A chosen root is excluded
from each representative. Moving the root changes the representatives
of some cuts. It leaves the entire unoriented relation invariant.
-/

def Site (r : I) (a : Bits I) : Prop := a r = false ∧ ∃ i, a i = true

def move (s : I) (a : Bits I) : Bits I := fun i => a i ^^ a s

theorem move_site {r : I} (s : I) {a : Bits I} (ha : Site r a) : Site s (move s a) := by
  constructor
  · exact Bool.xor_self _
  · obtain ⟨i, hi⟩ := ha.2
    cases h : a s with
    | false => exact ⟨i, by simp [move,h,hi]⟩
    | true => exact ⟨r, by simp [move,h,ha.1]⟩

theorem move_back {r : I} (s : I) {a : Bits I} (ha : Site r a) :
    move r (move s a) = a := by
  funext i
  simp [move,ha.1]

/-- The full carrier at either root can serve as the common anonymous labels. -/
theorem move_bijection (r s : I) :
    (∀ a, Site r a → Site s (move s a) ∧ move r (move s a) = a) ∧
    (∀ b, Site s b → Site r (move r b) ∧ move s (move r b) = b) :=
  ⟨fun _ ha => ⟨move_site s ha, move_back s ha⟩, fun _ hb => ⟨move_site r hb, move_back r hb⟩⟩

/-- In a disjoint union, the root belongs to the first input, the second
input or neither. Respectively the first, second or old third site becomes
the result. -/
theorem role_law (s : I) {a b c : Bits I} (h : Join a b c) :
    (a s = true → Join (move s b) (move s c) (move s a)) ∧
    (b s = true → Join (move s c) (move s a) (move s b)) ∧
    (c s = false → Join (move s a) (move s b) (move s c)) := by
  have bits : ∀ u v w p q t : Bool,
      (u && v) = false ∧ (u || v) = w → (p && q) = false ∧ (p || q) = t →
      (u = true → ((q ^^ v) && (t ^^ w)) = false ∧ ((q ^^ v) || (t ^^ w)) = (p ^^ u)) ∧
      (v = true → ((t ^^ w) && (p ^^ u)) = false ∧ ((t ^^ w) || (p ^^ u)) = (q ^^ v)) ∧
      (w = false → ((p ^^ u) && (q ^^ v)) = false ∧ ((p ^^ u) || (q ^^ v)) = (t ^^ w)) := by
    decide
  have step := fun i => bits _ _ _ _ _ _ (h s) (h i)
  exact ⟨fun e i => (step i).1 e, fun e i => (step i).2.1 e, fun e i => (step i).2.2 e⟩

theorem join_moves (s : I) {a b c : Bits I} (h : Join a b c) :
    Event (move s a) (move s b) (move s c) := by
  obtain ⟨left,right,old⟩ := role_law s h
  cases ha : a s with
  | true => exact .inr (.inl (left ha))
  | false =>
    cases hb : b s with
    | true => exact .inr (.inr (right hb))
    | false => exact .inl (old (by rw [← (h s).2,ha,hb]; rfl))

theorem event_moves (s : I) {a b c : Bits I} (h : Event a b c) :
    Event (move s a) (move s b) (move s c) := by
  rcases h with h | h | h
  · exact join_moves s h
  · rcases join_moves s h with h | h | h
    · exact .inr (.inl h)
    · exact .inr (.inr h)
    · exact .inl h
  · rcases join_moves s h with h | h | h
    · exact .inr (.inr h)
    · exact .inl h
    · exact .inr (.inl h)

theorem event_iff {r : I} (s : I) {a b c : Bits I} (ha : Site r a) (hb : Site r b)
    (hc : Site r c) : Event (move s a) (move s b) (move s c) ↔ Event a b c := by
  refine ⟨fun h => ?_, event_moves s⟩
  have back := event_moves r h
  rwa [move_back s ha, move_back s hb, move_back s hc] at back

/-- One common set of visible symbols indexed by original representatives.
The root used to interpret the cut remains hidden. -/
abbrev Label (r : I) := {a : Bits I // Site r a}

def view (r s : I) (a b c : Label r) : Prop :=
  Event (move s a.val) (move s b.val) (move s c.val)

theorem same_view (r s t : I) : view r s = view r t := by
  funext a b c
  apply propext
  exact (event_iff s a.property b.property c.property).trans
    (event_iff t a.property b.property c.property).symm

theorem unique_role {r : I} {a b c : Bits I} (ha : Site r a) (hb : Site r b)
    (h : Join a b c) : ¬ Join b c a ∧ ¬ Join c a b := by
  obtain ⟨i, hi⟩ := ha.2
  obtain ⟨j, hj⟩ := hb.2
  constructor
  · intro bad
    have hc : c j = true := by simp [← (h j).2, hj]
    have e := (bad j).1
    simp [hc,hj] at e
  · intro bad
    have hc : c i = true := by simp [← (h i).2, hi]
    have e := (bad i).1
    simp [hc,hi] at e

/-- Every genuine event admits all three possible results, across whole
tables with the same view. Each choice has a unique result within its world. -/
theorem three_roles {r : I} (a b c : Label r) (h : Join a.val b.val c.val) :
    ∃ s t : I, view r r = view r s ∧ view r r = view r t ∧
      Join (move r a.val) (move r b.val) (move r c.val) ∧
      Join (move s b.val) (move s c.val) (move s a.val) ∧
      Join (move t c.val) (move t a.val) (move t b.val) := by
  obtain ⟨s,hs⟩ := a.property.2
  obtain ⟨t,ht⟩ := b.property.2
  exact ⟨s,t,same_view r r s,same_view r r t,(role_law r h).2.2 c.property.1,
    (role_law s h).1 hs,(role_law t h).2.1 ht⟩

/-- No deterministic choice of role from the entire view and the same
query triple can be correct on all choices of hidden root. -/
theorem no_universal_reader {r : I} (a b c : Label r) (h : Join a.val b.val c.val)
    (read : (Label r → Label r → Label r → Prop) → Label r → Label r → Label r → Label r) :
    ¬ ∀ s : I,
      (Join (move s a.val) (move s b.val) (move s c.val) → read (view r s) a b c = c) ∧
      (Join (move s b.val) (move s c.val) (move s a.val) → read (view r s) a b c = a) ∧
      (Join (move s c.val) (move s a.val) (move s b.val) → read (view r s) a b c = b) := by
  intro good
  obtain ⟨s,_,hs,_,old,left,_⟩ := three_roles a b c h
  have e : c = a := ((good r).1 old).symm.trans (by rw [hs]; exact (good s).2.1 left)
  have hc : c.val = a.val := congrArg Subtype.val e
  obtain ⟨j,hj⟩ := b.property.2
  have hj' : a.val j = true := by rw [← hc, ← (h j).2, hj]; simp
  have bad := (h j).1
  simp [hj,hj'] at bad

end Platonic.RoleBlind

#print axioms Platonic.RoleBlind.event_even
#print axioms Platonic.RoleBlind.cancel
#print axioms Platonic.RoleBlind.witness_forces
#print axioms Platonic.RoleBlind.completion
#print axioms Platonic.RoleBlind.invalid_pair
#print axioms Platonic.RoleBlind.move_site
#print axioms Platonic.RoleBlind.move_back
#print axioms Platonic.RoleBlind.move_bijection
#print axioms Platonic.RoleBlind.role_law
#print axioms Platonic.RoleBlind.join_moves
#print axioms Platonic.RoleBlind.event_moves
#print axioms Platonic.RoleBlind.event_iff
#print axioms Platonic.RoleBlind.same_view
#print axioms Platonic.RoleBlind.unique_role
#print axioms Platonic.RoleBlind.three_roles
#print axioms Platonic.RoleBlind.no_universal_reader
