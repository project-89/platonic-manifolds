import RoleBlind

/-!
Post hoc companion to R-X1. The previous parity argument determines an
answer whenever a witness exists. For every genuinely incompatible pair,
a witness exists in the full nonempty Boolean box.
-/

namespace Platonic.Overcompletion

open RoleBlind

variable {I : Type}

def Present (a : Bits I) : Prop := ∃ i, a i = true

def common (a b : Bits I) : Bits I := fun i => a i && b i
def only (a b : Bits I) : Bits I := fun i => a i && !b i
def delta (a b : Bits I) : Bits I := fun i => a i ^^ b i

/-- There is an overlap and a private ingredient on each side. -/
def Cross (a b : Bits I) : Prop :=
  (∃ i, a i = true ∧ b i = true) ∧
  (∃ j, a j = true ∧ b j = false) ∧
  (∃ k, a k = false ∧ b k = true)

/-- Neither input nor any allowed third site is a union of the other two. -/
def Invalid (a b : Bits I) : Prop := ¬ ∃ c, Present c ∧ Event a b c

/-- Abstract proposal from a visible relation T. The six labels must be
distinct members of the full alphabet of nonempty supports. -/
def Proposes (T : Bits I → Bits I → Bits I → Prop) (a b c : Bits I) : Prop :=
  ∃ x y z, [a,b,c,x,y,z].Nodup ∧ (∀ v ∈ [a,b,c,x,y,z], Present v) ∧
    T a x y ∧ T b x z ∧ T c y z

theorem cross_invalid {a b : Bits I} (h : Cross a b) : Invalid a b := by
  obtain ⟨⟨i,ai,bi⟩,⟨j,aj,bj⟩,⟨k,ak,bk⟩⟩ := h
  rintro ⟨_,_,e | e | e⟩
  · have f := (e i).1
    simp [ai,bi] at f
  · have f := (e k).2
    simp [ak,bk] at f
  · have f := (e j).2
    simp [aj,bj] at f

/-- Distinct inputs ensure that any event would have a nonempty third site. -/
theorem other_present {a b c : Bits I} (hne : a ≠ b) (e : Event a b c) : Present c := by
  apply Classical.byContradiction
  intro empty
  apply hne
  funext i
  have bits : ∀ p q r : Bool, (p ^^ q) = r → ¬r = true → p = q := by decide
  exact bits _ _ _ (event_even e i) (fun h => empty ⟨i,h⟩)

/-- Disjointness or either containment would provide a valid event. -/
theorem invalid_cross {a b : Bits I} (hne : a ≠ b) (bad : Invalid a b) : Cross a b := by
  have block : ¬ Event a b (delta a b) := fun e => bad ⟨_,other_present hne e,e⟩
  refine ⟨?_,?_,?_⟩
  · apply Classical.byContradiction
    intro h
    apply block
    left
    have bits : ∀ p q : Bool, ¬(p = true ∧ q = true) →
        (p && q) = false ∧ (p || q) = (p ^^ q) := by decide
    exact fun i => bits _ _ (fun hit => h ⟨i,hit⟩)
  · apply Classical.byContradiction
    intro h
    apply block
    right; right
    have bits : ∀ p q : Bool, ¬(p = true ∧ q = false) →
        ((p ^^ q) && p) = false ∧ ((p ^^ q) || p) = q := by decide
    exact fun i => bits _ _ (fun hit => h ⟨i,hit⟩)
  · apply Classical.byContradiction
    intro h
    apply block
    right; left
    have bits : ∀ p q : Bool, ¬(p = false ∧ q = true) →
        (q && (p ^^ q)) = false ∧ (q || (p ^^ q)) = p := by decide
    exact fun i => bits _ _ (fun hit => h ⟨i,hit⟩)

/-- The overlap and the two private parts give three disjoint unions. -/
theorem decomposition (a b : Bits I) :
    Join (common a b) (only a b) a ∧
    Join (common a b) (only b a) b ∧
    Join (only a b) (only b a) (delta a b) := by
  have bits : ∀ p q : Bool,
      (((p && q) && (p && !q)) = false ∧ ((p && q) || (p && !q)) = p) ∧
      (((p && q) && (q && !p)) = false ∧ ((p && q) || (q && !p)) = q) ∧
      (((p && !q) && (q && !p)) = false ∧ ((p && !q) || (q && !p)) = (p ^^ q)) := by
    decide
  exact ⟨fun i => (bits (a i) (b i)).1, fun i => (bits (a i) (b i)).2.1,
    fun i => (bits (a i) (b i)).2.2⟩

/-- Restricted to one coordinate from each nonempty region the six sites
have different, nonzero three-bit signatures. -/
theorem six_sites {a b : Bits I} (h : Cross a b) :
    [a,b,delta a b,common a b,only a b,only b a].Nodup ∧
    ∀ v ∈ [a,b,delta a b,common a b,only a b,only b a], Present v := by
  obtain ⟨⟨i,ai,bi⟩,⟨j,aj,bj⟩,⟨k,ak,bk⟩⟩ := h
  let repr := fun v : Bits I => (v i, v j, v k)
  constructor
  · apply List.Pairwise.of_map (S := (· ≠ ·)) repr (fun _ _ h e => h (congrArg repr e))
    simp only [List.map_cons, List.map_nil, repr, delta, common, only, ai, bi, aj, bj, ak, bk]
    decide
  · intro v hv
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨i,ai⟩
    · exact ⟨i,bi⟩
    · exact ⟨j, by simp [delta,aj,bj]⟩
    · exact ⟨i, by simp [common,ai,bi]⟩
    · exact ⟨j, by simp [only,aj,bj]⟩
    · exact ⟨k, by simp [only,ak,bk]⟩

/-- The canonical witness already exists whenever these three rows survive. -/
theorem canonical {a b : Bits I} (h : Cross a b) {T : Bits I → Bits I → Bits I → Prop}
    (first : T a (common a b) (only a b))
    (second : T b (common a b) (only b a))
    (third : T (delta a b) (only a b) (only b a)) :
    Proposes T a b (delta a b) :=
  ⟨common a b, only a b, only b a, (six_sites h).1, (six_sites h).2, first, second, third⟩

/-- Independent of extendibility or the availability of the canonical witness.
Every proposal from true rows is the symmetric difference. -/
theorem only_candidate {a b c : Bits I} {T : Bits I → Bits I → Bits I → Prop}
    (truth : ∀ p q r, T p q r → Event p q r) (h : Proposes T a b c) :
    c = delta a b := by
  obtain ⟨_,_,_,_,_,e₁,e₂,e₃⟩ := h
  have parity := cancel (event_even (truth _ _ _ e₁))
    (event_even (truth _ _ _ e₂)) (event_even (truth _ _ _ e₃))
  exact funext (fun i => (parity i).symm)

/-- A complete table of genuine events always proposes a unique wrong
answer for any distinct pair with no allowable extension. -/
theorem overcompletion {a b : Bits I} (hne : a ≠ b) (bad : Invalid a b) :
    Proposes Event a b (delta a b) ∧
    (∀ c, Proposes Event a b c → c = delta a b) ∧ ¬ Event a b (delta a b) := by
  obtain ⟨e₁,e₂,e₃⟩ := decomposition a b
  refine ⟨canonical (invalid_cross hne bad) (.inr (.inl e₁)) (.inr (.inl e₂))
    (.inr (.inl e₃)), ?_, ?_⟩
  · exact fun _ h => only_candidate (fun _ _ _ e => e) h
  · exact fun e => bad ⟨_,other_present hne e,e⟩

end Platonic.Overcompletion

#print axioms Platonic.Overcompletion.cross_invalid
#print axioms Platonic.Overcompletion.other_present
#print axioms Platonic.Overcompletion.invalid_cross
#print axioms Platonic.Overcompletion.decomposition
#print axioms Platonic.Overcompletion.six_sites
#print axioms Platonic.Overcompletion.canonical
#print axioms Platonic.Overcompletion.only_candidate
#print axioms Platonic.Overcompletion.overcompletion
