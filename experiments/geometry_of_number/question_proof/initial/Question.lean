/-!
R-X3. One permitted reply, a separate target, no model of the sensor.
The four vertices are candidate laws. Each of the six edge questions
receives a yes precisely at its two endpoints. An ordinary group is
always allowed. A question with the same edge as the target is excluded.
-/

namespace Platonic.Question

section General
variable {History Reply : Type}

/-- The prior consists of all histories still consistent with the common transcript. -/
def Forecast (prior : History → Prop) (answer : History → Reply) (goal : History → Bool) :=
  ∃ read : Reply → Bool, ∀ i, prior i → read (answer i) = goal i

/-- A total safe reader exists exactly when the reply separates every
still possible pair of histories that differ on the prediction. -/
theorem forecast_iff (prior : History → Prop) (answer : History → Reply) (goal : History → Bool) :
    Forecast prior answer goal ↔
    ∀ i j, prior i → prior j → goal i ≠ goal j → answer i ≠ answer j := by
  constructor
  · rintro ⟨read, h⟩ i j hi hj diff same
    exact diff ((h i hi).symm.trans ((congrArg read same).trans (h j hj)))
  · intro sep
    classical
    refine ⟨fun r => if ∃ j, prior j ∧ answer j = r ∧ goal j = true then true else false, ?_⟩
    intro i hi
    dsimp only
    split
    · next h =>
        obtain ⟨j,hj,eq,yes⟩ := h
        exact yes.symm.trans (Classical.byContradiction (fun diff => sep j i hj hi diff eq))
    · next h =>
        cases e : goal i with
        | true => exact False.elim (h ⟨i,hi,rfl,e⟩)
        | false => rfl

theorem two_survivors (i j : History) (answer : History → Reply) (goal : History → Bool)
    (opposite : goal i ≠ goal j) :
    Forecast (fun k => k = i ∨ k = j) answer goal ↔ answer i ≠ answer j := by
  rw [forecast_iff]
  constructor
  · exact fun h => h i j (.inl rfl) (.inr rfl) opposite
  · intro diff
    rintro u v (rfl | rfl) (rfl | rfl) h
    · exact False.elim (h rfl)
    · exact diff
    · exact Ne.symm diff
    · exact False.elim (h rfl)

/-- A partial reader may not commit on a reply compatible with opposite goals. -/
theorem must_abstain (answer : History → Reply) (goal : History → Bool)
    (read : Reply → Option Bool)
    (safe : ∀ i b, read (answer i) = some b → goal i = b)
    (r : Reply) (both : ∀ b, ∃ i, answer i = r ∧ goal i = b) :
    read r = none := by
  cases e : read r with
  | none => rfl
  | some b =>
    obtain ⟨i, eq, diff⟩ := both (!b)
    have bad := (safe i b (eq.symm ▸ e)).symm.trans diff
    cases b <;> contradiction

end General

abbrev Law := Fin 4
abbrev Edge := Fin 6
abbrev Query := Fin 7

def common : Query := 6
def edge (e : Edge) : Query := e.castSucc
def laws : List Law := [0,1,2,3]

/-- Queries 0–5 correspond to 01, 02, 03, 12, 13, 23. -/
def reply (q : Query) (w : Law) : Bool :=
  match q.val with
  | 0 => w == 0 || w == 1
  | 1 => w == 0 || w == 2
  | 2 => w == 0 || w == 3
  | 3 => w == 1 || w == 2
  | 4 => w == 1 || w == 3
  | 5 => w == 2 || w == 3
  | _ => true

def goal (t : Edge) : Law → Bool := reply (edge t)
def shared (t : Edge) (q : Query) : Nat :=
  laws.countP (fun w => goal t w && reply q w)

theorem laws_complete : laws.Nodup ∧ ∀ w : Law, w ∈ laws := by decide

/-- Every unordered pair occurs exactly once in the type menu. -/
theorem edge_inventory : ∀ i j : Law, i ≠ j →
    ∃ t : Edge, ∀ u : Edge, (goal u i = true ∧ goal u j = true) ↔ u = t := by decide

theorem common_yes : ∀ i : Law, reply common i = true := by decide

theorem balanced : ∀ q : Query, q ≠ common → ∀ r : Bool,
    laws.countP (fun i => reply q i == r) = 2 := by decide

/-- The shared positive count distinguishes a disjoint edge, a crossing
edge, and the two cases that contain the entire target edge. -/
theorem shared_counts : ∀ t : Edge, ∀ q : Query,
    (shared t q = 0 ↔ ∀ i : Law, ¬ (goal t i = true ∧ reply q i = true)) ∧
    (shared t q = 2 ↔ q = edge t ∨ q = common) ∧
    shared t q ≤ 2 := by decide

theorem unique_opposite : ∀ t : Edge, ∃ q : Query, q ≠ edge t ∧ q ≠ common ∧
    ∀ p : Query, shared t p = 0 ↔ p = q := by decide

theorem invert : ∀ t : Edge, ∀ q : Query, shared t q = 0 →
    ∀ i : Law, (!reply q i) = goal t i := by decide

/-- Every joint answer/goal combination occurs on a crossing edge. -/
theorem crossing : ∀ t : Edge, ∀ q : Query, shared t q = 1 →
    ∀ r b : Bool, ∃ i : Law, reply q i = r ∧ goal t i = b := by decide

theorem ordinary_ambiguous : ∀ t : Edge, ∀ b : Bool,
    ∃ i : Law, reply common i = true ∧ goal t i = b := by decide

theorem crossing_abstain (t : Edge) (q : Query) (h : shared t q = 1)
    (read : Bool → Option Bool) (safe : ∀ i b, read (reply q i) = some b → goal t i = b) :
    ∀ r, read r = none :=
  fun r => must_abstain _ _ _ safe r (crossing t q h r)

theorem ordinary_abstain (t : Edge) (read : Bool → Option Bool)
    (safe : ∀ i b, read (reply common i) = some b → goal t i = b) :
    read true = none :=
  must_abstain _ _ _ safe true (ordinary_ambiguous t)

/-- A query can forecast the target perfectly without identifying which
of two different, reply-compatible, laws governs the world. -/
theorem remaining_pair : ∀ t : Edge, ∀ q : Query, shared t q = 0 →
    ∀ r : Bool, ∃ i j : Law, i ≠ j ∧ reply q i = r ∧ reply q j = r ∧ goal t i = goal t j := by
  decide

theorem solve_iff (t : Edge) (q : Query) (other : q ≠ edge t) :
    Forecast (fun _ => True) (reply q) (goal t) ↔ shared t q = 0 := by
  constructor
  · rintro ⟨read,correct⟩
    have safe : ∀ i b, some (read (reply q i)) = some b → goal t i = b :=
      fun i b hb => (correct i trivial).symm.trans (Option.some.inj hb)
    obtain ⟨_,cases,limit⟩ := shared_counts t q
    by_cases ordinary : q = common
    · subst q
      have := ordinary_abstain t (fun r => some (read r)) safe
      contradiction
    have noTwo : shared t q ≠ 2 := fun eq => (cases.mp eq).elim other ordinary
    by_cases one : shared t q = 1
    · have := crossing_abstain t q one (fun r => some (read r)) safe true
      contradiction
    omega
  · intro h
    exact ⟨fun r => !r, fun i _ => invert t q h i⟩

theorem disjoint_iff (t : Edge) (q : Query) (other : q ≠ edge t) :
    Forecast (fun _ => True) (reply q) (goal t) ↔
      ∀ i : Law, ¬ (goal t i = true ∧ reply q i = true) :=
  (solve_iff t q other).trans (shared_counts t q).1

/-- After excluding the target, exactly one of the five balanced types
has a disjoint support. This counts types rather than repeated sites. -/
def balancedMenu (t : Edge) : List Query :=
  [0,1,2,3,4,5].filter (fun q => q != edge t)

theorem menu : ∀ t : Edge,
    (balancedMenu t).Nodup ∧ (balancedMenu t).length = 5 ∧
    (∀ q : Query, q ∈ balancedMenu t ↔ q ≠ common ∧ q ≠ edge t) ∧
    (balancedMenu t).countP (fun q => shared t q == 0) = 1 ∧
    (balancedMenu t).countP (fun q => shared t q == 1) = 4 := by decide

/-- Every total guess on a nondiagnostic allowed query gets exactly half
the laws right, weighting each law once. This is a different metric from
safe forecasts, which forbid guesses. -/
theorem guess_count (t : Edge) (q : Query) (other : q ≠ edge t) (miss : shared t q ≠ 0)
    (read : Bool → Bool) : laws.countP (fun i => read (reply q i) == goal t i) = 2 := by
  have finite : ∀ a : Edge, ∀ b : Query, b ≠ edge a → shared a b ≠ 0 → ∀ x y : Bool,
      laws.countP (fun i => (if reply b i then x else y) == goal a i) = 2 := by decide
  have eq : (fun i => read (reply q i) == goal t i) =
      (fun i => (if reply q i then read true else read false) == goal t i) := by
    funext i
    cases reply q i <;> rfl
  rw [eq]
  exact finite t q other miss (read true) (read false)

/-- Choosing a minimum number of shared positive neighbors suffices
whenever the offered menu contains the complementary type. -/
theorem minimum_solves (t : Edge) (allowed : Query → Prop) (q : Query)
    (other : q ≠ edge t) (available : ∃ p, allowed p ∧ shared t p = 0)
    (minimum : ∀ p, allowed p → shared t q ≤ shared t p) :
    Forecast (fun _ => True) (reply q) (goal t) := by
  obtain ⟨p, ok, zero⟩ := available
  exact (solve_iff t q other).mpr (Nat.eq_zero_of_le_zero (zero ▸ minimum p ok))

#print axioms forecast_iff
#print axioms two_survivors
#print axioms must_abstain
#print axioms laws_complete
#print axioms edge_inventory
#print axioms common_yes
#print axioms balanced
#print axioms shared_counts
#print axioms unique_opposite
#print axioms invert
#print axioms crossing
#print axioms ordinary_ambiguous
#print axioms crossing_abstain
#print axioms ordinary_abstain
#print axioms remaining_pair
#print axioms solve_iff
#print axioms disjoint_iff
#print axioms menu
#print axioms guess_count
#print axioms minimum_solves

end Platonic.Question
