import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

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

/-- With two surviving laws, only separation matters. For a nonempty
question, the count of shared positive neighbors can be zero or one. -/
theorem pair_query (t : Edge) (q : Query) (i j : Law)
    (hi : goal t i = true) (hj : goal t j = false)
    (eligible : reply q i = true ∨ reply q j = true) :
    Forecast (fun k => k = i ∨ k = j) (reply q) (goal t) ↔
      (reply q i = false ∨ reply q j = false) := by
  rw [two_survivors i j (reply q) (goal t) (by rw [hi, hj]; decide)]
  revert eligible
  cases reply q i <;> cases reply q j <;> decide

section Pulse
noncomputable section

/-- An ideal clamp at the target is the only initial phase displacement.
K starts at one on each present edge. Each incident law w therefore starts
with just this contribution to its velocity, all other pulls being zero. -/
def initialDrive (t : Edge) (a : ℝ) (w : Law) : ℝ :=
  if goal t w then Real.sin a else 0

/-- Torque from the query's edge to a particular law node. -/
def pull (q : Query) (w : Law) (k x y : ℝ → ℝ) (s : ℝ) : ℝ :=
  if reply q w then k s * Real.sin (y s - x s) else 0

/-- At an undisplaced query, the initial pull vanishes. -/
theorem pull_zero (q : Query) (w : Law) (k x y : ℝ → ℝ)
    (hx : x 0 = 0) (hy : y 0 = 0) : pull q w k x y 0 = 0 := by
  simp [pull, hx, hy]

/-- A moving strength is allowed. Its slope multiplies sin 0, so it drops out
of the initial acceleration. All derivatives are on the clamped branch. -/
theorem pull_deriv (t : Edge) (q : Query) (w : Law) (a dk : ℝ) (k x y : ℝ → ℝ)
    (hk : k 0 = 1) (hx : x 0 = 0) (hy : y 0 = 0)
    (hk' : HasDerivAt k dk 0) (hx' : HasDerivAt x 0 0)
    (hy' : HasDerivAt y (initialDrive t a w) 0) :
    HasDerivAt (pull q w k x y)
      (if goal t w && reply q w then Real.sin a else 0) 0 := by
  unfold pull
  by_cases linked : reply q w = true
  · have h := hk'.mul (hy'.sub hx').sin
    simpa [linked, hx, hy, hk, initialDrive] using! h
  · simpa [linked] using hasDerivAt_const (0 : ℝ) (0 : ℝ)

/-- The query velocity is the sum of incident pulls. -/
def velocity (ws : List Law) (q : Query) (k : Law → ℝ → ℝ) (x : ℝ → ℝ)
    (y : Law → ℝ → ℝ) (s : ℝ) : ℝ :=
  (ws.map (fun w => pull q w (k w) x (y w) s)).sum

theorem velocity_zero (q : Query) (k : Law → ℝ → ℝ) (x : ℝ → ℝ) (y : Law → ℝ → ℝ)
    (hx : x 0 = 0) (hy : ∀ w, y w 0 = 0) : velocity laws q k x y 0 = 0 := by
  simp [velocity, laws, pull_zero, hx, hy]

/-- At time zero this acceleration is proportional to the number of laws
that say yes both to the target and to the other question. -/
theorem acceleration_on (ws : List Law) (t : Edge) (q : Query) (a : ℝ) (dk : Law → ℝ)
    (k : Law → ℝ → ℝ) (x : ℝ → ℝ) (y : Law → ℝ → ℝ)
    (hk : ∀ w, k w 0 = 1) (hx : x 0 = 0) (hy : ∀ w, y w 0 = 0)
    (hk' : ∀ w, HasDerivAt (k w) (dk w) 0) (hx' : HasDerivAt x 0 0)
    (hy' : ∀ w, HasDerivAt (y w) (initialDrive t a w) 0) :
    HasDerivAt (velocity ws q k x y)
      (((ws.countP (fun w => goal t w && reply q w)) : ℝ) * Real.sin a) 0 := by
  induction ws with
  | nil =>
    unfold velocity
    simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)
  | cons w ws ih =>
    have d := (pull_deriv t q w a (dk w) (k w) x (y w)
      (hk w) hx (hy w) (hk' w) hx' (hy' w)).add ih
    rw [List.countP_cons, Nat.cast_add, add_mul, add_comm]
    rw [show velocity (w :: ws) q k x y = pull q w (k w) x (y w) + velocity ws q k x y by
      funext s
      simp only [velocity, List.map_cons, List.sum_cons, Pi.add_apply]]
    by_cases h : (goal t w && reply q w) = true
    · rw [if_pos h, Nat.cast_one, one_mul]
      rw [if_pos h] at d
      exact d
    · rw [if_neg h, Nat.cast_zero, zero_mul]
      rw [if_neg h] at d
      exact d

/-- At time zero this acceleration is proportional to the number of laws
that say yes both to the target and to the other question. -/
theorem acceleration (t : Edge) (q : Query) (a : ℝ) (dk : Law → ℝ)
    (k : Law → ℝ → ℝ) (x : ℝ → ℝ) (y : Law → ℝ → ℝ)
    (hk : ∀ w, k w 0 = 1) (hx : x 0 = 0) (hy : ∀ w, y w 0 = 0)
    (hk' : ∀ w, HasDerivAt (k w) (dk w) 0) (hx' : HasDerivAt x 0 0)
    (hy' : ∀ w, HasDerivAt (y w) (initialDrive t a w) 0) :
    HasDerivAt (velocity laws q k x y) ((shared t q : ℝ) * Real.sin a) 0 := by
  exact acceleration_on laws t q a dk k x y hk hx hy hk' hx' hy'

/-- With a nonzero pulse sine, a silent initial acceleration is the criterion
for a separating question among the allowed query types. -/
theorem silent_iff (t : Edge) (q : Query) (other : q ≠ edge t) (a : ℝ)
    (nonzero : Real.sin a ≠ 0) :
    (shared t q : ℝ) * Real.sin a = 0 ↔ Forecast (fun _ => True) (reply q) (goal t) := by
  rw [solve_iff t q other, mul_eq_zero]
  simp [nonzero]

end
end Pulse

#print axioms pull_zero
#print axioms pull_deriv
#print axioms velocity_zero
#print axioms acceleration_on
#print axioms acceleration
#print axioms pair_query
#print axioms silent_iff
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
