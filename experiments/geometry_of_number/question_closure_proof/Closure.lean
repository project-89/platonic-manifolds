import CutCertificate
import Question

/-!
R-X3b. Propagating partially recovered relative coordinates and changing
the polarity of a single yes/no query. The two results have distinct premises.
-/

namespace Platonic.QuestionClosure

section Recovery

open RoleBlind CutCertificate
variable {I S : Type}

/-- A joint change of reference preserves the parity equation for each bit. -/
theorem relative_bit {a b c : Bits I} (row : Even a b c) (i j : I) :
    sep c i j = (sep a i j ^^ sep b i j) := by
  unfold sep
  rw [← row i, ← row j]
  have shuffle : ∀ p q r s : Bool, ((p ^^ q) ^^ (r ^^ s)) = ((p ^^ r) ^^ (q ^^ s)) := by
    decide
  exact shuffle _ _ _ _

/-- The unknown can occur in any of the three positions. -/
theorem force_any {a b c : Bits I} (row : Even a b c) (i j : I) :
    sep a i j = (sep b i j ^^ sep c i j) ∧
    sep b i j = (sep c i j ^^ sep a i j) ∧
    sep c i j = (sep a i j ^^ sep b i j) := by
  have bits : ∀ p q r : Bool, r = (p ^^ q) →
      p = (q ^^ r) ∧ q = (r ^^ p) ∧ r = (p ^^ q) := by decide
  exact bits _ _ _ (relative_bit row i j)

variable [DecidableEq I] {T : S → S → S → Prop} {M : S → I → Prop}
         {F : S → Bits I} {r i j : I} {x : S}

/-- Start from the previously proved landmark readings. T is the visible
relation, including row permutations when the three roles are unordered.
A finite derivation never reads a hidden signature. -/
inductive Derived (T : S → S → S → Prop) (M : S → I → Prop)
    (i j : I) : S → Bool → Prop where
  | seed {u : S} {p : Bool} : Read T M u i j p → Derived T M i j u p
  | fill {u v w : S} {p q : Bool} : T u v w → Derived T M i j u p →
      Derived T M i j v q → Derived T M i j w (p ^^ q)

/-- Soundness for a finite chain, including when several sightings of
the same coordinate support further inferences. -/
theorem derived_sound (h : Sound F r T M) {p : Bool} (d : Derived T M i j x p) :
    sep (F x) i j = p := by
  induction d with
  | seed d => exact read_sound h d
  | fill row _ _ left right => rw [relative_bit (h.row row), left, right]

theorem consistent (h : Sound F r T M) {p q : Bool}
    (a : Derived T M i j x p) (b : Derived T M i j x q) : p = q :=
  (derived_sound h a).symm.trans (derived_sound h b)

/-- The reading is fixed in every sound completion of the supplied premises. -/
theorem fixed_in_completions {G : S → Bits I} {s : I}
    (h : Sound F r T M) (k : Sound G s T M) {p : Bool} (a : Derived T M i j x p) :
    sep (F x) i j = sep (G x) i j := (derived_sound h a).trans (derived_sound k a).symm

end Recovery

open Question

/-- Inverting a reply is a bijection on the observation alphabet. The reader
knows which question it asked and therefore knows to undo the inversion. -/
theorem reversal {H : Type} (prior : H → Prop) (answer target : H → Bool) :
    Forecast prior (fun w => !answer w) target ↔ Forecast prior answer target := by
  constructor
  · rintro ⟨read, ok⟩
    exact ⟨fun b => read (!b), ok⟩
  · rintro ⟨read, ok⟩
    refine ⟨fun b => read (!b), fun w hw => ?_⟩
    simpa using ok w hw

def word (neg : Bool) (q : Query) (w : Law) := if neg then !reply q w else reply q w

def overlap (t : Edge) (neg : Bool) (q : Query) : Nat :=
  laws.countP (fun w => goal t w && word neg q w)

theorem reword (t : Edge) (q : Query) (neg : Bool) (other : q ≠ edge t) :
    Forecast (fun _ => True) (word neg q) (goal t) ↔ shared t q = 0 := by
  cases neg
  · exact solve_iff t q other
  · exact (reversal _ (reply q) (goal t)).trans (solve_iff t q other)

/-- The target has two supporters, partitioned by the two wordings. -/
theorem sum_two : ∀ t : Edge, ∀ q : Query, overlap t false q + overlap t true q = 2 := by
  decide

/-- Negating the complementary query makes its new yes support identical to
the target's support. The edge type being queried remains distinct. -/
theorem reversed_opposite (t : Edge) (q : Query) (h : shared t q = 0) :
    word true q = goal t ∧ overlap t true q = 2 ∧
      Forecast (fun _ => True) (word true q) (goal t) := by
  have eq : word true q = goal t := funext (invert t q h)
  have add := sum_two t q
  change shared t q + _ = _ at add
  exact ⟨eq, by omega, ⟨id, fun i _ => congrFun eq i⟩⟩

/-- In a fixed menu, reverse exactly the selected edge's wording. -/
def single (p q : Query) : Bool := decide (q = p)

theorem single_crossing (t : Edge) (p q : Query) (h : shared t p = 0)
    (cross : shared t q = 1) : overlap t (single p q) q = 1 := by
  have ne : q ≠ p := fun same => by subst q; omega
  rw [single, decide_eq_false ne]
  exact cross

/-- Every minimum fails if even one crossing query is available.
The original target type is excluded as a question in the experiment. -/
theorem minimum_fails (t : Edge) (p q : Query) (allowed : Query → Prop)
    (opposite : shared t p = 0) (other : q ≠ edge t)
    (cross : ∃ c, allowed c ∧ shared t c = 1)
    (least : ∀ c, allowed c → overlap t (single p q) q ≤ overlap t (single p c) c) :
    ¬ Forecast (fun _ => True) (word (single p q) q) (goal t) := by
  intro solves
  have silent := (reword t q _ other).mp solves
  obtain ⟨u,_,_,spec⟩ := unique_opposite t
  have eq : q = p := ((spec q).mp silent).trans ((spec p).mp opposite).symm
  subst q
  obtain ⟨c,available,hc⟩ := cross
  have cmp := least c available
  rw [single_crossing t p c opposite hc, show single p p = true by simp [single],
      (reversed_opposite t p opposite).2.1] at cmp
  exact (by decide : ¬(2 ≤ (1 : Nat))) cmp

/-- Absolute deviation from one, using truncated natural subtraction. -/
def distance (n : Nat) : Nat := (n-1) + (1-n)

theorem distance_invariant : ∀ t : Edge, ∀ q : Query,
    distance (overlap t true q) = distance (overlap t false q) := by decide

/-- Restrict this score to balanced types. Ordinary questions are constant
and their extreme overlaps carry no information. -/
theorem score_iff (t : Edge) (q : Query) (neg : Bool)
    (other : q ≠ edge t) (balancedType : q ≠ common) :
    distance (overlap t neg q) = 1 ↔ Forecast (fun _ => True) (word neg q) (goal t) := by
  rw [reword t q neg other]
  have finite : ∀ a : Edge, ∀ b : Query, ∀ flag : Bool, b ≠ edge a → b ≠ common →
      (distance (overlap a flag b) = 1 ↔ shared a b = 0) := by decide
  exact finite t q neg other balancedType

theorem ordinary_trap (t : Edge) (neg : Bool) :
    distance (overlap t neg common) = 1 ∧
    ¬ Forecast (fun _ => True) (word neg common) (goal t) := by
  have diff : ∀ a : Edge, common ≠ edge a := by decide
  rw [reword t common neg (diff t)]
  have finite : ∀ a : Edge, ∀ flag : Bool,
      distance (overlap a flag common) = 1 ∧ shared a common ≠ 0 := by decide
  exact finite t neg

#print axioms relative_bit
#print axioms force_any
#print axioms derived_sound
#print axioms consistent
#print axioms fixed_in_completions
#print axioms reversal
#print axioms reword
#print axioms sum_two
#print axioms reversed_opposite
#print axioms single_crossing
#print axioms minimum_fails
#print axioms distance_invariant
#print axioms score_iff
#print axioms ordinary_trap

end Platonic.QuestionClosure
