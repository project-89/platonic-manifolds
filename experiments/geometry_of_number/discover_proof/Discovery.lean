import Question
import Mathlib.Tactic.DeriveFintype

/-!
R-X4. Exact information in the six nonempty cell profiles on nine points.
A size tag is shared by every occurrence of that cell size. Given the XOR
rule, we derive the possible prediction vectors and the useful questions.
The definitions concern noiseless replies. No time evolution is assumed.
-/

namespace Platonic.Discovery

/-- In experiment order the profiles are 1116, 1125, 1134, 1224, 1233, 2223.
Each constructor names the two cell sizes with odd multiplicity. -/
inductive Edge where
  | e16 | e25 | e34 | e14 | e12 | e23
  deriving DecidableEq, Fintype
open Edge

abbrev World := Edge → Bool

structure Tags where
  one : Bool
  two : Bool
  three : Bool
  four : Bool
  five : Bool
  six : Bool

def profiles (s : Tags) : World
  | e16 => s.one ^^ s.one ^^ s.one ^^ s.six
  | e25 => s.one ^^ s.one ^^ s.two ^^ s.five
  | e34 => s.one ^^ s.one ^^ s.three ^^ s.four
  | e14 => s.one ^^ s.two ^^ s.two ^^ s.four
  | e12 => s.one ^^ s.two ^^ s.three ^^ s.three
  | e23 => s.two ^^ s.two ^^ s.two ^^ s.three

def edges (s : Tags) : World
  | e16 => s.one ^^ s.six
  | e25 => s.two ^^ s.five
  | e34 => s.three ^^ s.four
  | e14 => s.one ^^ s.four
  | e12 => s.one ^^ s.two
  | e23 => s.two ^^ s.three

theorem cancel_pairs (s : Tags) : profiles s = edges s := by
  funext e
  cases e <;> simp [profiles, edges]

def cycle : Finset Edge := {e34, e14, e12, e23}
def parity (w : World) : Bool := w e34 ^^ w e14 ^^ w e12 ^^ w e23

theorem cycle_card : cycle.card = 4 := by decide

theorem parity_edges (s : Tags) : parity (edges s) = false := by
  have h : ∀ a b c d : Bool, ((c ^^ d) ^^ (a ^^ d) ^^ (a ^^ b) ^^ (b ^^ c)) = false :=
    by decide
  exact h s.one s.two s.three s.four

/-- Root the network at size one. Read every other tag along a spanning tree. -/
def liftTags (w : World) : Tags where
  one := false
  two := w e12
  three := w e12 ^^ w e23
  four := w e14
  five := w e12 ^^ w e25
  six := w e16

theorem restore (w : World) (h : parity w = false) : profiles (liftTags w) = w := by
  have recover : ∀ a b c d : Bool, (a ^^ b ^^ c ^^ d) = false → (c ^^ d ^^ b) = a :=
    by decide
  rw [cancel_pairs]
  funext e
  cases e
  · simp [edges, liftTags]
  · simp [edges, liftTags]
  · exact recover _ _ _ _ h
  · simp [edges, liftTags]
  · simp [edges, liftTags]
  · simp [edges, liftTags]

theorem realizable_iff (w : World) :
    (∃ s, profiles s = w) ↔ parity w = false := by
  constructor
  · rintro ⟨s, rfl⟩
    rw [cancel_pairs, parity_edges]
  · exact fun h => ⟨liftTags w, restore w h⟩

def addBits (u v : World) : World := fun e => u e ^^ v e

theorem parity_add (u v : World) : parity (addBits u v) = (parity u ^^ parity v) := by
  simp only [addBits, parity, Bool.xor_left_comm, Bool.xor_comm]

def unit (t : Edge) : World := fun e => decide (e = t)

theorem parity_unit (t : Edge) : parity (unit t) = decide (t ∈ cycle) := by
  cases t <;> decide

theorem parity_congr {u v : World} (h : ∀ e ∈ cycle, u e = v e) : parity u = parity v := by
  unfold parity
  rw [h e34 (by decide), h e14 (by decide), h e12 (by decide), h e23 (by decide)]

/-- A target is forced if it is the last unread edge on the cycle. -/
def Forced (seen : Finset Edge) (t : Edge) : Prop :=
  t ∈ cycle ∧ cycle ⊆ insert t seen

def Fits (seen : Finset Edge) (w v : World) : Prop :=
  parity v = false ∧ ∀ e ∈ seen, v e = w e

theorem forced_equal {seen : Finset Edge} {t : Edge} (forced : Forced seen t)
    {u v : World} (hu : parity u = false) (hv : parity v = false)
    (agree : ∀ e ∈ seen, u e = v e) : u t = v t := by
  by_contra diff
  have apart : ∀ a b : Bool, a ≠ b → (a ^^ b) = true := by decide
  have h : parity (addBits u v) = parity (unit t) := by
    apply parity_congr
    intro e he
    rcases Finset.mem_insert.mp (forced.2 he) with rfl | read
    · simp [unit, addBits, apart _ _ diff]
    · have ne : e ≠ t := fun eq => diff (eq ▸ agree e read)
      simp [unit, addBits, ne, agree e read]
  rw [parity_add, hu, hv, parity_unit, decide_eq_true forced.1] at h
  contradiction

/-- Off the cycle, flip the target alone. On the cycle flip it together
with a second unread edge. Both constructions preserve all observed bits. -/
theorem free_direction (seen : Finset Edge) (t : Edge) (unread : t ∉ seen)
    (free : ¬Forced seen t) :
    ∃ d : World, parity d = false ∧ d t = true ∧ ∀ e ∈ seen, d e = false := by
  by_cases member : t ∈ cycle
  · have other : ¬cycle ⊆ insert t seen := fun sub => free ⟨member, sub⟩
    obtain ⟨p, hp, out⟩ := Finset.not_subset.mp other
    simp only [Finset.mem_insert, not_or] at out
    refine ⟨addBits (unit t) (unit p), ?_, ?_, ?_⟩
    · simp [parity_add, parity_unit, hp, member]
    · simp [addBits, unit, Ne.symm out.1]
    · intro e he
      have et : e ≠ t := fun eq => unread (eq ▸ he)
      have ep : e ≠ p := fun eq => out.2 (eq ▸ he)
      simp [addBits, unit, et, ep]
  · refine ⟨unit t, by simp [parity_unit, member], by simp [unit], ?_⟩
    intro e he
    have et : e ≠ t := fun eq => unread (eq ▸ he)
    simp [unit, et]

theorem move {seen : Finset Edge} {w v : World} (hv : Fits seen w v)
    (d : World) (valid : parity d = false) (silent : ∀ e ∈ seen, d e = false) :
    Fits seen w (addBits v d) := by
  refine ⟨by simp [parity_add, hv.1, valid], ?_⟩
  intro e he
  simp [addBits, silent e he, hv.2 e he]

theorem unforced_pair (seen : Finset Edge) (t : Edge) (unread : t ∉ seen)
    (free : ¬Forced seen t) {w v : World} (hv : Fits seen w v) :
    ∃ u, Fits seen w u ∧ u t = !v t := by
  obtain ⟨d, valid, toggle, silent⟩ := free_direction seen t unread free
  exact ⟨_, move hv d valid silent, by simp [addBits, toggle]⟩
/-- With at most two observations every still hidden target remains ambiguous. -/
theorem ambiguous (seen : Finset Edge) (t : Edge) (unread : t ∉ seen)
    (small : seen.card ≤ 2) (w : World) (valid : parity w = false) :
    ∃ u, Fits seen w u ∧ u t = !w t := by
  refine unforced_pair seen t unread ?_ ⟨valid, fun _ _ => rfl⟩
  intro forced
  have lo := Finset.card_le_card forced.2
  have hi := Finset.card_insert_le t seen
  rw [cycle_card] at lo
  omega

/-- The forced-edge criterion is exact, even for a larger transcript. -/
theorem decides_iff (seen : Finset Edge) (t q : Edge) (unread : t ∉ seen) (other : t ≠ q)
    (w : World) (valid : parity w = false) :
    Question.Forecast (Fits seen w) (fun v => v q) (fun v => v t) ↔
      Forced (insert q seen) t := by
  rw [Question.forecast_iff]
  constructor
  · intro separates
    by_contra free
    have openT : t ∉ insert q seen := by simp [other, unread]
    obtain ⟨v, ⟨ok, same⟩, flip⟩ := unforced_pair (insert q seen) t openT free
      (w := w) (v := w) ⟨valid, fun _ _ => rfl⟩
    have diff : v t ≠ w t := by rw [flip]; simp
    exact separates v w ⟨ok, fun e he => same e (Finset.mem_insert_of_mem he)⟩
      ⟨valid, fun _ _ => rfl⟩ diff (same q (Finset.mem_insert_self ..))
  · intro forced u v hu hv diff eq
    apply diff
    apply forced_equal forced hu.1 hv.1
    intro e he
    rcases Finset.mem_insert.mp he with rfl | old
    · exact eq
    · exact (hu.2 e old).trans (hv.2 e old).symm

/-- At most two non-target answers are known and the question is new.
Only the last two edges of the cycle can settle one another. -/
theorem final_pair (seen : Finset Edge) (small : seen.card ≤ 2)
    (t q : Edge) (unread : t ∉ seen) (fresh : q ∉ seen) (other : t ≠ q)
    (w : World) (valid : parity w = false) :
    Question.Forecast (Fits seen w) (fun v => v q) (fun v => v t) ↔
      cycle = insert t (insert q seen) ∧ seen.card = 2 ∧ q ∈ cycle := by
  rw [decides_iff seen t q unread other w valid]
  constructor
  · intro forced
    have hcard : (insert t (insert q seen)).card = seen.card + 1 + 1 := by
      rw [Finset.card_insert_of_notMem (by simp [unread,other]), Finset.card_insert_of_notMem fresh]
    have lo := Finset.card_le_card forced.2
    have same : cycle = insert t (insert q seen) := Finset.eq_of_subset_of_card_le forced.2 (by
      rw [hcard, cycle_card]
      omega)
    exact ⟨same, by rw [cycle_card, hcard] at lo; omega, by rw [same]; simp⟩
  · rintro ⟨same,_,_⟩
    unfold Forced
    rw [same]
    simp

/-- A duplicate-free candidate set, one vote per distinct profile vector. -/
def compatible (seen : Finset Edge) (w : World) : Finset World :=
  Finset.univ.filter fun v => parity v = false ∧ ∀ e ∈ seen, v e = w e

theorem membership {seen : Finset Edge} {w v : World} :
    v ∈ compatible seen w ↔ Fits seen w v := by
  simp [compatible, Fits]

/-- Flipping the unread target bit preserves the query bit when
the target isn't forced, pairing all agreements with disagreements. -/
def sign (t q : Edge) (v : World) : ℤ := if v t = v q then 1 else -1

theorem cancellation (seen : Finset Edge) (t q : Edge) (unread : t ∉ seen) (other : t ≠ q)
    (free : ¬Forced (insert q seen) t) (w : World) :
    ∑ v ∈ compatible seen w, sign t q v = 0 := by
  obtain ⟨d, valid, toggle, silent⟩ := free_direction (insert q seen) t
    (by simp [unread,other]) free
  have keep : d q = false := silent q (Finset.mem_insert_self ..)
  refine Finset.sum_involution (fun v _ => addBits v d) ?_ ?_ ?_ ?_
  · intro v _
    simp only [sign, addBits, toggle, keep]
    cases v t <;> cases v q <;> decide
  · intro v _ _ eq
    have bad := congrFun eq t
    simp [addBits, toggle] at bad
  · intro v hv
    exact membership.mpr (move (membership.mp hv) d valid (fun e he =>
      silent e (Finset.mem_insert_of_mem he)))
  · intro v _
    funext e
    simp [addBits]

/-- In the decisive case, two compatible predictions may differ at the
query only if they also differ at the target. The sign is constant. -/
theorem constant_sign (seen : Finset Edge) (t q : Edge)
    (forced : Forced (insert q seen) t) (inQ : q ∈ cycle) (w : World) (valid : parity w = false)
    (v : World) (hv : Fits seen w v) :
    sign t q v = sign t q w := by
  by_cases eq : v q = w q
  · have same : v t = w t := by
      apply forced_equal forced hv.1 valid
      intro e he
      rcases Finset.mem_insert.mp he with rfl | old
      · exact eq
      · exact hv.2 e old
    simp [sign, eq, same]
  · have neq : v t ≠ w t := by
      intro same
      have sub : cycle ⊆ insert q (insert t seen) := by
        rw [Finset.insert_comm]
        exact forced.2
      apply eq
      apply forced_equal ⟨inQ,sub⟩ hv.1 valid
      intro e he
      rcases Finset.mem_insert.mp he with rfl | old
      · exact same
      · exact hv.2 e old
    have h : ∀ a b c d : Bool, a ≠ b → c ≠ d →
        (if a = c then (1:ℤ) else -1) = (if b = d then (1:ℤ) else -1) := by decide
    exact h _ _ _ _ neq eq

/-- Signed agreement has full magnitude when the reply is decisive. -/
theorem saturation (seen : Finset Edge) (t q : Edge)
    (forced : Forced (insert q seen) t) (inQ : q ∈ cycle) (w : World) (valid : parity w = false) :
    ∑ v ∈ compatible seen w, sign t q v =
      ((compatible seen w).card : ℤ) * sign t q w := by
  rw [← Int.nsmul_eq_mul, ← Finset.sum_const]
  apply Finset.sum_congr rfl
  intro v hv
  exact constant_sign seen t q forced inQ w valid v (membership.mp hv)

def allNo : World := fun _ => false

/-- A no-only transcript admits the all-no table. Removing this one
agreement destroys exact cancellation, even for a useless question. -/
theorem residual (seen : Finset Edge) (t q : Edge) (unread : t ∉ seen) (other : t ≠ q)
    (free : ¬Forced (insert q seen) t) (w : World) (noneYes : ∀ e ∈ seen, w e = false) :
    ∑ v ∈ (compatible seen w).erase allNo, sign t q v = -1 := by
  have included : allNo ∈ compatible seen w :=
    membership.mpr ⟨rfl, fun e he => (noneYes e he).symm⟩
  have split := Finset.sum_erase_add _ (sign t q) included
  rw [cancellation seen t q unread other free, show sign t q allNo = 1 by rfl] at split
  omega

/-- Erasing all-no cannot rescue a useless question. For the yes reply
we can always find a pair of surviving tables with opposite predictions. -/
theorem restricted_iff (seen : Finset Edge) (small : seen.card ≤ 2)
    (t q : Edge) (unread : t ∉ seen) (fresh : q ∉ seen) (other : t ≠ q)
    (w : World) (valid : parity w = false) :
    Question.Forecast (fun v => Fits seen w v ∧ v ≠ allNo) (fun v => v q) (fun v => v t) ↔
      Forced (insert q seen) t := by
  constructor
  · intro solves
    by_contra free
    have yes : ∃ v, Fits seen w v ∧ v q = true := by
      cases bit : w q with
      | true => exact ⟨w, ⟨valid, fun _ _ => rfl⟩, bit⟩
      | false =>
        obtain ⟨v, fit, flip⟩ := ambiguous seen q fresh small w valid
        exact ⟨v, fit, by simp [flip, bit]⟩
    obtain ⟨v, fit, hv⟩ := yes
    obtain ⟨u, ⟨ok, same⟩, flip⟩ := unforced_pair (insert q seen) t
      (by simp [unread,other]) free (w := v) (v := v) ⟨fit.1, fun _ _ => rfl⟩
    have equal := same q (Finset.mem_insert_self ..)
    have kept : ∀ z : World, z q = true → z ≠ allNo := by
      rintro z h rfl
      contradiction
    have hu : Fits seen w u :=
      ⟨ok, fun e he => (same e (Finset.mem_insert_of_mem he)).trans (fit.2 e he)⟩
    have diff : u t ≠ v t := by rw [flip]; simp
    exact (Question.forecast_iff _ _ _).mp solves u v
      ⟨hu, kept u (equal.trans hv)⟩ ⟨fit, kept v hv⟩ diff equal
  · intro forced
    obtain ⟨read, correct⟩ := (decides_iff seen t q unread other w valid).mpr forced
    exact ⟨read, fun v hv => correct v hv.1⟩

/-- Without the tag assumption, toggling the target bit alone always works. -/
theorem independent_bits (seen : Finset Edge) (t q : Edge)
    (unread : t ∉ seen) (other : t ≠ q) (w : World) :
    ¬Question.Forecast (fun v : World => ∀ e ∈ seen, v e = w e) (fun v => v q) (fun v => v t) := by
  intro solves
  have same : ∀ e ∈ seen, addBits w (unit t) e = w e := by
    intro e he
    have ne : e ≠ t := fun eq => unread (eq ▸ he)
    simp [addBits, unit, ne]
  exact (Question.forecast_iff _ _ _).mp solves (addBits w (unit t)) w same (fun _ _ => rfl)
    (by simp [addBits, unit]) (by simp [addBits, unit, Ne.symm other])

/-- Five independent answers parameterize the distinct tag predictions. -/
def basis : {v : World // parity v = false} ≃ (Bool × Bool × Bool × Bool × Bool) where
  toFun v := (v.val e16, v.val e25, v.val e14, v.val e12, v.val e23)
  invFun := fun (a,b,c,d,e) =>
    ⟨fun
      | e16 => a
      | e25 => b
      | e34 => c ^^ d ^^ e
      | e14 => c
      | e12 => d
      | e23 => e,
      (by
        have h : ∀ x y z : Bool, ((x ^^ y ^^ z) ^^ x ^^ y ^^ z) = false := by decide
        exact h c d e)⟩
  left_inv v := by
    have h : ∀ a b c d : Bool, (a ^^ b ^^ c ^^ d) = false → (b ^^ c ^^ d) = a := by decide
    apply Subtype.ext
    funext e
    cases e <;> first | rfl | exact h _ _ _ _ v.property
  right_inv _ := rfl

theorem distinct_tables : Fintype.card {v : World // parity v = false} = 32 := by
  rw [Fintype.card_congr basis]
  simp

#print axioms cancel_pairs
#print axioms cycle_card
#print axioms parity_edges
#print axioms restore
#print axioms realizable_iff
#print axioms parity_add
#print axioms parity_unit
#print axioms parity_congr
#print axioms forced_equal
#print axioms free_direction
#print axioms move
#print axioms unforced_pair
#print axioms ambiguous
#print axioms decides_iff
#print axioms final_pair
#print axioms membership
#print axioms cancellation
#print axioms constant_sign
#print axioms saturation
#print axioms residual
#print axioms restricted_iff
#print axioms independent_bits
#print axioms distinct_tables

end Platonic.Discovery
