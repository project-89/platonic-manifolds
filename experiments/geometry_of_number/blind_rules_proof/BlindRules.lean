import Discovery

/-!
Blind recovery of a homogeneous parity law over the six columns of R-X4.
No ordering of columns is supplied to the test. A row is a complete truth
table and each distinct row contributes once. The two columns
outside a four-element test are unrestricted.
-/

namespace Platonic.BlindRules
open Discovery Discovery.Edge

local instance : Std.Commutative Bool.xor := ⟨Bool.xor_comm⟩

/-- A homogeneous parity test accepts when this bit is false. -/
def bit (s : Finset Edge) (v : World) : Bool := s.fold Bool.xor false v

def rowsAt (s : Finset Edge) (b : Bool) : Finset World :=
  Finset.univ.filter fun v => bit s v = b

def accepts (s : Finset Edge) := rowsAt s false

def survives (train : Finset World) (s : Finset Edge) : Prop :=
  s.Nonempty ∧ train ⊆ accepts s

theorem bit_cycle (v : World) : bit cycle v = parity v := by
  simp [bit, cycle, parity]

theorem tagged (v : World) : v ∈ accepts cycle ↔ ∃ s, profiles s = v := by
  simp [accepts, rowsAt, bit_cycle, realizable_iff]

theorem bit_add (s : Finset Edge) (v d : World) :
    bit s (addBits v d) = (bit s v ^^ bit s d) := by
  induction s using Finset.induction_on with
  | empty => simp [bit]
  | @insert e s fresh ih =>
    simp only [bit, Finset.fold_insert fresh] at *
    rw [ih, show addBits v d e = (v e ^^ d e) from rfl]
    exact (by decide : ∀ a b c d : Bool,
      ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d))) _ _ _ _

theorem bit_unit (s : Finset Edge) (i : Edge) : bit s (unit i) = decide (i ∈ s) := by
  induction s using Finset.induction_on with
  | empty => simp [bit]
  | @insert e s fresh ih =>
    unfold bit at *
    rw [Finset.fold_insert fresh, ih]
    by_cases eq : e = i
    · subst e
      simp [unit, fresh]
    · simp [unit, eq, Ne.symm eq]

theorem zero_survives (s : Finset Edge) : allNo ∈ accepts s := by
  have h : bit s allNo = false := by
    simpa [show addBits allNo allNo = allNo by rfl] using bit_add s allNo allNo
  simp [accepts, rowsAt, h]

/-- Flipping d is a bijection between the two answer classes. -/
theorem halving (rows : Finset World) (answer : World → Bool) (d : World)
    (closed : ∀ v ∈ rows, addBits v d ∈ rows)
    (flip : ∀ v, answer (addBits v d) = !answer v) (b : Bool) :
    2 * (rows.filter fun v => answer v = b).card = rows.card := by
  have inv : ∀ v, addBits (addBits v d) d = v := by
    intro v
    funext i
    simp [addBits]
  have same : (rows.filter fun v => answer v = b).card =
      (rows.filter fun v => ¬answer v = b).card := by
    apply Finset.card_bij' (fun v _ => addBits v d) (fun v _ => addBits v d)
    · intro v hv
      obtain ⟨inR, ans⟩ := Finset.mem_filter.mp hv
      exact Finset.mem_filter.mpr ⟨closed v inR, by simp [flip, ans]⟩
    · intro v hv
      obtain ⟨inR, ans⟩ := Finset.mem_filter.mp hv
      refine Finset.mem_filter.mpr ⟨closed v inR, ?_⟩
      rw [flip]
      cases h : answer v <;> cases b <;> simp_all only [Bool.not_true, Bool.not_false]
    · exact fun v _ => inv v
    · exact fun v _ => inv v
  rw [two_mul]
  nth_rw 2 [same]
  exact Finset.card_filter_add_card_filter_not (s := rows) (fun v => answer v = b)

theorem total : (Finset.univ : Finset World).card = 64 := by
  rw [Finset.card_univ, Fintype.card_fun, show Fintype.card Edge = 6 by decide]
  simp

theorem law_size (s : Finset Edge) (ne : s.Nonempty) (b : Bool) :
    (rowsAt s b).card = 32 := by
  obtain ⟨i, hi⟩ := ne
  have h := halving Finset.univ (bit s) (unit i) (by simp)
    (fun v => by simp [bit_add, bit_unit, hi]) b
  rw [total] at h
  unfold rowsAt
  omega

/-- If the rival test uses a new column, toggle it. Otherwise toggle
one of its columns together with a hidden-only column. -/
theorem alternate (s t : Finset Edge) (ne : t.Nonempty) (other : t ≠ s) :
    ∃ d, bit s d = false ∧ bit t d = true := by
  by_cases sub : t ⊆ s
  · obtain ⟨i, hi⟩ := ne
    obtain ⟨j, hj, off⟩ := Finset.not_subset.mp
      (show ¬s ⊆ t from fun h => other (Finset.Subset.antisymm sub h))
    exact ⟨addBits (unit i) (unit j), by simp [bit_add, bit_unit, sub hi, hj],
      by simp [bit_add, bit_unit, hi, off]⟩
  · obtain ⟨j, hj, off⟩ := Finset.not_subset.mp sub
    exact ⟨unit j, by simp [bit_unit, off], by simp [bit_unit, hj]⟩

theorem joint_size (s t : Finset Edge) (hs : s.Nonempty) (ht : t.Nonempty)
    (other : t ≠ s) (b c : Bool) :
    (rowsAt s b ∩ rowsAt t c).card = 16 := by
  obtain ⟨d, valid, changes⟩ := alternate s t ht other
  have h := halving (rowsAt s b) (bit t) d
    (by intro v hv; simpa [rowsAt, bit_add, valid] using hv)
    (fun v => by simp [bit_add, changes]) c
  have same : rowsAt s b ∩ rowsAt t c = (rowsAt s b).filter fun v => bit t v = c := by
    ext v
    simp [rowsAt]
  rw [same]
  rw [law_size s hs b] at h
  omega

/-- The true relation is the only constant nonempty parity on 17 distinct rows. -/
theorem unique_relation (train : Finset World) (many : 17 ≤ train.card)
    (s : Finset Edge) (hs : s.Nonempty) (b : Bool) (valid : train ⊆ rowsAt s b)
    (t : Finset Edge) (ht : t.Nonempty) (c : Bool) :
    train ⊆ rowsAt t c ↔ t = s ∧ c = b := by
  constructor
  · intro fitted
    have eq : t = s := by
      by_contra other
      have size := Finset.card_le_card (Finset.subset_inter valid fitted)
      rw [joint_size s t hs ht other b c] at size
      omega
    subst t
    obtain ⟨v, hv⟩ := Finset.card_pos.mp (show 0 < train.card by omega)
    exact ⟨rfl, ((Finset.mem_filter.mp (fitted hv)).2).symm.trans
      (Finset.mem_filter.mp (valid hv)).2⟩
  · rintro ⟨rfl, rfl⟩
    exact valid

theorem unique_cycle (train : Finset World) (many : 17 ≤ train.card)
    (valid : ∀ v ∈ train, ∃ s, profiles s = v) (t : Finset Edge) :
    survives train t ↔ t = cycle := by
  have hs : cycle.Nonempty := by decide
  have sub : train ⊆ accepts cycle := fun v hv => (tagged v).mpr (valid v hv)
  constructor
  · rintro ⟨ht, fit⟩
    exact ((unique_relation train many cycle hs false sub t ht false).mp fit).1
  · rintro rfl
    exact ⟨hs, sub⟩

theorem translated_bit (s : Finset Edge) (v mask : World) (b : Bool) :
    bit s (addBits v mask) = (b ^^ bit s mask) ↔ bit s v = b := by
  rw [bit_add]
  exact (by decide : ∀ a b c : Bool, (a ^^ c) = (b ^^ c) ↔ a = b) _ _ _

theorem first_row (train : Finset World) (a : World) (ha : a ∈ train) (s : Finset Edge) :
    (∀ v ∈ train, bit s (addBits v a) = false) ↔ ∃ b, train ⊆ rowsAt s b := by
  constructor
  · intro ht
    refine ⟨bit s a, fun v hv => Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
    exact (translated_bit s v a (bit s a)).mp (by simpa using ht v hv)
  · rintro ⟨b, sub⟩ v hv
    rw [bit_add, (Finset.mem_filter.mp (sub hv)).2, (Finset.mem_filter.mp (sub ha)).2]
    simp

/-- A rival relation can survive on sixteen distinct complete tables. -/
theorem sharp (s t : Finset Edge) (hs : s.Nonempty) (ht : t.Nonempty)
    (other : t ≠ s) (b c : Bool) :
    ∃ train : Finset World, train.card = 16 ∧ train ⊆ rowsAt s b ∧ train ⊆ rowsAt t c :=
  ⟨_, joint_size s t hs ht other b c, Finset.inter_subset_left, Finset.inter_subset_right⟩

/-- In the all-no exclusion experiment the 17 bound can be improved
to 16 for homogeneous rivals. It need not improve for affine rivals. -/
theorem nonempty_joint_size (s t : Finset Edge) (hs : s.Nonempty) (ht : t.Nonempty)
    (other : t ≠ s) :
    ((accepts s).erase allNo ∩ accepts t).card = 15 := by
  have same : (accepts s).erase allNo ∩ accepts t = (accepts s ∩ accepts t).erase allNo := by
    ext v
    simp
  rw [same, Finset.card_erase_of_mem (Finset.mem_inter.mpr ⟨zero_survives s, zero_survives t⟩)]
  exact congrArg (fun n : ℕ => n-1) (joint_size s t hs ht other false false)

theorem affine_rival (s t : Finset Edge) (hs : s.Nonempty) (ht : t.Nonempty)
    (other : t ≠ s) :
    ((accepts s).erase allNo ∩ rowsAt t true).card = 16 := by
  have same : (accepts s).erase allNo ∩ rowsAt t true = accepts s ∩ rowsAt t true := by
    ext v
    rw [Finset.mem_inter, Finset.mem_inter, Finset.mem_erase]
    constructor
    · exact fun h => ⟨h.1.2, h.2⟩
    · rintro ⟨hv, ht'⟩
      refine ⟨⟨?_, hv⟩, ht'⟩
      rintro rfl
      have first := (Finset.mem_filter.mp (zero_survives t)).2
      have otherBit := (Finset.mem_filter.mp ht').2
      exact Bool.false_ne_true (first.symm.trans otherBit)
  rw [same]
  exact joint_size s t hs ht other false true

/-- Projection fibers in the unrestricted catalogue. -/
def matching (seen : Finset Edge) (pattern : World) : Finset World :=
  Finset.univ.filter fun v => ∀ e ∈ seen, v e = pattern e

theorem free_projection (seen : Finset Edge) (pattern : World) :
    2 ^ seen.card * (matching seen pattern).card = 64 := by
  induction seen using Finset.induction_on with
  | empty =>
    simpa [matching] using total
  | @insert i seen fresh ih =>
    have preserve : ∀ v ∈ matching seen pattern, addBits v (unit i) ∈ matching seen pattern := by
      intro v hv
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      intro e he
      have ne : e ≠ i := by rintro rfl; contradiction
      simp [addBits, unit, ne, (Finset.mem_filter.mp hv).2 e he]
    have half := halving (matching seen pattern) (fun v => v i) (unit i) preserve
      (fun v => by simp [addBits, unit]) (pattern i)
    have same : matching (insert i seen) pattern =
        (matching seen pattern).filter fun v => v i = pattern i := by
      ext v
      simp [matching, and_comm]
    rw [same, Finset.card_insert_of_notMem fresh, pow_succ, mul_assoc, half, ih]

/-- If even one column of the relation is hidden, flipping it pairs
the even and odd completions of every fixed visible answer pattern. -/
theorem projection_half (s seen : Finset Edge) (hidden : ¬s ⊆ seen)
    (b : Bool) (pattern : World) :
    2 * (matching seen pattern ∩ rowsAt s b).card = (matching seen pattern).card := by
  obtain ⟨i, hi, fresh⟩ := Finset.not_subset.mp hidden
  have same : matching seen pattern ∩ rowsAt s b =
      (matching seen pattern).filter fun v => bit s v = b := by
    ext v
    simp [rowsAt]
  rw [same]
  apply halving _ (bit s) (unit i)
  · intro v hv
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
    intro e he
    have ne : e ≠ i := by rintro rfl; contradiction
    simp [addBits, unit, ne, (Finset.mem_filter.mp hv).2 e he]
  · exact fun v => by simp [bit_add, bit_unit, hi]

/-- Every pattern on at most three observed columns has the same frequency
under the uniform full and constrained laws, for any four-column relation. -/
theorem low_order (s seen : Finset Edge) (four : s.card = 4) (few : seen.card ≤ 3)
    (b : Bool) (pattern : World) :
    2 ^ seen.card * (matching seen pattern ∩ rowsAt s b).card = 32 := by
  have hidden : ¬s ⊆ seen := by
    intro sub
    have le := Finset.card_le_card sub
    omega
  have h := free_projection seen pattern
  rw [← projection_half s seen hidden b pattern, mul_left_comm] at h
  omega

/-- A sample of 33 different rows in the free family refutes every
nonempty constant parity law, whichever bits the observer reverses. -/
theorem free_cutoff (train : Finset World) (many : 33 ≤ train.card) (t : Finset Edge)
    (ht : t.Nonempty) (c : Bool) : ¬train ⊆ rowsAt t c := by
  intro h
  have le := Finset.card_le_card h
  rw [law_size t ht c] at le
  omega

/-- Accept rows passing every nonempty affine parity that fits all the data. -/
def passes (train : Finset World) (v : World) : Prop :=
  ∀ t : Finset Edge, t.Nonempty → ∀ c : Bool, train ⊆ rowsAt t c → bit t v = c

theorem recovered_support (train : Finset World) (many : 17 ≤ train.card)
    (s : Finset Edge) (hs : s.Nonempty) (b : Bool) (valid : train ⊆ rowsAt s b)
    (v : World) : passes train v ↔ v ∈ rowsAt s b := by
  constructor
  · exact fun h => Finset.mem_filter.mpr ⟨Finset.mem_univ _, h s hs b valid⟩
  · intro hv t ht c fit
    obtain ⟨rfl, rfl⟩ := (unique_relation train many s hs b valid t ht c).mp fit
    exact (Finset.mem_filter.mp hv).2

/-- The parity reader puts a deleted row back, including a deleted zero. -/
theorem deleted_returns (train : Finset World) (many : 17 ≤ train.card)
    (s : Finset Edge) (hs : s.Nonempty) (b : Bool) (v : World) (legal : v ∈ rowsAt s b)
    (valid : train ⊆ (rowsAt s b).erase v) : passes train v :=
  (recovered_support train many s hs b (valid.trans (Finset.erase_subset ..)) v).mpr legal

#print axioms bit_cycle
#print axioms tagged
#print axioms bit_add
#print axioms bit_unit
#print axioms zero_survives
#print axioms halving
#print axioms total
#print axioms law_size
#print axioms alternate
#print axioms joint_size
#print axioms unique_relation
#print axioms unique_cycle
#print axioms translated_bit
#print axioms first_row
#print axioms sharp
#print axioms nonempty_joint_size
#print axioms affine_rival
#print axioms free_projection
#print axioms projection_half
#print axioms low_order
#print axioms free_cutoff
#print axioms recovered_support
#print axioms deleted_returns

end Platonic.BlindRules
