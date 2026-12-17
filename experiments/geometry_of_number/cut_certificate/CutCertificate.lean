import Overcompletion

/-!
A certificate for deciding whether a pair of anonymous sites can occur
together. Events are observed without roles. The proofs assume sound
landmark identifications and even parity in every visible triple. The hidden signatures
appear in the soundness hypotheses, never in the derivation rules.
-/

namespace Platonic.CutCertificate

open RoleBlind Overcompletion

variable {I S : Type}

/-- Whether a cut separates the indicated pair of points. -/
def sep (a : Bits I) (i j : I) : Bool := a i ^^ a j

theorem orientation_free (a : Bits I) (s i j : I) :
    sep (move s a) i j = sep a i j := by
  have law : ∀ p q t : Bool, ((p ^^ t) ^^ (q ^^ t)) = (p ^^ q) := by decide
  exact law _ _ _

/-- A single point split, represented by the side excluding r. -/
def hub [DecidableEq I] (r k : I) : Bits I :=
  move r (fun i => decide (i = k))

section Paths
variable [DecidableEq I] {r i j k : I} {x y : S} {a b : Bits I}

theorem landmark (r k i j : I) :
    sep (hub r k) i j = (decide (i = k) ^^ decide (j = k)) :=
  orientation_free (fun t => decide (t = k)) r i j

theorem apart (r : I) (h : i ≠ j) :
    sep (hub r i) i j = true ∧ sep (hub r j) i j = true := by
  simp [landmark,h,Ne.symm h]

theorem together (r : I) (hi : i ≠ k) (hj : j ≠ k) :
    sep (hub r k) i j = false := by
  simp [landmark,hi,hj]

/-- Walking from a to b across a row with an unprotected landmark
preserves the separation of both protected points, even when k = r. -/
theorem step (h : Even a b (hub r k)) (hi : i ≠ k) (hj : j ≠ k) :
    sep a i j = sep b i j := by
  have equal : ∀ p q u v : Bool,
      ((p ^^ q) ^^ (u ^^ v)) = false → (p ^^ u) = (q ^^ v) := by decide
  have e := together r hi hj
  unfold sep at e
  rw [← h i, ← h j] at e
  exact equal _ _ _ _ e

/-- T lists visible triples, M relates a landmark label to the point
it singles out. M may be partial. A path may use a triple in either
direction when T includes both orders. -/
inductive Path (T : S → S → S → Prop) (M : S → I → Prop)
    (i j : I) (x : S) : S → Prop where
  | start : Path T M i j x x
  | next {y z w : S} {k : I} : Path T M i j x y → T y z w → M w k →
      i ≠ k → j ≠ k → Path T M i j x z

variable {T : S → S → S → Prop} {M : S → I → Prop} {F : S → Bits I}

/-- Conditional on the hidden world, every visible event has even parity and
every landmark used by the reader has the indicated singleton cut. -/
structure Sound (F : S → Bits I) (r : I) (T : S → S → S → Prop) (M : S → I → Prop) : Prop where
  row : ∀ {x y w}, T x y w → Even (F x) (F y) (F w)
  mark : ∀ {x k}, M x k → F x = hub r k

theorem propagate (h : Sound F r T M) (p : Path T M i j x y) :
    sep (F x) i j = sep (F y) i j := by
  induction p with
  | start => rfl
  | next _ row mark hi hj ih =>
    have e := h.row row
    rw [h.mark mark] at e
    exact ih.trans (step e hi hj)

/-- A bit can be seeded at a landmark, transported along an observed
path, or inferred by chaining pair separations at the same site. -/
inductive Read (T : S → S → S → Prop) (M : S → I → Prop) : S → I → I → Bool → Prop where
  | self (x : S) (i : I) : Read T M x i i false
  | seed {x : S} {k : I} (i j : I) : M x k →
      Read T M x i j (decide (i = k) ^^ decide (j = k))
  | walk {x y : S} {i j : I} {b : Bool} : Read T M x i j b →
      Path T M i j x y → Read T M y i j b
  | swap {x : S} {i j : I} {b : Bool} : Read T M x i j b → Read T M x j i b
  | chain {x : S} {i j k : I} {p q : Bool} : Read T M x i k p →
      Read T M x k j q → Read T M x i j (p ^^ q)

theorem read_sound (h : Sound F r T M) {b : Bool} (d : Read T M x i j b) :
    sep (F x) i j = b := by
  induction d with
  | self => exact Bool.xor_self _
  | seed i j m => rw [h.mark m, landmark]
  | walk _ path ih => exact (propagate h path).symm.trans ih
  | swap _ ih => exact (Bool.xor_comm _ _).trans ih
  | chain _ _ left right =>
    rw [← left, ← right]
    have law : ∀ p q t : Bool, (p ^^ t) = ((p ^^ q) ^^ (q ^^ t)) := by decide
    exact law _ _ _

theorem no_conflict (h : Sound F r T M) {p q : Bool}
    (first : Read T M x i j p) (second : Read T M x i j q) : p = q :=
  (read_sound h first).symm.trans (read_sound h second)

end Paths

/-- Both cuts together realize every pair of bits on the point set. -/
def Four (a b : Bits I) : Prop := ∀ p q : Bool, ∃ i, a i = p ∧ b i = q

theorem four_moves {a b : Bits I} (s t : I) (h : Four a b) :
    Four (move s a) (move t b) := by
  intro p q
  obtain ⟨i,e,f⟩ := h (p ^^ a s) (q ^^ b t)
  have law : ∀ u v : Bool, ((u ^^ v) ^^ v) = u := by decide
  exact ⟨i,by rw [move,e,law],by rw [move,f,law]⟩

theorem four_iff {a b : Bits I} {r : I} (ha : Site r a) (hb : Site r b) (s t : I) :
    Four (move s a) (move t b) ↔ Four a b := by
  refine ⟨fun h => ?_,four_moves s t⟩
  have back := four_moves r r h
  rwa [move_back s ha,move_back t hb] at back

theorem four_reject {a b : Bits I} (h : Four a b) : Invalid a b :=
  cross_invalid ⟨h true true,h true false,h false true⟩

theorem invalid_four {a b : Bits I} {r : I} (ha : Site r a) (hb : Site r b)
    (ne : a ≠ b) (bad : Invalid a b) : Four a b := by
  obtain ⟨both,left,right⟩ := invalid_cross ne bad
  intro p q
  cases p <;> cases q
  · exact ⟨r,ha.1,hb.1⟩
  · exact right
  · exact left
  · exact both

/-- The surviving partner is a distinct nonempty site at the original
root. In the full Boolean domain this is an available symbol. -/
def Partner (r : I) (a b c : Bits I) : Prop :=
  Site r c ∧ c ≠ a ∧ c ≠ b ∧ Event a b c

theorem partner_iff {a b : Bits I} {r : I} (ha : Site r a) (hb : Site r b)
    (ne : a ≠ b) (s t : I) :
    Partner r a b (delta a b) ↔ ¬ Four (move s a) (move t b) := by
  rw [four_iff ha hb s t]
  constructor
  · exact fun h obs => four_reject obs ⟨_,h.1.2,h.2.2.2⟩
  intro missing
  have good : ∃ c, Present c ∧ Event a b c :=
    Classical.byContradiction (fun bad => missing (invalid_four ha hb ne bad))
  obtain ⟨c,hc,e⟩ := good
  have eq : delta a b = c := funext (event_even e)
  rw [eq]
  refine ⟨⟨by rw [← event_even e r,ha.1,hb.1]; rfl,hc⟩,?_,?_,e⟩
  · intro h
    obtain ⟨i,hi⟩ := hb.2
    have hh := event_even e i
    rw [h,hi] at hh
    cases eqi : a i <;> simp [eqi] at hh
  · intro h
    obtain ⟨i,hi⟩ := ha.2
    have hh := event_even e i
    rw [h,hi] at hh
    cases eqi : b i <;> simp [eqi] at hh

section Certificate
variable [DecidableEq I] {r : I} {x y : S}
    {T : S → S → S → Prop} {M : S → I → Prop} {F : S → Bits I}

/-- A full collection of relative readings reconstructs a signature up
to the chosen reference. The reference bit is read by Read.self. -/
theorem read_code (h : Sound F r T M) {s : I} {code : Bits I}
    (d : ∀ i, Read T M x i s (code i)) : code = move s (F x) :=
  funext (fun i => (read_sound h (d i)).symm)

/-- Direct evidence for every bit pattern. The witnesses need not
include all points, and no unobserved bit is treated as false. -/
def SeenFour (T : S → S → S → Prop) (M : S → I → Prop) (x y : S) (s t : I) : Prop :=
  ∀ p q : Bool, ∃ i, Read T M x i s p ∧ Read T M y i t q

def Covered (T : S → S → S → Prop) (M : S → I → Prop) (x y : S) (s t : I) : Prop :=
  ∀ i, ∃ p q : Bool, Read T M x i s p ∧ Read T M y i t q

theorem seen_sound (h : Sound F r T M) {s t : I} (cert : SeenFour T M x y s t) :
    Four (move s (F x)) (move t (F y)) := by
  intro p q
  obtain ⟨i,left,right⟩ := cert p q
  exact ⟨i,read_sound h left,read_sound h right⟩

theorem seen_complete (h : Sound F r T M) {s t : I} (allBits : Covered T M x y s t)
    (full : Four (move s (F x)) (move t (F y))) : SeenFour T M x y s t := by
  intro p q
  obtain ⟨i,hp,hq⟩ := full p q
  obtain ⟨u,v,left,right⟩ := allBits i
  have up : u = p := (read_sound h left).symm.trans hp
  have vq : v = q := (read_sound h right).symm.trans hq
  exact ⟨i,up ▸ left,vq ▸ right⟩

/-- Rejection only concerns extension by a disjoint union in some role.
Even parity on its own permits every pair of distinct nonempty sites. -/
theorem certificate (h : Sound F r T M) {s t : I} (cert : SeenFour T M x y s t)
    (hx : Site r (F x)) (hy : Site r (F y)) : Invalid (F x) (F y) :=
  four_reject ((four_iff hx hy s t).mp (seen_sound h cert))

/-- A complete readout of both sites gives a two-sided criterion
for extension in the full Boolean disjoint-union world. -/
theorem covered_iff (h : Sound F r T M) {s t : I} (allBits : Covered T M x y s t)
    (hx : Site r (F x)) (hy : Site r (F y)) (ne : F x ≠ F y) :
    Partner r (F x) (F y) (delta (F x) (F y)) ↔ ¬ SeenFour T M x y s t := by
  rw [partner_iff hx hy ne s t]
  exact ⟨fun missing seen => missing (seen_sound h seen),
    fun missing full => missing (seen_complete h allBits full)⟩

end Certificate

section Profiles

variable {r : I} {a b c : Bits I} {L : List I}

/-- All landmarks, including the reference itself, contribute one bit pair.
The implication from a zero cell needs coverage, even for the reference. -/
def cell (L : List I) (a b : Bits I) (p q : Bool) : Nat :=
  (L.filter (fun i => (a i == p) && (b i == q))).length

def profile (L : List I) (a b : Bits I) : List Nat :=
  [cell L a b false false, cell L a b false true,
   cell L a b true false, cell L a b true true].mergeSort (fun m n => decide (m ≤ n))

theorem occupied (allPoints : ∀ i, i ∈ L) (a b : Bits I) (p q : Bool) :
    cell L a b p q ≠ 0 ↔ ∃ i, a i = p ∧ b i = q := by
  rw [← Nat.pos_iff_ne_zero, cell, List.length_pos_iff_exists_mem]
  simp [List.mem_filter,allPoints]

theorem profile_test (allPoints : ∀ i, i ∈ L) (a b : Bits I) :
    0 ∉ profile L a b ↔ Four a b := by
  unfold profile
  rw [(List.mergeSort_perm _ _).mem_iff]
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or]
  constructor
  · rintro ⟨ff,ft,tf,tt⟩ p q
    apply (occupied allPoints a b p q).mp
    cases p <;> cases q
    · exact Ne.symm ff
    · exact Ne.symm ft
    · exact Ne.symm tf
    · exact Ne.symm tt
  · intro h
    have hit := fun p q => Ne.symm ((occupied allPoints a b p q).mpr (h p q))
    exact ⟨hit false false,hit false true,hit true false,hit true true⟩

/-- The sorted profile of a legal pair in the disjoint-union world
always has a zero, independently of the chosen reference. -/
theorem legal_zero (allPoints : ∀ i, i ∈ L) (ha : Site r a) (hb : Site r b)
    (hc : Site r c) (e : Event a b c) (s : I) :
    0 ∈ profile L (move s a) (move s b) := by
  apply Classical.byContradiction
  intro nz
  have obs := (profile_test allPoints _ _).mp nz
  exact four_reject ((four_iff ha hb s s).mp obs) ⟨c,hc.2,e⟩

/-- The catalogue can be incomplete. A match to a genuine, completely read
positive profile suffices for validity in the ordinary disjoint-union world.
The converse would need coverage of all legal profile types. -/
theorem catalogue_match {u v : Bits I} (allPoints : ∀ i, i ∈ L)
    (ha : Site r a) (hb : Site r b) (hc : Site r c) (e : Event a b c)
    (hu : Site r u) (hv : Site r v) (ne : u ≠ v) {s t : I}
    (same : profile L (move s a) (move s b) = profile L (move t u) (move t v)) :
    Partner r u v (delta u v) := by
  rw [partner_iff hu hv ne t t, ← profile_test allPoints, ← same]
  exact fun nz => nz (legal_zero allPoints ha hb hc e s)

/-- Join the positive catalogue test to the previous witness rule.
The proposal may use any relation with even rows. The matched example
must belong to the disjoint-union family. -/
theorem matching_proposal {u v ans : Bits I} (allPoints : ∀ i, i ∈ L)
    (ha : Site r a) (hb : Site r b) (hc : Site r c) (e : Event a b c)
    (hu : Site r u) (hv : Site r v) (ne : u ≠ v) {s t : I}
    (same : profile L (move s a) (move s b) = profile L (move t u) (move t v))
    {R : Bits I → Bits I → Bits I → Prop} (rows : ∀ x y z, R x y z → Even x y z)
    (proposal : Proposes R u v ans) : Partner r u v ans := by
  obtain ⟨_,_,_,_,_,e₁,e₂,e₃⟩ := proposal
  have parity := cancel (rows _ _ _ e₁) (rows _ _ _ e₂) (rows _ _ _ e₃)
  have eq : delta u v = ans := funext parity
  rw [← eq]
  exact catalogue_match allPoints ha hb hc e hu hv ne same

end Profiles

end Platonic.CutCertificate

#print axioms Platonic.CutCertificate.orientation_free
#print axioms Platonic.CutCertificate.landmark
#print axioms Platonic.CutCertificate.apart
#print axioms Platonic.CutCertificate.together
#print axioms Platonic.CutCertificate.step
#print axioms Platonic.CutCertificate.propagate
#print axioms Platonic.CutCertificate.read_sound
#print axioms Platonic.CutCertificate.no_conflict
#print axioms Platonic.CutCertificate.four_moves
#print axioms Platonic.CutCertificate.four_iff
#print axioms Platonic.CutCertificate.four_reject
#print axioms Platonic.CutCertificate.invalid_four
#print axioms Platonic.CutCertificate.partner_iff
#print axioms Platonic.CutCertificate.read_code
#print axioms Platonic.CutCertificate.seen_sound
#print axioms Platonic.CutCertificate.seen_complete
#print axioms Platonic.CutCertificate.certificate
#print axioms Platonic.CutCertificate.covered_iff
#print axioms Platonic.CutCertificate.occupied
#print axioms Platonic.CutCertificate.profile_test
#print axioms Platonic.CutCertificate.legal_zero
#print axioms Platonic.CutCertificate.catalogue_match
#print axioms Platonic.CutCertificate.matching_proposal
