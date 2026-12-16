import Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow

/-!
# Forward and inverse responses after a write

Evaluate the instantaneous phase velocity at a reset snapshot. The strengths
may have evolved before the read. Only rows meeting both sites constrain
the role-dependent weight premise.
-/

open Foundation.GeometryOfNumber Matrix

namespace Platonic.Inversion
noncomputable section

variable {n m : ℕ} {a b j : Fin n}

def hit (i j : Fin n) : ℝ := if i = j then 1 else 0

def response (T : Rows n m) (K : Fin m → ℝ) (b j : Fin n) :=
  -∑ e, incidence T e b * (K e * incidence T e j)

/-- The response is the derivative of the phase velocity at j as the
external pulse at b varies. Time does not advance during the read. -/
theorem readDerivative (T : Rows n m) (K : Fin m → ℝ) (b j : Fin n) :
    HasDerivAt (fun s : ℝ => -productGrad T (s • hit b) K j)
      (response T K b j) 0 := by
  have term (e : Fin m) : HasDerivAt
      (fun s : ℝ => incidence T e j * (K e * Real.sin ((incidence T *ᵥ (s • hit b)) e)))
      (incidence T e b * (K e * incidence T e j)) 0 := by
    have h : (incidence T *ᵥ hit b) e = incidence T e b := by
      simp [mulVec, dotProduct, hit]
    simp only [mulVec_smul, Pi.smul_apply, smul_eq_mul, h]
    have d := ((hasDerivAt_id' (0 : ℝ)).mul_const (incidence T e b)).sin
    convert (d.const_mul (K e)).const_mul (incidence T e j) using 1
    simp
    ring
  convert (HasDerivAt.sum (u := Finset.univ) (fun e _ => term e)).neg using 1
  funext s
  simp only [Finset.sum_apply, Pi.neg_apply]
  rfl

def paired (x y : Fin m → Fin n) : Prop :=
  Function.Bijective (fun e => (x e, y e))

def tally (x y : Fin m → Fin n) (K : Fin m → ℝ) (i j : Fin n) :=
  ∑ e, hit i (x e) * (K e * hit j (y e))

theorem single {x y : Fin m → Fin n} (h : paired x y)
    (K : Fin m → ℝ) (i j : Fin n) (c : ℝ)
    (hc : ∀ e, x e = i → y e = j → K e = c) : tally x y K i j = c := by
  have one : (∑ e, hit i (x e) * hit j (y e)) = 1 := by
    let p := Equiv.ofBijective (fun e => (x e, y e)) h
    refine (p.sum_comp (fun u => hit i u.1 * hit j u.2)).trans ?_
    simp [Fintype.sum_prod_type, hit]
  calc
    _ = ∑ e, hit i (x e) * hit j (y e) * c := by
      refine Finset.sum_congr rfl fun e _ => ?_
      by_cases hx : i = x e
      · by_cases hy : j = y e
        · rw [hc e hx.symm hy.symm]
          ring
        · simp [hit, hy]
      · simp [hit, hx]
    _ = c := by rw [← Finset.sum_mul, one, one_mul]

theorem same (x : Fin m → Fin n) (K : Fin m → ℝ) (h : b ≠ j) :
    tally x x K b j = 0 := by
  refine Finset.sum_eq_zero fun e _ => ?_
  by_cases hx : b = x e
  · simp [hit, ← hx, h.symm]
  · simp [hit, hx]

theorem flip (x y : Fin m → Fin n) (K : Fin m → ℝ) :
    tally x y K b j = tally y x K j b := by
  refine Finset.sum_congr rfl fun _ _ => ?_
  ring

def weight (a : Fin n) (k d u : ℝ) (x y z : Fin n) :=
  k - d * (hit a x + hit a y) - u * hit a z

theorem operandResult {x y z : Fin m → Fin n} {op : Fin n → Fin n → Fin n}
    (h : paired x z) (rows : ∀ e, z e = op (x e) (y e))
    (cancel : ∀ i, Function.Injective (op i))
    (h1 : a ≠ b) (h2 : a ≠ j) (k d u : ℝ) :
    tally x z (fun e => weight a k d u (x e) (y e) (z e)) b j =
      k - d * hit j (op b a) := by
  refine single h _ b j _ fun e hx hz => ?_
  have he : j = op b (y e) := by rw [← hx, ← hz, rows]
  have hc : j = op b a ↔ a = y e := he ▸ ((cancel b).eq_iff.trans eq_comm)
  simp [weight, hx, hz, hit, h1, h2, hc]

def score (op : Fin n → Fin n → Fin n) (a b j : Fin n) (k d u : ℝ) :=
  2 * (k - d * (hit j (op a b) + hit b (op a j)) + u * hit a (op b j))

/-- Exactly one row for every pair of roles. The operation is commutative
and each row reports its two operands' true result. -/
structure Table (T : Rows n m) (op : Fin n → Fin n → Fin n) : Prop where
  xy : paired (fun e => (T e).2.1) (fun e => (T e).2.2)
  xz : paired (fun e => (T e).2.1) (fun e => (T e).1)
  yz : paired (fun e => (T e).2.2) (fun e => (T e).1)
  rows : ∀ e, (T e).1 = op (T e).2.1 (T e).2.2
  comm : ∀ i l, op i l = op l i

variable {T : Rows n m} {op : Fin n → Fin n → Fin n}

theorem cancellation (h : Table T op) (i : Fin n) : Function.Injective (op i) := by
  intro p q hpq
  obtain ⟨e, he⟩ := h.xy.2 (i,p)
  obtain ⟨f, hf⟩ := h.xy.2 (i,q)
  change ((T e).2.1, (T e).2.2) = (i, p) at he
  change ((T f).2.1, (T f).2.2) = (i, q) at hf
  rw [Prod.mk.injEq] at he hf
  have eq : e = f := by
    apply h.xz.1
    simp only [h.rows, he.1, he.2, hf.1, hf.2, hpq]
  exact he.2.symm.trans (eq ▸ hf.2)

def roleWeights (T : Rows n m) (K : Fin m → ℝ) (a b j : Fin n) (k d u : ℝ) :=
  ∀ e, incidence T e b * incidence T e j ≠ 0 →
    K e = weight a k d u (T e).2.1 (T e).2.2 (T e).1

/-- The product and its inverse both lower the score when d is positive.
The output term can break their tie. -/
theorem exactResponse (h : Table T op) {K : Fin m → ℝ} {k d u : ℝ}
    (hab : a ≠ b) (haj : a ≠ j) (hbj : b ≠ j) (hw : roleWeights T K a b j k d u) :
    response T K b j = score op a b j k d u := by
  let x := fun e => (T e).2.1
  let y := fun e => (T e).2.2
  let z := fun e => (T e).1
  let w := fun e => weight a k d u (x e) (y e) (z e)
  have reduce : response T K b j = response T w b j := by
    unfold response
    congr 1
    refine Finset.sum_congr rfl fun e _ => ?_
    by_cases he : incidence T e b * incidence T e j = 0
    · rcases mul_eq_zero.mp he with he | he <;> simp [he]
    · rw [hw e he]
  have xy {i l : Fin n} (hi : a ≠ i) (hl : a ≠ l) :
      tally x y w i l = k - u * hit a (op i l) := by
    refine single h.xy w i l _ fun e hi' hl' => ?_
    simp only [w, weight, x, y, z, h.rows, hi', hl']
    simp [hit, hi, hl]
  have xz {i l : Fin n} (hi : a ≠ i) (hl : a ≠ l) :
      tally x z w i l = k - d * hit l (op a i) := by
    rw [h.comm a i]
    exact operandResult h.xz h.rows (cancellation h) hi hl k d u
  have yz {i l : Fin n} (hi : a ≠ i) (hl : a ≠ l) :
      tally y z w i l = k - d * hit l (op a i) := by
    have rev (e) : z e = op (y e) (x e) := (h.rows e).trans (h.comm _ _)
    have swap : w = fun e => weight a k d u (y e) (x e) (z e) := by
      funext e
      simp only [w, weight, add_comm (hit a (x e))]
    rw [swap, h.comm a i]
    exact operandResult h.yz rev (cancellation h) hi hl k d u
  rw [reduce]
  change -(∑ e, (hit b (x e) + hit b (y e) - hit b (z e)) *
    (w e * (hit j (x e) + hit j (y e) - hit j (z e)))) = _
  simp only [sub_mul, add_mul, mul_sub, mul_add, Finset.sum_sub_distrib,
    Finset.sum_add_distrib]
  change -(tally x x w b j + tally y x w b j - tally z x w b j +
    (tally x y w b j + tally y y w b j - tally z y w b j) -
    (tally x z w b j + tally y z w b j - tally z z w b j)) = _
  rw [same x w hbj, same y w hbj, same z w hbj,
      flip y x, flip z x, flip z y, xy hab haj, xy haj hab, xz hab haj, xz haj hab,
      yz hab haj, yz haj hab, h.comm j b]
  unfold score
  ring

/-- If product and left division differ, the single output term decides
their relative response. Removing that contrast gives equality. -/
theorem answerGap (h : Table T op) {K : Fin m → ℝ} {k d u : ℝ} {p q : Fin n}
    (hp : op a b = p) (hq : op a q = b) (hpq : p ≠ q)
    (hab : a ≠ b) (hap : a ≠ p) (haq : a ≠ q) (hbp : b ≠ p) (hbq : b ≠ q)
    (wp : roleWeights T K a b p k d u) (wq : roleWeights T K a b q k d u) :
    response T K b p - response T K b q =
      2 * u * (hit a (op b p) - hit a (op b q)) := by
  have hne : b ≠ op a p := fun e => hpq ((cancellation h a) (e.symm.trans hq.symm))
  rw [exactResponse h hab hap hbp wp, exactResponse h hab haq hbq wq]
  simp only [score, hp, hq, hit, if_neg hne, if_neg hpq.symm]
  ring

/-- Reversing the permutation of products by a swaps the two input
indicators. With the same output-a cells and strength classes, this
read cannot see which direction the permutation runs. -/
theorem twinResponse {U : Rows n m} {other : Fin n → Fin n → Fin n}
    (h : Table T op) (g : Table U other) {K L : Fin m → ℝ} {k d u : ℝ}
    (hab : a ≠ b) (haj : a ≠ j) (hbj : b ≠ j)
    (hw : roleWeights T K a b j k d u) (gw : roleWeights U L a b j k d u)
    (rev : ∀ i, other a (op a i) = i)
    (outputs : a = op b j ↔ a = other b j) :
    response T K b j = response U L b j := by
  have swap (p q : Fin n) : p = op a q ↔ q = other a p := by
    constructor
    · rintro rfl
      exact (rev q).symm
    · intro e
      exact cancellation g a ((rev q).trans e).symm
  rw [exactResponse h hab haj hbj hw, exactResponse g hab haj hbj gw]
  simp only [score, hit, swap j b, swap b j, outputs]
  ring

/-- When the input contrast exceeds a nonnegative output contrast, either
candidate beats every outsider covered by the same strength premise. -/
theorem separation (h : Table T op) {K : Fin m → ℝ} {k d u : ℝ} {i : Fin n}
    (hu : 0 ≤ u) (hd : u < d)
    (hab : a ≠ b) (hai : a ≠ i) (haj : a ≠ j) (hbi : b ≠ i) (hbj : b ≠ j)
    (wi : roleWeights T K a b i k d u) (wj : roleWeights T K a b j k d u)
    (candidate : i = op a b ∨ b = op a i)
    (outside : j ≠ op a b) (outsideInv : b ≠ op a j) :
    response T K b i < response T K b j := by
  rw [exactResponse h hab hai hbi wi, exactResponse h hab haj hbj wj]
  simp only [score, hit, if_neg outside, if_neg outsideInv]
  rcases candidate with hi | hi <;> rw [if_pos hi] <;> split_ifs <;> linarith

#print axioms readDerivative
#print axioms single
#print axioms same
#print axioms flip
#print axioms operandResult
#print axioms cancellation
#print axioms exactResponse
#print axioms answerGap
#print axioms twinResponse
#print axioms separation

end
end Platonic.Inversion
