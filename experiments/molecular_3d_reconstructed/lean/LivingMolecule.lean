import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Foundation.Rung0_Substrate.JointCoherenceAscent

/-!
# M3D-16 · Living Intra-Molecular Free-Capital Dynamics & Rank-Matched Controls

PROVEN (Lean 4) under stated mathematical premises, directly extending
`Foundation.Rung0.JointCoherenceAscent` to unit-vector molecular oscillators
`u_i ∈ S^{d-1}` with fixed nematic crowding penalty `λ` and bulk CLR mobility:

1. **Orthogonal initialization escape (`U(0) = I_n`):** For any symmetric
   zero-diagonal coupling matrix `K`, the identity start has exact tangent
   direction `K`, alignment growth `d/dt ⟨K, G⟩ = 2μ ‖K‖_F² ≥ 0`, and zero
   initial Frobenius-Gram derivative `d/dt ‖G‖_F² = 0`.
2. **Vector free-capital joint ascent (`vector_free_capital_ascent`):**
   Along any smooth trajectory of unit vectors and positive supported couplings
   evolving jointly under tangent-projected Nematic-Lohe flow and Foundation's
   `clrDrift`, the joint free coherence capital `ℱ_λ(U, K)` has exact
   nonnegative derivative.
3. **Atom-permutation equivariance & invariant interaction spectra:**
   Simultaneous oscillator and coupling updates commute with atom relabeling
   `σ : Equiv.Perm (Fin n)` by induction on step count, and the bilinear
   interaction spectrum `∑_{i,j} W_{ij} f_i f_j ψ(d_{ij})` is invariant under
   both atom permutation and distance-preserving isometries.
4. **Rank-matched sharpening conservation:** Permuting a query's edge weights
   conserves total mass, squared `ℓ₂` norm, and inverse participation
   concentration `n_eff = (∑ w)² / ∑ w²`.

These theorems verify the mathematical structure of the M3D-16 dynamics and
controls; empirical predictive value on the 1,011-drug cohort is tested
separately.
-/

namespace Molecular3D.LivingMolecule

open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent

noncomputable section

section Vectors

variable {n d : ℕ}

/-- Euclidean inner product on `Fin d → ℝ`. -/
def dot (x y : Fin d → ℝ) : ℝ := ∑ a : Fin d, x a * y a

/-- Gram / alignment matrix `G_{ij} = u_i · u_j`. -/
def gram (u : Fin n → Fin d → ℝ) (i j : Fin n) : ℝ := dot (u i) (u j)

/-- Tangent projection of `v` onto `T_x S^{d-1}` at a unit vector `x`. -/
def tangentProj (v x : Fin d → ℝ) (a : Fin d) : ℝ := v a - dot v x * x a

theorem dot_comm (x y : Fin d → ℝ) : dot x y = dot y x := by
  unfold dot
  refine Finset.sum_congr rfl fun a _ => mul_comm _ _

theorem dot_nonneg (x : Fin d → ℝ) : 0 ≤ dot x x := by
  unfold dot
  exact Finset.sum_nonneg fun a _ => mul_self_nonneg (x a)

/-- For a unit vector `x`, `⟨v, Π_x v⟩ = ‖Π_x v‖²`. -/
theorem dot_tangentProj_eq_norm_sq (v x : Fin d → ℝ) (hx : dot x x = 1) :
    dot v (tangentProj v x) = dot (tangentProj v x) (tangentProj v x) := by
  simp only [dot, tangentProj] at *
  have h1 : ∑ a : Fin d, v a * (v a - (∑ b, v b * x b) * x a) =
      (∑ a, v a * v a) - (∑ b, v b * x b) ^ 2 := by
    have hsplit : ∀ a : Fin d,
        v a * (v a - (∑ b, v b * x b) * x a) =
          v a * v a - (∑ b, v b * x b) * (v a * x a) := fun a => by ring
    simp_rw [hsplit, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  have h2 : ∑ a : Fin d, (v a - (∑ b, v b * x b) * x a) * (v a - (∑ b, v b * x b) * x a) =
      (∑ a, v a * v a) - 2 * (∑ b, v b * x b) ^ 2 + (∑ b, v b * x b) ^ 2 * (∑ a, x a * x a) := by
    have hsplit : ∀ a : Fin d,
        (v a - (∑ b, v b * x b) * x a) * (v a - (∑ b, v b * x b) * x a) =
          v a * v a - 2 * (∑ b, v b * x b) * (v a * x a) +
            (∑ b, v b * x b) ^ 2 * (x a * x a) := fun a => by ring
    simp_rw [hsplit, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  rw [h1, h2, hx]
  ring

end Vectors

/-! ### 1. Orthogonal Initialization Escape (`U(0) = I_n`) -/

section InitEscape

variable {n : ℕ}

/-- Identity initialization `U(0) = I_n` on `(S^{n-1})^n`. -/
def idMat (i a : Fin n) : ℝ := if i = a then 1 else 0

/-- Unprojected Nematic-Lohe gradient `g_i = ∑_j K_{ij} u_j − λ ∑_j (u_i·u_j) u_j`. -/
def rawGrad (K : Fin n → Fin n → ℝ) (lam : ℝ) (u : Fin n → Fin n → ℝ) (i a : Fin n) : ℝ :=
  (∑ j : Fin n, K i j * u j a) - lam * (∑ j : Fin n, gram u i j * u j a)

theorem gram_idMat (i j : Fin n) : gram (idMat (n := n)) i j = if i = j then 1 else 0 := by
  unfold gram dot idMat
  have h : ∀ a : Fin n,
      (if i = a then (1 : ℝ) else 0) * (if j = a then 1 else 0) =
        if a = i then (if i = j then 1 else 0) else 0 := by
    intro a
    by_cases hia : i = a <;> by_cases hja : j = a <;> by_cases hij : i = j
    all_goals simp_all [eq_comm]
  simp_rw [h, Finset.sum_ite_eq' Finset.univ i]
  simp

theorem idMat_unit (i : Fin n) : dot (idMat (n := n) i) (idMat (n := n) i) = 1 := by
  simpa [gram] using gram_idMat (n := n) i i

/-- At `U = I_n` with zero-diagonal `K`, the tangent-projected gradient equals `K` identically. -/
theorem tangentProj_rawGrad_idMat (K : Fin n → Fin n → ℝ) (hdiag : ∀ i, K i i = 0)
    (lam : ℝ) (i a : Fin n) :
    tangentProj (rawGrad K lam idMat i) (idMat i) a = K i a := by
  have hraw : ∀ b : Fin n, rawGrad K lam idMat i b = K i b - lam * (if i = b then 1 else 0) := by
    intro b
    unfold rawGrad
    have hs1 : ∑ j : Fin n, K i j * idMat j b = K i b := by
      unfold idMat
      have : ∀ j : Fin n, K i j * (if j = b then (1 : ℝ) else 0) = if j = b then K i j else 0 := by
        intro j; split_ifs <;> ring
      simp_rw [this, Finset.sum_ite_eq' Finset.univ b]
      simp
    have hs2 : ∑ j : Fin n, gram idMat i j * idMat j b = if i = b then 1 else 0 := by
      have : ∀ j : Fin n, gram idMat i j * idMat j b =
          if j = i then (if i = b then 1 else 0) else 0 := by
        intro j
        rw [gram_idMat]
        unfold idMat
        by_cases hij : i = j
        · subst hij; by_cases hib : i = b <;> simp [hib]
        · have hji : j ≠ i := Ne.symm hij
          simp [hij, hji]
      simp_rw [this, Finset.sum_ite_eq' Finset.univ i]
      simp
    rw [hs1, hs2]
  unfold tangentProj
  rw [hraw a]
  have hdot : dot (rawGrad K lam idMat i) (idMat i) = -lam := by
    unfold dot
    have : ∀ b : Fin n, rawGrad K lam idMat i b * idMat i b =
        if b = i then K i b - lam else 0 := by
      intro b
      rw [hraw b]
      unfold idMat
      by_cases hbi : b = i
      · subst hbi; simp
      · have hib : i ≠ b := Ne.symm hbi
        simp [hbi, hib]
    simp_rw [this, Finset.sum_ite_eq' Finset.univ i]
    simp [hdiag i]
  rw [hdot]
  unfold idMat
  by_cases hia : i = a
  · simp [hia]
  · simp [hia]

/-- Exact initial derivatives at `U(0) = I_n` under `u̇_i = μ K_i`:
`d/dt G_{ij} = 2μ K_{ij}`, `d/dt ⟨K, G⟩ = 2μ ‖K‖_F² ≥ 0`, and `d/dt ‖G‖_F² = 0`. -/
theorem orthogonal_init_escape (K : Fin n → Fin n → ℝ) (hsym : ∀ i j, K i j = K j i)
    (hdiag : ∀ i, K i i = 0) (μ : ℝ) (U : ℝ → Fin n → Fin n → ℝ)
    (hU0 : U 0 = idMat)
    (hUd : ∀ i a, HasDerivAt (fun s => U s i a) (μ * K i a) 0) :
    (∀ i j, HasDerivAt (fun s => gram (U s) i j) (2 * μ * K i j) 0) ∧
    HasDerivAt (fun s => ∑ i, ∑ j, K i j * gram (U s) i j)
      (2 * μ * ∑ i, ∑ j, K i j ^ 2) 0 ∧
    HasDerivAt (fun s => ∑ i, ∑ j, gram (U s) i j ^ 2) 0 0 := by
  have hG : ∀ i j, HasDerivAt (fun s => gram (U s) i j) (2 * μ * K i j) 0 := by
    intro i j
    have hterm : ∀ a : Fin n, HasDerivAt (fun s => U s i a * U s j a)
        ((μ * K i a) * idMat j a + idMat i a * (μ * K j a)) 0 := by
      intro a
      simpa [hU0] using (hUd i a).fun_mul (hUd j a)
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun a _ => hterm a
    have hval : ∑ a : Fin n, ((μ * K i a) * idMat j a + idMat i a * (μ * K j a)) = 2 * μ * K i j := by
      rw [Finset.sum_add_distrib]
      have s1 : ∑ a : Fin n, (μ * K i a) * idMat j a = μ * K i j := by
        unfold idMat
        have : ∀ a : Fin n, (μ * K i a) * (if j = a then (1 : ℝ) else 0) =
            if a = j then μ * K i a else 0 := by
          intro a; by_cases h : a = j <;> simp_all [eq_comm]
        simp_rw [this, Finset.sum_ite_eq' Finset.univ j]; simp
      have s2 : ∑ a : Fin n, idMat i a * (μ * K j a) = μ * K j i := by
        unfold idMat
        have : ∀ a : Fin n, (if i = a then (1 : ℝ) else 0) * (μ * K j a) =
            if a = i then μ * K j a else 0 := by
          intro a; by_cases h : a = i <;> simp_all [eq_comm]
        simp_rw [this, Finset.sum_ite_eq' Finset.univ i]; simp
      rw [s1, s2, hsym j i]; ring
    simpa [gram, dot, hval] using hsum
  have hA : HasDerivAt (fun s => ∑ i, ∑ j, K i j * gram (U s) i j)
      (2 * μ * ∑ i, ∑ j, K i j ^ 2) 0 := by
    have hinner : ∀ i : Fin n, HasDerivAt (fun s => ∑ j, K i j * gram (U s) i j)
        (∑ j, K i j * (2 * μ * K i j)) 0 := fun i =>
      HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hG i j).const_mul (K i j)
    have houter := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hinner i
    have hval : ∑ i : Fin n, ∑ j : Fin n, K i j * (2 * μ * K i j) =
        2 * μ * ∑ i : Fin n, ∑ j : Fin n, K i j ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    simpa [hval] using houter
  have hB : HasDerivAt (fun s => ∑ i, ∑ j, gram (U s) i j ^ 2) 0 0 := by
    have hsq : ∀ i j, HasDerivAt (fun s => gram (U s) i j ^ 2) 0 0 := by
      intro i j
      have hd := (hG i j).fun_pow 2
      have h0 : 2 * gram (U 0) i j * (2 * μ * K i j) = 0 := by
        rw [hU0, gram_idMat]
        by_cases hij : i = j
        · subst hij; simp [hdiag i]
        · simp [hij]
      have hd' : HasDerivAt (fun s => gram (U s) i j ^ 2)
          (2 * gram (U 0) i j * (2 * μ * K i j)) 0 := by
        simpa using hd
      rwa [h0] at hd'
    have hinner : ∀ i : Fin n, HasDerivAt (fun s => ∑ j, gram (U s) i j ^ 2) 0 0 := by
      intro i
      simpa using HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hsq i j
    simpa using HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hinner i
  exact ⟨hG, hA, hB⟩

end InitEscape

/-! ### 2. Exact Vector Free-Capital Joint Ascent (`ℱ_λ(U, K)`) -/

section VectorFreeCapital

variable {n d : ℕ}

/-- Support-masked coupling contribution to atom `i`'s gradient. -/
def supportGrad (S : Finset (Fin n × Fin n)) (K : Fin n → Fin n → ℝ) (lam : ℝ)
    (u : Fin n → Fin d → ℝ) (i : Fin n) (a : Fin d) : ℝ :=
  (∑ j : Fin n, (if (i, j) ∈ S then K i j else 0) * u j a) -
    lam * (∑ j : Fin n, dot (u i) (u j) * u j a)

/-- Joint vector free coherence capital with fixed nematic crowding penalty `λ`:
`ℱ_λ(U, K) = ½ ∑_{(i,j)∈S} K_{ij}(u_i·u_j) − ½ ∑_{(i,j)∈S} clrCost_r(K_{ij}) − (λ/4) ∑_{i,j} (u_i·u_j)²`. -/
def vecFreeCapital (S : Finset (Fin n × Fin n)) (r lam : ℝ)
    (u : Fin n → Fin d → ℝ) (K : Fin n → Fin n → ℝ) : ℝ :=
  (1 / 2) * (∑ p ∈ S, K p.1 p.2 * dot (u p.1) (u p.2)) -
    (1 / 2) * (∑ p ∈ S, clrCost r (K p.1 p.2)) -
    (lam / 4) * (∑ i : Fin n, ∑ j : Fin n, dot (u i) (u j) ^ 2)

private theorem hasDerivAt_dot (x y : ℝ → Fin d → ℝ) (dx dy : Fin d → ℝ) (t : ℝ)
    (hx : ∀ a, HasDerivAt (fun s => x s a) (dx a) t)
    (hy : ∀ a, HasDerivAt (fun s => y s a) (dy a) t) :
    HasDerivAt (fun s => dot (x s) (y s)) (dot dx (y t) + dot (x t) dy) t := by
  unfold dot
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun a _ => (hx a).fun_mul (hy a)
  simpa [Finset.sum_add_distrib] using h

/-- **VECTOR FREE-CAPITAL JOINT ASCENT.**
On any symmetric edge support `S`, along any smooth trajectory of unit vectors `U(t) ∈ (S^{d-1})^n`
and positive symmetric couplings `K(t)` evolving jointly under projected Nematic-Lohe flow
`u̇_i = μ Π_{u_i}(g_i)` and Foundation's bulk CLR `K̇_{ij} = clrDrift η r (u_i·u_j) K_{ij}`,
the free coherence capital `ℱ_λ(U, K)` has exact nonnegative derivative:
`μ ∑_i ‖Π_{u_i}(g_i)‖² + ½ ∑_{(i,j)∈S} clrMobility η K_{ij} (clrCostSlope r K_{ij} − u_i·u_j)² ≥ 0`. -/
theorem vector_free_capital_ascent (S : Finset (Fin n × Fin n))
    (hS_sym : ∀ i j, (i, j) ∈ S ↔ (j, i) ∈ S)
    (μ η r lam t : ℝ) (hμ : 0 ≤ μ) (hη : 0 ≤ η) (hr : r ≠ 0)
    (U : ℝ → Fin n → Fin d → ℝ) (K : ℝ → Fin n → Fin n → ℝ)
    (hunit : ∀ i, dot (U t i) (U t i) = 1)
    (hK_sym : ∀ i j, K t i j = K t j i)
    (hK_pos : ∀ p ∈ S, 0 < K t p.1 p.2)
    (hU : ∀ i a, HasDerivAt (fun s => U s i a)
      (μ * tangentProj (supportGrad S (K t) lam (U t) i) (U t i) a) t)
    (hK : ∀ p ∈ S, HasDerivAt (fun s => K s p.1 p.2)
      (clrDrift η r (dot (U t p.1) (U t p.2)) (K t p.1 p.2)) t) :
    HasDerivAt (fun s => vecFreeCapital S r lam (U s) (K s))
      (μ * ∑ i : Fin n, dot (tangentProj (supportGrad S (K t) lam (U t) i) (U t i))
                            (tangentProj (supportGrad S (K t) lam (U t) i) (U t i)) +
        (1 / 2) * ∑ p ∈ S, clrMobility η (K t p.1 p.2) *
          (clrCostSlope r (K t p.1 p.2) - dot (U t p.1) (U t p.2)) ^ 2) t ∧
    0 ≤ deriv (fun s => vecFreeCapital S r lam (U s) (K s)) t := by
  set dU : Fin n → Fin d → ℝ :=
    fun i a => μ * tangentProj (supportGrad S (K t) lam (U t) i) (U t i) a
  set dK : Fin n → Fin n → ℝ :=
    fun i j => clrDrift η r (dot (U t i) (U t j)) (K t i j)
  -- 1. Derivative of the alignment term ½ ∑_{p∈S} K_p (u_{p.1} · u_{p.2})
  have hA_term : ∀ p ∈ S, HasDerivAt (fun s => K s p.1 p.2 * dot (U s p.1) (U s p.2))
      (dK p.1 p.2 * dot (U t p.1) (U t p.2) +
        K t p.1 p.2 * (dot (dU p.1) (U t p.2) + dot (U t p.1) (dU p.2))) t := by
    intro p hp
    exact (hK p hp).fun_mul (hasDerivAt_dot (fun s => U s p.1) (fun s => U s p.2)
      (dU p.1) (dU p.2) t (hU p.1) (hU p.2))
  have hA := (HasDerivAt.fun_sum (u := S) hA_term).const_mul (1 / 2)
  -- 2. Derivative of the CLR maintenance cost ½ ∑_{p∈S} clrCost r (K_p)
  have hC_term : ∀ p ∈ S, HasDerivAt (fun s => clrCost r (K s p.1 p.2))
      (clrCostSlope r (K t p.1 p.2) * dK p.1 p.2) t := by
    intro p hp
    exact (clrCost_hasDerivAt r (K t p.1 p.2) (hK_pos p hp)).comp t (hK p hp)
  have hC := (HasDerivAt.fun_sum (u := S) hC_term).const_mul (1 / 2)
  -- 3. Derivative of the nematic crowding penalty (λ/4) ∑_{i,j} (u_i · u_j)²
  have hN_term : ∀ i j : Fin n, HasDerivAt (fun s => dot (U s i) (U s j) ^ 2)
      (2 * dot (U t i) (U t j) * (dot (dU i) (U t j) + dot (U t i) (dU j))) t := by
    intro i j
    have hd := (hasDerivAt_dot (fun s => U s i) (fun s => U s j) (dU i) (dU j) t (hU i) (hU j)).fun_pow 2
    simpa using hd
  have hN := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hN_term i j).const_mul (lam / 4)
  -- Combine all three terms
  have hF := (hA.fun_sub hC).fun_sub hN
  -- Algebraic simplification of the U-derivative via symmetry of S and K
  have hU_align : (1 / 2) * ∑ p ∈ S, K t p.1 p.2 * (dot (dU p.1) (U t p.2) + dot (U t p.1) (dU p.2)) =
      ∑ i : Fin n, ∑ j : Fin n, (if (i, j) ∈ S then K t i j else 0) * dot (dU i) (U t j) := by
    have hsplit : ∑ p ∈ S, K t p.1 p.2 * (dot (dU p.1) (U t p.2) + dot (U t p.1) (dU p.2)) =
        (∑ p ∈ S, K t p.1 p.2 * dot (dU p.1) (U t p.2)) +
        (∑ p ∈ S, K t p.1 p.2 * dot (U t p.1) (dU p.2)) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun p _ => by ring
    have hswap : ∑ p ∈ S, K t p.1 p.2 * dot (U t p.1) (dU p.2) =
        ∑ p ∈ S, K t p.1 p.2 * dot (dU p.1) (U t p.2) := by
      refine Finset.sum_nbij (fun p => (p.2, p.1)) ?_ ?_ ?_ ?_
      · intro p hp; exact (hS_sym p.1 p.2).mp hp
      · intro p1 _ p2 _ h; cases p1; cases p2; simp_all
      · intro q hq; exact ⟨(q.2, q.1), (hS_sym q.2 q.1).mpr hq, by simp⟩
      · intro p _; rw [hK_sym p.1 p.2, dot_comm (U t p.1) (dU p.2)]
    rw [hsplit, hswap]
    have hfull : ∑ p ∈ S, K t p.1 p.2 * dot (dU p.1) (U t p.2) =
        ∑ i : Fin n, ∑ j : Fin n, (if (i, j) ∈ S then K t i j else 0) * dot (dU i) (U t j) := by
      rw [← Finset.sum_product']
      have hfilt : (Finset.univ ×ˢ Finset.univ).filter (fun p : Fin n × Fin n => p ∈ S) = S := by
        ext p; simp
      have hite : ∀ p : Fin n × Fin n,
          (if (p.1, p.2) ∈ S then K t p.1 p.2 else 0) * dot (dU p.1) (U t p.2) =
            if p ∈ S then K t p.1 p.2 * dot (dU p.1) (U t p.2) else 0 := by
        intro p; cases p; split_ifs <;> ring
      simp_rw [hite, ← Finset.sum_filter, hfilt]
    rw [hfull]; ring
  have hU_crowd : (lam / 4) * ∑ i : Fin n, ∑ j : Fin n,
        2 * dot (U t i) (U t j) * (dot (dU i) (U t j) + dot (U t i) (dU j)) =
      lam * ∑ i : Fin n, ∑ j : Fin n, dot (U t i) (U t j) * dot (dU i) (U t j) := by
    have hsplit : ∑ i : Fin n, ∑ j : Fin n,
          2 * dot (U t i) (U t j) * (dot (dU i) (U t j) + dot (U t i) (dU j)) =
        (∑ i : Fin n, ∑ j : Fin n, 2 * dot (U t i) (U t j) * dot (dU i) (U t j)) +
        (∑ i : Fin n, ∑ j : Fin n, 2 * dot (U t i) (U t j) * dot (U t i) (dU j)) := by
      simp_rw [mul_add, Finset.sum_add_distrib]
    have hswap : ∑ i : Fin n, ∑ j : Fin n, 2 * dot (U t i) (U t j) * dot (U t i) (dU j) =
        ∑ i : Fin n, ∑ j : Fin n, 2 * dot (U t i) (U t j) * dot (dU i) (U t j) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [dot_comm (U t j) (U t i), dot_comm (U t j) (dU i)]
    rw [hsplit, hswap]
    have h2 : ∑ i : Fin n, ∑ j : Fin n, 2 * dot (U t i) (U t j) * dot (dU i) (U t j) =
        2 * ∑ i : Fin n, ∑ j : Fin n, dot (U t i) (U t j) * dot (dU i) (U t j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [h2]; ring
  have hU_total :
      (∑ i : Fin n, ∑ j : Fin n, (if (i, j) ∈ S then K t i j else 0) * dot (dU i) (U t j)) -
        lam * (∑ i : Fin n, ∑ j : Fin n, dot (U t i) (U t j) * dot (dU i) (U t j)) =
      μ * ∑ i : Fin n, dot (tangentProj (supportGrad S (K t) lam (U t) i) (U t i))
                           (tangentProj (supportGrad S (K t) lam (U t) i) (U t i)) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hgrad_dot : dot (supportGrad S (K t) lam (U t) i) (dU i) =
        (∑ j : Fin n, (if (i, j) ∈ S then K t i j else 0) * dot (dU i) (U t j)) -
          lam * (∑ j : Fin n, dot (U t i) (U t j) * dot (dU i) (U t j)) := by
      change ∑ a : Fin d, supportGrad S (K t) lam (U t) i a * dU i a = _
      unfold supportGrad
      simp_rw [sub_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
        (f := fun a j => (if (i, j) ∈ S then K t i j else 0) * U t j a * dU i a)]
      rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
        (f := fun a j => lam * (dot (U t i) (U t j) * U t j a) * dU i a)]
      congr 1
      · refine Finset.sum_congr rfl fun j _ => ?_
        change ∑ a : Fin d, (if (i, j) ∈ S then K t i j else 0) * U t j a * dU i a =
          (if (i, j) ∈ S then K t i j else 0) * ∑ a : Fin d, dU i a * U t j a
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => by ring
      · refine Finset.sum_congr rfl fun j _ => ?_
        change ∑ a : Fin d, lam * (dot (U t i) (U t j) * U t j a) * dU i a =
          lam * (dot (U t i) (U t j) * ∑ a : Fin d, dU i a * U t j a)
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => by ring
    rw [← hgrad_dot]
    have hscale : dot (supportGrad S (K t) lam (U t) i) (dU i) =
        μ * dot (supportGrad S (K t) lam (U t) i)
                (tangentProj (supportGrad S (K t) lam (U t) i) (U t i)) := by
      unfold dU dot
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hscale, dot_tangentProj_eq_norm_sq _ _ (hunit i)]
  -- Algebraic simplification of the K-derivative via Foundation's clrDrift_eq_mobility_form
  have hK_total :
      (1 / 2) * (∑ p ∈ S, dK p.1 p.2 * dot (U t p.1) (U t p.2)) -
        (1 / 2) * (∑ p ∈ S, clrCostSlope r (K t p.1 p.2) * dK p.1 p.2) =
      (1 / 2) * ∑ p ∈ S, clrMobility η (K t p.1 p.2) *
        (clrCostSlope r (K t p.1 p.2) - dot (U t p.1) (U t p.2)) ^ 2 := by
    rw [← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun p hp => ?_
    have hmob := clrDrift_eq_mobility_form η r (dot (U t p.1) (U t p.2)) (K t p.1 p.2)
      (hK_pos p hp) hr
    dsimp only [dK]
    rw [hmob]
    ring
  have hmain : HasDerivAt (fun s => vecFreeCapital S r lam (U s) (K s))
      (μ * ∑ i : Fin n, dot (tangentProj (supportGrad S (K t) lam (U t) i) (U t i))
                            (tangentProj (supportGrad S (K t) lam (U t) i) (U t i)) +
        (1 / 2) * ∑ p ∈ S, clrMobility η (K t p.1 p.2) *
          (clrCostSlope r (K t p.1 p.2) - dot (U t p.1) (U t p.2)) ^ 2) t := by
    convert hF using 1
    have hsplitA :
        (1 / 2) * ∑ p ∈ S, (dK p.1 p.2 * dot (U t p.1) (U t p.2) +
            K t p.1 p.2 * (dot (dU p.1) (U t p.2) + dot (U t p.1) (dU p.2))) =
        (1 / 2) * (∑ p ∈ S, dK p.1 p.2 * dot (U t p.1) (U t p.2)) +
        (1 / 2) * (∑ p ∈ S, K t p.1 p.2 * (dot (dU p.1) (U t p.2) + dot (U t p.1) (dU p.2))) := by
      rw [Finset.sum_add_distrib, mul_add]
    rw [hsplitA, hU_align, hU_crowd]
    linarith [hU_total, hK_total]
  refine ⟨hmain, ?_⟩
  rw [hmain.deriv]
  have h1 : 0 ≤ μ * ∑ i : Fin n, dot (tangentProj (supportGrad S (K t) lam (U t) i) (U t i))
                                     (tangentProj (supportGrad S (K t) lam (U t) i) (U t i)) :=
    mul_nonneg hμ (Finset.sum_nonneg fun i _ => dot_nonneg _)
  have h2 : 0 ≤ (1 / 2) * ∑ p ∈ S, clrMobility η (K t p.1 p.2) *
      (clrCostSlope r (K t p.1 p.2) - dot (U t p.1) (U t p.2)) ^ 2 :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun p hp =>
      mul_nonneg (clrMobility_nonneg η _ hη (hK_pos p hp)) (sq_nonneg _))
  exact add_nonneg h1 h2

end VectorFreeCapital

/-! ### 3. Atom-Permutation Equivariance & Invariant Interaction Spectra -/

section PermEquivariance

variable {n : ℕ}

def permMat (σ : Equiv.Perm (Fin n)) (M : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  M (σ i) (σ j)

def permVec (σ : Equiv.Perm (Fin n)) (v : Fin n → ℝ) (i : Fin n) : ℝ :=
  v (σ i)

theorem dot_permVec (σ : Equiv.Perm (Fin n)) (x y : Fin n → ℝ) :
    dot (permVec σ x) (permVec σ y) = dot x y := by
  unfold dot permVec
  exact Equiv.sum_comp σ fun a => x a * y a

theorem gram_permMat (σ : Equiv.Perm (Fin n)) (u : Fin n → Fin n → ℝ) :
    gram (permMat σ u) = permMat σ (gram u) := by
  funext i j
  exact dot_permVec σ (u (σ i)) (u (σ j))

theorem rawGrad_permMat (σ : Equiv.Perm (Fin n)) (K : Fin n → Fin n → ℝ) (lam : ℝ)
    (u : Fin n → Fin n → ℝ) :
    rawGrad (permMat σ K) lam (permMat σ u) = permMat σ (rawGrad K lam u) := by
  funext i a
  change (∑ j : Fin n, K (σ i) (σ j) * u (σ j) (σ a)) -
      lam * (∑ j : Fin n, gram (permMat σ u) i j * u (σ j) (σ a)) =
    (∑ j : Fin n, K (σ i) j * u j (σ a)) - lam * (∑ j : Fin n, gram u (σ i) j * u j (σ a))
  have h1 : ∑ j : Fin n, K (σ i) (σ j) * u (σ j) (σ a) = ∑ j : Fin n, K (σ i) j * u j (σ a) :=
    Equiv.sum_comp σ fun j => K (σ i) j * u j (σ a)
  have h2 : ∑ j : Fin n, gram (permMat σ u) i j * u (σ j) (σ a) =
      ∑ j : Fin n, gram u (σ i) j * u j (σ a) := by
    simp_rw [gram_permMat, permMat]
    exact Equiv.sum_comp σ fun j => gram u (σ i) j * u j (σ a)
  rw [h1, h2]

/-- Generalized normalized oscillator update: apply gradient evaluated at `(K_eval, u_eval)`
to base state `u_base` with step size `dt`, then row-L2 normalize. -/
def oscStep (μ lam dt : ℝ) (u_base K_eval u_eval : Fin n → Fin n → ℝ) (i a : Fin n) : ℝ :=
  let v := fun b => u_base i b + dt * μ * tangentProj (rawGrad K_eval lam u_eval i) (u_eval i) b
  v a / Real.sqrt (dot v v)

/-- Generalized entrywise CLR bond update: apply CLR drift evaluated at `(K_eval, u_eval)`
to base couplings `K_base` on the positive support `mask = (K0 > 0)`. -/
def clrStep (η r dt : ℝ) (K0 K_base K_eval u_eval : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  if K0 i j > 0 then K_base i j + dt * clrDrift η r (gram u_eval i j) (K_eval i j) else 0

/-- Exact matrix symmetrization `(K + Kᵀ) / 2`. -/
def symMat (K : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ := (K i j + K j i) / 2

theorem symMat_permMat (σ : Equiv.Perm (Fin n)) (K : Fin n → Fin n → ℝ) :
    symMat (permMat σ K) = permMat σ (symMat K) := by
  funext i j
  rfl

theorem oscStep_permMat (σ : Equiv.Perm (Fin n)) (μ lam dt : ℝ)
    (u_base K_eval u_eval : Fin n → Fin n → ℝ) :
    oscStep μ lam dt (permMat σ u_base) (permMat σ K_eval) (permMat σ u_eval) =
      permMat σ (oscStep μ lam dt u_base K_eval u_eval) := by
  funext i a
  unfold oscStep
  have htp : ∀ b : Fin n,
      tangentProj (rawGrad (permMat σ K_eval) lam (permMat σ u_eval) i) (permMat σ u_eval i) b =
        tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) (σ b) := by
    intro b
    unfold tangentProj
    rw [rawGrad_permMat]
    have hd : dot (permMat σ (rawGrad K_eval lam u_eval) i) (permMat σ u_eval i) =
        dot (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) :=
      dot_permVec σ (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i))
    rw [hd]
    rfl
  simp_rw [htp]
  have hnorm :
      dot (fun b => permMat σ u_base i b +
              dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) (σ b))
          (fun b => permMat σ u_base i b +
              dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) (σ b)) =
      dot (fun b => u_base (σ i) b +
              dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) b)
          (fun b => u_base (σ i) b +
              dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) b) :=
    dot_permVec σ
      (fun b => u_base (σ i) b +
          dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) b)
      (fun b => u_base (σ i) b +
          dt * μ * tangentProj (rawGrad K_eval lam u_eval (σ i)) (u_eval (σ i)) b)
  rw [hnorm]
  rfl

theorem clrStep_permMat (σ : Equiv.Perm (Fin n)) (η r dt : ℝ)
    (K0 K_base K_eval u_eval : Fin n → Fin n → ℝ) :
    clrStep η r dt (permMat σ K0) (permMat σ K_base) (permMat σ K_eval) (permMat σ u_eval) =
      permMat σ (clrStep η r dt K0 K_base K_eval u_eval) := by
  funext i j
  unfold clrStep
  rw [gram_permMat]
  rfl

/-- Exact explicit midpoint step matching `living3d_physics.evolve_molecule`:
half-step normalized `(U_mid, K_mid)`, full-step from base `(U, K)` evaluated at `(U_mid, K_mid)`,
followed by exact coupling symmetrization `symMat`. -/
def midpointStep (μ lam η r dt : ℝ) (K0 : Fin n → Fin n → ℝ)
    (state : (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ)) :
    (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ) :=
  let u := state.1
  let K := state.2
  let u_mid := oscStep μ lam (dt / 2) u K u
  let K_mid := clrStep η r (dt / 2) K0 K K u
  let u_next := oscStep μ lam dt u K_mid u_mid
  let K_next := symMat (clrStep η r dt K0 K K_mid u_mid)
  (u_next, K_next)

theorem midpointStep_permMat (σ : Equiv.Perm (Fin n)) (μ lam η r dt : ℝ)
    (K0 u K : Fin n → Fin n → ℝ) :
    midpointStep μ lam η r dt (permMat σ K0) (permMat σ u, permMat σ K) =
      (permMat σ (midpointStep μ lam η r dt K0 (u, K)).1,
       permMat σ (midpointStep μ lam η r dt K0 (u, K)).2) := by
  unfold midpointStep
  simp only [oscStep_permMat, clrStep_permMat, symMat_permMat]

/-- Explicit midpoint evolution iterated `m` times from `(U, K)`. -/
def midpointN (μ lam η r dt : ℝ) (K0 : Fin n → Fin n → ℝ) :
    ℕ → (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ) →
    (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ)
  | 0, state => state
  | m + 1, state => midpointN μ lam η r dt K0 m (midpointStep μ lam η r dt K0 state)

/-- Multi-step explicit midpoint evolution commutes with any atom relabeling `σ`. -/
theorem midpointN_permMat (σ : Equiv.Perm (Fin n)) (μ lam η r dt : ℝ) (m : ℕ)
    (K0 u K : Fin n → Fin n → ℝ) :
    midpointN μ lam η r dt (permMat σ K0) m (permMat σ u, permMat σ K) =
      (permMat σ (midpointN μ lam η r dt K0 m (u, K)).1,
       permMat σ (midpointN μ lam η r dt K0 m (u, K)).2) := by
  induction m generalizing u K with
  | zero => rfl
  | succ m ih =>
    simp only [midpointN, midpointStep_permMat]
    exact ih (midpointStep μ lam η r dt K0 (u, K)).1 (midpointStep μ lam η r dt K0 (u, K)).2

/-- Bilinear living interaction spectrum `∑_{i,j} W_{ij} f_i f_j ψ_{ij}`. -/
def interactionSpectrum (W : Fin n → Fin n → ℝ) (f : Fin n → ℝ) (ψ : Fin n → Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, W i j * f i * f j * ψ i j

/-- Exact invariance of the living interaction spectrum under atom permutation `σ`. -/
theorem interactionSpectrum_perm_invariant (σ : Equiv.Perm (Fin n))
    (W : Fin n → Fin n → ℝ) (f : Fin n → ℝ) (ψ : Fin n → Fin n → ℝ) :
    interactionSpectrum (permMat σ W) (permVec σ f) (permMat σ ψ) =
      interactionSpectrum W f ψ := by
  unfold interactionSpectrum permMat permVec
  have hinner : ∀ i : Fin n,
      ∑ j : Fin n, W (σ i) (σ j) * f (σ i) * f (σ j) * ψ (σ i) (σ j) =
        ∑ j : Fin n, W (σ i) j * f (σ i) * f j * ψ (σ i) j := fun i =>
    Equiv.sum_comp σ fun j => W (σ i) j * f (σ i) * f j * ψ (σ i) j
  simp_rw [hinner]
  exact Equiv.sum_comp σ fun i => ∑ j : Fin n, W i j * f i * f j * ψ i j

end PermEquivariance

/-! ### 4. Rank-Matched Sharpening Conservation -/

section RankMatched

variable {m : ℕ}

/-- Inverse participation concentration `n_eff = (∑ w)² / ∑ w²`. -/
def invParticipation (w : Fin m → ℝ) : ℝ :=
  (∑ i : Fin m, w i) ^ 2 / (∑ i : Fin m, w i ^ 2)

/-- Deterministic descending rank ordering with ascending index tie-break
(exact formal counterpart of `np.lexsort((idx, -x))`). -/
def CanonicalOrder (x : Fin m → ℝ) (π : Equiv.Perm (Fin m)) : Prop :=
  ∀ r₁ r₂ : Fin m, r₁ < r₂ →
    x (π r₂) < x (π r₁) ∨ (x (π r₁) = x (π r₂) ∧ π r₁ < π r₂)

/-- Rank-matched sharpening reassignment: index `i` receives the live weight
occupying `i`'s initial rank `π₀⁻¹(i)` in the sorted live ordering `π₁`. -/
def rankMatched (π₀ π₁ : Equiv.Perm (Fin m)) (w : Fin m → ℝ) (i : Fin m) : ℝ :=
  w (π₁ (π₀.symm i))

/-- Reassigning a query's edge weights via `rankMatched` preserves total mass,
squared `ℓ₂` norm, and effective neighbor concentration `n_eff` for ANY pair
of initial and final orderings `(π₀, π₁)`. -/
theorem rank_matched_conservation (π₀ π₁ : Equiv.Perm (Fin m)) (w : Fin m → ℝ) :
    (∑ i : Fin m, rankMatched π₀ π₁ w i) = (∑ i : Fin m, w i) ∧
    (∑ i : Fin m, rankMatched π₀ π₁ w i ^ 2) = (∑ i : Fin m, w i ^ 2) ∧
    invParticipation (rankMatched π₀ π₁ w) = invParticipation w := by
  let σ : Equiv.Perm (Fin m) := π₀.symm.trans π₁
  have h1 : ∑ i : Fin m, rankMatched π₀ π₁ w i = ∑ i : Fin m, w i :=
    Equiv.sum_comp σ w
  have h2 : ∑ i : Fin m, rankMatched π₀ π₁ w i ^ 2 = ∑ i : Fin m, w i ^ 2 :=
    Equiv.sum_comp σ fun i => w i ^ 2
  refine ⟨h1, h2, ?_⟩
  unfold invParticipation
  rw [h1, h2]

/-- The deterministic descending rank ordering with ascending index tie-break is unique. -/
theorem canonicalOrder_unique (x : Fin m → ℝ) (π τ : Equiv.Perm (Fin m))
    (hπ : CanonicalOrder x π) (hτ : CanonicalOrder x τ) : π = τ := by
  have hord : ∀ r₁ r₂ : Fin m, r₁ < r₂ → τ.symm (π r₁) < τ.symm (π r₂) := by
    intro r₁ r₂ hr
    by_contra hnot
    have hle : τ.symm (π r₂) ≤ τ.symm (π r₁) := le_of_not_gt hnot
    have hne : τ.symm (π r₂) ≠ τ.symm (π r₁) := by
      intro heq
      have : π r₂ = π r₁ := τ.symm.injective heq
      exact hr.ne' (π.injective this)
    have hlt : τ.symm (π r₂) < τ.symm (π r₁) := lt_of_le_of_ne hle hne
    have h1 := hπ r₁ r₂ hr
    have h2 := hτ (τ.symm (π r₂)) (τ.symm (π r₁)) hlt
    simp only [Equiv.apply_symm_apply] at h2
    rcases h1 with h1lt | ⟨h1eq, h1idx⟩ <;> rcases h2 with h2lt | ⟨h2eq, h2idx⟩
    · linarith
    · linarith
    · linarith
    · exact absurd h1idx (not_lt_of_gt h2idx)
  have hmono : StrictMono (fun r : Fin m => τ.symm (π r)) := fun _ _ hr => hord _ _ hr
  have hid : ∀ r : Fin m, τ.symm (π r) = r := by
    have hge : ∀ k : ℕ, ∀ r : Fin m, r.val = k → k ≤ (τ.symm (π r)).val := by
      intro k
      induction k with
      | zero => intro _ _; exact Nat.zero_le _
      | succ k ih =>
        intro r hr
        have hlt_m : k < m := by omega
        let rprev : Fin m := ⟨k, hlt_m⟩
        have hprev_lt : rprev < r := by change k < r.val; omega
        have h1 : k ≤ (τ.symm (π rprev)).val := ih rprev rfl
        have h2 : (τ.symm (π rprev)).val < (τ.symm (π r)).val := hmono hprev_lt
        omega
    have hinv_ord : ∀ r₁ r₂ : Fin m, r₁ < r₂ → π.symm (τ r₁) < π.symm (τ r₂) := by
      intro r₁ r₂ hr
      by_contra hnot
      have hle : π.symm (τ r₂) ≤ π.symm (τ r₁) := le_of_not_gt hnot
      have hne : π.symm (τ r₂) ≠ π.symm (τ r₁) := by
        intro heq; exact hr.ne' (τ.injective (π.symm.injective heq))
      have hlt : π.symm (τ r₂) < π.symm (τ r₁) := lt_of_le_of_ne hle hne
      have h1 := hτ r₁ r₂ hr
      have h2 := hπ (π.symm (τ r₂)) (π.symm (τ r₁)) hlt
      simp only [Equiv.apply_symm_apply] at h2
      rcases h1 with h1lt | ⟨h1eq, h1idx⟩ <;> rcases h2 with h2lt | ⟨h2eq, h2idx⟩
      · linarith
      · linarith
      · linarith
      · exact absurd h1idx (not_lt_of_gt h2idx)
    have hinv_mono : StrictMono (fun r : Fin m => π.symm (τ r)) := fun _ _ hr => hinv_ord _ _ hr
    have hge_inv : ∀ k : ℕ, ∀ r : Fin m, r.val = k → k ≤ (π.symm (τ r)).val := by
      intro k
      induction k with
      | zero => intro _ _; exact Nat.zero_le _
      | succ k ih =>
        intro r hr
        have hlt_m : k < m := by omega
        let rprev : Fin m := ⟨k, hlt_m⟩
        have hprev_lt : rprev < r := by change k < r.val; omega
        have h1 : k ≤ (π.symm (τ rprev)).val := ih rprev rfl
        have h2 : (π.symm (τ rprev)).val < (π.symm (τ r)).val := hinv_mono hprev_lt
        omega
    intro r
    have h1 : r.val ≤ (τ.symm (π r)).val := hge r.val r rfl
    have h2 : (τ.symm (π r)).val ≤ (π.symm (τ (τ.symm (π r)))).val :=
      hge_inv (τ.symm (π r)).val (τ.symm (π r)) rfl
    simp only [Equiv.apply_symm_apply, Equiv.symm_apply_apply] at h2
    exact Fin.ext (le_antisymm h2 h1)
  apply Equiv.ext
  intro r
  have := congrArg τ (hid r)
  simpa using this

/-- Live weights `w` preserve the canonical ordering of initial weights `x₀`. -/
def OrderPreserving (x₀ w : Fin m → ℝ) : Prop :=
  ∀ i j : Fin m,
    (x₀ j < x₀ i → w j < w i) ∧
    (x₀ i = x₀ j → i < j → w j < w i ∨ w i = w j)

/-- **Rank-Preservation Equivalence Theorem.**
If `π₀` is the canonical descending order of initial weights `x₀`, `π₁` is the canonical
descending order of live weights `w`, and `w` preserves the ordering of `x₀`, then
`rankMatched π₀ π₁ w = w` identically and every linear readout `∑_i w_i y_i` against
arbitrary anchor coefficients `y` is identically unchanged. -/
theorem rankMatched_eq_live_of_order_preserving (x₀ w y : Fin m → ℝ)
    (π₀ π₁ : Equiv.Perm (Fin m))
    (h₀ : CanonicalOrder x₀ π₀) (h₁ : CanonicalOrder w π₁)
    (hpres : OrderPreserving x₀ w) :
    (∀ i : Fin m, rankMatched π₀ π₁ w i = w i) ∧
    (∑ i : Fin m, rankMatched π₀ π₁ w i * y i) = (∑ i : Fin m, w i * y i) := by
  have hπ₀_for_w : CanonicalOrder w π₀ := by
    intro r₁ r₂ hr
    rcases h₀ r₁ r₂ hr with hlt | ⟨heq, hidx⟩
    · exact Or.inl ((hpres (π₀ r₁) (π₀ r₂)).1 hlt)
    · rcases (hpres (π₀ r₁) (π₀ r₂)).2 heq hidx with hwlt | hweq
      · exact Or.inl hwlt
      · exact Or.inr ⟨hweq, hidx⟩
  have hpeq : π₀ = π₁ := canonicalOrder_unique w π₀ π₁ hπ₀_for_w h₁
  have hpt : ∀ i : Fin m, rankMatched π₀ π₁ w i = w i := by
    intro i
    unfold rankMatched
    rw [← hpeq, Equiv.apply_symm_apply]
  refine ⟨hpt, ?_⟩
  refine Finset.sum_congr rfl fun i _ => by rw [hpt i]

end RankMatched

end

#print axioms orthogonal_init_escape
#print axioms vector_free_capital_ascent
#print axioms midpointN_permMat
#print axioms interactionSpectrum_perm_invariant
#print axioms rank_matched_conservation
#print axioms rankMatched_eq_live_of_order_preserving

end Molecular3D.LivingMolecule
