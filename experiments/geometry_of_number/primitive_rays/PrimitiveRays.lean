import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Linarith

/-!
# Recovering unlabeled generators from exact linear responses

The observations are vectors, with no supplied metric, labeling or axes.
The hypotheses describe a hidden representation used in the proof only.
-/

namespace Platonic.PrimitiveRays
noncomputable section

variable {E σ : Type*} [AddCommGroup E] [Module ℝ E] {d : ℕ}

def axis (i : Fin d) : Fin d → ℝ := fun j => if j = i then 1 else 0

/-- All finite nonnegative combinations of observed vectors. -/
def cone (p : σ → E) : Set E :=
  {y | ∃ (n : ℕ) (s : Fin n → σ) (w : Fin n → ℝ),
    (∀ j, 0 ≤ w j) ∧ ∑ j, w j • p (s j) = y}

/-- A nonzero cone vector lies on an extreme ray when every decomposition
inside the cone has its first term on that ray. Swapping terms covers both. -/
def extreme (C : Set E) (y : E) : Prop :=
  y ≠ 0 ∧ y ∈ C ∧ ∀ u ∈ C, ∀ v ∈ C, u + v = y → ∃ t : ℝ, 0 ≤ t ∧ u = t • y

/-- Pick the first observed point on an extreme ray by its positive scale. -/
def firstPoint (p : σ → E) (y : E) : Prop :=
  y ∈ Set.range p ∧ extreme (cone p) y ∧
    ∀ s (t : ℝ), 0 < t → p s = t • y → 1 ≤ t

variable (L : (Fin d → ℝ) →ₗ[ℝ] E)

def orthantImage : Set E := {y | ∃ x : Fin d → ℝ, (∀ j, 0 ≤ x j) ∧ L x = y}

theorem cone_eq (x : σ → Fin d → ℝ) (hx : ∀ s j, 0 ≤ x s j)
    (axes : ∀ i, ∃ s, x s = axis i) :
    cone (L ∘ x) = orthantImage L := by
  ext y
  constructor
  · rintro ⟨n,s,w,hw,rfl⟩
    refine ⟨∑ j, w j • x (s j), ?_, ?_⟩
    · intro i
      rw [Finset.sum_apply]
      exact Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (hx (s j) i)
    · simp [map_sum, map_smul]
  · rintro ⟨v,hv,rfl⟩
    choose s hs using axes
    refine ⟨d,s,v,hv,?_⟩
    have sum : ∑ i, v i • x (s i) = v := by
      funext j
      simp [Finset.sum_apply, hs, axis]
    simpa [map_sum, map_smul] using congrArg L sum

theorem extreme_iff (inj : Function.Injective L) (y : E) :
    extreme (orthantImage L) y ↔ ∃ i, ∃ r : ℝ, 0 < r ∧ y = r • L (axis i) := by
  constructor
  · rintro ⟨hne,⟨x,hx,rfl⟩,split⟩
    have pos : ∃ i, 0 < x i := by
      by_contra! h
      have hz : x = 0 := funext fun i => le_antisymm (h i) (hx i)
      exact hne (by rw [hz, map_zero])
    obtain ⟨i,hi⟩ := pos
    let u := x i • axis i
    have hu : ∀ j, 0 ≤ u j := by
      intro j
      by_cases h : j = i <;> simp [u, axis, h, hi.le]
    have hv : ∀ j, 0 ≤ (x-u) j := by
      intro j
      by_cases h : j = i <;> simp [u, axis, h, hx]
    obtain ⟨t,_,ht⟩ := split (L u) ⟨u, hu, rfl⟩ (L (x-u)) ⟨x-u, hv, rfl⟩
      (by rw [← map_add, add_sub_cancel])
    rw [← map_smul] at ht
    have eq := inj ht
    have at_i : x i = t * x i := by simpa [u, axis] using congrFun eq i
    have one : t = 1 := mul_right_cancel₀ hi.ne' (by rw [← at_i, one_mul])
    rw [one, one_smul] at eq
    exact ⟨i, x i, hi, by rw [← map_smul]; exact congrArg L eq.symm⟩
  · rintro ⟨i,r,hr,rfl⟩
    rw [← map_smul]
    refine ⟨?_, ⟨r • axis i, ?_, rfl⟩, ?_⟩
    · intro h
      rw [← map_zero L] at h
      have zero := congrFun (inj h) i
      exact hr.ne' (by simpa [axis] using zero)
    · intro j
      by_cases h : j = i <;> simp [axis, h, hr.le]
    · rintro _ ⟨u,hu,rfl⟩ _ ⟨v,hv,rfl⟩ h
      rw [← map_add] at h
      refine ⟨u i / r, div_nonneg (hu i) hr.le, ?_⟩
      rw [← map_smul]
      congr 1
      funext j
      by_cases hj : j = i
      · simp [hj, axis, div_mul_cancel₀ _ hr.ne']
      · have hsum : u j + v j = 0 := by simpa [axis, hj] using congrFun (inj h) j
        simp [axis, hj]
        linarith [hu j, hv j]

/-- Any positive factor count on a single axis has scale at least one. -/
theorem count_scale (inj : Function.Injective L) (x : Fin d → ℝ)
    (counts : ∀ j, ∃ k : ℕ, x j = (k : ℝ))
    (i : Fin d) {r : ℝ} (hr : 0 < r) (eq : L x = r • L (axis i)) :
    1 ≤ r := by
  rw [← map_smul] at eq
  obtain ⟨k,hk⟩ := counts i
  have coord : x i = r := by simpa [axis] using congrFun (inj eq) i
  rw [← coord, hk] at hr ⊢
  have pos : 0 < k := by exact_mod_cast hr
  exact_mod_cast Nat.succ_le_of_lt pos

/-- Both the ray test and the least-scale test use only the observations.
The hidden linear representation occurs in the hypotheses and result. -/
theorem first_iff (inj : Function.Injective L) (x : σ → Fin d → ℝ)
    (counts : ∀ s j, ∃ k : ℕ, x s j = (k : ℝ))
    (axes : ∀ i, ∃ s, x s = axis i) (y : E) :
    firstPoint (L ∘ x) y ↔ ∃ i, y = L (axis i) := by
  have hx : ∀ s j, 0 ≤ x s j := by
    intro s j
    obtain ⟨k,hk⟩ := counts s j
    rw [hk]
    exact Nat.cast_nonneg k
  unfold firstPoint
  rw [cone_eq L x hx axes, extreme_iff L inj]
  constructor
  · rintro ⟨⟨s,rfl⟩,⟨i,r,hr,eq⟩,least⟩
    have lower := count_scale L inj (x s) (counts s) i hr eq
    obtain ⟨u,hu⟩ := axes i
    have witness : (L ∘ x) u = r⁻¹ • (L ∘ x) s := by
      rw [eq, inv_smul_smul₀ hr.ne']
      simp [hu]
    have upper : r ≤ 1 := by
      have bound := mul_le_mul_of_nonneg_right (least u r⁻¹ (inv_pos.mpr hr) witness) hr.le
      rwa [one_mul, inv_mul_cancel₀ hr.ne'] at bound
    exact ⟨i, by simpa [le_antisymm upper lower] using eq⟩
  · rintro ⟨i,rfl⟩
    obtain ⟨u,hu⟩ := axes i
    refine ⟨⟨u, by simp [hu]⟩, ⟨i,1,one_pos, by rw [one_smul]⟩, ?_⟩
    intro s t ht eq
    exact count_scale L inj (x s) (counts s) i ht eq

#print axioms cone_eq
#print axioms extreme_iff
#print axioms count_scale
#print axioms first_iff
end
end Platonic.PrimitiveRays
