import Foundation.Rung2_Matter_3D.MolecularFieldGeometry
import Foundation.Rung2_Matter_3D.LivingStiefelManifoldPeriodicTableAndCouplingAtlas

/-! Molecular ranking controls. Exact arithmetic on supplied scores. No
    stochastic assumptions, runtime equivalence or prediction guarantee. -/

namespace Molecular2D
noncomputable section
open Foundation.Rung2
open scoped Matrix

section Profiles
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- r is a fixed reference row, including its row normalization. -/
def profileScore (q r : ι → ℝ) : ℝ := ∑ j, q j * r j

def increaseAt (q : ι → ℝ) (i : ι) (δ : ℝ) : ι → ℝ :=
  fun j => q j + if i = j then δ else 0

theorem profile_increment (q r : ι → ℝ) (i : ι) (δ : ℝ) :
    profileScore (increaseAt q i δ) r = profileScore q r + δ * r i := by
  simp [profileScore, increaseAt, add_mul, Finset.sum_add_distrib, ite_mul]

/-- A larger direct score at i helps i in the direct ranking. Against any
    competitor assigning positive weight to i, the *unnormalized* profile
    margin moves in the other direction if i's own weight is zero. -/
theorem opposing_margins (q a b : ι → ℝ) {i j : ι} (hne : i ≠ j)
    (self : a i = 0) (other : 0 < b i) {δ : ℝ} (pos : 0 < δ) :
    let q' := increaseAt q i δ
    q i - q j < q' i - q' j ∧
    profileScore q' a - profileScore q' b < profileScore q a - profileScore q b := by
  dsimp only
  constructor
  · unfold increaseAt
    rw [if_pos rfl, if_neg hne, add_zero]
    linarith
  · rw [profile_increment, profile_increment, self, mul_zero]
    linarith [mul_pos pos other]

/-- Positive, possibly different query norms before and after the change.
    The threshold concerns order within each query, not cross-query scores. -/
theorem profile_flip_iff (q a b : ι → ℝ) (i : ι) (self : a i = 0)
    {d d' : ℝ} (hd : 0 < d) (hd' : 0 < d') (δ : ℝ) :
    (profileScore q b / d < profileScore q a / d ∧
      profileScore (increaseAt q i δ) a / d' < profileScore (increaseAt q i δ) b / d') ↔
    (0 < profileScore q a - profileScore q b ∧
      profileScore q a - profileScore q b < δ * b i) := by
  rw [div_lt_div_iff_of_pos_right hd, div_lt_div_iff_of_pos_right hd',
    profile_increment, profile_increment, self, mul_zero, add_zero]
  constructor
  · rintro ⟨h, g⟩
    constructor <;> linarith
  · rintro ⟨h, g⟩
    constructor <;> linarith

/-- Add the corresponding direct coordinate after reference normalization.
    The query divisor is common within a ranking. A coefficient at least
    as large as the competitor's weight prevents a negative response. -/
theorem direct_term_margin (q a b : ι → ℝ) {i j : ι} (hne : i ≠ j)
    (self : a i = 0) {δ α : ℝ} (pos : 0 ≤ δ) (coef : b i ≤ α) :
    let q' := increaseAt q i δ
    (profileScore q a + α * q i) - (profileScore q b + α * q j) ≤
      (profileScore q' a + α * q' i) - (profileScore q' b + α * q' j) := by
  dsimp only
  rw [profile_increment, profile_increment, self, mul_zero]
  unfold increaseAt
  rw [if_pos rfl, if_neg hne]
  linarith [mul_le_mul_of_nonneg_left coef pos]

omit [DecidableEq ι] in
/-- Calibrated intervals for every candidate. If k lower bounds reach a
    threshold, every possible top-k member including cutoff ties survives
    filtering by the upper bound. Use exact stable ordering on survivors. -/
theorem shortlist_covers_ties (lo score hi : ι → ℝ) (t : ℝ) (k : ℕ)
    (lower : ∀ i, lo i ≤ score i) (upper : ∀ i, score i ≤ hi i)
    (enough : k ≤ (Finset.univ.filter (fun j => t ≤ lo j)).card)
    (i : ι) (top : (Finset.univ.filter (fun j => score i < score j)).card < k) :
    t ≤ hi i := by
  by_contra! h
  apply (not_le_of_gt top)
  apply enough.trans
  apply Finset.card_le_card
  intro j hj
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ j,
    ((upper i).trans_lt h).trans_le ((Finset.mem_filter.mp hj).2.trans (lower j))⟩
end Profiles

/-- Continuous vector similarities on the same signed dot products.
    Their weak orders, hence also ties, agree. This does not apply to a
    weighted vote or to a different definition of fingerprint overlap. -/
theorem continuous_similarity_order {a b c x y : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hab : 0 < a + b) (hac : 0 < a + c)
    (hx : x^2 ≤ a * b) (hy : y^2 ≤ a * c) :
    tanimotoIndex a b x ≤ tanimotoIndex a c y ↔
      hodgkinIndex a b x ≤ hodgkinIndex a c y := by
  have px := (tanimoto_signed_bounds ha hb hab hx).1
  have py := (tanimoto_signed_bounds ha hc hac hy).1
  unfold tanimotoIndex hodgkinIndex
  rw [div_le_div_iff₀ px py, div_le_div_iff₀ hab hac]
  constructor <;> intro h <;> linarith

open Foundation.Rung2.LivingStiefelManifoldPeriodicTableAndCouplingAtlas

/-- In the eigenbasis, no d-dimensional orthonormal frame retains more
    squared spectral weight than the first d modes. Use negative squared
    eigenvalues as costs in the Stiefel theorem. -/
theorem frame_mass_bound {n d : ℕ} (hd : 0 < d) (hn : d ≤ n) (s : Fin n → ℝ)
    (sorted : Antitone s) (nonneg : ∀ i, 0 ≤ s i)
    (X : Matrix (Fin n) (Fin d) ℂ) (ortho : Xᴴ * X = 1) :
    ∑ i, (s i)^2 * eigWeight X i ≤
      ∑ j : Fin d, (s ⟨j.val, lt_of_lt_of_le j.isLt hn⟩)^2 := by
  have mono : Monotone (fun i => -((s i)^2)) := by
    intro i j hij
    exact neg_le_neg (pow_le_pow_left₀ (nonneg j) (sorted hij) 2)
  have h := (stiefel_ky_fan_lower_bound hd hn _ mono).1 X ortho
  simpa only [stiefelMinEnergy, eigEnergy, eigWeight, neg_mul, Finset.sum_neg_distrib,
    neg_le_neg_iff] using h

end
end Molecular2D
