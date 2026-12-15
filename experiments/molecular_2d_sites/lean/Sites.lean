import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Molecular2D

variable {P V : Type*}

/-- Replace residuals at selected positions of an aligned host. -/
def sitePatch (mask : P → Bool) (host donor : P → V) (i : P) : V :=
  if mask i then donor i else host i

/-- Equal donor states on the selected positions suffice, and are necessary,
for equal patched tensors when the mask and host stay fixed. -/
theorem sitePatch_eq_iff (mask : P → Bool) (host a b : P → V) :
    sitePatch mask host a = sitePatch mask host b ↔
      ∀ i, mask i = true → a i = b i := by
  constructor
  · intro h i hi
    simpa [sitePatch, hi] using congrFun h i
  · intro h
    funext i
    cases hi : mask i with
    | false => simp [sitePatch, hi]
    | true => simp [sitePatch, hi, h i hi]

/-- A deterministic readout cannot distinguish donors that agree on the mask. -/
theorem sitePatch_shared {Y : Type*} (mask : P → Bool) (host a b : P → V)
    (score : (P → V) → Y) (h : ∀ i, mask i = true → a i = b i) :
    score (sitePatch mask host a) = score (sitePatch mask host b) :=
  congrArg score ((sitePatch_eq_iff mask host a b).mpr h)

/-- Two replacements from one donor at a single layer equal their union. -/
theorem sitePatch_union (u v : P → Bool) (host donor : P → V) :
    sitePatch v (sitePatch u host donor) donor =
      sitePatch (fun i => u i || v i) host donor := by
  funext i
  cases hu : u i <;> cases hv : v i <;> simp [sitePatch, hu, hv]

/-- Disjoint masks commute even for different donors. -/
theorem sitePatch_commute (u v : P → Bool) (host a b : P → V)
    (h : ∀ i, u i = true → v i = false) :
    sitePatch v (sitePatch u host a) b = sitePatch u (sitePatch v host b) a := by
  funext i
  cases hu : u i with
  | false => simp [sitePatch, hu]
  | true => simp [sitePatch, hu, h i hu]

/-- A later full-span write overwrites an earlier end-token write.
The inclusion premise is about positions at the same layer. -/
theorem sitePatch_overwrite (small span : P → Bool) (host a b : P → V)
    (h : ∀ i, small i = true → span i = true) :
    sitePatch span (sitePatch small host a) b = sitePatch span host b := by
  funext i
  cases hs : small i with
  | false => simp [sitePatch, hs]
  | true => simp [sitePatch, h i hs]

/-- For a nested pair of sites, the patched tensors coincide exactly when
the donor and host agree on the extra positions of the larger site. -/
theorem sitePatch_nested_iff (small span : P → Bool) (host donor : P → V)
    (h : ∀ i, small i = true → span i = true) :
    sitePatch small host donor = sitePatch span host donor ↔
      ∀ i, small i = false → span i = true → host i = donor i := by
  constructor
  · intro eq i hs hf
    simpa [sitePatch, hs, hf] using congrFun eq i
  · intro eq
    funext i
    cases hs : small i with
    | true => simp [sitePatch, hs, h i hs]
    | false =>
      cases hf : span i with
      | false => simp [sitePatch, hs, hf]
      | true => simp [sitePatch, hs, hf, eq i hs hf]

/-- Assignment lift beyond fraction q of the intact prompt's lift above chance. -/
noncomputable def liftMargin (q patch intact : ℝ) : ℝ :=
  (patch - 1/2) - q * (intact - 1/2)

/-- A retained fraction has this interpretation only for a positive reference lift. -/
theorem liftMargin_ratio (q patch intact : ℝ) (h : 1/2 < intact) :
    0 ≤ liftMargin q patch intact ↔ q ≤ (patch - 1/2) / (intact - 1/2) := by
  rw [le_div_iff₀ (sub_pos.mpr h)]
  exact sub_nonneg

theorem liftMargin_half (patch intact : ℝ) :
    0 ≤ liftMargin (1/2) patch intact ↔ 2 * patch ≥ intact + 1/2 := by
  unfold liftMargin
  constructor <;> intro h <;> linarith

/-- Compute one margin per pair and then average, or first average each arm
using identical weights. This includes repeated pairs in a paired resample. -/
theorem liftMargin_weighted {I : Type*} (s : Finset I) (w patch intact : I → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (q : ℝ) :
    (∑ i ∈ s, w i * liftMargin q (patch i) (intact i)) =
      liftMargin q (∑ i ∈ s, w i * patch i) (∑ i ∈ s, w i * intact i) := by
  have h (i : I) : w i * liftMargin q (patch i) (intact i) =
      (w i * patch i - w i * (1/2)) - q * (w i * intact i - w i * (1/2)) := by
    unfold liftMargin
    ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hw,
    one_mul]
  rfl

end Molecular2D
