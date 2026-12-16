/-! Checked by appending these declarations to the pinned Triangle.lean.
The reader tests every candidate with the same bond in one shared frame. -/
namespace GeometryOfNumber

noncomputable def candidateScore (u : ℂ) (i j k : Fin 3) : ℝ :=
  productBond (phase u i) (phase u j) (phase u k)

/-- Evaluate a proposed answer k without supplying the true result to the reader. -/
theorem candidate_eq_gram {u : ℂ} (hu : u ^ 3 = 1) (i j k : Fin 3) :
    candidateScore u i j k = phaseGram u k (i + j) := by
  rw [candidateScore, productBond_eq_real, mul_assoc, phase_product hu]
  rfl

theorem collapsed_candidates (i j k : Fin 3) :
    candidateScore 1 i j k = 1 := by
  rw [candidate_eq_gram (one_pow 3), phaseGram_collapsed]
  rfl

theorem triangle_candidates (i j k : Fin 3) :
    candidateScore turn i j k = if k = i + j then 1 else -1/2 := by
  obtain ⟨hc,hu,hne⟩ := turn_conditions
  rw [candidate_eq_gram hc, phaseGram_triangle hc hu hne]
  rfl

/-- Both assignments agree on all true products. Only the triangle gives
the correct answer a strictly positive margin over every wrong candidate. -/
theorem equal_fit_different_margin (i j k : Fin 3) (hk : k ≠ i + j) :
    candidateScore 1 i j (i+j) = candidateScore turn i j (i+j) ∧
    candidateScore 1 i j (i+j) - candidateScore 1 i j k = 0 ∧
    candidateScore turn i j (i+j) - candidateScore turn i j k = 3/2 ∧
    candidateScore turn i j k < candidateScore turn i j (i+j) := by
  norm_num [collapsed_candidates, triangle_candidates, hk]

end GeometryOfNumber
