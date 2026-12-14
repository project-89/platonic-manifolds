import Foundation.Rung0_Substrate.SettledLattice

/- The molecular query law in exact reals. Each edge sees its own sequence
   of alignments, which may change after every reinsertion. -/
namespace Molecular2D
open Foundation Foundation.Rung0
noncomputable section

/-- Unit learning rate, coordination 25, Euler step 1/8. -/
def queryStep (k c : ℝ) : ℝ := k + clrDrift 1 25 c k / 8

theorem queryStep_zero (c : ℝ) : queryStep 0 c = 0 := by
  simp [queryStep, clrDrift, R0_zero]

/-- The worst signed drive is bounded by half the current edge weight. -/
theorem queryStep_bounds {k c : ℝ} (hk : 0 ≤ k) (hc : |c| ≤ 1) :
    371 / 400 * k ≤ queryStep k c ∧ queryStep k c ≤ 421 / 400 * k := by
  rcases hk.eq_or_lt with h | h
  · subst k
    simp [queryStep_zero]
  have pos := JointCoherenceConvergence.R0_pos_of_pos k h
  have half := SettledLattice.R0_lt_half h
  have drive : |c * Bessel.R0 k| ≤ k / 2 := by
    rw [abs_mul, abs_of_pos pos]
    exact (mul_le_of_le_one_left pos.le hc).trans half.le
  unfold queryStep clrDrift
  constructor <;> linarith [(abs_le.mp drive).1, (abs_le.mp drive).2]

/-- Below or at the small-coupling threshold a positive edge strictly shrinks. -/
theorem queryStep_subcritical {k c : ℝ} (hk : 0 < k) (hc : c ≤ 4 / 25) :
    queryStep k c < k := by
  have pos := JointCoherenceConvergence.R0_pos_of_pos k hk
  unfold queryStep clrDrift
  linarith [mul_le_mul_of_nonneg_right hc pos.le, SettledLattice.R0_lt_half hk]

theorem querySteps_bounds {k : ℝ} (hk : 0 ≤ k) (cs : List ℝ)
    (hc : ∀ c ∈ cs, |c| ≤ 1) :
    (371 / 400 : ℝ) ^ cs.length * k ≤ cs.foldl queryStep k ∧
    cs.foldl queryStep k ≤ (421 / 400 : ℝ) ^ cs.length * k := by
  induction cs generalizing k with
  | nil => simp
  | cons c cs ih =>
    obtain ⟨hhead, htail⟩ := List.forall_mem_cons.mp hc
    obtain ⟨lo, hi⟩ := queryStep_bounds hk hhead
    have hn : 0 ≤ queryStep k c := le_trans (by positivity) lo
    obtain ⟨laterLo, laterHi⟩ := ih hn htail
    rw [List.foldl_cons, List.length_cons, pow_succ, pow_succ, mul_assoc,
      mul_assoc ((421 / 400 : ℝ) ^ cs.length)]
    exact ⟨(mul_le_mul_of_nonneg_left lo (by positivity)).trans laterLo,
      laterHi.trans (mul_le_mul_of_nonneg_left hi (by positivity))⟩

/-- The eight-step unit horizon, with outward-rounded rational bounds. -/
theorem querySteps_eight {k : ℝ} (hk : 0 ≤ k) (cs : List ℝ)
    (hn : cs.length = 8) (hc : ∀ c ∈ cs, |c| ≤ 1) :
    547 / 1000 * k ≤ cs.foldl queryStep k ∧ cs.foldl queryStep k ≤ 1506 / 1000 * k := by
  obtain ⟨lo, hi⟩ := querySteps_bounds hk cs hc
  rw [hn] at lo hi
  exact ⟨le_trans (mul_le_mul_of_nonneg_right (by norm_num) hk) lo,
    hi.trans (mul_le_mul_of_nonneg_right (by norm_num) hk)⟩

/-- Reinsertion can reweight an existing neighborhood but cannot change its support. -/
theorem querySteps_support {ι : Type*} (k : ι → ℝ) (cs : ι → List ℝ)
    (hk : ∀ i, 0 ≤ k i) (hc : ∀ i, ∀ c ∈ cs i, |c| ≤ 1) :
    {i | 0 < (cs i).foldl queryStep (k i)} = {i | 0 < k i} := by
  ext i
  change 0 < (cs i).foldl queryStep (k i) ↔ 0 < k i
  obtain ⟨lo, hi⟩ := querySteps_bounds (hk i) (cs i) (hc i)
  constructor
  · intro h
    by_contra! hn
    exact h.not_ge (hi.trans (mul_nonpos_of_nonneg_of_nonpos (by positivity) hn))
  · exact fun h => lt_of_lt_of_le (mul_pos (by positivity) h) lo

/- The graph must contain every forbidden pair. Extraction of molecular
   identities, scaffolds and similarity edges is an empirical input. -/
variable {n m : ℕ}

theorem cross_fold_unreachable (G : SimpleGraph (Fin n))
    (assign : G.ConnectedComponent → Fin m) {i j : Fin n}
    (diff : assign (G.connectedComponentMk i) ≠ assign (G.connectedComponentMk j)) :
    ¬ G.Reachable i j :=
  fun h => diff (congrArg assign (SimpleGraph.ConnectedComponent.sound h))

/-- Grouping connected components is equivalent to excluding all risk edges
    across folds, even when different criteria form a chain of overlaps. -/
theorem component_split_iff (G : SimpleGraph (Fin n)) (fold : Fin n → Fin m) :
    (∃ assign : G.ConnectedComponent → Fin m, ∀ i, fold i = assign (G.connectedComponentMk i)) ↔
    (∀ i j, fold i ≠ fold j → ¬ G.Adj i j) := by
  constructor
  · rintro ⟨assign, same⟩ i j diff edge
    rw [same i, same j] at diff
    exact cross_fold_unreachable G assign diff edge.reachable
  · intro safe
    have along : ∀ i j, G.Walk i j → fold i = fold j := by
      intro i j walk
      induction walk with
      | nil => rfl
      | cons edge _ ih =>
        exact (of_not_not fun diff => safe _ _ diff edge).trans ih
    exact ⟨SimpleGraph.ConnectedComponent.lift fold (fun i j p _ => along i j p), fun _ => rfl⟩

end
end Molecular2D
