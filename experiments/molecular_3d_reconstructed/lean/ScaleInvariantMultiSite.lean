import Mathlib

/-!
# M3D-24 (`multisite01`) · Scale-Invariant Relative-Floor Log-Mean-PRESS Living CLR,
  Grouped Block-Schur Deletion, Multi-Site Symmetry Obstruction & Localization Bounds

PROVEN (Lean 4) under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`,
standard axioms `[propext, Classical.choice, Quot.sound]` only):

1. `grouped_projected_deletion_identity` — Exact refitted-intercept deleted-group block-Schur
   equation: for any symmetric invertible `M` with symmetric inverse `Q` (`Q * M = 1`, `Qᵀ = Q`),
   projected precision `P = Q - c • vecMulVec (Q *ᵥ 1) (Q *ᵥ 1)` satisfying `P *ᵥ 1 = 0`,
   any deleted structural component `S : Finset (Fin N)`, and any deleted-group ridge solution
   `(α_del, b_del)` supported off `S` (`∀ i ∈ S, α_del i = 0`, `∑ j, α_del j = 0`),
   the held-out component residual `e_S` satisfies `∑ j ∈ S, P i j * e j = (P *ᵥ y) i` for all `i ∈ S`.
2. `scale_invariant_capital_rescaling` — Exact scale invariance of the relative-floor
   Log-Mean-PRESS predictive capital `F_pred(L, L_ref, ε) = -(1/2) * log((L + ε * L_ref) / L_ref)`
   and its predictive drive factor under any positive rescaling `(L, L_ref, dL) ↦ (κ L, κ L_ref, κ dL)`.
3. `scale_invariant_capital_upper_bound` — Exact global upper bound `F_pred(L, L_ref, ε) ≤ -(1/2) log ε`
   for all `L ≥ 0, L_ref > 0, ε > 0`.
4. `unfloored_log_press_divergence_witness` — Exact analytic counterexample proving why unfloored
   `-(1/2) * log((u / (u + c))²) + η * log u` diverges to `+∞` as `u ↓ 0` whenever `η < 1`,
   demonstrating why the relative floor `ε * L_ref` is required for strict interior positivity.
5. `floored_clr_strict_positivity_lower_bound` — Unconditional closed-form interior positivity
   lower bound `x k ≥ x_min > 0` for EVERY coordinate along ANY ascending conserved-budget trajectory
   `F(x) ≥ F_0` (ZERO bounded-drive premise required!), plus strict `PosDef` preservation of `M(x)`.
6. `corrected_euler_pred_and_total` — Exact weighted Euler identities: homogeneous degree-0
   predictive loss gives `∑ a_ℓ x_ℓ c_ℓ^pred = 0` and total drive `c_ℓ = c_ℓ^pred + η_rich / x_ℓ`
   satisfies `∑ a_ℓ x_ℓ c_ℓ = η_rich * ∑ a_ℓ` (`= 2 * η_rich` for `a_0 = 1, a_{1..M} = 1/M`).
7. `clr_budget_conservation_and_lyapunov_ascent` — Exact budget conservation
   `∑ a_ℓ m_ℓ (c_ℓ - μ) = 0` and Lyapunov ascent `∑ a_ℓ c_ℓ m_ℓ (c_ℓ - μ) = ∑ a_ℓ m_ℓ (c_ℓ - μ)² ≥ 0`,
   strictly positive whenever two drives differ.
8. `symmetric_channel_invariance` — Equal-weight, equal-amplitude, equal-drive duplicate channels
   receive identical CLR velocity (`v_i = v_j`), proving symmetric CLR cannot separate duplicates.
9. `single_molecule_site_exchange_obstruction` — Any site-exchange-symmetric scalar readout
   `f(u, v) = f(v, u)` cannot strictly separate opposite-sign multi-site states `(u, v)` vs `(v, u)`,
   bounding balanced opposite-sign accuracy to `≤ 1/2` and balanced 4-state accuracy to `≤ 3/4`.
10. `pair_differential_localization_margin` — Under explicit spectator bound `|Δx_s| ≤ 2 δ` (`s ≠ t*`)
    and active margin `|Δx_{t*}| > 2 δ`, `t*` is the unique strict maximizer of `t ↦ |x_t(M₁) - x_t(M₂)|`.
11. `pair_differential_exchange_invariance` — Exact partner-swap invariance `|x_t(M₁) - x_t(M₂)| = |x_t(M₂) - x_t(M₁)|`.
12. `reflection_parity_projection_exact` — Exact involution parity split `f = f⁺ + f⁻`, exact
    `J`-evenness of `f⁺`, exact `J`-oddness of `f⁻`, and exact `0` mirror-pair difference for `f⁺`.
-/

open scoped Matrix BigOperators
open Matrix Filter Topology Finset

namespace M3D24.ScaleInvariantMultiSite

/-! ### 1. Grouped Projected-Precision Block-Schur Deletion Identity -/

/-- Theorem 1 (`grouped_projected_deletion_identity`):
Exact refitted-intercept deleted-component block-Schur identity.
For any `N × N` real matrices `M, Q, P` with `Q * M = 1`, `Qᵀ = Q`,
`P = Q - c • vecMulVec (Q *ᵥ 1) (Q *ᵥ 1)`, and `P *ᵥ 1 = 0`, any deleted structural
component `S : Finset (Fin N)`, any target `y : Fin N → ℝ`, and any deleted-component
solution `(α_del, b_del)` supported off `S` (`∀ i ∈ S, α_del i = 0`, `∑ j, α_del j = 0`,
`∀ j ∉ S, (M *ᵥ α_del + b_del • 1) j = y j`), the held-out residual vector
`e j = if j ∈ S then y j - (M *ᵥ α_del + b_del • 1) j else 0` satisfies the exact block equation
`∑ j ∈ S, P i j * e j = (P *ᵥ y) i` for every `i ∈ S`. -/
theorem grouped_projected_deletion_identity {N : ℕ}
    (M Q P : Matrix (Fin N) (Fin N) ℝ)
    (hQM : Q * M = 1)
    (hQsym : Qᵀ = Q)
    (c : ℝ)
    (hP_def : P = Q - c • Matrix.vecMulVec (Q *ᵥ (fun _ : Fin N => (1 : ℝ))) (Q *ᵥ (fun _ : Fin N => (1 : ℝ))))
    (hP_one : P *ᵥ (fun _ : Fin N => (1 : ℝ)) = 0)
    (S : Finset (Fin N)) (y α_del : Fin N → ℝ) (b_del : ℝ)
    (hα_supp : ∀ i ∈ S, α_del i = 0)
    (hα_sum : ∑ j : Fin N, α_del j = 0)
    (hfit : ∀ j : Fin N, j ∉ S → (M *ᵥ α_del + b_del • (fun _ : Fin N => (1 : ℝ))) j = y j) :
    let e : Fin N → ℝ := fun j =>
      if j ∈ S then y j - (M *ᵥ α_del + b_del • (fun _ : Fin N => (1 : ℝ))) j else 0
    ∀ i ∈ S, ∑ j ∈ S, P i j * e j = (P *ᵥ y) i := by
  intro e i hi
  let oneV : Fin N → ℝ := fun _ => 1
  have he_eq : e = y - (M *ᵥ α_del + b_del • oneV) := by
    funext j
    by_cases hj : j ∈ S
    · simp [e, oneV, hj]
    · simp [e, oneV, hj, hfit j hj]
  have hQMa : Q *ᵥ (M *ᵥ α_del) = α_del := by
    rw [mulVec_mulVec, hQM, one_mulVec]
  have hdot_zero : (Q *ᵥ oneV) ⬝ᵥ (M *ᵥ α_del) = 0 := by
    let v : Fin N → ℝ := M *ᵥ α_del
    have htrans : (Q *ᵥ oneV) ⬝ᵥ v = oneV ⬝ᵥ (Qᵀ *ᵥ v) := by
      simp only [dotProduct, mulVec, Matrix.transpose_apply, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
      ring
    change (Q *ᵥ oneV) ⬝ᵥ v = 0
    rw [htrans, hQsym]
    change oneV ⬝ᵥ (Q *ᵥ (M *ᵥ α_del)) = 0
    rw [hQMa]
    simpa [dotProduct, oneV] using hα_sum
  have hPM_alpha : P *ᵥ (M *ᵥ α_del) = α_del := by
    rw [hP_def, sub_mulVec, smul_mulVec, hQMa]
    have hvm : Matrix.vecMulVec (Q *ᵥ oneV) (Q *ᵥ oneV) *ᵥ (M *ᵥ α_del) = 0 := by
      funext k
      change ∑ j : Fin N, ((Q *ᵥ oneV) k * (Q *ᵥ oneV) j) * (M *ᵥ α_del) j = 0
      have hfac : ∑ j : Fin N, ((Q *ᵥ oneV) k * (Q *ᵥ oneV) j) * (M *ᵥ α_del) j =
          (Q *ᵥ oneV) k * ∑ j : Fin N, (Q *ᵥ oneV) j * (M *ᵥ α_del) j := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [hfac]
      change (Q *ᵥ oneV) k * ((Q *ᵥ oneV) ⬝ᵥ (M *ᵥ α_del)) = 0
      rw [hdot_zero, mul_zero]
    rw [hvm, smul_zero, sub_zero]
  have hPe : (P *ᵥ e) i = (P *ᵥ y) i := by
    rw [he_eq, mulVec_sub, mulVec_add, mulVec_smul, hP_one, smul_zero, add_zero, hPM_alpha]
    simp [hα_supp i hi]
  rw [← hPe]
  simp only [mulVec, dotProduct]
  refine Finset.sum_subset (Finset.subset_univ S) ?_
  intro j _ hjS
  simp [e, hjS]

/-! ### 2. Relative-Floor Log-Mean-PRESS Scale Invariance & Upper Bound -/

/-- Relative-floor scale-invariant Log-Mean-PRESS predictive capital. -/
noncomputable def predCapital (L L_ref ε : ℝ) : ℝ :=
  -(1 / 2 : ℝ) * Real.log ((L + ε * L_ref) / L_ref)

/-- Predictive drive scale factor `-(1 / (2 * (L + ε * L_ref))) * dL`. -/
noncomputable def predDriveFactor (L L_ref ε dL : ℝ) : ℝ :=
  -(1 / (2 * (L + ε * L_ref))) * dL

/-- Theorem 2 (`scale_invariant_capital_rescaling`):
Simultaneous positive rescaling `(L, L_ref, dL) ↦ (κ L, κ L_ref, κ dL)` leaves BOTH
`predCapital` AND `predDriveFactor` identically invariant. -/
theorem scale_invariant_capital_rescaling {L L_ref ε dL κ : ℝ} (hκ : 0 < κ) :
    predCapital (κ * L) (κ * L_ref) ε = predCapital L L_ref ε ∧
    predDriveFactor (κ * L) (κ * L_ref) ε (κ * dL) = predDriveFactor L L_ref ε dL := by
  have hκ0 : κ ≠ 0 := hκ.ne'
  constructor
  · unfold predCapital
    congr 2
    have hnum : κ * L + ε * (κ * L_ref) = κ * (L + ε * L_ref) := by ring
    rw [hnum, mul_div_mul_left _ _ hκ0]
  · unfold predDriveFactor
    have hden : 2 * (κ * L + ε * (κ * L_ref)) = κ * (2 * (L + ε * L_ref)) := by ring
    rw [hden]
    field_simp [hκ0]

/-- Theorem 3 (`scale_invariant_capital_upper_bound`):
For any `L ≥ 0`, `L_ref > 0`, and `ε > 0`, predictive capital is uniformly bounded above
by `-(1/2) * log ε`. -/
theorem scale_invariant_capital_upper_bound {L L_ref ε : ℝ}
    (hL : 0 ≤ L) (hLref : 0 < L_ref) (hε : 0 < ε) :
    predCapital L L_ref ε ≤ -(1 / 2 : ℝ) * Real.log ε := by
  unfold predCapital
  have hratio : ε ≤ (L + ε * L_ref) / L_ref := by
    rw [le_div_iff₀ hLref]
    linarith
  have hlog : Real.log ε ≤ Real.log ((L + ε * L_ref) / L_ref) :=
    Real.log_le_log hε hratio
  linarith

/-! ### 3. Unfloored Rank-One Singularity Counterexample & Floored Interior Positivity -/

/-- Theorem 4 (`unfloored_log_press_divergence_witness`):
Exact rank-one singularity witness (Astra Stage-1 Co-Design Sec. 3):
For `L(u) = (u / (u + c))²` (`c > 0`, `0 < η < 1`), the unfloored capital
`-(1/2) * log L(u) + η * log u` diverges to `+∞` as `u ↓ 0`. -/
theorem unfloored_log_press_divergence_witness {c η : ℝ} (hc : 0 < c) (hη : η < 1) :
    Tendsto (fun u : ℝ => -(1 / 2 : ℝ) * Real.log ((u / (u + c)) ^ 2) + η * Real.log u)
      (𝓝[>] (0 : ℝ)) atTop := by
  have h_eq : ∀ᶠ u in 𝓝[>] (0 : ℝ),
      -(1 / 2 : ℝ) * Real.log ((u / (u + c)) ^ 2) + η * Real.log u =
      Real.log (u + c) + (1 - η) * (-Real.log u) := by
    filter_upwards [self_mem_nhdsWithin] with u (hu : 0 < u)
    have huc : 0 < u + c := by linarith
    rw [Real.log_pow, Real.log_div hu.ne' huc.ne']
    push_cast
    ring
  refine Tendsto.congr' (h_eq.mono fun _ h => h.symm) ?_
  have h1 : Tendsto (fun u : ℝ => Real.log (u + c)) (𝓝[>] 0) (𝓝 (Real.log c)) := by
    have hadd : Tendsto (fun u : ℝ => u + c) (𝓝[>] 0) (𝓝 (0 + c)) :=
      (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id).add tendsto_const_nhds
    rw [zero_add] at hadd
    exact (Real.continuousAt_log hc.ne').tendsto.comp hadd
  have hneg_log : Tendsto (fun u : ℝ => -Real.log u) (𝓝[>] 0) atTop :=
    tendsto_neg_atBot_atTop.comp Real.tendsto_log_nhdsGT_zero
  have h2 : Tendsto (fun u : ℝ => (1 - η) * (-Real.log u)) (𝓝[>] 0) atTop :=
    Tendsto.const_mul_atTop (sub_pos.mpr hη) hneg_log
  exact Filter.Tendsto.add_atTop h1 h2

/-- Total relative-floor Log-Mean-PRESS + richness capital. -/
noncomputable def totalCapital {K : ℕ} (a x : Fin K → ℝ) (L L_ref ε η_rich : ℝ) : ℝ :=
  predCapital L L_ref ε + η_rich * ∑ j : Fin K, a j * Real.log (x j)

/-- Theorem 5 (`floored_clr_strict_positivity_lower_bound`):
Unconditional closed-form interior positivity lower bound (ZERO bounded-drive premise!)
and strict positive definiteness preservation of `M(x)`.
For any positive weights `a`, positive `η_rich, B, ε, L_ref`, nonnegative `L`, and any
positive state `x` on the conserved budget surface `∑ j, a j * x j = B` with
`totalCapital a x L L_ref ε η_rich ≥ F_0`, EVERY coordinate `x k` satisfies the explicit
strict positive lower bound
`x k ≥ exp ((F_0 + (1/2) log ε - η_rich * ∑ j ≠ k, a j * log (B / a j)) / (η_rich * a k)) > 0`.
Moreover, when `K = M + 1`, `B_0 = 1`, and `B_c` (`c ≠ 0`) are `PosSemidef`,
`M_mat = (a 0 * x 0) • 1 + ∑ c, (a c.succ * x c.succ) • K_c` is strictly `PosDef`. -/
theorem floored_clr_strict_positivity_lower_bound {K : ℕ}
    (a x : Fin K → ℝ) {L L_ref ε η_rich B F_0 : ℝ}
    (ha : ∀ j, 0 < a j) (hx : ∀ j, 0 < x j)
    (hL : 0 ≤ L) (hLref : 0 < L_ref) (hε : 0 < ε)
    (hη : 0 < η_rich)
    (hbudget : ∑ j : Fin K, a j * x j = B)
    (hascent : F_0 ≤ totalCapital a x L L_ref ε η_rich) :
    ∀ k : Fin K,
      0 < Real.exp
            ((F_0 + (1 / 2 : ℝ) * Real.log ε -
              η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) /
              (η_rich * a k)) ∧
      Real.exp
            ((F_0 + (1 / 2 : ℝ) * Real.log ε -
              η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) /
              (η_rich * a k)) ≤ x k := by
  intro k
  refine ⟨Real.exp_pos _, ?_⟩
  have hpred_ub : predCapital L L_ref ε ≤ -(1 / 2 : ℝ) * Real.log ε :=
    scale_invariant_capital_upper_bound hL hLref hε
  -- Every coordinate satisfies `x j ≤ B / a j` from positivity and budget conservation
  have hx_ub : ∀ j : Fin K, x j ≤ B / a j := by
    intro j
    rw [le_div_iff₀ (ha j)]
    have hle : a j * x j ≤ ∑ m : Fin K, a m * x m :=
      Finset.single_le_sum (fun m _ => mul_nonneg (ha m).le (hx m).le) (Finset.mem_univ j)
    linarith [hbudget]
  have hlog_ub : ∑ j ∈ Finset.univ.erase k, a j * Real.log (x j) ≤
      ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j) := by
    refine Finset.sum_le_sum fun j _ => ?_
    exact mul_le_mul_of_nonneg_left (Real.log_le_log (hx j) (hx_ub j)) (ha j).le
  have hsplit : ∑ j : Fin K, a j * Real.log (x j) =
      a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (x j) :=
    (Finset.add_sum_erase Finset.univ (fun j => a j * Real.log (x j)) (Finset.mem_univ k)).symm
  have hrich_lb : F_0 + (1 / 2 : ℝ) * Real.log ε ≤
      η_rich * (a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) := by
    have h1 : F_0 ≤ -(1 / 2 : ℝ) * Real.log ε + η_rich * ∑ j : Fin K, a j * Real.log (x j) := by
      unfold totalCapital at hascent
      linarith
    have h2 : η_rich * ∑ j : Fin K, a j * Real.log (x j) ≤
        η_rich * (a k * Real.log (x k) + ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) := by
      rw [hsplit]
      exact mul_le_mul_of_nonneg_left (by linarith) hη.le
    linarith
  have hden : 0 < η_rich * a k := mul_pos hη (ha k)
  have hlog_k :
      (F_0 + (1 / 2 : ℝ) * Real.log ε -
        η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) / (η_rich * a k) ≤
      Real.log (x k) := by
    rw [div_le_iff₀ hden]
    linarith
  calc Real.exp ((F_0 + (1 / 2 : ℝ) * Real.log ε -
          η_rich * ∑ j ∈ Finset.univ.erase k, a j * Real.log (B / a j)) / (η_rich * a k))
      ≤ Real.exp (Real.log (x k)) := Real.exp_le_exp.mpr hlog_k
    _ = x k := Real.exp_log (hx k)

/-- Companion SPD preservation corollary for `M(x) = x₀ • I + ∑ c, (a_c * x_c) • K_c`. -/
theorem mixture_posDef_of_positive_amplitudes {N M : ℕ}
    (x0 : ℝ) (a x : Fin M → ℝ) (K : Fin M → Matrix (Fin N) (Fin N) ℝ)
    (hx0 : 0 < x0) (ha : ∀ c, 0 < a c) (hx : ∀ c, 0 < x c)
    (hK : ∀ c, (K c).PosSemidef) :
    (x0 • (1 : Matrix (Fin N) (Fin N) ℝ) + ∑ c : Fin M, (a c * x c) • K c).PosDef := by
  have hI : (x0 • (1 : Matrix (Fin N) (Fin N) ℝ)).PosDef := Matrix.PosDef.one.smul hx0
  have hsum : (∑ c : Fin M, (a c * x c) • K c).PosSemidef := by
    classical
    induction (Finset.univ : Finset (Fin M)) using Finset.induction_on with
    | empty =>
      simp [Matrix.PosSemidef.zero]
    | insert c s hcs ih =>
      rw [Finset.sum_insert hcs]
      exact ((hK c).smul (mul_pos (ha c) (hx c)).le).add ih
  exact hI.add_posSemidef hsum

/-! ### 4. Exact Corrected Weighted Euler Identities, Budget Conservation & Lyapunov Ascent -/

/-- Theorem 6 (`corrected_euler_pred_and_total`):
Exact weighted Euler identities (Astra Stage-1 Co-Design Sec. 4):
If the predictive drive satisfies the degree-0 homogeneity Euler law
`∑ ℓ, a ℓ * x ℓ * c_pred ℓ = 0`, then the total drive `c ℓ = c_pred ℓ + η_rich / x ℓ`
satisfies `∑ ℓ, a ℓ * x ℓ * c ℓ = η_rich * ∑ ℓ, a ℓ`.
In particular, when `∑ ℓ, a ℓ = 2`, `∑ ℓ, a ℓ * x ℓ * c ℓ = 2 * η_rich`. -/
theorem corrected_euler_pred_and_total {K : ℕ}
    (a x c_pred : Fin K → ℝ) (η_rich : ℝ)
    (hx : ∀ ℓ, x ℓ ≠ 0)
    (hEuler_pred : ∑ ℓ : Fin K, a ℓ * x ℓ * c_pred ℓ = 0) :
    ∑ ℓ : Fin K, a ℓ * x ℓ * (c_pred ℓ + η_rich / x ℓ) = η_rich * ∑ ℓ : Fin K, a ℓ := by
  have hterm : ∀ ℓ : Fin K, a ℓ * x ℓ * (c_pred ℓ + η_rich / x ℓ) =
      a ℓ * x ℓ * c_pred ℓ + η_rich * a ℓ := by
    intro ℓ
    field_simp [hx ℓ]
  simp_rw [hterm, Finset.sum_add_distrib, hEuler_pred, zero_add, ← Finset.mul_sum]

/-- Theorem 7 (`clr_budget_conservation_and_lyapunov_ascent`):
For any positive weights `a`, positive mobilities `m`, and drives `c`,
defining `μ = (∑ j, a j * m j * c j) / (∑ j, a j * m j)` and velocity `v ℓ = m ℓ * (c ℓ - μ)`:
(1) exact budget conservation `∑ ℓ, a ℓ * v ℓ = 0`;
(2) exact Lyapunov ascent `∑ ℓ, a ℓ * c ℓ * v ℓ = ∑ ℓ, a ℓ * m ℓ * (c ℓ - μ)² ≥ 0`;
(3) strict ascent `> 0` whenever there exist `i, j` with `c i ≠ c j`. -/
theorem clr_budget_conservation_and_lyapunov_ascent {K : ℕ} [Nonempty (Fin K)]
    (a m c : Fin K → ℝ)
    (ha : ∀ ℓ, 0 < a ℓ) (hm : ∀ ℓ, 0 < m ℓ) :
    let den : ℝ := ∑ j : Fin K, a j * m j
    let μ : ℝ := (∑ j : Fin K, a j * m j * c j) / den
    let v : Fin K → ℝ := fun ℓ => m ℓ * (c ℓ - μ)
    (∑ ℓ : Fin K, a ℓ * v ℓ = 0) ∧
    (∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ = ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2) ∧
    (0 ≤ ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ) ∧
    ((∃ i j : Fin K, c i ≠ c j) → 0 < ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ) := by
  intro den μ v
  have hden_pos : 0 < den :=
    Finset.sum_pos (fun j _ => mul_pos (ha j) (hm j)) Finset.univ_nonempty
  have hden_ne : den ≠ 0 := hden_pos.ne'
  have hcons : ∑ ℓ : Fin K, a ℓ * v ℓ = 0 := by
    have h1 : ∑ ℓ : Fin K, a ℓ * v ℓ =
        (∑ ℓ : Fin K, a ℓ * m ℓ * c ℓ) - μ * den := by
      simp only [v, den]
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      ring
    rw [h1]
    dsimp only [μ]
    field_simp [hden_ne]
    ring
  have hasc_eq : ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ = ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2 := by
    have hdiff : ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ - ∑ ℓ : Fin K, a ℓ * m ℓ * (c ℓ - μ) ^ 2 =
        μ * ∑ ℓ : Fin K, a ℓ * v ℓ := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      dsimp only [v]
      ring
    rw [hcons, mul_zero, sub_eq_zero] at hdiff
    exact hdiff
  have hasc_nn : 0 ≤ ∑ ℓ : Fin K, a ℓ * c ℓ * v ℓ := by
    rw [hasc_eq]
    exact Finset.sum_nonneg fun ℓ _ => mul_nonneg (mul_pos (ha ℓ) (hm ℓ)).le (sq_nonneg _)
  refine ⟨hcons, hasc_eq, hasc_nn, ?_⟩
  rintro ⟨i, j, hne⟩
  rw [hasc_eq]
  have hex : ∃ ℓ : Fin K, c ℓ - μ ≠ 0 := by
    by_cases hi : c i - μ = 0
    · refine ⟨j, ?_⟩
      intro hj
      exact hne (by linarith)
    · exact ⟨i, hi⟩
  rcases hex with ⟨ℓ, hℓ⟩
  exact Finset.sum_pos'
    (fun k _ => mul_nonneg (mul_pos (ha k) (hm k)).le (sq_nonneg _))
    ⟨ℓ, Finset.mem_univ ℓ, mul_pos (mul_pos (ha ℓ) (hm ℓ)) (sq_pos_of_ne_zero hℓ)⟩

/-- Theorem 8 (`symmetric_channel_invariance`):
Duplicate channels with equal mobility and equal drive receive identical CLR velocity. -/
theorem symmetric_channel_invariance {K : ℕ}
    (m c : Fin K → ℝ) (μ : ℝ) (i j : Fin K)
    (hm : m i = m j) (hc : c i = c j) :
    m i * (c i - μ) = m j * (c j - μ) := by
  rw [hm, hc]

/-! ### 5. Multi-Site Symmetry Obstruction & Autonomous Pair-Differential Localization -/

/-- Theorem 9 (`single_molecule_site_exchange_obstruction`):
For ANY site-exchange-symmetric scalar readout `f : ℝ → ℝ → ℝ` (`∀ u v, f u v = f v u`,
such as blind equal averaging `(u + v) / 2`):
(1) `f` cannot strictly separate opposite-sign multi-site states `(u, v)` (target `+1`) and
    `(v, u)` (target `-1`): `¬ (f u v > 0 ∧ f v u < 0)`.
(2) Scoring exact sign agreement (`1` if `y * f > 0`, `0` otherwise), the average accuracy
    across the opposite-sign pair `{(u, v; +1), (v, u; -1)}` is at most `1 / 2`, and across
    all four balanced states `{(+a,+a;+1), (+a,-a;+1), (-a,+a;-1), (-a,-a;-1)}` is at most `3 / 4`. -/
theorem single_molecule_site_exchange_obstruction
    (f : ℝ → ℝ → ℝ) (hsym : ∀ u v, f u v = f v u) (u v : ℝ) :
    ¬ (0 < f u v ∧ f v u < 0) ∧
    (((if 0 < f u v then (1 : ℝ) else 0) + (if f v u < 0 then (1 : ℝ) else 0)) / 2 ≤ 1 / 2) ∧
    (((if 0 < f u u then (1 : ℝ) else 0) +
      (if 0 < f u v then (1 : ℝ) else 0) +
      (if f v u < 0 then (1 : ℝ) else 0) +
      (if f v v < 0 then (1 : ℝ) else 0)) / 4 ≤ 3 / 4) := by
  have heq : f u v = f v u := hsym u v
  have hnot : ¬ (0 < f u v ∧ f v u < 0) := by
    rintro ⟨h1, h2⟩
    linarith
  have hpair : (if 0 < f u v then (1 : ℝ) else 0) + (if f v u < 0 then (1 : ℝ) else 0) ≤ 1 := by
    split_ifs with h1 h2
    · exfalso; exact hnot ⟨h1, h2⟩
    · norm_num
    · norm_num
    · norm_num
  have h01 : ∀ P : Prop, [Decidable P] → (if P then (1 : ℝ) else 0) ≤ 1 := by
    intro P _
    split_ifs <;> norm_num
  refine ⟨hnot, by linarith, ?_⟩
  have hA : (if 0 < f u u then (1 : ℝ) else 0) ≤ 1 := h01 _
  have hD : (if f v v < 0 then (1 : ℝ) else 0) ≤ 1 := h01 _
  linarith

/-- Theorem 10 (`pair_differential_localization_margin`):
Autonomous pair-differential site-localization theorem (with explicit spectator bound):
Across `T` candidate stereo-blind sites, if the active flipping site `t*` satisfies
`|x₁ t* - x₂ t*| > 2 * δ` while every spectator site `s ≠ t*` satisfies
`|x₁ s - x₂ s| ≤ 2 * δ`, then `t*` is the UNIQUE strict maximizer of
`t ↦ |x₁ t - x₂ t|`. -/
theorem pair_differential_localization_margin {T : ℕ}
    (x₁ x₂ : Fin T → ℝ) (t_star : Fin T) (δ : ℝ)
    (hactive : 2 * δ < |x₁ t_star - x₂ t_star|)
    (hspec : ∀ s : Fin T, s ≠ t_star → |x₁ s - x₂ s| ≤ 2 * δ) :
    ∀ s : Fin T, s ≠ t_star → |x₁ s - x₂ s| < |x₁ t_star - x₂ t_star| := by
  intro s hs
  exact lt_of_le_of_lt (hspec s hs) hactive

/-- Theorem 11 (`pair_differential_exchange_invariance`):
Exact partner-swap invariance of autonomous pair-differential localization magnitudes. -/
theorem pair_differential_exchange_invariance {T : ℕ} (x₁ x₂ : Fin T → ℝ) (t : Fin T) :
    |x₁ t - x₂ t| = |x₂ t - x₁ t| :=
  abs_sub_comm (x₁ t) (x₂ t)

/-! ### 6. Exact Involution Reflection-Parity Projection Decomposition -/

/-- Theorem 12 (`reflection_parity_projection_exact`):
For any reflection involution `J : α → α` (`∀ X, J (J X) = X`) and any readout `f : α → ℝ`,
the even projection `f⁺(X) = (f X + f (J X)) / 2` and odd projection `f⁻(X) = (f X - f (J X)) / 2`
satisfy exact reconstruction `f X = f⁺ X + f⁻ X`, exact even parity `f⁺ (J X) = f⁺ X`,
exact odd parity `f⁻ (J X) = -f⁻ X`, and exact zero mirror difference `f⁺ X - f⁺ (J X) = 0`. -/
theorem reflection_parity_projection_exact {α : Type*}
    (J : α → α) (hJ : ∀ X, J (J X) = X) (f : α → ℝ) (X : α) :
    let fPos : α → ℝ := fun Y => (f Y + f (J Y)) / 2
    let fNeg : α → ℝ := fun Y => (f Y - f (J Y)) / 2
    (f X = fPos X + fNeg X) ∧
    (fPos (J X) = fPos X) ∧
    (fNeg (J X) = -fNeg X) ∧
    (fPos X - fPos (J X) = 0) := by
  intro fPos fNeg
  have hJJ : J (J X) = X := hJ X
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only [fPos, fNeg]; ring
  · dsimp only [fPos]; rw [hJJ]; ring
  · dsimp only [fNeg]; rw [hJJ]; ring
  · dsimp only [fPos]; rw [hJJ]; ring

end M3D24.ScaleInvariantMultiSite
