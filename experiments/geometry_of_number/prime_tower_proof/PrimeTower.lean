import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.SpectralLoheNystromDuality
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-X11 Formal Proof Packet — The Open Multi-Prime Tower & Non-Compact Affine Scale Emergence

Proves the algebraic, geometric, thermodynamic, and continuous-time foundations of Experiment
R-X11 (`prime_tower`), directly importing `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital`
(`18f6765b3`) and addressing Gaps 1–3 of `PRIME_MANIFOLD_ROADMAP.md`:

1. **Gap 1 — Non-Compact Affine/Hyperbolic Scale Rigidity (`AffPlus`):**
   - `affine_clash_forces_exact_log_prime`: In `Aff⁺(ℝ) ⊂ PSL(2, ℝ)`, the single arithmetic clash
     `gM ∘ gS = gS^p ∘ gM` (`p ≥ 2`, `gS.b ≠ 0`) forces `gS.lam = 0` (pure parabolic shift) AND
     `gM.lam = log p` UNIQUELY — with zero supplied order clues, zero logarithms, and zero free
     scale constant.
   - `affine_full_gauge_invariance_of_log_scale`: The hyperbolic shift `lam` is 100% invariant
     under conjugation by EVERY invertible affine coordinate change `u ↦ α u + β` (`α ≠ 0`,
     including sign flips `α < 0`).
   - `affine_commuting_primes_unique_zero_and_number_line`: Commuting prime dilations
     `gP ∘ gQ = gQ ∘ gP` pin a unique shared fixed point `u₀ = -gP.b / (p - 1) = -gQ.b / (q - 1)`
     (the emergent zero!), recovering `(u n - u₀) / gS.b = n` for every `n ≥ 1`.
   - `compact_ortho_zero_log_det_obstruction`: Every compact orthogonal matrix `Rᵀ * R = 1`
     satisfies `|det R| = 1` and `log |det R| = 0`, explaining why pure compact `SO(D)` rotations
     cannot carry nonzero hyperbolic dilation `log p`.

2. **Gap 2 — Primorial Tower (`Z/2Z ← Z/6Z ← Z/30Z`), Chebyshev InfoNCE Law & `SO(8)` Witness:**
   - `primorial_modProj_regular`: The modular projection `Fin (p * P) → Fin P` is an exact regular
     `p`-to-1 quotient map.
   - `primorial_tower_chebyshev_infonce_law`: Invoking `FaithfulGaugeCoherenceCapital`, every step
     of the primorial tower leaves `meanVec`, `nematicCov`, and `participationRatio` invariant
     under collapse while InfoNCE charges `≥ (p*P)(γ_d/β)(log p - log(1 + (p*P-1)e^{β(c_max-1)}))`,
     summing additively across `P₃ = 2 · 3 · 5 = 30` to Chebyshev's `ϑ(5) = log 2 + log 3 + log 5`.
   - Constructive `SO(8)` 3-prime witness (`Z/30Z = Z₂ × Z₃ × Z₅`) with orthogonal unit-determinant
     generators `RAdd30`, `RMul7_30`, `RMul11_30` satisfying exact commutativity
     `RMul7_30 * RMul11_30 = RMul11_30 * RMul7_30`, exact non-Abelian twists
     `RMul7_30 * RAdd30 = RAdd30^7 * RMul7_30` and `RMul11_30 * RAdd30 = RAdd30^11 * RMul11_30`,
     strict non-commutativity with `RAdd30`, and exact unit-sphere `Q30` transport `+1` on all
     three operators simultaneously.

3. **Living Non-Compact `Aff⁺(ℝ)` + Foundation CLR + 1D InfoNCE Ascent & Lie Cauterization:**
   - Smooth bounded Lorentzian edge alignment `c_e = (σ² - δ_e²) / (σ² + δ_e²) ∈ (-1, 1]`.
   - `affInfoNCE_shadow_gap`: Exact logarithmic erasure gap for 1D Euclidean InfoNCE.
   - `affine_living_clr_ascent_pointwise` & `affine_living_clr_ascent_on_interval`: Exact
     continuous-time 3-sector (`u, λ, b, K`) Free Coherence Capital ascent `dF_aff/dt ≥ 0` with
     positivity `K_e(t) > 0` and `MonotoneOn` on `[0, T]` discharged automatically via
     `JointCoherenceAscent.clr_coupling_pos`.
   - `affine_lie_cauterization_radius`: Exact closed-form critical residual radius
     `δ² ≥ σ² (r - 4)/(r + 4) ↔ c_e ≤ 4/r` triggering Foundation's `4/r` betrayal death line.

## Honest Scope
- Continuous-time differential laws hold along smooth trajectories satisfying the stated ODEs;
  discrete RK2 integration error is verified numerically in Gate 1.
- Chebyshev identity `log 30 = log 2 + log 3 + log 5` follows from unique factorization and
  `log(ab) = log a + log b`; it does NOT prove the Prime Number Theorem or address zeta zeros.
-/

namespace Platonic.PrimeTower

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Non-Compact Affine/Hyperbolic Group `Aff⁺(ℝ)` & Exact `λ_p = log p` Rigidity -/

/-- Element `(lam, b)` of the connected affine/hyperbolic Borel group `Aff⁺(ℝ) ⊂ PSL(2, ℝ)`,
acting on `u ∈ ℝ` as `u ↦ exp(lam) * u + b`. -/
@[ext]
structure AffPlus where
  lam : ℝ
  b : ℝ

/-- Affine action `u ↦ exp(lam) * u + b`. -/
def affApply (g : AffPlus) (u : ℝ) : ℝ :=
  Real.exp g.lam * u + g.b

/-- Group identity `(0, 0)`. -/
def affOne : AffPlus := ⟨0, 0⟩

/-- Group composition `(g ∘ h)(u) = g(h(u))`. -/
def affComp (g h : AffPlus) : AffPlus :=
  ⟨g.lam + h.lam, Real.exp g.lam * h.b + g.b⟩

/-- Group inverse in `Aff⁺(ℝ)`. -/
def affInv (g : AffPlus) : AffPlus :=
  ⟨-g.lam, -Real.exp (-g.lam) * g.b⟩

/-- Natural-number iterate `g^n` in `Aff⁺(ℝ)`. -/
def affPow (g : AffPlus) : ℕ → AffPlus
  | 0 => affOne
  | n + 1 => affComp g (affPow g n)

theorem affApply_one (u : ℝ) : affApply affOne u = u := by
  simp [affApply, affOne]

theorem affComp_apply (g h : AffPlus) (u : ℝ) :
    affApply (affComp g h) u = affApply g (affApply h u) := by
  simp only [affApply, affComp, Real.exp_add]
  ring

theorem affComp_inv_right (g : AffPlus) : affComp g (affInv g) = affOne := by
  ext
  · simp [affComp, affInv, affOne]
  · simp only [affComp, affInv, affOne]
    have hmul : Real.exp g.lam * (-Real.exp (-g.lam) * g.b) = -(Real.exp g.lam * Real.exp (-g.lam)) * g.b := by ring
    rw [hmul, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
    ring

theorem affPow_lam (g : AffPlus) (n : ℕ) : (affPow g n).lam = (n : ℝ) * g.lam := by
  induction n with
  | zero => simp [affPow, affOne]
  | succ k ih =>
      simp only [affPow, affComp, ih, Nat.cast_succ]
      ring

theorem affPow_b_of_lam_zero (g : AffPlus) (hlam : g.lam = 0) (n : ℕ) :
    (affPow g n).b = (n : ℝ) * g.b := by
  induction n with
  | zero => simp [affPow, affOne]
  | succ k ih =>
      simp only [affPow, affComp, hlam, Real.exp_zero, one_mul, ih, Nat.cast_succ]
      ring

/-- **EXACT FULL `Aff(ℝ)` GAUGE INVARIANCE OF HYPERBOLIC LOG-SCALE `λ`.**
Conjugating `g ∈ Aff⁺(ℝ)` by ANY invertible affine coordinate map `u ↦ α u + β` (`α ≠ 0`,
including reflections `α < 0`) leaves the scaling factor `exp(g.lam)` — hence `g.lam` — identically
invariant. -/
theorem affine_full_gauge_invariance_of_log_scale (g : AffPlus) (α β : ℝ) (hα : α ≠ 0) (u : ℝ) :
    α * affApply g ((u - β) / α) + β =
      Real.exp g.lam * u + (α * g.b + (1 - Real.exp g.lam) * β) := by
  unfold affApply
  field_simp [hα]
  ring

/-- **EXACT `λ_p = log p` RIGIDITY FROM THE AFFINE COMMUTATION CLASH.**
In `Aff⁺(ℝ)`, if `gM ∘ gS = gS^p ∘ gM` for any integer `p ≥ 2` and non-degenerate `gS.b ≠ 0`,
then necessarily `gS.lam = 0` (pure parabolic translation) AND `gM.lam = log p` uniquely — with
zero supplied order clues, zero logarithms, and zero free scale constant. -/
theorem affine_clash_forces_exact_log_prime (gS gM : AffPlus) (p : ℕ) (hp : 2 ≤ p)
    (hb : gS.b ≠ 0) (hclash : affComp gM gS = affComp (affPow gS p) gM) :
    gS.lam = 0 ∧ gM.lam = Real.log (p : ℝ) := by
  have hp_gt1 : (1 : ℝ) < (p : ℝ) := by exact_mod_cast (show 1 < p by omega)
  have hp_sub_ne : (p : ℝ) - 1 ≠ 0 := sub_ne_zero.mpr hp_gt1.ne'
  have hlam_eq : gM.lam + gS.lam = (p : ℝ) * gS.lam + gM.lam := by
    have h := congr_arg AffPlus.lam hclash
    simpa [affComp, affPow_lam] using h
  have hS_lam : gS.lam = 0 := by
    have hmul : ((p : ℝ) - 1) * gS.lam = 0 := by linarith
    exact (mul_eq_zero.mp hmul).resolve_left hp_sub_ne
  have hb_eq : Real.exp gM.lam * gS.b + gM.b = Real.exp ((p : ℝ) * gS.lam) * gM.b + (p : ℝ) * gS.b := by
    have h := congr_arg AffPlus.b hclash
    simpa [affComp, affPow_lam, affPow_b_of_lam_zero gS hS_lam p] using h
  rw [hS_lam, mul_zero, Real.exp_zero, one_mul] at hb_eq
  have hexp_eq : Real.exp gM.lam = (p : ℝ) := by
    have hmul : (Real.exp gM.lam - (p : ℝ)) * gS.b = 0 := by linarith
    have hsub := (mul_eq_zero.mp hmul).resolve_right hb
    linarith
  refine ⟨hS_lam, ?_⟩
  rw [← hexp_eq, Real.log_exp]

/-- **EMERGENT ZERO & EXACT NUMBER-LINE RECOVERY FROM COMMUTING PRIME DILATIONS.**
If two prime dilations `gP, gQ` (`p, q ≥ 2`) both clash with `gS` (`gS.b ≠ 0`) and commute with
each other (`gP ∘ gQ = gQ ∘ gP`), then:
1. Both pin the EXACT SAME unique fixed point `u₀ = -gP.b / (p - 1) = -gQ.b / (q - 1)` (the hidden zero);
2. Any sequence obeying `u(n+1) = gS(u n)` and `u(p) = gP(u 1)` satisfies `(u n - u₀) / gS.b = n`
   for EVERY `n ≥ 1` (recovering exact integer identities and total order independent of sign/scale). -/
theorem affine_commuting_primes_unique_zero_and_number_line
    (gS gP gQ : AffPlus) (p q : ℕ) (hp : 2 ≤ p) (hq : 2 ≤ q) (hb : gS.b ≠ 0)
    (hclashP : affComp gP gS = affComp (affPow gS p) gP)
    (hclashQ : affComp gQ gS = affComp (affPow gS q) gQ)
    (hcomm : affComp gP gQ = affComp gQ gP)
    (u : ℕ → ℝ) (hstep : ∀ n : ℕ, 1 ≤ n → u (n + 1) = affApply gS (u n))
    (hmul1 : u p = affApply gP (u 1)) :
    let u0 := -gP.b / ((p : ℝ) - 1)
    (u0 = -gQ.b / ((q : ℝ) - 1)) ∧
    (affApply gP u0 = u0 ∧ affApply gQ u0 = u0) ∧
    (∀ n : ℕ, 1 ≤ n → u n = u0 + (n : ℝ) * gS.b ∧ (u n - u0) / gS.b = (n : ℝ)) := by
  intro u0
  obtain ⟨hS_lam, hP_lam⟩ := affine_clash_forces_exact_log_prime gS gP p hp hb hclashP
  obtain ⟨_, hQ_lam⟩ := affine_clash_forces_exact_log_prime gS gQ q hq hb hclashQ
  have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast (show 0 < p by omega)
  have hq_pos : (0 : ℝ) < (q : ℝ) := by exact_mod_cast (show 0 < q by omega)
  have hp1_ne : (p : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (p : ℝ) := by exact_mod_cast (show 1 < p by omega)
    linarith
  have hq1_ne : (q : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (q : ℝ) := by exact_mod_cast (show 1 < q by omega)
    linarith
  have hexpP : Real.exp gP.lam = (p : ℝ) := by rw [hP_lam, Real.exp_log hp_pos]
  have hexpQ : Real.exp gQ.lam = (q : ℝ) := by rw [hQ_lam, Real.exp_log hq_pos]
  have hcomm_b : (p : ℝ) * gQ.b + gP.b = (q : ℝ) * gP.b + gQ.b := by
    have h := congr_arg AffPlus.b hcomm
    simpa [affComp, hexpP, hexpQ] using h
  have hu0_eq : u0 = -gQ.b / ((q : ℝ) - 1) := by
    dsimp only [u0]
    rw [div_eq_div_iff hp1_ne hq1_ne]
    linarith
  have hfixP : affApply gP u0 = u0 := by
    unfold affApply
    rw [hexpP]
    dsimp only [u0]
    field_simp [hp1_ne]
    ring
  have hfixQ : affApply gQ u0 = u0 := by
    rw [hu0_eq]
    unfold affApply
    rw [hexpQ]
    field_simp [hq1_ne]
    ring
  have hlin : ∀ k : ℕ, u (1 + k) = u 1 + (k : ℝ) * gS.b := by
    intro k
    induction k with
    | zero => simp
    | succ m ih =>
        have hm1 : 1 ≤ 1 + m := by omega
        have hst := hstep (1 + m) hm1
        have hidx : 1 + (m + 1) = (1 + m) + 1 := by omega
        rw [hidx, hst, affApply, hS_lam, Real.exp_zero, one_mul, ih, Nat.cast_succ]
        ring
  have hup_lin : u p = u 1 + ((p : ℝ) - 1) * gS.b := by
    have h := hlin (p - 1)
    have hidx : 1 + (p - 1) = p := by omega
    have hcast : ((p - 1 : ℕ) : ℝ) = (p : ℝ) - 1 := by
      rw [Nat.cast_sub (show 1 ≤ p by omega), Nat.cast_one]
    rw [hidx, hcast] at h
    exact h
  have hu1_eq : u 1 = u0 + gS.b := by
    have hmul_eq : u 1 + ((p : ℝ) - 1) * gS.b = (p : ℝ) * u 1 + gP.b := by
      rw [← hup_lin, hmul1, affApply, hexpP]
    dsimp only [u0]
    have hrel : ((p : ℝ) - 1) * (u 1 - gS.b) = -gP.b := by linarith
    have hdiv : u 1 - gS.b = -gP.b / ((p : ℝ) - 1) := (eq_div_iff hp1_ne).mpr (by linarith)
    linarith
  refine ⟨hu0_eq, ⟨hfixP, hfixQ⟩, ?_⟩
  intro n hn
  have h := hlin (n - 1)
  have hidx : 1 + (n - 1) = n := by omega
  have hcast : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := by
    rw [Nat.cast_sub hn, Nat.cast_one]
  rw [hidx, hcast, hu1_eq] at h
  have hun : u n = u0 + (n : ℝ) * gS.b := by linarith
  refine ⟨hun, ?_⟩
  rw [hun, add_sub_cancel_left, mul_div_cancel_right₀ _ hb]

/-- **COMPACT ORTHOGONAL ZERO-DILATION OBSTRUCTION.**
Every compact orthogonal matrix `Rᵀ * R = 1` satisfies `|det R| = 1` and `log |det R| = 0`,
formalizing why pure compact `SO(D)` rotations cannot carry a nonzero hyperbolic dilation `log p`. -/
theorem compact_ortho_zero_log_det_obstruction {D : ℕ} (R : Matrix (Fin D) (Fin D) ℝ)
    (hR : Rᵀ * R = 1) :
    |R.det| = 1 ∧ Real.log |R.det| = 0 := by
  have hsq : R.det ^ 2 = 1 := by
    have hdet := congr_arg Matrix.det hR
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at hdet
    nlinarith
  have habs : |R.det| = 1 := by
    have h1 : |R.det| ^ 2 = 1 := by rw [sq_abs]; exact hsq
    nlinarith [abs_nonneg R.det]
  exact ⟨habs, by rw [habs, Real.log_one]⟩

/-! ## Section 2: Primorial Tower, Chebyshev InfoNCE Erasure Law, & Constructive `SO(8)` 3-Prime Witness -/

/-- Canonical modular projection `Fin (p * P) → Fin P` sending `i ↦ i mod P`. -/
def modProj {p P : ℕ} (hP : 0 < P) (i : Fin (p * P)) : Fin P :=
  ⟨i.val % P, Nat.mod_lt i.val hP⟩

/-- Every modular projection `Fin (p * P) → Fin P` is an exact regular `p`-to-1 quotient map. -/
theorem primorial_modProj_regular {p P : ℕ} (hP : 0 < P) (k : Fin P) :
    (Finset.univ.filter (fun i : Fin (p * P) => modProj hP i = k)).card = p := by
  have hbij : (Finset.univ.filter (fun i : Fin (p * P) => modProj hP i = k)).card =
      (Finset.univ : Finset (Fin p)).card := by
    refine Finset.card_bij'
      (fun i _ => ⟨i.val / P, (Nat.div_lt_iff_lt_mul hP).mpr i.isLt⟩)
      (fun q _ => ⟨q.val * P + k.val, by
        have h1 : (q.val + 1) * P ≤ p * P := Nat.mul_le_mul_right P q.isLt
        have h2 : q.val * P + k.val < (q.val + 1) * P := by
          rw [add_mul, one_mul]
          exact Nat.add_lt_add_left k.isLt _
        exact lt_of_lt_of_le h2 h1⟩)
      ?_ ?_ ?_ ?_
    · intro _ _; exact Finset.mem_univ _
    · intro q _
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      apply Fin.ext
      change (q.val * P + k.val) % P = k.val
      rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt k.isLt]
    · intro i hi
      apply Fin.ext
      have hmod : i.val % P = k.val := congr_arg Fin.val (Finset.mem_filter.mp hi).2
      change (i.val / P) * P + k.val = i.val
      rw [← hmod, mul_comm, Nat.div_add_mod]
    · intro q _
      apply Fin.ext
      change (q.val * P + k.val) / P = q.val
      rw [mul_comm q.val P, Nat.mul_add_div hP, Nat.div_eq_of_lt k.isLt, add_zero]
  simpa using hbij

/-- **PRIMORIAL TOWER QUOTIENT BLINDNESS & CHEBYSHEV InfoNCE ERASURE LAW.**
Directly invokes `Foundation.Rung0.FaithfulGaugeCoherenceCapital`:
1. Collapsing a `p * P`-site crystal onto its `mod P` quotient shadow leaves `meanVec`, `nematicCov`,
   and `participationRatio` identically unchanged (so `PR(G)` / Nematic / `C_p` are 100% blind);
2. Full log-sum-exp InfoNCE penalizes the `p`-fold erasure by at least
   `(p * P) (γ_d / β) (log p - log(1 + (p * P - 1) exp(β(c_max - 1))))`;
3. Across the 3-prime primorial tower `P₃ = 2 · 3 · 5 = 30`, the exact per-site asymptotic erasure
   cost adds strictly to Chebyshev's `ϑ(5) = log 2 + log 3 + log 5`. -/
theorem primorial_tower_chebyshev_infonce_law
    {p P D : ℕ} [NeZero (p * P)] (hp : 0 < p) (hP : 0 < P)
    {γ_d β c_max : ℝ} (hγd : 0 < γ_d) (hβ : 0 < β)
    (Q_sep : Fin (p * P) → Fin D → ℝ) (hunit_sep : ∀ i, normSq (Q_sep i) = 1)
    (hsep : ∀ i j, j ≠ i → dot (Q_sep i) (Q_sep j) ≤ c_max)
    (Q₀ : Fin P → Fin D → ℝ) (hunit₀ : ∀ k, normSq (Q₀ k) = 1) :
    let f := modProj (p := p) hP
    (meanVec (Q₀ ∘ f) = meanVec Q₀) ∧
    (nematicCov (Q₀ ∘ f) = nematicCov Q₀) ∧
    (participationRatio (gramMatrix (Q₀ ∘ f)) = participationRatio (gramMatrix Q₀)) ∧
    (((p * P : ℕ) : ℝ) * (γ_d / β) * (Real.log (p : ℝ) -
        Real.log (1 + ((p * P - 1 : ℕ) : ℝ) * Real.exp (β * (c_max - 1)))) ≤
      infoncePotential γ_d β (Q₀ ∘ f) - infoncePotential γ_d β Q_sep) ∧
    ((γ_d / β) * Real.log (30 : ℝ) =
      (γ_d / β) * Real.log (2 : ℝ) + (γ_d / β) * Real.log (3 : ℝ) +
      (γ_d / β) * Real.log (5 : ℝ)) := by
  intro f
  have hN : 0 < p * P := Nat.mul_pos hp hP
  have hf : ∀ k : Fin P, (Finset.univ.filter (fun i : Fin (p * P) => f i = k)).card = p :=
    fun k => primorial_modProj_regular hP k
  have hblind := nematic_participationRatio_and_quotient_blindness hN hP hp
    Q_sep hunit_sep Q₀ hunit₀ f hf
  have hsh : ∀ i : Fin (p * P), ∃ S : Finset (Fin (p * P)),
      p ≤ S.card ∧ ∀ j ∈ S, dot ((Q₀ ∘ f) i) ((Q₀ ∘ f) j) = 1 := by
    intro i
    refine ⟨Finset.univ.filter (fun j : Fin (p * P) => f j = f i), (hf (f i)).ge, ?_⟩
    intro j hj
    have hfj : f j = f i := (Finset.mem_filter.mp hj).2
    change dot (Q₀ (f i)) (Q₀ (f j)) = 1
    rw [hfj]
    exact hunit₀ (f i)
  have hgap := (infonce_shadow_gap_and_log_factor_erasure_law hγd hβ p hp
    Q_sep (Q₀ ∘ f) hunit_sep hsep hsh).2.2.2.1
  have hcheb : (γ_d / β) * Real.log (30 : ℝ) =
      (γ_d / β) * Real.log (2 : ℝ) + (γ_d / β) * Real.log (3 : ℝ) +
      (γ_d / β) * Real.log (5 : ℝ) := by
    have h30 : (30 : ℝ) = ((2 * 3 : ℕ) : ℝ) * (5 : ℝ) := by norm_num
    have h6 : ((2 * 3 : ℕ) : ℝ) = (2 : ℝ) * (3 : ℝ) := by norm_num
    rw [h30, Real.log_mul (by norm_num) (by norm_num), h6,
      Real.log_mul (by norm_num) (by norm_num)]
    ring
  exact ⟨hblind.2.2.2.1, hblind.2.2.2.2.1, hblind.2.2.2.2.2.1, hgap, hcheb⟩

/-- Fundamental `Z/30Z = Z₂ × Z₃ × Z₅` angle `θ₃ = 2π/3` and `θ₅ = 2π/5`. -/
def th3 : ℝ := 2 * Real.pi / 3
def th5 : ℝ := 2 * Real.pi / 5

/-- Explicit 8×8 orthogonal block matrix for `R_+` on `Z/30Z = Z₂ ⊕ Z₃ ⊕ Z₅ ⊕ parity(1D)`:
`-1` on slot 0 (`Z₂`), `Rot(2π/3)` on slots 1–2 (`Z₃`), `Rot(2π/5) ⊕ Rot(4π/5)` on slots 3–6 (`Z₅`),
and `-1` on parity slot 7 (lifting `det` to `+1`). -/
def RAdd30 (k : ℕ) : Matrix (Fin 8) (Fin 8) ℝ :=
  !![((-1 : ℝ) ^ k), 0, 0, 0, 0, 0, 0, 0;
     0, Real.cos ((k : ℝ) * th3), -Real.sin ((k : ℝ) * th3), 0, 0, 0, 0, 0;
     0, Real.sin ((k : ℝ) * th3),  Real.cos ((k : ℝ) * th3), 0, 0, 0, 0, 0;
     0, 0, 0, Real.cos ((k : ℝ) * th5), -Real.sin ((k : ℝ) * th5), 0, 0, 0;
     0, 0, 0, Real.sin ((k : ℝ) * th5),  Real.cos ((k : ℝ) * th5), 0, 0, 0;
     0, 0, 0, 0, 0, Real.cos ((k : ℝ) * (2 * th5)), -Real.sin ((k : ℝ) * (2 * th5)), 0;
     0, 0, 0, 0, 0, Real.sin ((k : ℝ) * (2 * th5)),  Real.cos ((k : ℝ) * (2 * th5)), 0;
     0, 0, 0, 0, 0, 0, 0, ((-1 : ℝ) ^ k)]

/-- Explicit 8×8 orthogonal matrix for prime multiplier `×7` on `Z/30Z`:
`7 ≡ (1, 1, 2) mod (2, 3, 5)` — trivial on `Z₂` & `Z₃`, Galois 4-cycle on `Z₅`, `-1` on slot 7. -/
def RMul7_30 : Matrix (Fin 8) (Fin 8) ℝ :=
  !![1, 0, 0, 0, 0, 0, 0, 0;
     0, 1, 0, 0, 0, 0, 0, 0;
     0, 0, 1, 0, 0, 0, 0, 0;
     0, 0, 0, 0, 0, 1, 0, 0;
     0, 0, 0, 0, 0, 0, 1, 0;
     0, 0, 0, 1, 0, 0, 0, 0;
     0, 0, 0, 0, -1, 0, 0, 0;
     0, 0, 0, 0, 0, 0, 0, -1]

/-- Explicit 8×8 orthogonal matrix for prime multiplier `×11` on `Z/30Z`:
`11 ≡ (1, 2, 1) mod (2, 3, 5)` — trivial on `Z₂` & `Z₅`, reflection on `Z₃`, `-1` on slot 7. -/
def RMul11_30 : Matrix (Fin 8) (Fin 8) ℝ :=
  !![1, 0, 0, 0, 0, 0, 0, 0;
     0, 1, 0, 0, 0, 0, 0, 0;
     0, 0, -1, 0, 0, 0, 0, 0;
     0, 0, 0, 1, 0, 0, 0, 0;
     0, 0, 0, 0, 1, 0, 0, 0;
     0, 0, 0, 0, 0, 1, 0, 0;
     0, 0, 0, 0, 0, 0, 1, 0;
     0, 0, 0, 0, 0, 0, 0, -1]

/-- Explicit unit-sphere `S⁷` embedding of `x : ℕ` for the 3-prime primorial `Z/30Z`:
equal `1/3` energy per prime fiber (`Z₂, Z₃, Z₅`), zero on parity lift slot 7. -/
def Q30 (x : ℕ) : Fin 8 → ℝ :=
  ![(1 / Real.sqrt 3) * ((-1 : ℝ) ^ x),
    (1 / Real.sqrt 3) * Real.cos ((x : ℝ) * th3),
    (1 / Real.sqrt 3) * Real.sin ((x : ℝ) * th3),
    (1 / Real.sqrt 6) * Real.cos ((x : ℝ) * th5),
    (1 / Real.sqrt 6) * Real.sin ((x : ℝ) * th5),
    (1 / Real.sqrt 6) * Real.cos ((x : ℝ) * (2 * th5)),
    (1 / Real.sqrt 6) * Real.sin ((x : ℝ) * (2 * th5)),
    0]

private lemma cos_sin_periodic_mul_2pi (a : ℝ) (m : ℤ) :
    Real.cos (a + (m : ℝ) * (2 * Real.pi)) = Real.cos a ∧
    Real.sin (a + (m : ℝ) * (2 * Real.pi)) = Real.sin a :=
  ⟨Real.cos_add_int_mul_two_pi a m, Real.sin_add_int_mul_two_pi a m⟩

theorem RAdd30_ortho (k : ℕ) : (RAdd30 k)ᵀ * RAdd30 k = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [RAdd30, Matrix.mul_apply, Fin.sum_univ_eight] <;>
    first
    | (ring; done)
    | (rw [← pow_add, ← two_mul, pow_mul]; norm_num)
    | (have hc := Real.cos_sq_add_sin_sq ((k : ℝ) * th3); linarith)
    | (have hc := Real.cos_sq_add_sin_sq ((k : ℝ) * th5); linarith)
    | (have hc := Real.cos_sq_add_sin_sq ((k : ℝ) * (2 * th5)); linarith)

theorem RMul7_30_ortho : RMul7_30ᵀ * RMul7_30 = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [RMul7_30, Matrix.mul_apply, Fin.sum_univ_eight]

theorem RMul11_30_ortho : RMul11_30ᵀ * RMul11_30 = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [RMul11_30, Matrix.mul_apply, Fin.sum_univ_eight]

theorem RAdd30_mul (a b : ℕ) : RAdd30 a * RAdd30 b = RAdd30 (a + b) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [RAdd30, Matrix.mul_apply, Fin.sum_univ_eight, pow_add, Nat.cast_add, add_mul] <;>
    first
    | ring1
    | (rw [Real.cos_add]; all_goals ring)
    | (rw [Real.sin_add]; all_goals ring)

theorem RAdd30_pow (k : ℕ) : (RAdd30 1) ^ k = RAdd30 k := by
  induction k with
  | zero =>
      ext i j; fin_cases i <;> fin_cases j <;> simp [RAdd30]
  | succ m ih =>
      rw [pow_succ, ih, RAdd30_mul]

/-- **SIMULTANEOUS COMMUTING PRIME MULTIPLIERS (`×7`, `×11`) ON `Z/30Z`.** -/
theorem primorial30_multipliers_commute :
    RMul7_30 * RMul11_30 = RMul11_30 * RMul7_30 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [RMul7_30, RMul11_30, Matrix.mul_apply, Fin.sum_univ_eight]

/-- **EXACT NON-ABELIAN AFFINE TWIST FOR `×7` ON `Z/30Z` (`R_{×7} R_+ = R_+^7 R_{×7}`).** -/
theorem primorial30_mul7_twist :
    RMul7_30 * RAdd30 1 = (RAdd30 1) ^ 7 * RMul7_30 := by
  rw [RAdd30_pow]
  have h73 : (7 : ℝ) * th3 = th3 + (2 : ℤ) * (2 * Real.pi) := by unfold th3; push_cast; ring
  have h75 : (7 : ℝ) * th5 = 2 * th5 + (1 : ℤ) * (2 * Real.pi) := by unfold th5; push_cast; ring
  have h145 : (7 : ℝ) * (2 * th5) = -th5 + (3 : ℤ) * (2 * Real.pi) := by unfold th5; push_cast; ring
  have hc73 := (cos_sin_periodic_mul_2pi th3 2).1
  have hs73 := (cos_sin_periodic_mul_2pi th3 2).2
  have hc75 := (cos_sin_periodic_mul_2pi (2 * th5) 1).1
  have hs75 := (cos_sin_periodic_mul_2pi (2 * th5) 1).2
  have hc145 := (cos_sin_periodic_mul_2pi (-th5) 3).1
  have hs145 := (cos_sin_periodic_mul_2pi (-th5) 3).2
  rw [← h73] at hc73 hs73
  rw [← h75] at hc75 hs75
  rw [← h145, Real.cos_neg] at hc145
  rw [← h145, Real.sin_neg] at hs145
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [RAdd30, RMul7_30, Matrix.mul_apply, Fin.sum_univ_eight, hc73, hs73, hc75, hs75, hc145, hs145] <;>
    norm_num

/-- **EXACT NON-ABELIAN AFFINE TWIST FOR `×11` ON `Z/30Z` (`R_{×11} R_+ = R_+^{11} R_{×11}`).** -/
theorem primorial30_mul11_twist :
    RMul11_30 * RAdd30 1 = (RAdd30 1) ^ 11 * RMul11_30 := by
  rw [RAdd30_pow]
  have h113 : (11 : ℝ) * th3 = -th3 + (4 : ℤ) * (2 * Real.pi) := by unfold th3; push_cast; ring
  have h115 : (11 : ℝ) * th5 = th5 + (2 : ℤ) * (2 * Real.pi) := by unfold th5; push_cast; ring
  have h225 : (11 : ℝ) * (2 * th5) = 2 * th5 + (4 : ℤ) * (2 * Real.pi) := by unfold th5; push_cast; ring
  have hc113 := (cos_sin_periodic_mul_2pi (-th3) 4).1
  have hs113 := (cos_sin_periodic_mul_2pi (-th3) 4).2
  have hc115 := (cos_sin_periodic_mul_2pi th5 2).1
  have hs115 := (cos_sin_periodic_mul_2pi th5 2).2
  have hc225 := (cos_sin_periodic_mul_2pi (2 * th5) 4).1
  have hs225 := (cos_sin_periodic_mul_2pi (2 * th5) 4).2
  rw [← h113, Real.cos_neg] at hc113
  rw [← h113, Real.sin_neg] at hs113
  rw [← h115] at hc115 hs115
  rw [← h225] at hc225 hs225
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [RAdd30, RMul11_30, Matrix.mul_apply, Fin.sum_univ_eight, hc113, hs113, hc115, hs115, hc225, hs225] <;>
    norm_num

/-- **STRICT NON-ABELIAN CURVATURE ON BOTH MULTIPLIERS.** -/
theorem primorial30_nonabelian_both :
    RMul7_30 * RAdd30 1 ≠ RAdd30 1 * RMul7_30 ∧
    RMul11_30 * RAdd30 1 ≠ RAdd30 1 * RMul11_30 := by
  constructor
  · intro h
    have h35 := congr_fun (congr_fun h 3) 5
    simp [RAdd30, RMul7_30, Matrix.mul_apply, Fin.sum_univ_eight] at h35
    have hlt : Real.cos (2 * th5) < Real.cos th5 := by
      apply Real.cos_lt_cos_of_nonneg_of_le_pi
      · unfold th5; positivity
      · unfold th5; linarith [Real.pi_pos]
      · unfold th5; linarith [Real.pi_pos]
    linarith
  · intro h
    have h12 := congr_fun (congr_fun h 1) 2
    simp [RAdd30, RMul11_30, Matrix.mul_apply, Fin.sum_univ_eight] at h12
    have hsin_pos : 0 < Real.sin th3 := by
      apply Real.sin_pos_of_pos_of_lt_pi
      · unfold th3; positivity
      · unfold th3; linarith [Real.pi_pos]
    linarith

/-- **EXACT UNIT-SPHERE NORM & SIMULTANEOUS `+1` TRANSPORT FOR ALL 30 ELEMENTS OF `Z/30Z`.** -/
theorem Q30_unit_and_exact_transport (x : ℕ) :
    normSq (Q30 x) = 1 ∧
    RAdd30 1 *ᵥ Q30 x = Q30 (x + 1) ∧
    RMul7_30 *ᵥ Q30 x = Q30 (7 * x) ∧
    RMul11_30 *ᵥ Q30 x = Q30 (11 * x) := by
  have hsq3 : (1 / Real.sqrt 3) ^ 2 = 1 / 3 := by
    rw [div_pow, one_pow, Real.sq_sqrt (by norm_num)]
  have hsq6 : (1 / Real.sqrt 6) ^ 2 = 1 / 6 := by
    rw [div_pow, one_pow, Real.sq_sqrt (by norm_num)]
  have hunit : normSq (Q30 x) = 1 := by
    unfold normSq dot
    simp only [Fin.sum_univ_eight, Q30, Matrix.cons_val, mul_zero, add_zero]
    have h1 : ((-1 : ℝ) ^ x) ^ 2 = 1 := by rw [← pow_mul, mul_comm, pow_mul]; norm_num
    have hc3 := Real.cos_sq_add_sin_sq ((x : ℝ) * th3)
    have hc5 := Real.cos_sq_add_sin_sq ((x : ℝ) * th5)
    have hc25 := Real.cos_sq_add_sin_sq ((x : ℝ) * (2 * th5))
    nlinarith [hsq3, hsq6, sq_nonneg (1 / Real.sqrt 3), sq_nonneg (1 / Real.sqrt 6)]
  have hAdd : RAdd30 1 *ᵥ Q30 x = Q30 (x + 1) := by
    ext i
    fin_cases i <;>
      simp [RAdd30, Q30, Matrix.mulVec, dotProduct, Fin.sum_univ_eight, pow_succ, Nat.cast_add, add_mul] <;>
      first
      | ring1
      | (rw [Real.cos_add]; all_goals ring)
      | (rw [Real.sin_add]; all_goals ring)
  have hMul7 : RMul7_30 *ᵥ Q30 x = Q30 (7 * x) := by
    have hpar7 : (-1 : ℝ) ^ (7 * x) = (-1 : ℝ) ^ x := by
      have hsplit : 7 * x = x + 2 * (3 * x) := by omega
      rw [hsplit, pow_add, pow_mul]; norm_num
    have h73 : (7 : ℝ) * (x : ℝ) * th3 = (x : ℝ) * th3 + ((2 * x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th3; push_cast; ring
    have h75 : (7 : ℝ) * (x : ℝ) * th5 = (x : ℝ) * (2 * th5) + ((x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th5; push_cast; ring
    have h145 : (7 : ℝ) * (x : ℝ) * (2 * th5) = -((x : ℝ) * th5) + ((3 * x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th5; push_cast; ring
    have hc73 := (cos_sin_periodic_mul_2pi ((x : ℝ) * th3) (2 * x : ℕ)).1
    have hs73 := (cos_sin_periodic_mul_2pi ((x : ℝ) * th3) (2 * x : ℕ)).2
    have hc75 := (cos_sin_periodic_mul_2pi ((x : ℝ) * (2 * th5)) (x : ℕ)).1
    have hs75 := (cos_sin_periodic_mul_2pi ((x : ℝ) * (2 * th5)) (x : ℕ)).2
    have hc145 := (cos_sin_periodic_mul_2pi (-((x : ℝ) * th5)) (3 * x : ℕ)).1
    have hs145 := (cos_sin_periodic_mul_2pi (-((x : ℝ) * th5)) (3 * x : ℕ)).2
    rw [← h73] at hc73 hs73
    rw [← h75] at hc75 hs75
    rw [← h145, Real.cos_neg] at hc145
    rw [← h145, Real.sin_neg] at hs145
    ext i
    fin_cases i <;>
      simp [RMul7_30, Q30, Matrix.mulVec, dotProduct, Fin.sum_univ_eight, hpar7, hc73, hs73, hc75, hs75, hc145, hs145]
  have hMul11 : RMul11_30 *ᵥ Q30 x = Q30 (11 * x) := by
    have hpar11 : (-1 : ℝ) ^ (11 * x) = (-1 : ℝ) ^ x := by
      have hsplit : 11 * x = x + 2 * (5 * x) := by omega
      rw [hsplit, pow_add, pow_mul]; norm_num
    have h113 : (11 : ℝ) * (x : ℝ) * th3 = -((x : ℝ) * th3) + ((4 * x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th3; push_cast; ring
    have h115 : (11 : ℝ) * (x : ℝ) * th5 = (x : ℝ) * th5 + ((2 * x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th5; push_cast; ring
    have h225 : (11 : ℝ) * (x : ℝ) * (2 * th5) = (x : ℝ) * (2 * th5) + ((4 * x : ℕ) : ℤ) * (2 * Real.pi) := by
      unfold th5; push_cast; ring
    have hc113 := (cos_sin_periodic_mul_2pi (-((x : ℝ) * th3)) (4 * x : ℕ)).1
    have hs113 := (cos_sin_periodic_mul_2pi (-((x : ℝ) * th3)) (4 * x : ℕ)).2
    have hc115 := (cos_sin_periodic_mul_2pi ((x : ℝ) * th5) (2 * x : ℕ)).1
    have hs115 := (cos_sin_periodic_mul_2pi ((x : ℝ) * th5) (2 * x : ℕ)).2
    have hc225 := (cos_sin_periodic_mul_2pi ((x : ℝ) * (2 * th5)) (4 * x : ℕ)).1
    have hs225 := (cos_sin_periodic_mul_2pi ((x : ℝ) * (2 * th5)) (4 * x : ℕ)).2
    rw [← h113, Real.cos_neg] at hc113
    rw [← h113, Real.sin_neg] at hs113
    rw [← h115] at hc115 hs115
    rw [← h225] at hc225 hs225
    ext i
    fin_cases i <;>
      simp [RMul11_30, Q30, Matrix.mulVec, dotProduct, Fin.sum_univ_eight, hpar11, hc113, hs113, hc115, hs115, hc225, hs225]
  exact ⟨hunit, hAdd, hMul7, hMul11⟩

/-! ## Section 3: Non-Compact Living `Aff⁺(ℝ)` + Foundation CLR + 1D InfoNCE Ascent & Cauterization -/

/-- Edge residual `δ_e = u_dst - (exp(λ_op) u_src + b_op)`. -/
def affResidual {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  u (edges e).dst - (Real.exp (lam (edges e).op) * u (edges e).src + b (edges e).op)

/-- Smooth bounded Lorentzian edge alignment `c_e = (σ² - δ_e²) / (σ² + δ_e²) ∈ (-1, 1]`. -/
def affEdgeAlign {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op) (σ : ℝ)
    (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  let δ := affResidual edges u lam b e
  (σ ^ 2 - δ ^ 2) / (σ ^ 2 + δ ^ 2)

/-- Derivative `dc/dδ = -4 σ² δ / (σ² + δ²)²`. -/
def affAlignDeriv {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op) (σ : ℝ)
    (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  let δ := affResidual edges u lam b e;
  (-(4 * σ ^ 2 * δ)) / (σ ^ 2 + δ ^ 2) ^ 2

theorem abs_affEdgeAlign_le_one {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    {σ : ℝ} (hσ : 0 < σ) (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (e : Fin E) :
    |affEdgeAlign edges σ u lam b e| ≤ 1 := by
  unfold affEdgeAlign
  set δ := affResidual edges u lam b e
  have hden : 0 < σ ^ 2 + δ ^ 2 := by positivity
  rw [abs_le]
  constructor
  · rw [le_div_iff₀ hden]; nlinarith
  · rw [div_le_iff₀ hden]; nlinarith

/-- **EXACT LIE-CAUTERIZATION RESIDUAL RADIUS BELOW FOUNDATION'S `4/r` DEATH LINE.**
For `σ > 0`, `r > 4`, `η > 0`, an affine edge drops onto or below Foundation's `4/r` death line
if and only if `δ_e² ≥ σ² (r - 4) / (r + 4)`, triggering strictly negative CLR drift `clrDrift < 0`
at every positive bond strength `k > 0`. -/
theorem affine_lie_cauterization_radius {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    {σ η r : ℝ} (hσ : 0 < σ) (hη : 0 < η) (hr4 : 4 < r)
    (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (e : Fin E) :
    (affEdgeAlign edges σ u lam b e ≤ 4 / r ↔
      σ ^ 2 * ((r - 4) / (r + 4)) ≤ (affResidual edges u lam b e) ^ 2) ∧
    (σ ^ 2 * ((r - 4) / (r + 4)) ≤ (affResidual edges u lam b e) ^ 2 →
      ∀ k : ℝ, 0 < k → clrDrift η r (affEdgeAlign edges σ u lam b e) k < 0) := by
  have hr : 0 < r := by linarith
  have hrp : 0 < r + 4 := by linarith
  set δ := affResidual edges u lam b e
  have hden : 0 < σ ^ 2 + δ ^ 2 := by positivity
  have hiff : affEdgeAlign edges σ u lam b e ≤ 4 / r ↔ σ ^ 2 * ((r - 4) / (r + 4)) ≤ δ ^ 2 := by
    unfold affEdgeAlign
    change (σ ^ 2 - δ ^ 2) / (σ ^ 2 + δ ^ 2) ≤ 4 / r ↔ σ ^ 2 * ((r - 4) / (r + 4)) ≤ δ ^ 2
    rw [div_le_div_iff₀ hden hr, mul_div_assoc', div_le_iff₀ hrp]
    constructor <;> intro h <;> nlinarith
  exact ⟨hiff, fun hrad _ hk => clrDrift_neg_of_le_four_div hη hr (hiff.mpr hrad) hk⟩

/-- 1D Euclidean Boltzmann self-contrast sum `Z_i(u; β) = ∑_j exp(-β (u_i - u_j)²)`. -/
def affInfonceSum {N : ℕ} (β : ℝ) (u : Fin N → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, Real.exp (-(β * (u i - u j) ^ 2))

/-- Normalized 1D Boltzmann self-contrast partition sum `P_i = Z_i / N`. -/
def affInfoncePartition {N : ℕ} (β : ℝ) (u : Fin N → ℝ) (i : Fin N) : ℝ :=
  affInfonceSum β u i / (N : ℝ)

/-- Row-normalized 1D Boltzmann weight `p_{ij} = exp(-β (u_i - u_j)²) / Z_i`. -/
def affInfonceWeight {N : ℕ} (β : ℝ) (u : Fin N → ℝ) (i j : Fin N) : ℝ :=
  Real.exp (-(β * (u i - u j) ^ 2)) / affInfonceSum β u i

/-- 1D Euclidean InfoNCE self-distinguishability potential. -/
def affInfoncePotential {N : ℕ} (γ_d β : ℝ) (u : Fin N → ℝ) : ℝ :=
  (γ_d / β) * ∑ i : Fin N, Real.log (affInfoncePartition β u i)

private lemma affInfonceSum_pos {N : ℕ} [NeZero N] (β : ℝ) (u : Fin N → ℝ) (i : Fin N) :
    0 < affInfonceSum β u i :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩

private lemma affInfoncePartition_pos {N : ℕ} [NeZero N] (β : ℝ) (u : Fin N → ℝ) (i : Fin N) :
    0 < affInfoncePartition β u i :=
  div_pos (affInfonceSum_pos β u i) (Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N)))

/-- **1D EUCLIDEAN InfoNCE LOGARITHMIC ERASURE GAP.**
Penalizes any `m`-fold point collision on the open line relative to a `d_min`-separated line by at
least `N (γ_d / β) (log m - log(1 + (N - 1) exp(-β d_min²)))`. -/
theorem affInfoNCE_shadow_gap {N : ℕ} [NeZero N] {γ_d β d_min : ℝ} (hγd : 0 < γ_d) (hβ : 0 < β)
    (m : ℕ) (hm : 0 < m) (u_sep u_sh : Fin N → ℝ)
    (hsep : ∀ i j : Fin N, j ≠ i → d_min ^ 2 ≤ (u_sep i - u_sep j) ^ 2)
    (hsh : ∀ i : Fin N, ∃ S : Finset (Fin N), m ≤ S.card ∧ ∀ j ∈ S, u_sh j = u_sh i) :
    (N : ℝ) * (γ_d / β) * (Real.log (m : ℝ) -
        Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2)))) ≤
      affInfoncePotential γ_d β u_sh - affInfoncePotential γ_d β u_sep := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hγβ_pos : 0 < γ_d / β := div_pos hγd hβ
  have hsite : ∀ i : Fin N,
      Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2))) ≤
        Real.log (affInfoncePartition β u_sh i) - Real.log (affInfoncePartition β u_sep i) := by
    intro i
    obtain ⟨S, hcard, hS⟩ := hsh i
    have hlo : (m : ℝ) ≤ affInfonceSum β u_sh i := by
      calc (m : ℝ) ≤ (S.card : ℝ) := Nat.cast_le.mpr hcard
        _ = ∑ _j ∈ S, (1 : ℝ) := by rw [Finset.sum_const, nsmul_eq_mul, mul_one]
        _ = ∑ j ∈ S, Real.exp (-(β * (u_sh i - u_sh j) ^ 2)) :=
              Finset.sum_congr rfl fun j hj => by rw [hS j hj, sub_self, zero_pow two_ne_zero, mul_zero, neg_zero, Real.exp_zero]
        _ ≤ ∑ j ∈ Finset.univ, Real.exp (-(β * (u_sh i - u_sh j) ^ 2)) :=
              Finset.sum_le_univ_sum_of_nonneg fun _ => (Real.exp_pos _).le
    have hup : affInfonceSum β u_sep i ≤ 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2)) := by
      unfold affInfonceSum
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      simp only [sub_self, zero_pow two_ne_zero, mul_zero, neg_zero, Real.exp_zero]
      have hcard_e : (Finset.univ.erase i).card = N - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
      have hrest : ∑ j ∈ Finset.univ.erase i, Real.exp (-(β * (u_sep i - u_sep j) ^ 2)) ≤
          ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2)) := by
        calc ∑ j ∈ Finset.univ.erase i, Real.exp (-(β * (u_sep i - u_sep j) ^ 2))
            ≤ ∑ _j ∈ Finset.univ.erase i, Real.exp (-(β * d_min ^ 2)) := by
                refine Finset.sum_le_sum fun j hj => Real.exp_le_exp.mpr ?_
                exact neg_le_neg (mul_le_mul_of_nonneg_left (hsep i j (Finset.ne_of_mem_erase hj)) hβ.le)
          _ = ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2)) := by
                rw [Finset.sum_const, nsmul_eq_mul, hcard_e]
      linarith
    have hbr_pos : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (-(β * d_min ^ 2)) := by positivity
    have hlog_lo := Real.log_le_log (div_pos hm_pos hN_pos) (div_le_div_of_nonneg_right hlo hN_pos.le)
    rw [Real.log_div hm_pos.ne' hN_pos.ne'] at hlog_lo
    have hlog_up := Real.log_le_log (affInfoncePartition_pos β u_sep i) (div_le_div_of_nonneg_right hup hN_pos.le)
    rw [Real.log_div hbr_pos.ne' hN_pos.ne'] at hlog_up
    unfold affInfoncePartition at *
    linarith
  have hsum := Finset.sum_le_sum (s := Finset.univ) fun i _ => mul_le_mul_of_nonneg_left (hsite i) hγβ_pos.le
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  unfold affInfoncePotential
  linarith

/-- Living non-compact `Aff⁺(ℝ)` + Foundation CLR + 1D InfoNCE Free Coherence Capital. -/
def affFreeCapital {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (r σ γ₁ γ_v γ_d β : ℝ)
    (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, (K e * affEdgeAlign edges σ u lam b e - clrCost r (K e))) -
  (γ₁ / 2) * (∑ i : Fin N, u i) ^ 2 -
  (γ_v / 4) * ((∑ i : Fin N, u i ^ 2) / (N : ℝ) - 1) ^ 2 -
  affInfoncePotential γ_d β u

/-- Exact Euclidean gradient `∂F_aff / ∂u_i`. -/
def affGradU {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ γ₁ γ_v γ_d β : ℝ) (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then K e * affAlignDeriv edges σ u lam b e else 0) -
  (∑ e : Fin E, if (edges e).src = i then K e * affAlignDeriv edges σ u lam b e * Real.exp (lam (edges e).op) else 0) -
  γ₁ * (∑ j : Fin N, u j) -
  (γ_v / (N : ℝ)) * ((∑ j : Fin N, u j ^ 2) / (N : ℝ) - 1) * u i +
  2 * γ_d * ∑ j : Fin N, (affInfonceWeight β u i j + affInfonceWeight β u j i) * (u i - u j)

/-- Exact gradient `∂F_aff / ∂λ_a`. -/
def affGradLam {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  ∑ e : Fin E, if (edges e).op = a then
    -(K e * affAlignDeriv edges σ u lam b e * Real.exp (lam a) * u (edges e).src) else 0

/-- Exact gradient `∂F_aff / ∂b_a`. -/
def affGradB {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (u : Fin N → ℝ) (lam b : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  ∑ e : Fin E, if (edges e).op = a then -(K e * affAlignDeriv edges σ u lam b e) else 0

private lemma affInfoncePotential_hasDerivAt {N : ℕ} [NeZero N] (γ_d β : ℝ) (hβ : β ≠ 0)
    (u : ℝ → Fin N → ℝ) (vu : Fin N → ℝ) (t : ℝ)
    (hu : ∀ i, HasDerivAt (fun s => u s i) (vu i) t) :
    HasDerivAt (fun s => affInfoncePotential γ_d β (u s))
      (-(∑ i : Fin N, (2 * γ_d * ∑ j : Fin N,
        (affInfonceWeight β (u t) i j + affInfonceWeight β (u t) j i) * (u t i - u t j)) * vu i)) t := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hexp : ∀ i j : Fin N,
      HasDerivAt (fun s => Real.exp (-(β * (u s i - u s j) ^ 2)))
        (Real.exp (-(β * (u t i - u t j) ^ 2)) * (-(2 * β * (u t i - u t j) * (vu i - vu j)))) t := by
    intro i j
    have hdiff := (hu i).sub (hu j)
    have hsq : HasDerivAt (fun s => (u s i - u s j) ^ 2) (2 * (u t i - u t j) * (vu i - vu j)) t := by
      convert hdiff.pow 2 using 1
      simp only [Pi.sub_apply]
      ring
    have hneg : HasDerivAt (fun s => -(β * (u s i - u s j) ^ 2))
        (-(2 * β * (u t i - u t j) * (vu i - vu j))) t := by
      convert (hsq.const_mul β).neg using 1; ring
    exact hneg.exp
  have hpart : ∀ i : Fin N,
      HasDerivAt (fun s => affInfoncePartition β (u s) i)
        ((∑ j : Fin N, Real.exp (-(β * (u t i - u t j) ^ 2)) *
          (-(2 * β * (u t i - u t j) * (vu i - vu j)))) / (N : ℝ)) t :=
    fun i => (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hexp i j).div_const (N : ℝ)
  have hlog : ∀ i : Fin N,
      HasDerivAt (fun s => Real.log (affInfoncePartition β (u s) i))
        (-(2 * β) * ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * (vu i - vu j)) t := by
    intro i
    have h := (hpart i).log (affInfoncePartition_pos β (u t) i).ne'
    convert h using 1
    unfold affInfoncePartition affInfonceWeight
    rw [div_div_div_cancel_right₀ hN_pos.ne']
    unfold affInfonceSum
    rw [Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hlog i).const_mul (γ_d / β)
  convert htot using 1
  symm
  have hbc : (γ_d / β) * (-(2 * β)) = -(2 * γ_d) := by field_simp [hβ]
  calc (γ_d / β) * ∑ i : Fin N, -(2 * β) *
          ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * (vu i - vu j)
      = -(2 * γ_d) * ∑ i : Fin N, ∑ j : Fin N,
          affInfonceWeight β (u t) i j * (u t i - u t j) * (vu i - vu j) := by
            rw [← Finset.mul_sum, ← mul_assoc, hbc]
    _ = -(2 * γ_d) * ((∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * vu i) -
                      (∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * vu j)) := by
            congr 1
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun j _ => by ring
    _ = -(2 * γ_d) * ((∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * vu i) +
                      (∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) j i * (u t i - u t j) * vu i)) := by
            congr 1
            have hswap : -(∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) i j * (u t i - u t j) * vu j) =
                ∑ i : Fin N, ∑ j : Fin N, affInfonceWeight β (u t) j i * (u t i - u t j) * vu i := by
              rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [← Finset.sum_neg_distrib]
              refine Finset.sum_congr rfl fun j _ => by ring
            linarith
    _ = -(∑ i : Fin N, (2 * γ_d * ∑ j : Fin N,
          (affInfonceWeight β (u t) i j + affInfonceWeight β (u t) j i) * (u t i - u t j)) * vu i) := by
            rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_add_distrib]
            simp only [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_neg_distrib]
            refine Finset.sum_congr rfl fun j _ => by ring

/-- **POINTWISE 3-SECTOR NON-COMPACT `Aff⁺(ℝ)` + FOUNDATION CLR + 1D InfoNCE ASCENT.** -/
theorem affine_living_clr_ascent_pointwise {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r σ η_lam η_b η_K γ₁ γ_v γ_d β : ℝ)
    (hr : 0 < r) (hσ : 0 < σ) (hηl : 0 ≤ η_lam) (hηb : 0 ≤ η_b) (hηK : 0 ≤ η_K) (hβ : β ≠ 0)
    (u : ℝ → Fin N → ℝ) (lam b : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hKpos : ∀ e, 0 < K t e)
    (hu : ∀ i, HasDerivAt (fun s => u s i) (affGradU edges σ γ₁ γ_v γ_d β (u t) (lam t) (b t) (K t) i) t)
    (hlam : ∀ a, HasDerivAt (fun s => lam s a) (η_lam * affGradLam edges σ (u t) (lam t) (b t) (K t) a) t)
    (hb : ∀ a, HasDerivAt (fun s => b s a) (η_b * affGradB edges σ (u t) (lam t) (b t) (K t) a) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e)) t) :
    let vu := fun i => affGradU edges σ γ₁ γ_v γ_d β (u t) (lam t) (b t) (K t) i
    let gl := fun a => affGradLam edges σ (u t) (lam t) (b t) (K t) a
    let gb := fun a => affGradB edges σ (u t) (lam t) (b t) (K t) a
    let Fdot :=
      (∑ i : Fin N, (vu i) ^ 2) +
      (∑ a : Fin M_op, η_lam * (gl a) ^ 2) +
      (∑ a : Fin M_op, η_b * (gb a) ^ 2) +
      (∑ e : Fin E, clrMobility η_K (K t e) *
        (clrCostSlope r (K t e) - affEdgeAlign edges σ (u t) (lam t) (b t) e) ^ 2)
    HasDerivAt (fun s => affFreeCapital edges r σ γ₁ γ_v γ_d β (u s) (lam s) (b s) (K s)) Fdot t ∧
    0 ≤ Fdot := by
  intro vu gl gb Fdot
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  have hAlign : HasDerivAt (fun s => ∑ e : Fin E, K s e * affEdgeAlign edges σ (u s) (lam s) (b s) e)
      (∑ e : Fin E,
        (clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
            affEdgeAlign edges σ (u t) (lam t) (b t) e +
          K t e * (affAlignDeriv edges σ (u t) (lam t) (b t) e *
            (vu (edges e).dst -
             Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src -
             Real.exp (lam t (edges e).op) * vu (edges e).src -
             η_b * gb (edges e).op)))) t := by
    refine HasDerivAt.fun_sum fun e _ => ?_
    set a := (edges e).op
    have hδ : HasDerivAt (fun s => affResidual edges (u s) (lam s) (b s) e)
        (vu (edges e).dst - Real.exp (lam t a) * (η_lam * gl a) * u t (edges e).src -
          Real.exp (lam t a) * vu (edges e).src - η_b * gb a) t := by
      have hexp := (hlam a).exp
      have hprod := hexp.mul (hu (edges e).src)
      have hsum := hprod.add (hb a)
      have hsub := (hu (edges e).dst).sub hsum
      convert hsub using 1
      ring
    have hc : HasDerivAt (fun s => affEdgeAlign edges σ (u s) (lam s) (b s) e)
        (affAlignDeriv edges σ (u t) (lam t) (b t) e *
          (vu (edges e).dst - Real.exp (lam t a) * (η_lam * gl a) * u t (edges e).src -
            Real.exp (lam t a) * vu (edges e).src - η_b * gb a)) t := by
      set δ0 := affResidual edges (u t) (lam t) (b t) e
      have hden_ne : σ ^ 2 + δ0 ^ 2 ≠ 0 := by positivity
      have hnum : HasDerivAt (fun s => σ ^ 2 - (affResidual edges (u s) (lam s) (b s) e) ^ 2)
          (-(2 * δ0 * (vu (edges e).dst - Real.exp (lam t a) * (η_lam * gl a) * u t (edges e).src -
            Real.exp (lam t a) * vu (edges e).src - η_b * gb a))) t := by
        convert (hasDerivAt_const t (σ ^ 2)).sub (hδ.pow 2) using 1; ring
      have hden : HasDerivAt (fun s => σ ^ 2 + (affResidual edges (u s) (lam s) (b s) e) ^ 2)
          (2 * δ0 * (vu (edges e).dst - Real.exp (lam t a) * (η_lam * gl a) * u t (edges e).src -
            Real.exp (lam t a) * vu (edges e).src - η_b * gb a)) t := by
        convert (hasDerivAt_const t (σ ^ 2)).add (hδ.pow 2) using 1; ring
      have hdiv := hnum.div hden hden_ne
      convert hdiv using 1
      unfold affAlignDeriv
      change -(4 * σ ^ 2 * δ0) / (σ ^ 2 + δ0 ^ 2) ^ 2 * _ = _
      field_simp [hden_ne]
      ring
    exact (hK e).mul hc
  have hMaint : HasDerivAt (fun s => ∑ e : Fin E, clrCost r (K s e))
      (∑ e : Fin E, clrCostSlope r (K t e) *
        clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e)) t :=
    HasDerivAt.fun_sum fun e _ => by
      simpa [Function.comp_def] using (clrCost_hasDerivAt r (K t e) (hKpos e)).comp t (hK e)
  have hDip : HasDerivAt (fun s => (γ₁ / 2) * (∑ i : Fin N, u s i) ^ 2)
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, u t j) * vu i) t := by
    have hs := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hu i
    have hsq : HasDerivAt (fun s => (∑ i : Fin N, u s i) ^ 2)
        (2 * (∑ j : Fin N, u t j) * (∑ i : Fin N, vu i)) t := by
      convert hs.pow 2 using 1; ring
    convert hsq.const_mul (γ₁ / 2) using 1
    rw [← Finset.mul_sum]
    ring
  have hVar : HasDerivAt (fun s => (γ_v / 4) * ((∑ i : Fin N, u s i ^ 2) / (N : ℝ) - 1) ^ 2)
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, u t j ^ 2) / (N : ℝ) - 1) * u t i) * vu i) t := by
    have hsq_sum : HasDerivAt (fun s => ∑ i : Fin N, u s i ^ 2)
        (∑ i : Fin N, 2 * u t i * vu i) t :=
      HasDerivAt.fun_sum fun i _ => by convert (hu i).pow 2 using 1; ring
    have havg : HasDerivAt (fun s => (∑ i : Fin N, u s i ^ 2) / (N : ℝ) - 1)
        ((∑ i : Fin N, 2 * u t i * vu i) / (N : ℝ)) t :=
      (hsq_sum.div_const (N : ℝ)).sub_const 1
    have htot := (havg.pow 2).const_mul (γ_v / 4)
    convert htot using 1
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one]
    have hdiv : (∑ i : Fin N, 2 * u t i * vu i) / (N : ℝ) = ∑ i : Fin N, (2 * u t i * vu i) / (N : ℝ) :=
      Finset.sum_div _ _ _
    rw [hdiv, ← mul_assoc, ← mul_assoc, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by field_simp [hN_ne]; ring
  have hInfo := affInfoncePotential_hasDerivAt γ_d β hβ u vu t hu
  have hEdgeDiff : HasDerivAt
      (fun s => ∑ e : Fin E, (K s e * affEdgeAlign edges σ (u s) (lam s) (b s) e - clrCost r (K s e)))
      ((∑ e : Fin E,
        (clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
            affEdgeAlign edges σ (u t) (lam t) (b t) e +
          K t e * (affAlignDeriv edges σ (u t) (lam t) (b t) e *
            (vu (edges e).dst -
             Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src -
             Real.exp (lam t (edges e).op) * vu (edges e).src -
             η_b * gb (edges e).op)))) -
       (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e))) t := by
    have hsub := hAlign.sub hMaint
    convert hsub using 1
    ext s; simp only [Pi.sub_apply, Finset.sum_sub_distrib]
  have hF := ((hEdgeDiff.sub hDip).sub hVar).sub hInfo
  -- Collect the 4 orthogonal gradient blocks
  have hU_dst : ∑ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * vu (edges e).dst =
      ∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
        K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e else 0) * vu i := by
    have h1 : ∀ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * vu (edges e).dst =
        ∑ i : Fin N, (if (edges e).dst = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e else 0) * vu i := by
      intro e
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    simp_rw [h1]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => by rw [Finset.sum_mul]
  have hU_src : ∑ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
        Real.exp (lam t (edges e).op) * vu (edges e).src =
      ∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
        K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * Real.exp (lam t (edges e).op) else 0) * vu i := by
    have h1 : ∀ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          Real.exp (lam t (edges e).op) * vu (edges e).src =
        ∑ i : Fin N, (if (edges e).src = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * Real.exp (lam t (edges e).op) else 0) * vu i := by
      intro e
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    simp_rw [h1]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => by rw [Finset.sum_mul]
  have hLam_part : ∑ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
        Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src) =
      ∑ a : Fin M_op, η_lam * (gl a) ^ 2 := by
    have h1 : ∀ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src) =
        ∑ a : Fin M_op, (if (edges e).op = a then
          -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * Real.exp (lam t a) * u t (edges e).src) else 0) *
          (η_lam * gl a) := by
      intro e
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      ring
    simp_rw [h1]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.sum_mul]
    change gl a * (η_lam * gl a) = η_lam * (gl a) ^ 2
    ring
  have hB_part : ∑ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
        (η_b * gb (edges e).op)) =
      ∑ a : Fin M_op, η_b * (gb a) ^ 2 := by
    have h1 : ∀ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          (η_b * gb (edges e).op)) =
        ∑ a : Fin M_op, (if (edges e).op = a then
          -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e) else 0) * (η_b * gb a) := by
      intro e
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      ring
    simp_rw [h1]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.sum_mul]
    change gb a * (η_b * gb a) = η_b * (gb a) ^ 2
    ring
  have hCLR_part :
      (∑ e : Fin E, clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
          affEdgeAlign edges σ (u t) (lam t) (b t) e) -
      (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e)) =
      ∑ e : Fin E, clrMobility η_K (K t e) *
          (clrCostSlope r (K t e) - affEdgeAlign edges σ (u t) (lam t) (b t) e) ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) (hKpos e) hr.ne']
    ring
  have hU_tot :
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e else 0) * vu i) -
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * Real.exp (lam t (edges e).op) else 0) * vu i) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, u t j) * vu i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, u t j ^ 2) / (N : ℝ) - 1) * u t i) * vu i) -
      (-(∑ i : Fin N, (2 * γ_d * ∑ j : Fin N,
        (affInfonceWeight β (u t) i j + affInfonceWeight β (u t) j i) * (u t i - u t j)) * vu i)) =
      ∑ i : Fin N, (vu i) ^ 2 := by
    rw [sub_neg_eq_add]
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hlin : (∑ e : Fin E, if (edges e).dst = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e else 0) * vu i -
        (∑ e : Fin E, if (edges e).src = i then
          K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * Real.exp (lam t (edges e).op) else 0) * vu i -
        (γ₁ * ∑ j : Fin N, u t j) * vu i -
        ((γ_v / (N : ℝ)) * ((∑ j : Fin N, u t j ^ 2) / (N : ℝ) - 1) * u t i) * vu i +
        (2 * γ_d * ∑ j : Fin N,
          (affInfonceWeight β (u t) i j + affInfonceWeight β (u t) j i) * (u t i - u t j)) * vu i =
        (affGradU edges σ γ₁ γ_v γ_d β (u t) (lam t) (b t) (K t) i) * vu i := by
      unfold affGradU; ring
    rw [hlin]
    change vu i * vu i = vu i ^ 2
    ring
  have hsplit :
      ∑ e : Fin E,
        (clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
            affEdgeAlign edges σ (u t) (lam t) (b t) e +
          K t e * (affAlignDeriv edges σ (u t) (lam t) (b t) e *
            (vu (edges e).dst -
             Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src -
             Real.exp (lam t (edges e).op) * vu (edges e).src -
             η_b * gb (edges e).op))) =
      (∑ e : Fin E, clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
          affEdgeAlign edges σ (u t) (lam t) (b t) e) +
      (∑ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e * vu (edges e).dst) -
      (∑ e : Fin E, K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          Real.exp (lam t (edges e).op) * vu (edges e).src) +
      (∑ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src)) +
      (∑ e : Fin E, -(K t e * affAlignDeriv edges σ (u t) (lam t) (b t) e *
          (η_b * gb (edges e).op))) := by
    simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => by ring
  have htotal :
      ((∑ e : Fin E,
        (clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e) *
            affEdgeAlign edges σ (u t) (lam t) (b t) e +
          K t e * (affAlignDeriv edges σ (u t) (lam t) (b t) e *
            (vu (edges e).dst -
             Real.exp (lam t (edges e).op) * (η_lam * gl (edges e).op) * u t (edges e).src -
             Real.exp (lam t (edges e).op) * vu (edges e).src -
             η_b * gb (edges e).op)))) -
       (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (affEdgeAlign edges σ (u t) (lam t) (b t) e) (K t e))) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, u t j) * vu i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, u t j ^ 2) / (N : ℝ) - 1) * u t i) * vu i) -
      (-(∑ i : Fin N, (2 * γ_d * ∑ j : Fin N,
        (affInfonceWeight β (u t) i j + affInfonceWeight β (u t) j i) * (u t i - u t j)) * vu i)) =
      Fdot := by
    rw [hsplit, hU_dst, hU_src, hLam_part, hB_part]
    linarith [hU_tot, hCLR_part]
  rw [htotal] at hF
  refine ⟨hF, ?_⟩
  apply add_nonneg
  · apply add_nonneg
    · apply add_nonneg
      · exact Finset.sum_nonneg fun _ _ => sq_nonneg _
      · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηl (sq_nonneg _)
    · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηb (sq_nonneg _)
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (clrMobility_nonneg η_K (K t e) hηK (hKpos e)) (sq_nonneg _)

/-- **INTERVAL POSITIVITY INVARIANCE & MONOTONE ASCENT ON `[0, T]` FOR LIVING `Aff⁺(ℝ)` + CLR.**
Discharges `K_e(t) > 0` automatically on `[0, T]` via `abs_affEdgeAlign_le_one` and Foundation's
`JointCoherenceAscent.clr_coupling_pos`, proving both the exponential lower barrier and exact
`MonotoneOn` of `affFreeCapital` across `[0, T]` with NO sphere constraint required. -/
theorem affine_living_clr_ascent_on_interval {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r σ η_lam η_b η_K γ₁ γ_v γ_d β T : ℝ)
    (hr : 0 < r) (hσ : 0 < σ) (hηl : 0 ≤ η_lam) (hηb : 0 ≤ η_b) (hηK : 0 ≤ η_K) (hβ : β ≠ 0)
    (u : ℝ → Fin N → ℝ) (lam b : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ)
    (h0 : ∀ e, 0 < K 0 e)
    (hu : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => u s' i) (affGradU edges σ γ₁ γ_v γ_d β (u s) (lam s) (b s) (K s) i) s)
    (hlam : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => lam s' a) (η_lam * affGradLam edges σ (u s) (lam s) (b s) (K s) a) s)
    (hb : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => b s' a) (η_b * affGradB edges σ (u s) (lam s) (b s) (K s) a) s)
    (hK : ∀ s ∈ Set.Icc 0 T, ∀ e,
      HasDerivAt (fun s' => K s' e) (clrDrift η_K r (affEdgeAlign edges σ (u s) (lam s) (b s) e) (K s e)) s) :
    (∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_K * (1 + 2 / r)) * t) ≤ K t e) ∧
    MonotoneOn (fun s => affFreeCapital edges r σ γ₁ γ_v γ_d β (u s) (lam s) (b s) (K s))
      (Set.Icc 0 T) := by
  have hpos_full : ∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_K * (1 + 2 / r)) * t) ≤ K t e := fun t ht e =>
    clr_coupling_pos η_K r T hηK
      (fun s => affEdgeAlign edges σ (u s) (lam s) (b s) e) (fun s => K s e)
      (fun s _ => abs_affEdgeAlign_le_one edges hσ (u s) (lam s) (b s) e)
      (fun s hs => hK s hs e) (h0 e) t ht
  refine ⟨hpos_full, ?_⟩
  have hasc := fun t (ht : t ∈ Set.Icc 0 T) =>
    affine_living_clr_ascent_pointwise edges r σ η_lam η_b η_K γ₁ γ_v γ_d β hr hσ hηl hηb hηK hβ
      u lam b K t (fun e => (hpos_full t ht e).1) (hu t ht) (hlam t ht) (hb t ht) (hK t ht)
  refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    (fun x hx => (hasc x hx).1.continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Icc]
    exact fun x hx => (hasc x (Set.Ioo_subset_Icc_self hx)).1.differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro x hx
    rw [(hasc x (Set.Ioo_subset_Icc_self hx)).1.deriv]
    exact (hasc x (Set.Ioo_subset_Icc_self hx)).2

/-! ## Section 4: Unimodular `SL(2, ℝ)` Representation & 2D Conformal Living `Aff⁺(ℝ)` Ascent -/

/-- Unimodular upper-triangular `SL(2, ℝ)` matrix of `(lam, bt)` (where physical translation is
`b = exp(lam / 2) * bt`). -/
def sl2Mat (lam bt : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.exp (lam / 2), bt; 0, Real.exp (-(lam / 2))]

/-- Every Borel element `sl2Mat lam bt` has exact determinant `+1` (lives in `SL(2, ℝ)`). -/
theorem sl2Mat_det (lam bt : ℝ) : (sl2Mat lam bt).det = 1 := by
  simp only [sl2Mat, Matrix.det_fin_two_of, mul_zero, sub_zero, ← Real.exp_add, add_neg_cancel,
    Real.exp_zero]

/-- Unimodular `SL(2, ℝ)` symplectic residual components on the 2D conformal plane `z_i = (x_i, y_i)`. -/
def sl2Dx {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (x : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * x (edges e).dst -
    Real.exp (lam (edges e).op / 2) * x (edges e).src - bt (edges e).op

def sl2Dy {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (y : Fin N → ℝ) (lam : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  Real.exp (-(lam (edges e).op / 2)) * y (edges e).dst -
    Real.exp (lam (edges e).op / 2) * y (edges e).src

/-- Exact equivalence between vanishing unimodular `SL(2, ℝ)` residual and the affine action
`affApply ⟨lam, exp(lam/2) * bt⟩` on the real line `y = 0`. -/
theorem sl2_residual_zero_iff_affApply (lam bt x_src x_dst : ℝ) :
    Real.exp (-(lam / 2)) * x_dst - Real.exp (lam / 2) * x_src - bt = 0 ↔
      x_dst = affApply ⟨lam, Real.exp (lam / 2) * bt⟩ x_src := by
  unfold affApply
  have hpos : 0 < Real.exp (lam / 2) := Real.exp_pos _
  have hinv : Real.exp (lam / 2) * Real.exp (-(lam / 2)) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hsq : Real.exp (lam / 2) * Real.exp (lam / 2) = Real.exp lam := by
    rw [← Real.exp_add]; congr 1; ring
  constructor
  · intro h
    have hmul : Real.exp (lam / 2) * (Real.exp (-(lam / 2)) * x_dst - Real.exp (lam / 2) * x_src - bt) = 0 := by
      rw [h, mul_zero]
    have hexp : Real.exp (lam / 2) * Real.exp (-(lam / 2)) * x_dst -
        (Real.exp (lam / 2) * Real.exp (lam / 2)) * x_src - Real.exp (lam / 2) * bt = 0 := by
      linarith
    rw [hinv, one_mul, hsq] at hexp
    linarith
  · intro h
    rw [h]
    have h1 : Real.exp (-(lam / 2)) * Real.exp lam = Real.exp (lam / 2) := by
      rw [← Real.exp_add]; congr 1; ring
    have h2 : Real.exp (-(lam / 2)) * Real.exp (lam / 2) = 1 := by
      rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
    calc Real.exp (-(lam / 2)) * (Real.exp lam * x_src + Real.exp (lam / 2) * bt) -
          Real.exp (lam / 2) * x_src - bt
        = (Real.exp (-(lam / 2)) * Real.exp lam) * x_src +
          (Real.exp (-(lam / 2)) * Real.exp (lam / 2)) * bt - Real.exp (lam / 2) * x_src - bt := by ring
      _ = 0 := by rw [h1, h2]; ring

/-- Smooth bounded 2D conformal Lorentzian edge alignment `c_e = (σ² - (dx² + dy²)) / (σ² + (dx² + dy²))`. -/
def confEdgeAlign {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op) (σ : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  let dx := sl2Dx edges x lam bt e
  let dy := sl2Dy edges y lam e
  let d2 := dx ^ 2 + dy ^ 2
  (σ ^ 2 - d2) / (σ ^ 2 + d2)

theorem abs_confEdgeAlign_le_one {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    {σ : ℝ} (hσ : 0 < σ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) :
    |confEdgeAlign edges σ x y lam bt e| ≤ 1 := by
  unfold confEdgeAlign
  set dx := sl2Dx edges x lam bt e
  set dy := sl2Dy edges y lam e
  set d2 := dx ^ 2 + dy ^ 2
  have hd2 : 0 ≤ d2 := add_nonneg (sq_nonneg _) (sq_nonneg _)
  have hden : 0 < σ ^ 2 + d2 := by positivity
  rw [abs_le]
  constructor
  · rw [le_div_iff₀ hden]; nlinarith
  · rw [div_le_iff₀ hden]; nlinarith

/-- Derivative factor `-4 σ² / (σ² + d²)²`. -/
def confAlignFac {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op) (σ : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (e : Fin E) : ℝ :=
  let dx := sl2Dx edges x lam bt e
  let dy := sl2Dy edges y lam e
  let d2 := dx ^ 2 + dy ^ 2;
  (-(4 * σ ^ 2)) / (σ ^ 2 + d2) ^ 2

/-- 2D Euclidean Boltzmann self-contrast sum `Z_i = ∑_j exp(-β ((x_i - x_j)² + (y_i - y_j)²))`. -/
def confInfonceSum {N : ℕ} (β : ℝ) (x y : Fin N → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, Real.exp (-(β * ((x i - x j) ^ 2 + (y i - y j) ^ 2)))

def confInfoncePartition {N : ℕ} (β : ℝ) (x y : Fin N → ℝ) (i : Fin N) : ℝ :=
  confInfonceSum β x y i / (N : ℝ)

def confInfonceWeight {N : ℕ} (β : ℝ) (x y : Fin N → ℝ) (i j : Fin N) : ℝ :=
  Real.exp (-(β * ((x i - x j) ^ 2 + (y i - y j) ^ 2))) / confInfonceSum β x y i

def confInfoncePotential {N : ℕ} (τ β : ℝ) (x y : Fin N → ℝ) : ℝ :=
  τ * ∑ i : Fin N, Real.log (confInfoncePartition β x y i)

private lemma confInfonceSum_pos {N : ℕ} [NeZero N] (β : ℝ) (x y : Fin N → ℝ) (i : Fin N) :
    0 < confInfonceSum β x y i :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩

private lemma confInfoncePartition_pos {N : ℕ} [NeZero N] (β : ℝ) (x y : Fin N → ℝ) (i : Fin N) :
    0 < confInfoncePartition β x y i :=
  div_pos (confInfonceSum_pos β x y i) (Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N)))

/-- 2D Conformal `SL(2, ℝ)` Free Coherence Capital (eliminating the 1D crossing barrier while
settling transversely onto `y = 0`). -/
def confFreeCapital {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (r σ γ₁ γ_v γ_y τ β : ℝ)
    (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, (K e * confEdgeAlign edges σ x y lam bt e - clrCost r (K e))) -
  (γ₁ / 2) * (∑ i : Fin N, x i) ^ 2 -
  (γ_v / 4) * ((∑ i : Fin N, x i ^ 2) / (N : ℝ) - 1) ^ 2 -
  (γ_y / 2) * (∑ i : Fin N, y i ^ 2) -
  confInfoncePotential τ β x y

def confGradX {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ γ₁ γ_v τ β : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then
    K e * confAlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e * Real.exp (-(lam (edges e).op / 2)) else 0) -
  (∑ e : Fin E, if (edges e).src = i then
    K e * confAlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e * Real.exp (lam (edges e).op / 2) else 0) -
  γ₁ * (∑ j : Fin N, x j) -
  (γ_v / (N : ℝ)) * ((∑ j : Fin N, x j ^ 2) / (N : ℝ) - 1) * x i +
  2 * (τ * β) * ∑ j : Fin N, (confInfonceWeight β x y i j + confInfonceWeight β x y j i) * (x i - x j)

def confGradY {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ γ_y τ β : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (i : Fin N) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then
    K e * confAlignFac edges σ x y lam bt e * sl2Dy edges y lam e * Real.exp (-(lam (edges e).op / 2)) else 0) -
  (∑ e : Fin E, if (edges e).src = i then
    K e * confAlignFac edges σ x y lam bt e * sl2Dy edges y lam e * Real.exp (lam (edges e).op / 2) else 0) -
  γ_y * y i +
  2 * (τ * β) * ∑ j : Fin N, (confInfonceWeight β x y i j + confInfonceWeight β x y j i) * (y i - y j)

def confGradLam {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  ∑ e : Fin E, if (edges e).op = a then
    -(1 / 2 : ℝ) * (K e * confAlignFac edges σ x y lam bt e *
      (sl2Dx edges x lam bt e * (Real.exp (-(lam a / 2)) * x (edges e).dst + Real.exp (lam a / 2) * x (edges e).src) +
       sl2Dy edges y lam e * (Real.exp (-(lam a / 2)) * y (edges e).dst + Real.exp (lam a / 2) * y (edges e).src))) else 0

def confGradBt {N M_op E : ℕ} (edges : Fin E → RelEdge N M_op)
    (σ : ℝ) (x y : Fin N → ℝ) (lam bt : Fin M_op → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : ℝ :=
  ∑ e : Fin E, if (edges e).op = a then
    -(K e * confAlignFac edges σ x y lam bt e * sl2Dx edges x lam bt e) else 0

private lemma confInfoncePotential_hasDerivAt {N : ℕ} [NeZero N] (τ β : ℝ)
    (x y : ℝ → Fin N → ℝ) (vx vy : Fin N → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (vx i) t)
    (hy : ∀ i, HasDerivAt (fun s => y s i) (vy i) t) :
    HasDerivAt (fun s => confInfoncePotential τ β (x s) (y s))
      (-(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) -
       (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i)) t := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne N))
  have hexp : ∀ i j : Fin N,
      HasDerivAt (fun s => Real.exp (-(β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2))))
        (Real.exp (-(β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2))) *
          (-(2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j))))) t := by
    intro i j
    have hdx := (hx i).sub (hx j)
    have hdy := (hy i).sub (hy j)
    have hsx : HasDerivAt (fun s => (x s i - x s j) ^ 2) (2 * (x t i - x t j) * (vx i - vx j)) t := by
      convert hdx.pow 2 using 1; simp only [Pi.sub_apply]; ring
    have hsy : HasDerivAt (fun s => (y s i - y s j) ^ 2) (2 * (y t i - y t j) * (vy i - vy j)) t := by
      convert hdy.pow 2 using 1; simp only [Pi.sub_apply]; ring
    have hneg : HasDerivAt (fun s => -(β * ((x s i - x s j) ^ 2 + (y s i - y s j) ^ 2)))
        (-(2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)))) t := by
      convert ((hsx.add hsy).const_mul β).neg using 1; ring
    exact hneg.exp
  have hpart : ∀ i : Fin N,
      HasDerivAt (fun s => confInfoncePartition β (x s) (y s) i)
        ((∑ j : Fin N, Real.exp (-(β * ((x t i - x t j) ^ 2 + (y t i - y t j) ^ 2))) *
          (-(2 * β * ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j))))) / (N : ℝ)) t :=
    fun i => (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hexp i j).div_const (N : ℝ)
  have hlog : ∀ i : Fin N,
      HasDerivAt (fun s => Real.log (confInfoncePartition β (x s) (y s) i))
        (-(2 * β) * ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j *
          ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j))) t := by
    intro i
    have h := (hpart i).log (confInfoncePartition_pos β (x t) (y t) i).ne'
    convert h using 1
    unfold confInfoncePartition confInfonceWeight
    rw [div_div_div_cancel_right₀ hN_pos.ne']
    unfold confInfonceSum
    rw [Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hlog i).const_mul τ
  convert htot using 1
  symm
  have hsym_pair : ∀ (z : Fin N → ℝ) (vz : Fin N → ℝ),
      -(2 * (τ * β)) * ∑ i : Fin N, ∑ j : Fin N,
        confInfonceWeight β (x t) (y t) i j * (z i - z j) * (vz i - vz j) =
      -(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
        (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (z i - z j)) * vz i) := by
    intro z vz
    have hsp :
        ∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * (vz i - vz j) =
        (∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * vz i) +
        (∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) j i * (z i - z j) * vz i) := by
      have h1 :
          ∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * (vz i - vz j) =
          (∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * vz i) -
          (∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * vz j) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      have h2 :
          -(∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j * (z i - z j) * vz j) =
          ∑ i : Fin N, ∑ j : Fin N, confInfonceWeight β (x t) (y t) j i * (z i - z j) * vz i := by
        rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      linarith
    rw [hsp, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    simp only [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hxy :
      τ * ∑ i : Fin N, -(2 * β) * ∑ j : Fin N, confInfonceWeight β (x t) (y t) i j *
        ((x t i - x t j) * (vx i - vx j) + (y t i - y t j) * (vy i - vy j)) =
      (-(2 * (τ * β)) * ∑ i : Fin N, ∑ j : Fin N,
        confInfonceWeight β (x t) (y t) i j * (x t i - x t j) * (vx i - vx j)) +
      (-(2 * (τ * β)) * ∑ i : Fin N, ∑ j : Fin N,
        confInfonceWeight β (x t) (y t) i j * (y t i - y t j) * (vy i - vy j)) := by
    rw [← Finset.mul_sum, ← mul_add, ← Finset.sum_add_distrib]
    have hc : τ * -(2 * β) = -(2 * (τ * β)) := by ring
    rw [← mul_assoc, hc]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hxy, hsym_pair (x t) vx, hsym_pair (y t) vy]
  ring

/-- **EXACT POINTWISE 2D CONFORMAL `SL(2, ℝ)` + FOUNDATION CLR + 2D InfoNCE ASCENT.**
Certifies the exact continuous-time ODE implemented in the R-X11 Python simulator, including
arbitrary non-negative soft-start CLR mobility `η_K ≥ 0` (which adds zero external work). -/
theorem conformal_sl2_living_clr_ascent_pointwise {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r σ η_u η_l η_b η_K γ₁ γ_v γ_y τ β : ℝ)
    (hr : 0 < r) (hσ : 0 < σ) (hηu : 0 ≤ η_u) (hηl : 0 ≤ η_l) (hηb : 0 ≤ η_b) (hηK : 0 ≤ η_K)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ) (t : ℝ)
    (hKpos : ∀ e, 0 < K t e)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (η_u * confGradX edges σ γ₁ γ_v τ β (x t) (y t) (lam t) (bt t) (K t) i) t)
    (hy : ∀ i, HasDerivAt (fun s => y s i) (η_u * confGradY edges σ γ_y τ β (x t) (y t) (lam t) (bt t) (K t) i) t)
    (hlam : ∀ a, HasDerivAt (fun s => lam s a) (η_l * confGradLam edges σ (x t) (y t) (lam t) (bt t) (K t) a) t)
    (hbt : ∀ a, HasDerivAt (fun s => bt s a) (η_b * confGradBt edges σ (x t) (y t) (lam t) (bt t) (K t) a) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e)) t) :
    let gx := fun i => confGradX edges σ γ₁ γ_v τ β (x t) (y t) (lam t) (bt t) (K t) i
    let gy := fun i => confGradY edges σ γ_y τ β (x t) (y t) (lam t) (bt t) (K t) i
    let gl := fun a => confGradLam edges σ (x t) (y t) (lam t) (bt t) (K t) a
    let gb := fun a => confGradBt edges σ (x t) (y t) (lam t) (bt t) (K t) a
    let Fdot :=
      (∑ i : Fin N, η_u * (gx i) ^ 2) +
      (∑ i : Fin N, η_u * (gy i) ^ 2) +
      (∑ a : Fin M_op, η_l * (gl a) ^ 2) +
      (∑ a : Fin M_op, η_b * (gb a) ^ 2) +
      (∑ e : Fin E, clrMobility η_K (K t e) *
        (clrCostSlope r (K t e) - confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) ^ 2)
    HasDerivAt (fun s => confFreeCapital edges r σ γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s)) Fdot t ∧
    0 ≤ Fdot := by
  intro gx gy gl gb Fdot
  set vx : Fin N → ℝ := fun i => η_u * gx i
  set vy : Fin N → ℝ := fun i => η_u * gy i
  set vl : Fin M_op → ℝ := fun a => η_l * gl a
  set vb : Fin M_op → ℝ := fun a => η_b * gb a
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  have hAlign : HasDerivAt (fun s => ∑ e : Fin E, K s e * confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e)
      (∑ e : Fin E,
        (clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
            confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e +
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
               vb (edges e).op) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * y t (edges e).src))))) t := by
    refine HasDerivAt.fun_sum fun e _ => ?_
    set a := (edges e).op
    have hep : HasDerivAt (fun s => Real.exp (lam s a / 2)) (Real.exp (lam t a / 2) * (vl a / 2)) t :=
      ((hlam a).div_const 2).exp
    have hem : HasDerivAt (fun s => Real.exp (-(lam s a / 2))) (Real.exp (-(lam t a / 2)) * (-(vl a / 2))) t :=
      (((hlam a).div_const 2).neg).exp
    have hdx : HasDerivAt (fun s => sl2Dx edges (x s) (lam s) (bt s) e)
        (Real.exp (-(lam t a / 2)) * vx (edges e).dst -
         Real.exp (lam t a / 2) * vx (edges e).src -
         (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t (edges e).dst +
           Real.exp (lam t a / 2) * x t (edges e).src) - vb a) t := by
      have h1 := hem.mul (hx (edges e).dst)
      have h2 := hep.mul (hx (edges e).src)
      convert (h1.sub h2).sub (hbt a) using 1
      simp only [vx, vl, vb]; ring
    have hdy : HasDerivAt (fun s => sl2Dy edges (y s) (lam s) e)
        (Real.exp (-(lam t a / 2)) * vy (edges e).dst -
         Real.exp (lam t a / 2) * vy (edges e).src -
         (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t (edges e).dst +
           Real.exp (lam t a / 2) * y t (edges e).src)) t := by
      have h1 := hem.mul (hy (edges e).dst)
      have h2 := hep.mul (hy (edges e).src)
      convert h1.sub h2 using 1
      simp only [vy, vl]; ring
    set dx0 := sl2Dx edges (x t) (lam t) (bt t) e
    set dy0 := sl2Dy edges (y t) (lam t) e
    set d20 := dx0 ^ 2 + dy0 ^ 2
    have hden_ne : σ ^ 2 + d20 ≠ 0 := by positivity
    have hd2 : HasDerivAt (fun s => sl2Dx edges (x s) (lam s) (bt s) e ^ 2 + sl2Dy edges (y s) (lam s) e ^ 2)
        (2 * (dx0 * (Real.exp (-(lam t a / 2)) * vx (edges e).dst -
               Real.exp (lam t a / 2) * vx (edges e).src -
               (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t (edges e).dst +
                 Real.exp (lam t a / 2) * x t (edges e).src) - vb a) +
              dy0 * (Real.exp (-(lam t a / 2)) * vy (edges e).dst -
               Real.exp (lam t a / 2) * vy (edges e).src -
               (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t (edges e).dst +
                 Real.exp (lam t a / 2) * y t (edges e).src)))) t := by
      convert (hdx.pow 2).add (hdy.pow 2) using 1; ring
    have hc : HasDerivAt (fun s => confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e)
        (confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          (dx0 * (Real.exp (-(lam t a / 2)) * vx (edges e).dst -
             Real.exp (lam t a / 2) * vx (edges e).src -
             (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t (edges e).dst +
               Real.exp (lam t a / 2) * x t (edges e).src) - vb a) +
           dy0 * (Real.exp (-(lam t a / 2)) * vy (edges e).dst -
             Real.exp (lam t a / 2) * vy (edges e).src -
             (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t (edges e).dst +
               Real.exp (lam t a / 2) * y t (edges e).src)))) t := by
      have hnum : HasDerivAt (fun s => σ ^ 2 - (sl2Dx edges (x s) (lam s) (bt s) e ^ 2 + sl2Dy edges (y s) (lam s) e ^ 2))
          (-(2 * (dx0 * (Real.exp (-(lam t a / 2)) * vx (edges e).dst -
                 Real.exp (lam t a / 2) * vx (edges e).src -
                 (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t (edges e).dst +
                   Real.exp (lam t a / 2) * x t (edges e).src) - vb a) +
                dy0 * (Real.exp (-(lam t a / 2)) * vy (edges e).dst -
                 Real.exp (lam t a / 2) * vy (edges e).src -
                 (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t (edges e).dst +
                   Real.exp (lam t a / 2) * y t (edges e).src))))) t := by
        simpa using hd2.const_sub (σ ^ 2)
      have hden : HasDerivAt (fun s => σ ^ 2 + (sl2Dx edges (x s) (lam s) (bt s) e ^ 2 + sl2Dy edges (y s) (lam s) e ^ 2))
          (2 * (dx0 * (Real.exp (-(lam t a / 2)) * vx (edges e).dst -
                 Real.exp (lam t a / 2) * vx (edges e).src -
                 (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * x t (edges e).dst +
                   Real.exp (lam t a / 2) * x t (edges e).src) - vb a) +
                dy0 * (Real.exp (-(lam t a / 2)) * vy (edges e).dst -
                 Real.exp (lam t a / 2) * vy (edges e).src -
                 (1 / 2 : ℝ) * vl a * (Real.exp (-(lam t a / 2)) * y t (edges e).dst +
                   Real.exp (lam t a / 2) * y t (edges e).src)))) t := by
        simpa using hd2.const_add (σ ^ 2)
      have hdiv := hnum.div hden hden_ne
      convert hdiv using 1
      unfold confAlignFac
      change (-(4 * σ ^ 2)) / (σ ^ 2 + d20) ^ 2 * _ = _
      field_simp [hden_ne]
      ring
    convert (hK e).mul hc using 1
    ring
  have hMaint : HasDerivAt (fun s => ∑ e : Fin E, clrCost r (K s e))
      (∑ e : Fin E, clrCostSlope r (K t e) *
        clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e)) t :=
    HasDerivAt.fun_sum fun e _ => by
      simpa [Function.comp_def] using (clrCost_hasDerivAt r (K t e) (hKpos e)).comp t (hK e)
  have hDip : HasDerivAt (fun s => (γ₁ / 2) * (∑ i : Fin N, x s i) ^ 2)
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) t := by
    have hs := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hx i
    have hsq : HasDerivAt (fun s => (∑ i : Fin N, x s i) ^ 2) (2 * (∑ j : Fin N, x t j) * (∑ i : Fin N, vx i)) t := by
      convert hs.pow 2 using 1; ring
    convert hsq.const_mul (γ₁ / 2) using 1
    rw [← Finset.mul_sum]; ring
  have hVar : HasDerivAt (fun s => (γ_v / 4) * ((∑ i : Fin N, x s i ^ 2) / (N : ℝ) - 1) ^ 2)
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) t := by
    have hsq_sum : HasDerivAt (fun s => ∑ i : Fin N, x s i ^ 2) (∑ i : Fin N, 2 * x t i * vx i) t :=
      HasDerivAt.fun_sum fun i _ => by convert (hx i).pow 2 using 1; ring
    have havg := (hsq_sum.div_const (N : ℝ)).sub_const 1
    convert (havg.pow 2).const_mul (γ_v / 4) using 1
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one]
    have hdiv : (∑ i : Fin N, 2 * x t i * vx i) / (N : ℝ) = ∑ i : Fin N, (2 * x t i * vx i) / (N : ℝ) :=
      Finset.sum_div _ _ _
    rw [hdiv, ← mul_assoc, ← mul_assoc, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by field_simp [hN_ne]; ring
  have hY : HasDerivAt (fun s => (γ_y / 2) * ∑ i : Fin N, y s i ^ 2)
      (∑ i : Fin N, (γ_y * y t i) * vy i) t := by
    have hsq : HasDerivAt (fun s => ∑ i : Fin N, y s i ^ 2) (∑ i : Fin N, 2 * y t i * vy i) t :=
      HasDerivAt.fun_sum fun i _ => by convert (hy i).pow 2 using 1; ring
    convert hsq.const_mul (γ_y / 2) using 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hInfo := confInfoncePotential_hasDerivAt τ β x y vx vy t hx hy
  have hEdgeDiff : HasDerivAt
      (fun s => ∑ e : Fin E, (K s e * confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e - clrCost r (K s e)))
      ((∑ e : Fin E,
        (clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
            confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e +
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
               vb (edges e).op) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * y t (edges e).src))))) -
       (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e))) t := by
    convert hAlign.sub hMaint using 1
    ext s; simp only [Pi.sub_apply, Finset.sum_sub_distrib]
  have hF := (((hEdgeDiff.sub hDip).sub hVar).sub hY).sub hInfo
  -- Group edge contributions by destination, source, and operator
  have hsum_ite_swap : ∀ {A : Type} [Fintype A] [DecidableEq A] (idx : Fin E → A)
      (f : Fin E → ℝ) (w : A → ℝ),
      ∑ e : Fin E, f e * w (idx e) = ∑ a : A, (∑ e : Fin E, if idx e = a then f e else 0) * w a := by
    intro A _ _ idx f w
    have h1 : ∀ e : Fin E, f e * w (idx e) = ∑ a : A, (if idx e = a then f e else 0) * w a := by
      intro e; simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    simp_rw [h1]; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => by rw [Finset.sum_mul]
  have hXdst := hsum_ite_swap (fun e => (edges e).dst)
    (fun e => K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
      sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2))) vx
  have hXsrc := hsum_ite_swap (fun e => (edges e).src)
    (fun e => K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
      sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2)) vx
  have hYdst := hsum_ite_swap (fun e => (edges e).dst)
    (fun e => K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
      sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2))) vy
  have hYsrc := hsum_ite_swap (fun e => (edges e).src)
    (fun e => K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
      sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2)) vy
  have hLam_s := hsum_ite_swap (fun e => (edges e).op)
    (fun e => -(1 / 2 : ℝ) * (K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
      (sl2Dx edges (x t) (lam t) (bt t) e *
        (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
       sl2Dy edges (y t) (lam t) e *
        (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src)))) vl
  have hBt_s := hsum_ite_swap (fun e => (edges e).op)
    (fun e => -(K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e * sl2Dx edges (x t) (lam t) (bt t) e)) vb
  have hLam_eq : ∑ a : Fin M_op,
      (∑ e : Fin E, if (edges e).op = a then
        -(1 / 2 : ℝ) * (K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          (sl2Dx edges (x t) (lam t) (bt t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
           sl2Dy edges (y t) (lam t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) else 0) * vl a =
      ∑ a : Fin M_op, η_l * (gl a) ^ 2 := by
    refine Finset.sum_congr rfl fun a _ => ?_
    have hcongr : (∑ e : Fin E, if (edges e).op = a then
        -(1 / 2 : ℝ) * (K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          (sl2Dx edges (x t) (lam t) (bt t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
           sl2Dy edges (y t) (lam t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) else 0) = gl a := by
      unfold gl confGradLam
      refine Finset.sum_congr rfl fun e _ => ?_
      split_ifs with h
      · rw [h]
      · rfl
    rw [hcongr]; simp only [vl]; ring
  have hBt_eq : ∑ a : Fin M_op,
      (∑ e : Fin E, if (edges e).op = a then
        -(K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e * sl2Dx edges (x t) (lam t) (bt t) e) else 0) * vb a =
      ∑ a : Fin M_op, η_b * (gb a) ^ 2 := by
    refine Finset.sum_congr rfl fun a _ => ?_
    change gb a * vb a = η_b * (gb a) ^ 2
    simp only [vb]; ring
  have hCLR_part :
      (∑ e : Fin E, clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
          confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) -
      (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e)) =
      ∑ e : Fin E, clrMobility η_K (K t e) *
          (clrCostSlope r (K t e) - confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) (hKpos e) hr.ne']
    ring
  have hX_tot :
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2)) else 0) * vx i) -
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2) else 0) * vx i) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) +
      (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
        (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) =
      ∑ i : Fin N, η_u * (gx i) ^ 2 := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [vx]
    unfold gx confGradX
    ring
  have hY_tot :
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).dst = i then
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2)) else 0) * vy i) -
      (∑ i : Fin N, (∑ e : Fin E, if (edges e).src = i then
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2) else 0) * vy i) -
      (∑ i : Fin N, (γ_y * y t i) * vy i) +
      (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
        (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i) =
      ∑ i : Fin N, η_u * (gy i) ^ 2 := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [vy]
    unfold gy confGradY
    ring
  have hsplit :
      ∑ e : Fin E,
        (clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
            confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e +
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
               vb (edges e).op) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * y t (edges e).src)))) =
      (∑ e : Fin E, clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
          confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) +
      (∑ e : Fin E, K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst) -
      (∑ e : Fin E, K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e * Real.exp (lam t (edges e).op / 2) * vx (edges e).src) +
      (∑ e : Fin E, K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst) -
      (∑ e : Fin E, K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dy edges (y t) (lam t) e * Real.exp (lam t (edges e).op / 2) * vy (edges e).src) +
      (∑ e : Fin E, -(1 / 2 : ℝ) * (K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          (sl2Dx edges (x t) (lam t) (bt t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst + Real.exp (lam t (edges e).op / 2) * x t (edges e).src) +
           sl2Dy edges (y t) (lam t) e *
            (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst + Real.exp (lam t (edges e).op / 2) * y t (edges e).src))) * vl (edges e).op) +
      (∑ e : Fin E, -(K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
          sl2Dx edges (x t) (lam t) (bt t) e) * vb (edges e).op) := by
    simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => by ring
  have htotal :
      (((∑ e : Fin E,
        (clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e) *
            confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e +
          K t e * confAlignFac edges σ (x t) (y t) (lam t) (bt t) e *
            (sl2Dx edges (x t) (lam t) (bt t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vx (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vx (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * x t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * x t (edges e).src) -
               vb (edges e).op) +
             sl2Dy edges (y t) (lam t) e *
              (Real.exp (-(lam t (edges e).op / 2)) * vy (edges e).dst -
               Real.exp (lam t (edges e).op / 2) * vy (edges e).src -
               (1 / 2 : ℝ) * vl (edges e).op *
                 (Real.exp (-(lam t (edges e).op / 2)) * y t (edges e).dst +
                  Real.exp (lam t (edges e).op / 2) * y t (edges e).src))))) -
       (∑ e : Fin E, clrCostSlope r (K t e) *
          clrDrift η_K r (confEdgeAlign edges σ (x t) (y t) (lam t) (bt t) e) (K t e))) -
      (∑ i : Fin N, (γ₁ * ∑ j : Fin N, x t j) * vx i) -
      (∑ i : Fin N, ((γ_v / (N : ℝ)) * ((∑ j : Fin N, x t j ^ 2) / (N : ℝ) - 1) * x t i) * vx i) -
      (∑ i : Fin N, (γ_y * y t i) * vy i) -
      (-(∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (x t i - x t j)) * vx i) -
       (∑ i : Fin N, (2 * (τ * β) * ∑ j : Fin N,
          (confInfonceWeight β (x t) (y t) i j + confInfonceWeight β (x t) (y t) j i) * (y t i - y t j)) * vy i))) =
      Fdot := by
    rw [hsplit, hXdst, hXsrc, hYdst, hYsrc, hLam_s, hBt_s, hLam_eq, hBt_eq]
    linarith [hX_tot, hY_tot, hCLR_part]
  rw [htotal] at hF
  refine ⟨hF, ?_⟩
  apply add_nonneg
  · apply add_nonneg
    · apply add_nonneg
      · apply add_nonneg
        · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηu (sq_nonneg _)
        · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηu (sq_nonneg _)
      · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηl (sq_nonneg _)
    · exact Finset.sum_nonneg fun _ _ => mul_nonneg hηb (sq_nonneg _)
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (clrMobility_nonneg η_K (K t e) hηK (hKpos e)) (sq_nonneg _)

/-- **INTERVAL `[0, T]` POSITIVITY INVARIANCE & MONOTONE ASCENT FOR 2D CONFORMAL `SL(2, ℝ)` + CLR.** -/
theorem conformal_sl2_living_clr_ascent_on_interval {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r σ η_u η_l η_b η_K γ₁ γ_v γ_y τ β T : ℝ)
    (hr : 0 < r) (hσ : 0 < σ) (hηu : 0 ≤ η_u) (hηl : 0 ≤ η_l) (hηb : 0 ≤ η_b) (hηK : 0 ≤ η_K)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ)
    (h0 : ∀ e, 0 < K 0 e)
    (hx : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => x s' i) (η_u * confGradX edges σ γ₁ γ_v τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hy : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => y s' i) (η_u * confGradY edges σ γ_y τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hlam : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => lam s' a) (η_l * confGradLam edges σ (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hbt : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => bt s' a) (η_b * confGradBt edges σ (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hK : ∀ s ∈ Set.Icc 0 T, ∀ e,
      HasDerivAt (fun s' => K s' e)
        (clrDrift η_K r (confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e) (K s e)) s) :
    (∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_K * (1 + 2 / r)) * t) ≤ K t e) ∧
    MonotoneOn (fun s => confFreeCapital edges r σ γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s))
      (Set.Icc 0 T) := by
  have hpos_full : ∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_K * (1 + 2 / r)) * t) ≤ K t e := fun t ht e =>
    clr_coupling_pos η_K r T hηK
      (fun s => confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e) (fun s => K s e)
      (fun s _ => abs_confEdgeAlign_le_one edges hσ (x s) (y s) (lam s) (bt s) e)
      (fun s hs => hK s hs e) (h0 e) t ht
  refine ⟨hpos_full, ?_⟩
  have hasc := fun t (ht : t ∈ Set.Icc 0 T) =>
    conformal_sl2_living_clr_ascent_pointwise edges r σ η_u η_l η_b η_K γ₁ γ_v γ_y τ β
      hr hσ hηu hηl hηb hηK x y lam bt K t
      (fun e => (hpos_full t ht e).1) (hx t ht) (hy t ht) (hlam t ht) (hbt t ht) (hK t ht)
  refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    (fun z hz => (hasc z hz).1.continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Icc]
    exact fun z hz => (hasc z (Set.Ioo_subset_Icc_self hz)).1.differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro z hz
    rw [(hasc z (Set.Ioo_subset_Icc_self hz)).1.deriv]
    exact (hasc z (Set.Ioo_subset_Icc_self hz)).2

/-- **INTERVAL `[0, T]` POSITIVITY & MONOTONE ASCENT FOR TIME-DEPENDENT SOFT-START MOBILITY.**
Directly certifies the exact bounded nonnegative soft-start schedule `0 ≤ η_K(t) ≤ η_max`
implemented in the R-X11 Python conformal `SL(2, ℝ)` simulator (including the initial `η_K = 0`
ordering phase and linear ramp), discharging positivity invariance and `MonotoneOn` on `[0, T]`. -/
theorem conformal_sl2_living_clr_ascent_on_interval_schedule {N M_op E : ℕ} [NeZero N]
    (edges : Fin E → RelEdge N M_op)
    (r σ η_u η_l η_b η_max γ₁ γ_v γ_y τ β T : ℝ)
    (hr : 0 < r) (hσ : 0 < σ) (hηu : 0 ≤ η_u) (hηl : 0 ≤ η_l) (hηb : 0 ≤ η_b)
    (η_K : ℝ → ℝ) (hη_bounds : ∀ s ∈ Set.Icc 0 T, 0 ≤ η_K s ∧ η_K s ≤ η_max)
    (x y : ℝ → Fin N → ℝ) (lam bt : ℝ → Fin M_op → ℝ) (K : ℝ → Fin E → ℝ)
    (h0 : ∀ e, 0 < K 0 e)
    (hx : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => x s' i) (η_u * confGradX edges σ γ₁ γ_v τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hy : ∀ s ∈ Set.Icc 0 T, ∀ i,
      HasDerivAt (fun s' => y s' i) (η_u * confGradY edges σ γ_y τ β (x s) (y s) (lam s) (bt s) (K s) i) s)
    (hlam : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => lam s' a) (η_l * confGradLam edges σ (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hbt : ∀ s ∈ Set.Icc 0 T, ∀ a,
      HasDerivAt (fun s' => bt s' a) (η_b * confGradBt edges σ (x s) (y s) (lam s) (bt s) (K s) a) s)
    (hK : ∀ s ∈ Set.Icc 0 T, ∀ e,
      HasDerivAt (fun s' => K s' e)
        (clrDrift (η_K s) r (confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e) (K s e)) s) :
    (∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e) ∧
    MonotoneOn (fun s => confFreeCapital edges r σ γ₁ γ_v γ_y τ β (x s) (y s) (lam s) (bt s) (K s))
      (Set.Icc 0 T) := by
  have h12r : 0 ≤ 1 + 2 / r := by positivity
  have hpos_full : ∀ t ∈ Set.Icc 0 T, ∀ e,
      0 < K t e ∧ K 0 e * Real.exp (-(η_max * (1 + 2 / r)) * t) ≤ K t e := by
    intro t ht e
    have hlin : ∀ s ∈ Set.Icc 0 T, 0 < K s e →
        -(η_max * (1 + 2 / r)) * K s e ≤
          clrDrift (η_K s) r (confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e) (K s e) := by
      intro s hs hks
      have hb := hη_bounds s hs
      have h1 := clrDrift_ge_neg_mul (η_K s) r (confEdgeAlign edges σ (x s) (y s) (lam s) (bt s) e) (K s e)
        hb.1 (abs_confEdgeAlign_le_one edges hσ (x s) (y s) (lam s) (bt s) e) hks
      have h2 : η_K s * (1 + 2 / r) ≤ η_max * (1 + 2 / r) :=
        mul_le_mul_of_nonneg_right hb.2 h12r
      nlinarith
    have hpos : ∀ s ∈ Set.Icc 0 T, 0 < K s e := fun s hs =>
      lt_of_lt_of_le (mul_pos (h0 e) (Real.exp_pos _))
        (pos_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
          (fun u hu => hK u hu e) hlin (h0 e) s hs)
    exact ⟨hpos t ht, lower_bound_of_linear_barrier (η_max * (1 + 2 / r)) T (fun u => K u e) _
      (fun u hu => hK u hu e) hpos hlin t ht⟩
  refine ⟨hpos_full, ?_⟩
  have hasc := fun t (ht : t ∈ Set.Icc 0 T) =>
    conformal_sl2_living_clr_ascent_pointwise edges r σ η_u η_l η_b (η_K t) γ₁ γ_v γ_y τ β
      hr hσ hηu hηl hηb (hη_bounds t ht).1 x y lam bt K t
      (fun e => (hpos_full t ht e).1) (hx t ht) (hy t ht) (hlam t ht) (hbt t ht) (hK t ht)
  refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    (fun z hz => (hasc z hz).1.continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Icc]
    exact fun z hz => (hasc z (Set.Ioo_subset_Icc_self hz)).1.differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro z hz
    rw [(hasc z (Set.Ioo_subset_Icc_self hz)).1.deriv]
    exact (hasc z (Set.Ioo_subset_Icc_self hz)).2

end

end Platonic.PrimeTower
