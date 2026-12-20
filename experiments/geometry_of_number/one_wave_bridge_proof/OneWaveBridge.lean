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
# R-X16 Formal Proof Packet — The One-Wave Bridge (Intrinsic Gauge-Wave Adelic Coupling)

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves the exact mathematical foundations of Experiment R-X16 (closing Gap 4 / R-G6):

1. **Continuous Gauge Parallel Transport & Exact Co-Moving Demodulation:**
   - `skew_exp_transpose_and_orthogonal`: For any skew-symmetric `Ω ∈ so(D)` (`Ωᵀ = -Ω`) and `t ∈ ℝ`,
     `exp(t • Ω)ᵀ = exp((-t) • Ω)`, `exp(t • Ω)ᵀ * exp(t • Ω) = 1`, and
     `exp((x_j - x_i) • Ω) = exp(x_j • Ω) * exp((-x_i) • Ω)`.
   - `one_wave_demodulation_identity`: Setting `U_i = exp((-x_i) • Ω) *ᵥ Q_i`, we have exact
     norm preservation `normSq (U i) = normSq (Q i)` and exact pairwise wave demodulation
     `⟨Q_j, exp((x_j - x_i) • Ω) Q_i⟩ = ⟨U_j, U_i⟩`.
   - `one_wave_alignment_bounds`: For unit compact arrows `Q_i ∈ S^{D-1}` and `Ωᵀ = -Ω`,
     `|c_wave(i, j)| ≤ 1`, with `c_wave(i, j) = 1 ↔ U_i = U_j`.

2. **Full Four-Symmetry Gauge Invariance (Zero Labels, Zero Scale, Zero Orientation):**
   - `one_wave_full_gauge_invariance`: Pairwise wave alignments and the total One-Wave Free
     Coherence Capital `oneWaveCapital` are identically invariant under open-line translation
     `x ↦ x + x₀`, open-line dilation `(x, Ω) ↦ (s • x, s⁻¹ • Ω)` (`s ≠ 0`), compact orthogonal
     gauge `(Q, Ω) ↦ (V Q, V Ω Vᵀ)` (`V ∈ O(D)`), and anonymous symbol permutation `i ↦ π i`.

3. **Exact Crystal Lock, Wave-Sieve Localization & Global Capital Optimality:**
   - `one_wave_exact_crystal_lock`: For any affine open line `x_i = x₀ + a * n_i` (`a ≠ 0`) and
     exponential compact crystal `Q_i = exp(n_i • A) q₀` (`Aᵀ = -A`, `‖q₀‖ = 1`), the exhibited
     frequency matrix `Ω* = a⁻¹ • A ∈ so(D)` locks all pairs to `c_wave(i, j) = 1`.
   - `one_wave_sieve_strict_peak_and_two_way_translation`: If distinct compact arrows are separated
     (`∀ i ≠ j, ⟨Q_i, Q_j⟩ < 1`), sweeping the locked carrier wave `ψ(x) = exp(x • Ω*) q̂₀`
     yields a unique strict maximum `+1` at `x_i` (`Q → x` Wave-Sieve localization) and matches
     `ψ(x_i)` uniquely to `Q_i` (`x → Q` zero-shot translation).
   - `one_wave_capital_global_upper_bound`: Exact resting-bond upper bound on `oneWaveCapital`,
     attained at `c_wave = 1` and `K_wave = K*(r)`.

4. **Living CLR Trivial-Wave Rejection, Principal-Ball Zero-Aliasing & Harmonic Integer Comb:**
   - `trivial_wave_clr_starvation`: Whenever distinct compact arrows satisfy `⟨Q_j, Q_i⟩ ≤ c_max < 4/r`
     (e.g. `Z_30` `0.492 < 0.80` or any Ramanujan crystal `≤ 1/2 < 0.80`), living Foundation CLR
     strictly starves every off-diagonal wave bond at the trivial flat wave `Ω = 0` (`clrDrift < 0`).
   - `wave_local_principal_ball_no_aliasing`: Inside the principal ball `0 < a * ω < π`, the
     nearest-neighbor wave objective `θ ↦ cos(a * (θ - ω))` has strictly positive derivative on
     `[0, ω)` (zero phase-wrapping local maxima between `0` and `ω`).
   - `wave_multiplier_harmonic_integer_comb`: Continuous dilation `exp(i m t (2π k / N))` and
     residue-permuted wave `exp(i t (2π r_mod / N))` satisfy exact ratio `exp(i 2π q t)` where
     `m k = q N + r_mod`, equaling `1` iff `q * t ∈ ℤ` (exact harmonic integer comb).

5. **Spring Re-Awakening Invariance & Conditional Autonomous Joint Free Capital Ascent:**
   - `reawaken_preserves_positivity`: `max(K, k_floor)` (`k_floor > 0`) preserves strict positivity
     `K > 0` unconditionally and never reduces any already-strong bond.
   - `one_wave_autonomous_joint_ascent`: For any smooth autonomous trajectory on `[t₀, T]`
     satisfying the assumed chain-rule derivative decomposition for `F_total = F_ar + F_fi + F_wave`
     with nonnegative geometric/carrier dissipation and Foundation CLR on all three independent
     positive spring families `(K_ar, K_fi, K_wave)`, `F_total` is nondecreasing
     (`MonotoneOn F_tot (Set.Icc t₀ T)`).
-/

namespace Platonic.OneWaveBridge

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Skew-Symmetric Matrix Exponential & Co-Moving Demodulation -/

/-- Real matrix exponential `NormedSpace.exp (t • Ω)` for `Ω ∈ Matrix (Fin D) (Fin D) ℝ`. -/
def waveProp {D : ℕ} (t : ℝ) (Ω : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  NormedSpace.exp (t • Ω)

/-- Demodulated co-moving arrow `U_i = exp((-x_i) • Ω) *ᵥ Q_i`. -/
def demodArrow {W D : ℕ} (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (i : Fin W) : Fin D → ℝ :=
  (waveProp (-x i) Ω).mulVec (Q i)

/-- Pairwise One-Wave carrier alignment `c_wave(i, j) = ⟨Q_j, exp((x_j - x_i) • Ω) Q_i⟩`. -/
def waveAlign {W D : ℕ} (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (i j : Fin W) : ℝ :=
  dot (Q j) ((waveProp (x j - x i) Ω).mulVec (Q i))

/-- Autonomous global One-Wave Free Coherence Capital (post-cooling `env ≡ 1`, off-diagonal pairs). -/
def oneWaveCapital {W D : ℕ} (w_scale r : ℝ) (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (K : Fin W → Fin W → ℝ) : ℝ :=
  (1 / 2 : ℝ) * w_scale *
    ∑ i : Fin W, ∑ j : Fin W,
      if i = j then 0 else (K i j * waveAlign x Q Ω i j - clrCost r (K i j))

private lemma exp_transpose_eq {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) :
    (NormedSpace.exp A)ᵀ = NormedSpace.exp (Aᵀ) := by
  exact (Matrix.exp_transpose A).symm

/-- For any skew-symmetric `Ω` (`Ωᵀ = -Ω`) and `t, s ∈ ℝ`:
(1) `exp(t • Ω)ᵀ = exp((-t) • Ω)`,
(2) `exp(t • Ω)ᵀ * exp(t • Ω) = 1`,
(3) `exp((s - t) • Ω) = exp(s • Ω) * exp((-t) • Ω)`. -/
theorem skew_exp_transpose_and_orthogonal {D : ℕ} (Ω : Matrix (Fin D) (Fin D) ℝ)
    (hΩ : Ωᵀ = -Ω) (t s : ℝ) :
    (waveProp t Ω)ᵀ = waveProp (-t) Ω ∧
    (waveProp t Ω)ᵀ * waveProp t Ω = 1 ∧
    waveProp t Ω * (waveProp t Ω)ᵀ = 1 ∧
    waveProp (s - t) Ω = waveProp s Ω * waveProp (-t) Ω := by
  have hT : (waveProp t Ω)ᵀ = waveProp (-t) Ω := by
    unfold waveProp
    rw [exp_transpose_eq, Matrix.transpose_smul, hΩ, smul_neg, neg_smul]
  have hcomm_neg : Commute ((-t) • Ω) (t • Ω) := by
    unfold Commute SemiconjBy
    simp [smul_smul]
  have hcomm_pos : Commute (t • Ω) ((-t) • Ω) := hcomm_neg.symm
  have hcomm_st : Commute (s • Ω) ((-t) • Ω) := by
    unfold Commute SemiconjBy
    simp [smul_smul, mul_comm]
  have hleft : (waveProp t Ω)ᵀ * waveProp t Ω = 1 := by
    rw [hT]; unfold waveProp
    rw [← Matrix.exp_add_of_commute _ _ hcomm_neg]
    have h0 : (-t) • Ω + t • Ω = 0 := by rw [← add_smul, neg_add_cancel, zero_smul]
    rw [h0, NormedSpace.exp_zero]
  have hright : waveProp t Ω * (waveProp t Ω)ᵀ = 1 := by
    rw [hT]; unfold waveProp
    rw [← Matrix.exp_add_of_commute _ _ hcomm_pos]
    have h0 : t • Ω + (-t) • Ω = 0 := by rw [← add_smul, add_neg_cancel, zero_smul]
    rw [h0, NormedSpace.exp_zero]
  have hadd : waveProp (s - t) Ω = waveProp s Ω * waveProp (-t) Ω := by
    unfold waveProp
    rw [← Matrix.exp_add_of_commute _ _ hcomm_st, ← add_smul, ← sub_eq_add_neg]
  exact ⟨hT, hleft, hright, hadd⟩

private lemma dot_mulVec_transpose {D : ℕ} (M : Matrix (Fin D) (Fin D) ℝ) (u v : Fin D → ℝ) :
    dot u (M.mulVec v) = dot (Mᵀ.mulVec u) v := by
  unfold dot Matrix.mulVec dotProduct
  simp only [Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  ring

private lemma dot_ortho_preserve {D : ℕ} (V : Matrix (Fin D) (Fin D) ℝ)
    (hV : Vᵀ * V = 1) (u v : Fin D → ℝ) :
    dot (V.mulVec u) (V.mulVec v) = dot u v := by
  rw [dot_mulVec_transpose, Matrix.mulVec_mulVec, hV, Matrix.one_mulVec]

/-- Exact Co-Moving Demodulation Identity:
For `Ωᵀ = -Ω` and `U_i = exp((-x_i) • Ω) Q_i`:
1. `normSq (U_i) = normSq (Q_i)` (exact unit-sphere preservation),
2. `waveAlign x Q Ω i j = dot (U_j) (U_i)` (pairwise parallel transport collapses to ordinary dot product!). -/
theorem one_wave_demodulation_identity {W D : ℕ} (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (hΩ : Ωᵀ = -Ω) :
    (∀ i, normSq (demodArrow x Q Ω i) = normSq (Q i)) ∧
    (∀ i j, waveAlign x Q Ω i j = dot (demodArrow x Q Ω j) (demodArrow x Q Ω i)) := by
  constructor
  · intro i
    unfold normSq demodArrow
    have hO := (skew_exp_transpose_and_orthogonal Ω hΩ (-x i) 0).2.1
    exact dot_ortho_preserve (waveProp (-x i) Ω) hO (Q i) (Q i)
  · intro i j
    unfold waveAlign demodArrow
    have hprop := skew_exp_transpose_and_orthogonal Ω hΩ (x i) (x j)
    have hT := (skew_exp_transpose_and_orthogonal Ω hΩ (x j) 0).1
    rw [hprop.2.2.2, ← Matrix.mulVec_mulVec, dot_mulVec_transpose, hT]

private lemma normSq_sub_eq {D : ℕ} (u v : Fin D → ℝ) :
    normSq (fun d => u d - v d) = normSq u + normSq v - 2 * dot u v := by
  unfold normSq dot
  have h : ∑ d : Fin D, (u d - v d) * (u d - v d) =
      ∑ d : Fin D, (u d * u d + v d * v d - 2 * (u d * v d)) := by
    refine Finset.sum_congr rfl fun d _ => ?_; ring
  rw [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma normSq_add_eq {D : ℕ} (u v : Fin D → ℝ) :
    normSq (fun d => u d + v d) = normSq u + normSq v + 2 * dot u v := by
  unfold normSq dot
  have h : ∑ d : Fin D, (u d + v d) * (u d + v d) =
      ∑ d : Fin D, (u d * u d + v d * v d + 2 * (u d * v d)) := by
    refine Finset.sum_congr rfl fun d _ => ?_; ring
  rw [h, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma normSq_nonneg {D : ℕ} (u : Fin D → ℝ) : 0 ≤ normSq u := by
  unfold normSq
  exact Finset.sum_nonneg fun d _ => mul_self_nonneg (u d)

private lemma normSq_eq_zero_iff {D : ℕ} (u : Fin D → ℝ) : normSq u = 0 ↔ u = 0 := by
  constructor
  · intro h
    funext d
    have hterm : u d * u d = 0 := by
      have hle := Finset.single_le_sum (f := fun k => u k * u k)
        (fun k _ => mul_self_nonneg (u k)) (Finset.mem_univ d)
      unfold normSq dot at h
      linarith [mul_self_nonneg (u d)]
    exact mul_self_eq_zero.mp hterm
  · intro h; subst h; simp [normSq, dot]

/-- Pairwise wave alignment satisfies `|c_wave(i, j)| ≤ 1`, with exact equality `1`
if and only if the demodulated arrows coincide (`U_j = U_i`). -/
theorem one_wave_alignment_bounds {W D : ℕ} (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (hΩ : Ωᵀ = -Ω)
    (hQ : ∀ i, normSq (Q i) = 1) (i j : Fin W) :
    |waveAlign x Q Ω i j| ≤ 1 ∧
    (waveAlign x Q Ω i j = 1 ↔ demodArrow x Q Ω j = demodArrow x Q Ω i) := by
  have hdem := one_wave_demodulation_identity x Q Ω hΩ
  set uj := demodArrow x Q Ω j
  set ui := demodArrow x Q Ω i
  have huj : normSq uj = 1 := by rw [hdem.1 j, hQ j]
  have hui : normSq ui = 1 := by rw [hdem.1 i, hQ i]
  rw [hdem.2 i j]
  constructor
  · rw [abs_le]
    have hsub := normSq_nonneg (fun d => uj d - ui d)
    have hadd := normSq_nonneg (fun d => uj d + ui d)
    rw [normSq_sub_eq, huj, hui] at hsub
    rw [normSq_add_eq, huj, hui] at hadd
    constructor <;> linarith
  · constructor
    · intro h1
      have h0 : normSq (fun d => uj d - ui d) = 0 := by
        rw [normSq_sub_eq, huj, hui, h1]; ring
      have hdiff := (normSq_eq_zero_iff _).mp h0
      funext d
      have := congrFun hdiff d
      simp only [Pi.zero_apply] at this
      linarith
    · intro heq
      change dot uj ui = 1
      rw [heq]
      exact hui

/-! ## Section 2: Full Four-Symmetry Gauge Invariance (Zero Labels, Scale, Shift, Rotation) -/

private lemma exp_ortho_conj {D : ℕ} (V Ω : Matrix (Fin D) (Fin D) ℝ)
    (hV1 : Vᵀ * V = 1) (hV2 : V * Vᵀ = 1) (t : ℝ) :
    waveProp t (V * Ω * Vᵀ) = V * waveProp t Ω * Vᵀ := by
  unfold waveProp
  let u : (Matrix (Fin D) (Fin D) ℝ)ˣ := ⟨V, Vᵀ, hV2, hV1⟩
  have hsmul : t • (V * Ω * Vᵀ) = (u : Matrix (Fin D) (Fin D) ℝ) * (t • Ω) * ((u⁻¹ : (Matrix (Fin D) (Fin D) ℝ)ˣ) : Matrix (Fin D) (Fin D) ℝ) := by
    change t • (V * Ω * Vᵀ) = V * (t • Ω) * Vᵀ
    simp
  rw [hsmul, Matrix.exp_units_conj]
  rfl

/-- Simultaneous exact invariance of `waveAlign` and `oneWaveCapital` under all four
unobservable symmetries:
1. Open-line translation `x ↦ x + x₀`
2. Open-line dilation `(x, Ω) ↦ (s • x, s⁻¹ • Ω)` (`s ≠ 0`)
3. Compact orthogonal rotation `(Q, Ω) ↦ (V Q, V Ω Vᵀ)` (`V ∈ O(D)`)
4. Anonymous symbol relabeling `i ↦ π i` (`π ∈ Equiv.Perm (Fin W)`). -/
theorem one_wave_full_gauge_invariance {W D : ℕ} (w_scale r : ℝ)
    (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (Ω : Matrix (Fin D) (Fin D) ℝ) (K : Fin W → Fin W → ℝ) :
    (∀ x₀ : ℝ, ∀ i j, waveAlign (fun k => x k + x₀) Q Ω i j = waveAlign x Q Ω i j) ∧
    (∀ s : ℝ, s ≠ 0 → ∀ i j, waveAlign (fun k => s * x k) Q (s⁻¹ • Ω) i j = waveAlign x Q Ω i j) ∧
    (∀ V : Matrix (Fin D) (Fin D) ℝ, Vᵀ * V = 1 → V * Vᵀ = 1 → ∀ i j,
      waveAlign x (fun k => V.mulVec (Q k)) (V * Ω * Vᵀ) i j = waveAlign x Q Ω i j) ∧
    (∀ π : Equiv.Perm (Fin W),
      oneWaveCapital w_scale r (x ∘ π) (Q ∘ π) Ω (fun i j => K (π i) (π j)) =
        oneWaveCapital w_scale r x Q Ω K) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x₀ i j
    unfold waveAlign
    have hsub : (x j + x₀) - (x i + x₀) = x j - x i := by ring
    rw [hsub]
  · intro s hs i j
    unfold waveAlign waveProp
    have hsm : (s * x j - s * x i) • (s⁻¹ • Ω) = (x j - x i) • Ω := by
      rw [smul_smul]
      congr 1
      field_simp [hs]
    rw [hsm]
  · intro V hV1 hV2 i j
    unfold waveAlign
    rw [exp_ortho_conj V Ω hV1 hV2 (x j - x i)]
    rw [Matrix.mulVec_mulVec]
    have hmul : V * waveProp (x j - x i) Ω * Vᵀ * V = V * waveProp (x j - x i) Ω := by
      rw [Matrix.mul_assoc, Matrix.mul_assoc, hV1, Matrix.mul_one]
    rw [hmul, ← Matrix.mulVec_mulVec, dot_ortho_preserve V hV1]
  · intro π
    unfold oneWaveCapital waveAlign
    congr 1
    refine Fintype.sum_equiv π _ _ fun i => ?_
    refine Fintype.sum_equiv π _ _ fun j => ?_
    simp [π.injective.eq_iff]

/-! ## Section 3: Exact Crystal Lock, Wave-Sieve Localization & Capital Upper Bound -/

/-- Exact Crystal Lock Theorem:
If the open line settles to `x_i = x₀ + a * n_i` (`a ≠ 0`) and the compact sphere settles to
`Q_i = exp(n_i • A) q₀` (`Aᵀ = -A`, `normSq q₀ = 1`), then the single carrier frequency matrix
`Ω* = a⁻¹ • A` is skew-symmetric, collapses all demodulated arrows onto one constant unit beam
`q̂₀ = exp((-x₀ / a) • A) q₀`, and achieves exact `c_wave(i, j) = 1` for EVERY pair `(i, j)`. -/
theorem one_wave_exact_crystal_lock {W D : ℕ}
    (n : Fin W → ℝ) (x₀ a : ℝ) (ha : a ≠ 0)
    (A : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ = -A)
    (q₀ : Fin D → ℝ) (hq₀ : normSq q₀ = 1) :
    let x : Fin W → ℝ := fun i => x₀ + a * n i
    let Q : Fin W → Fin D → ℝ := fun i => (waveProp (n i) A).mulVec q₀
    let Ω_star : Matrix (Fin D) (Fin D) ℝ := a⁻¹ • A
    let q_beam : Fin D → ℝ := (waveProp (-(x₀ / a)) A).mulVec q₀
    Ω_starᵀ = -Ω_star ∧
    normSq q_beam = 1 ∧
    (∀ i, demodArrow x Q Ω_star i = q_beam) ∧
    (∀ i j, waveAlign x Q Ω_star i j = 1) := by
  intro x Q Ω_star q_beam
  have hOmT : Ω_starᵀ = -Ω_star := by
    simp [Ω_star, Matrix.transpose_smul, hA]
  have hqbeam : normSq q_beam = 1 := by
    unfold q_beam normSq
    have hO := (skew_exp_transpose_and_orthogonal A hA (-(x₀ / a)) 0).2.1
    rw [dot_ortho_preserve (waveProp (-(x₀ / a)) A) hO q₀ q₀]
    exact hq₀
  have hdem : ∀ i, demodArrow x Q Ω_star i = q_beam := by
    intro i
    unfold demodArrow x Q Ω_star q_beam waveProp
    rw [Matrix.mulVec_mulVec]
    have hsm : (-(x₀ + a * n i)) • (a⁻¹ • A) = (-(x₀ / a) - n i) • A := by
      rw [smul_smul]; congr 1; field_simp [ha]; ring
    rw [hsm]
    have hcomm : Commute ((-(x₀ / a) - n i) • A) (n i • A) := by
      unfold Commute SemiconjBy
      simp [smul_smul, mul_comm]
    rw [← Matrix.exp_add_of_commute _ _ hcomm, ← add_smul]
    have hsub : -(x₀ / a) - n i + n i = -(x₀ / a) := by ring
    rw [hsub]
  have halign : ∀ i j, waveAlign x Q Ω_star i j = 1 := by
    intro i j
    rw [(one_wave_demodulation_identity x Q Ω_star hOmT).2 i j, hdem j, hdem i]
    exact hqbeam
  exact ⟨hOmT, hqbeam, hdem, halign⟩

/-- Wave-Sieve Strict Localization & Zero-Shot Two-Way Translation Theorem (`Q → x` and `x → Q`):
At the locked carrier wave `Ω* = a⁻¹ • A` with constant co-moving beam `q_beam`, defining the
continuous wave trajectory `ψ(t) = exp(t • Ω*) q_beam`:
1. `ψ(x_i) = Q_i` for every site `i`,
2. If distinct compact arrows are separated (`∀ i ≠ j, ⟨Q_i, Q_j⟩ < 1`), then:
   - (`Q → x` Wave-Sieve peak): `⟨Q_i, ψ(x_k)⟩` attains its unique strict maximum `+1` at `k = i`,
   - (`x → Q` translation): `⟨Q_k, ψ(x_i)⟩` attains its unique strict maximum `+1` at `k = i`. -/
theorem one_wave_sieve_strict_peak_and_two_way_translation {W D : ℕ}
    (n : Fin W → ℝ) (x₀ a : ℝ) (ha : a ≠ 0)
    (A : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ = -A)
    (q₀ : Fin D → ℝ) (hq₀ : normSq q₀ = 1)
    (hsep : ∀ i j : Fin W, i ≠ j →
      dot ((waveProp (n i) A).mulVec q₀) ((waveProp (n j) A).mulVec q₀) < 1) :
    let x : Fin W → ℝ := fun i => x₀ + a * n i
    let Q : Fin W → Fin D → ℝ := fun i => (waveProp (n i) A).mulVec q₀
    let Ω_star : Matrix (Fin D) (Fin D) ℝ := a⁻¹ • A
    let q_beam : Fin D → ℝ := (waveProp (-(x₀ / a)) A).mulVec q₀
    let ψ : ℝ → Fin D → ℝ := fun t => (waveProp t Ω_star).mulVec q_beam
    (∀ i, ψ (x i) = Q i) ∧
    (∀ i, dot (Q i) (ψ (x i)) = 1) ∧
    (∀ i k, k ≠ i → dot (Q i) (ψ (x k)) < 1) ∧
    (∀ i k, k ≠ i → dot (Q k) (ψ (x i)) < 1) := by
  intro x Q Ω_star q_beam ψ
  have hlock := one_wave_exact_crystal_lock n x₀ a ha A hA q₀ hq₀
  have hOmT : Ω_starᵀ = -Ω_star := hlock.1
  have hpsi : ∀ i, ψ (x i) = Q i := by
    intro i
    have hdemi : (waveProp (-x i) Ω_star).mulVec (Q i) = q_beam := hlock.2.2.1 i
    dsimp only [ψ]
    rw [← hdemi, Matrix.mulVec_mulVec]
    have hprod := (skew_exp_transpose_and_orthogonal Ω_star hOmT (x i) 0)
    have hinv : waveProp (x i) Ω_star * waveProp (-x i) Ω_star = 1 := by
      rw [← hprod.1]; exact hprod.2.2.1
    rw [hinv, Matrix.one_mulVec]
  have hQnorm : ∀ i, normSq (Q i) = 1 := by
    intro i
    unfold Q normSq
    have hO := (skew_exp_transpose_and_orthogonal A hA (n i) 0).2.1
    rw [dot_ortho_preserve (waveProp (n i) A) hO q₀ q₀]
    exact hq₀
  refine ⟨hpsi, ?_, ?_, ?_⟩
  · intro i; rw [hpsi i]; exact hQnorm i
  · intro i k hki; rw [hpsi k]; exact hsep i k hki.symm
  · intro i k hki; rw [hpsi i]; exact hsep k i hki

private lemma clr_term_le_resting {r k_star k c : ℝ} (hr : 0 < r)
    (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hk : 0 < k) (hc : c ≤ 1) :
    k * c - clrCost r k ≤ k_star - clrCost r k_star := by
  have h1 : k * c - clrCost r k ≤ k - clrCost r k := by
    have := mul_le_mul_of_nonneg_left hc hk.le; linarith
  have h2 : k - clrCost r k ≤ k_star - clrCost r k_star := by
    rcases lt_trichotomy k k_star with hlt | heq | hgt
    · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k k_star) := fun s hs =>
        ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le hk hs.1))).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo k k_star,
          HasDerivAt (fun z => z - clrCost r z) (1 - clrCostSlope r s) s := fun s hs =>
        (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk hs.1))
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
        (fun s => 1 - clrCostSlope r s) hlt hcont hdiff
      have hmono := clrCostSlope_strictMonoOn hr (lt_trans hk hξ.1) hk_star hξ.2
      have hdiv_pos : 0 < ((k_star - clrCost r k_star) - (k - clrCost r k)) / (k_star - k) := by
        rw [← hslope]; linarith
      linarith [(div_pos_iff_of_pos_right (sub_pos.mpr hlt)).mp hdiv_pos]
    · rw [heq]
    · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k_star k) := fun s hs =>
        ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le hk_star hs.1))).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo k_star k,
          HasDerivAt (fun z => z - clrCost r z) (1 - clrCostSlope r s) s := fun s hs =>
        (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk_star hs.1))
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
        (fun s => 1 - clrCostSlope r s) hgt hcont hdiff
      have hmono := clrCostSlope_strictMonoOn hr hk_star (lt_trans hk_star hξ.1) hξ.1
      have hdiv_neg : ((k - clrCost r k) - (k_star - clrCost r k_star)) / (k - k_star) < 0 := by
        rw [← hslope]; linarith
      linarith [((div_neg_iff.mp hdiv_neg).resolve_left (fun h => by linarith [h.2])).1]
  linarith

/-- Global Upper Bound on One-Wave Free Coherence Capital:
For `w_scale ≥ 0`, `r > 0`, resting bond `k_star > 0` (`clrCostSlope r k_star = 1`), any unit
arrows `Q`, skew-symmetric `Ω`, and positive wave springs `K > 0`, `oneWaveCapital` is bounded
above by the locked crystal ceiling, which is attained identically at `c_wave ≡ 1, K ≡ k_star`. -/
theorem one_wave_capital_global_upper_bound {W D : ℕ}
    (w_scale r k_star : ℝ) (hw : 0 ≤ w_scale) (hr : 0 < r)
    (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ) (Ω : Matrix (Fin D) (Fin D) ℝ)
    (K : Fin W → Fin W → ℝ)
    (hΩ : Ωᵀ = -Ω) (hQ : ∀ i, normSq (Q i) = 1) (hK : ∀ i j, i ≠ j → 0 < K i j) :
    oneWaveCapital w_scale r x Q Ω K ≤
      (1 / 2 : ℝ) * w_scale *
        ∑ i : Fin W, ∑ j : Fin W, (if i = j then 0 else (k_star - clrCost r k_star)) := by
  unfold oneWaveCapital
  have hpre : 0 ≤ (1 / 2 : ℝ) * w_scale := by positivity
  refine mul_le_mul_of_nonneg_left ?_ hpre
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  by_cases hij : i = j
  · simp [hij]
  · simp only [hij, ↓reduceIte]
    have hc : waveAlign x Q Ω i j ≤ 1 :=
      (abs_le.mp (one_wave_alignment_bounds x Q Ω hΩ hQ i j).1).2
    exact clr_term_le_resting hr hk_star hrest (hK i j hij) hc

/-! ## Section 4: Trivial-Wave CLR Starvation, Principal-Ball Zero-Aliasing & Integer Comb -/

/-- Trivial-Wave (`Ω = 0`) Living CLR Immune Rejection Theorem:
At the flat zero-frequency wave `Ω = 0`, `waveAlign x Q 0 i j = ⟨Q_j, Q_i⟩`.
Therefore whenever distinct compact arrows satisfy `⟨Q_j, Q_i⟩ ≤ c_max < 4 / r`
(for example `Z_30` at `c_max ≤ 0.492 < 0.80 = 4/5`, or any Ramanujan crystal `c_max ≤ 1/2 < 0.80`),
living Foundation CLR strictly starves EVERY off-diagonal wave spring (`clrDrift < 0`) for ALL `K > 0`! -/
theorem trivial_wave_clr_starvation {W D : ℕ} (η r c_max : ℝ)
    (hη : 0 < η) (hr : 0 < r) (hc_thr : c_max < 4 / r)
    (x : Fin W → ℝ) (Q : Fin W → Fin D → ℝ)
    (hsep : ∀ i j : Fin W, i ≠ j → dot (Q j) (Q i) ≤ c_max) :
    (∀ i j, waveAlign x Q (0 : Matrix (Fin D) (Fin D) ℝ) i j = dot (Q j) (Q i)) ∧
    (∀ i j : Fin W, i ≠ j → ∀ K : ℝ, 0 < K →
      clrDrift η r (waveAlign x Q (0 : Matrix (Fin D) (Fin D) ℝ) i j) K < 0) := by
  have h0 : ∀ i j, waveAlign x Q (0 : Matrix (Fin D) (Fin D) ℝ) i j = dot (Q j) (Q i) := by
    intro i j
    unfold waveAlign waveProp
    rw [smul_zero (x j - x i), NormedSpace.exp_zero, Matrix.one_mulVec]
  refine ⟨h0, ?_⟩
  intro i j hij K hK
  rw [h0 i j]
  have hR0_pos : 0 < Foundation.Bessel.R0 K := Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
  have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
  have hslope_gt : 4 / r < clrCostSlope r K := by
    unfold clrCostSlope
    rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
    nlinarith
  have hdrift := clrDrift_eq_mobility_form η r (dot (Q j) (Q i)) K hK hr.ne'
  rw [hdrift]
  have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
  have hpos : 0 < clrCostSlope r K - dot (Q j) (Q i) := by linarith [hsep i j hij]
  nlinarith

/-- Principal-Ball Zero-Aliasing Theorem (scalar frequency):
For any positive nearest-neighbor spacing `a > 0` and target watch-plane frequency `ω > 0`
strictly inside the principal ball `0 < a * ω < π` (e.g. all four `Z_30` watch planes in `SO(8)`
`12°, 84°, 132°, 156°` and all six `Z_42` primitive planes in `SO(12)`), the nearest-neighbor wave
alignment `θ ↦ cos(a * (θ - ω))` has strictly positive derivative for every `θ ∈ [0, ω)` (zero
phase-wrapping local maxima between `0` and `ω`). -/
theorem wave_local_principal_ball_no_aliasing {a ω : ℝ}
    (ha : 0 < a) (hball : a * ω < Real.pi) :
    ∀ θ : ℝ, 0 ≤ θ → θ < ω →
      HasDerivAt (fun z => Real.cos (a * (z - ω))) (a * Real.sin (a * (ω - θ))) θ ∧
      0 < a * Real.sin (a * (ω - θ)) := by
  intro θ hθ0 hθlt
  have hd : HasDerivAt (fun z => Real.cos (a * (z - ω))) (a * Real.sin (a * (ω - θ))) θ := by
    have h1 : HasDerivAt (fun z => a * (z - ω)) a θ := by
      have := ((hasDerivAt_id θ).sub_const ω).const_mul a
      simpa using this
    have h2 := h1.cos
    have hsin : -Real.sin (a * (θ - ω)) * a = a * Real.sin (a * (ω - θ)) := by
      have hneg : a * (θ - ω) = -(a * (ω - θ)) := by ring
      rw [hneg, Real.sin_neg]; ring
    simpa [hsin] using h2
  refine ⟨hd, ?_⟩
  have harg_pos : 0 < a * (ω - θ) := mul_pos ha (sub_pos.mpr hθlt)
  have harg_lt : a * (ω - θ) < Real.pi := by nlinarith
  exact mul_pos ha (Real.sin_pos_of_pos_of_lt_pi harg_pos harg_lt)

/-- Non-Commuting Harmonic Integer Comb Law (connecting the living lattice to Wave Sieve):
For any modulus `N ≠ 0`, watch harmonic `k ∈ ℤ`, and integer multiplier `m ∈ ℤ` with
`m * k = q * N + r_mod`, the dilated continuous wave `exp(i * m * t * (2π k / N))`
and the residue-permuted wave `exp(i * t * (2π r_mod / N))` differ by the pure harmonic
comb factor `exp(i * 2π * q * t)` — which equals `1` if and only if `q * t ∈ ℤ`! -/
theorem wave_multiplier_harmonic_integer_comb (N : ℕ) (hN : N ≠ 0) (k m q r_mod : ℤ)
    (hdiv : m * k = q * (N : ℤ) + r_mod) (t : ℝ) :
    Complex.exp (Complex.I * ((m : ℝ) * t * (2 * Real.pi * (k : ℝ) / (N : ℝ)))) =
      Complex.exp (Complex.I * (2 * Real.pi * (q : ℝ) * t)) *
      Complex.exp (Complex.I * (t * (2 * Real.pi * (r_mod : ℝ) / (N : ℝ)))) ∧
    (Complex.exp (Complex.I * (2 * Real.pi * (q : ℝ) * t)) = 1 ↔ ∃ n : ℤ, (q : ℝ) * t = n) := by
  have hN_r : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  have hdiv_r : (m : ℝ) * (k : ℝ) = (q : ℝ) * (N : ℝ) + (r_mod : ℝ) := by exact_mod_cast hdiv
  constructor
  · rw [← Complex.exp_add]
    congr 1
    have hreal :
        (m : ℝ) * t * (2 * Real.pi * (k : ℝ) / (N : ℝ)) =
        2 * Real.pi * (q : ℝ) * t + t * (2 * Real.pi * (r_mod : ℝ) / (N : ℝ)) := by
      have h1 : (m : ℝ) * t * (2 * Real.pi * (k : ℝ) / (N : ℝ)) =
          ((m : ℝ) * (k : ℝ)) * (2 * Real.pi * t / (N : ℝ)) := by ring
      rw [h1, hdiv_r]
      field_simp [hN_r]
    have hcast : ((m : ℝ) * t * (2 * Real.pi * (k : ℝ) / (N : ℝ)) : ℂ) =
        ((2 * Real.pi * (q : ℝ) * t : ℝ) : ℂ) + ((t * (2 * Real.pi * (r_mod : ℝ) / (N : ℝ)) : ℝ) : ℂ) := by
      exact_mod_cast hreal
    push_cast at hcast ⊢
    linear_combination Complex.I * hcast
  · rw [Complex.exp_eq_one_iff]
    constructor
    · rintro ⟨n, hn⟩
      refine ⟨n, ?_⟩
      have h2piI : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
        refine mul_ne_zero (mul_ne_zero two_ne_zero ?_) Complex.I_ne_zero
        exact_mod_cast Real.pi_ne_zero
      have heq : ((q : ℝ) * t : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) =
          (n : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
        push_cast; linear_combination hn
      have hcancel := mul_right_cancel₀ h2piI heq
      exact_mod_cast hcancel
    · rintro ⟨n, hn⟩
      refine ⟨n, ?_⟩
      have hcast : ((q : ℝ) * t : ℂ) = (n : ℂ) := by exact_mod_cast hn
      push_cast at hcast ⊢
      linear_combination (2 * (Real.pi : ℂ) * Complex.I) * hcast

/-! ## Section 5: Spring Re-Awakening Invariance & Autonomous Joint Free Capital Ascent -/

/-- Exact Spring Re-Awakening Positivity Invariance:
Clamping any bond vector from below via `K ↦ max K k_floor` with `k_floor > 0` guarantees
strict positivity `0 < max K k_floor`, leaves already-strong springs (`K ≥ k_floor`) untouched,
and never decreases any bond. -/
theorem reawaken_preserves_positivity {ι : Type*} (K : ι → ℝ) (k_floor : ℝ) (hf : 0 < k_floor) :
    (∀ e, 0 < max (K e) k_floor) ∧
    (∀ e, K e ≤ max (K e) k_floor) ∧
    (∀ e, k_floor ≤ K e → max (K e) k_floor = K e) := by
  exact ⟨fun e => lt_of_lt_of_le hf (le_max_right _ _),
         fun e => le_max_left _ _,
         fun e h => max_eq_left h⟩

/-- Pointwise CLR Spring Dissipation Lemma:
For any single bond `K(t) > 0` obeying Foundation CLR `K'(t) = clrDrift η r c(t) K(t)` (`η ≥ 0, r > 0`),
the bond-update contribution `(c(t) - clrCostSlope r (K t)) * K'(t)` to `dF/dt` is strictly
nonnegative: `clrMobility η (K t) * (c(t) - clrCostSlope r (K t))^2 ≥ 0`. -/
theorem clr_bond_dissipation_nonneg (η r c K : ℝ) (hη : 0 ≤ η) (hr : 0 < r) (hK : 0 < K) :
    (c - clrCostSlope r K) * clrDrift η r c K =
      clrMobility η K * (c - clrCostSlope r K) ^ 2 ∧
    0 ≤ (c - clrCostSlope r K) * clrDrift η r c K := by
  rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
  have h1 : (c - clrCostSlope r K) * (-clrMobility η K * (clrCostSlope r K - c)) =
      clrMobility η K * (c - clrCostSlope r K) ^ 2 := by ring
  refine ⟨h1, ?_⟩
  rw [h1]
  exact mul_nonneg (clrMobility_nonneg η K hη hK) (sq_nonneg _)

/-- Conditional Autonomous Joint Free Coherence Capital Ascent Theorem:
On any interval `[t₀, T]` where `F_tot` satisfies the assumed chain-rule derivative decomposition
`F_tot'(t) = D_geom(t) + D_Om(t) + ∑_e (c_ar - Φ'_r) K_ar' + ∑_e (c_fi - Φ'_r) K_fi' + (w_scale/2) ∑_{i≠j} (c_wave - Φ'_r) K_wave'`
with nonnegative geometric & carrier dissipation (`D_geom ≥ 0`, `D_Om ≥ 0`) and Foundation CLR
on all three positive spring families (`K_ar, K_fi, K_wave > 0`), `F_tot` is nondecreasing
(`MonotoneOn F_tot (Set.Icc t₀ T)`). Numerical verification of this derivative balance on the
implemented RK2 trajectories is audited separately in Gate 1. -/
theorem one_wave_autonomous_joint_ascent {E_ar E_fi W : ℕ}
    (r η_ar η_fi η_w w_scale t₀ T : ℝ)
    (hr : 0 < r) (hη_ar : 0 ≤ η_ar) (hη_fi : 0 ≤ η_fi) (hη_w : 0 ≤ η_w) (hw : 0 ≤ w_scale)
    (F_tot D_geom D_Om : ℝ → ℝ)
    (c_ar K_ar : ℝ → Fin E_ar → ℝ)
    (c_fi K_fi : ℝ → Fin E_fi → ℝ)
    (c_w K_w : ℝ → Fin W → Fin W → ℝ)
    (hD_geom : ∀ t ∈ Set.Icc t₀ T, 0 ≤ D_geom t)
    (hD_Om : ∀ t ∈ Set.Icc t₀ T, 0 ≤ D_Om t)
    (hK_ar_pos : ∀ t ∈ Set.Icc t₀ T, ∀ e, 0 < K_ar t e)
    (hK_fi_pos : ∀ t ∈ Set.Icc t₀ T, ∀ e, 0 < K_fi t e)
    (hK_w_pos : ∀ t ∈ Set.Icc t₀ T, ∀ i j, i ≠ j → 0 < K_w t i j)
    (hF_deriv : ∀ t ∈ Set.Icc t₀ T, HasDerivAt F_tot
      (D_geom t + D_Om t
        + ∑ e : Fin E_ar, (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e)
        + ∑ e : Fin E_fi, (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e)
        + (1 / 2 : ℝ) * w_scale *
            ∑ i : Fin W, ∑ j : Fin W,
              if i = j then 0
              else (c_w t i j - clrCostSlope r (K_w t i j)) * clrDrift η_w r (c_w t i j) (K_w t i j)) t) :
    MonotoneOn F_tot (Set.Icc t₀ T) := by
  have hcont : ContinuousOn F_tot (Set.Icc t₀ T) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc t₀ T), 0 ≤ deriv F_tot t := by
    intro t ht
    have hmem : t ∈ Set.Icc t₀ T := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 : 0 ≤ D_geom t := hD_geom t hmem
    have h2 : 0 ≤ D_Om t := hD_Om t hmem
    have h3 : 0 ≤ ∑ e : Fin E_ar,
        (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e) :=
      Finset.sum_nonneg fun e _ =>
        (clr_bond_dissipation_nonneg η_ar r (c_ar t e) (K_ar t e) hη_ar hr (hK_ar_pos t hmem e)).2
    have h4 : 0 ≤ ∑ e : Fin E_fi,
        (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e) :=
      Finset.sum_nonneg fun e _ =>
        (clr_bond_dissipation_nonneg η_fi r (c_fi t e) (K_fi t e) hη_fi hr (hK_fi_pos t hmem e)).2
    have h5 : 0 ≤ (1 / 2 : ℝ) * w_scale *
        ∑ i : Fin W, ∑ j : Fin W,
          if i = j then 0
          else (c_w t i j - clrCostSlope r (K_w t i j)) * clrDrift η_w r (c_w t i j) (K_w t i j) := by
      refine mul_nonneg (by positivity) ?_
      refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
      by_cases hij : i = j
      · simp [hij]
      · simp only [hij, ↓reduceIte]
        exact (clr_bond_dissipation_nonneg η_w r (c_w t i j) (K_w t i j) hη_w hr (hK_w_pos t hmem i j hij)).2
    linarith
  exact monotoneOn_of_deriv_nonneg (convex_Icc t₀ T) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

end
end Platonic.OneWaveBridge
