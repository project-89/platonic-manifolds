import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.BesselFamily
import Foundation.Rung0_Substrate.EntropySpectrum
import Foundation.Rung0_Substrate.SettledLattice

/-!
R-X8 · "The Bird Returning to a River After a Flood"
Formal mathematical foundations for the genuinely coupled living lattice:
  1. Exact joint free coherence capital ascent for spherical CliffordMotherPrimitive
     + Dipole Centering + Nematic Lohe Isotropy + Shifted-Nucleation CliffordCLR.
  2. Kernel-certified positivity of the S³ quaternion response R_{S³}(k) = I₂(2k)/I₁(2k),
     coherence-gated bond nucleation, and anti-aligned flood rejection at K = 0.
  3. Developmental phase boundary (A > 2 k_obs) separating immature plasticity
     (ring nucleation) from mature flood immunity (antipodal stability).
  4. Living Kuramoto posture oscillator ascent, external-work balance, and neutrality.

HONEST SCOPE: All theorems prove continuous-time / algebraic identities under their
stated differentiability, unit-sphere, and positivity premises. In particular:
  - `flood_rejection_at_zero` is an instantaneous, conditional criterion for current
    alignment `c ≤ 0` at `K = 0` (the runtime projection to `K ≥ 0` sets effective
    mobility to zero on the blocked boundary branch; it does not prevent an external
    sensory pull from rotating weakly anchored spins to `c > 0` prior to plasticity).
  - `mature_flood_stability_iff` (`A > 2 k_obs`) is proved for the reduced symmetrically
    anchored pair model, not as a global stability theorem for the full N-site lattice.
Numerical RK4 errors, encounter-level alignment diagnostics, finite-sample Markov walk
outcomes, and baseline comparisons are tested empirically in
`experiments/geometry_of_number/river_flood/`.
-/

namespace Platonic.RiverAscent

noncomputable section

open Finset BigOperators

/-! ### 1. Spherical inner products, tangent projection, and Nematic-Lohe free capital -/

variable {n D m : ℕ}

/-- Euclidean dot product on `ℝ^D`. -/
def dot (x y : Fin D → ℝ) : ℝ := ∑ a, x a * y a

/-- Squared Euclidean norm on `ℝ^D`. -/
def normSq (x : Fin D → ℝ) : ℝ := dot x x

/-- Spherical tangent projection of ambient vector `g` at `q`: `g - ⟨g, q⟩ q`. -/
def tangProj (q g : Fin D → ℝ) : Fin D → ℝ := fun a => g a - dot g q * q a

theorem dot_comm (x y : Fin D → ℝ) : dot x y = dot y x := by
  unfold dot
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem dot_add_left (x y z : Fin D → ℝ) : dot (fun a => x a + y a) z = dot x z + dot y z := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => add_mul _ _ _

theorem dot_sub_left (x y z : Fin D → ℝ) : dot (fun a => x a - y a) z = dot x z - dot y z := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => sub_mul _ _ _

theorem dot_smul_left (c : ℝ) (x y : Fin D → ℝ) : dot (fun a => c * x a) y = c * dot x y := by
  unfold dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem normSq_nonneg (x : Fin D → ℝ) : 0 ≤ normSq x := by
  unfold normSq dot
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- On the unit sphere (`‖q‖² = 1`), the tangent projection is orthogonal to `q`. -/
theorem dot_tangProj_self (q g : Fin D → ℝ) (hq : normSq q = 1) :
    dot (tangProj q g) q = 0 := by
  unfold tangProj
  rw [dot_sub_left, dot_smul_left]
  change dot g q - dot g q * normSq q = 0
  rw [hq]
  ring

/-- On the unit sphere (`‖q‖² = 1`), pairing the ambient gradient `g` with the spherical
tangent gradient `tangProj q g` equals `‖tangProj q g‖² ≥ 0`. -/
theorem dot_eq_normSq_tangProj (q g : Fin D → ℝ) (hq : normSq q = 1) :
    dot g (tangProj q g) = normSq (tangProj q g) := by
  have h1 : dot g (tangProj q g) = dot g g - dot g q ^ 2 := by
    unfold tangProj dot
    have hsplit : ∑ a : Fin D, g a * (g a - (∑ b, g b * q b) * q a) =
        ∑ a : Fin D, (g a * g a - (∑ b, g b * q b) * (g a * q a)) :=
      Finset.sum_congr rfl fun _ _ => by ring
    rw [hsplit, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  have h2 : normSq (tangProj q g) = dot g (tangProj q g) - dot g q * dot (tangProj q g) q := by
    unfold normSq
    calc dot (tangProj q g) (tangProj q g)
        = dot g (tangProj q g) - dot g q * dot q (tangProj q g) := by
          unfold tangProj
          rw [dot_sub_left, dot_smul_left]
      _ = dot g (tangProj q g) - dot g q * dot (tangProj q g) q := by
          rw [dot_comm q (tangProj q g)]
  rw [h2, dot_tangProj_self q g hq]
  ring

/-- Derivative of `dot (x s) (y s)` along two differentiable curves. -/
theorem hasDerivAt_dot {x y : ℝ → Fin D → ℝ} {dx dy : Fin D → ℝ} {t : ℝ}
    (hx : ∀ a, HasDerivAt (fun s => x s a) (dx a) t)
    (hy : ∀ a, HasDerivAt (fun s => y s a) (dy a) t) :
    HasDerivAt (fun s => dot (x s) (y s)) (dot dx (y t) + dot (x t) dy) t := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  exact HasDerivAt.fun_sum fun a _ => (hx a).mul (hy a)

/-- Undirected bond graph with `m` bonds on `n` sites. -/
structure BondGraph (n m : ℕ) where
  src : Fin m → Fin n
  dst : Fin m → Fin n

/-- Total dipole sum `Σ_i q_i`. -/
def sumVec (q : Fin n → Fin D → ℝ) : Fin D → ℝ := fun a => ∑ i, q i a

/-- Free coherence capital of the spherical Nematic-Lohe + CLR living lattice:
`F(q, k) = Σ_e (k_e + k_obs_e) ⟨q_{u_e}, q_{v_e}⟩ - (γ₁/2) ‖Σ_i q_i‖² - (γ₂/4) Σ_{i,j} ⟨q_i, q_j⟩² - Σ_e U_e(k_e)`. -/
def freeCapital (g : BondGraph n m) (k_obs : Fin m → ℝ) (γ₁ γ₂ : ℝ) (U : Fin m → ℝ → ℝ)
    (q : Fin n → Fin D → ℝ) (k : Fin m → ℝ) : ℝ :=
  (∑ e, (k e + k_obs e) * dot (q (g.src e)) (q (g.dst e)))
    - (γ₁ / 2) * normSq (sumVec q)
    - (γ₂ / 4) * ∑ i, ∑ j, dot (q i) (q j) ^ 2
    - ∑ e, U e (k e)

/-- Exact ambient gradient `∇_{q_i} F(q, k)` for site `i`. -/
def ambientGrad (g : BondGraph n m) (k_obs : Fin m → ℝ) (γ₁ γ₂ : ℝ)
    (q : Fin n → Fin D → ℝ) (k : Fin m → ℝ) (i : Fin n) : Fin D → ℝ :=
  fun a =>
    (∑ e, (k e + k_obs e) * ((if i = g.src e then q (g.dst e) a else 0)
                            + (if i = g.dst e then q (g.src e) a else 0)))
    - γ₁ * sumVec q a
    - γ₂ * ∑ j, dot (q i) (q j) * q j a

/-- Index-swap lemma for bond alignment velocities. -/
theorem sum_bond_vel (g : BondGraph n m) (k_eff : Fin m → ℝ)
    (q dq : Fin n → Fin D → ℝ) :
    ∑ e, k_eff e * (dot (dq (g.src e)) (q (g.dst e)) + dot (q (g.src e)) (dq (g.dst e))) =
      ∑ i, dot (fun a => ∑ e, k_eff e *
        ((if i = g.src e then q (g.dst e) a else 0) + (if i = g.dst e then q (g.src e) a else 0))) (dq i) := by
  have hterm : ∀ e : Fin m,
      k_eff e * (dot (dq (g.src e)) (q (g.dst e)) + dot (q (g.src e)) (dq (g.dst e))) =
      ∑ i : Fin n, ∑ a : Fin D, k_eff e *
        ((if i = g.src e then q (g.dst e) a else 0) + (if i = g.dst e then q (g.src e) a else 0)) * dq i a := by
    intro e
    rw [Finset.sum_comm]
    have hinner : ∀ a : Fin D,
        ∑ i : Fin n, k_eff e *
          ((if i = g.src e then q (g.dst e) a else 0) + (if i = g.dst e then q (g.src e) a else 0)) * dq i a
        = k_eff e * (dq (g.src e) a * q (g.dst e) a + q (g.src e) a * dq (g.dst e) a) := by
      intro a
      have hsplit : ∀ i : Fin n,
          k_eff e * ((if i = g.src e then q (g.dst e) a else 0) + (if i = g.dst e then q (g.src e) a else 0)) * dq i a
          = (if i = g.src e then k_eff e * (dq i a * q (g.dst e) a) else 0)
          + (if i = g.dst e then k_eff e * (q (g.src e) a * dq i a) else 0) := by
        intro i; split_ifs <;> ring
      simp_rw [hsplit, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      ring
    simp_rw [hinner]
    unfold dot
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
  simp_rw [hterm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold dot
  simp_rw [Finset.sum_mul]
  exact Finset.sum_comm

/-- Index-swap lemma for the dipole centering derivative. -/
theorem sum_dipole_vel (q dq : Fin n → Fin D → ℝ) :
    dot (sumVec q) (sumVec dq) = ∑ i, dot (sumVec q) (dq i) := by
  unfold dot sumVec
  simp_rw [Finset.mul_sum]
  exact Finset.sum_comm

/-- Index-swap lemma for the nematic quartic derivative (`1/4 * 4 = 1`). -/
theorem sum_nematic_vel (q dq : Fin n → Fin D → ℝ) :
    (1 / 4 : ℝ) * ∑ i, ∑ j, (2 * dot (q i) (q j) * (dot (dq i) (q j) + dot (q i) (dq j))) =
      ∑ i, dot (fun a => ∑ j, dot (q i) (q j) * q j a) (dq i) := by
  have hsym : ∑ i : Fin n, ∑ j : Fin n, dot (q i) (q j) * dot (q i) (dq j) =
      ∑ i : Fin n, ∑ j : Fin n, dot (q i) (q j) * dot (dq i) (q j) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [dot_comm (q j) (q i), dot_comm (q j) (dq i)]
  have h1 : ∑ i : Fin n, ∑ j : Fin n, (2 * dot (q i) (q j) * (dot (dq i) (q j) + dot (q i) (dq j))) =
      4 * ∑ i : Fin n, ∑ j : Fin n, dot (q i) (q j) * dot (dq i) (q j) := by
    have hsplit : ∀ i j : Fin n,
        2 * dot (q i) (q j) * (dot (dq i) (q j) + dot (q i) (dq j)) =
        2 * (dot (q i) (q j) * dot (dq i) (q j)) + 2 * (dot (q i) (q j) * dot (q i) (dq j)) := by
      intro i j; ring
    simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hsym]
    ring
  rw [h1]
  have hcancel : (1 / 4 : ℝ) * (4 * ∑ i : Fin n, ∑ j : Fin n, dot (q i) (q j) * dot (dq i) (q j)) =
      ∑ i : Fin n, ∑ j : Fin n, dot (q i) (q j) * dot (dq i) (q j) := by ring
  rw [hcancel]
  refine Finset.sum_congr rfl fun i _ => ?_
  calc ∑ j : Fin n, dot (q i) (q j) * dot (dq i) (q j)
      = ∑ j : Fin n, ∑ a : Fin D, dot (q i) (q j) * (dq i a * q j a) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        unfold dot; rw [Finset.mul_sum]
    _ = ∑ a : Fin D, ∑ j : Fin n, dot (q i) (q j) * q j a * dq i a := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun j _ => by ring
    _ = dot (fun a => ∑ j : Fin n, dot (q i) (q j) * q j a) (dq i) := by
        unfold dot
        exact Finset.sum_congr rfl fun a _ => (Finset.sum_mul _ _ _).symm

/-- **HEADLINE THEOREM 1 — JOINT NEMATIC-LOHE + CLR COHERENCE ASCENT.**
Along any differentiable unit-sphere trajectory (`‖q_i(t)‖² = 1`) governed by spherical
projected ascent `q̇_i = proj_{T_{q_i}}(∇_{q_i} F)` and mobility-weighted bond ascent
`k̇_e = m_e (⟨q_{u_e}, q_{v_e}⟩ - u_e(k_e))` with `U'_e = u_e` and `m_e ≥ 0`,
the free coherence capital `F(q, k)` satisfies the exact balance
`dF/dt = Σ_i ‖q̇_i‖² + Σ_e m_e (⟨q_{u_e}, q_{v_e}⟩ - u_e(k_e))² ≥ 0`. -/
theorem joint_nematic_clr_ascent (g : BondGraph n m) (k_obs : Fin m → ℝ) (γ₁ γ₂ : ℝ)
    (U u mob : Fin m → ℝ → ℝ)
    (q : ℝ → Fin n → Fin D → ℝ) (k : ℝ → Fin m → ℝ) (t : ℝ)
    (hunit : ∀ i, normSq (q t i) = 1)
    (hq : ∀ i a, HasDerivAt (fun s => q s i a)
      (tangProj (q t i) (ambientGrad g k_obs γ₁ γ₂ (q t) (k t) i) a) t)
    (hk : ∀ e, HasDerivAt (fun s => k s e)
      (mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e))) t)
    (hU : ∀ e, HasDerivAt (U e) (u e (k t e)) (k t e))
    (hmob : ∀ e, 0 ≤ mob e (k t e)) :
    HasDerivAt (fun s => freeCapital g k_obs γ₁ γ₂ U (q s) (k s))
      ((∑ i, normSq (tangProj (q t i) (ambientGrad g k_obs γ₁ γ₂ (q t) (k t) i))) +
       (∑ e, mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e)) ^ 2)) t ∧
    0 ≤ deriv (fun s => freeCapital g k_obs γ₁ γ₂ U (q s) (k s)) t := by
  set dq : Fin n → Fin D → ℝ := fun i => tangProj (q t i) (ambientGrad g k_obs γ₁ γ₂ (q t) (k t) i)
  set dk : Fin m → ℝ := fun e => mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e))
  -- Term 1: bond alignment sum
  have h1 : HasDerivAt (fun s => ∑ e, (k s e + k_obs e) * dot (q s (g.src e)) (q s (g.dst e)))
      (∑ e, (dk e * dot (q t (g.src e)) (q t (g.dst e)) +
        (k t e + k_obs e) * (dot (dq (g.src e)) (q t (g.dst e)) + dot (q t (g.src e)) (dq (g.dst e))))) t := by
    refine HasDerivAt.fun_sum fun e _ => ?_
    have hk' : HasDerivAt (fun s => k s e + k_obs e) (dk e) t := by
      simpa using (hk e).add_const (k_obs e)
    have hd : HasDerivAt (fun s => dot (q s (g.src e)) (q s (g.dst e)))
        (dot (dq (g.src e)) (q t (g.dst e)) + dot (q t (g.src e)) (dq (g.dst e))) t :=
      hasDerivAt_dot (hq (g.src e)) (hq (g.dst e))
    exact hk'.mul hd
  -- Term 2: dipole centering -(γ₁/2) ‖Σ_i q_i‖²
  have hsum : ∀ a, HasDerivAt (fun s => sumVec (q s) a) (sumVec dq a) t := fun a =>
    HasDerivAt.fun_sum fun i _ => hq i a
  have h2 : HasDerivAt (fun s => (γ₁ / 2) * normSq (sumVec (q s)))
      (γ₁ * dot (sumVec (q t)) (sumVec dq)) t := by
    have hn : HasDerivAt (fun s => normSq (sumVec (q s)))
        (dot (sumVec dq) (sumVec (q t)) + dot (sumVec (q t)) (sumVec dq)) t :=
      hasDerivAt_dot hsum hsum
    refine (hn.const_mul (γ₁ / 2)).congr_deriv ?_
    rw [dot_comm (sumVec dq) (sumVec (q t))]
    ring
  -- Term 3: nematic quartic -(γ₂/4) Σ_{i,j} ⟨q_i, q_j⟩²
  have h3 : HasDerivAt (fun s => (γ₂ / 4) * ∑ i, ∑ j, dot (q s i) (q s j) ^ 2)
      ((γ₂ / 4) * ∑ i, ∑ j, (2 * dot (q t i) (q t j) * (dot (dq i) (q t j) + dot (q t i) (dq j)))) t := by
    refine HasDerivAt.const_mul (γ₂ / 4) ?_
    refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
    have hd := hasDerivAt_dot (hq i) (hq j)
    have hsq := (hasDerivAt_pow 2 (dot (q t i) (q t j))).comp t hd
    refine hsq.congr_deriv ?_
    ring
  -- Term 4: bond maintenance Σ_e U_e(k_e)
  have h4 : HasDerivAt (fun s => ∑ e, U e (k s e)) (∑ e, u e (k t e) * dk e) t :=
    HasDerivAt.fun_sum fun e _ => (hU e).comp t (hk e)
  -- Combine all four derivatives
  have hF : HasDerivAt (fun s => freeCapital g k_obs γ₁ γ₂ U (q s) (k s))
      ((∑ i, normSq (dq i)) +
       (∑ e, mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e)) ^ 2)) t := by
    refine (((h1.sub h2).sub h3).sub h4).congr_deriv ?_
    have hbond_split :
        (∑ e, (dk e * dot (q t (g.src e)) (q t (g.dst e)) +
          (k t e + k_obs e) * (dot (dq (g.src e)) (q t (g.dst e)) + dot (q t (g.src e)) (dq (g.dst e)))))
        = (∑ e, dk e * dot (q t (g.src e)) (q t (g.dst e))) +
          (∑ e, (k t e + k_obs e) * (dot (dq (g.src e)) (q t (g.dst e)) + dot (q t (g.src e)) (dq (g.dst e)))) :=
      Finset.sum_add_distrib
    rw [hbond_split, sum_bond_vel g (fun e => k t e + k_obs e) (q t) dq, sum_dipole_vel (q t) dq]
    have hnem : (γ₂ / 4) * ∑ i, ∑ j, (2 * dot (q t i) (q t j) * (dot (dq i) (q t j) + dot (q t i) (dq j))) =
        γ₂ * ∑ i, dot (fun a => ∑ j, dot (q t i) (q t j) * q t j a) (dq i) := by
      have hn := sum_nematic_vel (q t) dq
      calc (γ₂ / 4) * ∑ i, ∑ j, (2 * dot (q t i) (q t j) * (dot (dq i) (q t j) + dot (q t i) (dq j)))
          = γ₂ * ((1 / 4 : ℝ) * ∑ i, ∑ j, (2 * dot (q t i) (q t j) * (dot (dq i) (q t j) + dot (q t i) (dq j)))) := by ring
        _ = γ₂ * ∑ i, dot (fun a => ∑ j, dot (q t i) (q t j) * q t j a) (dq i) := by rw [hn]
    rw [hnem]
    have hsites :
        (∑ i, dot (fun a => ∑ e, (k t e + k_obs e) *
            ((if i = g.src e then q t (g.dst e) a else 0) + (if i = g.dst e then q t (g.src e) a else 0))) (dq i))
        - γ₁ * (∑ i, dot (sumVec (q t)) (dq i))
        - γ₂ * (∑ i, dot (fun a => ∑ j, dot (q t i) (q t j) * q t j a) (dq i))
        = ∑ i, normSq (dq i) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hgrad : dot (ambientGrad g k_obs γ₁ γ₂ (q t) (k t) i) (dq i) =
          dot (fun a => ∑ e, (k t e + k_obs e) *
            ((if i = g.src e then q t (g.dst e) a else 0) + (if i = g.dst e then q t (g.src e) a else 0))) (dq i)
          - γ₁ * dot (sumVec (q t)) (dq i)
          - γ₂ * dot (fun a => ∑ j, dot (q t i) (q t j) * q t j a) (dq i) := by
        unfold ambientGrad
        rw [dot_sub_left, dot_sub_left, dot_smul_left, dot_smul_left]
      rw [← hgrad]
      exact dot_eq_normSq_tangProj (q t i) (ambientGrad g k_obs γ₁ γ₂ (q t) (k t) i) (hunit i)
    have hbonds :
        (∑ e, dk e * dot (q t (g.src e)) (q t (g.dst e))) - (∑ e, u e (k t e) * dk e) =
        ∑ e, mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e)) ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      dsimp only [dk]
      ring
    linarith [hsites, hbonds]
  refine ⟨hF, ?_⟩
  rw [hF.deriv]
  have ha : 0 ≤ ∑ i, normSq (dq i) := Finset.sum_nonneg fun i _ => normSq_nonneg _
  have hb : 0 ≤ ∑ e, mob e (k t e) * (dot (q t (g.src e)) (q t (g.dst e)) - u e (k t e)) ^ 2 :=
    Finset.sum_nonneg fun e _ => mul_nonneg (hmob e) (sq_nonneg _)
  linarith

/-! ### 2. Shifted-Nucleation CliffordCLR: S³ Response Positivity, Nucleation, and Flood Rejection -/

/-- Exact `S³` quaternion von Mises–Fisher mean-resultant response `R_{S³}(k) = I₂(2k) / I₁(2k)`
defined directly via Foundation's integral Bessel family `Foundation.Bessel.In`. -/
def R_S3 (k : ℝ) : ℝ := Foundation.Bessel.In 2 (2 * k) / Foundation.Bessel.In 1 (2 * k)

/-- Kernel-certified positivity of `I₂(2k)` for all `k > 0`, derived directly from
Foundation's three-term recurrence (`In_recurrence 0`) and sharp bound `R₀(2k) < k` (`R0_lt_half`). -/
theorem I2_two_pos (k : ℝ) (hk : 0 < k) : 0 < Foundation.Bessel.In 2 (2 * k) := by
  have h2k : 0 < 2 * k := by linarith
  have hrec := Foundation.Bessel.In_recurrence 0 (2 * k)
  rw [Foundation.Bessel.In_zero, Foundation.Bessel.In_one] at hrec
  have hI2 : Foundation.Bessel.In 2 (2 * k) =
      Foundation.Bessel.I0 (2 * k) - Foundation.Bessel.I1 (2 * k) / k := by
    have hk_ne : k ≠ 0 := hk.ne'
    have hmul : k * (Foundation.Bessel.I0 (2 * k) - Foundation.Bessel.In 2 (2 * k)) =
        Foundation.Bessel.I1 (2 * k) := by
      simpa using hrec.symm
    field_simp
    linarith
  have hI0 : 0 < Foundation.Bessel.I0 (2 * k) := Foundation.Bessel.I0_pos (2 * k)
  have hR0 : Foundation.Bessel.R0 (2 * k) < (2 * k) / 2 :=
    Foundation.Rung0.SettledLattice.R0_lt_half h2k
  have hI1_lt : Foundation.Bessel.I1 (2 * k) < k * Foundation.Bessel.I0 (2 * k) := by
    unfold Foundation.Bessel.R0 at hR0
    have hlt : Foundation.Bessel.I1 (2 * k) / Foundation.Bessel.I0 (2 * k) < k := by linarith
    exact (div_lt_iff₀ hI0).mp hlt
  rw [hI2]
  have hdiv : Foundation.Bessel.I1 (2 * k) / k < Foundation.Bessel.I0 (2 * k) := by
    rw [div_lt_iff₀ hk]
    linarith
  linarith

/-- Kernel-certified positivity of the `S³` quaternion response `R_{S³}(k) = I₂(2k)/I₁(2k) > 0`
for every `k > 0`. -/
theorem R_S3_pos (k : ℝ) (hk : 0 < k) : 0 < R_S3 k := by
  unfold R_S3
  have h1 : 0 < Foundation.Bessel.In 1 (2 * k) := by
    rw [Foundation.Bessel.In_one]
    exact Foundation.Bessel.I1_pos (2 * k) (by linarith)
  exact div_pos (I2_two_pos k hk) h1

/-- Shifted-nucleation CLR drift: `k̇ = η (R(k + k_obs) c - 2 k / r)`. -/
def shiftedCLR (R : ℝ → ℝ) (η r k_obs c k : ℝ) : ℝ :=
  η * (R (k + k_obs) * c - 2 * k / r)

/-- Exact mobility-weighted gradient form whenever `R(k + k_obs) ≠ 0` and `r ≠ 0`. -/
theorem shiftedCLR_eq_mobility_form (R : ℝ → ℝ) (η r k_obs c k : ℝ)
    (hR : R (k + k_obs) ≠ 0) (hr : r ≠ 0) :
    shiftedCLR R η r k_obs c k =
      (η * R (k + k_obs)) * (c - 2 * k / (r * R (k + k_obs))) := by
  unfold shiftedCLR
  field_simp

/-- **COHERENCE-GATED NUCLEATION AT K = 0.**
With a positive sensory bridge `R(k_obs) > 0` and `η > 0`, a virgin bond `k = 0`
strictly nucleates (`k̇ > 0`) if and only if the spins align positively (`c > 0`). -/
theorem nucleation_pos_iff (R : ℝ → ℝ) (η r k_obs c : ℝ)
    (hη : 0 < η) (hR : 0 < R k_obs) :
    0 < shiftedCLR R η r k_obs c 0 ↔ 0 < c := by
  unfold shiftedCLR
  simp only [zero_add, mul_zero, zero_div, sub_zero]
  rw [mul_pos_iff_of_pos_left hη, mul_pos_iff_of_pos_left hR]

/-- **INSTANTANEOUS COHERENCE-GATED FLOOD REJECTION AT K = 0.**
If an encounter on an unbonded pair (`k = 0`) is orthogonal or anti-aligned (`c ≤ 0`),
the shifted CLR drift is instantaneously non-positive (`k̇ ≤ 0`), so the projected
nonnegative update cannot lift a zero bond while `c ≤ 0` holds. (In the multi-stage
runtime, Stage-1 sensory alignment can move `c` across zero before Stage 2; this
result governs the instantaneous Stage-2 drift given the current alignment `c`.) -/
theorem flood_rejection_at_zero (R : ℝ → ℝ) (η r k_obs c : ℝ)
    (hη : 0 ≤ η) (hR : 0 ≤ R k_obs) (hc : c ≤ 0) :
    shiftedCLR R η r k_obs c 0 ≤ 0 := by
  unfold shiftedCLR
  simp only [zero_add, mul_zero, zero_div, sub_zero]
  exact mul_nonpos_of_nonneg_of_nonpos hη (mul_nonpos_of_nonneg_of_nonpos hR hc)

/-- Contrast: an unassisted virgin bond (`k_obs = 0`, `R(0) = 0`) is trapped at zero
for every alignment `c`. -/
theorem unassisted_zero_trapped (R : ℝ → ℝ) (η r c : ℝ) (hR0 : R 0 = 0) :
    shiftedCLR R η r 0 c 0 = 0 := by
  unfold shiftedCLR
  simp [hR0]

/-- Concrete witness using Foundation's `S¹` response `R₀(k_obs) > 0`. -/
theorem foundation_R0_nucleates (η r k_obs c : ℝ) (hη : 0 < η) (hk : 0 < k_obs) :
    0 < shiftedCLR Foundation.Bessel.R0 η r k_obs c 0 ↔ 0 < c :=
  nucleation_pos_iff Foundation.Bessel.R0 η r k_obs c hη
    (div_pos (Foundation.Bessel.I1_pos k_obs hk) (Foundation.Bessel.I0_pos k_obs))

/-- Concrete witness using the exact `S³` quaternion response `R_{S³}(k_obs) = I₂(2k_obs)/I₁(2k_obs) > 0`
implemented in our R-X8 simulator. -/
theorem foundation_RS3_nucleates (η r k_obs c : ℝ) (hη : 0 < η) (hk : 0 < k_obs) :
    0 < shiftedCLR R_S3 η r k_obs c 0 ↔ 0 < c :=
  nucleation_pos_iff R_S3 η r k_obs c hη (R_S3_pos k_obs hk)

/-! ### 3. Developmental Phase Boundary: Immature Plasticity vs. Mature Flood Immunity -/

/-- Reduced potential energy of an antipodal pair `(q_u, q_v)` anchored symmetrically at
`±a` with local restoring stiffness `A ≥ 0`, pulled together by sensory coupling `k_obs > 0`.
Here `θ` is each spin's deflection toward the midpoint (`θ = 0`: antipodal `⟨q_u, q_v⟩ = -1`;
`θ = π/2`: aligned `⟨q_u, q_v⟩ = +1`). -/
def pairEnergy (A k_obs θ : ℝ) : ℝ :=
  -2 * A * Real.cos θ + k_obs * Real.cos (2 * θ)

def pairEnergyDeriv (A k_obs θ : ℝ) : ℝ :=
  2 * A * Real.sin θ - 2 * k_obs * Real.sin (2 * θ)

def pairEnergySecondDeriv (A k_obs θ : ℝ) : ℝ :=
  2 * A * Real.cos θ - 4 * k_obs * Real.cos (2 * θ)

theorem hasDerivAt_pairEnergy (A k_obs θ : ℝ) :
    HasDerivAt (pairEnergy A k_obs) (pairEnergyDeriv A k_obs θ) θ := by
  unfold pairEnergy pairEnergyDeriv
  have h1 : HasDerivAt (fun x => -2 * A * Real.cos x) (2 * A * Real.sin θ) θ := by
    have := (Real.hasDerivAt_cos θ).const_mul (-2 * A)
    refine this.congr_deriv ?_; ring
  have h2 : HasDerivAt (fun x => k_obs * Real.cos (2 * x)) (-2 * k_obs * Real.sin (2 * θ)) θ := by
    have hm : HasDerivAt (fun x : ℝ => 2 * x) 2 θ := by
      simpa using (hasDerivAt_id θ).const_mul (2 : ℝ)
    have hc := (Real.hasDerivAt_cos (2 * θ)).comp θ hm
    refine (hc.const_mul k_obs).congr_deriv ?_; ring
  refine (h1.add h2).congr_deriv ?_; ring

theorem hasDerivAt_pairEnergyDeriv (A k_obs θ : ℝ) :
    HasDerivAt (pairEnergyDeriv A k_obs) (pairEnergySecondDeriv A k_obs θ) θ := by
  unfold pairEnergyDeriv pairEnergySecondDeriv
  have h1 : HasDerivAt (fun x => 2 * A * Real.sin x) (2 * A * Real.cos θ) θ := by
    simpa using (Real.hasDerivAt_sin θ).const_mul (2 * A)
  have h2 : HasDerivAt (fun x => 2 * k_obs * Real.sin (2 * x)) (4 * k_obs * Real.cos (2 * θ)) θ := by
    have hm : HasDerivAt (fun x : ℝ => 2 * x) 2 θ := by
      simpa using (hasDerivAt_id θ).const_mul (2 : ℝ)
    have hs := (Real.hasDerivAt_sin (2 * θ)).comp θ hm
    refine (hs.const_mul (2 * k_obs)).congr_deriv ?_; ring
  exact h1.sub h2

/-- The antipodal configuration `θ = 0` is always a stationary point. -/
theorem antipodal_stationary (A k_obs : ℝ) : pairEnergyDeriv A k_obs 0 = 0 := by
  unfold pairEnergyDeriv
  simp

/-- Exact curvature at the antipodal landmark state: `E''(0) = 2 (A - 2 k_obs)`. -/
theorem antipodal_curvature (A k_obs : ℝ) :
    pairEnergySecondDeriv A k_obs 0 = 2 * (A - 2 * k_obs) := by
  unfold pairEnergySecondDeriv
  simp
  ring

/-- **DEVELOPMENTAL PHASE BOUNDARY.**
The antipodal landmark state has strictly positive curvature (`E''(0) > 0`, resisting
sensory pull during the flood) iff `A > 2 k_obs`, and strictly negative curvature
(`E''(0) < 0`, yielding to sensory alignment during immature nucleation) iff `A < 2 k_obs`. -/
theorem mature_flood_stability_iff (A k_obs : ℝ) :
    0 < pairEnergySecondDeriv A k_obs 0 ↔ 2 * k_obs < A := by
  rw [antipodal_curvature]
  constructor <;> intro h <;> linarith

theorem immature_plasticity_iff (A k_obs : ℝ) :
    pairEnergySecondDeriv A k_obs 0 < 0 ↔ A < 2 * k_obs := by
  rw [antipodal_curvature]
  constructor <;> intro h <;> linarith

/-- Global energy comparison between antipodal (`θ = 0`) and aligned (`θ = π/2`):
`E(π/2) - E(0) = 2 (A - k_obs)`. -/
theorem global_antipodal_margin (A k_obs : ℝ) :
    pairEnergy A k_obs (Real.pi / 2) - pairEnergy A k_obs 0 = 2 * (A - k_obs) := by
  unfold pairEnergy
  have h2 : 2 * (Real.pi / 2) = Real.pi := by ring
  rw [h2, mul_zero, Real.cos_pi_div_two, Real.cos_pi, Real.cos_zero]
  ring

/-! ### 4. Living Posture Oscillator: Ascent, Work Balance, and Antisymmetry -/

/-- Free capital of the living posture oscillator `ψ` clamped to manifold alignment `c`
and neutral anchor `0`: `F_post(ψ; c) = k_post cos(ψ - c) + k_zero cos ψ`. -/
def postureCapital (k_post k_zero c ψ : ℝ) : ℝ :=
  k_post * Real.cos (ψ - c) + k_zero * Real.cos ψ

/-- Kuramoto drift of the living posture oscillator. -/
def postureDrift (k_post k_zero c ψ : ℝ) : ℝ :=
  -k_post * Real.sin (ψ - c) - k_zero * Real.sin ψ

/-- Exact free-capital ascent during every fixed-clamp observation window:
`dF_post/dt = (ψ̇)² ≥ 0`. -/
theorem posture_ascent (k_post k_zero c : ℝ) (ψ : ℝ → ℝ) (t : ℝ)
    (hψ : HasDerivAt ψ (postureDrift k_post k_zero c (ψ t)) t) :
    HasDerivAt (fun s => postureCapital k_post k_zero c (ψ s))
      (postureDrift k_post k_zero c (ψ t) ^ 2) t ∧
    0 ≤ deriv (fun s => postureCapital k_post k_zero c (ψ s)) t := by
  have hc1 : HasDerivAt (fun s => Real.cos (ψ s - c))
      (-Real.sin (ψ t - c) * postureDrift k_post k_zero c (ψ t)) t := by
    simpa [Function.comp_def] using (Real.hasDerivAt_cos (ψ t - c)).comp t (hψ.sub_const c)
  have h1 : HasDerivAt (fun s => k_post * Real.cos (ψ s - c))
      (k_post * (-Real.sin (ψ t - c) * postureDrift k_post k_zero c (ψ t))) t :=
    hc1.const_mul k_post
  have hc2 : HasDerivAt (fun s => Real.cos (ψ s))
      (-Real.sin (ψ t) * postureDrift k_post k_zero c (ψ t)) t := by
    simpa [Function.comp_def] using (Real.hasDerivAt_cos (ψ t)).comp t hψ
  have h2 : HasDerivAt (fun s => k_zero * Real.cos (ψ s))
      (k_zero * (-Real.sin (ψ t) * postureDrift k_post k_zero c (ψ t))) t :=
    hc2.const_mul k_zero
  have hF : HasDerivAt (fun s => postureCapital k_post k_zero c (ψ s))
      (postureDrift k_post k_zero c (ψ t) ^ 2) t := by
    refine (h1.add h2).congr_deriv ?_
    unfold postureDrift
    ring
  exact ⟨hF, by rw [hF.deriv]; exact sq_nonneg _⟩

/-- Exact external work delivered when the observed alignment clamp jumps `c₀ → c₁` at fixed `ψ`. -/
theorem posture_external_work (k_post k_zero c₀ c₁ ψ : ℝ) :
    postureCapital k_post k_zero c₁ ψ - postureCapital k_post k_zero c₀ ψ =
      k_post * (Real.cos (ψ - c₁) - Real.cos (ψ - c₀)) := by
  unfold postureCapital
  ring

/-- Exact odd symmetry (`c ↦ -c, ψ ↦ -ψ`) and neutral fixed point (`c = 0, ψ = 0`). -/
theorem posture_antisymmetry (k_post k_zero c ψ : ℝ) :
    postureDrift k_post k_zero (-c) (-ψ) = -postureDrift k_post k_zero c ψ := by
  unfold postureDrift
  rw [show -ψ - -c = -(ψ - c) by ring, Real.sin_neg, Real.sin_neg]
  ring

theorem posture_neutral_fixed_point (k_post k_zero : ℝ) :
    postureDrift k_post k_zero 0 0 = 0 := by
  unfold postureDrift
  simp

end

end Platonic.RiverAscent

#print axioms Platonic.RiverAscent.dot_comm
#print axioms Platonic.RiverAscent.dot_add_left
#print axioms Platonic.RiverAscent.dot_sub_left
#print axioms Platonic.RiverAscent.dot_smul_left
#print axioms Platonic.RiverAscent.normSq_nonneg
#print axioms Platonic.RiverAscent.dot_tangProj_self
#print axioms Platonic.RiverAscent.dot_eq_normSq_tangProj
#print axioms Platonic.RiverAscent.hasDerivAt_dot
#print axioms Platonic.RiverAscent.sum_bond_vel
#print axioms Platonic.RiverAscent.sum_dipole_vel
#print axioms Platonic.RiverAscent.sum_nematic_vel
#print axioms Platonic.RiverAscent.joint_nematic_clr_ascent
#print axioms Platonic.RiverAscent.I2_two_pos
#print axioms Platonic.RiverAscent.R_S3_pos
#print axioms Platonic.RiverAscent.shiftedCLR_eq_mobility_form
#print axioms Platonic.RiverAscent.nucleation_pos_iff
#print axioms Platonic.RiverAscent.flood_rejection_at_zero
#print axioms Platonic.RiverAscent.unassisted_zero_trapped
#print axioms Platonic.RiverAscent.foundation_R0_nucleates
#print axioms Platonic.RiverAscent.foundation_RS3_nucleates
#print axioms Platonic.RiverAscent.hasDerivAt_pairEnergy
#print axioms Platonic.RiverAscent.hasDerivAt_pairEnergyDeriv
#print axioms Platonic.RiverAscent.antipodal_stationary
#print axioms Platonic.RiverAscent.antipodal_curvature
#print axioms Platonic.RiverAscent.mature_flood_stability_iff
#print axioms Platonic.RiverAscent.immature_plasticity_iff
#print axioms Platonic.RiverAscent.global_antipodal_margin
#print axioms Platonic.RiverAscent.posture_ascent
#print axioms Platonic.RiverAscent.posture_external_work
#print axioms Platonic.RiverAscent.posture_antisymmetry
#print axioms Platonic.RiverAscent.posture_neutral_fixed_point
