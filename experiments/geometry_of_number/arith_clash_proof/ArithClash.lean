import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.SettledLattice

/-!
# R-X9 Formal Proof Packet — Arithmetic Curvature: Addition vs. Multiplication on a Living Gauge Lattice

Proves the algebraic, geometric, and continuous-time foundations of Experiment R-X9 (`arith_clash`),
connecting modular arithmetic (`ZMod N`), Abelian gauge collapse (`SO(2)`), constructive
non-Abelian `SO(6)` Galois representations & CRT determinant lifting, exact Cayley retraction
orthogonality, unified 3-sector (`Space Q + Gauge R + Foundation CLR K`) Free Coherence Capital
ascent, and Foundation's exact `4/r` critical lie-pruning bifurcation (`SettledLattice`).

## Honest Scope & Hard Boundaries
- All differential identities hold pointwise along smooth curves satisfying the stated tangent
  velocity equations; discrete midpoint/Cayley step error is verified numerically in Gate 1.
- `abelian_prime_field_collapse` and `so2_gauge_collapse` prove that exact zero-frustration
  representation of both `+1` and `×g` is impossible in any commuting gauge group (including
  flat `R = I` and `SO(2)`) for every prime `p` and `1 < g < p`.
- `so6_galois_exact_witness` and `q6_add_exact` / `q6_mul_exact` construct exact zero-frustration
  non-Abelian `SO(6)` representations (indexed on `Fin 3 × Fin 2 ≃ Fin 6`) for the infinite
  family `g^3 ≡ 1 (mod N)` (including `F_7 (g=2)`, `F_13 (g=3)`, `F_19 (g=7)`, `F_31 (g=5)`).
- `lie_pruning_below_death_line` and `truth_resting_above_death_line` govern instantaneous
  single-bond drift at fixed current alignment `c`; global convergence from random starts under
  corrupted edges is an empirical measurement, not a theorem proved here.
-/

namespace Platonic.ArithClash

open scoped Matrix BigOperators
open Matrix Foundation.Rung0 Foundation.Rung0.JointCoherenceAscent Foundation.Rung0.SettledLattice

/-! ## Section 1: Modular Affine Commutation, Abelian Collapse & Multiplier Uniqueness -/

/-- Modular affine commutation law on `ZMod N`: multiplying by `g` after stepping by `+1`
equals stepping by `+g` after multiplying by `g`. -/
theorem affine_commutation_zmod (N : ℕ) (g x : ZMod N) :
    g * (x + 1) = g * x + g := by
  ring

/-- In any group, if `R_m` and `R_p` satisfy the affine conjugation relation
`R_m * R_p = R_p^g * R_m` AND commute (`R_m * R_p = R_p * R_m`), then `R_p^(g - 1) = 1`. -/
theorem abelian_commutation_power {G : Type*} [Group G] (R_p R_m : G) {g : ℕ} (hg : 1 ≤ g)
    (haff : R_m * R_p = R_p ^ g * R_m) (hcomm : R_m * R_p = R_p * R_m) :
    R_p ^ (g - 1) = 1 := by
  have h1 : R_p ^ g * R_m = R_p * R_m := haff.symm.trans hcomm
  have h2 : R_p ^ g = R_p := mul_right_cancel h1
  have h3 : R_p ^ (g - 1) * R_p = 1 * R_p := by
    rw [← pow_succ, Nat.sub_add_cancel hg, h2, one_mul]
  exact mul_right_cancel h3

/-- **ABELIAN PRIME-FIELD COLLAPSE THEOREM.**
In ANY group, if `R_p` has order dividing a prime `p` (`R_p^p = 1`), satisfies the affine
conjugation law `R_m * R_p = R_p^g * R_m` for a nontrivial multiplier `1 < g < p`, AND
commutes with `R_m` (e.g., flat `R = 1` or Abelian `SO(2)`), then `R_p = 1` (total collapse). -/
theorem abelian_prime_field_collapse {G : Type*} [Group G] (R_p R_m : G) {p g : ℕ}
    (hp : Nat.Prime p) (hg1 : 1 < g) (hgp : g < p)
    (hord : R_p ^ p = 1) (haff : R_m * R_p = R_p ^ g * R_m) (hcomm : R_m * R_p = R_p * R_m) :
    R_p = 1 := by
  have hpow : R_p ^ (g - 1) = 1 := abelian_commutation_power R_p R_m (le_of_lt hg1) haff hcomm
  have hdvd1 : orderOf R_p ∣ p := orderOf_dvd_of_pow_eq_one hord
  have hdvd2 : orderOf R_p ∣ (g - 1) := orderOf_dvd_of_pow_eq_one hpow
  have hcop : Nat.Coprime p (g - 1) := by
    apply hp.coprime_iff_not_dvd.mpr
    intro hd
    have hpos : 0 < g - 1 := Nat.sub_pos_of_lt hg1
    have hle : p ≤ g - 1 := Nat.le_of_dvd hpos hd
    omega
  have hdvd_gcd : orderOf R_p ∣ Nat.gcd p (g - 1) := Nat.dvd_gcd hdvd1 hdvd2
  rw [hcop.gcd_eq_one] at hdvd_gcd
  exact orderOf_eq_one_iff.mp (Nat.dvd_one.mp hdvd_gcd)

/-- **UNIQUENESS OF SECRET MULTIPLIER FROM GAUGE CONJUGATION.**
If `R_p` has exact order `p` and `R_m * R_p * R_m⁻¹ = R_p^k = R_p^g` with `k, g < p`,
then `k = g`. Thus the living gauge commutator uniquely identifies the hidden integer multiplier
(and breaks prime permutation symmetry) with zero supplied labels. -/
theorem multiplier_unique_from_gauge_conjugation {G : Type*} [Group G] (R_p R_m : G)
    {p k g : ℕ} (hord : orderOf R_p = p) (hk : k < p) (hg : g < p)
    (h1 : R_m * R_p * R_m⁻¹ = R_p ^ k) (h2 : R_m * R_p * R_m⁻¹ = R_p ^ g) :
    k = g := by
  have heq : R_p ^ k = R_p ^ g := h1.symm.trans h2
  have hmod : k ≡ g [MOD orderOf R_p] := pow_eq_pow_iff_modEq.mp heq
  rw [hord] at hmod
  simpa [Nat.ModEq, Nat.mod_eq_of_lt hk, Nat.mod_eq_of_lt hg] using hmod

/-! ## Section 2: Concrete `SO(2)` Collapse & Constructive Non-Abelian `SO(6)` Galois Witness -/

/-- Standard 2D planar rotation matrix `rot2D θ ∈ SO(2)`. -/
noncomputable def rot2D (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

theorem sin_nat_mul_two_pi (m : ℕ) : Real.sin ((m : ℝ) * (2 * Real.pi)) = 0 := by
  have h : (m : ℝ) * (2 * Real.pi) = ((2 * m : ℕ) : ℝ) * Real.pi := by push_cast; ring
  rw [h]
  exact Real.sin_nat_mul_pi (2 * m)

theorem rot2D_zero : rot2D 0 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rot2D]

theorem rot2D_mul (α β : ℝ) : rot2D α * rot2D β = rot2D (α + β) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot2D, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring

theorem rot2D_comm (α β : ℝ) : rot2D α * rot2D β = rot2D β * rot2D α := by
  rw [rot2D_mul, rot2D_mul, add_comm]

theorem rot2D_transpose (θ : ℝ) : (rot2D θ)ᵀ = rot2D (-θ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rot2D, Real.cos_neg, Real.sin_neg]

theorem rot2D_ortho (θ : ℝ) : (rot2D θ)ᵀ * rot2D θ = 1 := by
  rw [rot2D_transpose, rot2D_mul, neg_add_cancel, rot2D_zero]

theorem rot2D_det (θ : ℝ) : (rot2D θ).det = 1 := by
  simp only [rot2D, Matrix.det_fin_two_of]
  have h := Real.cos_sq_add_sin_sq θ
  linarith

theorem rot2D_pow (θ : ℝ) (k : ℕ) : (rot2D θ) ^ k = rot2D (k * θ) := by
  induction k with
  | zero => simp [rot2D_zero]
  | succ k ih =>
    rw [pow_succ, ih, rot2D_mul]
    push_cast
    ring_nf

theorem rot2D_nat_mul_two_pi (m : ℕ) : rot2D ((m : ℝ) * (2 * Real.pi)) = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rot2D, Real.cos_nat_mul_two_pi, sin_nat_mul_two_pi]

/-- **CONCRETE `SO(2)` COLLAPSE THEOREM.**
Any pair of 2D rotations `R_p = rot2D θ`, `R_m = rot2D φ` satisfying `(rot2D θ)^p = 1`
and `rot2D φ * rot2D θ = (rot2D θ)^g * rot2D φ` for prime `p` and `1 < g < p` MUST collapse
to `rot2D θ = 1`. -/
theorem so2_gauge_collapse (θ φ : ℝ) {p g : ℕ} (hp : Nat.Prime p) (hg1 : 1 < g) (hgp : g < p)
    (hord : (rot2D θ) ^ p = 1) (haff : rot2D φ * rot2D θ = (rot2D θ) ^ g * rot2D φ) :
    rot2D θ = 1 := by
  let u : (Matrix (Fin 2) (Fin 2) ℝ)ˣ :=
    ⟨rot2D θ, rot2D (-θ), by rw [rot2D_mul, add_neg_cancel, rot2D_zero],
     by rw [rot2D_mul, neg_add_cancel, rot2D_zero]⟩
  let v : (Matrix (Fin 2) (Fin 2) ℝ)ˣ :=
    ⟨rot2D φ, rot2D (-φ), by rw [rot2D_mul, add_neg_cancel, rot2D_zero],
     by rw [rot2D_mul, neg_add_cancel, rot2D_zero]⟩
  have hu : u ^ p = 1 := by
    ext i j; exact congrFun (congrFun hord i) j
  have hvaff : v * u = u ^ g * v := by
    ext i j; exact congrFun (congrFun haff i) j
  have hvcomm : v * u = u * v := by
    ext i j; exact congrFun (congrFun (rot2D_comm φ θ) i) j
  have hu1 : u = 1 := abelian_prime_field_collapse u v hp hg1 hgp hu hvaff hvcomm
  exact congrArg Units.val hu1

/-- 6D index space factored cleanly as 3 orthogonal 2-planes: `Fin 3 × Fin 2` (cardinality 6). -/
abbrev Idx6 := Fin 3 × Fin 2

/-- Additive generator `Rp6 θ ∈ SO(6)` acting as `rot2D (θ p)` on each 2-plane `p : Fin 3`. -/
noncomputable def Rp6 (θ : Fin 3 → ℝ) : Matrix Idx6 Idx6 ℝ :=
  Matrix.of fun i j => if i.1 = j.1 then rot2D (θ i.1) i.2 j.2 else 0

/-- Cyclic 3-plane permutation `Rm6_cycle ∈ SO(6)`: shifts `(p, a) ← (p + 1, a)`. -/
def Rm6_cycle : Matrix Idx6 Idx6 ℝ :=
  Matrix.of fun i j => if j = (i.1 + 1, i.2) then 1 else 0

theorem Rp6_zero : Rp6 (fun _ => 0) = 1 := by
  ext ⟨p, a⟩ ⟨q, b⟩
  by_cases h : p = q
  · subst h
    have h0 := congrFun (congrFun rot2D_zero a) b
    simpa [Rp6, Matrix.one_apply, Prod.mk.injEq] using h0
  · simp [Rp6, h]

theorem Rp6_mul (α β : Fin 3 → ℝ) :
    Rp6 α * Rp6 β = Rp6 (fun p => α p + β p) := by
  ext ⟨p, a⟩ ⟨q, b⟩
  simp only [Rp6, Matrix.mul_apply, Matrix.of_apply, Fintype.sum_prod_type]
  by_cases h : p = q
  · subst h
    have hsum :
        ∑ r : Fin 3, ∑ c : Fin 2,
          (if p = r then rot2D (α p) a c else 0) * (if r = p then rot2D (β r) c b else 0) =
        ∑ c : Fin 2, rot2D (α p) a c * rot2D (β p) c b := by
      have hterm : ∀ r : Fin 3,
          (∑ c : Fin 2, (if p = r then rot2D (α p) a c else 0) * (if r = p then rot2D (β r) c b else 0)) =
          if r = p then ∑ c : Fin 2, rot2D (α p) a c * rot2D (β p) c b else 0 := by
        intro r
        by_cases hr : r = p
        · subst hr; simp
        · have hp' : p ≠ r := Ne.symm hr
          simp [hr, hp']
      simp only [hterm, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [hsum]
    simpa [Matrix.mul_apply] using congrFun (congrFun (rot2D_mul (α p) (β p)) a) b
  · simp only [h, ↓reduceIte]
    apply Finset.sum_eq_zero
    intro r _
    apply Finset.sum_eq_zero
    intro c _
    by_cases hpr : p = r
    · subst hpr; simp [h]
    · simp [hpr]

theorem Rp6_pow (θ : Fin 3 → ℝ) (k : ℕ) :
    (Rp6 θ) ^ k = Rp6 (fun p => (k : ℝ) * θ p) := by
  induction k with
  | zero =>
    simpa using Rp6_zero.symm
  | succ k ih =>
    rw [pow_succ, ih, Rp6_mul]
    congr 1
    funext p
    push_cast
    ring

theorem Rp6_ortho (θ : Fin 3 → ℝ) : (Rp6 θ)ᵀ * Rp6 θ = 1 := by
  have ht : (Rp6 θ)ᵀ = Rp6 (fun p => -θ p) := by
    ext ⟨p, a⟩ ⟨q, b⟩
    by_cases h : p = q
    · subst h
      simpa [Rp6] using congrFun (congrFun (rot2D_transpose (θ p)) a) b
    · have h' : q ≠ p := Ne.symm h
      simp [Rp6, h, h']
  rw [ht, Rp6_mul]
  convert Rp6_zero using 2
  funext p
  ring

theorem Rm6_cycle_ortho : Rm6_cycleᵀ * Rm6_cycle = 1 := by
  ext ⟨p, a⟩ ⟨q, b⟩
  simp only [Rm6_cycle, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.one_apply]
  have hsum :
      ∑ x : Idx6, (if (p, a) = (x.1 + 1, x.2) then (1 : ℝ) else 0) *
                  (if (q, b) = (x.1 + 1, x.2) then 1 else 0) =
      if (p, a) = (q, b) then 1 else 0 := by
    let target : Idx6 := (p - 1, a)
    have huniq : ∀ x : Idx6, ((p, a) = (x.1 + 1, x.2)) ↔ x = target := by
      intro ⟨r, c⟩
      simp only [target, Prod.mk.injEq]
      constructor
      · rintro ⟨hr, hc⟩; exact ⟨eq_sub_of_add_eq hr.symm, hc.symm⟩
      · rintro ⟨hr, hc⟩; exact ⟨by rw [hr, sub_add_cancel], hc.symm⟩
    have hrew : ∀ x : Idx6,
        (if (p, a) = (x.1 + 1, x.2) then (1 : ℝ) else 0) *
        (if (q, b) = (x.1 + 1, x.2) then 1 else 0) =
        if x = target then (if (q, b) = (p, a) then 1 else 0) else 0 := by
      intro x
      by_cases hx : x = target
      · have hpa : (p, a) = (x.1 + 1, x.2) := (huniq x).mpr hx
        rw [if_pos hpa, if_pos hx, ← hpa, one_mul]
      · have hpa : ¬((p, a) = (x.1 + 1, x.2)) := mt (huniq x).mp hx
        rw [if_neg hpa, if_neg hx, zero_mul]
    simp only [hrew, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    by_cases hpq : (p, a) = (q, b)
    · simp [hpq]
    · have hqp : (q, b) ≠ (p, a) := Ne.symm hpq
      simp [hpq, hqp]
  exact hsum

theorem Rm6_cycle_mul_transpose : Rm6_cycle * Rm6_cycleᵀ = 1 := by
  ext ⟨p, a⟩ ⟨q, b⟩
  simp only [Rm6_cycle, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.one_apply]
  have hrew : ∀ x : Idx6,
      (if x = (p + 1, a) then (1 : ℝ) else 0) * (if x = (q + 1, b) then 1 else 0) =
      if x = (p + 1, a) then (if (p + 1, a) = (q + 1, b) then 1 else 0) else 0 := by
    intro x
    by_cases hx : x = (p + 1, a)
    · subst hx; simp
    · simp [hx]
  simp only [hrew, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have heq : ((p + 1, a) = (q + 1, b)) ↔ ((p, a) = (q, b)) := by
    simp only [Prod.mk.injEq, add_left_inj]
  simp [heq]

/-- `Rm6_cycle` is an even permutation matrix (`det = +1`), hence lies in connected `SO(6)`. -/
theorem Rm6_cycle_det : Rm6_cycle.det = 1 := by
  let σ : Equiv.Perm Idx6 :=
    ⟨fun x => (x.1 + 1, x.2), fun x => (x.1 - 1, x.2),
     fun ⟨p, a⟩ => by simp, fun ⟨p, a⟩ => by simp⟩
  have hmat : Rm6_cycle = Matrix.submatrix (1 : Matrix Idx6 Idx6 ℝ) σ id := by
    ext i j
    simp only [Rm6_cycle, Matrix.of_apply, Matrix.submatrix_apply, id_eq, Matrix.one_apply]
    change (if j = σ i then (1 : ℝ) else 0) = if σ i = j then 1 else 0
    by_cases h : σ i = j
    · rw [if_pos h, if_pos h.symm]
    · rw [if_neg h, if_neg (Ne.symm h)]
  rw [hmat, Matrix.det_permute, Matrix.det_one]
  have hsign : Equiv.Perm.sign σ = 1 := by decide
  simp [hsign]

/-- **EXACT `SO(6)` GAUGE CONJUGATION LAW.**
Conjugating `Rp6 θ` by `Rm6_cycle` cyclically shifts the three eigenangles:
`Rm6_cycle * Rp6 θ * Rm6_cycleᵀ = Rp6 (fun p => θ (p + 1))`. -/
theorem Rm6_conj_Rp6 (θ : Fin 3 → ℝ) :
    Rm6_cycle * Rp6 θ * Rm6_cycleᵀ = Rp6 (fun p => θ (p + 1)) := by
  ext ⟨p, a⟩ ⟨q, b⟩
  simp only [Matrix.mul_apply, Rm6_cycle, Rp6, Matrix.transpose_apply, Matrix.of_apply]
  have hL : ∀ x : Idx6,
      (∑ y : Idx6, (if y = (p + 1, a) then (1 : ℝ) else 0) *
                   (if y.1 = x.1 then rot2D (θ y.1) y.2 x.2 else 0)) =
      if p + 1 = x.1 then rot2D (θ (p + 1)) a x.2 else 0 := by
    intro x
    have hr : ∀ y : Idx6,
        (if y = (p + 1, a) then (1 : ℝ) else 0) *
        (if y.1 = x.1 then rot2D (θ y.1) y.2 x.2 else 0) =
        if y = (p + 1, a) then (if p + 1 = x.1 then rot2D (θ (p + 1)) a x.2 else 0) else 0 := by
      intro y
      by_cases hy : y = (p + 1, a)
      · subst hy; simp
      · simp [hy]
    simp only [hr, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  simp_rw [hL]
  have hR : ∀ x : Idx6,
      (if p + 1 = x.1 then rot2D (θ (p + 1)) a x.2 else 0) *
      (if x = (q + 1, b) then (1 : ℝ) else 0) =
      if x = (q + 1, b) then (if p + 1 = q + 1 then rot2D (θ (p + 1)) a b else 0) else 0 := by
    intro x
    by_cases hx : x = (q + 1, b)
    · subst hx; simp
    · simp [hx]
  simp only [hR, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have hpq : (p + 1 = q + 1) ↔ (p = q) := add_left_inj 1
  simp [hpq]

/-- **CONSTRUCTIVE NON-ABELIAN `SO(6)` GALOIS WITNESS.**
For ANY modulus `N > 0` and order-3 multiplier `g` (`g^3 ≡ 1 mod N`, covering the infinite
prime family `p ≡ 1 (mod 3)` such as `F_7 (g=2)`, `F_13 (g=3)`, `F_19 (g=7)`, `F_31 (g=5)`),
the `SO(6)` matrices `Rp = Rp6 (fun p => g^p * θ)` (`θ = 2π/N`) and `Rm = Rm6_cycle` satisfy
`Rp^N = 1` AND the exact non-Abelian affine conjugation law `Rm * Rp * Rmᵀ = Rp^g`. -/
theorem so6_galois_exact_witness {N g : ℕ} (hN : 0 < N) (hg3 : g ^ 3 % N = 1 % N) :
    let θ : ℝ := 2 * Real.pi / N
    let ang : Fin 3 → ℝ := fun p => (g : ℝ) ^ p.val * θ
    (Rp6 ang) ^ N = 1 ∧ Rm6_cycle * Rp6 ang * Rm6_cycleᵀ = (Rp6 ang) ^ g := by
  intro θ ang
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hrot_mod : ∀ a b : ℕ, a % N = b % N → rot2D ((a : ℝ) * θ) = rot2D ((b : ℝ) * θ) := by
    intro a b hab
    have hda : (a : ℝ) = (N : ℝ) * (a / N : ℕ) + (a % N : ℕ) := by
      exact_mod_cast (Nat.div_add_mod a N).symm
    have hdb : (b : ℝ) = (N : ℝ) * (b / N : ℕ) + (b % N : ℕ) := by
      exact_mod_cast (Nat.div_add_mod b N).symm
    have ha' : (a : ℝ) * θ = (a / N : ℕ) * (2 * Real.pi) + (a % N : ℕ) * θ := by
      rw [hda]; simp only [θ]; field_simp
    have hb' : (b : ℝ) * θ = (b / N : ℕ) * (2 * Real.pi) + (b % N : ℕ) * θ := by
      rw [hdb]; simp only [θ]; field_simp
    rw [ha', hb', ← rot2D_mul, ← rot2D_mul, rot2D_nat_mul_two_pi, rot2D_nat_mul_two_pi,
        one_mul, one_mul, hab]
  constructor
  · rw [Rp6_pow]
    ext ⟨p, a⟩ ⟨q, b⟩
    by_cases hpq : p = q
    · subst hpq
      have hrot1 : rot2D ((N : ℝ) * ang p) = 1 := by
        have hmul : (N : ℝ) * ang p = ((g ^ p.val : ℕ) : ℝ) * (2 * Real.pi) := by
          simp only [ang, θ, Nat.cast_pow]; field_simp
        rw [hmul]
        exact rot2D_nat_mul_two_pi (g ^ p.val)
      simpa [Rp6, Matrix.one_apply, Prod.mk.injEq] using congrFun (congrFun hrot1 a) b
    · simp [Rp6, hpq]
  · rw [Rm6_conj_Rp6, Rp6_pow]
    ext ⟨p, a⟩ ⟨q, b⟩
    by_cases hpq : p = q
    · subst hpq
      have hrot_eq : rot2D (ang (p + 1)) = rot2D ((g : ℝ) * ang p) := by
        fin_cases p
        · change rot2D (ang 1) = rot2D ((g : ℝ) * ang 0)
          have h1 : ang 1 = (g : ℝ) * ang 0 := by simp [ang]
          rw [h1]
        · change rot2D (ang 2) = rot2D ((g : ℝ) * ang 1)
          have h2 : ang 2 = (g : ℝ) * ang 1 := by simp [ang]; ring
          rw [h2]
        · change rot2D (ang 0) = rot2D ((g : ℝ) * ang 2)
          have hcast : (g : ℝ) * ang 2 = ((g ^ 3 : ℕ) : ℝ) * θ := by
            simp [ang]; ring
          rw [hcast, hrot_mod (g ^ 3) 1 hg3]
          simp [ang]
      simp [Rp6, hrot_eq]
    · simp [Rp6, hpq]

/-- **STRICTLY NON-ZERO YANG–MILLS GAUGE COMMUTATOR.**
Whenever `cos (θ 0) ≠ cos (θ 1)`, the `SO(6)` additive and multiplicative generators do NOT commute. -/
theorem so6_nonabelian_curvature {θ : Fin 3 → ℝ} (hneq : Real.cos (θ 0) ≠ Real.cos (θ 1)) :
    Rm6_cycle * Rp6 θ ≠ Rp6 θ * Rm6_cycle := by
  intro h
  have hconj : Rm6_cycle * Rp6 θ * Rm6_cycleᵀ = Rp6 θ := by
    rw [h, Matrix.mul_assoc, Rm6_cycle_mul_transpose, Matrix.mul_one]
  rw [Rm6_conj_Rp6] at hconj
  have h00 := congrFun (congrFun hconj (0, 0)) (0, 0)
  simp [Rp6, rot2D] at h00
  exact hneq h00.symm

/-- Explicit unit-sphere `S⁵ ⊂ ℝ⁶` Galois site embedding `q6 θ x` on `Fin 3 × Fin 2`. -/
noncomputable def q6 (θ : Fin 3 → ℝ) (x : ℕ) : Idx6 → ℝ :=
  fun ⟨p, a⟩ =>
    if a = 0 then Real.cos ((x : ℝ) * θ p) / Real.sqrt 3
    else Real.sin ((x : ℝ) * θ p) / Real.sqrt 3

theorem q6_normSq (θ : Fin 3 → ℝ) (x : ℕ) :
    ∑ i : Idx6, (q6 θ x i) ^ 2 = 1 := by
  rw [Fintype.sum_prod_type]
  have hplane : ∀ p : Fin 3, ∑ a : Fin 2, (q6 θ x (p, a)) ^ 2 = (1 / 3 : ℝ) := by
    intro p
    rw [Fin.sum_univ_two]
    simp only [q6, ↓reduceIte, Fin.one_eq_zero_iff, OfNat.ofNat_ne_one, div_pow]
    rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3), ← add_div, Real.cos_sq_add_sin_sq]
  simp_rw [hplane]
  norm_num

/-- **EXACT ADDITIVE TRANSPORT ON `S⁵`:** `Rp6 θ *ᵥ q6 θ x = q6 θ (x + 1)` for every `x`. -/
theorem q6_add_exact (θ : Fin 3 → ℝ) (x : ℕ) :
    Rp6 θ *ᵥ q6 θ x = q6 θ (x + 1) := by
  ext ⟨p, a⟩
  simp only [Matrix.mulVec, dotProduct, Rp6, Matrix.of_apply, Fintype.sum_prod_type]
  have hplane :
      ∑ r : Fin 3, ∑ b : Fin 2, (if p = r then rot2D (θ p) a b else 0) * q6 θ x (r, b) =
      ∑ b : Fin 2, rot2D (θ p) a b * q6 θ x (p, b) := by
    have hr : ∀ r : Fin 3,
        (∑ b : Fin 2, (if p = r then rot2D (θ p) a b else 0) * q6 θ x (r, b)) =
        if r = p then ∑ b : Fin 2, rot2D (θ p) a b * q6 θ x (p, b) else 0 := by
      intro r
      by_cases h : r = p
      · subst h; simp
      · have h' : p ≠ r := Ne.symm h; simp [h, h']
    simp only [hr, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hplane, Fin.sum_univ_two]
  fin_cases a
  · change rot2D (θ p) 0 0 * q6 θ x (p, 0) + rot2D (θ p) 0 1 * q6 θ x (p, 1) = q6 θ (x + 1) (p, 0)
    simp [rot2D, q6]
    have hadd : ((x : ℝ) + 1) * θ p = (x : ℝ) * θ p + θ p := by ring
    rw [hadd, Real.cos_add]
    ring
  · change rot2D (θ p) 1 0 * q6 θ x (p, 0) + rot2D (θ p) 1 1 * q6 θ x (p, 1) = q6 θ (x + 1) (p, 1)
    simp [rot2D, q6]
    have hadd : ((x : ℝ) + 1) * θ p = (x : ℝ) * θ p + θ p := by ring
    rw [hadd, Real.sin_add]
    ring

/-- **EXACT MULTIPLICATIVE TRANSPORT ON `S⁵`:** When `g^3 ≡ 1 (mod N)`,
`Rm6_cycle *ᵥ q6 ang x = q6 ang (g * x)` for EVERY `x`, proving simultaneous `+1` alignment
on ALL additive and multiplicative edges in `SO(6)`. -/
theorem q6_mul_exact {N g : ℕ} (hN : 0 < N) (hg3 : g ^ 3 % N = 1 % N) (x : ℕ) :
    let θ : ℝ := 2 * Real.pi / N
    let ang : Fin 3 → ℝ := fun p => (g : ℝ) ^ p.val * θ
    Rm6_cycle *ᵥ q6 ang x = q6 ang (g * x) := by
  intro θ ang
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hcs_mod : ∀ a b : ℕ, a % N = b % N →
      Real.cos ((a : ℝ) * θ) = Real.cos ((b : ℝ) * θ) ∧
      Real.sin ((a : ℝ) * θ) = Real.sin ((b : ℝ) * θ) := by
    intro a b hab
    have hda : (a : ℝ) = (N : ℝ) * (a / N : ℕ) + (a % N : ℕ) := by
      exact_mod_cast (Nat.div_add_mod a N).symm
    have hdb : (b : ℝ) = (N : ℝ) * (b / N : ℕ) + (b % N : ℕ) := by
      exact_mod_cast (Nat.div_add_mod b N).symm
    have ha' : (a : ℝ) * θ = (a / N : ℕ) * (2 * Real.pi) + (a % N : ℕ) * θ := by
      rw [hda]; simp only [θ]; field_simp
    have hb' : (b : ℝ) * θ = (b / N : ℕ) * (2 * Real.pi) + (b % N : ℕ) * θ := by
      rw [hdb]; simp only [θ]; field_simp
    rw [ha', hb', hab]
    constructor
    · rw [Real.cos_add, Real.cos_add, Real.cos_nat_mul_two_pi, sin_nat_mul_two_pi,
          Real.cos_nat_mul_two_pi, sin_nat_mul_two_pi]
    · rw [Real.sin_add, Real.sin_add, Real.cos_nat_mul_two_pi, sin_nat_mul_two_pi,
          Real.cos_nat_mul_two_pi, sin_nat_mul_two_pi]
  have hmod_x : (g ^ 3 * x) % N = x % N := by
    calc (g ^ 3 * x) % N = ((g ^ 3 % N) * (x % N)) % N := Nat.mul_mod _ _ _
      _ = ((1 % N) * (x % N)) % N := by rw [hg3]
      _ = (1 * x) % N := (Nat.mul_mod 1 x N).symm
      _ = x % N := by rw [one_mul]
  have hcs := hcs_mod (g ^ 3 * x) x hmod_x
  ext ⟨p, a⟩
  simp only [Matrix.mulVec, dotProduct, Rm6_cycle, Matrix.of_apply]
  have hpick :
      ∑ y : Idx6, (if y = (p + 1, a) then (1 : ℝ) else 0) * q6 ang x y = q6 ang x (p + 1, a) := by
    have hr : ∀ y : Idx6,
        (if y = (p + 1, a) then (1 : ℝ) else 0) * q6 ang x y =
        if y = (p + 1, a) then q6 ang x (p + 1, a) else 0 := by
      intro y; by_cases hy : y = (p + 1, a) <;> simp [hy]
    simp only [hr, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hpick]
  fin_cases p
  · change q6 ang x (1, a) = q6 ang (g * x) (0, a)
    have he : (x : ℝ) * ang 1 = ((g * x : ℕ) : ℝ) * ang 0 := by simp [ang]; ring
    simp only [q6, he]
  · change q6 ang x (2, a) = q6 ang (g * x) (1, a)
    have he : (x : ℝ) * ang 2 = ((g * x : ℕ) : ℝ) * ang 1 := by simp [ang]; ring
    simp only [q6, he]
  · change q6 ang x (0, a) = q6 ang (g * x) (2, a)
    have hL : (x : ℝ) * ang 0 = (x : ℝ) * θ := by simp [ang]
    have hR : ((g * x : ℕ) : ℝ) * ang 2 = ((g ^ 3 * x : ℕ) : ℝ) * θ := by
      simp [ang]; ring
    simp only [q6, hL, hR, hcs.1, hcs.2]

/-- **COMPOSITE CRT & DETERMINANT LIFTING THEOREM.**
The block direct sum `Matrix.fromBlocks A 0 0 B` of two orthogonal matrices is orthogonal
with `det = det A * det B`. -/
theorem block_diag_ortho_and_det {m n : ℕ}
    (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) :
    (Matrix.fromBlocks A 0 0 B)ᵀ * Matrix.fromBlocks A 0 0 B = 1 ∧
    (Matrix.fromBlocks A 0 0 B).det = A.det * B.det := by
  constructor
  · rw [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply]
    simp [hA, hB, Matrix.fromBlocks_one]
  · exact Matrix.det_fromBlocks_zero₂₁ A 0 B

/-- Two `det = -1` factor representations (e.g., `Z_3` in `O⁻(2)` and `Z_5` in `O⁻(4)` for `Z_15`,
or lifting any `O⁻(d)` irrep via `A ⊕ (-1)`) combine directly into connected `SO`. -/
theorem crt_neg_det_lifts_to_SO {m n : ℕ}
    (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (hA : A.det = -1) (hB : B.det = -1) :
    (Matrix.fromBlocks A 0 0 B).det = 1 := by
  rw [Matrix.det_fromBlocks_zero₂₁, hA, hB]
  norm_num

/-! ## Section 3: Exact Cayley Orthogonality, 3-Sector Free Coherence Capital Ascent & CLR Death Line -/

/-- **EXACT CAYLEY RETRACTION ORTHOGONALITY.**
For any skew-symmetric generator `Ωᵀ = -Ω` and step `α : ℝ` with `I - α Ω` invertible,
the Cayley update `C = (I - α Ω)⁻¹ (I + α Ω)` is EXACTLY orthogonal (`Cᵀ * C = 1`). -/
theorem cayley_is_orthogonal {D : ℕ} (Ω : Matrix (Fin D) (Fin D) ℝ) (α : ℝ)
    (hskew : Ωᵀ = -Ω) (hu : IsUnit (1 - α • Ω)) :
    let C := (1 - α • Ω)⁻¹ * (1 + α • Ω)
    Cᵀ * C = 1 := by
  intro C
  have h1 : (1 - α • Ω) * (1 - α • Ω)⁻¹ = 1 :=
    Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp hu)
  have h2 : (1 - α • Ω)⁻¹ * (1 - α • Ω) = 1 :=
    Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).mp hu)
  have hcomm_p : (1 + α • Ω) * (1 - α • Ω) = (1 - α • Ω) * (1 + α • Ω) := by
    simp only [sub_eq_add_neg, mul_add, add_mul, mul_neg, neg_mul, one_mul, mul_one,
      Matrix.smul_mul, Matrix.mul_smul]
    abel
  have hcomm_inv : (1 - α • Ω)⁻¹ * (1 + α • Ω) = (1 + α • Ω) * (1 - α • Ω)⁻¹ := by
    calc (1 - α • Ω)⁻¹ * (1 + α • Ω)
        = (1 - α • Ω)⁻¹ * (1 + α • Ω) * ((1 - α • Ω) * (1 - α • Ω)⁻¹) := by rw [h1, mul_one]
      _ = (1 - α • Ω)⁻¹ * ((1 + α • Ω) * (1 - α • Ω)) * (1 - α • Ω)⁻¹ := by simp [Matrix.mul_assoc]
      _ = (1 - α • Ω)⁻¹ * ((1 - α • Ω) * (1 + α • Ω)) * (1 - α • Ω)⁻¹ := by rw [hcomm_p]
      _ = ((1 - α • Ω)⁻¹ * (1 - α • Ω)) * (1 + α • Ω) * (1 - α • Ω)⁻¹ := by simp [Matrix.mul_assoc]
      _ = (1 + α • Ω) * (1 - α • Ω)⁻¹ := by rw [h2, one_mul]
  have htr_sub : (1 - α • Ω)ᵀ = 1 + α • Ω := by
    simp [Matrix.transpose_sub, Matrix.transpose_smul, hskew, sub_neg_eq_add]
  have htr_add : (1 + α • Ω)ᵀ = 1 - α • Ω := by
    simp [Matrix.transpose_add, Matrix.transpose_smul, hskew, sub_eq_add_neg]
  have htr_inv : ((1 - α • Ω)⁻¹)ᵀ = (1 + α • Ω)⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, htr_sub]
  have hu_add : IsUnit (1 + α • Ω).det := by
    rw [← htr_sub, Matrix.det_transpose]
    exact (Matrix.isUnit_iff_isUnit_det _).mp hu
  have h_add_inv : (1 + α • Ω)⁻¹ * (1 + α • Ω) = 1 := Matrix.nonsing_inv_mul _ hu_add
  calc Cᵀ * C
      = ((1 - α • Ω)⁻¹ * (1 + α • Ω))ᵀ * ((1 - α • Ω)⁻¹ * (1 + α • Ω)) := rfl
    _ = ((1 + α • Ω)ᵀ * ((1 - α • Ω)⁻¹)ᵀ) * ((1 - α • Ω)⁻¹ * (1 + α • Ω)) := by
          rw [Matrix.transpose_mul]
    _ = ((1 - α • Ω) * (1 + α • Ω)⁻¹) * ((1 + α • Ω) * (1 - α • Ω)⁻¹) := by
          rw [htr_add, htr_inv, hcomm_inv]
    _ = (1 - α • Ω) * ((1 + α • Ω)⁻¹ * (1 + α • Ω)) * (1 - α • Ω)⁻¹ := by
          simp [Matrix.mul_assoc]
    _ = (1 - α • Ω) * (1 - α • Ω)⁻¹ := by rw [h_add_inv, mul_one]
    _ = 1 := h1

/-- Euclidean inner product on `ℝ^D`. -/
def vdot {D : ℕ} (x y : Fin D → ℝ) : ℝ := ∑ d : Fin D, x d * y d

/-- Squared Euclidean norm on `ℝ^D`. -/
def vnormSq {D : ℕ} (x : Fin D → ℝ) : ℝ := vdot x x

theorem vnormSq_nonneg {D : ℕ} (x : Fin D → ℝ) : 0 ≤ vnormSq x := by
  unfold vnormSq vdot
  exact Finset.sum_nonneg fun d _ => mul_self_nonneg (x d)

/-- Matrix Frobenius squared norm `∑ i, ∑ j, A i j ^ 2`. -/
def frobSq {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ i : Fin D, ∑ j : Fin D, (A i j) ^ 2

theorem frobSq_nonneg {D : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) : 0 ≤ frobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Skew-symmetric Riemannian gauge velocity `Ω = ½(M Rᵀ − R Mᵀ)` for cross-covariance `M`. -/
noncomputable def gaugeSkew {D : ℕ} (M R : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  (1 / 2 : ℝ) • (M * Rᵀ - R * Mᵀ)

theorem gaugeSkew_skew {D : ℕ} (M R : Matrix (Fin D) (Fin D) ℝ) :
    (gaugeSkew M R)ᵀ = -(gaugeSkew M R) := by
  ext i j
  simp only [gaugeSkew, Matrix.transpose_apply, Matrix.neg_apply, Matrix.smul_apply,
    Matrix.sub_apply, Matrix.mul_apply, smul_eq_mul]
  have h1 : ∑ x : Fin D, M j x * R i x = ∑ x : Fin D, R i x * M j x :=
    Finset.sum_congr rfl fun x _ => mul_comm _ _
  have h2 : ∑ x : Fin D, R j x * M i x = ∑ x : Fin D, M i x * R j x :=
    Finset.sum_congr rfl fun x _ => mul_comm _ _
  rw [h1, h2]
  ring

/-- **ORTHOGONALITY CONSERVATION ALONG CONTINUOUS GAUGE FLOW.**
Along any smooth matrix curve satisfying `R'(t) = (η • Ω) * R(t)` with `Ωᵀ = -Ω`,
the derivative of every entry of `R(t)ᵀ * R(t)` vanishes identically (`= 0`). -/
theorem ortho_flow_preserves_orthogonality {D : ℕ}
    (R : ℝ → Matrix (Fin D) (Fin D) ℝ) (Ω : Matrix (Fin D) (Fin D) ℝ) (η t : ℝ)
    (hskew : Ωᵀ = -Ω)
    (hR : ∀ i j, HasDerivAt (fun s => R s i j) (((η • Ω) * R t) i j) t)
    (a b : Fin D) :
    HasDerivAt (fun s => ((R s)ᵀ * R s) a b) 0 t := by
  have hterm : ∀ k : Fin D,
      HasDerivAt (fun s => R s k a * R s k b)
        ((((η • Ω) * R t) k a) * R t k b + R t k a * (((η • Ω) * R t) k b)) t :=
    fun k => (hR k a).mul (hR k b)
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun k _ => hterm k)
  have hzero :
      ∑ k : Fin D, ((((η • Ω) * R t) k a) * R t k b + R t k a * (((η • Ω) * R t) k b)) = 0 := by
    have h1 : ∀ k l : Fin D, Ω l k = -Ω k l := by
      intro k l
      have := congrFun (congrFun hskew k) l
      simpa using this
    simp only [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul, Finset.mul_sum,
      Finset.sum_add_distrib]
    have hswap :
        ∑ x : Fin D, ∑ y : Fin D, R t x a * (η * Ω x y * R t y b) =
        -(∑ x : Fin D, ∑ y : Fin D, η * Ω x y * R t y a * R t x b) := by
      rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun y _ => ?_
      rw [h1 x y]
      ring
    rw [hswap]
    ring
  rw [hzero] at hsum
  simpa [Matrix.mul_apply] using hsum

/-- **EXACT RIEMANNIAN GAUGE ALIGNMENT ASCENT ON `SO(D)`.**
For any cross-covariance matrix `M` and orthogonal flow `R'(t) = (η • gaugeSkew M (R t)) * R t`,
the derivative of `Tr(R(t)ᵀ * M)` equals `η * ‖gaugeSkew M (R t)‖_F² ≥ 0`. -/
theorem gauge_trace_ascent {D : ℕ}
    (R : ℝ → Matrix (Fin D) (Fin D) ℝ) (M : Matrix (Fin D) (Fin D) ℝ) (η t : ℝ)
    (hR : ∀ i j, HasDerivAt (fun s => R s i j) (((η • gaugeSkew M (R t)) * R t) i j) t) :
    HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s i j * M i j)
      (η * frobSq (gaugeSkew M (R t))) t := by
  have hderiv :
      HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s i j * M i j)
        (∑ i : Fin D, ∑ j : Fin D, (((η • gaugeSkew M (R t)) * R t) i j) * M i j) t := by
    refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
    exact (hR i j).mul_const (M i j)
  have halg :
      ∑ i : Fin D, ∑ j : Fin D, (((η • gaugeSkew M (R t)) * R t) i j) * M i j =
      η * frobSq (gaugeSkew M (R t)) := by
    set Ω := gaugeSkew M (R t)
    set A := M * (R t)ᵀ
    have hΩ : ∀ i k, Ω i k = (1 / 2 : ℝ) * (A i k - A k i) := by
      intro i k
      simp only [Ω, A, gaugeSkew, Matrix.smul_apply, Matrix.sub_apply, Matrix.mul_apply,
        Matrix.transpose_apply, smul_eq_mul]
      have hcomm : ∑ x : Fin D, R t i x * M k x = ∑ x : Fin D, M k x * R t i x :=
        Finset.sum_congr rfl fun x _ => mul_comm _ _
      rw [hcomm]
    have hskew : ∀ i k, Ω k i = -Ω i k := by
      intro i k; rw [hΩ i k, hΩ k i]; ring
    have hLHS :
        ∑ i : Fin D, ∑ j : Fin D, (((η • Ω) * R t) i j) * M i j =
        η * ∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      have hswap :
          ∑ j : Fin D, (((η • Ω) * R t) i j) * M i j =
          ∑ k : Fin D, ∑ j : Fin D, (η * Ω i k) * (M i j * R t k j) := by
        calc ∑ j : Fin D, (((η • Ω) * R t) i j) * M i j
            = ∑ j : Fin D, ∑ k : Fin D, (η * Ω i k) * (M i j * R t k j) := by
                refine Finset.sum_congr rfl fun j _ => ?_
                simp only [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul]
                refine Finset.sum_congr rfl fun k _ => by ring
          _ = ∑ k : Fin D, ∑ j : Fin D, (η * Ω i k) * (M i j * R t k j) := Finset.sum_comm
      rw [hswap]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [A, Matrix.mul_apply, Matrix.transpose_apply, ← Finset.mul_sum]
      ring
    have hsym :
        ∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k = frobSq Ω := by
      have hdouble :
          2 * (∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k) = 2 * frobSq Ω := by
        have hswap :
            ∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k =
            ∑ i : Fin D, ∑ k : Fin D, (-Ω i k) * A k i := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
          rw [hskew i k]
        calc 2 * (∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k)
            = (∑ i : Fin D, ∑ k : Fin D, Ω i k * A i k) +
              (∑ i : Fin D, ∑ k : Fin D, (-Ω i k) * A k i) := by
                conv_lhs => rw [two_mul]; arg 2; rw [hswap]
          _ = ∑ i : Fin D, ∑ k : Fin D, Ω i k * (A i k - A k i) := by
                simp only [← Finset.sum_add_distrib]
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
          _ = 2 * frobSq Ω := by
                simp only [frobSq, Finset.mul_sum]
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
                have h2 : A i k - A k i = 2 * Ω i k := by linarith [hΩ i k]
                rw [h2]
                ring
      linarith
    rw [hLHS, hsym]
  rw [halg] at hderiv
  exact hderiv

/-- Directed arithmetic edge between anonymous sites `src → dst` with operation type `op`. -/
structure ArithEdge (N M_op : ℕ) where
  op : Fin M_op
  src : Fin N
  dst : Fin N

/-- Weighted cross-covariance matrix `M_a = ∑_{e : op(e)=a} K_e · q_{dst(e)} q_{src(e)}ᵀ`. -/
def opCrossCov {N D M_op E : ℕ} (edges : Fin E → ArithEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (K : Fin E → ℝ) (a : Fin M_op) : Matrix (Fin D) (Fin D) ℝ :=
  Matrix.of fun i j =>
    ∑ e : Fin E, if (edges e).op = a then K e * Q (edges e).dst i * Q (edges e).src j else 0

/-- Gauge-twisted edge alignment `c_e = ⟨q_{dst(e)}, R_{op(e)} q_{src(e)}⟩`. -/
def edgeAlign {N D M_op E : ℕ} (edges : Fin E → ArithEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ) (e : Fin E) : ℝ :=
  vdot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)

/-- Exact Euclidean gradient of total Free Coherence Capital w.r.t. site spin `Q i`. -/
def siteGrad {N D M_op E : ℕ} (edges : Fin E → ArithEdge N M_op) (γ₁ γ₂ : ℝ)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ) (K : Fin E → ℝ)
    (i : Fin N) (d : Fin D) : ℝ :=
  (∑ e : Fin E, if (edges e).dst = i then K e * (R (edges e).op *ᵥ Q (edges e).src) d else 0) +
  (∑ e : Fin E, if (edges e).src = i then K e * ((R (edges e).op)ᵀ *ᵥ Q (edges e).dst) d else 0) -
  γ₁ * (∑ j : Fin N, Q j d) -
  γ₂ * (∑ j : Fin N, vdot (Q i) (Q j) * Q j d)

/-- Sphere-tangent projection `P_q(g) = g − ⟨q, g⟩ q`. -/
def tangProj {D : ℕ} (q g : Fin D → ℝ) : Fin D → ℝ :=
  fun d => g d - vdot q g * q d

theorem dot_eq_normSq_tangProj {D : ℕ} (q g : Fin D → ℝ) (hq : vnormSq q = 1) :
    vdot g (tangProj q g) = vnormSq (tangProj q g) := by
  set c := vdot q g
  have h1 : vdot g (tangProj q g) = vnormSq g - c ^ 2 := by
    have hsplit : vdot g (tangProj q g) = vnormSq g - ∑ d : Fin D, g d * (c * q d) := by
      change (∑ d : Fin D, g d * (g d - c * q d)) = (∑ d : Fin D, g d * g d) - ∑ d : Fin D, g d * (c * q d)
      simp only [mul_sub, Finset.sum_sub_distrib]
    have hs : ∑ d : Fin D, g d * (c * q d) = c ^ 2 := by
      calc ∑ d : Fin D, g d * (c * q d)
          = c * ∑ d : Fin D, q d * g d := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun d _ => by ring
        _ = c ^ 2 := by change c * c = c ^ 2; ring
    rw [hsplit, hs]
  have h2 : vnormSq (tangProj q g) = vnormSq g - c ^ 2 := by
    have hexp :
        vnormSq (tangProj q g) =
        vnormSq g - 2 * c * c + c ^ 2 * vnormSq q := by
      change (∑ d : Fin D, (g d - c * q d) * (g d - c * q d)) =
        (∑ d : Fin D, g d * g d) - 2 * c * (∑ d : Fin D, q d * g d) + c ^ 2 * (∑ d : Fin D, q d * q d)
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun d _ => by ring
    rw [hexp, hq]
    ring
  rw [h1, h2]

/-- **UNIFIED 3-SECTOR LIVING GAUGE FREE COHERENCE CAPITAL**
`F(Q, R, K) = ∑_e K_e ⟨q_{dst}, R_{op} q_{src}⟩ − ∑_e clrCost r K_e − (γ₁/2)‖∑ q_i‖² − (γ₂/4)∑_{i,j}⟨q_i,q_j⟩²`. -/
noncomputable def livingGaugeCapital {N D M_op E : ℕ} (edges : Fin E → ArithEdge N M_op)
    (r γ₁ γ₂ : ℝ) (Q : Fin N → Fin D → ℝ)
    (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ) (K : Fin E → ℝ) : ℝ :=
  (∑ e : Fin E, K e * edgeAlign edges Q R e) -
  (∑ e : Fin E, clrCost r (K e)) -
  (γ₁ / 2) * vnormSq (fun d => ∑ i : Fin N, Q i d) -
  (γ₂ / 4) * ∑ i : Fin N, ∑ j : Fin N, (vdot (Q i) (Q j)) ^ 2

/-- **HEADLINE THEOREM — UNIFIED 3-SECTOR (`Space Q + Gauge R + Foundation CLR K`) ASCENT.**
Along any smooth coupled trajectory `(Q(t), R(t), K(t))` on the unit sphere `S^(D-1)` with
projected site gradient ascent, Riemannian `SO(D)` gauge gradient ascent, and Foundation's
bulk CLR bond plasticity (`K > 0`, `r > 0`, `η_R ≥ 0`, `η_K ≥ 0`), Free Coherence Capital
ascends monotonically with exact 3-sector dissipation identity:
`dF/dt = ∑_i ‖q̇_i‖² + ∑_a η_R ‖Ω_a‖_F² + ∑_e η_K R₀(K_e) (U'_r(K_e) − c_e)² ≥ 0`. -/
theorem unified_space_gauge_clr_ascent {N D M_op E : ℕ}
    (edges : Fin E → ArithEdge N M_op) (r γ₁ γ₂ η_R η_K t : ℝ)
    (hr : 0 < r) (hηR : 0 ≤ η_R) (hηK : 0 ≤ η_K)
    (Q : ℝ → Fin N → Fin D → ℝ)
    (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (K : ℝ → Fin E → ℝ)
    (hunit : ∀ i, vnormSq (Q t i) = 1)
    (hKpos : ∀ e, 0 < K t e)
    (hQ : ∀ i d, HasDerivAt (fun s => Q s i d)
      (tangProj (Q t i) (siteGrad edges γ₁ γ₂ (Q t) (R t) (K t) i) d) t)
    (hR : ∀ a i j, HasDerivAt (fun s => R s a i j)
      (((η_R • gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)) * R t a) i j) t)
    (hK : ∀ e, HasDerivAt (fun s => K s e)
      (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t) :
    let vQ := fun i => tangProj (Q t i) (siteGrad edges γ₁ γ₂ (Q t) (R t) (K t) i)
    let Ω := fun a => gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)
    HasDerivAt (fun s => livingGaugeCapital edges r γ₁ γ₂ (Q s) (R s) (K s))
      ((∑ i : Fin N, vnormSq (vQ i)) +
       (∑ a : Fin M_op, η_R * frobSq (Ω a)) +
       (∑ e : Fin E, clrMobility η_K (K t e) *
         (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2)) t ∧
    0 ≤ (∑ i : Fin N, vnormSq (vQ i)) +
        (∑ a : Fin M_op, η_R * frobSq (Ω a)) +
        (∑ e : Fin E, clrMobility η_K (K t e) *
          (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2) := by
  intro vQ Ω
  -- 1. Derivative of edge alignments ∑_e K_e c_e
  have hAlign_e : ∀ e : Fin E,
      HasDerivAt (fun s => K s e * edgeAlign edges (Q s) (R s) e)
        (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
         K t e * (∑ d : Fin D, ∑ l : Fin D,
           (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
            Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l))) t := by
    intro e
    have hc : HasDerivAt (fun s => edgeAlign edges (Q s) (R s) e)
        (∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) t := by
      have hterm : ∀ d l : Fin D,
          HasDerivAt (fun s => Q s (edges e).dst d * R s (edges e).op d l * Q s (edges e).src l)
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) t := by
        intro d l
        have h12 := (hQ (edges e).dst d).mul (hR (edges e).op d l)
        have h123 := h12.mul (hQ (edges e).src l)
        convert h123 using 1
        simp only [Pi.mul_apply, vQ, Ω]
        ring
      have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun d _ =>
        HasDerivAt.fun_sum (u := Finset.univ) fun l _ => hterm d l
      have heq : (fun s => edgeAlign edges (Q s) (R s) e) =
          (fun s => ∑ d : Fin D, ∑ l : Fin D, Q s (edges e).dst d * R s (edges e).op d l * Q s (edges e).src l) := by
        funext s
        simp only [edgeAlign, vdot, Matrix.mulVec, dotProduct, Finset.mul_sum]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      rw [heq]
      exact hsum
    exact (hK e).mul hc
  have hAlign := HasDerivAt.fun_sum (u := Finset.univ) fun e _ => hAlign_e e

  -- 2. Derivative of Foundation maintenance cost ∑_e clrCost r (K_e)
  have hMaint : HasDerivAt (fun s => ∑ e : Fin E, clrCost r (K s e))
      (∑ e : Fin E, clrCostSlope r (K t e) *
        clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t := by
    refine HasDerivAt.fun_sum fun e _ => ?_
    exact (clrCost_hasDerivAt r (K t e) (hKpos e)).comp t (hK e)

  -- 3. Derivative of dipole centering (γ₁/2) ‖∑_i Q_i‖²
  have hDip : HasDerivAt (fun s => (γ₁ / 2) * vnormSq (fun d => ∑ i : Fin N, Q s i d))
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) t := by
    have hsum_d : ∀ d : Fin D,
        HasDerivAt (fun s => ∑ i : Fin N, Q s i d) (∑ i : Fin N, vQ i d) t :=
      fun d => HasDerivAt.fun_sum fun i _ => hQ i d
    have hsq : ∀ d : Fin D,
        HasDerivAt (fun s => (∑ i : Fin N, Q s i d) * (∑ i : Fin N, Q s i d))
          (2 * (∑ j : Fin N, Q t j d) * (∑ i : Fin N, vQ i d)) t := by
      intro d
      convert (hsum_d d).mul (hsum_d d) using 1
      ring
    have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun d _ => hsq d).const_mul (γ₁ / 2)
    convert htot using 1
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    simp only [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

  -- 4. Derivative of Nematic Lohe quartic repulsion (γ₂/4) ∑_{i,j} ⟨Q_i, Q_j⟩²
  have hNem : HasDerivAt (fun s => (γ₂ / 4) * ∑ i : Fin N, ∑ j : Fin N, (vdot (Q s i) (Q s j)) ^ 2)
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) t := by
    have hdot : ∀ i j : Fin N,
        HasDerivAt (fun s => vdot (Q s i) (Q s j))
          (∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t :=
      fun i j => HasDerivAt.fun_sum fun d _ => (hQ i d).mul (hQ j d)
    have hsq : ∀ i j : Fin N,
        HasDerivAt (fun s => (vdot (Q s i) (Q s j)) ^ 2)
          (2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)) t := by
      intro i j
      have h := (hdot i j).pow 2
      convert h using 1
      ring
    have htot := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
      HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hsq i j).const_mul (γ₂ / 4)
    convert htot using 1
    symm
    have hsym :
        ∑ i : Fin N, ∑ j : Fin N,
          vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
        2 * ∑ i : Fin N, ∑ d : Fin D, (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by
      have hsplit :
          ∑ i : Fin N, ∑ j : Fin N,
            vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
          (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * vQ i d * Q t j d) +
          (∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * Q t i d * vQ j d) := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun d _ => by ring
      have hcomm_dot : ∀ i j : Fin N, vdot (Q t i) (Q t j) = vdot (Q t j) (Q t i) := by
        intro i j; simp only [vdot]; refine Finset.sum_congr rfl fun d _ => mul_comm _ _
      have h2nd :
          ∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * Q t i d * vQ j d =
          ∑ i : Fin N, ∑ j : Fin N, ∑ d : Fin D, vdot (Q t i) (Q t j) * vQ i d * Q t j d := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun d _ => by rw [hcomm_dot j i]; ring
      rw [hsplit, h2nd, ← two_mul]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => by ring
    calc (γ₂ / 4) * ∑ i : Fin N, ∑ j : Fin N,
            2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d)
        = (γ₂ / 2) * ∑ i : Fin N, ∑ j : Fin N,
            vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) := by
            have h2 : ∑ i : Fin N, ∑ j : Fin N,
                2 * vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) =
              2 * ∑ i : Fin N, ∑ j : Fin N,
                vdot (Q t i) (Q t j) * ∑ d : Fin D, (vQ i d * Q t j d + Q t i d * vQ j d) := by
              simp only [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ =>
                Finset.sum_congr rfl fun j _ => by ring
            rw [h2]; ring
      _ = (γ₂ / 2) * (2 * ∑ i : Fin N, ∑ d : Fin D,
            (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) := by rw [hsym]
      _ = ∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by
            have hcancel : (γ₂ / 2) * (2 * ∑ i : Fin N, ∑ d : Fin D,
                (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) =
              γ₂ * ∑ i : Fin N, ∑ d : Fin D,
                (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d := by ring
            rw [hcancel]
            simp only [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun d _ =>
              Finset.sum_congr rfl fun j _ => by ring

  -- 5. Combine all four derivatives and match the exact 3-sector sum of squares
  have hF := ((hAlign.sub hMaint).sub hDip).sub hNem
  have hSite_part :
      (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
         (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) -
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) =
      ∑ i : Fin N, vnormSq (vQ i) := by
    have hdst :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l =
        ∑ i : Fin N, ∑ d : Fin D,
          (∑ e : Fin E, if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D, vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l =
          ∑ i : Fin N, ∑ d : Fin D,
            (if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d := by
        intro e
        have hite :
            ∑ i : Fin N, ∑ d : Fin D,
              (if (edges e).dst = i then K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d else 0) * vQ i d =
            ∑ d : Fin D, K t e * (R t (edges e).op *ᵥ Q t (edges e).src) d * vQ (edges e).dst d := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun d _ => ?_
          simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite]
        simp only [Matrix.mulVec, dotProduct, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => by rw [Finset.sum_mul]
    have hsrc :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l =
        ∑ i : Fin N, ∑ d : Fin D,
          (∑ e : Fin E, if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) d else 0) * vQ i d := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D, Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l =
          ∑ i : Fin N, ∑ l : Fin D,
            (if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l else 0) * vQ i l := by
        intro e
        have hite :
            ∑ i : Fin N, ∑ l : Fin D,
              (if (edges e).src = i then K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l else 0) * vQ i l =
            ∑ l : Fin D, K t e * ((R t (edges e).op)ᵀ *ᵥ Q t (edges e).dst) l * vQ (edges e).src l := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => ?_
          simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite]
        rw [Finset.sum_comm]
        simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun d _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => by rw [Finset.sum_mul]
    have hsplit :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) =
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) := by
      simp only [Finset.sum_add_distrib, mul_add]
    rw [hsplit, hdst, hsrc]
    calc _ = ∑ i : Fin N, vdot (siteGrad edges γ₁ γ₂ (Q t) (R t) (K t) i) (vQ i) := by
            simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [vdot, siteGrad]
            refine Finset.sum_congr rfl fun d _ => by ring
      _ = ∑ i : Fin N, vnormSq (vQ i) :=
            Finset.sum_congr rfl fun i _ =>
              dot_eq_normSq_tangProj (Q t i) (siteGrad edges γ₁ γ₂ (Q t) (R t) (K t) i) (hunit i)

  have hGauge_part :
      ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
        Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
      ∑ a : Fin M_op, η_R * frobSq (Ω a) := by
    have hgroup :
        ∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
        ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
          (((η_R • Ω a) * R t a) d l) * opCrossCov edges (Q t) (K t) a d l := by
      have h1 : ∀ e : Fin E,
          K t e * ∑ d : Fin D, ∑ l : Fin D,
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l =
          ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
            (((η_R • Ω a) * R t a) d l) *
              (if (edges e).op = a then K t e * Q t (edges e).dst d * Q t (edges e).src l else 0) := by
        intro e
        have hite :
            ∑ a : Fin M_op, ∑ d : Fin D, ∑ l : Fin D,
              (((η_R • Ω a) * R t a) d l) *
                (if (edges e).op = a then K t e * Q t (edges e).dst d * Q t (edges e).src l else 0) =
            ∑ d : Fin D, ∑ l : Fin D,
              (((η_R • Ω (edges e).op) * R t (edges e).op) d l) *
                (K t e * Q t (edges e).dst d * Q t (edges e).src l) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun d _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => ?_
          simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        rw [hite]
        simp only [Finset.mul_sum]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [opCrossCov, Matrix.of_apply, Finset.mul_sum]
    rw [hgroup]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hgt := gauge_trace_ascent (fun s => R s a) (opCrossCov edges (Q t) (K t) a) η_R t (hR a)
    have hdir : HasDerivAt (fun s => ∑ i : Fin D, ∑ j : Fin D, R s a i j * opCrossCov edges (Q t) (K t) a i j)
        (∑ i : Fin D, ∑ j : Fin D, (((η_R • Ω a) * R t a) i j) * opCrossCov edges (Q t) (K t) a i j) t :=
      HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (hR a i j).mul_const _
    exact hdir.unique hgt

  have hCLR_part :
      (∑ e : Fin E, clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e) -
      (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) =
      ∑ e : Fin E, clrMobility η_K (K t e) * (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [clrDrift_eq_mobility_form η_K r (edgeAlign edges (Q t) (R t) e) (K t e) (hKpos e) hr.ne']
    ring

  have htotal_eq :
      (∑ e : Fin E,
        (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
         K t e * ∑ d : Fin D, ∑ l : Fin D,
           (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
            Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l))) -
      (∑ e : Fin E, clrCostSlope r (K t e) * clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) -
      (∑ i : Fin N, ∑ d : Fin D, γ₁ * (∑ j : Fin N, Q t j d) * vQ i d) -
      (∑ i : Fin N, ∑ d : Fin D, γ₂ * (∑ j : Fin N, vdot (Q t i) (Q t j) * Q t j d) * vQ i d) =
      (∑ i : Fin N, vnormSq (vQ i)) +
      (∑ a : Fin M_op, η_R * frobSq (Ω a)) +
      (∑ e : Fin E, clrMobility η_K (K t e) * (clrCostSlope r (K t e) - edgeAlign edges (Q t) (R t) e) ^ 2) := by
    have hsplit3 :
        ∑ e : Fin E,
          (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e +
           K t e * ∑ d : Fin D, ∑ l : Fin D,
             (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
              Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
              Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) =
        (∑ e : Fin E, clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e) * edgeAlign edges (Q t) (R t) e) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
           Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) +
        (∑ e : Fin E, K t e * ∑ d : Fin D, ∑ l : Fin D,
          Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l) := by
      simp only [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have hinner :
          ∑ d : Fin D, ∑ l : Fin D,
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l) =
          (∑ d : Fin D, ∑ l : Fin D,
            (vQ (edges e).dst d * R t (edges e).op d l * Q t (edges e).src l +
             Q t (edges e).dst d * R t (edges e).op d l * vQ (edges e).src l)) +
          (∑ d : Fin D, ∑ l : Fin D,
            Q t (edges e).dst d * (((η_R • Ω (edges e).op) * R t (edges e).op) d l) * Q t (edges e).src l) := by
        simp only [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun l _ => by ring
      rw [hinner]
      ring
    rw [hsplit3]
    linarith [hSite_part, hGauge_part, hCLR_part]

  rw [htotal_eq] at hF
  refine ⟨hF, ?_⟩
  apply add_nonneg
  · apply add_nonneg
    · exact Finset.sum_nonneg fun i _ => vnormSq_nonneg (vQ i)
    · exact Finset.sum_nonneg fun a _ => mul_nonneg hηR (frobSq_nonneg (Ω a))
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (clrMobility_nonneg η_K (K t e) hηK (hKpos e)) (sq_nonneg _)

/-- **INSTANTANEOUS LIE-PRUNING BELOW FOUNDATION'S `4/r` DEATH LINE.**
Direct corollary of `Foundation.Rung0.SettledLattice.clrDrift_neg_of_le_four_div`: any
corrupted arithmetic edge whose current gauge-twisted alignment satisfies `c_e ≤ 4/r`
experiences strictly negative CLR bond velocity (`K̇_e < 0`) at every positive `K_e > 0`. -/
theorem lie_pruning_below_death_line {η r c k : ℝ}
    (hη : 0 < η) (hr : 0 < r) (hc : c ≤ 4 / r) (hk : 0 < k) :
    clrDrift η r c k < 0 :=
  clrDrift_neg_of_le_four_div hη hr hc hk

/-- **EXACT TRUTH-SURVIVAL BIFURCATION AT `c > 4/r`.**
Direct corollary of `Foundation.Rung0.SettledLattice.clr_resting_existsUnique_iff`: a positive
resting bond strength `K* > 0` exists (and is unique) under Foundation CLR if and only if
the gauge-twisted alignment lies strictly above `4/r`. -/
theorem truth_resting_above_death_line {η r c : ℝ} (hη : 0 < η) (hr : 0 < r) :
    (∃! k, 0 < k ∧ clrDrift η r c k = 0) ↔ 4 / r < c :=
  clr_resting_existsUnique_iff hη hr

end Platonic.ArithClash
