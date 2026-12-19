# R-X15 Lean 4 Formal Proof Packet — `PrimeCyclotomicHorizon.lean`

**Evidence Tier:** `PROVEN (Lean 4)` under stated conditional premises (`14` declarations: `11` theorems + `3` lemmas, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified under both `python3 -B` and `python3 -B -O`).  
**Pinned Foundation Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`).

## Proved Theorems & Exact Scope

1. **Multiplicative Ramanujan–Cyclotomic Tensor-Product Sphere (`S^{φ(N)-1}`):**
   - `prime_simplex_gram_eq_primeChar`: Constructive `(p - 1)`-dimensional real prime simplex achieving exact inner product `1` when `p ∣ (y - x)` and `-1 / (p - 1)` when `p ∤ (y - x)`.
   - `ramanujan_cyclotomic_tensor_realization_and_exact_gram`: Tensor product over any finite family of primes `p : Fin k → ℕ` in dimension `∏_j (p_j - 1)` (which equals Euler's totient `φ(N)` whenever the primes are pairwise distinct / `List.Nodup`, as in the strictly increasing theorem below) achieves unit norms and exact multiplicative Möbius–Euler / Ramanujan-sum Gram inner product `(-1)^{|S|} / ∏_{j ∈ S} (p_j - 1)` (`S = {j | p_j ∤ (y - x)}`).
   - `ramanujan_universal_crowding_ceiling_and_attainment`: For any `k ≥ 2` strictly increasing primes `p_0 < p_1 < … < p_{k-1}`, every distinct pair satisfies the **prime-count-independent** ceiling `≤ 1 / ((p_0 - 1)(p_1 - 1)) ≤ 1/2`, with exact attainment at `d₀ = ∏_{j ≥ 2} p_j`.
   - `ramanujan_exact_values_z70_z105_z210`: Verified exact ceilings `1/4` (`Z_70`, `φ = 24`), `1/8` (`Z_105`, `φ = 48`), and `1/2` (`Z_210`, `φ = 48`).
2. **Automatic Orientation-Free `SO(φ(N))` Kronecker Theorem (`kronecker_even_orthogonal_automatic_so`):**
   - For any `A ∈ O(2r)`, `B ∈ O(2s)`, and `C ∈ O(m)`, both `A ⊗_K B` and `C ⊗_K (A ⊗_K B)` are automatically orthogonal with **`det = +1`** (unconditionally, even if `det A = -1`, `det B = -1`, or `det C = -1`) and preserve exact tensor vector transport — eliminating the parity-axis requirement whenever `N` has `≥ 2` distinct odd prime factors.
3. **Composite Cyclotomic Witness & `β = 12` Horizon Breakthrough on 4-Prime Primorial `Z_210`:**
   - `composite_cyclotomic_z30_oplus_z70_witness_for_z210`: The `32D` weighted sum `(8/21) G_{30} + (13/21) G_{70}` achieves unit norm and exact off-diagonal ceiling `3/7 ≈ 0.4286 < 1/2 < 383/593` across all `¬ (210 ∣ d)`.
   - `ramanujan_shatters_beta12_horizon_on_z210`: Formally proves that at `β = 12, m = 2`, direct-sum `Z_210` (`383/593`) has `deltaLog < 0` (outside the horizon), while pure Ramanujan `Z_210` (`1/2`), composite `Z_30 ⊕ Z_70` (`3/7`), Ramanujan `Z_70` (`1/4`), and Ramanujan `Z_105` (`1/8`) all satisfy `deltaLog > 0` (strictly inside the horizon).
4. **Galois Orbit-Dimension Obstruction & Exact `Z_70` Dichotomy:**
   - `galois_orbit_closure_lower_bound`: Any finite character set `S ⊆ ZMod N` closed under negation and multipliers `m₁, m₂` containing `k₀` contains its entire finite `±`-orbit (`|orb| ≤ |S|`), with exact full-orbit closure under `m₁, m₂` when `B₁ > 0, B₂ > 0` satisfy `m₁^{B₁} = 1, m₂^{B₂} = 1`.
   - `z70_galois_orbit_dichotomy`: Decidable proof on `ZMod 70` (`11^3 = 1, 29^2 = 1, 3^{12} = 1, 3^4 = 11`) that `×11` alone has `±`-orbit size `6 ≤ 12` on `1`, `⟨×29, ×11⟩` has `±`-orbit size `≤ 12` on **every** element of `ZMod 70`, whereas `⟨×3, ×11⟩ = ⟨×3⟩` has `±`-orbit size **`24 > 12`** on `1` and on `48 / 68` nonzero non-involution elements of `ZMod 70` (`24` primitive order-`70` characters + `24` order-`35` characters). This constrains character supports containing those high-order modes and does not exclude lower-dimensional faithful realizations built strictly from lower-order orbits (e.g., `order-10 ⊕ order-14` in `10D`).
5. **Zero-Work Isometric Dimension Lift (`zero_work_isometric_dimension_lift`) & Conditional Global Dominance (`cyclotomic_global_quotient_dominance_and_ascent`):**
   - Zero-padded lift `Q ↦ Q ⊕ 0`, `R_a ↦ diag(R_a, R'_a)` preserves unit norms, `SO(D₁ + D₂)`, inner products, edge alignments, and `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` identically (`ΔF = 0`).
   - Conditional ideal-witness global quotient dominance (exact true-edge alignment at resting bond `k*`, starved lie bonds `ε`, pairwise overlap `≤ c_sep`, favorable combined bulk-penalty ordering, and at least `m` coincident sites at every shadow site) plus autonomous zero-work `[0, T]` `MonotoneOn` ascent (`K_e(t) > 0`, `Ẇ ≡ 0`). This theorem does not establish dynamical convergence from random initialization or formal exclusion of isolated single-pair empirical collisions.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/prime_cyclotomic_horizon_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/prime_cyclotomic_horizon_proof/check.py --foundation /path/to/foundation
```
