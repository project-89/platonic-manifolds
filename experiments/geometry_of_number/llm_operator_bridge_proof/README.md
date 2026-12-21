# Experiment R-J3 Formal Proof Packet — `PlatonicOperatorBridge.lean`

Machine-checked Lean 4 companion for **Experiment R-J3 (Panels 1 & 2A)**, importing `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` directly from the clean `foundation` checkout at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.

## Scope (13 Declarations, `0 sorry`, Standard Axioms Only)

1. **Affine Weyl Non-Commutativity & Exact `O(D)` Conjugation Invariance (`Gate 2`):**
   - `affine_weyl_shift_dilation_clash` — exact non-commuting relations `2(n+1) = 2n+2 ≠ 2n+1` and `3(n+1) = 3n+3 ≠ 3n+1` on `ℤ`.
   - `commuting_shifts_commute` — exact commuting-shift negative control `(n + a) + b = (n + b) + a`.
   - `orthogonal_conjugation_preserves_weyl_and_commutator` — exact `O(D)` conjugation of both `[A_s, A_d]` and the row-vector affine Weyl discrepancy `A_s A_d - A_d A_s^2`.
   - `orthogonal_conjugation_preserves_frobenius_sq` — exact invariance of squared Frobenius norm `tr(Mᵀ M)` under `M ↦ Qᵀ M Q`.
2. **Nonlinear Digit-Pair Control (`Q_dec_pair10`, `Gate 3`):**
   - `mod4_determined_by_last_two_digits` — exact proof that `n % 4` depends exclusively on the ordered tens-and-ones pair `((n / 10) % 10, n % 10)`.
   - `mod8_and_mod7_escape_last_two_digits_witness` — explicit confirmatory-range (`[201, 999]`) witnesses separating `mod 8` (`204` vs `304`) and `coprime-30` primality (`217 = 7 × 31` vs prime `317`) at identical last two digits.
   - `orthogonal_projector_annihilates_column_span` — exact zero projection and zero inner product against every function in the column span of an orthonormal control matrix `Q`.
3. **Joint Point + Operator-Transport Living `CliffordCLR` Laws (`Gates 1 & 4`):**
   - `convex_joint_alignment_bounds` — convex combinations of unit-bounded point and operator-transport cosines remain in `[-1, 1]`.
   - `operator_amplified_rival_cauterization` — using `Foundation.Rung0.JointCoherenceAscent.clrDrift`, rivals surviving bare point thresholding (`4 / r < c_pt`) yet failing joint operator consistency (`c_joint < 4 / r`) strictly starve (`clrDrift < 0`) for all `K > 0`.
   - `joint_transport_O_D_two_path_equivariance` — exact `O(D)` (`det = ±1`) two-path equivariance of link cosines, right-trivialized skew-gradients `ξ(R', G') = U_Bᵀ ξ(R, G) U_B`, and rotational dissipation `tr(ξᵀ ξ)`.
   - `operator_conjugation_potential_O_D_equivariance` — exact `O(D)` invariance of the label-free operator-conjugation potential `tr(Rᵀ Aᵀ R B)` and equivariance of its Euclidean gradient `A R Bᵀ + Aᵀ R B`.
   - `living_joint_clr_ascent_and_strict_plasticity` — conditional continuous-time `MonotoneOn F` on `[0, T]` plus strict positive instantaneous CLR dissipation whenever any link is out of fixed-point balance, separating living `dK/dt ≠ 0` from matched-`K_init` frozen `dK/dt = 0`.
   - `exact_permutation_holm_headroom_rj3` — exact rational headroom for `B = 2000` permutations under Holm-15 (`< 0.01`) and Holm-6 (`< 0.005`).

## Verification

```bash
python3 -B experiments/geometry_of_number/llm_operator_bridge_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/llm_operator_bridge_proof/check.py --foundation /path/to/foundation
```

Re-verifies `HEAD = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, clean upstream Foundation files, all 13 declarations via `lake env lean`, zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, and exact match against `receipt.json`.
