# Experiment `R-J13` Pre-Registered Protocol — Adelic Metriplectic Coherence Ascent

- **Experiment ID:** `R-J13` (`adelic_metriplectic_coherence`)
- **Formal Lean 4 Companion:** `experiments/geometry_of_number/adelic_metriplectic_coherence_proof/AdelicMetriplecticCoherence.lean` (`12` declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly inside `[propext, Classical.choice, Quot.sound]`, pinned to `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).
- **Evidence Tier:** `PROVEN (Lean 4)` for the 12 formal declarations; `PRELIMINARY / EXPLORATORY` prior to confirmatory lock, graduating to `MEASURED (Audited)` upon clean `PIN -> ARCHIVE` confirmatory execution, bit-exact `-B -O` replay, and independent cold-start post-run audit.
- **Strict Epistemic Scope & Boundaries:** Pure finite-ring representation theory, multi-scale Schur wave interference, living `Foundation` `CliffordCLR` (`r_c = 4`, $dK/dt \neq 0$), and deterministic random-matrix spectral physics. This protocol makes **zero** claims toward proving the Riemann Hypothesis, zero claims of sub-linear search shortcutting, and zero claims of "inventing primes from nothing" without scale-ordered arrival.

---

## 1. Split & Seed Isolation

All development, calibration, and smoke verification strictly use `DEV` seeds (`< 2,000,000`) and `DEV` Gate-4 prime clocks (`< 101`). Confirmatory seeds (`>= 2,000,000`) and confirmatory Gate-4 prime clocks (`>= 307`) are strictly disjoint from all `DEV` runs, all prior exploratory checks (`101..179`), and all prior experiments `R-J1..R-J12`, and remain sealed until the clean `PIN` commit is locked.

| Gate | `DEV` (`--smoke`) | Sealed Confirmatory (`--confirm`) | Worlds (`confirm`) |
|---|---|---|---:|
| Gate 1 (First Laws & Coupled $J+M$ ODE) | `1500000..1500003` | `2000000..2000003` | `4` |
| Gate 2 (Affine Normalizer & Pure Artin-Orbit Symmetry Breaking) | `1500100..1500105` | `2000100..2000123` | `24` |
| Gate 3 (Archimedean $\odot$ Modular Carry-Holonomy Schur Intersection) | `1500200..1500205` | `2000200..2000223` | `24` |
| Gate 4 (Deterministic Living Adelic `Poisson -> GOE -> GUE` Universality) | `1500300..1500305`, `q in (71,73,79,83,89,97)` | `2000300..2000315`, `q in (307,311,313,317,331,337,347,349,353,359,367,373,379,383,389,397)` | `16` |
| **Total** | `22` | `68` | **`68`** |

---

## 2. Four Pre-Registered Gates & Pass Criteria

Randomized world ensembles (Gates 2 and 3, `n = 24` independent worlds each) use exact one-sided paired sign tests (excluding ties `|a - b| <= 1e-6`) with step-down Holm–Bonferroni family-wise adjustment per gate at confirmatory $\alpha = 0.01$ (`alpha_smoke = 0.12` in `n = 6` `--smoke` mode only). Gate 4 is a strictly deterministic finite-bank spectral evaluation across fixed unseen primes (zero stochastic draws) and therefore uses explicit pre-registered finite-bank win-count floors, mean-separation floors, and reference ensemble bands instead of stochastic sign-test p-values.

### Gate 1 — Formal First Laws & Autonomous $J + M$ Metriplectic Balance (`14` checks)
1. Machine-precision numerical spot-verification of core finite-dimensional algebraic/spectral identities accompanying the Lean 4 kernel receipt (`receipt.json`):
   - Weyl unitarity & exact Frobenius commutator norm squared `‖M_a S_q - S_q M_a‖_F² = 2q` (`<= 1e-12`).
   - Exact affine-normalizer separation (`0.0` error on dilations vs `>= sqrt(2)` on non-affine permutations).
   - Zero-`relChain` Euler-criterion witness ladder `q in {3, 7, 23, 71, 311, 479}` AND honest scrambled-order counterexample `q = 11, d = 6`.
   - `Fin 4` Schur/Hadamard rank lift (`det(A + B) = 0`, `A ⊙ B = I`, `det(A ⊙ B) = 1`) and single-place alias annihilation (`<= 1e-14`).
   - Archimedean–modular carry-cocycle wrap separation (`N + k M == N (mod M)` with exact log-carry residual `<= 1e-14` and strict lower bounds).
   - Two-place `Foundation` `CliffordCLR` starvation of both single-place decoys and ignition at `(1, 1)`.
   - General odd-`q` DFT unitarity & quadratic Gauss-chirp magnitude `|G_q|² = q` (`<= 1e-12`).
   - Single-generator (`W = S_q M_2`) Adelic Weyl Hamiltonian Hermiticity, `K = 0` diagonal reduction, `Φ = 0` transpose symmetry, and chiral `sin Φ != 0` basis-level transpose breaking (`<= 1e-14` symmetries, `> 1e-2` transpose break).
   - Consecutive gap-ratio bounds, positive affine invariance, and uniform picket-fence exact unity (`<= 1e-14`).
2. Coupled autonomous quantum-classical $J + M$ Metriplectic ODE across `q in {11, 23, 31}` (analytical derivation of `dF/dt = D_M >= 0` numerically audited here; Lean Theorem 9 formally proves the component $J$-orthogonality, nonnegative $M$-sum, and `r_c = 4` laws):
   - State `(ψ, K)` with `ψ in C^q`, `‖ψ‖ = 1`, `H(K) = H_0 + sum_e K_e H_e`, `H_e = (I + (e^{i Phi_e} W_e + e^{-i Phi_e} W_e^H)/2)/2` (spectrum in `[0, 1]`).
   - Total free coherence capital `F(ψ, K) = <ψ, H(K) ψ> - sum_e U_CLR(K_e)` where `U_CLR(K) = (2/r) int_0^K (s / R_0(s)) ds`.
   - Exact $J$-sector `dψ/dt = -i H(K) ψ` (Cayley midpoint, conserving `‖ψ‖ = 1` and `<ψ, H(K) ψ>`) coupled to exact $M$-sector `dK_e/dt = clrDrift(eta, r, <ψ, H_e ψ>, K_e)` (`dF/dt = D_M >= 0`, structurally autonomous so `work_auto == 0.0`).
   - Pass criteria across all 3 scales: `work_auto == 0.0`, `norm_drift <= 1e-12`, `k_min > 1e-4`, `min_df_m > 1e-5`, `bal_quarter <= 1e-4`, `bal_prod <= 5e-3`, BOTH `refine_ratio_k <= 0.30` and `refine_ratio_psi <= 0.30` (2nd-order midpoint convergence of the full coupled `(ψ, K)` state), and `restore_diff == 0.0` (bit-exact save/restore).

### Gate 2 — Affine-Normalizer Separation & Pure Zero-`relChain` Artin-Orbit Symmetry Breaking (`n = 24`, `11` checks, `5` Holm tests)
- **Zero `relChain` product penalty in the primary arm.**
- **Sub-panel 2A (Affine-Normalizer Filtering):** On noisy `24`-operator pools (`8` genuine unit dilations `M_a`, `8` scrambled non-affine permutations fixing `0`, `8` commuting shifts `S^k`) over odd prime clocks, compute the Weyl-normalizer coherence `c_aff(U) = max_{a=2..q-1} Re Tr((U S U^H)^H S^a) / q` and evolve living `Foundation` `CliffordCLR` (`r = 8.0`, threshold `4/r = 0.50`).
- **Sub-panel 2B (Pure Bare-`{1}` Artin-Orbit Symmetry Breaking):** Starting from trivial subgroup `H_q = {1}` on a noisy 12-clock bank containing the 6 Quadratic-Reciprocity witness clocks `{3, 7, 23, 71, 311, 479}` plus 6 extra odd prime clocks, stream scale candidates `d = 2..13` in natural low-to-high scale order. Measure pure orbit-merging gain `gain_q(d) = (n_before - n_after)/(n_before - 1)` across open clocks (`n_before > 1`) with additive observation noise, and evolve living `Foundation` `CliffordCLR` (`r = 10.0`, threshold `4/r = 0.40`). Primes `{2, 3, 5, 7, 11, 13}` ignite (`K* > 0`) while composites `{4, 6, 8, 9, 10, 12}` starve (`K -> 0`).
- **Sub-panel 2C (Pre-Registered Honest Boundary Diagnostics):**
  1. **Scrambled-Order Ablation:** Exact same detector under unconditioned uniform random arrival order (`d in perm(2..13)`) MUST confirm genuine early composite ignition (`mean scrambled_composite_false_ignitions >= 0.50`), documenting that low-to-high scale arrival order is causally necessary without an explicit irreducibility penalty.
  2. **Finite-Bank Reciprocity Horizon:** Probing `d = 17` on the `q <= 479` witness bank confirms honest finite-bank starvation (`d17_witness_gain == 0.0`).
- **Composite Score:** `0.35 * norm_auroc + 0.15 * norm_purity + 0.35 * artin_f1 + 0.15 * artin_purity`.
- **Floors & 5 Holm Rivals (all evaluated from genuine measured matrix/operator responses, zero hardcoded rival handicaps):** `norm_auroc >= 0.98`, `norm_purity >= 0.95`, `artin_f1 >= 0.95`, `artin_purity >= 0.95`, `scrambled_false_ignitions >= 0.50`, `d17_cutoff_ok == 1.0`, and Holm-5 (`p_holm < 0.01`) beating:
  1. `frozen_k_arm` (`dK/dt = 0`),
  2. `simple_leaky_arm` (linear leaky dynamics lacking the `4/r` Bessel threshold),
  3. `commuting_shifts_only_arm` (measured `_weyl_normalizer_drive` on noisy commuting-shift replacement pool + measured matrix commutator `||[S^d, S]||_F^2 / (2 q)` in 2B),
  4. `scrambled_order_ablation_arm` (exact same living `CLR` under unconditioned scrambled arrival order),
  5. `unfiltered_non_affine_arm` (measured raw commutator magnitude `||[U, S_q]||_F^2 / (2 q)` on the exact same `pool_matrices` without affine-normalizer discrimination, isolating affine-normalizer filtering from raw non-commutation).

### Gate 3 — Coupled Archimedean ($\mathbb{R}$) $\odot$ Modular ($\prod \mathbb{Z}_{q_\ell}$) Carry-Holonomy & Multiplicative Schur Intersection (`n = 24`, `10` checks, `5` Holm tests)
- **Physical Setup:** On a `K_cand = 96` physical resonator lattice centered around a hidden large-scale resonance `N_true in [80000, 350000]` with compact 4-clock modular horizon `M = 3 * 5 * 7 * 11 = 1155 << N_true`, using a strictly target-independent fixed apparatus log-scale bandwidth `sigma_r = 0.0012` (zero target leakage through the measurement interface):
  - `1` exact two-place resonance (`c = N_true`),
  - `24` out-of-horizon modular wrap aliases (`c = N_true + k * M`, `k in ±{1..12}`, invisible to uncoupled modular combs by Theorem 5),
  - `24` real-only near-field decoys (`c = N_true + delta`, `delta in ±{1..12}`, invisible to Archimedean log-scale spectroscopy alone),
  - `47` background resonators across `[N_true - 15000, N_true + 15000]`.
- **Primary Arm (`living_adelic_schur_clr`):** Multiplicative Adelic Schur/Hadamard intersection `c_schur = a_R * a_mod` (where `a_mod = prod_l ((1 + Re(z_l * exp(-2 pi i c / q_l))) / 2)^2`) driving living `Foundation` `CliffordCLR` (`r = 8.8`, threshold `4/r ≈ 0.4545`).
- **Honest Classical Candidate-Space Boundary Check:** Records exact candidate evaluations `eval_count == K_cand == 96`, confirming linear `O(K_cand)` physical wavefield evaluation with zero sub-linear oracle shortcutting.
- **Composite Score:** `0.40 * exact + 0.15 * wrap_auroc + 0.15 * local_auroc + 0.30 * bond_purity`.
- **Floors & 5 Holm Rivals:** `exact >= 0.95`, `wrap_auroc >= 0.98`, `local_auroc >= 0.98`, `bond_purity >= 0.95`, `classical_eval_honest == 1.0`, and Holm-5 (`p_holm < 0.01`) beating:
  1. `additive_sum_clr` (same living `CLR`, additive drive `0.5 * (a_R + a_mod)` — Theorem 4 causal control!),
  2. `archimedean_only_clr` (real log-carry place only),
  3. `modular_only_clr` (modular 4-clock place only),
  4. `frozen_k_schur` (multiplicative Schur drive with frozen `dK/dt = 0`),
  5. `simple_leaky_schur` (multiplicative Schur drive with linear leaky update).

### Gate 4 — Deterministic Living Adelic Shift–Dilation Finite-Bank Gap-Ratio Comparison (`n = 16` unseen prime clocks, `12` deterministic checks)
- **Zero random matrix draws & strict causal scope:** This gate evaluates autonomous `CliffordCLR` coupling selection (`r <= 4` melts `K_0 = 0.25 -> 0`; `r > 4` self-ignites `K_0 = 0.25 -> K* ≈ 2.4786`) paired with finite-size bulk gap-ratio comparisons against Poisson (`0.3863`), GOE (`0.5307`), and GUE (`0.5996`) reference bands. Because the prime bank is deterministic, Gate 4 uses fixed finite-bank win counts and mean-separation margins rather than stochastic p-values.
- For each prime clock `q`, form the canonical deterministic arithmetic diagonal potential `V(x) = cos(2 pi x^2 / q) + 0.6 sin(2 pi x^3 / q) + 0.35 chi_q(x)` (`H_0 = diag(V)`) and 3 Weyl shift-dilation generators `W_2 = S M_2`, `W_3 = S^2 M_3`, `W_5 = S^3 M_5` (collectively non-Abelian: `W_2 W_5 != W_5 W_2`, `W_3 W_5 != W_5 W_3`, and none commute with `S_q`, while `W_2` and `W_3` commute with each other as `x -> 6x + 5`).
- Drive coupling `K(t)` from identical initial seed `K_0 = 0.25` via living `Foundation` `CliffordCLR` using exact Weyl commutator drive `c_weyl = ||[M_a, S_q]||_F^2 / (2 q) = 1.0`:
  - **Melted `CliffordCLR` (`r = 3.2 <= 4`, `Phi = 0`):** `K(t) -> 0` → `H_0` → **Poisson** reference band (`0.3863`).
  - **Subcritical Chiral Control (`r = 3.2 <= 4`, `Phi != 0`):** `K(t) -> 0` → **Poisson** (chiral flux alone melts without supercritical `CLR`).
  - **Externally Amplitude-Matched Commuting Circulant (`commuting_circ_amp_matched`, `H_0 = 0`, externally set to `K*` despite zero intrinsic commutator drive):** exact parity degeneracy → `<r> <= 0.05`.
  - **Frobenius-Matched 1D Chiral Ring Control (`K = K*`, `H_0 + K* H_ring_chiral` with exact Frobenius norm matched to `H_weyl_flux`):** 1D commuting shift topology with identical `H_0`, `K*`, Frobenius norm, and chiral phase.
  - **Frozen Initial-Strength Chiral Control (`dK/dt = 0`, stuck at `K_0 = 0.25`, `Phi != 0`):** demonstrates autonomous self-ignition from `0.25 -> K* ≈ 2.4786`.
  - **Frozen Matched-Endpoint Equivalence Diagnostic (`dK/dt = 0`, hand-initialized directly at `K* ≈ 2.4786`, `Phi != 0`):** expected exact spectral equivalence (`max |r_living_gue - r_frozen_matched_endpoint| <= 1e-12`), explicitly bounding the causal claim of living `CLR` in Gate 4 to autonomous coupling selection rather than history-dependent spectral divergence from an oracle set to `K*`.
  - **Living `CliffordCLR` Symmetric (`r = 6.5 > 4`, `Phi = 0`, `K -> K* ≈ 2.4786`):** **GOE** reference band (`0.5307`).
  - **Living `CliffordCLR` Chiral Peierls Flux (`r = 6.5 > 4`, `Phi = (pi/3, pi/5, pi/7)`, `K -> K* ≈ 2.4786`):** **GUE** reference band (`0.5996`).
- **Spectrum Metric:** Bulk middle 80% (`[0.1q, 0.9q]`) mean consecutive gap ratio `<r>`, never dropping degenerate zero gaps (guarding `0/0 -> 0.0`).
- **Pre-Registered Absolute Band & Equivalence Checks (`7` checks):**
  - `g4_melted_poisson_band`: `0.34 <= mean(<r>_melted) <= 0.44`
  - `g4_commuting_degenerate_ceil`: `mean(<r>_commuting_circ_amp_matched) <= 0.05`
  - `g4_living_goe_band`: `0.49 <= mean(<r>_GOE) <= 0.565`
  - `g4_living_gue_band`: `0.565 <= mean(<r>_GUE) <= 0.635`
  - `g4_clr_phase_switch_ok`: `max(K_melted) <= 1e-3` AND `min(K_living) >= 2.0`
  - `g4_hermitian_and_trs_exact`: `max(herm_err) <= 1e-13`, `max(trs_sym_err_goe) <= 1e-13`, `min(trs_break_gue) >= 1.0`
  - `g4_frozen_endpoint_equivalence`: `max(|r_living_gue - r_frozen_matched_endpoint|) <= 1e-12`
- **5 Pre-Registered Deterministic Finite-Bank Comparisons (`n = 16` confirmatory / `n = 6` smoke):**
  1. `living_goe_vs_melted_poisson`: `wins >= 15/16` (`5/6` smoke) AND `mean_diff >= 0.09`,
  2. `living_gue_vs_living_goe`: `wins >= 13/16` (`5/6` smoke) AND `mean_diff >= 0.04`,
  3. `living_gue_vs_subcritical_chiral`: `wins >= 16/16` (`6/6` smoke) AND `mean_diff >= 0.14`,
  4. `living_gue_vs_frozen_k_chiral`: `wins >= 15/16` (`6/6` smoke) AND `mean_diff >= 0.12`,
  5. `living_gue_vs_1d_chiral_ring_matched`: `wins >= 15/16` (`6/6` smoke) AND `mean_diff >= 0.12`.

---

## 3. Provenance & Replay Guarantee

Before `--confirm`, all 12 bundle files (`8` experiment scripts/docs + `4` Lean proof/checker/receipt files) are committed clean on `HEAD = PIN` with recorded `pre_run_bundle_sha256`. Running `--confirm` refuses a dirty git tree and writes four deterministic artifacts (`summary.json`, `per_world.jsonl`, `raw_arrays.npz`, `receipts.sha256`) committed as `ARCHIVE` (`ARCHIVE^ == PIN`). Re-running `--verify-replay` under `python3 -B -O` must reproduce every byte of all four artifacts identically.
