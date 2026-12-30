# Post-Run Independent Cold-Start Audit — Experiment R-J16 (`crt_invariant_compression_wall`)

## Independent Audit Record

- **Cold-Start Post-Run Auditor:** Carbon High (`antigravity / gemini-4-carbon`, executed model `gemini-4-carbon-high`, `thought_level: high`)
- **Audit Thread (Verbatim Link):**
  [R-J16 Post-Run Independent Audit (Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5374c9d4-c1f3-465a-92c1-6d0b5829939b%3Adelegate-task%3Arj16-postrun-audit-carbon)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 4 P2`)
- **Evidence Promotion:**
  - **Empirical Confirmatory Archive** (`results/geometry_of_number/crt_invariant_compression_wall/`): **CLEARED FOR `MEASURED (Audited)`** within its pre-registered finite-size scope (`45` unseen finite rings `437..1711`), **strictly preserving the literal pre-registered `FAIL` verdict (`2/4` strict gates `PASS` [Gates 1 & 2], `41/44` literal checks `PASS`)** and leaving the immutable `ARCHIVE` `summary.json` untouched on disk.
  - **Formal Lean 4 Companion** (`experiments/geometry_of_number/crt_invariant_compression_wall_proof/CrtInvariantCompressionWall.lean`): **CLEARED AT `PROVEN (Lean 4)`** under stated mathematical premises (`10/10` declarations verified under `-DwarningAsError=true`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).

---

## Verified Provenance & Immutability

| Artifact | Verified Commit / SHA-256 |
|---|---|
| Pre-Run `PIN` Commit (Carbon High Round 2 `APPROVED FOR PIN`, `0/0/0`) | `e6501eb1236d4aca1fe006ebe621a3a292b0c2ad` |
| Immutable `ARCHIVE` Commit (`ARCHIVE^ == PIN`, 4 receipt files only) | `c2af6ec30c915e208dee8f2d1ab7cb7ff29b047e` |
| `Foundation` Submodule `HEAD` | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| Locked 12-File `pre_run_bundle_sha256` | `74a5d2c4db77eead677363a0fe65ffafb42ecc483f04a778721dd0ed155f9cf9` |
| `results/.../summary.json` (`shasum -a 256 -c receipts.sha256`: `OK`) | `31a0dd97dca782a0e98b8ccaf3539548aa8ee18b49cff844561c2ad6907867b7` |
| `results/.../per_world.jsonl` (`shasum -a 256 -c receipts.sha256`: `OK`) | `db1239a6c4b758e0e1b43dc2d975654b292774efe91e868ccee8ec98dbd1ee54` |
| `results/.../raw_arrays.npz` (`shasum -a 256 -c receipts.sha256`: `OK`) | `df07fc64402b47246fa5718e368ef63503f3d7892117814f871060a6f8c5505a` |
| `results/.../receipts.sha256` | `6882c1f1e3fd037fa4b92e07ffe3c7880cea776b49b8429f4c7469c33f91b0a8` |
| `CrtInvariantCompressionWall.lean` | `3bd73e6eca482426bb5399d44634867955079092537046cf02481e9dcd904fa9` |
| `crt_invariant_compression_wall_proof/receipt.json` | `226635afc172641252c2a61e190872e4faf9f8aea1956576e82c3fa8e6adbe3e` |

---

## Clean-Room Verification Summary

1. **Independent Clean-Room Recomputation (Zero Imports from Experiment Code):**
   - Confirmed `49` total evaluations (`1` Gate 1 spot-check panel + `3` Gate 1 seeded ODE trajectories embedded in `summary.json` + `45` ring rows in `per_world.jsonl`), complete stratum-specific schema conformance, and `265/265` finite `float64` eigenvalue arrays in `raw_arrays.npz` (`45` `n{N}_g2_eigs` + `20` Band-1 `n{N}_g3_liv105_eigs` + `200` `n{N}_g4_{mode}_eigs`, `0 NaN`, `0 Inf`).
   - Recomputing `<r>`, Gaussian-KDE bulk unfolding (`sigma = 0.06 * span`), `min_unfolded_diff`, `P(s < 0.25)`, Wigner-surmise KS classifications, `Sigma^2(L = 3.0)`, and `S_spec` (`tau_frac = 0.55`) directly from all `265` archived `.npz` spectra yielded **`0.000e+00` maximum absolute discrepancy** against `per_world.jsonl`, matching all **`41/44` passing and `3/44` failing** pre-registered checks across all 4 gates.
   - Clean-room reconstruction of all `10` Gate 1 spot checks yielded `0.000e+00` diff; replacing 64-node Gauss–Legendre quadrature with `scipy.special.i0e`/`i1e` reproduced all `3` Gate 1 ODE energy-balance residuals to `<= 6.66e-16` and RK2 refinement ratios to `<= 3.56e-09`. Mann–Whitney AUROC showed `0.0` sensitivity between `tol = 1e-12` and strict `tol = 0.0`.
2. **Formal, Split-Disjointness & Bit-Exact Replay Verification:**
   - Independent Lean `check.py` (`python3 -B` and `python3 -B -O`, `leanprover/lean4:v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`): **`VERIFIED 10 declarations, 0 sorry, standard axioms only`**, audited line-by-line for non-vacuity and exact operator match.
   - Independent unit tests (`-B` `10.95s` and `-B -O` `7.85s`): **`5/5 OK`**.
   - Split-disjointness audit: all `45` sealed rings (`437..1711`) independently verified **`100%` disjoint** from `DEV` (`26` rings), all `19` prior `experiments/geometry_of_number/*/worlds.py` files, and all prior `results/geometry_of_number/*/per_world.jsonl` archives.
   - Independent targeted deterministic replay across Gate 1 (`spot_checks` + `N = 11, 23, 35`) and representative rings across every stratum (`437, 467, 1711, 1709, 1009`) under both `-B` (`344.07s`) and `-B -O` (`323.35s`): **`4/4` Gate 1 records, `5/5` JSONL rows, and `27/27` `.npz` arrays byte-exact (`100%`)**.
   - Author full sealed replay under both `python3 -B -O` (`1272.07s`) and `python3 -B` (`1327.95s`): **`BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)`**.
   - Path-leak & bytecode hygiene: `0` absolute workstation path leaks; `0` `__pycache__` or `.pyc` files.

---

## Independent Mechanistic Diagnosis of the 3 Failed Checks

1. **`g3_amp105_heals_sigma2_to_chance` (Frozen-Equilibrium Finite-Window `Sigma^2(3)` Overshoot vs. Closed-Loop Re-Equilibration):**
   - In Gate 3's frozen-`(K*, Phi*)` sweep (`40` clocks evaluated at their `V = 0` Gate 2 equilibria under `amp = 1.05`), short-range `<r>` (`AUROC = 0.4250`, `gap = -0.00365`) and `S_spec` (`AUROC = 0.4200`, `gap = -0.00640`) healed cleanly, and `Sigma^2(L = 3.0)` also passed its AUROC criterion (`0.3525`, `|0.3525 - 0.50| = 0.1475 <= 0.18`).
   - Only the secondary mean-gap sub-clause `|mean(Sigma2_c) - mean(Sigma2_p)| <= 0.08` tripped: the gap reversed sign from `+0.22708` at `amp = 0.00` to **`-0.096875`** at `amp = 1.05` (overshooting `0.08` by `0.016875`; Band 1 `-0.0750`, Band 2 `-0.1188`), a `~1.5 SE` finite-window fluctuation on rigid `V = 0` bonds where `48`-window `Sigma^2(3)` sat near `~1.04` (`sd ≈ 0.18..0.23`, `SE ≈ 0.064`).
   - **Closed-loop confirmation:** When `(K(t), Phi(t))` re-equilibrated as a living lattice at `amp = 1.05` (`living_105` on Band 1, `g3_full_living_amp105_heals_crack = PASS`), composites and primes both settled into GUE rigidity with **`mean(Sigma2_c) = 0.5958` vs. `mean(Sigma2_p) = 0.5813` (`diff = +0.0146`, `AUROC = 0.5800`)**, well inside `±0.08`.
2. **`g4_krylov_smooth_exact_zero_pocket_overlap` (`Float64` Arnoldi `(1 / beta_j)^{M - 1}` Roundoff Amplification at `M = 25`):**
   - Theorem 5 (`unit_frequency_krylov_pocket_exclusion`) is deductively proven over exact $\mathbb{C}$ in Lean 4, and un-normalized depth `m = 0..10` in Gate 1 stayed at `1.338e-15`.
   - In `_build_krylov_basis`, twice-reorthogonalized Arnoldi divides each residual `w = h_ref @ q - ...` by `beta_j = ||w||_2 ≈ 0.59..0.65`, amplifying `~9.1e-17` `Float64` matvec rounding noise in the orthogonal zero-divisor subspace by `~1.5×` per step (`N = 493` replay: `m = 1: 9.14e-17` → `m = 10: 1.15e-14` → `m = 15: 2.59e-13` → `m = 20: 5.80e-12` → `m = 25: 8.605e-11`, with `12/20` sealed composites in `1.24e-11..8.60e-11`, all `~10` orders of magnitude below `O(1)` unit-subspace overlap).
3. **`g4_all_compressed_living_lattices_alive` (Genuine Krylov Commutator Collapse on Expanding Weyl Graphs as `M / N -> 0`):**
   - Phase back-action displacement passed on `200/200` runs (`min_phi_disp = 0.1007 >= 0.01`), and `fourier` (`min_k = 10.2525`), `block` (`min_k = 8.2269`), and `haar` (`min_k = 14.5604`) stayed strongly super-critical (`120/120` runs in `K* ∈ [8.23, 16.41]`).
   - By contrast, `krylov_smooth` (`27/40 < 0.50`, `min_k = 0.0631` on `N = 1711`, `20/20` Band 2 `< 0.50`) and `krylov_e1` (`23/40 < 0.50`, `min_k = 0.2056` on `N = 1711`, `20/20` Band 2 `< 0.50`) relaxed below `0.50` despite Frobenius renormalization `||U_c||_F = sqrt(M)`.
   - Clean-room evaluation of initial Heisenberg commutator drives `c_drv(t = 0)` against the Theorem 9 bifurcation threshold `c_crit = 4 / r_eff_comp = 4 / 40.0 = 0.1000` proved that `fourier` (`0.336`), `block` (`0.241`), and `haar` (`0.875`) stay scale-invariantly above `0.10`, whereas projecting the four individual Weyl operators onto a single-operator Krylov chain `K_25(h_ref, v_0)` on a larger locally tree-like ring (`M / N ≈ 0.015` at `N = 1711`) aligns the projected generators along the 1D Lanczos direction (**commutator collapse** `[H_c, U_e] -> 0`), driving `mean c_drv(t = 0)` down from `0.3478` (`N = 143, M = 15`) → `0.1912` (`N = 437, M = 25`) → **`0.0490 < 0.1000`** (`N = 1711, M = 25`) on `krylov_smooth` (`0.2423 → 0.1826 → 0.1095` on `krylov_e1`).

---

## Non-Blocking `P2` Notes & Mandatory Reporting Guardrails (`1..9`)

### Non-Blocking `P2` Notes
- **`P2-1` (Evaluation Accounting & Gate 1 One-Way ODE Coupling):** `49` total evaluations consist of `45` ring rows in `per_world.jsonl` plus `1` spot-check record and `3` ODE records in `summary.json`. In Gate 1's `J+M` ODE (`N ∈ {11, 23, 35}`), `c_drives` is a constant prescribed vector so `F_M(K)` ascends identically across all three `N` while driving `psi(t)` one-way (`work_auto == 0.0` is structural by autonomous construction, and `restore_diff == 0.0` verifies deterministic in-memory rerun agreement). Full closed-loop `(H(t) <-> K(t) <-> Phi(t))` feedback is exercised across all `45` rings in Gates 2–4.
- **`P2-2` (Gate 2 Nearest-KS Ensemble Distribution):** In Gate 2, `#orb = 1` primes classify `20/20` nearest-KS `GUE`, `#orb = 2` reducible primes classify `5/5` nearest-KS `GOE` (`<r> = 0.4323`), and composites classify `15/20` nearest-KS `GUE` + `5/20` nearest-KS `GOE` (`0/20` `POISSON`) because the GUE-like `(p1 - 1)(p2 - 1)` unit block (`vx_r_mean = 0.5883`) contributes `91.7%–94.1%` of the spectrum while zero-divisor pockets contribute `5.9%–8.3%`.
- **`P2-3` (Band-1 Resolution Sweep Intermediate Behavior):** In `resolution_sweep_band1` (`M ∈ {15, 25, 45, 95}` vs. `full` on fixed-angle `h_ref`), `block` (`0.55 → 0.62 → 0.53 → 0.49`) and `krylov_e1` (`0.49 → 0.48 → 0.60 → 0.65`) remain near or modestly above chance even at `M = 95 > 2 * p1` (`p1 ∈ {17, 19}`), jumping to `1.00` only at `Full N` because non-unitary Rayleigh–Ritz projection `Q^H H Q` introduces boundary-truncation mixing across bulk modes.
- **`P2-4` (Formal Theorem Premises vs. Runtime Scope):** In `CrtInvariantCompressionWall.lean`, Theorem 4 establishes wrap-blindness of the modular congruence graph (giving exact `|Q_f^H W_a Q_f|` invariance up to smooth `exp(-2πi k'/N)` phase factors), Theorem 5 holds over exact $\mathbb{C}$ (distinct from `Float64` Arnoldi roundoff), Theorem 6 bounds zero-divisor Fourier frequencies (`block` averaging still carries `sinc` spatial-aliasing tails rather than exact matrix zeros), Theorem 9 proves component $J+M$ laws, and Theorem 10 invokes `Foundation`'s equal-block $S^2$ Maxwell coarse-graining bridge.

### Mandatory Reporting Guardrails (`1..9`)
1. **Preserve the Literal `FAIL` Verdict Prominently:** Every report, table, and roadmap entry MUST state the immutable confirmatory verdict **`FAIL` (`2/4` strict gates `PASS` [Gates 1 & 2], `41/44` checks `PASS`)** alongside `MEASURED (Audited)` and `PROVEN (Lean 4)`.
2. **Disclose All 3 Failed Checks & Krylov Sub-Threshold Relaxation:** Explicitly report all three failed checks (`g3_amp105_heals_sigma2_to_chance`, `g4_krylov_smooth_exact_zero_pocket_overlap`, `g4_all_compressed_living_lattices_alive`). Do **not** claim that all 5 compressed modes remained strongly super-critical (`K >= 0.50`) on Band 2: specify that `fourier`, `block`, and `haar` (`120/120` runs, `K* ∈ [8.23, 16.41]`) test the compression wall in the strongly ignited living regime, whereas `krylov_smooth` (`27/40 < 0.50`) and `krylov_e1` (`23/40 < 0.50`) undergo Krylov commutator collapse (`c_drv <= 4 / r_eff_comp = 0.10`) on larger rings at `M = 25`, `r_eff_comp = 40.0`.
3. **Distinguish Frozen-Equilibrium Sweep vs. Full Living Healing in Gate 3:** Report both the frozen-`(K*, Phi*)` `amp = 1.05` `Sigma^2(3)` mean-gap miss (`-0.0969` vs. `±0.08`, `AUROC = 0.3525`) and the Band-1 fresh closed-loop living `amp = 1.05` healing (`g3_full_living_amp105_heals_crack = PASS`, `S_spec` `AUROC = 0.5100`, `gap = +0.00183`; `Sigma^2(3)` `gap = +0.0146`, `AUROC = 0.5800`).
4. **Separate Exact Algebra (`PROVEN (Lean 4)`) from `Float64` Runtime:** Frame `g4_krylov_smooth_exact_zero_pocket_overlap` (`max = 8.605e-11 > 1e-11` at `M = 25`) strictly as finite-precision `Float64` Arnoldi `(1 / beta_j)^{24}` roundoff amplification against an `M = 15`-calibrated tolerance, without conflating exact Lean proofs over $\mathbb{C}$ with floating-point runtime conformance.
5. **Orbit-Splitting Mechanism, Not Primality Oracle:** Emphasize Gate 2's `#orb = 2` reducible-prime control (`1009, 1129, 1201, 1319, 1559`, `<r> = 0.4323`, `S_spec = -2.1734`), which proves the spectral crack measures **decoupled Fourier invariant-subspace superposition** under the generator group $\langle 2, 3, 5, 7 \rangle$ rather than compositeness per se.
6. **Strict Scope of the "Classical Compression Wall":** Scope all compression-wall claims strictly to the **5 tested fixed-dimension (`M = 25`) linear isometric / Rayleigh–Ritz projection families** (`fourier`, `krylov_smooth`, `block`, `krylov_e1`, `haar`) under `(a_max + 1) B < N` and `B < min(p_1, p_2)`. Make **zero claims** of general computational-complexity lower bounds, arbitrary nonlinear/multi-clock impossibility, or cryptographic hardness/factorization.
7. **Resolution-Sweep Boundary:** Report that the Band-1 resolution sweep (`M ∈ {15, 25, 45, 95}` vs. `Full N`) establishes full-space recovery (`AUROC = 1.00`) vs. `M = 25` (`<= 0.62`), while intermediate Rayleigh–Ritz dimensions `M <= 95` do not yet exhibit a sharp finite-`M < N` turn-on threshold.
8. **Finite-Size Empirical Scope:** Bound all empirical separation, $O(1/\sqrt{N})$ pocket-shrinkage (`Band 1` → `Band 2`), and nearest-KS statements strictly to the `45` deterministic finite clocks (`437..1711`) and 4-generator chiral Weyl dynamics tested here — with zero claims toward asymptotic random-matrix universality or the Riemann Hypothesis.
9. **Computational-Basis vs. Basis-Invariant Observables:** Keep `trs_break = ||H^T - H||_F` clearly labeled as computational-basis transpose-symmetry breaking, paired with basis-invariant spectral observables (`S_spec`, `<r>`, `P(s < 0.25)`, `Sigma^2(3)`).
