# Experiment `R-J26` Post-Run Review — Compact `O(log M)` Nonlinear Living Gauge Fold vs. the Nonlocal CRT Screening Wall

*Evidence Tiers: `PROVEN (Lean 4)` (formal CRT decoupling, exact blind multi-harmonic coset-orthogonality screening, birthday density, living `Foundation.CLR` Lyapunov ascent, & `1 vs 0` oracle-blind contrast) + `MEASURED (Audited)` (sealed 32-world confirmatory run, **`PASS` — `4/4` Gates, `10/10` Checks, `5/5` Invariants**, cold-certified **`AUDIT PASSED WITH GUARDRAILS`**, `0 P0 / 0 P1 / 3 P2`).*

---

## The Story Emerging from the Data

**1. What was the hypothesis we were testing?**
After testing compact prime-base sieves (`R-J24`, which hit the smoothness cliff) and compact carry-coupled binary multiplication circuits (`R-J25`, which hit the binary spin-glass barrier), we tested the third and final compact classical family: placing a small network of thirty-six self-adjusting coupled oscillators directly on the hidden product geometry of a composite number — using no prime base and no binary carry chain. We asked four questions: (a) Given the true hidden alignment cue for one prime factor, does the living network spontaneously lock bonds linking matching remainders and dissolve conflicting cross-links while a frozen static network sees nothing? (b) When the target suddenly switches to the second prime factor on the exact same probes, does an unreset living network get stuck in a faint "dead-bond" trough that realistic measurement noise buries, while a zero-knob uniform reset brings the second factor cleanly back to life? (c) When the hidden cue is removed and replaced by blind multi-frequency waves, does an exact geometric cancellation wall erase the prime signal so blind oscillators melt down instead of locking onto a factor? (d) Does pairing a decoupled quadratic fold with an exact common-divisor readout factor every test number while hitting the classical birthday-collision scaling wall as numbers grow?

**2. Did it pass, fail, or come back mixed?**
It **passed cleanly across the board** — every single pre-registered gate, exact invariant, formal proof check, deterministic replay, and independent clean-room audit check passed verbatim, with three clear interpretive guardrails recorded below.

**3. Mechanically, *why* did it behave that way?**
- **When uncloaked, living self-adjustment tears the product seam wide open:** Under the true hidden cue, probes sharing the same prime remainder sit in constructive harmony, so the living coupling law holds their bonds at full equilibrium strength while conflicting cross-links suffer negative alignment and melt straight to the floor — over a million times weaker than intra-group bonds. Static frozen couplings cannot move at all and remain completely blind.
- **Switching factors exposes the dead-bond trough and the power of uniform reset:** Because the first factor melts every bond needed for the *second* factor all the way to the floor, switching targets forces those newly aligned bonds to climb slowly out of a tiny trough. In noiseless computer arithmetic you can still barely see them, yet they stay tens of thousands of times weaker than equilibrium, so even tiny realistic measurement noise completely buries them. Uniformly resetting all bonds back to equilibrium lifts the network out of that trough immediately, recovering both prime factors cleanly even through measurement noise.
- **Why blind smooth waves hit an exact cancellation wall:** Over a complete remainder class, every low-frequency smooth wave cancels out to zero by exact symmetry. Consequently, blind living oscillators collapse across the board instead of crystallizing the hidden seam, and selecting probes using blind multi-frequency waves produces no more prime collisions than pure chance. On a small handful of structured test grids, one low-frequency blind wave briefly flickered on because evenly spaced grid points happened to share a tiny wrap-around step falling inside the wave filter's main lobe — an aliasing quirk of the regular grid that vanished completely once a nonlinear fold scrambled the step or when probes were drawn blindly at random.
- **Why the quadratic common-divisor readout hits the birthday wall:** Because squaring-plus-constant steps evolve independently along the two hidden prime factors, two trajectories lock permanently together along a factor the instant they collide there, allowing greatest-common-divisor readout to extract the factor cleanly on every world — yet waiting for that first random collision tracks the exact classical quarter-bit birthday scaling wall.

**4. What does this tell us to try next?**
Together, `R-J24`, `R-J25`, and `R-J26` now complete a machine-checked, sealed-receipt map of all three compact classical coupled-oscillator routes. Living self-adjustment delivers clear, reproducible physical wins wherever the relevant geometry is reachable (sharper lattice alignment, nearly double small-bit multiplication solve rates, million-fold uncloaked product-seam separation, and instant dead-bond resurrection under uniform reset), while every classical compact route hits its own fundamental mathematical wall: the smoothness cliff (`R-J24`), the binary carry spin glass (`R-J25`), and the Archimedean coset-orthogonality screening + quarter-bit birthday wall (`R-J26`). Future blind experiments should avoid equispaced oracle grids (or always pair them with random-probe blind controls), and any further search for non-classical structure must move beyond low-bandwidth Archimedean wave potentials into genuinely non-Archimedean or coherent quantum-interference regimes.

---

## Technical Details & Receipts

### Provenance, Commits & Audit Trail

| Artifact | Value / Receipt |
|---|---|
| **Worktree Branch** | `research/faithful-gauge-coherence-capital` |
| **Lean 4 Spine (`PROVEN (Lean 4)`)** | [`../crt_gauge_fold_proof/CrtGaugeFold.lean`](../crt_gauge_fold_proof/CrtGaugeFold.lean) (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream SHA-256 checks) |
| **Lean Proof SHA-256** | `c4559bf8cf8d7cbab5a6e3e23944f5f865b79e1d39b1acad89871465038f4b62` (`receipt.json`: `e04ead105feb66ed7e46cc799a442d07972f3e38a4cc1dcd03c00e71a65bd5b8`) |
| **Pre-Run R1 Cold Audit** | Native read-only `research` subagent (`bd623b2f`): `FIX BEFORE PIN` (`0 P0 / 2 P1 / 5 P2`) — fixed `ETA_TH_DEFAULT = 0.20` eliminating Epoch-2 repulsive slingshot past `arccos(4/5)` on `2/32` DEV worlds, explicitly disclosed equispaced `p/6 × q/6` CRT torus subgrid in `PROTOCOL.md`, tightened `q * M < (1 << 63)` guard, switched blind search pool to sampling without replacement |
| **Pre-Run R2 Cold Audit** | Native read-only `research` subagent (`e71cd6e5`): **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`; independent 64-world DEV stress check `64/64` pass) |
| **Locked `PIN` Commit** | `abe0afed375a18bf4219f42931446cdd865b3473` (`git_clean = true`, `9`-file `pre_run_bundle_sha256 = 9d148030cb3d805fadca8995d04f8e39717db2ae08c79dae86bff65cea5f23a7`) |
| **Immutable `ARCHIVE` Commit** | `79fa7a3035ea4dafb325c6286a60cd183022421f` (`ARCHIVE^ == PIN`, `32` held-out worlds, seeds `2_600_100..2_600_603`, `python3 -B -O`, `24.51s`) |
| **Archived Receipt SHA-256** | `per_world.jsonl`: `c03ad5585ae8c723f3550f82af203c440664a304464aa8a37ebaa82b804c68bf`<br>`summary.json`: `aff0975a61c1baca25ba18ce904b385f8a201e47857c32b55aae313d7ba53ca8` |
| **Deterministic Replay** | `3/3` cross-flag (`-B` vs `-B -O`) bit-exact replays verified (`crt_16b_w00 M=27029`, `crt_24b_w02 M=7706737`, `crt_36b_w03 M=39748119869`) + `6/6` auditor replays directly from `PIN` |
| **Post-Run Certification Audit** | Native read-only `research` subagent (`fc5e9f3a`): **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 3 P2`; `0.0` float diff across all gates, Holm `p`-values, OLS slope, invariants & per-arm rollups; `64/64` primes & `32/32` factors verified exact; `32/32` Lyapunov `max_neg_drop = 0.0`; `0` path leaks) |

---

### Pre-Registered Gate Scorecard (`ARCHIVE = 79fa7a30`)

**Overall Verdict:** **`PASS`** (`4/4` Gates, `10/10` Checks, `5/5` Exact Invariants, `32` Held-Out Worlds)

| Gate / Check | Result | Measured Value | Pre-Registered Threshold |
|---|---|---|---|
| **G1.1** `g1_oracle_living_separation` | **PASS** | `32/32`, `min_ratio = 1,464,181x`, `min_AUROC = 1.000` (`frozen = 0.500`), `p_holm = 2.00e-5` | `32/32`, `>= 10,000x`, `AUROC >= 0.99`, `p_holm < 1e-4` |
| **G1.2** `g1_oracle_top_bond_factor_extraction` | **PASS** | `32/32` exact `p`, `min K_intra = 1.4642 (> 0.99 K*)`, `max K_inter = 1e-6`, `p_holm = 2.00e-5` | `32/32` `p`, `> 0.90 K*` / `< 1e-4 K*`, `p_holm < 1e-4` |
| **G2.1** `g2_unreset_dead_bond_trap` | **PASS** | `32/32` trapped (`max K_intra_q = 5.23e-5`), `med noisy AUROC = 0.5122`, `p_holm = 3.00e-5` | `32/32` `< 1e-3 K*`, `med noisy AUROC <= 0.60`, `p_holm < 1e-4` |
| **G2.2** `g2_reset_resurrects_q_factor` | **PASS** | `32/32` resurrected (`min K_intra_q = 1.4705`, `min_ratio = 1,470,506x`), `p_holm = 3.00e-5` | `32/32` `> 0.70 K*`, `>= 10,000x`, `p_holm < 1e-4` |
| **G2.3** `g2_reset_noisy_recovery_and_both_factors` | **PASS** | `32/32` `min noisy AUROC = 1.000`, `32/32` BOTH `(p, q)` recovered, `30,917x` med ratio gain, `p_holm = 3.00e-5` | `32/32` `>= 0.99`, `32/32` `(p, q)`, `p_holm < 1e-4` |
| **G3.1** `g3_exact_coset_orthogonality_gap` | **PASS** | `32/32`, `max_oracle_err = 0.0`, `max_blind_err = 2.67e-16` | `32/32`, `<= 1e-12` / `<= 1e-11` |
| **G3.2** `g3_blind_living_folds_screened` | **PASS** | `mean AUROC = 0.536 (B8) / 0.501 (B32) / 0.496 (quad_nl)`; `mean K_intra = 0.120 / 0.017 / 0.027`; `med_ratio = 2.6e-5 / 8.9e-3 / 4.3e-5`; all `p_holm = 3.00e-5` | `AUROC ∈ [0.45, 0.55]`, `med_ratio <= 2.0`, `K_intra < 0.10 K*`, `p_holm < 1e-4` |
| **G3.3** `g3_blind_gauge_search_zero_enrichment` | **PASS** | `12` worlds × `512` trials: `15,564` vs `15,472` hits (`ratio = 1.0059`, `p_two_sided = 0.585`) | `ratio ∈ [0.85, 1.15]` |
| **G4.1** `g4_iterquad_full_factoring_and_seam_lock` | **PASS** | `32/32` factored across all `32` starts (`1,024/1,024`), `32/32` 20-step invariant seam lock verified | `32/32` both |
| **G4.2** `g4_exact_birthday_quarter_bit_slope` | **PASS** | OLS slope **`+0.2453 bits⁻¹`** (theory `+0.2500`), `36b/16b = 32.82x` (`279.0` vs `8.5` steps) | `slope ∈ [0.18, 0.32]`, `>= 10x` |

### Per-Arm Summary (`32` Held-Out Balanced Semiprimes, `L = 36` Probes)

| Arm (`bits`, worlds) | Oracle `med ratio` (`AUROC`) | Switch No-Reset `mean K_in` (`med nAU`) | Switch `R-J23` Reset `mean K_in` (`mean nAU`) | Blind `mean AUROC` (`B8 / B32 / quad_nl`) | Floyd `med steps` (`M^{1/4}`) |
|---|---:|---:|---:|---:|---:|
| `crt_16b` (`16b`, `6` w) | `1,467,868x` (`1.000`) | `4.71e-5` (`0.537`) | `1.4723` (`1.000`) | `0.502 / 0.512 / 0.497` | `8.5` (`12.8`) |
| `crt_20b` (`20b`, `6` w) | `1,468,891x` (`1.000`) | `4.80e-5` (`0.493`) | `1.4727` (`1.000`) | `0.516 / 0.488 / 0.483` | `20.25` (`27.2`) |
| `crt_24b` (`24b`, `6` w) | `1,467,068x` (`1.000`) | `4.92e-5` (`0.482`) | `1.4730` (`1.000`) | `0.577 / 0.497 / 0.501` | `35.75` (`52.9`) |
| `crt_28b` (`28b`, `6` w) | `1,467,676x` (`1.000`) | `4.71e-5` (`0.525`) | `1.4724` (`1.000`) | `0.616* / 0.520 / 0.500` | `66.25` (`110.8`) |
| `crt_32b` (`32b`, `4` w) | `1,467,962x` (`1.000`) | `4.77e-5` (`0.512`) | `1.4725` (`1.000`) | `0.484 / 0.492 / 0.501` | `137.0` (`221.6`) |
| `crt_36b` (`36b`, `4` w) | `1,468,622x` (`1.000`) | `4.81e-5` (`0.518`) | `1.4727` (`1.000`) | `0.485 / 0.486 / 0.497` | `279.0` (`452.9`) |

*\*See Guardrail `P2-1` below regarding finite equispaced-grid aliasing in `blind_B8` on `6/32` worlds.*

---

### Mandatory Certification Guardrails (`P2-1..P2-3`)

1. **`P2-1` (Equispaced `6 × 6` CRT Subgrid Finite-Grid Aliasing in `blind_B8`):** On `6/32` worlds (most strongly `crt_28b_w03`, where `blind_B8` hit `AUROC = 1.000` and `k_intra = 1.128`), the equispaced `q/6` grid caused all six `p`-rows to share a single small modular wrap-around step (`Δx_1 / M = 0.00629` on `crt_28b_w03`), placing every intra-`p` edge simultaneously inside the `B = 8` Dirichlet main lobe. This is strictly an aliasing artifact of the equispaced oracle subgrid, NOT a breach of Lean Theorem 2's coset-orthogonality screening wall: on the `22/32` worlds without a tiny wrap-around step, `blind_B8` melted completely to `1e-6` (`max AUROC = 0.485`), scrambling the step via `blind_quad_nl` yielded `mean AUROC = 0.4961` (`max 0.546`), and genuinely blind uniform probe selection (`g3_blind_gauge_search_zero_enrichment`) returned `15,564 / 15,472 = 1.0059x` (`p = 0.585`). Never cite `crt_28b_w03` as blind factoring.
2. **`P2-2` (Oracle-Grid Mechanism Scope & Clean-vs-Noisy Distinction on `switch_no_reset_q`):** `G1` and `G2` operate on an oracle-constructed equispaced `6 × 6` CRT subgrid plus oracle harmonics `S_p, S_q` — proving the living `Foundation.CLR` + `R-J23` reset mechanism when the CRT cue is uncloaked, not blind factoring. In noiseless float64 arithmetic, `switch_no_reset_q`'s Gronwall-trapped bonds (`4.2e-5..5.2e-5`) still retain clean `AUROC = 1.000` (`42x–52x` ratio) despite sitting `~30,000x` below `K* = 1.474`; their operational failure is specifically their complete collapse under `1%` realistic conductance readout noise (`σ_meas = 0.01`, `med noisy AUROC = 0.512`, `6/32` recovery) versus `R-J23` reset (`K_intra_q = 1.473`, `noisy AUROC = 1.000`, `32/32` recovery).
3. **`P2-3` (Minor Implementation Hygiene Notes):** `oracle_frozen_p` shows a harmless 1-ULP (`2.22e-16`) float64 summation difference between `k_intra_mean` (`90` copies of `K*`) and `k_inter_mean` (`540` copies of `K*`); `run.py`'s `git_status_check()` ignores three pre-existing untracked sibling-experiment paths, and `noisy_top_gcd` divisibility is enforced through `score.py`'s `noisy_recovered_target_factor` check (independently verified `32/32`).
