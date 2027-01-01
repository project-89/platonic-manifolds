# Experiment NA-2: Extra-Dimensional Basin Escape & Autonomous Thermostat Online Streaming on a Living Non-Abelian Lattice

## The Story Emerging from the Data

In our previous non-Abelian composition study, a living coupled-oscillator lattice learned unseen symmetries from pure geometry without neural networks, training loops, or supplied algebraic tables, yet one hard composite world got stuck in a knotted configuration where two independent symmetry factors clashed instead of cooperating cleanly. We also wanted to move beyond static batches into continuous online streams where new observations arrive over time, misleading observations occasionally intrude, and the underlying rules of the world can genuinely change mid-stream without any external alarm, reset button, or regime detector.

We tested two pure-physics ideas on completely fresh sealed worlds. First, instead of forcing a crowded composite system to untangle itself inside a tight native space, we temporarily gave its rotations extra dimensions to maneuver before folding the crystal back down to its exact target size and letting living bond adaptation finish the job. Second, for continuous online streaming, we paired living bond plasticity with a simple internal coherence thermostat that stays calm while the crystal still explains most of what it sees, heats up automatically whenever global agreement collapses, and cools back down once a consistent geometric pattern locks back in.

**Both ideas passed every single pre-registered sealed gate, every check, and every multiple-testing comparison under cold-start independent audit.** Across all hard composite worlds, the extra-dimensional lift solved every sealed world cleanly and more than doubled the fraction of random starts that landed on exact commuting crystals compared with both our historical native baseline and a schedule-matched native control, whereas both native baselines still got trapped on individual sealed worlds. Across the online streaming tests, the living thermostat lattice grew steadily as clean observations arrived, held firm at full accuracy when an unannounced burst of misleading observations struck by selectively melting away contradictory bonds, and then heated up on its own when a genuinely new majority rule replaced the old one—dissolving stale bonds, crystallizing the new symmetry, and cooling itself back to rest without ever being told that the rules had changed.

The sharpest conceptual insight came from our matched random-disruption control. When we fed the lattice the exact same share of fresh observations and preserved the exact same memory of earlier transitions, but scrambled the new destinations randomly instead of following a coherent rule, the thermostat heated up just as strongly. That shows the thermostat has no magical foresight—its trigger is purely the sudden loss of agreement. What separates genuine rule change from pure disorder happens right afterward: a coherent new rule lets the crystal re-form at much higher free coherence capital and predict completely unseen multi-step paths, whereas random disruption leaves the lattice frustrated at much lower capital with no predictive crystal. Meanwhile, comparing the folded crystal against leaving the system in extra dimensions showed that the extra space drives most of the trajectory-yield gain, leaving the independent necessity of folding back down an open question for future work.

Looking ahead, two clean follow-ups stand out: separating the exact role of extra-dimensional expansion from compactification under tighter capacity pressure, and challenging the autonomous thermostat with structured partial shifts that preserve much more of the old world's geometry rather than full independent relabelings.

---

## Technical Details & Receipts

### Evidence Tiers & Custody

- **Formal Companion Tier:** `PROVEN (Lean 4)` — `6/6` declarations in `../nonabelian_basin_escape_and_streaming_proof/NonAbelianChiralUnknotting.lean` (`0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`).
- **Empirical Suite Tier:** **`MEASURED (Audited)`** — `4/4` gates, `20/20` checks, `12/12` Holm–Bonferroni exact paired sign tests passed on the untouched sealed split (`[8,200,000, 8,300,000)`).
- **Pre-Run Review Disposition:** `APPROVED FOR PIN` (`0 P0 / 0 P1 / 0 P2`; full log in `REVIEW.md`).
- **Cold-Start Post-Run Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 2 P2`; full log in `POST_RUN_REVIEW.md`).
- **Branch:** `research/na2-basin-escape-and-streaming`
- **Clean `PIN` Commit:** `59fa3ce9a3e586d3ee64004bf664480665c955dc`
- **Immutable `ARCHIVE` Commit (`ARCHIVE^ == PIN`):** `5f30f555fbdd7b89a2e643558516589b1a1a07b1`
- **Canonical 12-File Pre-Run Source Bundle SHA-256:** `97202634e09506ecad8b7aeb484954a3417156aea58f35546d1446aee7065707`
- **Lean Proof SHA-256:** `1e8b005e5e233957e954c13df499d1d3b28eb707823e88d8dc22dd5f3af71b05`
- **Archived Sealed Receipts (`results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming/`):**
  - `per_world.jsonl`: `de18df3f77f5adfcffe8198889f66ccf6618e655ebad80219f7dc1bb3400da90`
  - `raw_arrays.npz`: `e19187a901e67c0839c014c52c18e80219d88175441cf6e1a2bcf79e47ae386d`
  - `summary.json`: `0bf46e4b734c025a331db40c62cb4114909535b57b3471965d630005a0a32447`
  - `receipts.sha256`: `a52d1b9296744e7ad43cc2d8c6bf1cfa87f1abc2f687d6c10b613b4c8901d243`
- **Interactive Visualization:** `results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming/comparison.html` (zero external CDNs).
- **Execution Environment & Resource Log (`POST-02`):** Python `3.11.2`, NumPy `2.3.5`, Lean `v4.31.0-rc1`, single-threaded BLAS, `8` worker processes. Wall-clock timings: sealed `ARCHIVE` run (`-B -O`) = `1125.0s`; independent `-B -O` replay = `904.1s`; independent `-B` replay = `1066.0s` (`diff -rq` exit `0`, byte-identical `per_world.jsonl` and `raw_arrays.npz` vs `ARCHIVE`).

---

### Independent Review & Audit Threads

- Pre-Run Round 1: [NA-2 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A177529d6-cf0f-457b-be13-86b96756816d%3Adelegate-task%3Ana2-prerun-review-r1-astra)
- Pre-Run Round 2: [NA-2 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A00b2f1c7-8c99-4ba9-a615-9895ba13fc1e%3Adelegate-task%3Ana2-prerun-review-r2-astra)
- Pre-Run Round 3: [NA-2 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana2-prerun-review-r3-astra)
- Cold-Start Post-Run Audit: [NA-2 Cold-Start Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana2-postrun-audit-astra)

---

### Sealed Confirmatory Results (`4/4` Gates · `20/20` Checks · `12/12` Holm)

#### Gate 1 — Formal Foundations, Gauge/Perm/`SO` Invariance, & Chiral Trajectory Diagnostics (`N = 4` worlds, `5/5 PASS`)
- Lean 4 theorem witnesses: `6/6` pass (`T4` independent re-compactification error `3.20e-15`; `T6` 50/50 split diff `0.0`).
- Explicit `det = +1` & `det = -1` global `O(r)` gauge invariance: `0.0` / `0.0`; Phase 1 special-orthogonal invariant `max |det(R_g) - 1| = 9.10e-15`.
- Production matched-randomness permutation equivariance: `4.80e-14` (`solve_kk_lattice`) and `1.85e-15` (`AutonomousThermostatLattice`).
- High-commutator native trajectories below world commuting reference: `84 / 84` (`100%`, min capital gap `3.648`).
- Strict `100%` perfect replicas (`96` trajectories): `living_kk_lift = 12/96` vs `native_r_matched_sched = 5/96` (`2.40×`) vs `native_r_na1 = 3/96` (`4.00×`). On `G1_S_3xD_6_3`, both native baselines yielded `0/24` perfect replicas while `living_kk_lift` yielded `3/24` (`100.0%`).

#### Gate 2 — Hard Composite `G2` Lifting & Compactification (`N = 12` worlds, `5/5 PASS`, `4/4` Holm)

| Method | Selected Quadrant Atomic | Selected Cross-Factor | Perfect Worlds | Strict Perfect Replicas (`/288`) | Mean Replica Cross-Factor |
|---|---:|---:|---:|---:|---:|
| **`living_kk_lift`** | **`100.00%`** | **`100.00%`** | **`12 / 12`** | **`72` (`25.00%`)** | **`58.37%`** |
| `native_r_matched_sched` | `91.93%` | `92.09%` | `10 / 12` | `32` (`11.11%`) | `43.29%` |
| `native_r_na1` | `92.82%` | `94.10%` | `11 / 12` | `32` (`11.11%`) | `42.73%` |
| `stay_lifted` | `94.94%` | `96.88%` | `11 / 12` | `69` (`23.96%`) | `64.98%` |
| `abelian_kk_lift` | `39.37%` | `18.16%` | `0 / 12` | `0` (`0.00%`) | `21.29%` |
| `direct_lookup` / `commuting_lookup` | `0.00%` | `0.00%` | `0 / 12` | — | — |

- Phase 1 `SO(r + k)` determinant invariant across all 12 worlds: `max |det - 1| = 1.18e-14`; selected `max xcomm = 0.00462`.
- Yield ratios: `2.25×` over both `native_r_matched_sched` and `native_r_na1`.

#### Gate 3 — Online Streaming Growth + Mid-Stream Poisoning Immunity (`N = 8` worlds, `5/5 PASS`, `4/4` Holm)
- Clean streaming 4-hop progression (`living_thermo`): `T1 = 35.50% → T2 = 95.00% → T3 = 100.00%` (`8/8` strict improvement; `Direct-Lookup T3 = 0.00%`).
- Unannounced `~26%` poisoning (`T4`):
  - **`living_thermo`**: **`100.00%`** atomic / **`100.00%`** noncomm 2-hop / **`100.00%`** strict 4-hop (`8/8` worlds); `K_clean = 1.619`, `K_corrupt = 0.104`, `min K_ratio = 6.80×` (`8/8`), mean melt `87.59%`, `theta_end = 0.0197`.
  - `frozen_thermo`: `40.17%` atomic / `36.13%` 4-hop.
  - `frozen_matched_k` (retrospective mean-`K` diagnostic): `40.62%` atomic / `34.50%` 4-hop.
  - `abelian_thermo`: `22.42%` 2-hop / `24.75%` 4-hop.

#### Gate 4 — Autonomous Online Stability–Plasticity Crucible (`N = 8` worlds, `5/5 PASS`, `4/4` Holm)

| Method | Phase A (Clean Old) | Phase B (25% Poison) | Phase C1 (~75% New + 25% Old) | Phase C2 (Clean New) |
|---|---:|---:|---:|---:|
| **`living_thermo`** | **`100.00%`** | **`97.25%`** | **`97.38%`** | **`97.25%`** |
| `cold_living` | `100.00%` | `96.88%` | `41.63%` | `53.38%` |
| `frozen_thermo` | `100.00%` | `39.75%` | `31.13%` | `100.00%` |
| `abelian_thermo` | `29.00%` | `29.88%` | `20.38%` | `30.13%` |
| `direct_lookup_cumulative` | — | — | `0.00%` (`0/800`) | `0.00%` (`0/800`) |

- Thermostat & `CliffordCLR` diagnostics (`living_thermo`): `Phase B` `theta_peak = 0.0162` vs `C1` `theta_peak = 0.3620` (`8/8` higher), self-cooled to `theta_end = 0.0061` (`theta_best_end = 6.14e-5`), `min K_new / K_old = 3.53×` (`8/8`), mean lingering old-bond melt `84.14%`.
- Matched-key & Phase-B-retention `C1_incoherent75` control (`622` majority, `206` lingering, `225` retained from B, `603/828 = 72.83%` fresh-triple turnover matched identically): `theta_peak = 0.3903` (`8/8 > Phase B`), `theta_end = 0.0176`, `F_obs = -15.65` vs coherent `F_obs = -7.26` (**`+8.38` mean capital gap, `8/8` worlds positive, min `+1.51`**), `max K_incoh / K_linger = 1.24×`.

#### Holm–Bonferroni Paired Sign-Test Families (`12/12 PASS`, $\alpha = 0.05$ within each 4-test family)

| Family | Test ID | Comparison | W / L / T | `p_raw` | `p_holm` | Result |
|---|---|---|---:|---:|---:|---|
| F1 (`n=12`) | `F1_1` | `living_kk_lift` vs `abelian_kk_lift` (atomic) | `12 / 0 / 0` | `0.000244` | `0.000977` | **PASS** |
| F1 (`n=12`) | `F1_2` | `living_kk_lift` vs `abelian_kk_lift` (cross-factor) | `12 / 0 / 0` | `0.000244` | `0.000977` | **PASS** |
| F1 (`n=12`) | `F1_3` | `living_kk_lift` vs `native_r_matched_sched` (perfect yield) | `10 / 1 / 1` | `0.005859` | `0.005859` | **PASS** |
| F1 (`n=12`) | `F1_4` | `living_kk_lift` vs `native_r_matched_sched` (replica mean) | `12 / 0 / 0` | `0.000244` | `0.000977` | **PASS** |
| F2 (`n=8`) | `F2_1` | `living_thermo` vs `frozen_thermo` (`T4` atomic) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F2 (`n=8`) | `F2_2` | `living_thermo` vs `frozen_matched_k` (`T4` atomic) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F2 (`n=8`) | `F2_3` | `living_thermo` vs `frozen_matched_k` (`T4` 4-hop) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F2 (`n=8`) | `F2_4` | `living_thermo` vs `abelian_thermo` (`T4` 2-hop) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F3 (`n=8`) | `F3_1` | `living_thermo` vs `frozen_thermo` (`Phase B` stability) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F3 (`n=8`) | `F3_2` | `living_thermo` vs `cold_living` (`Phase C1` plasticity) | `6 / 0 / 2` | `0.015625` | `0.015625` | **PASS** |
| F3 (`n=8`) | `F3_3` | `living_thermo` vs `frozen_thermo` (`Phase C1` plasticity) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |
| F3 (`n=8`) | `F3_4` | `living_thermo` vs `abelian_thermo` (`Phase C2` new-law) | `8 / 0 / 0` | `0.003906` | `0.015625` | **PASS** |

---

### Verbatim Independent Audit Guardrails

1. **Formal scope.** "The six Lean theorems establish exact mathematical statements under their stated premises. Finite-step escape probabilities, numerical solver convergence, streaming accuracy and the behavior of the full penalized capital functional remain empirical results."
2. **Frozen preparation.** "The lifted solver begins with 340 frozen-coupling preparation steps, followed by compactification, velocity reset and an 80-step coupling delay. Living CliffordCLR operates during the final 530 steps of the 950-step budget."
3. **Compactification.** "The lifted-and-compactified solver produced 72 perfect replicas against 32 for each native control. Staying lifted produced 69 perfect replicas and higher mean replica accuracy. The experiment establishes a benefit for the combined intervention against the native controls and leaves the independent necessity of compactification open."
4. **Trajectory interpretation.** "All 84 high-commutator historical-native trajectories finished below the best low-commutator reference found in their world. This comparison does not establish a universal ordering of every low- and high-commutator configuration."
5. **Retrospective control.** "The frozen_matched_k control uses the selected living run's final T4 mean coupling as a retrospective scalar throughout its own history. It tests whether uniform coupling magnitude explains the advantage and is not a prospective online estimator."
6. **Thermostat interpretation.** "Both coherent and incoherent changes activated the thermostat. Its signal is alignment loss. The evidence for successful reorganization comes from subsequent capital separation and held-out prediction. Minority poisoning also activated some individual replicas."
7. **Cold-living and frozen controls.** "Living versus Cold-Living at C1 produced six wins, zero losses and two ties. Cold-Living also solved both A_4 worlds perfectly. Frozen-Thermo solved all eight clean C2 worlds perfectly, while Living-Thermo averaged 97.25%."
8. **Historical overlap.** "Gate 4 preserves strict law-local holdouts. Of 266 held new-law atomic keys, 180 occurred under the earlier law, including three identical target triples. Across all 800 primary new-law four-hop queries, zero complete paths were recoverable by cumulative exact-triple lookup."
9. **Matched changeover.** "The coherent and incoherent C1 branches share the same majority key roster, lingering edges and Phase-B-retained triples. The majority constitutes approximately 75% of observations. Actual fresh-triple turnover is 603 of 828 observations. Destination randomization also changes destination-side graph structure."
10. **Statistical scope.** "The confirmatory tests are one-sided paired sign tests over independent seeded worlds, with ties excluded and Holm correction within each preregistered family of four. Replicas and individual query draws are not independent statistical units."
11. **Generalization boundary.** "The streaming transition uses independently blinded actions of the same underlying finite group on the same label set. The sealed results establish performance on the specified synthetic worlds and do not establish unrestricted adaptation to arbitrary new laws."

---

### Reproduction

See `REPLAY.md` for exact dual-mode Lean verification, unit test, archive verification, and bit-exact replay commands.
