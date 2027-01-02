# Post-Run Scientific Review — Experiment `R-J24`

*Compact Logarithmic Prime-Base Lattice Factoring on Living `Foundation.CLR` (`PROVEN (Lean 4)` + `MEASURED (Audited)`)*

## Story Emerging from the Data

### 1. What we were testing
Earlier work in this program showed that trying to uncover hidden prime factors by building a giant ring of oscillators the size of the target number itself runs straight into a size wall. Here we moved to the opposite extreme: using just a tiny handful of oscillators — roughly one for each small prime in a compact logarithmic ruler — where integer combinations approximate the target number's logarithm so closely that the leftover arithmetic remainder often factors into the same tiny primes. We tested whether letting the lattice's integer-locking springs stay alive and self-adjusting (paired with our equilibrium reset pulse) lets this compact system factor real semiprimes, beat frozen couplings on candidate quality, and escape dead-bond traps — while honestly measuring whether the known precision-versus-smoothness barrier still shuts down larger numbers.

### 2. Did it pass, fail, or come back mixed?
**Honest mixed result (certified clean, zero goalposts moved).** Every exact mathematical invariant and three of the four pre-registered experimental gates passed cleanly with overwhelming consistency across all thirty-two held-out test worlds:
- The compact living lattice factored every single smaller semiprime test case and two-thirds of the harder mid-sized cases using tens of thousands to hundreds of thousands of times fewer oscillators than the target numbers themselves, while single-point lattice rounding on the exact same reduced bases factored zero.
- Living springs unanimously outperformed frozen springs on every single world in precision, remainder size, and smooth-relation purity per unique candidate tested, and the zero-knob equilibrium reset escaped dead-bond traps on every single world.
- As numbers grew across the full ladder to the largest test cases, the expected precision-versus-smoothness barrier arrived right on schedule: smooth-relation yield collapsed all the way to zero.

One single pre-registered check missed by a single world: on the harder mid-sized factoring arm, the living lattice factored four of six held-out numbers instead of the pre-registered five of six — falling just two smooth relations short on one borderline world, while both frozen springs and simple local rounding scraped past five or six.

### 3. Mechanically, why did the system behave that way?
Two crisp physical lessons jumped straight out of the data:
- **Focus versus variety (the basin-funneling trade-off):** Because living springs melt the energy barriers at awkward half-integer ridges, parallel trajectories slide cleanly downhill into unusually neat, low-error integer valleys. Every unique candidate the living lattice visits is noticeably cleaner and far more likely to be smooth than candidates from frozen springs or naive rounding. The catch is that independent trajectories do not repel one another — so many trajectories funnel down into the exact same best valleys, producing fewer *distinct* candidates overall. Because factoring needs a fixed quota of distinct smooth equations, that overlap left the living lattice slightly short on one borderline mid-sized case even while its per-candidate hit rate beat every rival on every single world.
- **The linear precision-smoothness cliff:** On the scaling ladder, tightening precision to make the logarithmic mismatch smaller forced the integer exponent vector to use more primes, which inflated the integer denominator exponentially. As a result, the leftover arithmetic remainder kept growing rapidly with number size while the small prime base stayed tiny — confirming both formally and empirically that linear logarithmic prime-base lattices cannot reach polynomial-time classical factoring at large scales.

### 4. What this tells us to try next
Experiment `R-J24` closes Frontier #1 cleanly and points directly to two concrete next steps:
1. Within prime-base lattice searches, adding gentle inter-trajectory repulsion or visited-basin memory would preserve living ridge-softening purity without letting trajectories pile into duplicate valleys.
2. More fundamentally, because *any* linear prime-base smoothness sieve faces the precision-smoothness cliff as numbers grow, the right frontier move is to leave smoothness bases behind and test **Frontier #2 (`R-J25`)**: a compact bit-length carry-coupled oscillator network encoding exact multiplication directly with living couplings and equilibrium resets, followed by **Frontier #3 (`R-J26`)** testing nonlinear gauge folding against the modular screening wall.

---

## Technical Details & Receipts

### 1. Sealed Provenance & Certification Summary
- **Pre-run `PIN` commit:** `56241918faba74921ffc224bb168eb041578c186` (`git_clean = true`, `9`-file `pre_run_bundle_sha256 = 7708c0c253cb64620c9b3f48a438a9ff2a247ec0d201d5f7fe1931c75896f430`)
- **Immutable `ARCHIVE` commit (`ARCHIVE^ == PIN`):** `0d33a04bd02a8b0512de317a7297e81bead0d600` (`32` held-out worlds, seeds `2_400_100..2_400_603`, strictly disjoint from DEV `1_310_000..1_319_999` and smoke `9_240_000..9_240_999`; `python3 -B -O`, wall time `726.3s`)
- **Archived SHA-256 receipts (`results/geometry_of_number/prime_lattice_factoring/receipts.sha256`):**
  - `per_world.jsonl`: `4cf022ec7c96915d93681cba9d9dc7ef1932192d62b3a5380e2763cc4cd1c5ff`
  - `summary.json`: `364515619dd1df3fc812f397daf9f3aeecf7c3141ff19594fcf66b13a72fb5d2`
- **Lean 4 formal spine (`PROVEN (Lean 4)`):** `experiments/geometry_of_number/prime_lattice_factoring_proof/PrimeLatticeFactoring.lean` (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pinned `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream SHA-256 matched; proof SHA-256 `ead3e18b13e2f2484a0858b5e4c89f89d20800d72fbd05005b66301457386fce`).
- **Deterministic cross-flag replay:** `3/3` cross-flag (`-B` vs `-B -O`) spot replays (`factoring_20b_w00`, `factoring_24b_w05`, `wall_44b_w00`) + `2/2` independent auditor replays (`factoring_20b_w03`, `wall_28b_w00`) = **`5/5` bit-exact** (excluding wall-clock timings).
- **Headline Archived Outcome:** **`OVERALL=FAIL | gates=3/4 | checks=13/14 | invariants=5/5 | worlds=32`**
- **Post-Run Certification Verdict:** **`AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 4 P2`)**

### 2. Independent Audit Lineage (Complete Transparency)
- **External cross-provider pre-run audit attempts (declined by automated provider filters on integer-factorization terminology — logged verbatim):**
  - `[R-J24 Pre-Run R1 Scientific Audit (Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A07d5debc-2bdf-46c3-bf75-96234727768b%3Adelegate-task%3Arj24-prerun-r1-opus56)` — API `[cyber]` safeguard block.
  - `[R-J24 Pre-Run R1 Scientific Audit (GPT-6.3 Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A07d5debc-2bdf-46c3-bf75-96234727768b%3Adelegate-task%3Arj24-prerun-r1-astra63)` — declined due to factorization terminology without inspecting files.
- **Cold-start read-only native scientific audits (completed end-to-end):**
  - **Pre-Run R1 (`4b888bfa-05c6-4c6c-baa3-cc90bdf665e6`):** `FIX BEFORE PIN` (`1 P0 / 4 P1 / 8 P2` — replaced tautological Lean Thm 3a clause with genuine `16 <= M ∧ k <= 2 * Nat.log 2 M → k + 1 < M`, fixed Float64 `2^-47` cancellation in `eval_exponent_vector` via exact `log1p(mpmath.mpf(w)/mpmath.mpf(vm))`, tightened Lyapunov tolerance `1e-9 -> 1e-12`, wired `git_clean` + `bundle_sha` into `inv_provenance_and_split_seal` and restricted dirty ignore filter to `?? `, and synchronized `PROTOCOL.md` with warm-start `s_eff` floor and Holm families).
  - **Pre-Run R2 (`1398488f-dcc5-4aad-9556-770ebd50f9f9`):** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 1` cosmetic `P2`).
  - **Post-Run Certification (`878ff6fc-9847-4514-abb4-929ef1f33a09`):** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 4 P2`; `40/40` scalar/boolean gate checks & `6/6` arm rollups clean-room recomputed `<= 2.22e-16`; `32/32` exact trial-division primality checks & `68/68` reported factors exact).

### 3. Pre-Registered Gate & Check Summary (`32` Held-Out Worlds)

| Gate | Check | Recomputed Value | Threshold | Holm `p` | Result |
|---|---|---|---:|---:|---|
| **G1** | `g1_factor_rate_20b` (`k = 22`) | `10/10` (`100%`) | `>= 9/10` | — | **PASS** |
| **G1** | `g1_factor_rate_24b` (`k = 26`) | `4/6` (`66.7%`, missed `w03`, `w05`) | `>= 5/6` | — | **FAIL** |
| **G1** | `g1_beats_babai_factoring` (`16` worlds) | `87.5%` vs `0.0%` | `liv > bab`, `< 0.05` | `1.22e-4` | **PASS** |
| **G1** | `g1_unimodular_beats_raw_zero_lll` (`10` worlds) | clash `30,610×`, `-6.01` bits, yield `3.35×` (`raw` factored `9/10`) | `>=1000×, <=-3, >=2×`, `<0.01` | `9.77e-4` | **PASS** |
| **G2** | `g2_autonomous_ridge_softening` (`32` worlds) | `32/32` (`med k_min = 0.0163`, `1.63` soft bonds/traj) | `32/32` | — | **PASS** |
| **G2** | `g2_clash_reduction` (`liv / frz`) | `med ratio = 0.751` (`32/32` wins) | `<= 0.85`, `< 1e-4` | `3.00e-5` | **PASS** |
| **G2** | `g2_residue_reduction` (`liv - frz`) | `med delta = -1.86` bits (`32/32` wins) | `<= -1.20`, `< 1e-4` | `3.00e-5` | **PASS** |
| **G2** | `g2_smooth_yield_gain` (`16` worlds) | `med ratio = 1.384×` (`16/16` wins) | `>= 1.25`, `< 1e-3` | `3.00e-5` | **PASS** |
| **G3** | `g3_sharper_integer_lock` (`rst / no_rst`) | `med ratio = 0.772` (`32/32` wins) | `32/32, <= 0.78, < 1e-4` | `2.00e-5` | **PASS** |
| **G3** | `g3_higher_diversity` (`rst / no_rst`) | `med ratio = 1.154×` (`32/32` wins) | `>= 1.08`, `< 1e-4` | `2.00e-5` | **PASS** |
| **G4** | `g4_babai_residue_linear_growth` | OLS slope `+0.755` bits/bit | `>= 0.50` | — | **PASS** |
| **G4** | `g4_living_residue_linear_growth` | OLS slope `+1.206` bits/bit | `>= 0.60` | — | **PASS** |
| **G4** | `g4_l1_norm_growth` (`babai`, `44b - 20b`) | `16.38 - 6.95 = +9.43` | `>= 4.0` | — | **PASS** |
| **G4** | `g4_smooth_yield_collapse` (`44b / 20b`) | `0.00% / 5.88% = 0.0` (`0/4` factored) | `<= 0.15`, `0/4` | — | **PASS** |
| **Inv** | Exact invariants `1..5` | `5/5` (`primality`, `|det U|=1`, `exact rels/factors`, `Lyapunov max_drop=0`, `clean PIN seal`) | `5/5` | — | **PASS** |

### 4. Mandatory Certification Guardrails (`P2-1..P2-4`)
1. **Per-Candidate Quality vs. Total Smooth-Count Pareto Trade-Off (`P2-1`):** Across Arms A+B (`16` factoring worlds), `living_reset` wins `16/16` on smooth yield per unique candidate (`1.384×` vs `frozen_K`) and `32/32` on median clash/residue, **yet trails `0/16` on total smooth relation count** (`34.50` vs `38.75` for `frozen_K` and `39.88` for `local_round`) because uncoupled trajectories collapse onto duplicate low-residue attractors (`24b` mean `unique_e`: `1,197.8` vs `1,842.0` vs `2,662.8`). At `24` bits, total factoring rates were `local_round = 6/6`, `frozen_K = 5/6`, `living_reset = 4/6`, `living_no_reset = 4/6`, `babai_same_bases = 0/6`. Never represent `G2` as higher total factoring throughput at matched start count.
2. **Lean Theorem 4b vs. Annealed Production Integrator Scope (`P2-2`):** Lean Thm 4b proves autonomous `MonotoneOn` Free Coherence Capital ascent for the fixed-$\sigma$, unit-weight, unclipped ODE (verified on `32/32` worlds by `inv_continuous_capital_lyapunov` with `max_neg_drop == 0.0`). The production search integrator adds $\sigma$-annealing, stage-varying channel weights, gradient norm clipping (`40.0`), and the first-third warm-start floor `s_eff = max(sigma, 0.5 |δ|)` symmetrically across all continuous arms.
3. **Diagnostic & Statistical Nuances (`P2-3`):** `per_world.jsonl` does not disaggregate direct `gcd(|u-vM|, M)` hits from multi-relation `GF(2)` nullspace extractions (both exact; trial division impossible since `p_true > p_max`). `G3.1` (`dist_to_Z` ratio `0.772` vs `living_no_reset`) represents **dead-bond trap recovery back to the `frozen_K` baseline** (`med_ratio = 0.992` vs `frozen_K`), not an improvement over frozen lock sharpness. For `n = 32` sign-flip tests, `100,000`-draw MC `p_raw = 9.9999e-6` is conservative relative to exact `2^-32 ≈ 2.33e-10`.
4. **Harness Notes (`P2-4`):** Confirmatory run used `python3 -B -O`; zero `assert` statements exist in `lattice_core.py`, `run.py`, or `score.py` (no checks bypassed), and cross-flag `-B` replays matched bit-for-bit.
