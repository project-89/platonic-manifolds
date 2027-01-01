# Experiment `R-J22` — Large-Scale Coordinate-Free Uncloaking, Spectral Occlusion, Girth-6 Diamond, & the `SO(D)` Clutter Scaling Law

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Overall Pre-Registered Verdict: **`PASS`** (`4/4` gates, `36/36` checks, `5/5` invariants, `112` sealed worlds) · Independent Cold-Start Post-Run Audit (Claude Opus 5.6): **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 9 non-blocking P2 notes`)*

## Story Emerging from the Data

In our previous experiment (`R-J21`), a single purely local living law — rotating multi-dimensional frames coupled to self-adjusting bonds with one brief uniform wake-up pulse halfway through — freed trapped vertices in heavy clutter and uncovered a buried three-dimensional cubic crystal containing zero triangles. Yet four deep questions remained wide open: could a single living network handle two *different* buried crystals at once without the denser one drowning out the sparser one? Would the brief wake-up pulse actually matter when scaling a buried three-dimensional crystal up to thousands of sites? Why did our eight-dimensional oscillators collapse on four-times-clutter three-dimensional crystals, and can higher-dimensional frames crack that cliff? And what happens on a three-dimensional diamond crystal whose shortest closed loops are six steps around — where *both* triangle checks and square checks are completely blind?

We tested all four questions at once across a hundred and twelve freshly sealed, completely scrambled worlds with zero neural networks, zero supplied coordinates, and zero edge labels, backed by six kernel-checked Lean 4 theorems and a strict IEEE-754 compiled engine. Every single pre-registered gate and check passed on the first sealed run, cross-flag replay reproduced every output file bit for bit, and an independent cold-start audit verified all raw arrays, exact statistics, replays, and a separately written simulator from scratch (`CERTIFIED PASS`).

Mechanically, four crisp lessons emerged from the data:
- **Local agreement sidesteps global spectral crowding.** When we buried two denser two-dimensional sheets alongside two sparser three-dimensional crystals inside the same thousand-site tangle of random false wires, the denser sheets monopolized the top hundred-plus global wave patterns of the network, leaving low- and mid-rank spectral projectors largely blind to the co-embedded three-dimensional crystals. Because our living network only checks agreement between immediate neighbors, every site solved its own local neighborhood cleanly — recovering all four crystals and uncloaking all four hidden cracks on every single clean and noisy world without global competition.
- **One brief blind pulse prevents catastrophic sharding at scale — while surface-area leakage stays real.** Scaling a noisy three-dimensional crystal from one thousand up to four thousand and eight thousand sites caused an unpulsed living network to shatter into hundreds of stranded sites and dozens of multi-site shards. One brief uniform nudge reunited the bulk crystal almost completely — wiping out every single multi-site shard across all four-thousand- and eight-thousand-site worlds — while revealing a sharp physical limit: as the outer electrode faces grow larger, a few stray surface atoms inevitably latch onto random crossing wires, so outer-rim conductance still leaks on every large crystal even while interior ports remain tightly shielded and dark.
- **Richer internal frames push past the heavy-clutter cliff.** Lifting internal frame dimension concentrates random false alignments tighter and tighter around zero, whereas fixed-rank global spectral methods face a dimension-independent overlap ceiling. Raising the frame dimension cracked both clean and noisy four-times-clutter three-dimensional crystals, pushed all the way through five-times clutter, and rescued heavy-clutter diamond where narrower frames broke down — while extending post-pulse settling verified that the faint background clutter tail fades away exponentially by orders of magnitude.
- **Girth-six diamond separates strictly local continuous-time physics from short-loop checking.** On three-dimensional `(111)`-cleavage diamond slabs with zero triangles, zero squares, and zero pentagons, both three-step and four-step loop checks fell to pure guesswork, whereas our exact same living law recovered both clean and noisy diamond crystals, beat every tested spectral projector, and contrasted sharply with `(100)`-cleavage diamond whose sparser cut traps stray seam atoms.

Just as importantly, the data and independent audit draw clear, honest boundaries: matched static loop checks (`sq4` on cubic/atlas, `hex6` on diamond) still tie or slightly edge out the living law on raw edge-classification score on every hard arm; high-rank spectral projectors (`proj_384`/`proj_512` on the atlas, `proj_128`/`proj_256` on single large crystals) catch up or overtake it on edge F1 once their rank exceeds the buried crystal spectrum; large-crystal uncloaking holds only from interior ports rather than raw outer rims; and on clean diamond the wake-up pulse is unnecessary because unpulsed settling is already spotless and far darker. The clear next frontiers are taming surface-atom rim capture at large scale, running multi-world replications at eight thousand sites and beyond, and designing dynamic or non-stationary arenas where static one-pass loop checks cannot maintain or physically reshape the network.

---

## Technical Details & Receipts

### 1. Formal Spine (`PROVEN (Lean 4)`) & Cryptographic Provenance

- **Lean 4 Companion:** [`LargeScaleSOUncloaking.lean`](../large_scale_so_uncloaking_proof/LargeScaleSOUncloaking.lean) (`6/6` kernel-verified declarations, `0 sorry`, `-DwarningAsError=true`, axioms $\subseteq [\text{propext}, \text{Classical.choice}, \text{Quot.sound}]$, pinned `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream file SHA-256 checks, proof SHA-256 `fadfaa87c94a2a7b74b23f3e7c53822b2076f209d5b916e29019fa6c50dfb8b8`).
  1. `spectral_rank_overflow_obstruction_and_local_gauge_freedom` — two-band projector trace budget `E(Sᶜ) ≤ k - E(S)` (`32 < 192, 64 < 192, 128 < 192 < 256` matching the exact `192` Band-A eigenvalues above `λ = 6.0`) vs. simultaneous component-wise local `SO(D)` alignment `c_e = 1`.
  2. `so_d_clutter_variance_concentration_and_bbp_contrast` — Haar `1/D²` quadratic trace concentration and `dc / D` linear scaling vs. `D`-independent algebraic BBP-type overlap surrogate `1 - (d_c - 1)/d_s²`.
  3. `girth6_diamond_111_zero_short_cycles_and_cleavage_stability` — exact `n_3 = n_4 = n_5 = 0` (girth `≥ 6`) on `(111)`-cleavage Lonsdaleite diamond plus `(111)` (`d_seam = 3`, `3 β > 1`, unstable antipodal trap) vs. `(100)` (`d_seam = 2`, `2 β < 1`, locally stable antipodal trap) Hessian sign contrast.
  4. `post_pulse_exponential_residual_decay_and_ascent` — continuous-time post-pulse `SO(D) + Foundation.CLR` monotone Free-Capital ascent (`dF_mat/dt ≥ 0`) and fixed-subcritical exponential decay of residual clutter conductance.
  5. `surface_area_rim_leak_scaling_and_interior_leaf_shield` — monotonic surface-area rim-capture scaling `1 - (1 - p)^A` vs. zero-current unpinned degree-1 leaf shielding.
  6. `foundation_clifford_clr_anchor_rj22` — explicit anchor to `Foundation.CliffordMotherPrimitive` and `Module 92` (`CLR`).
- **Pre-Run Bundle (`12` files):** `pre_run_bundle_sha256 = fc3554dbc64c9166d96d4574f0cb0e2c04d22db141dc2d4a8cc3e19533c0ad9d`
- **Locked `PIN` Commit:** `cc55b53fedc9cb76cfff2a726cde3ea885c30305` (after cold-start Opus 5.6 R1 `0/4/9` → R2 conditional approval `0/2/5` with full byte-identical DEV smoke replay and 2 non-simulation fixes applied pre-PIN)
- **Immutable `ARCHIVE` Commit:** `f9bef0dd027b16d3e73f382abdeafbcfc866588f` (`HEAD~1 == PIN`, 4 archive files only, `112` rows = `109` distinct sealed seeds in untouched `[1_110_000, 1_159_999]`, `elapsed = 13327.2s`)
  - `per_world.jsonl`: `0078c44fb0cbb2b2775868a482fdd0a94333c098e0d7be29c4d22d30fd19d698`
  - `raw_arrays.npz`: `c354131bbe3d0a4c51237a4b80ebad23edde60a6b6dee9287e246754f55113de` (`195` arrays)
  - `summary.json`: `a6b740c0451d60487f905375b482a55e8af86b8cdbc91d2c30c072f60b10ec63`
  - `receipts.sha256`: `44f7aabaaed36d70da8a47da3efe2a7b90df9b4fc9d9906ea280ab31d1fe2244`
- **Bit-Exact Replay & Post-Run Audit:** Full `112`-world cross-flag replay (`-B` without `-O` vs `-B -O`) from `PIN`: **`REPLAY_VERIFY_OK: 4/4 files byte-identical.`** (`10094.2s`). Cold-start Opus 5.6 Post-Run Audit ([`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)): **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 9 P2`, `195/195` raw arrays & `26/26` rational-exact raw & Holm `p`-values verified, `6/6` exact replays byte-identical, `4/4` independent pure-NumPy integrator checks `<= 4.4e-12`).
- **Interactive Dashboard:** [`results/geometry_of_number/large_scale_so_uncloaking/comparison.html`](../../../results/geometry_of_number/large_scale_so_uncloaking/comparison.html)

---

### 2. Unified Pure-Physics Law

Pure `SO(D)` `CliffordMotherPrimitive + Foundation.CLR` (`r = 5.0, η_K = 0.30, dt = 0.025, η_U = 1.0 · D` holding physical frame relaxation rate `η_U / D = 1` invariant across `D ∈ {8, 12, 16, 20}`; zero neural networks, zero labels, zero coordinates, zero permanent bond floor, zero rate switching), compiled via strict IEEE-754 C++ CSR engine `so_clr_kernel.cpp` (`-O3 -std=c++17 -ffp-contract=off`):
- **Stage 1 (`T_1 = 120.0`):** Autonomous living settling from `U(0) ~ Haar(SO(D))` (`SeedSequence([seed, 100 + D])`), `K(0) = K* ≈ 1.474270`.
- **Instantaneous Blind Pulse (`t = 120.0`):** `K_e ← max(K_e, 0.35 K*)` applied identically to every edge.
- **Stage 2 (`T_2 = 180.0`, total `T = 300.0`):** Pure autonomous `Foundation.CLR` settling (`K_floor = 1e-12`, `dF_mat/dt ≥ 0`; extended to `T_2 = 360.0` on the Gate 3 exponential-decay arm along the same trajectory).

---

### 3. Sealed Confirmatory Scoreboard (`4/4` Gates, `36/36` Checks, `5/5` Invariants)

#### Gate 1 — Foundations, Lean Verification, C++ Parity, RK2 & Geometry (`8/8 PASS`)
- 18-stage Gauss CF max err `6.66e-16`; `|R_U1(K*) - 2 K*/5| = 1.11e-16`.
- Thm 1 spectral occlusion: `E_A = 128.0000`, `E_B = 4.24e-29`, simultaneous local `SO(8)` lock err `1.11e-15`.
- Thm 2 Haar variance rel err: `1.78%` (`D = 8`), `0.34%` (`D = 16`), BBP-surrogate identity err `5.55e-17`.
- Thm 3 `8×4×4` `Dia111`: exact `n_3 = 0, n_4 = 0, Tr(A^5) = 0, is_bipartite = True`, `d_bulk = 4, d_rim = 3`, `G_hom` rel err `1.32e-16`; antipodal Hessian `(111) = +0.004607` vs `(100) = -0.027643` (err `3.74e-8`).
- Thm 4 post-pulse unsplit `Cayley-RK2` (`T = 6, dt = 0.005`): `0` monotonicity violations, `bal_err = 1.24e-8`, `max_orth_err = 1.23e-13`, `O(dt²)` order ratio `0.1997 <= 0.25`.
- Strict IEEE-754 C++ CSR vs direct `np.add.at` naive NumPy across `D ∈ {8, 16, 20}`: `max |ΔU| = 2.22e-15`, `max |ΔK| = 2.22e-16`, `1`-vs-`8` chunk diff `= 0.0` (bit-exact); short-horizon production vs RK2 (`T = 4`): `K_err = 4.03e-4`, `U_err = 3.20e-3`; 3D `G_hom` rel err `1.41e-16`.

#### Gate 2 — Two-Band Spectral Occlusion (`N = 1,024`) & Large-Scale 3D Sharding Ladder (`10/10 PASS`, `11/11` Holm `p <= 0.0391`)

| Arm | `n` | `pulse` F1 (Fixed) | `nopulse` F1 | `tri` F1 / AUC | `sq4` F1 | `proj_128` F1 | `proj_256` F1 | `proj_384/512` | Uncloaked / Conductance | Det / Multi-Site Shards |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Atlas Clean (`N=1,024`)** | 8 | **1.0000** (1.0000) | — | 0.725 (ManB 0.309, AUC 0.478) | 1.0000 | 0.727 (ManB **0.468**) | 0.970 (ManB **0.929**) | 0.998 / 0.999 | **8/8** (`4/4` cracks, med maxG `3.39e-5`) | `0` / `0` |
| **Atlas Noisy (`σ=0.30`)** | 8 | **1.0000** (1.0000) | — | ManB AUC 0.483 | 1.0000 | 0.725 (ManB **0.449**) | 0.958 (ManB **0.902**) | 0.995 / 0.998 | **8/8** (`4/4` cracks, med maxG `2.68e-5`) | `0` / `0` |
| **Atlas Intact / Pure Exp** | 4+4 | 1.0000 / — | — | — | — | — | — | — | Intact `minG = 0.931`; Exp `0` tri (`β₁=73–87`) | `0` / `0` |
| **`1k` 3D Noisy (`16×8×8`)** | 8 | **0.9985** (0.9985) | 0.9513 | AUC 0.499 | 1.0000 | 0.9912 | 0.9968 | — | Rim `7/8 ≤ 1e-3` (`3.1e-5`); Int **`8/8`** (`2.7e-5`) | **`13` vs `420`** / **`1` vs `51`** |
| **`4k` 3D Noisy (`16³`)** | 3 | **0.9933** (0.9786) | 0.9217 | AUC 0.500 | 1.0000 | **0.9943** | skipped | — | Rim **`0/3`** (`0.136`); Int `2/3` (`med 2.9e-5`, max `0.080`) | **`77` vs `1,013`** / **`0` vs `135`** |
| **`8k` 3D Noisy (`32×16²`)** | 1 | **0.9966** (0.9807) | 0.9470 | AUC 0.500 | 1.0000 | skipped | skipped | — | Rim **`0/1`** (`0.353`); Int **`1/1`** (`1.89e-4`) | **`27` vs `420`** / **`0` vs `62`** |

#### Gate 3 — Cracking `3D 4×–5×` via `SO(D)` Scaling & `T_2` Exponential Tail (`9/9 PASS`, `7/7` Holm `p = 0.0273`)

| Arm (`N = 256`) | `n` | Low-`D` F1 | High-`D` `pulse` F1 (Fixed) | `projbest` F1 (`32..256`) | `sq4` F1 | Rim med / max (`≤1e-3`) | Int med / max (`≤1e-3`) | Multi-Site Shards |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`3D 4×` Clean (`dc=24`, `D=8→16`)** | 8 | 0.4330 | **0.9995** (0.9995) | 0.9255 | 1.0000 | `4.0e-7` / `5.6e-7` (`8/8`) | `2.9e-7` / `4.0e-7` (`8/8`) | `0` (`0/8`) |
| **`3D 4×` Noisy (`σ=0.25, D=16`)** | 8 | — | **0.9867** (0.9839) | 0.8919 | 1.0000 | `0.248` / `0.709` (`3/8`) | **`1.8e-6` / `7.8e-6` (`8/8`)** | med `0` (`1` in `r2`) |
| **`3D 5×` Clean (`dc=30`, `D=12→20`)** | 8 | 0.5582 | **0.9926** (0.9842) | 0.8988 | 1.0000 | `3.7e-7` / `0.218` (`7/8`) | **`2.6e-7` / `5.0e-6` (`8/8`)** | **`0` (`0/8`)** |
| **`2D 4×` `T_2: 180→360` (`D=8`)** | 8 | — | 1.0000 | — | — | `5.2e-5 → 4.8e-9` (`8/8`, `10,800×`; `np = 6.9e-8`) | — | `0` |
| **`3D 2×` Noisy `T_2: 180→360` (`D=8`)** | 8 | — | 1.0000 | — | — | `5.8e-5 → 5.4e-8` (`8/8`, `1,070×`; `np = 2.9e-4`) | — | `0` |

#### Gate 4 — Girth-6 3D `(111)`-Diamond (`n_3 = n_4 = n_5 = 0`), `(100)` Cleavage, Heavy `dc = 6`, Fine-`dt` & Pooled `56/56` (`9/9 PASS`, `8/8` Holm `p <= 0.0234`)

| Arm (`N = 256`) | `n` | Low-`D` F1 | `pulse` F1 (Fixed) | `tri` / `sq4` AUC | `hex6` F1 | `projbest` F1 (`32..256`) | Rim med / max (`≤1e-3`) | Int med / max (`≤1e-3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Dia111` Clean (`dc=4, D=16`)** | 8 | — | **1.0000** (1.0000) | `0.482` / `0.486` | 1.0000 | 0.9667 | `4.0e-7` / `5.3e-7` (`8/8`) | `2.9e-7` / `3.9e-7` (`8/8`) |
| **`Dia111` Noisy (`σ=0.25, D=16`)** | 8 | — | **0.9979** (0.9974) | `0.492` / `0.489` | 1.0000 | 0.9390 | `1.3e-6` / `0.403` (`5/8`, mean `0.100`) | `4.2e-7` / `5.4e-3` (`6/8`) |
| **`Dia111` Intact (`dc=4, D=16`)** | 4 | — | **1.0000** (1.0000) | — | — | — | `min 1.0000` | `min 1.0000` |
| **`Dia111` Heavy (`dc=6`, `D=12→20`)** | 8 | 0.6253 | **0.9855** (0.9813) | `0.497` / `0.501` | 1.0000 | 0.8558 | `0.014` / **`1.418`** (`4/8`) | `1.1e-4` / **`0.269`** (`5/8`) |
| **`Dia100` Cleavage (`d_seam=2, D=16`)** | 4 | — | 0.9636 (0.9589) | — | — | — | `0.536` (`med seamK = 0.155`, `48` det) | `3.0e-6` / `0.090` |
| **Fine-`dt` Audit (`dt=0.0125, 3D 4×`)** | 3 | — | 1.0000 (`|ΔF1|=0`) | — | — | — | `4.1e-7` / `8.3e-7` (`3/3`) | `2.9e-7` / `6.0e-7` (`3/3`) |
| **Pooled Primary vs `projbest256`** | **56** | — | **`56/56` wins** (`p = 1.39e-17`, min margin `+0.0207`) | — | `0W/35T/21L` vs `sq4`/`hex6` | — | `med seamK = 2.00e-9`, `mean = 5.58e-4`, `max = 0.0312` | — |

---

### 4. Mandatory Scope & Honest Reporting Guardrails (P2-1 through P2-9)

1. **Large-scale uncloaking is interior-only:** `0/3` `4k` worlds and `0/1` `8k` world have dark outer rims (`rim_g = 0.090–0.535`); `g2_scale_4k_3d_r1` has `int_g = 0.080` (`3` detached interior ports), and `8k` is `n = 1`.
2. **Girth-matched static loop checks are never beaten on edge F1:** Across the `56` pooled worlds, `living_pulse` scores `0` wins, `35` ties, and `21` losses against `sq4`/`hex6`; the `56/56` (`p = 1.39e-17`) win count applies strictly to spectral projectors of rank `≤ 256`.
3. **High-rank spectral projectors close or overtake on edge F1:** Atlas `proj_384`/`proj_512` reach `0.995–0.999`; `1k` `proj_256` (`0.9968`) wins `1/8` worlds (`r6`); `4k` `proj_128` (`0.9943`) beats `living_pulse` (`0.9933`) on `2/3` worlds.
4. **Oracle vs. fixed `0.5` F1:** At fixed `K/K* > 0.5`, `4k` averages `0.979` (`min 0.968`), `8k` is `0.981`, and `3D 5×` has `min 0.958`.
5. **No pulse gain on clean `Dia111` & `(100)` trap timing:** Clean `Dia111` `nopulse` already scores `1.0000` (`0` det) and is `450–3,600×` darker; `(100)` seam traps form pre-pulse and survive it on detached surface atoms (`r0` has `1/32` seam bond alive) rather than healing the bulk crack.
6. **`T_2` median decay & auxiliary control scope:** `>= 100×` drop holds `8/8` in `4× 2D` and `6/8` in `3D 2×` (`r0: 94×`, `r2: 15.7× → 1.8e-4`), and at `T_2 = 180` `nopulse` is `~760×` darker in `8/8` `4× 2D` worlds; fine-`dt` covers only `3` clean `1.000` worlds; `N = 1,024` pure expanders have `0` active triangles but retain `1,095–1,110` active edges (`β_1 = 73–87`).
7. **Approximate clutter regularity & compiler note:** Configuration-model + fallback clutter is approximately `d_c`-regular (e.g., degrees `24–36` in a sampled `5×` world); put `/usr/bin` ahead of any custom `clang++` shim on macOS `PATH` when compiling fresh. Zero claims regarding integer factorization, cryptography, or the Riemann Hypothesis.

---

### 5. Exact Bit-Exact Replay Commands

```bash
# 1. Verify Lean 4 companion (against pinned Foundation ancestor 73607b2f)
python3 -B -O experiments/geometry_of_number/large_scale_so_uncloaking_proof/check.py \
  --foundation /path/to/foundation

# 2. Run unit tests (-B -O and -B)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -O -m pytest -v \
  experiments/geometry_of_number/large_scale_so_uncloaking/test_large_scale_so_uncloaking.py

# 3. Verify archived SHA-256 receipts
(cd experiments/geometry_of_number/large_scale_so_uncloaking/results && shasum -a 256 -c receipts.sha256)

# 4. Bit-exact 112-world replay (must be checked out at PIN commit cc55b53fedc9cb76cfff2a726cde3ea885c30305)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -u -B -m \
  experiments.geometry_of_number.large_scale_so_uncloaking.run \
  --verify-replay /path/to/archived/results --replay-mode confirm --workers 6
```
