# Experiment `R-J21` — Escaping the Dead-Bond Trap & Breaking Triangle Blindness

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Overall Pre-Registered Verdict: **`PASS`** (`4/4` gates, `34/34` checks, `5/5` invariants) · Independent Cold-Start Post-Run Audit (Claude Opus 5.6): **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 6 P2`)*

## Story Emerging from the Data

In our previous experiment (`R-J20`), we buried a cracked two-dimensional crystal sheet inside thick random clutter and watched a living network of rotating frames burn the clutter away to reveal both the sheet and its hidden electrical crack. Up through moderate clutter that worked cleanly, yet at heavier clutter a subtle failure appeared: a few vulnerable sites along the sheet's outer rim lost their true neighbors early and got pinned onto single stray clutter wires. Because our living bond rule lets unaligned connections decay toward zero, once a site lost its true bonds it fell into a dead-bond trap — its genuine neighbors went completely silent and could no longer pull it back home. At the same time, two honest questions remained wide open: on a flat noise-free sheet full of triangles, a simple one-pass triangle consistency check already solved edge labeling perfectly, and higher-rank spectral methods began catching up at heavy clutter.

We tested whether one simple, blind physical remedy could break the dead-bond trap without ruining the crack or adding any labels, coordinates, or tuning knobs: slow bond pruning slightly while keeping the network completely autonomous, then deliver a single instantaneous, uniform wake-up pulse to every connection in the entire graph — genuine sheet links, broken crack links, and random clutter links alike — before turning the pulse completely off and letting the network settle on its own. We also asked whether that exact same living rule could uncover a buried three-dimensional cubic crystal that contains zero triangles at all (where any one-pass triangle test is mathematically blind), both clean and bent by curved random gauge noise, while marking the exact heavy-clutter cliff where the physics genuinely breaks down.

The sealed test cleared every single pre-registered gate and check on the first run, and an independent cold-start audit confirmed every number and raw array from scratch. Holding a permanent floor on all bonds instead of a brief pulse failed completely, welding the hidden crack shut on every single world just as our formal proof predicted. By contrast, one brief blind pulse freed trapped vertices across heavy clutter: compared directly against an identical living network run for the exact same duration without the pulse, the pulse rescued roughly nine-tenths of the stranded vertices, lifted sheet recovery cleanly at five and six times clutter, and cut rim leaks sharply. Just as honestly, the causal controls revealed a clear physical trade-off: waking all random clutter up halfway through leaves a faint decaying background residue at the end of the run, so when measuring strictly from shielded interior ports, unkicked worlds that stayed intact actually reached an even quieter floor than pulsed worlds.

The sharpest breakthrough arrived on buried three-dimensional cubic crystals with zero buried triangles. There, one-pass triangle consistency collapsed to blind guesswork, and even high-rank spectral projectors degraded noticeably under curved noise — whereas our single unchanged living rule recovered both clean and noisy three-dimensional crystals virtually flawlessly and exposed the hidden two-dimensional crack running through the middle of every world. On completely random clutter with no buried crystal at all, the living network pruned itself all the way down to a loop-free spanning tree with zero triangles and zero closed loops of any length (while still carrying ordinary tree current, reminding us that electrical separation only means something alongside manifold recovery). Finally, pushing the three-dimensional crystal up to four times clutter exposed a genuine, crisp failure boundary where the entire living network fragmented and simple spectral projectors beat it decisively — confirming that our local pulse estimate is a useful design rule rather than a universal capacity law.

The next steps follow straight from these measurements: add matched slow-bond no-pulse controls at four times clutter and in three dimensions to isolate how much of those wins come from the pulse versus gentler settling alone, extend post-pulse settling time to see whether the faint residual background fades completely away, and study what sets the global collapse cliff on heavy-clutter three-dimensional lattices.

---

## Technical Details & Receipts

### 1. Formal Spine (`PROVEN (Lean 4)`) & Cryptographic Provenance

- **Lean 4 Companion:** [`OppositeWorldTrapEscape.lean`](../opposite_world_trap_escape_proof/OppositeWorldTrapEscape.lean) (`6/6` kernel-verified declarations, `0 sorry`, `-DwarningAsError=true`, axioms $\subseteq [\text{propext}, \text{Classical.choice}, \text{Quot.sound}]$, pinned `Foundation` commit `6d86e6164ef358d3e4145f704f972f19e81f1d16`, SHA-256 `71bbccdcffa2e5d369713f699331a14fe7a6c6e13e06293c6e87d9843993bc85`).
  1. `constant_floor_no_go_trap_and_recloaking` — antipodal `O(D)` trap persistence below `K*/d_s` & Dirichlet re-cloaking lower bound under a permanent bond floor `K >= β K*`.
  2. `blind_renucleation_two_inequality_quartic_window` — static, local, single-captor design window motivating `β = 0.35` (`1/d_s < β < d_s / √(d_c · 16/(r²-16))`, explicitly a local heuristic omitting the other `d_c - 1` pulsed clutter wires, NOT a global capacity law).
  3. `cluster_capture_escape_and_autonomous_post_pulse_ascent` — rigid antipodal cluster destabilization + exact post-pulse continuous-time `SO(D) + Foundation.CLR` monotone Free-Capital ascent (`dF_mat / dt >= 0`).
  4. `bipartite_3d_cubic_zero_triangles_and_conductance_law` — `0` buried triangles on bipartite 3D `NN` cubic lattices and exact `G_hom = (L_y L_z / (L_x - 1)) K*`.
  5. `collective_noise_averaging_and_holonomy_cubing_law` — `1/d_s` neighbor noise averaging vs `3×` triangle-cycle variance and `(exp(-σ²/2))³ = exp(-3 σ²/2)` holonomy attenuation.
  6. `interior_port_leaf_shield_and_foundation_anchor_rj21` — zero-current unpinned degree-1 leaf dissipation + `Foundation.CliffordMotherPrimitive` / Module-92 anchor.
- **Pre-Run Bundle (`11` files):** `pre_run_bundle_sha256 = 293660918f7837f830a0b17a2d7b7d5b4fdf912be62f51ce219082cef28b3702`
- **Locked `PIN` Commit:** `4befca4880899bd1857e7f9cc24e7ae91cd0a679` (after cold-start Opus 5.6 R1 `0/7` → R2 `APPROVED FOR PIN`, `0 P0 / 0 P1`)
- **Immutable `ARCHIVE` Commit:** `751868af8d3ae769ad16c487d69c6be89bb1d487` (`HEAD~1 == PIN`, 4 archive files only, `78` rows = `75` distinct seeds in sealed `[950_000, 999_999]`, `elapsed = 1612.6s`)
  - `per_world.jsonl`: `36cb5dc224e7646e979b096ecb242f2dcdc2b271a0596be9f713030a0f2c78c5`
  - `raw_arrays.npz`: `35f6bb16631aa41fe996a9f8c13254ffb240a7b8254d536b307a4dc76739a210` (`111` arrays)
  - `summary.json`: `b728b9dcc8ab252a425c0030e3ca3fa7e6551d228e198edf5ee75aa4257524b6`
- **Bit-Exact Replay & Post-Run Audit:** Full 78-world cross-flag replay (`-B` vs `-B -O`) from `PIN`: **`REPLAY_VERIFY_OK: 4/4 archive files bit-exact`** (`1328.6s`). Independent cold-start Opus 5.6 audit ([`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)): **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 6 P2`, `111/111` arrays and `21/21` raw & Holm `p`-values recomputed clean-room, `10/10` spot replays byte-identical).
- **Interactive Dashboard:** [`results/geometry_of_number/opposite_world_trap_escape/comparison.html`](../../../results/geometry_of_number/opposite_world_trap_escape/comparison.html)

---

### 2. Unified Physics Law

Pure `SO(8)` `CliffordMotherPrimitive + Foundation.CLR` (`r = 5.0, D = 8, η_U = 8.0, η_K = 0.30, dt = 0.025`, zero neural networks, zero labels, zero coordinates, zero permanent floor, zero rate switching):
- **Stage 1 (`T_1 = 120.0`):** Autonomous living settling from `U(0) ~ Haar(SO(8))`, `K(0) = K* ≈ 1.474270`.
- **Instantaneous Blind Pulse (`t = 120.0`):** `K_e ← max(K_e, 0.35 K*)` applied identically to every edge in the graph.
- **Stage 2 (`T_2 = 180.0`, total `T = 300.0`):** Pure autonomous `Foundation.CLR` settling (`floor = 1e-12`, `dF_mat / dt >= 0`).

---

### 3. Sealed Confirmatory Scoreboard (`4/4` Gates, `34/34` Checks, `5/5` Invariants)

#### Gate 1 — Foundations, Post-Pulse RK2 Ascent & Exact Kernels (`8/8 PASS`)
- 18-stage Gauss CF max err `6.66e-16`, `|R_U1(K*) - 2 K*/5| = 1.11e-16`.
- Antipodal `SO(8)` Hessian: Thm 1 (`ε = 0.10 K*`) `-0.09214` (err `1.18e-9`); Thm 2 (`β = 0.35`) `+0.13821` (err `5.37e-8`).
- Post-pulse unsplit `Cayley-RK2` (`T = 6, dt = 0.005`): `0` monotonicity violations, `bal_err = 4.33e-9`, `max_orth_err = 1.35e-13`, `rk2_order_ratio = 0.19989 <= 0.25`.
- Strict IEEE-754 Numba `SO(8)` kernel vs direct `np.add.at`: `max_u_err = 4.11e-15`, `max_k_err = 6.66e-16`, `g_err = 0.0`; short-horizon vs RK2 (`T = 4`): `k_err = 5.12e-4`, `u_err = 7.69e-3`.
- 3D bipartite `8×8×4` geometry: `0` buried triangles, `d_bulk = 6`, `d_rim = 5`, `G_hom` rel err `0.0`; noise variance ratio `0.04249` (theory `1/24 = 0.04167`), cubing err `1.11e-16`.

#### Gate 2 — Causal Pulse Controls, Constant-Floor No-Go & Leaf Shield (`12/12 PASS`)

| Arm (`N = 256`, 2D `NN+NNN`) | `n` | Oracle `F1` | Fixed `F1` | `AUROC` | Rim Uncloaked (`≤ 1e-3`) | Median `rimG` | Int Uncloaked (`≤ 1e-3`) | Median `intG` | Detached Verts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4×` `living_pulse`** | 8 | **1.0000** | **1.0000** | **1.0000** | **8/8** | `3.80e-5` | 8/8 | `2.28e-5` | **0** (`0` clusters) |
| `4×` `constant_floor` (`≥ 0.35 K*`) | 8 | 0.3093 | 0.0979 | 0.5377 | **0/8** | **30.26** (`min 29.35`) | 0/8 | 19.53 | 2048 (re-cloaked) |
| `4×` `legacy_rj20_no_pulse` (`T=300`) | 8 | 0.9961 | 0.9961 | 0.9965 | 6/8 | `4.93e-10` (`max 0.271`) | 8/8 | `2.73e-10` | 11 clusters |
| **`5×` `living_pulse`** | 10 | **0.9994** | **0.9984** | **0.9996** | **10/10** | `9.13e-5` | 10/10 | `5.48e-5` | **2** |
| `5×` `slow_k_no_pulse` (matched `T=300`) | 10 | 0.9938 | — | — | 7/10 | `1.98e-6` (`max 0.262`) | **10/10** | **`1.76e-8`** | 21 |
| **`6×` `living_pulse`** | 8 | **0.9931** | **0.9920** | **0.9957** | **6/8** | `5.32e-5` (`max 0.658`) | 8/8 | `3.19e-5` | **17** |
| `6×` `slow_k_no_pulse` (matched `T=300`) | 8 | 0.9367 | — | — | 0/8 | `0.333` (`max 1.39`) | **7/8** | **`2.98e-8`** | 219 |
| `4×` `intact_sheet` (`living_pulse`) | 6 | 1.0000 | 0.9986 | 1.0000 | — | `min 0.9539` | — | — | — |
| `4×` `pure_expander` (`living_pulse`) | 6 | — | — | — | `0` tri, `0` cycles (`β₁=0`) | `mean 1.372` | — | — | `243.2` tree edges |

- **Causal Holm-adjusted `p`-values (`10/10 < 0.05`):** `4×` floor vs pulse (`p_holm = 0.0273` sign-flip & McNemar), `4×` vs `proj_32` F1 (`0.0273`), `5×` pulse vs `slow_nopulse` F1 (`0.0273`, `7W/3T/0L`), `5×` vs `proj_32` F1 & AUROC (`0.0088`), `6×` pulse vs `slow_nopulse` F1 (`0.0273`, `8W/0T/0L`), `6×` vs `proj_32` F1 & AUROC (`0.0273`), `4×` seam vs intact `rimG` (`0.00333`).
- **Leaf shield (`g2_leaf_shield_leaking_rim`):** `13/36` `5× + 6×` runs leaked at the rim (`mean 0.4358 → int mean 0.0107`); `10/13` kept interior ports attached (`8` no-pulse, `2` pulse: `rim median 0.2583 → int median 2.98e-8, max 7.53e-4`), with genuine pulse-arm shielding seen specifically on `g2_6x_r6` (`0.658 → 4.26e-5`).

#### Gates 3 & 4 — 3D Bipartite Crystals (Zero Triangles), Noisy 2D, Fine-`dt` & Honest `3D 4×` Breakdown (`8/8` + `6/6 PASS`)

| Regime (`N = 256`) | `n` | `pulse` F1 (Fixed) | `pulse` AUROC | `pulse` med `G` | `tri_hol` F1 (AUROC) | `proj_32` F1 | `proj_64` F1 | `proj_128` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **3D Clean (`2×`, `0` tri)** | 8 | **1.0000** (1.0000) | **1.0000** | `1.25e-5` (`FWT 43.9`) | `0.4731` (`0.4566`) | 0.9075 | 0.9366 | 0.9209 |
| **3D Noisy (`2×`, `σ=0.30`, `0` tri)** | 8 | **0.9995** (0.9995) | **0.9992** | `1.21e-5` (`FWT 44.8`) | `0.4731` (`0.4716`) | 0.8466 | 0.8853 | 0.8820 |
| **3D Intact (`2×`)** | 6 | 1.0000 | 1.0000 | `min 0.99994` | — | — | — | — |
| **2D Noisy (`3×`, `σ=0.35`)** | 8 | **1.0000** (0.9969) | **1.0000** | `6.52e-5` (`FWT 65.7`) | **1.0000** (`1.0000`) | 0.9691 | 0.9945 | 0.9991 |
| **2D `5×` Fine-`dt` (`0.0125`)** | 3 | 0.9982 (prod 0.9978) | — | `5.46e-5` (`max 2.74e-4`) | — | — | — | — |
| **3D Breakdown (`4×`, `dc=24`)** | 6 | **0.4532** (FAIL) | — | **2.130** (`256/256` det) | 0.3122 | **0.5770** | **0.6295** | **0.6486** |

- **Gate 3 Holm `p`-values (`7/7 < 0.05`):** Clean & noisy 3D beat `triangle_holonomy` (`p_holm = 0.0234`, `8/8`) and `proj_32` on F1 & AUROC (`p_holm = 0.0234`, `8/8`); seam vs intact `p_holm = 0.00233`; `15/16` clean+noisy 3D worlds have `0` detached clusters. On 3D (`16/16`), `living_pulse` also beats `proj_64` and `proj_128` unanimously on BOTH F1 and AUROC.
- **Gate 4 Holm `p`-values (`4/4 < 0.05`):** Noisy 2D beats `proj_32` F1 and `polar_D` (`0.6777`) F1 & AUROC (`p_holm = 0.0117`, `8/8`). Pooled `50/50` primary seam worlds beat `proj_32` on F1 (`p_raw = 8.88e-16, p_holm = 3.55e-15`), `50/50` beat `proj_64` on F1 (`45W/5L` on AUROC), and `49W/1T/0L` vs `proj_128` on F1 (`42W/1T/7L` on AUROC, where `proj_64/128` beat pulse on `6×` mean AUROC `0.9972/0.9995 vs 0.9957`). Max primary seam `mean_k_seam_rel = 1.22e-5 <= 1e-3`.

---

### 4. Mandatory Scope & Honest Reporting Guardrails

1. **No isolated pulse claim at `4×` or in 3D:** `4×` compares against `constant_floor` and `legacy_rj20_no_pulse` (`η_K, dt, T=300` bundle, `6/8` uncloaked, post-hoc `F1 p = 0.0625`, uncloaking `p = 0.25`); Gate 3 tests the unified `living_pulse` law as a whole without a separate 3D no-pulse ablation.
2. **Interior uncloaking is NOT a pulse win:** `slow_k_no_pulse` uncloaks `10/10` (`1.8e-8`) at `5×` and `7/8` (`3.0e-8`) at `6×`, quieter than the pulse's `~10⁻⁵` post-pulse decay tail.
3. **Imperfect rim worlds disclosed:** `47/50` primary rims (and `50/50` interiors) satisfy `G <= 1e-3`: `g2_6x_r5 (1.26e-3)`, `g2_6x_r6 (0.658, > its own no-pulse 0.404; int = 4.26e-5)`, and `g4_nnn_noisy_r0 (1.03e-3, <= 5e-3 max)`.
4. **2D triangle parity & higher-rank AUROC:** One-pass triangle holonomy achieves `1.000` on all `34/34` 2D worlds (`0W/26T/8L` for pulse), and `proj_64/128` beat pulse on AUROC at `6×`.
5. **Honest `3D 4×` failure & Theorem 2 scope:** `living_pulse` genuinely fails at `3D 4×` (`F1 = 0.453, G = 2.13`, losing `6/6` to `proj_16/32/64/128`) even though Theorem 2's static local single-captor inequality holds.
6. **Pure-expander conductance, oracle F1, & finite-size scope:** Pure expanders conduct (`1.372`) despite `0` triangles and `0` cycles; primary `F1` is oracle-threshold (`fixed_f1` logged alongside; intact `g2_intact_4x_r2` lost `16/976` edges at `0.5`); `N = 256` synthetic worlds (`6–10` worlds/arm); zero claims toward integer factorization, cryptography, or the Riemann Hypothesis.

---

### 5. Exact Bit-Exact Replay Commands

```bash
# 1. Verify Lean 4 companion (against pinned Foundation 6d86e616)
python3 -B -O experiments/geometry_of_number/opposite_world_trap_escape_proof/check.py \
  --foundation /path/to/foundation_at_6d86e616

# 2. Run unit tests (-B -O and -B)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -O -m unittest \
  experiments.geometry_of_number.opposite_world_trap_escape.test_opposite_world_trap_escape -v

# 3. Verify archived SHA-256 receipts
(cd results/geometry_of_number/opposite_world_trap_escape && shasum -a 256 -c receipts.sha256)

# 4. Bit-exact 78-world replay (must be checked out at PIN commit 4befca4880899bd1857e7f9cc24e7ae91cd0a679)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u -B -m \
  experiments.geometry_of_number.opposite_world_trap_escape.run \
  --verify-replay /path/to/results/geometry_of_number/opposite_world_trap_escape --confirm --workers 10
```
