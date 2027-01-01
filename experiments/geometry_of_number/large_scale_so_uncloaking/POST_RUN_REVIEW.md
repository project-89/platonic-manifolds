# Experiment `R-J22` Independent Post-Run Review & Provenance Record

- **Experiment:** `R-J22` (`large_scale_so_uncloaking` + `large_scale_so_uncloaking_proof`)
- **Evidence Tier:** `PROVEN (Lean 4)` + `MEASURED (Audited)`
- **Pre-Registered Verdict:** **`PASS`** — **`4/4` gates, `36/36` checks, `5/5` structural invariants** (`112` sealed worlds)
- **Cold-Start Independent Post-Run Audit (Claude Opus 5.6, `effort: high`):** **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 9 non-blocking P2 notes`)

---

## 1. Plain-English Summary of the Audit

1. **What was tested?** Cracked two-dimensional sheets, three-dimensional cubic crystals, and girth-six diamond slabs were buried inside dense random false connections with all coordinates and labels stripped away. We tested whether one purely local living process — rotating multi-dimensional frames coupled to self-adjusting bonds with a single brief uniform wake-up nudge halfway through — could survive four hard challenges: recovering a mixed atlas of two different crystals simultaneously without the denser one crowding out the sparser one, rescuing large three-dimensional crystals (`1,024` to `8,192` sites) from fragmenting into detached shards, cracking the heavy-clutter three-dimensional spin-glass cliff by increasing internal frame dimensionality, and uncovering girth-six diamond slabs where both triangle and square loop checks are blind.
2. **Did it pass?** Yes — `36/36` pre-registered checks across all `4/4` gates and `5/5` structural invariants passed on the first sealed confirmatory run, cross-flag replay reproduced all four archive files bit-for-bit, and an independent cold-start audit recomputed every statistic, all `195` raw arrays, exact replays, and a completely separate pure-NumPy integrator from scratch with zero discrepancies (`CERTIFIED PASS`).
3. **Why did it behave that way?** Local agreement avoids global spectral crowding (each site aligns only with its neighbors, so Band A's `192` top eigenvalues cannot drown out Band B). Raising oscillator dimensionality `D` concentrates random false alignments as `1/D²` so heavy clutter evaporates cleanly where `D = 8` or `D = 12` collapsed. And on large 3D crystals, one brief blind pulse reunites stranded multi-site shards (`51 → 1` at `1k`, `135 → 0` at `4k`, `62 → 0` at `8k`).
4. **What limits matter?** (a) Girth-matched static loop checks (`sq4` or `hex6`) still tie or beat the living law on raw edge-classification F1 (`0` wins, `35` ties, `21` losses across the `56` pooled worlds) — the living law's distinction is `O(deg)` local continuous-time cost, beating global spectral projectors of rank `<= 256` (`56/56`), and dynamically evaporating bonds. (b) On large `4k`/`8k` crystals, crack uncloaking is **interior-only** (`0/3` dark rims at `4k`, `0/1` at `8k`) because a few stray surface atoms bridge the outer rims. (c) The blind pulse is not needed on clean girth-6 diamond (where unpulsed evolution is already `1.000` and `450–3,600×` darker), and the `(100)` vs `(111)` cleavage contrast reflects early `(100)` surface-atom trapping that survives the pulse rather than pulse-driven escape on `(111)`.

---

## 2. Cryptographic Chain of Custody & Independent Audits

| Provenance Item | Verified Value |
|---|---|
| Repository Branch | `research/faithful-gauge-coherence-capital` |
| Upstream `Foundation` Pin (`LargeScaleSOUncloaking.lean`) | Ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` (exact SHA-256 verified on all `10/10` imported upstream files; local `foundation` checkout later advanced on unrelated Rung-3 files to `400aca3f` with all `10/10` pinned files byte-identical) |
| Lean 4 Proof (`6/6` decls, `0 sorry`, `-DwarningAsError=true`, standard axioms only) | `LargeScaleSOUncloaking.lean` SHA-256 `fadfaa87c94a2a7b74b23f3e7c53822b2076f209d5b916e29019fa6c50dfb8b8` |
| Pre-Run Audit Round 1 (Cold-Start Opus 5.6) | `FIX BEFORE PIN` (`0 P0 / 4 P1 / 9 P2`; added `hex6` & `sq4` across all gates, expanded projectors to `proj_512`/`proj_256` & per-world `projbest`, retired `[1_050_000, 1_099_999]`, switched to `SeedSequence`, unified smoke/confirm stats) |
| Pre-Run Audit Round 2 (Cold-Start Opus 5.6) | Conditional approval (`0 P0 / 2 P1 / 5 P2`, zero simulation changes; full `29`-world DEV smoke replayed byte-identically from scratch). Both non-simulation fixes applied before `PIN`: retired `[1_100_000, 1_109_999]` (unit test moved strictly to DEV seed `1_019_999`; sealed range `[1_110_000, 1_159_999]`) and tightened `PROTOCOL.md` holonomy thesis wording. |
| Locked 12-File `pre_run_bundle_sha256` | `fc3554dbc64c9166d96d4574f0cb0e2c04d22db141dc2d4a8cc3e19533c0ad9d` |
| Clean `PIN` Commit | `cc55b53fedc9cb76cfff2a726cde3ea885c30305` |
| Immutable `ARCHIVE` Commit (`HEAD~1 == PIN`, 4 archive files only) | `f9bef0dd027b16d3e73f382abdeafbcfc866588f` |
| `per_world.jsonl` SHA-256 (`112` rows, `109` distinct sealed seeds in `[1_110_000, 1_159_999]`) | `0078c44fb0cbb2b2775868a482fdd0a94333c098e0d7be29c4d22d30fd19d698` |
| `raw_arrays.npz` SHA-256 (`195` arrays, `6,758,861` bytes) | `c354131bbe3d0a4c51237a4b80ebad23edde60a6b6dee9287e246754f55113de` |
| `summary.json` SHA-256 | `a6b740c0451d60487f905375b482a55e8af86b8cdbc91d2c30c072f60b10ec63` |
| `receipts.sha256` SHA-256 | `44f7aabaaed36d70da8a47da3efe2a7b90df9b4fc9d9906ea280ab31d1fe2244` |
| Author Primary `--confirm` (`-B -O`, `workers=6`) | `OVERALL=PASS`, `4/4` gates, `36/36` checks, `5/5` invariants (`13327.2s`) |
| Author Full 112-World Cross-Flag Replay (`-B` without `-O`, from `PIN`) | **`REPLAY_VERIFY_OK: 4/4 files byte-identical.`** (`10094.2s`) |
| Cold Post-Run Audit (Opus 5.6) | **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 9 P2`) |

### Clean-Room Verification Summary (Opus 5.6 Post-Run Audit)
- **Git & receipts:** `f9bef0dd^ == cc55b53f` (`PIN`), `PIN → ARCHIVE` diff contains strictly the `4` added files in `results/`, bundle SHA-256 recomputed from Git blobs matches `fc3554db…c0ad9d` across all `12/12` files at both commits, `receipts.sha256` `3/3 OK`, `summary.json` records `git_head == PIN` and `git_bundle_clean == true`, and zero local workstation paths appear anywhere across all `16` committed files.
- **Independent statistical & raw-array recomputation:** All `112` rows lie strictly in `[1_110_100, 1_114_803]` with unique `(subgate, seed)` pairs and `derived_seed_scheme == "SeedSequence([seed, stream_id])"`, all finite & bounded (`max orth_err = 3.2e-12`). All `36/36` gate checks recoded verbatim from `PROTOCOL.md` passed and matched `summary.json`; all `26/26` raw and Holm-adjusted `p`-values verified in **exact rational arithmetic** (`0.0` diff; largest Holm `p`: `0.0391` Gate 2, `0.0273` Gate 3, `0.0234` Gate 4; pooled sign test `56/56`, `p = 1.39e-17`, smallest margin `+0.0207`). All `195/195` arrays in `raw_arrays.npz` verified by independent metric code (`0` diff on F1, fixed F1, AUROC, seam, clusters; `<= 5.6e-13` on conductances) and `verify_raw_npz_parity == True`.
- **Exact replays & independent NumPy integrator:** `6/6` sealed worlds (`g1_foundations`, `g2_hetero_noisy_r5`, `g3_3d_5x_clean_r6`, `g4_dia111_noisy_r0`, `g4_dia111_heavy_r3`, `g4_dia100_cleavage_r2`) replayed byte-identically (`0.0` array diff) with a freshly compiled kernel. A completely independent pure-NumPy integrator (bypassing `so_clr_kernel.cpp`) reproduced `g3_3d_4x_noisy_r2` (`4.4e-12`), `g4_dia111_heavy_r7 D=20` (`1.4e-12`), `g4_dia100_cleavage_r2` (`3.3e-12`), and `g3_t2_decay_3d2x_r2` no-pulse (`4.8e-13`) with zero surviving bonds changed. (The `4k` and `8k` giant worlds were verified by author full 112-world `-B` replay and auditor raw-array metric recomputation.)
- **Lean 4 kernel re-check:** Re-run directly under `lean -DwarningAsError=true` (`6/6` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, proof SHA-256 matches `receipt.json`). Theorems formalize idealized analytical statements and do not prove finite-size convergence from random initializations.

---

## 3. Non-Blocking P2 Findings, Conductance Breakdown & Mandatory Honest Reporting Guardrails

All 9 P2 notes and per-world outlier disclosures from the independent post-run audit are preserved permanently here and carried directly into `README.md` and `PRIME_MANIFOLD_ROADMAP.md`:

### Crack Conductance Breakdown Across Challenging Arms (`1.0 = intact crystal`)

| Arm | Rim `≤ 1e-3` | Rim median / max | Interior `≤ 1e-3` | Interior max |
|---|---:|---:|---:|---:|
| `1k` (`N = 1,024`, `n = 8`) | `7/8` | `3.1e-5` / `0.186` | `8/8` | `1.2e-4` |
| `4k` (`N = 4,096`, `n = 3`) | **`0/3`** | `0.136` / `0.535` | `2/3` | `0.080` |
| `8k` (`N = 8,192`, `n = 1`) | **`0/1`** | `0.353` | `1/1` | `1.9e-4` |
| `3D 4×` noisy (`D = 16`, `n = 8`) | **`3/8`** | `0.248` / `0.709` | `8/8` | `7.8e-6` |
| `3D 5×` clean (`D = 20`, `n = 8`) | `7/8` | `3.7e-7` / `0.218` | `8/8` | `5.0e-6` |
| `Dia111` noisy (`D = 16`, `n = 8`) | `5/8` | `1.3e-6` / `0.403` | `6/8` | `5.4e-3` |
| `Dia111` heavy (`dc = 6, D = 20`, `n = 8`) | **`4/8`** | `0.014` / **`1.418`** | `5/8` | **`0.269`** |

### Nine Non-Blocking P2 Notes & Mandatory Guardrails

1. **P2-1 — Large-scale uncloaking is interior-only:** No `4k` (`0/3`) or `8k` (`0/1`) world has a dark outer rim (`rim_g = 0.090–0.535` at `4k`, `0.353` at `8k`) due to stray surface-atom bridges (Theorem 5). On `g2_scale_4k_3d_r1`, interior conductance is `0.080` with `3` detached interior ports (the gate passes on the median `2.90e-5`, with `r0 = 2.90e-5` and `r2 = 2.68e-5`). The `8k` flagship (`int_g = 1.89e-4`) is a single world (`n = 1`).
2. **P2-2 — Girth-matched loop checks are never beaten on edge F1:** Across the `56` pooled primary recovery worlds, against the girth-matched static cycle check (`sq4` on cubic/atlas, `hex6` on diamond), the living law records `0` wins, `35` ties (at `1.000`), and `21` losses. The unanimous `56/56` (`p = 1.39e-17`) headline applies strictly to spectral projectors of rank `<= 256` (`projbest256`).
3. **P2-3 — High-rank spectral projectors nearly close or overtake the gap on single/high-rank regimes:**
   - **Atlas (`N = 1,024`):** `proj_384` and `proj_512` reach `0.995–0.999` (clean & noisy) vs `1.000` for `living_pulse` once `k` clears the combined multi-band rank.
   - **`1k` single 3D crystal:** `proj_256` averages `0.9968` vs `0.9985` for `living_pulse`, and beats `living_pulse` on `1/8` worlds (`g2_scale_1k_3d_r6`: `0.9971` vs `0.9928`).
   - **`4k` single 3D crystal:** `proj_128` beats `living_pulse` on `2/3` worlds (means `0.9943` vs `0.9933`; `k > 128` skipped at `32,768×32,768`).
4. **P2-4 — Oracle vs. fixed-threshold (`K/K* > 0.5`) F1:** Primary `F1` uses an oracle-optimal cutpoint per world (giving every static baseline maximal threshold credit). At the non-oracle fixed threshold `0.5`, `4k` averages `0.979` (`min 0.968`), `8k` is `0.981` (both below `0.99`), and `3D 5×` has minimum `0.958` (`g3_3d_5x_clean_r0`).
5. **P2-5 — The blind pulse adds nothing on clean `(111)` diamond:** All `8/8` matched `nopulse` worlds on `g4_dia111_clean` already achieve `F1 = 1.0000` with `0` detached sites, and their cracks settle `~450–3,600×` darker than the pulsed arm at `T_2 = 180`.
6. **P2-6 — The `(100)` vs. `(111)` contrast does not show pulse-driven escape on `(111)`:** Post-hoc DEV checks (`4` seeds/geometry) showed `(100)` retains the exact same count of seam bonds with and without the pulse while `(111)` has none either way — consistent with `(100)` traps forming before the pulse and remaining stable under it (Theorem 3(2)). The `0.02` seam threshold is below one bond out of `32` (`r0` has `1` surviving seam bond at `0.0312`), and every surviving seam bond in `(100)` touches a detached vertex (stray boundary atoms, not a globally healed crack).
7. **P2-7 — The `>= 100×` `T_2 = 180 → 360` decay is a median result:** It holds individually in `8/8` worlds for `4× 2D`, and in `6/8` worlds for `3D 2×` noisy (`r0` drops `94×` and `r2` drops `15.7×`, ending at `1.8e-4`). At `T_2 = 180`, matched `nopulse (T = 300)` is darker in all `8/8` `4× 2D` worlds (`~760×` darker median, before `pulse360` overtakes it at `4.84e-9`).
8. **P2-8 — Narrow scope of two auxiliary controls:** The paired fine-`dt = 0.0125` audit (`|ΔF1| = 0.0000`) runs on `3` clean `3D 4×` worlds already at `1.0000` and does not probe noisy or boundary arms. The `N = 1,024` pure expanders achieve `0` active triangles (out of `217–235` present) while retaining `1,095–1,110` active edges and `73–87` longer cycles (`β_1`) — they are triangle-free, not empty.
9. **P2-9 — Approximate clutter regularity & compiler toolchain notes:** Configuration-model pairing with simple-graph fallback produces approximately `d_c`-regular clutter (e.g., degrees `24–36` in a sampled `5×` world) rather than strictly `d_c`-regular graphs. Compiler and Accelerate library versions are not logged in `summary.json`, and `_find_cxx` inspects `PATH` first (so environments with a non-Xcode `clang++` shim ahead of `/usr/bin` must put `/usr/bin` first on `PATH` for fresh compilation).

### Per-World Outliers Explicitly Disclosed
- `g2_scale_4k_3d_r1`: `int_g = 0.0798` (`3` detached interior ports; `rim_g = 0.0903`).
- `g3_3d_4x_noisy_r2`: `F1 = 0.9634`, `1` two-site shard (`11` detached sites), `1/32` seam bonds alive (`seam_k_mean = 0.0312`), `rim_g = 0.709` (`int_g = 1.07e-6`).
- `g4_dia111_noisy_r1` & `r3`: `rim_g = 0.398` & `0.403` (`2/8 = 25%` vs DEV estimate `~18%`; `int_g = 2.69e-7` & `5.35e-3`).
- `g4_dia111_heavy_r3`: `F1 = 0.9630`, `10` detached sites (`0` multi-site shards), `rim_g = 0.603`, `int_g = 2.08e-4`.
- `g4_dia111_heavy_r4`: `F1 = 0.9728`, `1` three-site shard (`9` detached sites), `seam_k_mean = 0.0625`.
- `g4_dia111_heavy_r7`: `F1 = 0.9856`, `rim_g = 1.418` (higher than an intact crystal via rim clutter bridges; `int_g = 2.00e-5`).
