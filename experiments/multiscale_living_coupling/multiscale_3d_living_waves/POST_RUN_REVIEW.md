# Experiment MS-4 Independent Post-Run Audit Record (`POST_RUN_REVIEW.md`)

Independent, cold-start cross-provider post-run scientific, formal, statistical, and bit-exact replay audit of the immutable **Experiment MS-4** (`multiscale_3d_living_waves`) sealed archive.

- **Independent Referee:** Codex `gpt-6.3-astra` (`reasoningEffort: xhigh`)
- **Final Audit Disposition:** **`CERTIFIED WITH GUARDRAILS` (`0 P0 · 0 P1 · 1 P2`)**
- **Sealed Verdict (Immutable, Preserved Verbatim):** **`FAIL`** (`3/4` gates PASS [`Gates 1, 2, 3` PASS; `Gate 4` FAIL], **`35/36` checks PASS**, **`13/13` Holm tests PASS** with `124W / 0L / 0T` paired endpoint comparisons across `47` unseen sealed worlds + `1` formal spot panel)
- **Promoted Evidence Tiers:**
  - **`PROVEN (Lean 4)`** — All `10/10` formal theorems in `Multiscale3DWaveHandoff.lean` under their stated mathematical premises (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only).
  - **`MEASURED (Audited)`** — Immutable `SEALED_CONFIRM` 3D finite-lattice archive (`ARCHIVE = 003d87292a733e05804e5b1f04d6435250a93f75`), explicitly recorded as a **partial pass (`35/36` checks, `3/4` gates, overall `FAIL`)**.
  - **Standalone Hardware-Dependent Benchmark** — Single-threaded interleaved `A-B-C / C-B-A` wall-clock receipt (`wallclock_bench.json`, `592983aa1e0aa3278837909415f5f3f438de565046f9f6ad961bf31f178ecddc`), arithmetic and all `8/8` thresholds independently verified (`89.51×` uniform and `66.66×` heterogeneous 3D slab speedup at `128³ = 2,097,152` living oscillators, `2` interleaved reps at `128³`, not rerun on referee hardware).

---

## 1. Provenance, Formal Spine & Dual-Mode Replay Receipts

| Artifact / Verification | Verified Receipt / Outcome |
|---|---|
| `PIN` commit (`git_clean_at_run = true`) | `d14d2b6e395887dd28e114d4a48735889b9d24e7` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`, diff = 4 result files only) | `003d87292a733e05804e5b1f04d6435250a93f75` |
| Locked 13-file `pre_run_bundle_sha256` | `98f7abcc92d52130aa7484408e6f8c173d4a7fa9cb6e77d48cf9b0c1cc33e59d` |
| `Foundation` `HEAD` (verified descendant of `9e20029718ac767e61c6493925d8ace924d93462`, `11/11` upstream hashes) | `36afff400ce929cda658c86b19389b1cd113ab7e` |
| `Multiscale3DWaveHandoff.lean` SHA-256 (`10/10`, `-B -O` & `-B`) | `9511809a8cb270e494ab6256423138f6107215e2d4d544c0dfd525e76f3ea37d` |
| `receipt.json` SHA-256 | `0e10d66a3fd579af9634705ad20d5b04d8f16ab8d9d9f33580c85281de938c74` |
| `per_world.jsonl` SHA-256 (`47` unique sealed worlds, `0` overlap with `DEV`) | `66ef8fbbe08748b3b28ebd692edbb31d7e46cb8d2e0b028ce7e99d0c8018a1c5` |
| `raw_arrays.npz` SHA-256 (`88/88` finite `float64` arrays) | `db3d9b8ebe3f402f6a951f669928c9550acd0655a111eeba8a0b78644a3171cf` |
| `summary.json` SHA-256 (`35/36` checks, `3/4` gates, `13/13` Holm) | `0f667f91f6248e8320d4d3dcb8c4c180f41c09ec0f88784dbdecb9df2ee77edc` |
| `receipts.sha256` SHA-256 (`3/3` sidecars verified) | `4755b9e9d25141d9ee9d709f706ecb817b26a980fd1b5c89d036c209817d2600` |
| Live unmodified unit & regression suite (`-B -O` & `-B`) | **`12/12` PASS** in both modes |
| Independent PIN-object spot replays (`7` worlds across all `7` subfamilies) | **`7/7` JSON + `11/11` NPZ arrays bit-exact** |
| Full-suite unmodified bit-exact replay (`-B -O` & `-B`) | **`4/4` archive files bit-exact** in BOTH modes |
| Absolute workstation path leaks across `19` tracked files | **`0` leaks** |

---

## 2. Independent Gate & Holm-Bonferroni Recomputation

All `36` acceptance checks and all `13` exact one-sided paired sign tests across the `4` pre-registered gate-level Holm families (`5, 2, 3, 3`) were recomputed from scratch from `per_world.jsonl` and a freshly generated PIN formal spot panel, matching `summary.json` identically:

| Gate | Checks | Holm Family Size | Paired Wins / Losses | Raw `p` / Holm `p` | Result |
|---|---:|---:|---:|---:|---|
| Gate 1 — Formal 3D Spot & Autonomous Mixed-Octree ODE | `10/10` | — | — | — | **PASS** |
| Gate 2 — Uniform `64³` 3D Waves & `32³` Damping Crossover | `11/11` | `5` | `60W / 0L` (`12` worlds × `5`) | `0.000244` / `0.001221` | **PASS** |
| Gate 3A — Heterogeneous `64³` Oblique 3D Slabs (Snell/Fresnel) | `4/4` | `2` | `16W / 0L` (`8` worlds × `2`) | `0.003906` / `0.007813` | **PASS** |
| Gate 3B — Heterogeneous `64³` 3D Spherical Ball Lenses | `6/6` | `3` | `24W / 0L` (`8` worlds × `3`) | `0.003906` / `0.011719` | **PASS** |
| Gate 4 — 3D Frustrated Seam vs. Pure-Gauge Decoy & Locality Horizon | `4/5` | `3` | `24W / 0L` (`8` worlds × `3`) | `0.003906` / `0.011719` | **FAIL** (`1` check) |
| **Total** | **`35/36`** | **`13/13`** | **`124W / 0L` paired comparisons** | **All `< 0.05`** | **FAIL (Partial Pass)** |

---

## 3. The Sole Failed Check (`g4a_3d_fault_tears_decoy_heals`) — Preserved Immutable

Across the `8` unseen Gate 4A sealed worlds (`6200400..6200407`), BOTH the frustrated fault and the true periodic zero-holonomy pure-gauge decoy (`decoy_holonomy_err == 0.0`) began at matched `0.500000 K*`:
- Every frustrated fault tore from `0.500000` to `4.0345 × 10⁻⁷ K*` on both dense GT and sparse 3-level (`max_sp_gt_diff == 0.0` at terminal saturation, `3.04%` active DOF, `100%` fault capture), while blind frozen stayed at `0.500000 K*`.
- Every pure-gauge decoy healed dynamically above frozen (`+0.4427` to `+0.4671 K*`, mean **`0.9538 K*`**, `8W/0L`, `p_holm = 0.0117`), **except `3` worlds whose fault plane lay near the steepest initial slope of `χ(x)` finished slightly below the `0.9500` finite-time floor at `T = 8.8`**:
  - `g4_seam3d_6200402`: `0.942713 K*` (independent terminal slope `+0.00963 K*/t`, still actively healing)
  - `g4_seam3d_6200405`: `0.945820 K*` (independent terminal slope `+0.00911 K*/t`, still actively healing)
  - `g4_seam3d_6200407`: `0.946037 K*` (independent terminal slope `+0.00906 K*/t`, still actively healing)
- **Scientific disposition:** Preserved 100% immutable without altering sealed code or thresholds. Extending the observation window belongs strictly to a separately registered future experiment if desired.

---

## 4. Non-Blocking Finding (`P2-1`) & Mandatory Reporting Guardrails

1. **`P2-1` — Shared Rewiring RNG Seed in Gate 4B (`physics.py` line `2956`):** Arithmetic seed derivation `seed * 100 + round(p_rw * 1000)` collided on `620045500` between `6200450 @ p=0.50` and `6200453 @ p=0.20`, inducing nested masks between those two settings. Zero `DEV`/`SEALED` leakage, zero Holm impact, monotonicity unaffected; future experiments must hash `(seed, p_rw)` via domain-separated tuples/strings instead of arithmetic addition.
2. **Paired Endpoint Count Clarity:** The `124W / 0L` wins are paired endpoint comparisons across shared worlds (`12` Gate 2 + `8` Gate 3A + `8` Gate 3B + `8` Gate 4A), NOT `124` independent experimental worlds.
3. **Fault Terminal Saturation vs. Trajectory Equivalence:** Both sparse and dense faults saturate at the `1e-6` absolute coupling floor (`4.0345 × 10⁻⁷ K*`), producing `max_sp_gt_diff = 0.0` at `t = T`; mid-rollout (e.g. `6200402` step `32`), normalized patch means differed by `5.57 × 10⁻⁶`. Report exact terminal patch agreement, not identical mid-rollout trajectories.
4. **Gate 4A Causal Scope:** Fault and pure-gauge decoy share matched initial bond bruising (`0.50 K*`) but differ in local phase mismatch magnitude; isolating pure topology at matched local mismatch magnitude requires an additional control.
5. **3-Level vs. 2-Level Accuracy–Compression Trade-Off:** On Gate 2 (`64³` uniform waves), 3-level beats 2-level by `1.42×` in persistent memory (`19.20×` vs `13.52×`) and `1.40×` in force-edge work (`28.00×` vs `19.98×`) on `12/12` worlds, while the finer 2-level control retained slightly lower phase RMS, velocity RMS, and residual energy on `12/12` worlds.
6. **Weighted vs. Unweighted 3D Slab Lifting Parity:** On Gate 3A (`64³` oblique slabs), weighted `65×65` KKT strictly lowered straddling-block Dirichlet energy on `8/8` worlds (`p_holm = 0.00781`), while full-rollout curved 3D Gaussian-beam `th_rms` remained near parity (`0.012932` weighted vs `0.012653` unweighted, preserved in `exploratory_notes`).
7. **Formal vs. Empirical Scope & Hardware Receipt Scope:** Lean Theorems 1–10 hold deductively under their stated continuous/algebraic premises (they do not prove finite-horizon healing thresholds or universal adaptive-solver conformance); Gate 4B measures implied refinement occupancy on evolved rewired networks; `wallclock_bench.json` (`128³` uses `2` interleaved reps) is hardware-dependent timing evidence kept separate from the deterministic SHA-256 physics archive.
