# Experiment MS-4: 3D Volumetric Multi-Level Living Wave Handoff, Equilibrium-Normalized Lens-Rim Cure, & 3D Seam Bridge

**Evidence Tiers:**
- **Formal 3D Spine (`Multiscale3DWaveHandoff.lean`):** **`PROVEN (Lean 4)`** (`10/10` theorems, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]`, `Foundation >= 9e2002971` / verified at `36afff400`, `11/11` upstream hashes).
- **Sealed Confirmatory Archive (`results/.../multiscale_3d_living_waves/`):** **`MEASURED (Audited)`** — **`CERTIFIED WITH GUARDRAILS` (`0 P0 · 0 P1 · 1 P2`)** by cold-start Codex `gpt-6.3-astra` post-run audit, recorded explicitly as a **strong partial pass (`35/36` checks PASS, `3/4` gates PASS, `13/13` Holm tests PASS `124W/0L`, overall pre-registered verdict `FAIL` due to `1` finite-horizon check)**.
- **Standalone 3D Wall-Clock Scaling (`wallclock_bench.json`):** Hardware-dependent interleaved `A-B-C / C-B-A` single-threaded timing receipt (`8/8` thresholds PASS; `89.51×` uniform & `66.66×` heterogeneous slab speedup at `128³ = 2,097,152` living oscillators).

**Philosophy:** 100% pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights; always a living coupled-oscillator lattice ($\dot{K}_e \neq 0$) under `CliffordMotherPrimitive` + unified alignment-coupled `CliffordCLR`.

---

## Story Emerging from the Data

Experiment **MS-4** lifts the 2D multiscale living-wave framework (`MS-1` → `MS-2` → `MS-3`) into full **3D volumetric wave fields** (`L0: 1³ = 1 ↔ L1: 4³ = 64 ↔ L2: 16³ = 4,096` living oscillators per super-cube), directly curing `MS-3`'s lone sealed lens-rim failure (`g3_lens_5200256`) and closing every remaining guardrail from `MS-3` while formally bridging to the `Infinite Drumhead` (`R-J17`–`R-J20`) and `Euler` (`R-P27`–`R-P28`) tracks:

1. **Equilibrium-Normalized Bond Projection (`K_fine = α_c · K_eq`, Lean Theorem 4) Completely Cures `MS-3`'s Lens-Rim Failure in Full 3D:** Across `8` unseen `64³` 3D spherical ball lenses (`n = 1.465`), on 100% matched octree schedules with symmetric initial and surviving patch averages, equilibrium-normalized projection beats legacy scalar `k_int` unanimously (`8W/0L`, `p_holm = 0.0117`) by **`10.02×` on active-zone living bond RMS** (`0.158` vs `1.581`) and **`2.25×` on 3D wave RMS** (`0.0265` vs `0.0596`).
2. **Strictly Exterior 3D Spherical Ball-Lens Focusing & Direct 3D Snell Refraction:** Every unseen `64³` spherical ball lens focuses energy **strictly outside its back surface** (`x > cx + R`, `dist > R`, pure exterior fast medium) to **`3.71×` mean dense / `3.42×` mean sparse (`min 3.05×`, max rel err `13.1%`)** relative to the global full-volume maximum of a matched-initial-noise uniform control. On `8` unseen oblique `64³` slabs, direct 3D Snell refraction matches analytic Snell within **`0.330°`** (`0.087°` vs dense `64³` GT) with clean backward/forward energy separation, and matched-schedule living dynamics beats frozen (`η_k = 0`) by **`1.77×`** on active-zone bond RMS (`8W/0L`).
3. **True Single-Threaded 3D Real-Time Acceleration Up to 2 Million Living Oscillators:** With zero-omission persistent-state memory accounting (`0`-byte discrepancy verified across both `SparseOctreeState3D` AND `_evolve_sparse_3d`'s entire live stack frame!) and true `O(dt²)` time-symmetric Strang midpoint-phase coupled integration (`0.2497–0.2500` convergence across `θ, v, K`), free-running 3-level beats 2-level unanimously on `12/12` `64³` sealed waves (`19.20×` memory, `28.00×` force-edge work, `2.82%` active DOF) while preserving exact 3D kinetic neutrality (`|ΔT_kin| = 0.0` beating `fullv` `12W/0L`) — and scales on live single-threaded hardware to **`89.51×` speedup (`158.8s → 1.77s`, `7.53×` faster than 2-level, `114.6×` memory, `0.293%` DOF)** on **`128³ = 2,097,152`** uniform living oscillators and **`66.66×` (`116.5s → 1.75s`, `113.0×` memory)** on heterogeneous 3D slabs!
4. **Honest Finite-Horizon Partial Pass on Gate 4A (`min_decoy = 0.9427` vs `0.9500`, Preserved Immutable):** Starting from matched pre-bruised bonds (`0.50 K*`) on `8` unseen `32³` worlds, living `CliffordCLR` tore every frustrated fault down to `4.03 × 10⁻⁷ K*` (`max_sp_gt_diff = 0.0` at terminal saturation, `3.04%` DOF, `100%` fault capture, `16.00×` Schur vs rigid) while dynamically healing every true zero-holonomy pure-gauge decoy (`holonomy = 0.0`) up to **`0.9538 K*` mean** (`8W/0L` vs both fault and frozen `0.500 K*`, `p_holm = 0.0117`). Three worlds positioned on the steepest initial slope of `χ(x)` reached `0.9427–0.9460 K*` (still climbing at `+0.0091–0.0096 K*/t`) when `T = 8.8` ended — `0.0073` shy of the `0.9500` minimum floor, giving an honest `35/36` (`FAIL`) pre-registered verdict kept 100% immutable in the archive.

---

## Summary Table (`SEALED_CONFIRM`, `47` Unseen Worlds + `1` Spot Panel)

| Gate | Checks | Holm Tests | Key Audited Sealed Metrics | Verdict |
|---|---:|---:|---|---|
| **G1 — Formal 3D Spot & Autonomous Mixed-Octree ODE** | `10/10` | — | Spot residuals `0.0..9.1e-13`; RK2 `0.2496/0.2494/0.2473`; Hamiltonian drift `2.20e-5`; restore `0.0` | **PASS** |
| **G2 — Uniform `64³` (`262,144`) 3D Waves & `32³` Damping** | `11/11` | `5/5` (`60W/0L`) | `19.20×` zero-omission memory (`1.42×` vs 2-lvl), `28.00×` force-edge work (`1.40×` vs 2-lvl), `2.82%` DOF; `kn` beats `rigid` `1.26×` & `fullv` `12W/0L`; `105.3×` overdamped kinetic collapse | **PASS** |
| **G3A — Heterogeneous `64³` Oblique 3D Slabs** | `4/4` | `2/2` (`16W/0L`) | Direct 3D Snell error **`0.330°`** vs analytic (`0.087°` vs GT); `kn` beats `rigid` `1.32×` `v_rms` (`8W/0L`); weighted KKT Dirichlet optimal `8W/0L` (full-rollout `th_rms` parity `0.0129` vs `0.0127`) | **PASS** |
| **G3B — Heterogeneous `64³` 3D Spherical Ball Lenses** | `6/6` | `3/3` (`24W/0L`) | Strictly exterior focusing **`3.71×` GT / `3.42×` sparse (`min 3.05×`, `max rel err 13.1%`)**; **`eqnorm` beats `legacy_scalar` `10.02×` bond / `2.25×` wave (`8W/0L` unanimous)**; living beats frozen matched `1.77×` (`8W/0L`) | **PASS** |
| **G4 — 3D Frustrated Seam vs. Pure-Gauge Decoy & Horizon** | `4/5` | `3/3` (`24W/0L`) | Fault tears `0.50 → 4.03e-7` (`3.04%` DOF, `100%` capture, `16.00×` Schur vs rigid); decoy heals `0.50 → 0.9538` mean (**honest miss `min_decoy = 0.9427 < 0.95` on 3 worlds still healing at `+0.009/t`**); 3D locality horizon `0.068 → 1.000` (`100%` monotone) | **FAIL (`4/5`)** |
| **Standalone Hardware Scaling (`wallclock_bench.json`)** | `8/8` | — | **`128³` (`2,097,152` sites):** **`89.51×`** uniform (`114.6×` mem, `0.293%` DOF, `7.53×` vs 2-lvl) & **`66.66×`** het slab (`113.0×` mem, `0.336%` DOF, `5.68×` vs 2-lvl) | **PASS** |

---

## Key Guardrails & Honest Limitations (From Post-Run Audit)

- **Immutable Partial Pass (`35/36`, `FAIL`):** Never reinterpret Gate 4A's `0.9427` vs `0.9500` finite-horizon miss as a full pass; preserve verbatim alongside the `3/4` passing gates and `13/13` Holm wins (`124W/0L` paired endpoint comparisons across shared worlds).
- **3-Level vs. 2-Level Trade-Off:** On Gate 2 (`64³`), 3-level beats 2-level on memory (`1.42×`) and work (`1.40×`) on `12/12` worlds while the finer 2-level control keeps slightly lower phase/velocity RMS (`12/12`).
- **3D 4-Transverse-Face Slab `th_rms` Parity:** Weighted `65×65` KKT strictly minimizes 3D Dirichlet energy on `8/8` straddling blocks (`p_holm = 0.00781`), while full-rollout curved 3D Gaussian beam `th_rms` remains near parity (`0.012932` weighted vs `0.012653` unweighted).
- **Gate 4B Non-Blocking `P2-1` Seed Note:** Arithmetic rewiring seed collision `620045500` occurred between `6200450 @ p=0.50` and `6200453 @ p=0.20` (zero split leakage, zero Holm impact; future work will hash `(seed, p_rw)` tuples).
- **No Extrapolation Beyond Scope:** Results apply strictly to classical 3D coupled-oscillator wave lattices up to `128³ = 2,097,152` sites — zero claims regarding neural networks, quantum gravity, cryptography, integer factorization, or the Riemann Hypothesis.

---

## Provenance & Artifacts

- **Protocol:** `PROTOCOL.md`
- **Pre-Run Review (`R1–R3`, `0 P0 / 0 P1 / 0 P2`):** `REVIEW.md`
- **Post-Run Audit (`CERTIFIED WITH GUARDRAILS`, `0 P0 / 0 P1 / 1 P2`):** `POST_RUN_REVIEW.md`
- **Interactive Dashboard:** `comparison.html`
- **Replay Instructions:** `REPLAY.md`
- **`PIN` Commit:** `d14d2b6e395887dd28e114d4a48735889b9d24e7` (`pre_run_bundle_sha256 = 98f7abcc92d52130aa7484408e6f8c173d4a7fa9cb6e77d48cf9b0c1cc33e59d`)
- **`ARCHIVE` Commit:** `003d87292a733e05804e5b1f04d6435250a93f75` (`4/4` archive files bit-exact verified under BOTH `python3 -B -O` and `python3 -B`)
