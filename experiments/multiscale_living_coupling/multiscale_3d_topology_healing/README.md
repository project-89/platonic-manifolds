# Experiment MS-4B: 3D Gauge Topology Controls, Extended CLR Healing, & Living-Lattice Rate-Controlled Transient Self-Pinning (`multiscale_3d_topology_healing`)

**Pure Physics · Zero Neural Networks · Living Coupled-Oscillator Lattice ($\dot{K}_e \neq 0$)**
- **Formal Companion:** **`PROVEN (Lean 4)`** — `8/8` public theorems (`0 sorry`, `-DwarningAsError=true`, standard axioms only) in [`../multiscale_3d_topology_healing_proof/Multiscale3DTopologyHealingHandoff.lean`](../multiscale_3d_topology_healing_proof/Multiscale3DTopologyHealingHandoff.lean)
- **Empirical Suite (`SEALED_CONFIRM`):** **`MEASURED (Audited)`** — Immutable **`FAIL` (`3/4` gates · `19/20` checks · `13/13` Holm tests · `104W/0L`)** (`AUDIT PASSED WITH GUARDRAILS · 0 P0 / 0 P1 / 2 P2`, `4/4 BIT-EXACT OK` dual-mode replay)
- **Interactive Dashboard:** [`../../../results/multiscale_living_coupling/multiscale_3d_topology_healing/comparison.html`](../../../results/multiscale_living_coupling/multiscale_3d_topology_healing/comparison.html)

---

## 1. Plain-English Overview

Experiment `MS-4B` follows directly on `MS-4` (`multiscale_3d_living_waves`) to test four tightly focused questions on a three-dimensional living oscillator lattice whose couplings adapt continuously through alignment-coupled coherence dynamics:

1. **Does an extended window finish healing smooth pure-gauge decoys?** Yes — on every unseen world, smooth pure-gauge twists climbed past the high-coherence healing bar when observed longer, while obstructed faults tore cleanly and matched the sparse multilevel solver both mid-rollout (before hitting the numerical floor) and at completion.
2. **What happens when pure-gauge geometries and an obstructed fault start with the exact same seam mismatch and bruising?** Every tested pure-gauge seam (`ThinPG` localized bubble and `RampPG` full-plane ramp) dipped downward at first alongside the obstructed fault (`Fault`) because the starting seam stress was identical — and then unwound and rebounded back toward full health while the obstructed fault kept tearing apart.
3. **Does faster bond adaptation always help recovery?** Paradoxically, **no** — on the wide `RampPG` geometry at matched elapsed clocks, speeding up bond plasticity caused the seam to transiently self-pin into a much deeper weakness than slower plasticity because the bonds weakened before the surrounding oscillators had time to unwind. Comparing a matched-local-force `HalfPeriodPG` return wall against a non-trivial global `FlatWilson` cohomology sheet (`H¹(T³)`) further confirmed strong sensitivity to distant return geometry and global cycle holonomy.
4. **Why did the overall acceptance rule return `FAIL` (`19/20`)?** All three physics gates (`Gates 2, 3, 4`) and all `13/13` Holm-corrected paired tests passed without a single loss (`104W/0L`). The sole failure occurred in the separate frozen-Hamiltonian numerical control (`Gate 1`), where a single unseen random configuration exceeded the fixed absolute energy-oscillation ceiling at the locked timestep (`3.69 × 10⁻⁴` vs `1.00 × 10⁻⁴`, relative error `1.47 × 10⁻⁶`). Independent post-run Verlet, `DOP853`, time-reversal, and step-halving diagnostics confirm ordinary second-order symplectic discretization error (`4.0000×` reduction per halving) with no integrator bug; per immutability rules, the failed check and original ceiling remain permanently preserved.

---

## 2. Sealed Confirmatory Summary (`31` Unseen Worlds + Formal Spot Panel)

| Gate | Checks | Holm Tests (`8W/0L` each) | Key Sealed Measurements (`ARCHIVE = be957975`) | Verdict |
|---|---:|---:|---|---|
| **Gate 1 — Formal Spot Panel & 3-Axis ODE** | `5/6` | — | `8/8` Lean theorems (`0 sorry`); spot residuals `<= 3.55e-15`; damped `min_dL = +0.5764`; `O(dt²)` balance ratio `16.0002×`; `rk2_ratios = [0.249980..0.249981]`; `restart_diff = 0.0`; **miss:** `g1_ode3axis_6400102` `ham_drift_dt4 = 3.6947e-4 > 1e-4` | **FAIL** |
| **Gate 2 — Extended Horizon & Mid-Rollout Fidelity** | `5/5` | `4/4` (`p_holm = 0.015625`) | `k_decoy(T=16.8)` mean `0.9824` (`min = 0.9777 > min(T=8.8) = 0.9477`, `min_gain = +0.0155`); mid-rollout `|sp - gt| <= 1.34e-5`; `mean_dof = 3.15%`; pinned `L0` coverage `100%`; `Schur/rigid = 16.000×` | **PASS** |
| **Gate 3 — Matched-Seam-Mismatch Topology Contrasts** | `5/5` | `4/4` (`p_holm = 0.015625`) | Exact seam match (`err = 0.0`, `cos <= -0.085 < 0`); shared initial dip (`ThinPG <= 0.4308`, `RampPG <= 0.3658`) → rebound (`ThinPG` mean `0.9562`, `RampPG` mean `0.8711`) vs `Fault` (`<= 0.00446`, `422.6×` / `385.0×`); sparse `ThinPG` error `<= 4.57e-4` (`3.15%` DOF) | **PASS** |
| **Gate 4A — Matched-Time Self-Pinning & `H¹(T³)` Control** | `3/3` | `5/5` (`p_holm = 0.01953125`) | Matched `T=16`: `Ramp_slow >= 0.6809` vs `Ramp_fast <= 0.00661` (`162.0×`); matched `T=28`: `>= 0.9171` vs `<= 0.4533` (`3.39×`); `Thin_fast >= 0.9693` (`227.8×`); exact `0.0` local-force diff `HalfPeriodPG` (`0.2753`) vs `FlatWilson` (`0.1222`, `2.25×`, `8W/0L`) below `RampPG` (`0.8846`) | **PASS** |
| **Gate 4B — Collision-Free 3D Locality Horizon** | `1/1` | — | `24/24` unique SHA-256 rewiring tuples (`0` collisions); `100%` monotone active-DOF sweep (`7.57% → 99.28%` across `p ∈ {0, 0.05, 0.20, 0.50}`) | **PASS** |
| **Overall Immutable Suite** | **`19/20`** | **`13/13` (`104W/0L`)** | `git_clean_at_run = true`; `4/4 BIT-EXACT OK` (`-B -O` & `-B`); `AUDIT PASSED WITH GUARDRAILS (0 P0 / 0 P1 / 2 P2)` | **`FAIL` (Preserved)** |

---

## 3. Scientific Guardrails (Preserved Verbatim from Independent Audit)

1. **Immutable verdict.** “MS-4B SEALED_CONFIRM is an audited FAIL — 3/4 gates, 19/20 acceptance checks, 13/13 Holm tests, 104W/0L. The original thresholds, failed Hamiltonian check and archived receipts remain unchanged.”
2. **Formal boundary.** “The eight Lean 4 theorems establish exact results under their stated hypotheses. The exponential healing bound assumes its differential inequality, the self-pinning sign laws are instantaneous, and the Lyapunov theorem concerns a fixed graph with static gauge links. Finite-step adaptive rollouts require separate empirical verification.”
3. **Hamiltonian failure.** “The frozen Hamiltonian control exceeded the preregistered absolute drift ceiling at dt/4. Independent post-run diagnostics support second-order velocity-Verlet discretization error. Relative energy error, dt/8 refinement and longer-horizon observations are exploratory and confer no retrospective acceptance credit.”
4. **Extended healing.** “Gate 2 establishes recovery at the specified later observation time on fresh MS-4B worlds. It preserves the original MS-4 finite-horizon failure and does not establish a universal healing time or an exponential trajectory law.”
5. **Numerical floor and conductance.** “All Gate 2 terminal fault seams reached the numerical coupling floor in both dense and sparse simulations. Intermediate agreement provides the unsaturated fidelity evidence. The Schur-versus-rigid comparison measures conductance-drop separation on the same sampled strands, with a structural advantage for series resistance at weak links.”
6. **Sparse-grid scope.** “Gauge-touching regions were explicitly pinned at fine resolution. Across all 24 sealed sparse trajectories, 1,712 adaptation calls produced zero mesh changes. The sealed evidence establishes sparse fidelity with evolving couplings on these initialized multilevel partitions. Actual split and merge behavior is supported separately by regression tests.”
7. **Matched-seam causal scope.** “Gate 3 establishes finite-horizon divergence among the named Fault, ThinPG and RampPG geometries at identical initial seam mismatch and coupling. Surrounding gauge links and neighboring angular accelerations differ. Geometry-independent topological causation remains open.”
8. **Transient self-pinning.** “Gate 4A establishes rate-controlled transient suppression at matched elapsed times. Permanent irreversibility is unsupported. Recovery by T = 56 was observed in exploratory DEV probes only.”
9. **Cohomology control.** “HalfPeriodPG and FlatWilson match the initial seam forces exactly while differing in distant return forcing and global cycle holonomy. Their separation establishes a named matched-local-force contrast. Return-path-independent topological isolation remains open.”
10. **Locality horizon.** “Gate 4B establishes collision-free random streams across the 24 registered tuples and monotone estimated active degrees of freedom from evolved dense fields. Runtime speedup, memory savings and a universal locality threshold remain unverified.”
11. **Statistical scope.** “The thirteen one-sided paired sign tests use three preregistered Holm families of sizes 4, 4 and 5. No cross-gate multiplicity correction is claimed. The 104 wins reuse matched worlds across comparisons and cannot be interpreted as 104 independent worlds.”

---

## 4. Files, Replay & Provenance

- **Protocol & Audits:** [`PROTOCOL.md`](PROTOCOL.md) · [`REPLAY.md`](REPLAY.md) · [`REVIEW.md`](REVIEW.md) · [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- **Locked Engine & Tests:** [`physics.py`](physics.py) · [`worlds.py`](worlds.py) · [`run.py`](run.py) · [`score.py`](score.py) · [`test_multiscale_3d_topology_healing.py`](test_multiscale_3d_topology_healing.py)
- **Formal Lean 4 Spine:** [`../multiscale_3d_topology_healing_proof/Multiscale3DTopologyHealingHandoff.lean`](../multiscale_3d_topology_healing_proof/Multiscale3DTopologyHealingHandoff.lean) · [`../multiscale_3d_topology_healing_proof/check.py`](../multiscale_3d_topology_healing_proof/check.py) · [`../multiscale_3d_topology_healing_proof/receipt.json`](../multiscale_3d_topology_healing_proof/receipt.json)
- **Immutable Archive:** [`../../../results/multiscale_living_coupling/multiscale_3d_topology_healing/`](../../../results/multiscale_living_coupling/multiscale_3d_topology_healing/) (`per_world.jsonl`, `raw_arrays.npz`, `summary.json`, `receipts.sha256`, `comparison.html`)
- **Provenance Chain:** `PIN = ed2b9e7b6b0b4fa32ac2b86b44464d6073e2a5f4` → `ARCHIVE = be957975ce96c8c812f08694ee312eda506c658c` (`ARCHIVE^ == PIN`) · `pre_run_bundle_sha256 = 05602e786b775ecc978d86fec61f0c7b168eec66f57a968caca13633526f8899`

```bash
# Reproduce Lean 4 (8/8), unit tests (13/13), and dual-mode bit-exact replay (4/4):
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing_proof/check.py --foundation <path-to-foundation>
python3 -B -O -m unittest experiments/multiscale_living_coupling/multiscale_3d_topology_healing/test_multiscale_3d_topology_healing.py -v
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_topology_healing --workers 8
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_topology_healing --workers 8
```
