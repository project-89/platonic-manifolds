# Experiment MS-4B Cold-Start Post-Run Independent Audit (`POST_RUN_REVIEW.md`)

**Experiment:** `MS-4B` (`multiscale_3d_topology_healing`)
**Branch:** `research/ms4b-3d-topology-healing`
**Independent Post-Run Auditor:** Codex `gpt-6.3-astra` (`reasoningEffort = xhigh`, read-only cold-start audit)
**Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 2 P2`)
**Archived Immutable Verdict:** **`FAIL` (`3/4` gates · `19/20` checks · `13/13` Holm tests · `104W/0L`)**

---

## 1. Story Emerging from the Audit

The experiment asked whether a damaged three-dimensional living lattice can distinguish between a disturbance that can unwind naturally and a topological fault that traps a geometric obstruction, and whether speeding up connection adaptation always speeds up recovery.

The archived outcome is mixed, and the core physical phenomena survived strict independent cold-start scrutiny. Across every unseen world, recoverable pure-gauge disturbances dipped first under identical starting seam stress before unwinding and healing, while obstructed membrane faults tore down to near zero. Faster connection plasticity paradoxically delayed recovery on the wide ramp geometry at matched elapsed times because connections weakened faster than the surrounding phase field could realign, and return-path geometry strongly shaped the recovery trajectory.

The experiment honestly failed its overall acceptance rule on one numerical check in the separate frozen-Hamiltonian control, where finite-step energy departure exceeded the pre-registered absolute ceiling. Independent Verlet reconstruction, high-accuracy reference integration, time-reversal, and step-halving refinement all confirm ordinary second-order symplectic discretization oscillation rather than a physics or integrator bug, while properly conferring no retrospective acceptance credit.

---

## 2. Certified Evidence Tiers

| Component | Evidence Tier | Certified Status |
|---|---|---|
| Formal companion (`Multiscale3DTopologyHealingHandoff.lean`) | **`PROVEN (Lean 4)`** | `8/8` public theorems verified (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, exact receipt match in both `-B -O` and `-B`) |
| Archived empirical suite (`results/multiscale_living_coupling/multiscale_3d_topology_healing/`) | **`MEASURED (Audited)`** | Immutable **`FAIL` (`3/4` gates · `19/20` checks · `13/13` Holm · `104W/0L`)**; `4/4 BIT-EXACT OK` dual-mode replay; zero provenance or statistical defects |
| Post-run `dt/8..dt/32`, `T=48`, & mesh-instrumentation diagnostics | **`PRELIMINARY / EXPLORATORY`** | Independent diagnostic checks only; strictly excluded from the sealed verdict |

---

## 3. Independent Verification Matrix

| Check | Result | Independent Evidence |
|---|---|---|
| Git ancestry & immutability | **PASS** | `ARCHIVE^ == PIN` (`be957975^ == ed2b9e7b`); `PIN` added `13` files (`12` locked + `REVIEW.md`); `ARCHIVE` added strictly the `4` archive files with `0` edits to code, protocol, tests, or proofs |
| Recorded Git provenance | **PASS** | `git_clean_at_run = true`, `git_head_at_run = ed2b9e7b6b0b4fa32ac2b86b44464d6073e2a5f4` |
| Locked 12-file bundle SHA-256 | **PASS** | `05602e786b775ecc978d86fec61f0c7b168eec66f57a968caca13633526f8899` independently reproduced from Git blobs |
| Archive `receipts.sha256` | **PASS** | `3/3` archive digests (`per_world.jsonl`, `raw_arrays.npz`, `summary.json`) + sidecar digest matched |
| Split sealing & rewiring streams | **PASS** | `26` DEV vs `31` SEALED worlds (`0` ID/seed overlap); `24/24` distinct tuple digests and effective 128-bit RNG seeds; historical separation from `MS-1..MS-4` verified |
| Lean 4 kernel (`-B -O` & `-B`) | **PASS** | `8/8` declarations, `0 sorry`, standard axioms only, exact match to `receipt.json` (`d2d6d3d8...`) |
| Unit & regression suite (`-B -O` & `-B`) | **PASS** | `13/13` PASS in both optimized and standard modes (including `test_01`) |
| Bit-exact full-suite replay (`-B -O` & `-B`) | **PASS** | `4/4 BIT-EXACT OK` in both modes (`162.50 s` `-B -O`, `201.67 s` `-B`) |
| Independent acceptance recomputation | **PASS** | Standalone scorer (without importing production `score.py`) reproduced all `20` check names, values, flags, `14` spot-panel fields, and aggregate `FAIL (3/4 gates, 19/20 checks)` |
| Independent exact paired statistics | **PASS** | Exact $2^8$ sign enumeration reproduced all `13/13` tests (`8W/0L/0T` each, raw `p = 1/256 = 0.00390625`, Holm `p = 0.015625` on Gates 2–3 and `0.01953125` on Gate 4A) |
| NPZ integrity & path-leak audit | **PASS** | `40/40` Float64 arrays (`40,960` finite values, exact patch-mean consistency); `0` absolute workstation path leaks across all `17` tracked files |

---

## 4. Mechanical Diagnosis of the Lone Failure (`g1_ode3axis_6400102`)

On the unseen frozen-Hamiltonian control (`gamma = 0, eta_k = 0`, `world_id = g1_ode3axis_6400102`), the single failed check `g1_ode_3axis_hamiltonian_rk2_restart` measured `ham_drift_dt4 = 0.00036946574485341444` against the pre-registered absolute ceiling `0.0001`.

Independent reconstruction in canonical momentum coordinates plus high-accuracy `DOP853` reference integration and time-reversal testing established:
- **Initial / terminal energy:** `H(0) = 252.16073317672712`, `H(T) = 252.16036371098227` (relative endpoint error `1.4652 × 10⁻⁶`).
- **Exact implementation verification:** independent Verlet state discrepancy `3.11 × 10⁻¹⁵`, time-reversal discrepancy `5.55 × 10⁻¹⁷`, `DOP853` reference energy discrepancy `1.14 × 10⁻¹³`, checkpoint-restart discrepancy `0.0`, RK2 state convergence ratio `0.2499810504`.
- **Exact $O(\Delta t^2)$ convergence across 5 refinements (exploratory diagnostic):** `dt = 5.9115e-3`, `dt/2 = 1.4779e-3`, `dt/4 = 3.6947e-4`, `dt/8 = 9.2366e-5`, `dt/16 = 2.3092e-5`, `dt/32 = 5.7729e-6` (`dt/4 → dt/8` ratio `4.00000227`; `dt → dt/4` ratio `16.00018123`).
- **Extended-horizon oscillation (exploratory `T = 48`):** First energy-drift reversal occurred near `T = 0.825`, crossing `H(0)` near `T = 9.66` with `60` direction changes (`dt/8` max excursion `1.6306e-4`), confirming bounded symplectic shadow-Hamiltonian oscillation with zero force-sign, mass-weighting, or integrator-order defect.

---

## 5. Non-Blocking Post-Run P2 Disclosures

1. **`P2-1` (Historical Typo Correction — `REVIEW.md` Preserved Intact):** Line 25 of the immutable pre-run ledger `REVIEW.md` recorded a truncated 58-character digest for `Multiscale3DTopologyHealingHandoff.lean`. The verified full 64-character SHA-256 across the Lean source, `receipt.json`, `PIN` Git blob, and locked bundle is `599fe7256ad85d36f0196b1ad6bfe5e83d8a8c3a1ca30a888719063a3d`. `REVIEW.md` is preserved unmodified to respect commit history.
2. **`P2-2` (Sealed Sparse Mesh Activity):** Independent instrumentation across all `24` sealed sparse trajectories (`8` Gate 2 Fault, `8` Gate 3 Fault, `8` Gate 3 ThinPG) recorded `1,712` calls to `_adapt_octree_3d` with `0` dynamic mesh split/merge changes after initialization; couplings evolved dynamically across all `L0`/`L1`/`L2` cells on the initialized multilevel partitions, while active split/merge transitions and reflection symmetry are verified separately in `test_multiscale_3d_topology_healing.py` (`test_12`, `test_13`).

---

## 6. Scientific Guardrails (Preserved Verbatim from Independent Audit)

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

## 7. Authoritative Git & SHA-256 Receipts

| Artifact | Verified Identifier |
|---|---|
| `PIN` commit | `ed2b9e7b6b0b4fa32ac2b86b44464d6073e2a5f4` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`) | `be957975ce96c8c812f08694ee312eda506c658c` |
| `Foundation` HEAD at audit | `3c8608f831583da3bb49aa5cd03572bb65f3f1a1` (descendant of `9e20029718ac767e61c6493925d8ace924d93462`) |
| Locked 12-file `pre_run_bundle_sha256` | `05602e786b775ecc978d86fec61f0c7b168eec66f57a968caca13633526f8899` |
| `Multiscale3DTopologyHealingHandoff.lean` | `599fe7256ad85d36f0196b1ad6bfe5e83d8a8c3a1ca30a888719063a3d` |
| `receipt.json` | `d2d6d3d8f6e4a28e975bf73fcd0cfe1232d18b334bea290b1dbe023a6fe8f187` |
| `per_world.jsonl` | `e02810e415c5472016342d40433fc180635e3945892302105174e9a7fe4f157c` |
| `raw_arrays.npz` | `758302b706f1be19e4883bcab007c291181541405070974fa4f858390ab224d4` |
| `summary.json` | `dbb154bd6483ec5b1be91451e54de7ce8389247e21518f948465f938f2721b4f` |
| `receipts.sha256` | `0d1f88a97fe74bbcb7eb8b1f13cef2d8bbe5a8a772b90da4080b8f1b4a68a75a` |
