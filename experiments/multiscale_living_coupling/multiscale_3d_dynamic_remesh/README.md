# Experiment MS-5: 3D Living Multiscale Dynamic Remeshing, Goldilocks Plasticity, & Causal Light-Cone Horizon

**Status:** **`PASS · AUDIT PASSED WITH GUARDRAILS`** (`4/4` gates · `19/19` checks · `10/10` Holm tests, `80W/0L/0T` · `0 P0 / 0 P1 / 1 P2 non-blocking`)  
**Evidence Tiers:**
- **Formal Companion (`experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/`):** **`PROVEN (Lean 4)`** — `10/10` public theorems, `0 sorry`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`.
- **Sealed Confirmatory Suite (`results/multiscale_living_coupling/multiscale_3d_dynamic_remesh/`):** **`MEASURED (Audited)`** — locked clean `PIN`, immutable `ARCHIVE`, bit-exact dual-mode replay (`4/4 BIT-EXACT OK` in `-B -O` and `-B`).

---

## Story Emerging from the Data

Following earlier three-dimensional tests where a static coarse hierarchy stayed rigid, overly fast coupling plasticity collapsed weak bonds before waves could heal them, and a fixed energy ceiling tripped on high-energy worlds, this experiment asked two connected questions. First, could we mathematically prove why each earlier failure and boundary occurred and derive exact conditions for recovery? Second, when we build a living three-dimensional oscillator lattice around those laws—one that dynamically refines around a moving disturbance, merges smoothly in its wake, adapts its connections at an intermediate speed, and varies the distance to a topological return path—do all four predicted behaviors hold on unseen worlds?

All four gates passed on the first sealed run and survived an independent cold-start audit. On traveling three-dimensional wave packets, the adaptive lattice dynamically opened finer cells ahead of the disturbance and collapsed quiet wake regions afterward with zero accounting error, conserving momentum and shedding kinetic energy exactly according to the within-block variance identity during every single merge. Compared against an identical starting mesh whose connections stayed alive but whose grid could not adapt, dynamic remeshing delivered substantially lower phase error and a dramatically smaller final active footprint—while average occupancy across the whole trajectory rose slightly, marking equal-work runtime efficiency as the next natural frontier.

On matched-seam phase walls, living plasticity traced a clean inverted-U recovery curve: slow adjustment ran out of time, fast adjustment melted connections before the two sides could realign, and the intermediate Goldilocks rate rebounded strongly in every unseen world. Finally, sweeping the distance to a pure-gauge return path directly exposed a causal light cone: inside the cone, the seam remained completely indistinguishable from a non-trivial global flux loop, and moving the return path farther away strictly delayed recovery onset and lowered final healing—while adding random nonlocal shortcuts steadily lifted active occupancy from sparse locality toward volume-law saturation.

---

## Sealed Confirmatory Summary

| Gate | Sealed Scope | Checks | Holm Tests | Headline Sealed Result |
|---|---|---:|---:|---|
| **Gate 1** — Relative Energy, `O(dt²)`, & 10-Theorem Spot Panel | `4` `8³` ODE worlds + `10`-theorem spot panel | `5/5` | — | Max relative Hamiltonian/balance excursion `5.69e-7` (`<= 1e-5`), balance refinement `15.998–16.000`, RK2 `0.24997–0.24998`, damped `min dL = +0.4260`, exact restart `0.0`, all `10` theorem witnesses PASS |
| **Gate 2** — Unpinned 3D Dynamic 4-Way Remeshing vs Matched Static Mesh | `8` `32³` worlds (`60` adapt steps each) | `5/5` | `2/2` (`p_holm = 0.0078125`) | Terminal RMS `0.005736` vs `0.016795` (**`2.93×`** better, `8W/0L`); final active DOF `0.337%` vs `10.503%` (**`31.18×`** tighter, `8W/0L`); mean active DOF `10.75%` vs `10.50%` (`+2.36%`); `0` ledger err across `480` adapt calls & `959` merges (`0.0` mom err, `1.60e-17` KE-id err) |
| **Gate 3** — Goldilocks Living-Plasticity Window (`RampPG` Walls) | `8` `16³` worlds (`η ∈ {0.08, 0.65, 3.40}` + `Fault` + `Frozen`) | `4/4` | `4/4` (`p_holm = 0.015625`) | Inverted-U mean final `K/K*`: Slow `0.5633`, **Gold `0.7866`** (min `0.7618`), Fast `0.00183`, Fault `0.000378`, Frozen `0.5000`; `0.0` seam mismatch; Gold beats every arm `8W/0L` |
| **Gate 4A** — Parametric `D`-Layer Causal Light Cone | `8` `16³` worlds (`D ∈ {1, 2, 4, 6, 8}` vs `FlatWilson`) | `4/4` | `4/4` (`p_holm = 0.015625`) | Exact `0.0` gauge-ball, valid acceleration-ball, and sub-light-cone discrepancy; antipodal `D=8` offset `-7` jump `1.2339–1.2795`; onset `0.20 → 0.64 → 2.12 → 3.965 → 5.725`; recovery `0.9333 → 0.8784 → 0.5060 → 0.1110 → 0.0623 → 0.00605` (`8W/0L` all 4 tests) |
| **Gate 4B** — Exact Theorem 9 Accounting & Rewiring Horizon | `4` `32³` worlds (`p ∈ {0, 0.05, 0.20, 0.50}`) | `1/1` | — | Exact `0.0` Theorem 9 accounting residual across all `16` evaluations; mean active DOF climbs strictly `10.41% → 14.59% → 49.77% → 99.28%` |

---

## Independent Audit Guardrails (Preserved Verbatim)

> 1. PROVEN (Lean 4) covers the ten analytical results under their stated premises. MEASURED (Audited) covers the locked finite simulations. The proofs do not certify the simulator or its nonlinear three-dimensional trajectories.
> 2. Gate 1 measures maximum relative Hamiltonian excursion in frozen controls and terminal relative balance error in all four worlds. Second-order scaling is empirical over the tested steps. The earlier absolute-error failure stands.
> 3. Gate 2 compares identical initial meshes with living couplings in both arms. Adaptation reduced terminal phase error and final active-site count. Average active-site count rose slightly. Runtime, memory and equal-work efficiency remain untested.
> 4. Mean-velocity merges conserve momentum and dissipate kinetic energy by the within-block variance. The audit checks that identity to numerical tolerance. Total remeshing energy conservation is not claimed.
> 5. Theorem 6 gives a sufficient interval under differential inequalities and differentiability at the switch. The piecewise spot example checks endpoint bounds only. The measured middle-rate peak is specific to the sampled rates, walls and horizon.
> 6. Frozen coupling is a constant reference. The localized fault and full-plane ramp differ in damaged area and geometry, so their comparison cannot isolate topology.
> 7. Theorem 8 requires 2D < L. At D = 8 and L = 16, links match through radius 7 and initial acceleration through radius 6. The incoming link changes acceleration at offset −7 immediately. Early seam-mean agreement, onset and recovery ordering are empirical for this integrator and threshold.
> 8. Theorem 9 counts active sites given the refined-block count. Gate 4B adds random links while retaining local bonds and classifies blocks after a dense rollout. The density response is empirical. Degree-preserving rewiring, a universal threshold and actual runtime savings remain untested.
> 9. Holm correction applies within the three prespecified families only. The 80 wins reuse paired worlds across endpoints and do not represent 80 independent worlds.

---

## Provenance, Files & Replay

- **Commits:** Formal Companion `5aa3bbaece1a1e8b04ed9039331ad960ac665547` → Locked `PIN` `b2eb82a3a3255383fe6e00986f6b44adf5c03939` → Immutable `ARCHIVE` `754dde4e33465ab1bccacac50dd4dab351808c0b`
- **Locked 12-File `pre_run_bundle_sha256`:** `7ae5c69e4019b20088ef793fe09682fefb96f8151a81aec4b4ead044bdfd8e44`
- **Archive Receipts (`results/multiscale_living_coupling/multiscale_3d_dynamic_remesh/`):**
  - `per_world.jsonl`: `a1a1f4f003003d9ab404d93c2f7422d83833b4d7ec1a725abf0ae83d34d7ff87`
  - `raw_arrays.npz`: `500cf0e3ec0ba0d7ac4ed30bb247f06d9b764201ba4f21ac0babdedfd5fcf248`
  - `summary.json`: `ba03b16e85eb6d8fbb29e7afdbca6326a9543aa276c4213824d6d353832c5c05`
  - `receipts.sha256`: `583fb5831e4fecaeb81e36b21541970a9edec51d9dba21bef4fff3bb3219e36e`
  - Interactive visual dashboard: `results/multiscale_living_coupling/multiscale_3d_dynamic_remesh/comparison.html`
- **Documentation & Audits:** `DESIGN_MS5.md`, `PROTOCOL.md`, `REPLAY.md`, `REVIEW.md` (pre-run R1→R2), `POST_RUN_REVIEW.md` (cold-start post-run audit), and formal Lean 4 companion under `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/`.
- **Exact Replay:** See `REPLAY.md` for dual-mode Lean verification (`check.py`), `14/14` unit tests, and full-suite bit-exact replay (`--verify-replay`).
