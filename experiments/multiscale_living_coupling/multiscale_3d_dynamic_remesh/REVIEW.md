# Experiment MS-5 Pre-Run Independent Adversarial Review Ledger (`REVIEW.md`)

**Experiment:** `MS-5` (`multiscale_3d_dynamic_remesh`) — 3D Living Multiscale Dynamic Remeshing, Goldilocks Living Plasticity, and Parametric Causal Light-Cone Horizon  
**Branch:** `research/ms5-failure-success-design`  
**Base Commit (Formal Companion + Design):** `5aa3bbaece1a1e8b04ed9039331ad960ac665547`  
**Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 1 P2 non-blocking`)  
**Locked 12-File Pre-Run Bundle SHA-256:** `7ae5c69e4019b20088ef793fe09682fefb96f8151a81aec4b4ead044bdfd8e44`  
**Evidence Tier at Pin:** Formal companion `PROVEN (Lean 4)` (`10/10` public theorems, `0 sorry`, `-DwarningAsError=true`, axioms subset of `[propext, Classical.choice, Quot.sound]`); DEV calibration `PRELIMINARY / EXPLORATORY` (`PASS · 4/4 gates · 19/19 checks · 10/10 Holm 80W/0L`); unseen `SEALED` worlds (`[6,700,000, 6,800,000)`) untouched prior to `PIN`.

---

## 1. Independent Formal Companion Audit (Lean 4)

- **Scope:** `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/{MultiscaleFailureSuccessHandoff.lean, receipt.json, check.py, README.md}` (`10` public theorems).
- **Round 1 (`CHANGES REQUESTED`, `0 P0 / 3 P1 / 1 P2`):** Verified all `10` theorems kernel-clean, and flagged claim-scope tightening between upper bounds and dynamical trajectories, stronger symmetric neighbor-ball induction for Theorem 8 (`2D < L`), explicit scoping of Theorem 9 to active refined block count `m`, and tighter documentation/verifier scope language.
- **Round 2 (`APPROVED`, `0 P0 / 0 P1 / 0 P2`):** Independently verified closure of all `3` P1 and `1` P2 items under both `python3 -B -O` and `python3 -B`, zero `sorry`, strictly standard Lean axioms, and committed unmodified at `5aa3bbaece1a1e8b04ed9039331ad960ac665547`.

---

## 2. Independent Pre-Run Experimental Audit (`multiscale_3d_dynamic_remesh`)

### Round 1 — `CHANGES REQUESTED` (`0 P0 / 2 P1 / 3 P2`)
- **Reviewed Pre-Run Bundle SHA-256:** `f01e5971eb961cdec18d39c0104205428e82942a050c149f7234b1cf9be3fdc6`
- **Verified PASS in Round 1:** Gate 1 ODE integration (`rel_ham_drift_dt4 <= 1e-5`, strict `O(dt^2)` balance & RK2 ratios, exact mid-trajectory restart `0.0`); Gate 2 live four-way dynamic remeshing (exact atomic ledger reconciliation across all `480` adaptation calls, 3-axis reflection symmetry `1.33e-15`, `60/60` matching mesh states, exact merge momentum & variance-KE identities, zero same-step hysteresis bounce); Gate 3 Goldilocks inverted-U plasticity window; Gate 4A onset & recovery ordering; Gate 4B Theorem 9 accounting & empirical horizon; `10/10` Lean dual-mode proofs; `13/13` unit tests `02..14` dual-mode; byte-for-byte DEV replay.
- **Findings Raised & Closed Before Round 2:**
  - **`P1-1` (Antipodal `D = 8, L = 16` initial acceleration boundary):** On an even ring `L = 16`, `D = 8` places the return link antipodally at `fx + 8 == fx - 8 (mod 16)`, so site `fx - 7` receives an immediate nonzero incoming-link jump (`1.21–1.26`) at `t = 0`. Fixed `physics.py`, `score.py`, `PROTOCOL.md`, and `test_05` to distinguish full gauge-link ball agreement (`radius D - 1`, `0.0` for all `D`), valid initial-acceleration ball agreement (`radius D - 1` for strict-interior `2D < L`, `radius D - 2 = 6` for antipodal `2D == L`), and explicit positive incoming-force jump at `fx - 7` for `D = 8`.
  - **`P1-2` (Complete 10-theorem Gate 1 spot panel):** Upgraded `run_gate1_spot_panel()`, `score.py`, and `test_06` to verify explicit numerical witnesses for all `10` Lean theorem mechanisms (adding Thm 3 silence, Thm 4 slope crossing, Thm 5 horizon impossibility & collapse, Thm 6 two-phase bounds, Thm 7 shrinking-cone evolution, and Thm 10 CLR/Kirchhoff bridge).
  - **`P2-1` (Protocol Hamiltonian wording):** Aligned `PROTOCOL.md` Gate 1 wording from terminal drift to maximum trajectory drift, matching the numerical accumulator and scorer.
  - **`P2-2` (Statistical & control scope wording):** Aligned `PROTOCOL.md` Gate 2 wording to directional one-sided sign tests against a symmetric null over matched controls, and documented the Gate 3 localized-fault vs `RampPG` comparison scope.
  - **`P2-3` (Git cleanliness ordering & schedule-only split verification):** Reordered `run.py` so Git cleanliness is checked before split disjointness, and refactored `worlds.py` (`_split_schedule`) so `verify_split_disjointness()` validates ID/seed bounds and `32/32` collision-free rewiring digests/seeds purely from deterministic schedules without drawing random parameters for unseen `SEALED` worlds.

### Round 2 — `APPROVED FOR PIN` (`0 P0 / 0 P1 / 1 P2 non-blocking`)
- **Reviewed Pre-Run Bundle SHA-256:** `7ae5c69e4019b20088ef793fe09682fefb96f8151a81aec4b4ead044bdfd8e44`
- **Verification Matrix:**

| Check | Status | Independent Referee Receipt |
|---|---|---|
| `P1-1` Antipodal `D = 8` acceleration boundary | **CLOSED** | Exact `0.0` agreement on radii `1, 3, 5, 6` for `D = 2, 4, 6, 8`; min antipodal `fx - 7` jump `1.2089361811536417` |
| `P1-2` 10-theorem spot panel | **CLOSED (with P2 note)** | All `10` theorem mechanisms checked numerically; spot panel reproduced exactly |
| `P2-1` Max trajectory Hamiltonian wording | **CLOSED** | `PROTOCOL.md` matches accumulator & scorer |
| `P2-2` Directional sign-test & Gate 3 scope | **CLOSED** | Matched-control symmetric-null framing & Fault/RampPG scope verified |
| `P2-3` Clean-tree order & schedule-only split check | **CLOSED** | Git check precedes split verification; `32` unique rewiring digests & `32` unique seeds, `0` collisions, zero sealed world draws |
| Unit tests (`python3 -B -O`) | **PASS** | `14/14` in `22.315 s` |
| Unit tests (`python3 -B`) | **PASS** | `14/14` in `21.708 s` |
| Formal companion digests | **PASS** | All `4` Lean companion SHA-256 digests matched `5aa3bbae` verbatim |
| Locked 12-file bundle hash | **PASS** | All `12` file digests and aggregate SHA-256 independently recomputed |
| DEV receipt integrity & finiteness | **PASS** | `3/3` SHA-256 checksums OK; all `48` NPZ arrays finite |
| Independent DEV rescore | **PASS** | `4/4` gates, `19/19` checks, `10/10` Holm (`80W/0L`; Gate 2 `p_holm=0.0078125`, Gate 3 & 4A `p_holm=0.015625`) |
| Path & Git hygiene | **PASS** | `0` absolute workstation path leaks, `0` modified tracked files, `0` `__pycache__` directories |

- **Preserved Non-Blocking `P2` Mathematical Qualification (Verbatim Scope Note):**
  - `physics.py` lines `1369–1378` evaluate the two-phase comparison lower bounds of Theorem 6 using a piecewise exponential curve whose left and right derivatives at the switching instant are `-0.151709` and `+0.272918`, whereas `MultiscaleFailureSuccessHandoff.lean` lines `712–714` state differentiability through the switching instant as a theorem premise. The referee independently constructed a globally differentiable witness with the same parameters (matching switch derivative `+0.192019`, survival `1.078029`, recovery `2.419933`), confirming both endpoint lower bounds hold and leaving the Lean theorem, experimental dynamics, and acceptance criteria completely intact.

---

## 3. Locked 12-File Pre-Run Bundle Manifest

Aggregate `pre_run_bundle_sha256`: `7ae5c69e4019b20088ef793fe09682fefb96f8151a81aec4b4ead044bdfd8e44`

| File (repository-relative) | SHA-256 |
|---|---|
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/PROTOCOL.md` | `bb6f10db0001d7ce27ffff73300498e0dc9f14fae627195eeefea2461b67fcef` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/REPLAY.md` | `50fbc3a1d65b8bef8bc489fbb8ebeb826bbdbd3c5a05311c1d53d2c286a287e3` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/__init__.py` | `03bb6094fc6b719e5f8a2cb15c04ba5c77fa2a299d01ec6bc635a4abb24c4c9e` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/physics.py` | `86e332dd429abbc6e1fdf4d6f88319f2756f5d7bc993989e0c8f82e25942118a` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/run.py` | `2e141782f5ff5418b94d359491c2b861586cf9efe26dc82891643a75bec5bb28` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/score.py` | `1a2842541d3c45011d30a32d6b0199f95d0b5b42f8b16aa6f7fd22e300fe06e1` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/test_multiscale_3d_dynamic_remesh.py` | `875a38077a25728f0df1c49f0804024658a373dfaff946c70a6f50e6ff1c4341` |
| `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/worlds.py` | `b49a4e966a8975b119af7108c4deb45b2cf2d780a3483cb3675258efd5ae98f1` |
| `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/MultiscaleFailureSuccessHandoff.lean` | `b1afbfb13148114ef70e7d37bd0035e2cd90a21de9261eddc71464e643f11b8c` |
| `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/README.md` | `40b6da20f512b7e7086393c86b53bd8f621fdd7514ad652bb0e67face8ee705e` |
| `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/check.py` | `fa06529081b74215adbac1bca556e8a5fa699a53a75b0df3ad84d935dbde568b` |
| `experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/receipt.json` | `8ca185e3b3d224daffeb6720ed6456b2ec17c48375e43e89dba5bf154a2d1cf4` |

### Verified DEV Calibration Receipts (Scratch Non-Archive)
- `per_world.jsonl`: `2eac8ef234e89fa0e17833647cbab8688946026cedc43d4154df0a46f291fb24`
- `raw_arrays.npz`: `c84a287225add45eb0ce78d19218e0e0a430fa1f4ac3492eb6eb1a325a127b40`
- `summary.json`: `6c8c0c2d94eba8ee05d74754e445246edcbe0d6cc781e8029915c88eff0fc514`
