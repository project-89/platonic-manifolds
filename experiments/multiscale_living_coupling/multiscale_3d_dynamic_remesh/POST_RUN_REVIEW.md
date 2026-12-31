# Experiment MS-5 Post-Run Independent Audit Record (`POST_RUN_REVIEW.md`)

**Experiment:** `MS-5` (`multiscale_3d_dynamic_remesh`) & Formal Companion (`multiscale_3d_failure_success_proof`)  
**Branch:** `research/ms5-failure-success-design`  
**Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 1 P2 non-blocking`)  
**Certified Evidence Tiers:**
- **`PROVEN (Lean 4)`** — All `10` public analytical theorems in `MultiscaleFailureSuccessHandoff.lean` under their stated hypotheses (`0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`).
- **`MEASURED (Audited)`** — All preregistered `MS-5` sealed numerical endpoints (`PASS · 4/4 gates · 19/19 checks · 10/10 Holm tests, 80W/0L/0T`).

> **Archive Immutability Note:** The sealed archive files under `results/multiscale_living_coupling/multiscale_3d_dynamic_remesh/` (`per_world.jsonl`, `raw_arrays.npz`, `summary.json`, `receipts.sha256`) remain verbatim from commit `754dde4e33465ab1bccacac50dd4dab351808c0b`, preserving the original pre-audit label recorded at execution time.

---

## 1. Conceptual Audit Summary

The independent cold-start post-run audit verified that the living lattice concentrated resolution around a moving disturbance, released it smoothly once the wave passed, and repaired weakened couplings most effectively at an intermediate plasticity speed. Slower plasticity left insufficient time to recover before the horizon ended, while faster plasticity weakened the couplings before misaligned regions could realign. Moving the topological return path farther away consistently delayed recovery onset and lowered final healing. Every archived check, statistical test, formal proof, and bit-exact replay passed independently from raw rows, leaving one carried-forward non-blocking note on a piecewise mathematical illustration and nine explicit scientific guardrails recorded verbatim below.

---

## 2. Git Custody & Cryptographic Receipts

| Artifact | Verified Identifier / SHA-256 |
|---|---|
| Formal Companion & Design Base | `5aa3bbaece1a1e8b04ed9039331ad960ac665547` |
| Locked Pre-Run `PIN` | `b2eb82a3a3255383fe6e00986f6b44adf5c03939` |
| Immutable `ARCHIVE` (`ARCHIVE^ == PIN`) | `754dde4e33465ab1bccacac50dd4dab351808c0b` |
| Foundation Lean `HEAD` Verified Against | `3c8608f831583da3bb49aa5cd03572bb65f3f1a1` |
| Required Foundation Ancestor | `9e20029718ac767e61c6493925d8ace924d93462` |
| Locked 12-File `pre_run_bundle_sha256` | `7ae5c69e4019b20088ef793fe09682fefb96f8151a81aec4b4ead044bdfd8e44` |
| `per_world.jsonl` | `a1a1f4f003003d9ab404d93c2f7422d83833b4d7ec1a725abf0ae83d34d7ff87` |
| `raw_arrays.npz` | `500cf0e3ec0ba0d7ac4ed30bb247f06d9b764201ba4f21ac0babdedfd5fcf248` |
| `summary.json` | `ba03b16e85eb6d8fbb29e7afdbca6326a9543aa276c4213824d6d353832c5c05` |
| `receipts.sha256` | `583fb5831e4fecaeb81e36b21541970a9edec51d9dba21bef4fff3bb3219e36e` |
| Lean Formal Receipt (`receipt.json`, dual-mode byte-equal) | `8ca185e3b3d224daffeb6720ed6456b2ec17c48375e43e89dba5bf154a2d1cf4` |
| Independent Raw-Row Reconstruction Digest | `eada8fe507ac9739500a03625b20787cb548832dc80bf544c3466b3ec107412c` |

---

## 3. Independent Verification Matrix

| Verification | Outcome | Details |
|---|---|---|
| Branch, `ARCHIVE^ == PIN`, clean tree, 4 archive files only | **PASS** | `git_clean_at_run = true`, `git_head_at_run = b2eb82a3a3255383fe6e00986f6b44adf5c03939`, `split = sealed` |
| Locked 12-file bundle & 4-file Lean companion digests | **PASS** | `12/12` bundle digests and `4/4` Lean digests exact |
| Archive SHA-256 & `receipts.sha256` sidecar | **PASS** | `4/4` archive files & `3/3` sidecar entries exact |
| Lean 4 kernel verification (`v4.31.0-rc1`) | **PASS** | `10/10` theorems in both `-B -O` and `-B`; byte-equal receipt |
| Unit & regression test suite | **PASS** | `14/14` in both `-B -O` and `-B` |
| Full-suite sealed replay (`--workers 8`) | **PASS** | `4/4 BIT-EXACT OK` in both `-B -O` (`122.29 s`) and `-B` (`197.32 s`) |
| Sealed split custody & NPZ finiteness | **PASS** | `32/32` valid IDs in `[6,700,000, 6,800,000)`, `0` DEV overlap, `32/32` unique rewiring streams, `48/48` finite NPZ arrays (`30,720` finite values) |
| Independent raw-row scorer (zero experiment imports) | **PASS** | `19/19` acceptance checks & `10/10` Holm tests (`80W/0L/0T`) exact match |
| Independent in-memory Gate 2 merge/ledger instrumentation | **PASS** | `480` adapt calls (`37` `L2→L1`, `499` `L1→L0`, `909` `L0→L1`, `50` `L1→L2`), `0` ledger errors; `959` merges (`0.0` momentum err, `1.60e-17` KE-identity err, `max ΔKE = -0.0005685643`) |
| Independent graph-based Gate 4A reimplementation | **PASS** | Reproduced all `40` onset times and `48` terminal couplings within `1.12e-15` |
| Absolute workstation path leaks | **PASS** | `0` leaks across formal companion, experiment package, and archive |

---

## 4. Non-Blocking Finding (Carried Forward)

- **`P2` — Theorem 6 illustration qualification:** The piecewise exponential example in `experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/physics.py` (lines `1369–1378`) has unequal switching derivatives of `-0.1517090485` and `+0.2729184169`, whereas Theorem 6 (`MultiscaleFailureSuccessHandoff.lean`, lines `712–714`) requires differentiability through that switching instant. The example correctly evaluates the endpoint comparison lower bounds, and the independent auditor constructed a globally smooth witness satisfying the same inequalities and parameters (obtaining survival `1.6578070928` and recovery `2.4447732396`). Both the Lean theorem and all measured acceptance results remain intact.

---

## 5. Verbatim Independent Audit Guardrails

The following nine scope boundaries were established by the independent cold-start post-run audit and are preserved verbatim:

> 1. PROVEN (Lean 4) covers the ten analytical results under their stated premises. MEASURED (Audited) covers the locked finite simulations. The proofs do not certify the simulator or its nonlinear three-dimensional trajectories.
> 2. Gate 1 measures maximum relative Hamiltonian excursion in frozen controls and terminal relative balance error in all four worlds. Second-order scaling is empirical over the tested steps. The earlier absolute-error failure stands.
> 3. Gate 2 compares identical initial meshes with living couplings in both arms. Adaptation reduced terminal phase error and final active-site count. Average active-site count rose slightly. Runtime, memory and equal-work efficiency remain untested.
> 4. Mean-velocity merges conserve momentum and dissipate kinetic energy by the within-block variance. The audit checks that identity to numerical tolerance. Total remeshing energy conservation is not claimed.
> 5. Theorem 6 gives a sufficient interval under differential inequalities and differentiability at the switch. The piecewise spot example checks endpoint bounds only. The measured middle-rate peak is specific to the sampled rates, walls and horizon.
> 6. Frozen coupling is a constant reference. The localized fault and full-plane ramp differ in damaged area and geometry, so their comparison cannot isolate topology.
> 7. Theorem 8 requires 2D < L. At D = 8 and L = 16, links match through radius 7 and initial acceleration through radius 6. The incoming link changes acceleration at offset −7 immediately. Early seam-mean agreement, onset and recovery ordering are empirical for this integrator and threshold.
> 8. Theorem 9 counts active sites given the refined-block count. Gate 4B adds random links while retaining local bonds and classifies blocks after a dense rollout. The density response is empirical. Degree-preserving rewiring, a universal threshold and actual runtime savings remain untested.
> 9. Holm correction applies within the three prespecified families only. The 80 wins reuse paired worlds across endpoints and do not represent 80 independent worlds.
