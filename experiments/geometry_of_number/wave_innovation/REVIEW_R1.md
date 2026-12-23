**Verdict: GO**

### Conceptual Story

This study asks a clean, concrete question: when a ring of coupled springs is pushed, can a living spring rule use unexpected motion in past sensor readings to decide *whether* and *where* to soften? Earlier work showed that the push alone tells a ring which bond might be stressed, but only the ring's motion can reveal whether the real material actually softened locally, softened uniformly everywhere, or stayed purely elastic. The new design feeds each spring a causal surprise signal built strictly from past motion residuals—opening the gate to allow lasting softening only when past readings resemble a stiffness loss at that specific bond—and tests whether that gated rule forecasts a hidden site after the push ends.

The pre-run audit found **no scientific blockers**: the study design genuinely tests its claim and is ready to lock and run. Its strongest safeguard is a gate-only swap that keeps a ring's own motion tracking intact while trading just the surprise signal with a matched control material; that cleanly separates bond gating from ordinary mechanical tracking, while ring-wide average gates test whether bond-by-bond selectivity matters. Every rival gets the same tuning budget on the same balanced material mix, the surprise signal never peeks at current or future readings, and the scoring separates recognizing the material from getting the size and persistence of the response right.

One important boundary of interpretation should stay front and center when reading the upcoming results: the surprise signal itself relies on a known elastic reference model of the ring rather than emerging inside a model-free living ring. The study handles this fairly by giving the exact same surprise signal to simpler gated spring rivals and by pitting the gated living ring against a full multi-model filter bank that knows all three material laws—so whatever passes or fails will be an honest, well-controlled answer.

---

## Technical Details & Receipts

- **Decision:** **GO** — 0 reachable `P0`/`P1` scientific blockers.
- **Verification run (practice-only):**
  - `shasum -a 256 -c lock.sha256`: **23/23 `OK`** (matching `study.py:20-27`, `lean.log:2`).
  - `test_innovation.py` (offline `python -I -B`, Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, single-threaded BLAS): **10/10 tests `OK`** in 4.42s.
  - Worktree state: new untracked directory on clean parent commit `cea042264497cb1b99138e756c06ec2e6a5f85d7` (clean commit required before `confirm`, enforced by `study.py:95-96`).

### Audit Summary (Reachable Science Checks)

1. **Physics, energy accounting, and Lean proofs (`GuidedBalance.lean`, `writer.py`, `checks.py`):**
   - `GuidedBalance.lean:13-77` proves `gated_balance`, `scalar_match`, and `directional_score` with `0 sorry` and standard axioms `[propext, Classical.choice, Quot.sound]` (`lean.log:4-6`; SHA-256 matches `lock.sha256:11`).
   - `writer.py:18-44,89-92` matches `GuidedBalance.lean` and `../wave_locality/InnovationPort.lean` algebraically (`passive * extra` equals `(c - clrCostSlope) * externalDrift`; observation jumps are accounted separately at fixed `K` via `old.mechanical`).
   - `writer.py:11-15,31-32` implements the instantaneous suppression-matched scalar gate with safe fallback to arithmetic mean when `total == 0`.
   - `checks.py:9-30` enforces balance residuals (`<= 1e-5` writer, `<= 2e-6` device via `verify_source`), zero quiet-gap applied work, positive strengths, exact restoration (`arms["guided"] == arms["restored"]`), gate replay consistency, and exact `bank` mixture reconstruction.

2. **Causal estimator and gate math (`estimator.py`):**
   - `estimator.py:10-76` implements the 30-state EKF (`x, v, z, 4 paired log k, log alpha, log drag`). In `REFERENCE` (`instant`), `INITIAL`, `Q`, and the `Z` rows of `jacobian` are identically zero, keeping `z = 0`. Analytical Jacobians and `rhs` match finite differences and independent `../wave_locality/device.py:slope` (`test_innovation.py:45-64`).
   - `estimator.py:96-146` propagates the one-edge shadow softening `m_e` via two exact midpoint half-steps (`shadow`) and updates the 30-state conditional displacement `tangent` using `+B.T * (mid * t)` in `V`, second-order exponential step `DT * (src + 0.5 * (a @ src))`, pre-correction residual `r_t` and `S_t`, and post-correction frozen-gain absorption `tangent = (I - G_t H) tangent` (accounting for parameter-estimate absorption in `L, A, G`).
   - `estimator.py:155-160` computes `q[t]` strictly from past ticks `s < t` (`q[0] = expit(-2)`), held fixed across RK4 stages in `writer.py:70-77` before `obs[t]` enters the linear motion observer (`writer.py:78-85`). Perturbation and row-permutation invariance are verified bit-for-bit (`test_innovation.py:84-102`).

3. **Information isolation, splits, and seal order (`study.py`, `common.py`):**
   - `PRACTICE` (`531000–531023`, site 3), `DEV` (`532000–532047`, site 1), and `TEST` (`533000–533127`, site 7) are disjoint from each other and from R-J5b seeds (`study.py:40-43`), on $C_4$-symmetry-equivalent odd hidden sites.
   - `study.py:47-51,57,167` enforces unique `seed`, `device_sha256`, `pulse_sha256`, `noise_sha256`, and `observed_sha256` across splits.
   - `study.py:60-71` seals all forecasts and observer/estimator traces before `d.measure` advances the test device past release at both `base` and `fine` resolutions.

4. **Swaps, controls, selection, and timing (`writer.py`, `competition.py`, `checks.py`):**
   - `writer.py:115-121,147-148` (`pair_gate`) swaps only `q` between `(local, twin)` per device and side while preserving each history's own torque and observations. `judge.py:26-27,56-57` scores `gate_exchange` and `sensor_exchange` with the identical denominator `E(D_0 - D_j) + 1e-6`.
   - `competition.py:14-28,56-96` gives all 7 families 12 grid entries on identical `DEV` triplets, enforcing the same balanced per-gap false-response cap (`<= 0.5` on both controls), same objective (`mean(side) + max(mean(difference_shared), mean(difference_instant))`), and canonical first-entry tie-breaking (`competition.py:117`) invariant to `replay` iteration reversal (`competition.py:109,113,131,134,140`).
   - `competition.py:31-53` (`simple`) implements `tau * dz = q * d^2 / (2b) - z` with the same linear observer (`old.observer(1., 0.12)`) and reduces bit-for-bit to `relax` at `q = 1`.
   - `writer.py:108-112,150-156` correctly constructs `frozen_match`, `stop`, `matched_rational`, `tangent` (matching both scaled drift and $K$-derivative at $K=1$ for all $c, q$), `uniform`, `swapped`, and `restored`.
   - `checks.py:33-63` (`timing`) correctly indexes the actuated edge `(site + 1 + 4*(idx % 2)) % 8`, tick-start `R(K)(1-c)` opportunity share, gap-120 strength, and `bank` posterior accuracy.

5. **Statistics and step refinement (`judge.py`, `../wave_locality/decision.py`, `study.py`):**
   - `judge.py:32-78` matches `PROTOCOL.md:91-108` across all 12 groups and all 62 checks (exact one-sided upper Binomial(128, 0.5) tail retaining ties, strict factor on both win counts and means, Holm step-down at `0.05` across all 62 checks including the 6 context-only `reference` checks, and `device` median floor `> 0.002`).
   - `study.py:55-69,81-85,120-123` reruns the full test at `8/4` RK4 substeps with locked `DEV` settings and fixed `DT = 0.1` discrete EKF/tangent/gate intervals, withholding positives (`WITHHELD (step sensitivity)`) via `../wave_locality/decision.py:140-152` on any changed check or group.

### Distinguished Limitations & Non-Blocking Notes

- **Scope limitation — external elastic reference in gate (`estimator.py:10-37,96-105`):** The innovation gate uses the true instantaneous elastic force law, opposite-edge pairing prior, parameter prior SDs, and midpoint softening drive (`W/0.435, tau=5`). Thus positive `local`/`gate_exchange`/`discrimination`/`controls` gates test *gating CLR by an elastic-reference softening channel*, not a model-free self-contained CLR mechanism. This is explicitly documented in `PROTOCOL.md:35-44,60,108` and controlled in `specific` (same `q` supplied to `simple`, `rational`, `matched_rational`, `tangent`) and `direct` (versus full 3-law `bank`).
- **Scope limitation — single synthetic geometry/noise regime (`PROTOCOL.md:25-31,108`):** Results remain bounded to fresh draws on one 8-site symmetric ring at fixed noise `0.015` and cannot confirm real-material behavior or generality across noise levels.
- **Minor non-blocking note (`P2`):** `PROTOCOL.md:116` links to `REPLAY.md`, which is not yet present prior to the run (matching R-J5b's post-run `REPLAY.md` pattern; ensure it is created when archiving replay instructions).
