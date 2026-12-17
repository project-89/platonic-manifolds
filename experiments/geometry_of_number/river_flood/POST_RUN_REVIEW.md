# R-X8 Independent Post-Run Audit (`gpt-6.3-astra`, cold-start read-only)

> Verbatim independent audit of locked source commit `8e4bc3914d683401f304b1b97924c220f50fb05d` and committed raw archive (`c79b85d2b42b2b84ced3b83540dac633ac398b3f`, `5e7796e78ef0a1b336527f7bf9ea27b9614fd8d3`). Absolute workstation prefixes in Markdown links were normalized to repository-relative paths.

## Story Emerging from the Independent Audit

The bird was asked to learn the shape of an unfamiliar landscape, recognize when a flood changed how travel worked, and find its way home when the water receded. The result is mixed. The bird genuinely learned something about the landscape, and its ability to change its connections helped it preserve that knowledge through disruption. It still fell short of the complete prediction challenge.

The most revealing finding is that the bird sometimes reshapes its own map in response to the very shortcuts it should distrust. It can recognize that travel has changed, yet gradually lose confidence in that recognition as its map changes underneath it. When familiar travel resumes, it also needs time to change its expectations again.

The next experiment should test whether the bird can protect established landmarks while remaining responsive to changing travel conditions. It should also investigate how to recognize a landscape with no meaningful structure and how to learn when distant travel comes first.

The independent audit confirms the recorded failure. The positive findings about adaptive connections survive scrutiny, with important limits on how broadly they can be interpreted.

---

## Technical Details & Receipts

**Independent audit verdict — VERIFIED WITH CAVEATS**

**Experimental verdict — FAIL**

**Evidence tier — PRELIMINARY / EXPLORATORY**, with separately verified continuous-time mathematics at **PROVEN (Lean 4)**.

I found no blocking error in the locked simulator, split construction, primary scoring, statistical inference, or registered gate decisions. Several interpretation and reporting qualifications are important.

### 1. Custody and deterministic verification

| Check | Independent result |
|---|---|
| Detached execution checkout | Clean, exact required PIN |
| Locked source inventory | All 13 files matched Git objects and working-tree bytes |
| Archive custody | All 40 files matched the committed archive |
| Deterministic manifest | All 38 covered artifacts matched |
| Development, evaluation and reverse splits | 264 unique seeds, walks and permutations |
| Independent Markov-world regeneration | All walks reproduced, maximum probability error `1.39e-16` |
| `-B --check` | PASS |
| `-B -O --check` | PASS |
| Unit and causality tests in both modes | PASS |
| Genuine full deterministic `--replay` | PASS, 35 NPZ archives and both JSON reports bit-exact |
| Lean proof verification in both modes | PASS at the required Foundation revision |

**Custody caveat.** The supplied Foundation checkout was at `bcc2dc4fe04730dadf44e13d1180df211b23d9c6`. Both direct proof commands correctly rejected that revision. I created a temporary read-only-source checkout at the required revision under `/tmp`, reused the available prebuilt Lean dependencies, and verified that all six recorded upstream inputs matched their pinned Git objects and receipt hashes. Both proof checks then passed.

The intervening Foundation change added an unrelated vocal-manifold module. The imported proof sources were unchanged.

The Lean checker verified **31 declarations, zero `sorry`, and only `propext`, `Classical.choice`, and `Quot.sound`**. Mathlib revision `d568c8c09630de097a046763c17b9ea99f95f950` matched.

The proof establishes conditional continuous-time ascent, response positivity, instantaneous nucleation behavior, reduced-pair curvature and posture identities. Its premises do not establish full-lattice flood immunity, numerical integration accuracy or predictive superiority.

#### SHA-256 receipts

| Artifact | SHA-256 |
|---|---|
| Pre-run bundle | `bdc9ffb6218a6b3c63584b353116f1ec2c6e4de168bf71cb7db4f3e4a5057ad1` |
| [lock.json](results/geometry_of_number/river_flood/run/lock.json) | `0ac05a93d5b9ea0c42983ade5f8ad201f585d3403998fb1ecb1f6786800ddd14` |
| [receipts.sha256](results/geometry_of_number/river_flood/run/receipts.sha256) | `b61d34e46a10278fc3ecffa04ff71635fbf94a384deca118790e0f5c1d5d20da` |
| [report.json](results/geometry_of_number/river_flood/run/report.json) | `7d3a15fbed1ff9e8049d5b0984cba8310fd13a1c56d0306f8564fda6da710e9b` |
| Evaluation answers | `0e1387d6f19a36c909fe701f9d6e87c6932464570fc8f253699bc95a76d766ac` |
| Evaluation live state | `d2ddf69ec2bad8db08e0186e09ee4f189629d865719eb6d119b9b7aea2e5cf77` |
| Lean source | `72cb2b275154133b0e5b6dee2ccde68a5cb052000ce910756671016811a055c1` |
| Lean receipt | `6693f00a53499c8850e7b33d36482717b4b2c4cf458537d97e270318ad5dad03` |

Verified source PIN `8e4bc3914d683401f304b1b97924c220f50fb05d`, archive commits `c79b85d2b42b2b84ced3b83540dac633ac398b3f` and `5e7796e78ef0a1b336527f7bf9ea27b9614fd8d3`, and Foundation PIN `bd996ab3879e9ecc0c87df4bdaac0313d886297e`.

### 2. Independent physics reconstruction

I implemented the dynamics independently from the registered equations, using direct Bessel functions, a Gram-matrix formulation of the spherical force, independent 32-point maintenance quadrature and independently calculated work handoffs. No simulator imports were used in these reconstructions.

I used both independently implemented projected RK4 and adaptive DOP853 with `rtol=2e-12`, `atol=2e-14`. The adaptive reconstruction used the analytic fixed-clamp posture solution.

**Maximum absolute errors against archived states using independently implemented RK4**

| Episode and arm | Prediction | `Q_pre` | `Q_post` | `Q_end` | `K_end` | Posture |
|---|---:|---:|---:|---:|---:|---:|
| 80 · flood live | 1.11e-16 | 1.58e-15 | 1.94e-15 | 1.83e-15 | 1.78e-15 | 2.57e-16 |
| 40 · switch live | 2.08e-16 | 1.17e-15 | 9.99e-16 | 1.72e-15 | 2.22e-15 | 2.22e-16 |
| 80 · ungated CLR | 4.72e-16 | 3.39e-15 | 3.99e-15 | 3.50e-15 | 1.33e-15 | 8.33e-16 |
| 80 · scrambled | 2.22e-16 | 1.58e-15 | 1.94e-15 | 5.22e-15 | 6.00e-15 | 6.38e-16 |
| 80 · restored | 1.11e-16 | 1.58e-15 | 1.94e-15 | 1.83e-15 | 1.78e-15 | 2.57e-16 |

Every listed episode was integrated for all 120 transitions.

**Independent adaptive-solver comparison**

| Episode and arm | Maximum prediction error | Maximum KL error | Independent manifold balance residual |
|---|---:|---:|---:|
| 80 · flood live | 8.44e-7 | 2.77e-6 | 8.53e-14 |
| 40 · switch live | 9.48e-7 | 5.94e-6 | 1.28e-13 |
| 80 · ungated CLR | 4.96e-6 | 3.21e-5 | 7.11e-14 |
| 80 · scrambled | 3.97e-6 | 2.53e-5 | 2.84e-14 |
| 51 · additional sensitive case | 8.31e-5 | 4.23e-4 | 9.95e-14 |

For the two primary live episodes, the adaptive integral of instantaneous free-capital gain closed the work balance within `1.36e-11`. The scrambled intervention independently reproduced work of approximately `−41.440879` in episode 80.

#### Extended numerical verification

I additionally reconstructed **all 160 live episodes** at both 12 and 24 substeps.

| Quantity | Independent result |
|---|---:|
| Maximum prediction difference from archived 12-step live | `5.08e-12` |
| Maximum KL difference from archived 12-step live | `1.30e-11` |
| Maximum 12-vs-24 prediction difference across all episodes | `2.90728e-4` |
| Maximum 12-vs-24 KL difference across all episodes | `3.99841e-4` |
| Episodes exceeding either registered numerical bound | `0` |
| Change in pooled mean KL under refinement | `−4.47e-7` |
| Independently reconstructed maximum manifold balance error | `2.84e-13` |
| Independently reconstructed maximum posture balance error | `1.39e-15` |

The registered 16-episode panel also reproduced its exact coarse predictions and reported refinement differences.

The numerical evidence supports the recorded Gate 1 decision. Refinement cannot plausibly account for the missing spectral-count margin.

**Two numerical qualifications**

- The archived balance residual measures endpoint accounting consistency. Direct quadrature of instantaneous continuous-time gain has ordinary discretization error. In episode 80 this residual decreased from `0.2491` at 12 steps to `0.01014` at 24 and `0.000533` at 48. The adaptive solver reduced it to `1.35e-11`. Describe the archived result as a closed discrete work ledger.
- Restoration reproduces predictions, all spin and bond snapshots, posture and encounter arrays exactly. Two accumulated bookkeeping fields differ by roundoff, with maxima `8.53e-14` for autonomous gain and `8.88e-15` for intervention work. The gate explicitly tests forecast equality at [score.py:320](experiments/geometry_of_number/river_flood/score.py:320). Avoid claiming byte-identical entire live and restored archives.

### 3. Independent statistical reconstruction

I independently computed expected KL using `scipy.special.rel_entr`, realized cross-entropy from the observed next-room probabilities, and ring correlations by transforming the reference geometry into anonymous room coordinates.

I reconstructed all paired contrasts and ran the full deterministic studentized bootstrap for **all 62 gated comparisons**, using independent variance calculations, 100,000 resamples per contrast, within-mode centering, fixed stratum weights and gate-specific Holm adjustment. No scorer imports were used.

| Quantity | Maximum absolute discrepancy |
|---|---:|
| 180 KL means across primary and reverse splits | `1.11e-16` |
| 180 realized CE means | `0` |
| 36 structural correlation means | `2.22e-16` |
| Paired mean differences | `1.11e-16` |
| Stratified standard errors | `3.47e-18` |
| Studentized statistics | `7.99e-15` |
| Studentized confidence intervals | `2.22e-16` |
| Percentile confidence intervals | `5.55e-17` |
| Raw bootstrap probabilities | `0` |
| Holm-adjusted probabilities | `0` |
| Wilcoxon probabilities | `0` |
| Gate decision disagreements | `0` |

#### Reconstructed gate verdicts

| Gate | Result | Independent finding |
|---|---|---|
| 1 · Physics and refinement | **PASS** | All 8 checks passed |
| 2 · Non-oscillator superiority | **FAIL** | 25/30 comparisons passed |
| 3 · Causal ablations | **PASS** | 16/16 passed |
| 4 · Coherence-gated flood survival | **PASS** | 12/12 passed |
| 5 · Uniform null safety | **FAIL** | Absolute ceiling passed, 3/4 comparisons passed |
| Overall | **FAIL** | Registered conjunction failed |

#### Exact failed comparison reconstruction

Positive savings favor the living lattice.

| Gate | Comparator | Window | Saving | Required | Raw p | Holm p |
|---|---|---|---:|---:|---:|---:|
| 2 | `spectral_counts` | all | +0.029309 | 0.030 | 0.000010 | 0.000300 |
| 2 | `cum_counts` | return_post | +0.045343 | 0.020 | 0.009490 | 0.028470 |
| 2 | `ewma_counts` | switch_post | +0.066680 | 0.020 | 0.004040 | 0.016160 |
| 2 | `sliding_counts` | switch_post | +0.052289 | 0.020 | 0.012040 | 0.028470 |
| 2 | `sliding_counts` | flood_mid | +0.023782 | 0.020 | 0.051999 | 0.051999 |
| 5 | `cum_counts` | steady_uniform | −0.012623 | >0 | 0.004640 | 0.004740 |

The corresponding bootstrap exceedance counts were `0`, `948`, `403`, `1203`, `5199`, and `463`.

As a positive boundary check, `ewma_counts` on `return_post` produced 61 exceedances, raw `p=0.000619994`, adjusted `p=0.003099969`, and passed.

The spectral comparison missed its registered margin by **0.000691284 nats**. The realized CE comparison against the same baseline passed with saving `0.026224094` and Holm `p=0.000299997`.

The four remaining Gate 2 misses all met their effect margins. Two already exceeded the unadjusted `0.01` cutoff. Therefore, describing all four as losses caused solely by multiplicity correction would be inaccurate.

### 4. Mechanism audit

#### Flood alignment and bond formation

Every archived encounter diagnostic reproduced exactly.

| Diagnostic | Independent result |
|---|---:|
| Flood encounters | 1,600 |
| Initially nonpositive twice-spin alignment | 1,252 / 1,600 |
| Positive after sensory pull among those initially nonpositive | 701 / 1,252 = 55.9904% |
| Nonpositive after sensory pull | 551 / 1,600 |
| Initially unbonded and nonpositive | 1,053 |
| Still unbonded after plasticity | 485 / 1,053 = 46.0589% |
| Unbonded and nonpositive entering plasticity | 519 |
| Still unbonded after plasticity | 485 / 519 = 93.4489% |

I independently traced the remaining **34** encounters that entered plasticity unbonded and nonpositive yet acquired a bond. Every one reached positive alignment during Stage 2 while still at the zero-bond boundary.

This verifies the distinction between instantaneous rejection and encounter-wide rejection. The continuous-time theorem remains consistent with the observed bond formation.

#### Important correction to the posture explanation

**The claim that approximately 9/40 episodes failed to flip is unsupported as stated.**

- All 40 switch episodes reached negative posture and had negative mean posture during `switch_post`.
- All 40 flood-return episodes reached negative posture and had negative mean posture during `flood_mid`.
- Nine episodes in each mode were positive again at their final far-regime forecast.
- Nine flood-return episodes also failed to regain positive posture anywhere during the first five return forecasts.

The scientifically supported description is **inconsistent maintenance of the reversal and delayed recovery**.

Exploratory episode-level associations support this interpretation. Against sliding counts, switch-window savings averaged `−0.05516` among the nine ending positive and `+0.08348` among the remaining 31. The analogous flood-window savings were `−0.01169` and `+0.03408`.

These are post-run associations. They do not independently establish that sensory reversal or posture instability caused the statistical misses.

#### Structural preservation

| Arm | Pre-flood ring correlation | End-of-flood correlation |
|---|---:|---:|
| Live | 0.73796 | 0.41703 |
| Ungated CLR | 0.75254 | 0.05076 |
| Hebbian | 0.73300 | 0.05954 |
| Forgetting Hebbian | 0.71077 | −0.06754 |

The living lattice retained substantially more structure than all three controls. Its correlation nevertheless declined in **every flood-return episode**.

Gate 4 supports **relative preservation with substantial damage**. Claims of intact landmark memory, general flood immunity or complete shortcut rejection exceed the evidence.

### 5. Honest negatives and interpretation

**Uniform null safety.** The independently reproduced development sweep selected `smooth=2.0`, the largest registered cumulative-count smoothing value. Its evaluation probabilities matched the archive exactly. Live uniform KL was `0.049117` against cumulative counts `0.036494`. The difference significantly favors cumulative counts. The absolute `0.10` ceiling passed.

**Steady near.** Live KL `0.334373` was worse than ungated CLR `0.27959`, Hebbian `0.29216`, spectral counts `0.30394`, and forgetting Hebbian `0.33137`. The evidence supports a stability–adaptability tradeoff.

**Immediate return.** In the exploratory `[85,90)` window, live KL was `0.816274`, worse than cumulative counts `0.68700`, uniform `0.74343`, spectral counts `0.73668`, and ungated CLR `0.73594`. The first returning forecast alone averaged approximately `1.0916`. Later `[90,120)` performance improved to `0.563553`. Report delayed recovery explicitly.

**Far-first diagnostic.** Reverse-start mean KL was `0.677811` versus `0.55221` for cumulative counts and `0.54607` for EWMA counts. Reverse flood-return structural correlations remained negative, moving from `−0.16407` to `−0.09789`. The mechanism is strongly sensitive to the order in which the landscape is experienced.

### 6. Additional reporting qualifications

- World seeds, walks and permutations are disjoint. Spin initialization uses split-local episode indices, so some initial spin configurations recur across splits. I found no answer leakage. Describe the splits precisely as disjoint worlds with deterministic initialization reuse.
- The matched `ungated_clr` comparison provides the strongest evidence about coherence dependence. The Hebbian arms also change maintenance and update mechanics.
- Gate 3 establishes dependence on these dynamics within the tested architecture. It cannot establish that every alternative architecture needs adaptive bonds.
- The bootstrap test addresses a zero-mean null. The effect margin is a separate observed-size requirement. Passing both does not provide a confidence guarantee that the population effect exceeds the specified margin.
- The equal-tailed bootstrap confidence intervals are not exactly dual to the absolute-value two-sided test under asymmetry. The sliding-count flood comparison illustrates this with a lower confidence endpoint of `+0.000331` and raw `p=0.051999`. The registered gate correctly uses the p-value.
- The 16-episode numerical refinement was preregistered. My full-evaluation refinement and posture subgroup analyses are additional exploratory audit checks.

The governing specifications are in [PROTOCOL.md](experiments/geometry_of_number/river_flood/PROTOCOL.md), with formal scope in [RiverAscent.lean](experiments/geometry_of_number/river_flood_proof/RiverAscent.lean).

**Final disposition — VERIFIED WITH CAVEATS.** Preserve the registered FAIL and both positive causal-control gates. Correct the posture interpretation, qualify structural preservation and restoration, and retain the steady-near, immediate-return, uniform and far-first negatives prominently.

No repository files were modified and no commits were created.
