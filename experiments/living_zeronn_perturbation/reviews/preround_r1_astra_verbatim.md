# Independent adversarial pre-run referee report

**Verdict — BLOCK**  
**Evidence tier — PRELIMINARY / EXPLORATORY**  
**Base commit — `f0a7a513443da6d21be7ee4052478baed5e5a8fa`**

## Story emerging from the audit

The sensor contains a genuine history-sensitive geometric mechanism, and several underlying mathematical identities hold up well. The current experiment cannot establish the proposed causal attribution. Its verdict engine can award success when the controls win, its equalized-anchor intervention preserves alternative memory channels, and its Module 92 comparison changes several physical mechanisms simultaneously. The prose experiment additionally reduces to replicated synthetic topic geometry.

**Do not execute the confirmatory benchmark until the P0 and P1 findings are resolved and independently re-reviewed.**

### File reference key

- **S** — [living_perturbation_sensor.py](zero_nn/living_perturbation_sensor.py)
- **E** — [exp_living_zeronn_perturbation_sensor.py](experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py)
- **P** — [PREREGISTRATION_LIVING_ZERONN_SENSOR.md](experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md)
- **T** — [test_living_perturbation_sensor.py](tests/test_living_perturbation_sensor.py)

## P0 Blockers

### P0-1 — Significant losses count as victories

**E:1321–1396, P:76–83**

Every inferential verdict checks two-sided `p_holm < 0.01` without requiring a favorable effect direction.

I reproduced this with synthetic verdict inputs. All eight hypotheses returned `True` despite supplying negative differences to every paired significance test.

For 24 uniformly negative differences, the exact two-sided p-value is `1.1920928955078125e-7`. Holm adjustment across 12 tests leaves `1.430511474609375e-6`.

**Minimal fix:** Require favorable signed-rank direction and a positive preregistered effect estimate alongside every adjusted p-value. Add regression tests for uniformly negative, mixed, tied and zero differences.

### P0-2 — Equalized Z preserves independent order memory

**E:385–386, 819–829, 1106–1107, 1235–1244. S:1188–1190, 1207–1217**

The anchor gap really is exactly zero after assignment. However, `f_site` and `s_site` retain order-sensitive history and subsequently drive both coupling updates. `A` also independently preserves history.

I reproduced a change of `0.0188018` in the bivector integral by clearing only the two traces while preserving Z, K, A and precision. The original integral norm was `0.0345252`.

**Minimal fix:** Preserve the existing arm as an all-memory-except-Z intervention. Add isolated K-only, A-only, trace-only and matched-null transplants, resetting every other state variable to identical values. Verify precision equality across both replicates and all families.

### P0-3 — Module 92 ablation confounds propagation, plasticity and readout

**E:265–274. S:1038–1051, 1178–1185, 1364–1369**

The flat arm simultaneously changes:

- Symmetric propagation normalization to `K/N`.
- Chiral propagation normalization to `A/N`.
- The alignment law and removal of meta-alignment.
- Frontier weighting to uniform weighting.

An independent synthetic history produced effective symmetric coupling norms of `0.7573` versus `0.0568`, and effective chiral norms of `0.5568` versus `0.0157`.

The flat readout itself actually receives greater total weight in that example. The major starvation occurs upstream.

**Minimal fix:** Make the primary smearing comparison use identical evolved states and sibling trajectories, changing only the normalized readout weights. Separate normalization and meta-alignment ablations, including gain-matched controls.

### P0-4 — The claimed MotionGate tests a different observable

**S:1386–1410, P:14–19, 36. [Motion.lean:94–109](../coherence-core/lean/Motion.lean:94), [CONTINUITY.md:75–81](../coherence-core/docs/CONTINUITY.md:75)**

The implementation tests the Frobenius power of the entire bivector field. The reference physical gate tests the cue response `T_k @ q_hat`, with a separately defined exposure mass.

I reproduced a concrete disagreement using synthetic seed 358.

| Quantity | Value |
|---|---:|
| Implemented matrix power ratio | 5.211007 |
| Cue-response power ratio | 3.672930 |
| Implemented transient mass | 0.313588 |
| Implemented gate | OPEN |
| Reference cue-power criterion | FAIL |

The new mass threshold `0.15` also differs from the historical exposure threshold `1`.

**Minimal fix:** Compute and report both gates independently. Use the reference cue-response and exposure definition for any DO-11 equivalence claim. Retain the matrix gate as a separately preregistered exploratory observable.

### P0-5 — Family 3 does not instantiate the registered prose task

**E:905–957, 974–1010, 1092–1095, 1210–1226. P:63–68, 83**

The corpus consists of templated vocabulary lists. The five topical domains use the same word-position incidence structure under vocabulary substitution.

Independent embedding inspection established:

- All five topical domains have numerical rank **2** each.
- Their corresponding passage Gram matrices agree within `2.84e-15`.
- Maximum seen/unseen cosine is `2.33e-15`.
- The unseen-law vocabulary participates in constructing the embedding.
- The probe is a manually constructed domain mixture.
- Donors use interleaved three-word fragments, with identical textual material reused across all 12 worlds.

This is an informative synthetic geometry benchmark. It cannot support claims of real narrative processing or unseen-domain generalization.

**Minimal fix:** Relabel the current task as synthetic lexical geometry. For the registered prose claim, introduce genuine independently sourced passages, hash-locked corpus partitions, held-out narrative realizations, actual probe words and a defined out-of-vocabulary protocol.

### P0-6 — Confirmatory execution safeguards are bypassable

**E:1424–1433, 1444–1464, 1479–1484**

`--confirmatory --allow-dirty` bypasses the clean-tree requirement. The driver hashes sources after execution, and fixed receipt names allow previous evidence to be overwritten.

**Minimal fix:** Reject `--allow-dirty` in confirmatory mode. Bind source, protocol, tests and seed manifest hashes before execution, verify them again afterward, and create immutable uniquely named receipts with exclusive creation.

## P1 Major Findings

### P1-1 — Static endpoint control is lossy and scale-incompatible

**S:1271–1279. E:487–515, 661–663, 1287**

The static control reduces the entire endpoint atlas to one normalized positive anchor pull. Its unit-vector distance is compared directly against an unnormalized time-integrated matrix distance.

Family 1 tests raw margins. Family 3 silently changes the static contrast to scale-invariant margin.

**Fix:** Include complete endpoint-array and Gram-matrix baselines. Use common dimensionless decoding metrics and preregister identical normalization rules across families.

### P1-2 — Frozen controls are systematically weak

**E:245–258, 285–294, 655–668, 877–886. S:1211–1213, 1364–1367**

Frozen K remains at dormant birth strength. Its readout intensity depends on those same weak bonds. No fixed-supercritical or norm-matched frozen control exists.

`frozen_sym_chiral` is evaluated descriptively but omitted from all registered inferential verdicts despite P:22.

**Fix:** Add fixed-supercritical, matched-conductance and post-history frozen controls. Require the claimed chiral comparison explicitly.

### P1-3 — Symmetric-only ablation also disables the slow trace

**S:1188–1190, 1204–1219. E:275–279**

Setting `living_a=False` prevents both filter updates, removing the slow-trace contribution to symmetric K plasticity.

**Fix:** Update sensory filters independently of the A-write switch. Disable only antisymmetric coupling creation and propagation.

### P1-4 — Permutation controls destroy replicate correspondence

**E:363–369, 518–546, 806–808, 1097–1100**

Independent permutations across replicates eliminate reproducible sequence identity by construction. The permuted-prefix labels are arbitrary assignments to independent draws from the same distribution.

These are valid chance-null controls. They cannot isolate the advantage of the proposed physics over other reproducible arrangements.

**Fix:** Retain these nulls and add matched permutations shared across replicates, donor-label reassignment, and simple recency-weighted geometric baselines.

### P1-5 — Donor noise changes the classifier

**E:729–751, 839–860**

Clean accuracy uses cosine similarity. Noisy accuracy switches to Euclidean distance on unnormalized representations.

A synthetic zero-noise example scored `1.00` clean and `0.75` noisy. The discrepancy arises entirely from the scoring rule.

At `D=12`, expected additive squared noise is `66σ²` for the skew matrix and `12σ²` for the vector. Representation magnitudes also differ substantially.

**Fix:** Use the same classifier before and after noise, equalize signal-relative noise or explicitly match physical acquisition noise, and enforce zero-noise identity.

### P1-6 — Missing third-site validation is scored as perfect

**S:399, 575–582, 601–603, 1337–1345. E:468–470, 579–584, 644–646**

Production probes permit two-site-only decoding. `None` held-out error becomes `0.0`. Failed pair searches can also report zero maximum ratio error.

I reproduced a valid two-site result with `cross_validated_multiview=False` and `heldout_third_site_max_err=None`.

**Fix:** Require third-site CV for registered onset claims. Preserve missing values, valid counts and abstention reasons. Evaluate both orders, replicates and resolutions.

### P1-7 — `ratio_error` is a normalized surrogate

**S:533–546. [Motion.lean:151–152](../coherence-core/lean/Motion.lean:151)**

The Lean bound uses `‖P(d + az)‖ / ‖Pz‖`. The implementation projects the already-normalized solution, losing the factor `‖d + az‖`.

**Fix:** Evaluate the original unnormalized bound, retain the normalized consistency metric under a separate name, and measure actual coefficient error on synthetic known-input trials.

### P1-8 — Preregistration and verdict machinery disagree

**E:588–612, 674–684, 1257–1295, 1340–1396. P:46–51, 76–83**

- Family 3 lacks the required permuted donor contrast.
- H3 substitutes a scale-invariant static margin.
- The noise curve omits registered transient separation SNR.
- Fine resolution omits several controls and paired comparisons.
- Step-cap totals cover only selected AB probes.
- Resolution sign parity checks the inner product of first-replicate contrasts, without checking held-out decisions.
- H2b does not verify its exact zero-Z requirement.
- H2c divides by a `1e-12` floor even when the flat median margin is negative.
- Ratios of medians are used where the protocol does not clearly distinguish them from paired median ratios.
- Holm families and the relationship between the stated `0.05` family level and `0.01` decision threshold need explicit registration.

**Fix:** Implement one machine-readable endpoint manifest and boundary tests for every registered requirement.

### P1-9 — CLR and Module 92 correspondence is overstated

**S:15–28, 1030–1043, 1178–1198, 1357–1367**

The implemented K drift adds supercritical nucleation and clipping to the canonical CLR equation. At `K=0`, this can create a positive derivative where the canonical drift vanishes.

Module 92's [Kirchhoff series law:2296–2299](../wt-foundation-rung21/Foundation/Rung2_Matter_3D/AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean:2296) differs from the regularized symmetric degree normalization implemented here.

Moreover, for unit anchors the frontier expression simplifies exactly to

\[
\|z_i-M_i\|^2+1-\|M_i\|^2+0.1
=2.1-2z_i^\top M_i.
\]

The purported independent frustration contribution cancels algebraically.

**Fix:** Label these as exploratory CLR extensions, add canonical-drift and component ablations, and derive or independently validate the proposed frontier statistic.

### P1-10 — Geodesic edge cases silently corrupt measurements

**S:138–140, 166–169, 258–266, 280–293, 326–336**

- Zero rows pass whole-matrix validation.
- Near-antipodal log maps with `sin θ ≤ 1e-8` and negative cosine return zero. I reproduced this at `π − 5e-9`.
- The exponential map caps at `1.45`, but inversion flags saturation near `π/2`. I reproduced three capped sites with zero saturation flags and all three eligible.

**Fix:** Reject zero rows, explicitly abstain at unresolved antipodes, propagate per-site cap masks and exclude capped onset measurements.

### P1-11 — Birth equilibrium and resolution convergence remain unverified

**S:748–770, 1122–1137, 1197, 1213. E:251–259, 601–603**

The birth solver uses raw K while streaming uses normalized effective K. Solver convergence diagnostics are discarded. A synthetic birth state retained maximum endogenous tangent `0.00525`.

Equal-duration synthetic runs at `dt=0.1, 0.05, 0.025` showed K norms `1.1401, 1.1773, 1.1971`. Sherman–Morrison remained accurate, while coupled dynamics exhibited ordinary discretization drift.

**Fix:** Check equilibrium under the actual streaming vector field. Register convergence tolerances for K, A, transient amplitude, gates and held-out classifications.

### P1-12 — Replay and purity checks have incomplete coverage

**E:147, 189, 214, 228, 979, 1002, 1015, 1032, 1444–1464. T:51–80**

The replay checks only the first Family 1 world at coarse resolution. The AST test scans only the sensor.

The driver contains seven `sorted` calls and one `argsort`. The test itself contains `sorted` at T:66. These are accounting and spectral-processing operations, but a whole-package zero-selector claim fails.

**Fix:** Define the selector prohibition's scope explicitly. Verify every dry-run seed, resolution and family with timing and resource metadata excluded. Bind loaded module identity to the hashed file.

## P2 Minor Notes

- **S:992–1015** — `clone()` renormalizes Z through the constructor. I observed a `1.11e-16` difference and unequal clone digests. Copy tensors directly. Include `eps_anc` and configuration in the digest.
- **S:187–234** — The advertised large-K Bessel accuracy fails near the handoff. Independent high-precision evaluation found approximately `1.20e-11` error immediately above 32. The default `k_cap=5` avoids this branch.
- **S:1074–1077** — Cold familiarity can equal `2.22e-16`. Exact-zero tests are numerically brittle.
- **S:1211–1213** — Frozen positive K permits nonzero chiral activity, contradicting the module header's categorical claim.
- **E:1001–1009** — The prose embedding uses positive-eigenvalue spectral truncation. Document that choice accurately and freeze the embedding because repeated eigenvalues permit basis rotations relative to independently sampled anchors.
- **E:1268–1270** — Missing static/permuted diagnostics default to successful values. Report unavailable metrics explicitly.
- **E:796–802** — Donor 3 reverses within-pair orientation. It does not reverse the entire temporal sequence.
- **T:83–265** — Add adversarial tests for verdict direction, scoring consistency, trace isolation, saturated sites, exact cloning and reversed arm execution.

## Verified Strengths

| Check | Independent result |
|---|---|
| Existing tracked `zero_nn/` edits against base | **0** |
| Normal Python sensor suite | **7/7 passed** |
| Optimized Python sensor suite | **7/7 passed** |
| Bare Python assertions across all three Python files | **0** |
| Sensor banned AST selectors | **0** |
| ML or SciPy runtime imports observed | **0** |
| Actual workstation path leaks found | **0** |
| Sherman–Morrison direct inverse agreement | `< 1.4e-15` |
| Independent proper rotation covariance error | `3.86e-16` |
| Independent improper reflection covariance error | `3.44e-16` |
| Parent-state mutation in independent probe check | **0 bits** |
| Exact signed-rank DP against exhaustive enumeration | **3,125/3,125 matched** |
| Holm adjustment implementation | Correct for supplied family |
| Equalized anchor coordinates | Exact zero gap by construction |

The two-view reconstruction formula, uncapped spherical exponential/logarithm inverse, skew-symmetric assembly, tangent orthogonality, causal rank-one precision update and strict matrix-valued Cauchy duration bound are mathematically sound within their stated domains.

The statistical arithmetic is sound. Its interpretation and verdict wiring require correction.

### Audit custody

SHA-256 fingerprints were unchanged across the audit.

| File | SHA-256 |
|---|---|
| S | `5179080d46bd64bb0554c184f4b6dc296e3d28df90d5e15b1be2827e8a3f5876` |
| T | `8a963d65d51b8f8b58d6ce33596b0fb4bdeed02d4ef7b04d1ab38bba76428cd0` |
| P | `5a59937c2f9af77269dc4780327ec31651f3829c4b09bab071238042529ca85c` |
| E | `04917bcd1233f2cbfad4b1d6f851b47087dac182e7f49980db2d4eb317160bf9` |

**Final disposition — BLOCK.** No files edited. No confirmatory benchmark executed. No confirmatory seeds inspected experimentally. All independent numerical counterexamples used synthetic, non-confirmatory inputs.
