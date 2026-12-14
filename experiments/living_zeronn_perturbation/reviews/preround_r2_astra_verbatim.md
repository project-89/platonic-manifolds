# Independent adversarial pre-run referee report — R2

**Verdict — BLOCK**  
**Evidence tier — PRELIMINARY / EXPLORATORY**  
**Base commit — `f0a7a513443da6d21be7ee4052478baed5e5a8fa`**  
**Disposition — Do not execute the confirmatory benchmark.**

## Story emerging from the audit

The remediation substantially improves the experiment. The paired readout comparison now genuinely uses one physical trajectory, the isolated transplants remove the original trace confound, and the signed-rank arithmetic survives independent exhaustive verification. The prose embedding is also substantially more credible than its predecessor.

However, the experiment still permits positive conclusions that exceed the evidence. I reproduced an **eight-of-eight passing verdict despite explicit violations of registered gate and numerical accuracy requirements**. I also reproduced a Git cleanliness bypass and found that the advertised frame covariance breaks when the birth equilibrium solver is included in the experiment. The prose donor experiment reuses considerably more material than its registration suggests.

These are material pre-run defects. The current dry receipt is reproducible, but its reproducibility does not establish the validity of the proposed inference.

## File reference key

All paths below are relative to the audited worktree.

| Key | Path |
|---|---|
| S | `zero_nn/living_perturbation_sensor.py` |
| E | `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` |
| P | `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` |
| T | `tests/test_living_perturbation_sensor.py` |
| J | `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T012431Z_d4a051ce2986.json` |
| R1 | `experiments/living_zeronn_perturbation/reviews/preround_r1_astra_verbatim.md` |
| M | `../coherence-core/lean/Motion.lean` |
| G | `../coherence-core/lean/MotionGate.lean` |
| C | `../coherence-core/docs/CONTINUITY.md` |

## 1. R1 closure matrix

`CLOSED` means the original defect has been materially resolved. `PARTIAL` means the remediation addresses an important part of the finding while leaving a consequential omission or incorrect claim.

### R1 P0 blockers

| ID | Status | Direct verification |
|---|---|---|
| P0-1 | **CLOSED** | E:150–243, 1702–1791. Favorable mean, median, signed-rank direction and adjusted significance are required. T:311–326. |
| P0-2 | **PARTIAL** | E:605–611, 690–719, 1015–1020, 1048–1063. F1 and F2 isolation substantially fixed. F3 order precision parity is unchecked, and F3 implements only KA transplants at E:1521–1527, 1602–1607. |
| P0-3 | **CLOSED** | S:1656–1666, 1783–1818. E:617–621, 666–668. Identical trajectory and matched total readout weight to floating-point tolerance. Separate dynamics controls exist. |
| P0-4 | **PARTIAL** | S:1536–1568 correctly separates cue and matrix power. The new exposure functional and additional cue-mass threshold do not establish reference DO-11 equivalence. G:8–23, C:75–81. |
| P0-5 | **PARTIAL** | E:1137–1275, 1308–1358, 1422–1454. Real sentences, train-only embedding and actual probe words implemented. Donor narratives repeat at E:1546–1567. Independent sourcing and genuinely distinct donor realizations remain unresolved. |
| P0-6 | **PARTIAL** | E:1826–1837, 1880–1888, 1922–1937. Dirty override rejection and exclusive receipt creation implemented. Git cleanliness bypass remains at E:279–289. Seed manifest is not reverified after execution. |

### R1 P1 major findings

| ID | Status | Direct verification |
|---|---|---|
| P1-1 | **CLOSED** | E:383–402, 676–688, 1043–1046, 1512–1519, 1599–1600. Complete endpoint and Gram baselines with common scoring. Full-Z order superiority remains exploratory. |
| P1-2 | **PARTIAL** | E:613–615, 721–744, 1022–1023, 1065–1081, 1714–1716, 1761. Norm-matched frozen and inferential chiral arms added. No post-history freeze or verification of supercriticality. |
| P1-3 | **CLOSED** | S:1387–1391, 1405–1407, 1420–1435. T:239–245. Sensory filters update independently of A plasticity. |
| P1-4 | **PARTIAL** | E:576–589, 746–768, 1000–1004, 1041. Shared-order and reassigned controls added. No recency-weighted geometric baseline. F3 remains independent permutation only. |
| P1-5 | **PARTIAL** | E:437–523. Cosine classifier and zero-noise identity fixed. Relative-noise normalization differs from P:64, and zero representations can receive correct classifications. |
| P1-6 | **PARTIAL** | S:659–666, 685–695, 739–752. E:405–434. Missing errors preserved. Fine-resolution accuracy thresholds and F3 abstention accounting remain incomplete at E:1744–1749, 1634–1635. |
| P1-7 | **PARTIAL** | S:612–638 computes an unnormalized residual. It substitutes the fitted coefficient for the reference coefficient. T:195–212 independently tests the theorem without testing the returned diagnostic against that bound. |
| P1-8 | **PARTIAL** | E:881–897, 1098–1114, 1656–1668. Holm families now have the correct sizes. Material endpoint omissions remain at E:781–833, 1702–1749, 1775–1791. |
| P1-9 | **PARTIAL** | S:15–26, 1395–1414, 1656–1664. Extended CLR and degree-normalization framing improved. Meta ablation changes an additional coefficient. Nucleation scaling and exact exponential claims remain inaccurate. |
| P1-10 | **CLOSED** | S:157–164, 300–313, 334–355, 392–404, 1630–1646. T:134–164. Zero rows, unresolved antipodes and capped onset sites addressed. |
| P1-11 | **PARTIAL** | S:816–843, 923–935. E:304–323, 784–813. Birth field corrected, but convergence is not enforced and full-pipeline covariance fails. Resolution convergence coverage remains incomplete. |
| P1-12 | **PARTIAL** | T:59–102, E:268–276, 1848–1878. Sensor-selector scope and loaded-path binding improved. All actual dry outputs replay exactly. F2 and F3 have no second resolution despite P:103 and J:3926. |

### R1 P2 minor notes

Numbering follows their order in R1.

| ID | Status | Direct verification |
|---|---|---|
| P2-1 | **CLOSED** | S:1198–1223, T:235–237. Exact tensor cloning and configuration digest. |
| P2-2 | **PARTIAL** | S:238–277, T:105–127. Original K=32 failure repaired. Advertised global error still fails immediately above K=100. |
| P2-3 | **CLOSED** | S:1281–1286, T:291–300. Appropriate floating-point tolerance for cold familiarity. |
| P2-4 | **CLOSED** | S:27–31, 1421–1427. Positive frozen K can conduct chiral flow, now disclosed. |
| P2-5 | **PARTIAL** | E:1282–1297, 1346–1358. Positive spectral truncation and canonical signs implemented. Embedding bytes remain unfrozen, and stale PPMI descriptions persist. |
| P2-6 | **CLOSED** | E:1631–1642. Missing static diagnostics are omitted instead of assigned successful defaults. |
| P2-7 | **CLOSED** | E:991–998, P:63. Donor 3 accurately described as within-pair reversal. |
| P2-8 | **PARTIAL** | T:134–164, 234–274, 311–368. Several requested regressions added. No full verdict-boundary, actual transplant-isolation, or independent birth-covariance regression. |

**R1 closure tally — 10 CLOSED, 16 PARTIAL, 0 wholly untouched.**

---

# 2. R2 findings

## P0 — Blockers

### R2-P0-1 — Verdict engine permits registered failures to pass

**E:1702–1749, 1775–1791. P:88–95.**

I constructed synthetic summary inputs with favorable signed-rank contrasts and supplied the following violations simultaneously.

| Registered requirement | Synthetic input accepted |
|---|---:|
| Frozen dormant cue-gate openings | 48/48 |
| Frozen supercritical cue-gate openings | 48/48 |
| Fine-resolution maximum Lean ratio error | 0.01 |
| Fine-resolution maximum held-out error | 0.0001 |
| Fine-resolution unseen matrix false triggers | 24/24 |

The verdict engine returned:

```text
all_passed = True
passed_count = 8
total_hypotheses = 8
```

No confirmatory experiment was executed. This was an isolated in-memory verdict-function test.

Specific omissions include:

- E:1712–1713 checks only frozen matrix gates.
- E:1744–1748 checks CV counts at both resolutions but numerical accuracy only at coarse resolution.
- E:1738–1743 checks coarse false triggers only.
- E:1782–1783 accepts an aggregate valid-only F3 cosine without requiring complete recovery coverage.
- The engine does not enforce expected sample cardinalities or consistency between summaries and underlying rows.

**Minimal fix:** Implement explicit endpoint validation for every registered requirement. Require expected denominators, both frozen gate types, both resolution-specific numerical bounds, and complete recovery accounting. Add adversarial tests that independently violate each conjunct and require the associated hypothesis to fail.

### R2-P0-2 — Confirmatory Git cleanliness guard is bypassable

**E:279–289, 1831–1837, 1880–1888. P:99–103.**

The current worktree contains untracked sensor, test, protocol, driver and receipt files.

Ordinary `_git_provenance()` correctly reports dirty. With the ordinary Git configuration setting `status.showUntrackedFiles=no`, the same function reports:

```text
git_dirty_at_run = False
protected_zero_nn_edits = []
```

This occurred without changing any file or Git configuration persistently. None of the four audited source files is currently tracked at HEAD.

The driver could consequently treat uncommitted scientific code as clean and attribute its execution to the base commit.

Additional weaknesses:

- E:262–265 hashes sorted sets, losing seed order, repetitions and block assignment.
- E:1880–1883 never recomputes the seed manifest.
- Post-run Git cleanliness is obtained but never enforced.
- Loaded-file path identity does not establish that the four hashed files are committed at HEAD.

**Minimal fix:** Force `git status --porcelain=v1 --untracked-files=all`, independently verify each required file against its HEAD blob, recheck cleanliness before receipt creation, and hash the ordered seed sequences and block boundaries both before and after execution.

### R2-P0-3 — The registered frame-covariance audit excludes the birth solver

**S:828–935. E:799–813. P:30, 57–59, 91.**

The driver solves the original birth state once and subsequently rotates that already-settled state.

I independently repeated the complete birth solve on transformed initial coordinates using dry seed `2001`, keeping K fixed. I then evolved the same transformed AB history and compared the resulting probe.

| Error or diagnostic | Improper reflection | Proper rotation |
|---|---:|---:|
| Determinant | −1 | +1 |
| Original solver iterations | 325 | 325 |
| Transformed solver iterations | 321 | 316 |
| Birth coordinate covariance error | 0.0266220 | 0.0201265 |
| Birth Gram error | 0.0148713 | 0.0219205 |
| Full-pipeline bivector covariance error | 0.00498835 | 0.0105971 |
| Rotating only the solved state | 3.34e-15 | 3.21e-15 |

The nonzero Gram error rules out a harmless global coordinate rotation as the complete explanation.

The registered `1e-11` covariance claim fails by many orders of magnitude when the advertised solver participates.

**Minimal fix:** Include transformed-input birth solves in the covariance audit. Establish a numerically stable solver and justified convergence target, or explicitly restrict the covariance claim to streaming and readout conditional on a fixed birth atlas. Register birth-solver sensitivity separately.

### R2-P0-4 — Family 3 reuses dry-run test material and only two donor narrative pairs

**E:1219–1275, 1438–1454, 1546–1567. P:27, 67–74, 95.**

The train/test sentence split is real. The dry/confirmatory narrative split is absent.

Scenario selection uses the index within `seeds`. Consequently, the first two confirmatory order scenarios reuse the exact dry-run test passages and probe words.

The donor problem is more severe:

```python
rep1_i = s_idx % 2
rep2_i = 2 + (s_idx % 2)
```

There are only two distinct donor passage-pair constructions across sixteen worlds. Both have already appeared in the dry run. The donor probe sequence also repeats after eight scenarios.

This supports a conditional random-initialization experiment on a small fixed corpus. It cannot establish sixteen independent held-out donor narrative realizations.

**Minimal fix:** Separate development and confirmatory prose material by immutable passage identifiers. Supply distinct confirmatory donor narrative realizations or explicitly restrict the estimand to repeated random worlds conditional on the two fixed narrative pairs. Preserve the already inspected material as development evidence.

---

## P1 — Major findings

### R2-P1-1 — Held-out decision flips are undercounted

**E:383–402, 784–797. P:43, 88.**

Resolution parity compares the conjunction `blind_sep` alongside a first-replicate contrast cosine.

With identical training prototypes `(+1, −1)`, consider held-out scores:

| Resolution | AB score | BA score | `blind_sep` |
|---|---:|---:|---|
| Coarse | +2 | +1 | False |
| Fine | −1 | −2 | False |

Both individual classifications flip. The current implementation records zero flips when the training contrasts agree.

**Minimal fix:** Compare each held-out decision separately, including ties and abstentions. Store the resulting per-world decision vectors and count any changed classification.

### R2-P1-2 — Solver curvature transport and convergence are incomplete

**S:887–921, 923–935, 1150–1161, 1183–1196. E:304–323, 977, 1439.**

The analytical energy gradient is sound. For dry seed 2000, a tangent finite-difference check gave `−0.21817079498553937`, against analytical `−0.21817079500961567`.

However:

- S:899–900 projects historical curvature vectors into a new tangent space without recomputing their reciprocal inner products.
- Projection transport is not isometric, so the old `rho_list` values generally cease to equal the reciprocal transported curvature.
- Rejected curvature updates also skip transport of existing history.
- The solver returns ordinary diagnostics after exhausting its iteration budget without requiring convergence.
- F2 and F3 discard the birth residual.

All six dry worlds and sixty additional synthetic worlds tested reached the nominal birth tolerance. That favorable observation does not resolve the frame sensitivity.

**Minimal fix:** Maintain consistent transported curvature pairs, invalidate unsuitable pairs, return an explicit convergence flag, verify the actual streaming residual at construction, and fail closed across every family.

### R2-P1-3 — Fine-resolution, frame and noise audits remain incomplete

**E:716–768, 781–833, 838–875, 944–948. P:43–59, 103.**

I verified 20 F1 arms at coarse resolution and only 9 at fine resolution.

The omitted fine-resolution arms include the matched-null, trace-only, A-only, K-only, chiral frozen, permutation and dynamics controls.

Additional omissions:

- Reflection tests cover AB replicate 1 at coarse resolution only.
- Noise-curve onset statistics cover AB replicate 1 only.
- K and A convergence use AB replicate 1 only.
- Transient convergence measures direction without registering amplitude convergence.
- F2 and F3 operate exclusively at `dt=0.1`.

The dry receipt's replay label `all_dry_run_seeds_3families_2resolutions` therefore overstates the simulation coverage.

**Minimal fix:** Generate an explicit family × resolution × arm × replicate × order audit manifest. Implement the registered coverage or narrow the registration before locking it.

### R2-P1-4 — The reported Lean ratio residual does not bound actual coefficient error

**S:612–638. T:195–212. M:151–160.**

The normalization error from R1 is repaired. The remaining problem is the coefficient used inside the numerator.

The implementation computes

\[
\frac{\|P(d+\hat a z)\|}{\|Pz\|},
\]

where \(\hat a\) is the fitted plane ratio. The theorem's informative coefficient-error bound instead requires an independently specified reference \(a\).

I constructed three orthogonal anchor poses with perfectly consistent responses to a displaced cue. The decoder produced:

- Valid multiview CV.
- Maximum reported Lean residual `2.29e-16`.
- Actual coefficient error relative to the original cue `0.0773501`.

This is expected for a coherent measurement displacement. The internal geometric consistency residual cannot detect it.

**Minimal fix:** Rename the production diagnostic to fitted unnormalized plane residual. For known-input trials, separately compute the reference-coefficient bound and actual coefficient error. Test the sensor's returned values directly against those quantities.

### R2-P1-5 — The reference gate designation remains unsupported

**S:1542–1544, 1553–1568. P:21–23. G:8–23. C:75–81.**

Cue-response power is now correctly computed on `T_k @ q_hat`.

The implementation additionally defines exposure as

\[
\Delta t\sum_k \phi_{\rm Burg}^2 D
\operatorname{mean}_i[\max(0,z_{ik}^{\mathsf T}\hat q)^2].
\]

It also requires cue transient mass at least `0.05` and valid onset.

The reference gate uses local exposure and recent-versus-saved selection semantics. No derivation establishes that this new exposure functional implements those semantics.

**Minimal fix:** Preserve the correct cue-power inequality. Label the aggregate gate as an exploratory DO-11-inspired extension unless the exposure mapping and selection semantics are independently established.

### R2-P1-6 — Donor separation can increase without donor information

**E:480–523, 1111, 1665, 1773. P:94–95.**

`between_sep_norm` is the mean cross-replicate distance for mismatched labels. It contains arbitrary replicate displacement.

A concrete counterexample uses all four first-replicate donors equal to `[1,1]` and all four second-replicate donors equal to `[-1,-1]`.

The scorer returns:

```text
clean_acc          0.0
cosine_margin      approximately 0
between_sep_norm   2.8284271247461903
fisher_snr         1.0
```

Increasing the displacement increases the registered H2c endpoint despite completely absent donor identity. Repeating a positive contrast across 24 worlds gives a Holm-adjusted p-value of `1.3113e-6` in an eleven-test family.

The dry matched-null receipt itself exhibits nonzero between-donor separation with zero cosine margin at J:2985–2994.

**Minimal fix:** Use a contrast that removes within-donor replicate displacement, such as between-minus-within distance, cross-validated centered separation, or an explicitly registered normalized donor discrimination metric.

### R2-P1-7 — Missing donor representations can be classified correctly

**S:1647–1651. E:487–501, 1036–1041, 1594–1598.**

A failed onset produces zero gated readout. The cosine classifier assigns zero similarity whenever either representation is zero.

I supplied four skew-matrix prototypes, one zero and three mutually orthogonal. The held-out representation for the zero prototype was the negative sum of the other three.

The missing prototype won because zero exceeded every negative valid similarity. The classifier returned `1.00` accuracy.

**Minimal fix:** Carry onset validity into donor scoring. Treat invalid prototypes and evaluations as abstentions retained in the denominator. Report validity and abstention counts for every arm.

### R2-P1-8 — More causal isolation is needed for the dynamics claims

**S:1395–1414. E:534–539, 613–615, 721–744. P:17–20, 54.**

Disabling meta-alignment changes the local geometric coefficient from `0.25` to `0.35` while removing the meta term. This remains a two-component intervention.

The implemented nucleation contribution is multiplied by `eta_k` inside `dK`, while P:17 presents it as an additive term outside the canonical drift.

The self-severing implementation uses explicit Euler updates and nonlinear Bessel drift. The description of exact exponential self-severing is unsupported for this discretization.

The frozen norm-matched control also starts from a birth atlas settled under the original K. I measured initial endogenous tangents of `0.1920` and `0.2188` in dry worlds 2000 and 2001 after replacing K with the frozen scaled graph.

**Minimal fix:** Keep the local alignment coefficient fixed in the pure meta ablation. State the implemented drift exactly. Distinguish common-birth frozen interventions from equilibrated frozen controls and add a post-history freeze.

### R2-P1-9 — Transplant verification is incomplete across families

**E:690–719, 1048–1063, 1467–1472, 1521–1527, 1574–1578, 1602–1607.**

The implemented KA-only transplants correctly clear both sensory traces. I found no surviving trace path in those assignments.

The checks remain asymmetric:

- F1 transplant anchor-gap verification compares only the first two transplanted states.
- F3 order does not verify AB/BA precision parity.
- F3 donor precision is checked but its maximum discrepancy is not recorded.
- F3 lacks isolated K-only, A-only, trace-only and matched-null controls despite P:74's broader language.
- Transplants inherit slightly different floating-point precision matrices instead of explicitly sharing a canonical commutative precision state.

**Minimal fix:** Centralize transplantation, validate every non-target tensor against its reference on every replicate, record precision gaps, and run the complete registered control set.

### R2-P1-10 — Relative-noise calibration disagrees with the registered equation

**E:478, 511. P:64.**

The code uses

\[
\sigma_{\rm rel}\operatorname{mean}_i\|R_i\|_F.
\]

The registered expected squared noise requires

\[
\sigma_{\rm rel}
\sqrt{\operatorname{mean}_i\|R_i\|_F^2}.
\]

For representation norms `(1,1,1,5)`, these yield squared scale factors `4` and `7`.

The fixed-floor Gaussian dimension correction is otherwise correct.

**Minimal fix:** Use RMS signal norm, lock the calibration population, and add unequal-norm regression cases.

### R2-P1-11 — Static superiority and prose recovery claims exceed the registered discrimination tests

**P:14, 88–95. E:898–905, 1634–1635, 1775–1790.**

F1 full-Z superiority is exploratory. H3 uses cosine-margin superiority over static endpoints without requiring superior donor accuracy or complete onset coverage.

In the supplied dry receipt, prose donor full-Z accuracy is `0.875`, while living accuracy is `0.75`. The corresponding cosine margins favor living. J:3030–3053.

Both results can coexist because the metrics answer different questions.

**Minimal fix:** Restrict conclusions to the actual preregistered metric, preserve full-Z accuracy comparisons prominently, and require valid recovery coverage before claiming raw-word recovery.

---

## P2 — Minor findings

| ID | Finding and reproduction | Minimal fix |
|---|---|---|
| R2-P2-1 | S:1664–1665, E:377–379. Four of 24 dry F3 paired probes had unequal floating-point weight sums. Maximum gap `5.55e-17`. | Register numerical equality within a stated tolerance. |
| R2-P2-2 | S:238–275. Independent 60-digit series evaluation found absolute errors `1.3563e-15` at `100.000001` and `1.0905e-15` at `100.01`. | Correct the asymptotic accuracy claim or extend the expansion. Default K remains safely below this branch. |
| R2-P2-3 | E:17, 1283, 1423. Stale PPMI/SVD descriptions remain after migration to normalized lexical diffusion. | Correct the documentation and receipt algorithm identifier. |
| R2-P2-4 | E:1366–1391, J:3844–3868. All four domains have numerical rank 11. The code tests spectral differences without enforcing numerical-rank diversity. | Distinguish effective participation ranks from numerical rank and accurately describe the check. |
| R2-P2-5 | E:1447–1448, 1542, 1549–1550. Bridge and donor OOV counts are discarded. The second bridge contains the OOV token `drifts`. | Report skipped and retained tokens for every stream. |
| R2-P2-6 | S:157–164, 529–530, 578–580. Input validation permits extreme finite row norms to overflow and permits zero residual rows into normalization when both norm floors are explicitly zero. | Validate every row norm for finiteness and require strictly positive active norms. |
| R2-P2-7 | E:1891, J:3943. The requested v2.1 receipt identifies itself as schema v2. | Version the schema or explicitly record the implementation revision. |

## 3. Independently verified strengths

| Check | Result |
|---|---|
| Existing protected `zero_nn/` changes against base | **0** |
| Actual workstation-path leaks in audited new files | **0** |
| Sensor banned AST selectors | **0** |
| Sensor and driver banned imports | **0 detected** |
| Sensor and driver bare assertions | **0** |
| Exact signed-rank DP, independent small-case enumeration | **3,125/3,125 matched** |
| Holm family sizes | **11 / 11 / 7** |
| Directional losing contrasts | Rejected |
| Normal Python permitted pytest cases | **7 passed** |
| Optimized Python permitted pytest cases | **7 passed** |
| Remaining test's scoring checks, executed separately in memory | **Passed in both modes** |
| Dry F1 replay against supplied receipt | **Bit-exact**, excluding elapsed time |
| Dry F2 replay against supplied receipt | **Bit-exact**, excluding elapsed time |
| Dry F3 replay against supplied receipt | **Bit-exact**, excluding elapsed time |
| Train/test exact sentence overlap | **0** |
| Training vocabulary | **444** |
| Reserved OOV axis maximum training cosine | **0.0** |
| Minimum cross-domain spectral difference | **0.6172** |
| F1 maximum transplant anchor gap | **0.0** |
| F2 maximum transplant anchor gap | **0.0** |
| F1 maximum precision discrepancy | **2.3133e-15** |
| F2 maximum donor precision discrepancy | **1.2756e-15** |
| F1 matched-null maximum separation | **4.3889e-17** |
| Maximum dry F1 birth tangent | **9.3129e-6** |

The lexical diffusion implementation at E:1328–1358 correctly builds the training-only symmetric normalized co-occurrence matrix, retains the leading positive eigenspace, applies fifth-power diffusion weights, and reserves the last coordinate. The actual order probes are single vocabulary words. Ordinary passage OOVs are skipped.

The two-view reconstruction, uncapped spherical inversion, capped-site exclusion, mean-collision recovery, independent sensory filters, exact cloning, and paired-trajectory construction are materially improved.

### Test-execution disclosure

T:339–346 launches a subprocess with the explicitly prohibited `--confirmatory` flag, paired with `--allow-dirty`.

I excluded that single combined test from both pytest invocations and separately executed its statistical and scoring checks through T:337 in memory. The rejection branch at E:1826–1828 was inspected directly.

Accordingly, I do **not** certify an unrestricted eight-of-eight pytest run. No prohibited command was invoked. Pytest caching and Python bytecode writes were disabled.

## 4. Audit custody

The supplied receipt SHA-256 matches its sidecar. The current four source hashes match the receipt's embedded provenance. The independently recomputed seed-manifest and bundle hashes also match.

| Artifact | SHA-256 |
|---|---|
| S | `ebda6ca5e7ef6578777e8deacab6020717abb3cb8f17036cea483348a222b2d7` |
| T | `56f60f486587d34269f5602c5ab3ffab81dd2774d7c7ac6472a33380a5da6260` |
| P | `41320477673c86287b94f4be8a074e2ade5ec41dbcf035f68bea25c514869432` |
| E | `3958599b1575102e552e261b5a3c79e5363b0b7bd75a801b8cfb2c33f1444cae` |
| J | `038cac4663f7dca5b1112bf374d61abbab09a1b1e823401369824405f35efd1f` |
| Seed manifest | `39209bae3d3afe3bf795451b78142ff0eadfbbadafed21350680845062091109` |
| Pre-run bundle | `d4a051ce2986b47c4e49d47bf5fd45b6379f388bd5be00e680635f6b583f2dd5` |

Independent dry replay used the receipt-matched Python 3.11.2 and NumPy 2.3.5 environment. All three family functions were executed directly in memory without invoking the receipt-writing entry point.

## 5. Residual limitations and honest disclosures to preserve

1. **Evidence remains PRELIMINARY / EXPLORATORY.** Lean identities establish mathematical properties under stated premises. Runtime correspondence requires separate validation.
2. **The unseen legal control is an engineered orthogonal null.** All sixteen legal words map to one axis. Zero false triggers cannot establish general unseen-language detection.
3. **The prose corpus is small and internally authored.** Its genuine sentences support a controlled lexical-stream experiment. Broader narrative generalization remains unestablished.
4. **The static controls retain substantial information.** Their successful classifications must accompany favorable living-margin comparisons.
5. **Numerical covariance is conditional on initialization.** Post-birth streaming covariance is excellent in the independently checked examples. Independently solved initializations show materially different outcomes.
6. **The dry noise curve contains an important negative result.** At `σ=1e-5` and `σ=1e-3`, reported onset validity and transient separation both fall to zero. J:93–114. Preserve abstentions in every denominator.
7. **Finite-step convergence remains empirical.** J:1813–1819 records approximately 2.99% median K drift and 6.01% median A drift between resolutions.
8. **The registration is prospective and local.** No independent timestamp authority or externally locked source bundle was established.

## Final disposition

**BLOCK — 4 P0, 11 P1, 7 P2 findings.**

Resolve the verdict omissions, Git provenance bypass, birth-solver covariance failure and prose partition problem before confirmation. Retain the current dry receipt and both rounds of review permanently. Require fresh independent pre-run review after remediation.

**Read-only custody maintained. No source files edited, created or deleted. No confirmatory benchmark executed. No confirmatory seeds evaluated experimentally.**
