# R4 Independent Adversarial Pre-Run Audit

**Verdict — BLOCK**

**Evidence tier — PRELIMINARY / EXPLORATORY**  
**Base commit — `f0a7a513443da6d21be7ee4052478baed5e5a8fa`**  
**Disposition — Withhold confirmatory execution pending remediation and fresh review.**

## Story emerging from the audit

The v4 remediation substantially improves the experiment. Every original R3 verdict attack now fails, the centered donor endpoint survives the requested displacement attacks, the genuine frozen-probe intervention works, and all three dry families replay bit-for-bit.

However, the verdict engine still grants **8/8 passing hypotheses to contradictory underlying observations**. I independently reproduced this with reversed held-out decisions, missing cosine observations, impossible coverage counts, and a violated matched-null threshold.

The physical sensor's conditional frame covariance is exceptionally good on the dry worlds. The independent birth solves retain measurable non-gauge discrepancies. The new frozen-probe results also show that learned history can support substantial discrimination even after probe-window plasticity stops.

**R4 disposition — 1 P0, 2 P1, 2 P2 findings.**

## File reference key

All citations below are relative to the audited worktree.

| Key | Path |
|---|---|
| S | `zero_nn/living_perturbation_sensor.py` |
| E | `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` |
| T | `tests/test_living_perturbation_sensor.py` |
| P | `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` |
| J | `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T020402Z_8365c1562a2e.json` |
| R3 | `experiments/living_zeronn_perturbation/reviews/preround_r3_astra_verbatim.md` |

---

## 1. R3 closure matrix

| Finding | Status | Direct verification |
|---|---|---|
| R3-P0-1 | **PARTIAL** | E:858–929, 990–1039, 2474–2589, 2591–2735. Original attacks rejected. Internally contradictory rows still pass. T:389–577. P:93–109. J:321–324, 3797–3805, 5518–5524, 5960–5979. |
| R3-P1-1 | **CLOSED** | E:799–815. Separate replicate centering eliminates the requested displacement effect. T:300–322. P:74,108–109. J:5602,5772,5784. |
| R3-P1-2 | **PARTIAL** | E:760–768, 799–849 correctly suppress invalid scoring. E:951–968, 1023–1039, 2672–2717 still accept contradictory coverage records. T:324–350. P:72,106–109. J:6254–6271. |
| R3-P1-3 | **CLOSED** | E:1362–1394, 1511–1522, 2660–2670. Independently verified all four trajectories, both signs and both resolutions. T:258–272 tests only coarse resolution despite its comment. P:31,64,105. J:12–23,7975–7985. |
| R3-P1-4 | **CLOSED** | E:239–244, 1396–1423, 1491–1501, 1523–1526. Both-sign independent solves and all five diagnostics verified. P:32,64. J:117–135. Dedicated numerical regression absent from T:258–272. |
| R3-P1-5 | **PARTIAL** | E:1797–1825, 1905–1947, 1980–2035, 2507–2525. Current corpus and scenario uniqueness pass. Historical exclusion checks and order-row identity verification remain incomplete. T:383–386,491. P:79–86,94,109. J:7321–7330,7841–7887. |
| R3-P1-6 | **CLOSED** | E:551–569, 1165–1181, 1245–1250, 1285–1306. S:1424–1431,1571–1607. Independent full-window byte comparison passes. T:248–256. P:55,59. J:3898–3909,3944–3976,4077–4090,4558–4570. |
| R3-P1-7 | **PARTIAL** | E:145–177, 2183–2202, 2290–2316, 2372–2377, 2406–2418, 2833–2861. All named arms and stream counts present. Shared-order permutation implementation is incorrect. T:467–512. P:86–87,117. J:6451–6500,7295–7320,8022–8061. |
| R3-P2-1 | **CLOSED** | E:919–929, 1349–1354, 1527–1528, 2599–2600. Held-out flips and train reversals are separate. T:522–523,567. P:63,102. J:3803–3804. |
| R3-P2-2 | **PARTIAL** | S:252–295. Both requested inputs pass. A new high-precision counterexample exceeds the revised global bound. T:61–65,112–129. P:18. J:7908. |
| R3-P2-3 | **CLOSED** | S:165–174,194–201,321–323,425–427,551–553,834–848,1459–1460. All requested overflow inputs rejected independently. T:137–160. P:29,39. J:10,4769,5730. |
| R3-P2-4 | **CLOSED** | E:2074–2097, 2300–2316, 2406–2418, 2833–2861. Spectral object corrected, ranks separated, individual stream counts and named coverage verified. T:383–386. P:84–87,117. J:6451–6500,7295–7320,7845–7879,7922–8061. |

**Closure tally — 6 CLOSED, 6 PARTIAL, 0 OPEN.**

---

## 2. New and surviving findings

### P0 — Blocker

#### R4-P0-1 — Contradictory raw observations still earn 8/8

**E:639–668, 858–905, 908–929, 951–968, 990–1039, 2541–2589, 2628–2639, 2642–2670, 2672–2735. T:389–577. P:93–109.**

I extracted the synthetic fixture from the actual test function in memory and independently called `evaluate_preregistered_verdicts`.

The R3 attacks are repaired.

| R3 attack | Passed hypotheses | Result |
|---|---:|---|
| Favorable fixture | 8/8 | Expected |
| Original five R2 violations, regenerated summaries | 6/8 | Rejected |
| Fine frozen cue opening | 0/8 | Rejected |
| Fine onset error | 0/8 | Rejected |
| Combined frozen opening, onset error, unseen trigger | 0/8 | Rejected |
| Actual first block 8/12 | 0/8 | Rejected |
| Eight held-out flips with reported zero | 0/8 | Rejected |
| Eight flips with regenerated summaries | 7/8 | Rejected |
| Single F2 fixed-noise accuracy zero, stale summary | 0/8 | Rejected |
| Every F2 fixed-noise accuracy zero | 0/8 | Rejected |
| Single or all F3 order rows marked dry | 0/8 | Rejected |
| Supplied living gate count 49/48 | 0/8 | Rejected |
| Supplied frozen denominator zero | 0/8 | Rejected |
| Negative raw or adjusted probability | 0/8 | Rejected |
| Wrong sample size or fabricated one-observation Wilcoxon | 0/8 | Rejected |
| Summary-versus-row disagreement | 0/8 | Rejected |
| Missing expected arm | 0/8 | Rejected |
| Birth residual `2e-6` in any individual family | 0/8 | Rejected |
| Pooled 96-probe median `0.999982` | 7/8 | H1d rejected |

The new attacks expose the remaining gap.

| Independent synthetic attack | Passed hypotheses |
|---|---:|
| Retain only one cosine across 96 declared F1 probes | **8/8** |
| Retain only one cosine across 64 declared F3 probes | **8/8** |
| Give adjacent worlds 0 and 8 multiview successes out of four each | **8/8** |
| Reverse every living held-out decision across both resolutions and F3 | **8/8** |
| Set `complete_coverage=False`, `n_valid_prototypes=0` on a living donor row | **8/8** |
| Cancel a prohibited `True` frozen opening with `-1` in another row | **8/8** |
| Set one living gate value to `2`, regenerate summaries producing 49/48 | **8/8** |
| Set all F1 matched-null `diff_norm` values to `0.1`, regenerate summaries | **8/8** |
| Set all F3 matched-null `diff_norm` values to `0.1`, regenerate summaries | **8/8** |
| Give every living F2 donor row clean accuracy `1.25`, regenerate summaries | **8/8** |
| Reverse stored within/between donor similarities while retaining favorable margins | **8/8** |
| Supply a fractional seed that truncates to the registered seed | **8/8** |
| Supply a negative birth residual | **8/8** |

The smallest particularly consequential reproduction requires a single assignment.

```python
a["per_world_dt005"][1]["arms"]["trans_matched_null"][
    "diff_norm"
] = 0.1

v = evaluate_preregistered_verdicts(
    a, b, c, is_confirmatory=True
)
```

Observed result:

```text
universal_integrity_ok = True
all_passed = True
passed_count = 8
```

P:103 requires the maximum matched-null difference to remain below `1e-12`. The supplied maximum stays zero because E:2631 reads the top-level field directly. The reconstructed median remains unchanged.

The decision-vector exploit is equally fundamental. E:658 defines successful blind separation as the decision pair `[1,-1]`. E:864,912–915,996 subsequently trust `blind_sep` independently of those decisions.

The favorable test fixture itself contains physically inconsistent records.

- T:414–422 sets `s_ab2 - s_ba2 = 0.8`, while the living `replicable_order_margin` is `0.52`.
- T:449–450 supplies four-way accuracies of `0.95`, `0.85`, `0.90`, and `0.80`. E:818 permits only multiples of `0.25` per world.
- T:491 omits the order sentence indices required to establish complete scenario identity.

**Minimal fix**

1. Add strict row-schema validation before aggregation. Reject numeric substitutes for Booleans, fractional counts, negative norms, and impossible four-way accuracies.
2. Require `0 <= n_multiview_cv <= n_valid <= n_total == 4` and `len(raw_cos_values) == n_valid`. Validate the required residuals and per-row medians.
3. Derive blind separation from validated decision vectors and scores. Check margin identities and invalid-decision conventions.
4. Reconstruct matched-null maxima from all relevant rows. Preserve per-world training-direction and audit observations for other registered maxima.
5. Enforce complement identities for prototype/evaluation counts, complete coverage, and within/between score identities.
6. Replace the favorable fixture with physically realizable records and add every counterexample above.

The supplied dry receipt reproduced correctly. This finding concerns the acceptance mechanism.

### P1 — Major findings

#### R4-P1-1 — F3 scenario identity and historical exclusions remain incomplete

**E:1797–1825, 1980–2001, 2010–2035, 2300–2316, 2507–2525. T:383–386,491. P:79–86,94,109. J:7321–7330,7841–7887.**

Independent examination of the current definitions produced:

| Property | Result |
|---|---:|
| TRAIN sentences | 68 |
| DRY sentences | 10 |
| HISTORICAL_DEV sentences | 26 |
| CONF sentences | 28 |
| Exact overlaps across all six split pairs | 0 |
| Retained-token overlaps across all six split pairs | 0 |
| Reserved legal-word leaks | 0 |
| Unique retained-token order scenarios | 16 |
| Unique unordered retained-token donor pairs | 16 |
| Donor cross-replicate domain repetitions | 0/64 |

Replacing all sixteen order scenarios with copies of the first correctly raises:

```text
Confirmatory order retained-token narratives not unique: 1/16
```

The equivalent donor-plan mutation also fails.

Three consequential omissions remain.

1. E:2508–2510 compares only the domain-pair string for order rows. I replaced all order sentence indices and probe words with repeated assignments. The verdict returned **8/8**.
2. E:1984–1987 checks four of the six split intersections. Adding one TRAIN sentence and one DRY sentence to the historical manifest still permits construction.
3. E:1999 excludes the historical vocabulary from the legal-word check. Adding `certiorari` to the historical manifest is accepted.

Historical custody remains incompletely established. The first eighteen archived sentences reconstruct the earlier `9f149bd7…` corpus digest. The available archival definition does not independently establish exhaustive coverage of the prior v3 corpus, which R3:271–276 records as 28 unique confirmatory sentences. The current historical exclusion manifest contains 26 sentences total.

**Minimal fix:** Validate every order row against its complete registered tuple, including both sentence indices, both bridge indices, probe word and assigned unseen word. Check all six split intersections and all four vocabularies. Preserve independently verifiable historical corpus manifests or explicitly narrow the historical-exclusion claim.

#### R4-P1-2 — F3 shared-order permutation applies the inverse permutation

**E:2183–2202,2290–2298. P:87,117. J:5993–6005,8040–8056.**

The missing named controls have been added. The shared-order implementation contains a mathematical error.

```python
order_b = sorted(
    range(n_b),
    key=lambda k: ref_idx[int(k * n_r // n_b)]
)
```

For equal-length bags this computes the inverse of `ref_idx`.

I invoked the actual nested helper extracted from the driver AST with a valid four-cycle.

```text
Reference permutation   [2, 0, 3, 1]
Expected shared order   [2, 0, 3, 1]
Actual shared order     [1, 3, 0, 2]
```

This affects real planned scenarios. Confirmatory order scenarios 4 and 9 have equal retained-token bag lengths of 30 and 28. The second dry scenario also has equal lengths of 29.

The unequal-length generalization additionally creates tied sorting keys when the second bag is longer.

**Minimal fix:** Apply `ref_idx` directly for equal lengths. Define and preregister a deterministic relative-position mapping for unequal lengths using reference permutation ranks. Test identity, a non-self-inverse cycle, unequal lengths, complete token preservation and both dry scenarios.

The existing shared-order dry measurements should remain archived with their actual intervention identified.

### P2 — Minor findings

#### R4-P2-1 — Revised global Bessel accuracy bound is still false

**S:252–295. T:61–65,112–129. P:18. J:7908.**

I evaluated the sensor against an independent 95-digit modified-Bessel power series and cross-checked the result using a high-precision continued fraction.

| K | Absolute error | Registered `1e-15` bound |
|---|---:|---|
| `129.631` | `5.376740231838132e-16` | Pass |
| `140.88141386181718` | **`1.012527361444395e-15`** | Fail |

For the new counterexample:

```text
Input Float64 hex     0x1.19c348ad7d7dep+7
Sensor                0.9964445725932184
Independent reference 0.996444572593219404236874515359...
```

`K=1e-310` correctly returns `5e-311` with `np.errstate(over="raise")`.

T:61–65 uses the same Float64 continued-fraction recurrence as the implementation. Increasing recurrence depth cannot independently detect shared rounding error.

**Minimal fix:** State an empirical error bound over a specified, tested interval and use independently generated high-precision reference values. Add the new counterexample. The registered experiments use `k_cap=5`, so the observed discrepancy lies outside their operating range.

#### R4-P2-2 — Malformed structures can escape the fail-closed verdict API

**E:919–929,2584–2591,2660–2669. T:557–577.**

Two independent mutations produce uncaught exceptions.

| Mutation | Result |
|---|---|
| Empty `heldout_decision_vec` | `IndexError` |
| Remove `conditional_post_birth_cov` | `KeyError` |

The former occurs during reconstruction. The latter occurs after the guarded validation block.

These failures prevent a favorable verdict but defeat the structured rejection and receipt-recording behavior.

**Minimal fix:** Validate required keys, vector lengths and types before indexing. Cover the complete verdict evaluation with structured rejection for malformed inputs.

---

## 3. Independently verified scientific and engineering strengths

### Donor displacement and invalid observations

I independently reproduced both vector and orthonormal skew-matrix constructions using \(R'_i=R_i+t\sum_jR_j\).

| Common displacement | Vector centered separation | Skew centered separation | Clean accuracy |
|---:|---:|---:|---:|
| 0 | 1.414213562373095 | 1.414213562373095 | 1.00 |
| 1 | 1.414213562373095 | 1.414213562373095 | 1.00 |
| 10 | 1.414213562373095 | 1.414213562373093 | 1.00 |

The maximum observed skew-matrix discrepancy is approximately `2.2e-15`.

| Invalid input | Prototype failures | Abstentions | Complete coverage | Centered separation | Cosine margin |
|---|---:|---:|---|---:|---:|
| `[0,v,v,v]` both replicates | 1 | 1 | False | 0 | 0 |
| All prototypes invalid | 4 | 0 | False | 0 | 0 |
| All evaluations invalid | 0 | 4 | False | 0 | 0 |
| Both replicates invalid | 4 | 4 | False | 0 | 0 |
| One missing skew prototype | 1 | 0 | False | 0 | 0 |

The scorer correctly implements the requested invalid-observation policy. The surviving weakness concerns verification of these observations after serialization.

### Conditional covariance

I independently reconstructed both dry worlds and all four histories per world.

| Resolution | Transform | Trajectories | Maximum error |
|---|---|---:|---:|
| `0.1` | Reflection | 8 | `6.217249e-15` |
| `0.1` | Proper rotation | 8 | `7.993606e-15` |
| `0.05` | Reflection | 8 | `3.552714e-14` |
| `0.05` | Proper rotation | 8 | `1.421085e-14` |

All 32 trajectory-transform comparisons satisfy `1e-11`. The independent maxima match J:12–23.

### Independent transformed-input birth solves

All four solvers reported convergence.

| Seed | det | Streaming residual | Gram error | Raw coordinate error | Aligned error | Bivector error |
|---|---:|---:|---:|---:|---:|---:|
| 2000 | −1 | `9.2235e-7` | `0.00037257` | `0.00018715` | `0.00018715` | `0.00023260` |
| 2000 | +1 | `9.6879e-7` | `0.00053698` | `0.00026977` | `0.00026975` | `0.00023245` |
| 2001 | −1 | `9.1874e-7` | `0.00086103` | `0.03922946` | `0.00043280` | `0.00710525` |
| 2001 | +1 | `9.4940e-7` | `0.00080485` | `0.03535170` | `0.00040472` | `0.00967363` |

Independent Procrustes computation used the reverse alignment direction and produced matching norms within roundoff. J:117–135 correctly separates these measurements from conditional covariance.

### Genuine history-preserving frozen probe

I instrumented every driven and no-input sibling update for the new frozen-probe arm across both dry worlds, both orders, both replicates and both resolutions.

| Check | Independent result |
|---|---:|
| Individual sibling/driven steps inspected | 3,840 |
| Byte-level K changes | 0 |
| Byte-level A changes | 0 |
| Effective A conductance changes | 0 |
| Minimum effective A Frobenius norm | `0.6485158957483905` |

The intervention preserves nonzero learned chiral conductance throughout the probe.

The norm-matched and averaged-graph replay names accurately describe E:1165–1181,1285–1306.

### Coverage, numerical guards and source purity

| Check | Result |
|---|---|
| F1 exact named arm sets | 23/23 at both resolutions |
| F2 exact named arm sets | 16/16 |
| F3 order exact named arm sets | 15/15 |
| F3 donor exact named arm sets | 14/14 |
| Independently recomputed dry order stream counts | 12/12 match |
| Independently recomputed dry donor stream counts | 20/20 match |
| Minimum cross-domain embedding singular-value difference | `0.6172` |
| Holm family sizes | `11 / 11 / 7` |
| `1e200` anchor Z | Rejected |
| `1e200` tangent V | Rejected |
| `1e200` decoder residual | Rejected |
| `1e200` oracle residual | Rejected |
| `1e200` oracle `u_true` | Rejected |
| `1e200` Burg cue q | Rejected |
| Existing protected `zero_nn/` edits | **0** |
| Workstation-path leaks in audited files | **0** |
| Sensor banned selectors | **0** |
| Sensor and driver banned imports | **0** |
| Sensor and driver bare assertions | **0** |
| Ordinary Python tests | **10 passed, 1 deselected** |
| Optimized Python tests | **10 passed, 1 deselected** |

The driver contains 17 sorting/selection calls. The registered AST selector prohibition applies to the physical sensor under P:5 and T:84–96.

Both Python modes emitted the expected numerical overflow warnings from deliberate extreme-input regressions. Optimized Python additionally emitted pytest's optimization warning.

---

## 4. Audit custody and independent replay

All four source hashes match the v4 receipt. The receipt sidecar, independently reconstructed ordered seed manifest and pre-run bundle digest match.

| Artifact | SHA-256 |
|---|---|
| S | `d4bf51a1dc2db52266c8af431d62547562b0f34373be73c21b570b671e934fbb` |
| T | `fcefdac1dd3b4e6c50d3a5f3f4e4746cb8289ee5119279dda420fcd4cff313ae` |
| P | `1688364cf8910b75b2122417cb6d81d65082052f7187bcbf390c879b8b714b67` |
| E | `2e5a2324f63e6bf8ef95d5069db6af8d2841118f7a30c8669fbc11d39819bd52` |
| J | `c8f6b66f1149b546088ae93d98c379714be312a23885b7660fc2d3d474a504df` |
| Ordered seed manifest | `2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50` |
| Pre-run bundle | `8365c1562a2ea2ffdb8589205f22cc597120444070720d68f219fa173350dc4d` |
| Lexical embedding | `8e7a00786b5a3e21967034c7dfb7608e65f3bf42bac67565d190da8d3328a032` |

Independent replay used Python `3.11.2` and NumPy `2.3.5`.

I directly invoked each family function on its dry schedule and compared sorted JSON bytes after excluding only the family-level elapsed-time field.

| Family | Replay digest | Match |
|---|---|---|
| F1 | `2dadea2c599cf3c057844e200625c06c9db744108fd48533a7b9314778b72f87` | Bit-exact |
| F2 | `ca9b11631401c06154351d2df0e2978c01f6946e7359e0b3df1b4d679573b6b8` | Bit-exact |
| F3 | `d10883dc49ca8a7090e13995349e936d5d7f6a1d368840737aa0590912b0a0f9` | Bit-exact |

### Read-only execution disclosure

The isolated CLI test at T:608–616 was excluded in both pytest modes. Its rejection branch was inspected at E:2772–2773.

Synthetic verdict evaluation used `is_confirmatory=True` exclusively on fabricated test records. Confirmatory scenario definitions were inspected for uniqueness and schedule integrity. No confirmatory seed was evaluated experimentally.

Python bytecode generation, pytest caching, automatic third-party pytest plugin loading and optional Git index writes were disabled. No source, test, receipt or review file was created, edited or deleted.

---

## 5. Residual limitations and honest disclosures to preserve

1. **Evidence remains PRELIMINARY / EXPLORATORY.** The referenced Lean identities hold under their mathematical premises. Runtime correspondence remains an empirical obligation.

2. **Independent birth sensitivity remains material.** Conditional covariance reaches approximately `1e-14`, while independent transformed-input solves produce full-pipeline discrepancies up to `0.009674`.

3. **Frozen controls retain substantial information.** The norm-matched frozen arm separates both dry worlds at both resolutions. The genuine history-frozen probe opens 4/4 cue gates and 3/4 matrix gates at both resolutions. Its blind separation changes from 2/2 coarse to 1/2 fine. J:3967–3976,4077–4090,4448–4457,4558–4570.

4. **The averaged-graph replay opens 4/4 cue gates and the re-equilibrated frozen graph opens 2/4** at both resolutions. Preserve these negative controls alongside favorable living results.

5. **Static information remains strong.** Dry F3 donor accuracy is `0.875` for living frontier, matched-flat and full-Z. The matched-flat cosine margin `0.417304` exceeds living frontier `0.372078`. Full-Z reaches `0.106927`. J:5768–5815.

6. **Noise fragility remains severe.** At `σ=1e-8`, onset validity and CV fall to `0.375`, with zero blind separation. At `1e-5` and `1e-3`, all three reach zero. J:141–185.

7. **Finite-step effects remain measurable.** Median K drift is `3.895%`, A drift `6.594%`, and bivector-difference amplitude drift `3.824%`. The directional cosine is `0.998220`. J:3797–3804.

8. **The legal-domain OOV control is engineered.** Sixteen distinct legal words map to one reserved orthogonal vector. Zero triggers support silence on that constructed axis.

9. **The prose corpus remains internally authored.** Reused component passages, bridges and probe vocabulary limit extrapolation to independent natural-language generalization.

10. **The source lock remains prospective.** The four core files are untracked at the audited HEAD, as J:8067–8074 accurately records. The receipt establishes local dry-run reproducibility.

---

## Final disposition

**BLOCK — 1 P0, 2 P1, 2 P2 findings.**

The immediate priority is to enforce internally consistent trial observations, reconstruct registered maxima, validate complete prose scenario identities and correct the shared-order permutation.

Preserve the v4 dry evidence and earlier referee reports. Require fresh independent pre-run review after remediation.

**Read-only custody maintained. No confirmatory benchmark executed.**
