# R3 Independent Adversarial Pre-Run Audit

**Verdict — BLOCK**

**Evidence tier — PRELIMINARY / EXPLORATORY**  
**Base commit — `f0a7a513443da6d21be7ee4052478baed5e5a8fa`**  
**Disposition — Do not execute the confirmatory benchmark.**

## Story emerging from the audit

The v3 remediation materially improves the experiment. The original five-violation exploit now fails, Git provenance rejects both tested bypasses, the spherical transport implementation preserves curvature information, and all three dry families replay bit-for-bit.

The remaining problems affect scientific inference. I reproduced **an eight-of-eight passing verdict with contradictory underlying observations**, including a frozen control opening a prohibited gate. I also demonstrated that the newly registered donor-separation endpoint changes under a common replicate displacement despite unchanged donor classification accuracy.

The physical sensor exhibits excellent conditional frame covariance. Independent birth solves remain materially frame-sensitive, and the receipt's interpretation understates the observed Gram discrepancy. These distinctions need to survive into the eventual scientific report.

**R3 disposition — 1 P0, 7 P1, 4 P2 findings.**

## File reference key

All citations use paths relative to the audited worktree.

| Key | Path |
|---|---|
| S | `zero_nn/living_perturbation_sensor.py` |
| E | `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` |
| T | `tests/test_living_perturbation_sensor.py` |
| P | `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` |
| J | `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T014420Z_1da10c203b1a.json` |
| R2 | `experiments/living_zeronn_perturbation/reviews/preround_r2_astra_verbatim.md` |
| M | `../coherence-core/lean/Motion.lean` |
| G | `../coherence-core/lean/MotionGate.lean` |

---

## 1. R2 closure matrix

`CLOSED` indicates that the original substantive defect has been resolved. `PARTIAL` indicates that a consequential omission or inaccurate claim survives remediation.

### R2 P0 blockers

| ID | Status | Direct verification |
|---|---|---|
| R2-P0-1 | **PARTIAL** | E:2194–2254, 2256–2390. Original five violations rejected. Row consistency, denominators, statistical integrity and universal preconditions remain incomplete. T:421–555. P:97–108. J:3411–3441, 3869–3900. |
| R2-P0-2 | **CLOSED** | E:275–308, 322–365, 2425–2431, 2472–2480. Explicit untracked-file enumeration, HEAD-blob verification, ordered block hashing and post-execution guards implemented. Both adversarial probes rejected. P:113–115. J:6710–6746. |
| R2-P0-3 | **PARTIAL** | S:876–886, 1001–1028. E:1039–1089, 1234–1242. Conditional covariance succeeds. Independent reflection sensitivity is recorded, but the hardcoded Gram interpretation is quantitatively false and independent proper-rotation sensitivity is absent. T:297–314. P:30–32, 63, 104. J:12–13, 97–103. |
| R2-P0-4 | **PARTIAL** | E:1551–1673, 1706–1736, 1830–1837. Current corpus splits are disjoint. Sixteen ordered donor pairs collapse to thirteen distinct unordered passage pairs. Order uniqueness is never enforced. T:414–418. P:78–84, 108. J:6592–6635. |

### R2 P1 major findings

| ID | Status | Direct verification |
|---|---|---|
| R2-P1-1 | **PARTIAL** | E:519–560, 1031–1037. Original two-flip counterexample detected. Training-contrast reversal can still fabricate two held-out flips. P:62, 101. J:678–681, 2116–2119, 3171. |
| R2-P1-2 | **CLOSED** | S:876–886, 1001–1028, 1044–1059, 1290–1298, 1335–1345. E:373–402, 767, 1279, 1864. Transport, reciprocal recomputation and main-world convergence enforcement verified independently. T:297–314. P:39. J:10, 4090, 4987. |
| R2-P1-3 | **PARTIAL** | E:943–1015, 1017–1119, 2487–2514. All 22 F1 arms run at both resolutions. Frame and noise audits cover all four trajectories at coarse resolution only. H1d still specifies both resolutions. P:52, 62–64, 104, 116. J:3165–3171, 6669–6708. |
| R2-P1-4 | **CLOSED** | S:636–646, 797–873, 1912–1951. E:598–603, 859–862. Independently verified displaced-cue coefficient error and oracle bound. T:204–218. P:27–29. J:3424–3427, 3882–3885. |
| R2-P1-5 | **CLOSED** | S:44–49, 1690–1721. P:24–26. Correct exploratory designation and separate cue and matrix gates. T:319–335. J:3414–3423, 3872–3881. G:8–23. |
| R2-P1-6 | **PARTIAL** | E:652–674, 693–703, 1443, 2160. Original constant-representation exploit now yields zero. General displacement invariance fails. T:353–360. P:73, 107–108. J:4841–4865, 5025–5047. |
| R2-P1-7 | **PARTIAL** | E:655–728, 1413–1428, 2135–2149. Invalid prototypes cannot win, but their absence is excluded from abstention totals and invalid representations contribute to separation. T:362–382. P:71, 105–108. J:4260–4268. |
| R2-P1-8 | **PARTIAL** | S:1547–1569. E:835–852, 958–979. Pure meta removal and explicit-Euler framing repaired. The post-history frozen control replays history from birth with averaged K. Supercriticality remains unverified. T:253–258. P:18–22, 58. J:3746–3813. |
| R2-P1-9 | **CLOSED** | E:405–459, 822–833, 943–955, 1319–1327, 1378–1390, 1903–1909, 1967–1978, 2028–2035, 2064–2075. Canonical precision and all five transplant modes implemented across families. T:393–412. P:56, 74, 85. J:104–107, 4114–4115, 5147–5150. |
| R2-P1-10 | **CLOSED** | E:607–628, 657–658, 709–713. Unequal norms yield RMS `sqrt(7)`. T:384–390. P:72. J:4266, 4282. |
| R2-P1-11 | **CLOSED** | E:1192, 2135–2160, 2362–2389. P:15, 57, 105–108. Metric-specific superiority and complete valid/CV order recovery now required. Dry static full-Z and living accuracy remain visible. J:5037–5047, 5061–5071, 5192–5210. |

### R2 P2 minor findings

| ID | Status | Direct verification |
|---|---|---|
| R2-P2-1 | **CLOSED** | S:1816–1819, 1977–2016. E:509–510. T:280–283. P:23, 54, 103, 107. Explicit `1e-13` numerical tolerance enforced. |
| R2-P2-2 | **PARTIAL** | S:248–287. T:113–125. P:18. Both requested handoff values pass. Independent high-precision counterexample at `K=129.631` exceeds the advertised global bound. |
| R2-P2-3 | **CLOSED** | E:20–25, 1697–1704, 1754–1768, 1811–1812. T:414–417. P:79. J:6622–6623. Diffusion description and embedding digest match. |
| R2-P2-4 | **PARTIAL** | E:1703–1704, 1775–1798. Numerical and participation ranks are separately recorded. Effective-rank diversity is claimed fail-closed without an implemented diversity check. P:82. J:6594–6619, 6625. |
| R2-P2-5 | **PARTIAL** | E:1843–1852, 1868–1873, 1995–2000, 2006–2011, 2096–2101. Counts retained in aggregate, losing individual passage and replicate accounting. P:84. J:5629–5634, 6225–6230. |
| R2-P2-6 | **PARTIAL** | S:165–174, 310–322, 532–545, 823–832. T:141–149. Anchor overflow and zero-floor residuals fixed. Overflowing tangent and residual norms remain admissible. |
| R2-P2-7 | **CLOSED** | E:2516–2519. P:6. J:6748. Receipt correctly identifies schema v3. |

**Closure tally — 10 CLOSED, 12 PARTIAL, 0 OPEN.**

---

## 2. New and surviving findings

### P0 — Blocker

#### R3-P0-1 — Contradictory observations still receive eight-of-eight passing verdicts

**E:2194–2254, 2256–2390. T:421–555. P:97–108.**

I executed the synthetic fixture from T:427–530 directly in memory.

The original R2 exploit is repaired.

| Synthetic case | Passed hypotheses | Result |
|---|---:|---|
| Original favorable fixture | 8/8 | PASS |
| Original five R2 violations simultaneously | 6/8 | Correctly rejected |
| One prohibited fine frozen cue opening in underlying row | 8/8 | **Incorrectly accepted** |
| Fine frozen openings, onset errors and unseen triggers in rows with clean summaries | 8/8 | **Incorrectly accepted** |
| Actual first block 8/12, eight decision changes, favorable aggregate fields | 8/8 | **Incorrectly accepted** |
| F2 fixed-noise accuracy zero in every row | 8/8 | **Incorrectly accepted** |
| F3 order rows explicitly marked dry | 8/8 | **Incorrectly accepted** |
| Living matrix count 49/48 and frozen denominator zero | 8/8 | **Incorrectly accepted** |
| One-observation Wilcoxon statistics with favorable supplied adjusted p-values | 8/8 | **Incorrectly accepted** |

The smallest reproduction requires changing one existing Boolean in the passing fixture.

```python
a["per_world_dt005"][0]["arms"]["frozen_supercrit_K"][
    "cue_response_gate_ab"
] = True

v = evaluate_preregistered_verdicts(
    a, b, c, is_confirmatory=True
)
```

Observed result:

```text
all_passed = True
passed_count = 8
total_hypotheses = 8
```

The principal weaknesses are:

- E:2237–2245 checks frozen gates against coarse rows exclusively.
- E:2246–2254 checks only selected accuracy and separation aggregates.
- E:2261–2265 trusts precomputed block counts and decision-flip totals.
- E:2303–2319 trusts numerical summaries without reconstructing them from observations.
- E:259–267 accepts inconsistent statistical records, including negative adjusted probabilities.
- E:2321–2359 applies birth and Holm-size requirements selectively rather than universally as specified in P:97.
- E:2362–2389 trusts the F3 top-level split without validating individual scenario identity, narrative uniqueness or underlying split metadata.

A separate aggregation issue exists at E:592, 1147–1150, 2121–2122. The reported raw cosine is a median of per-world medians. A pooled median gives a different estimand.

For example, take thirteen worlds with four cosine values `[0.999982, 0.999982, 1, 1]` and eleven worlds containing four `0.999982` values.

| Aggregation | Result | Registered threshold |
|---|---:|---|
| Current median of medians | 0.999991 | Pass |
| Pooled 96-probe median | 0.999982 | Fail |

**Minimal fix**

1. Reconstruct every verdict-bearing aggregate from complete ordered rows through shared aggregation functions.
2. Validate exact seed and scenario schedules, expected arm sets, per-trial cardinalities, valid numerical ranges and denominators.
3. Recompute contrasts, signed ranks and Holm adjustment from the same rows.
4. Apply universal integrity conditions before evaluating individual hypotheses.
5. Explicitly register the raw-cosine aggregation population and retain sufficient observations.
6. Replace the permissive synthetic fixture with a complete, internally consistent one and independently mutate every registered conjunct.

The supplied dry receipt replayed correctly. This finding concerns the integrity of the acceptance mechanism.

---

### P1 — Major findings

#### R3-P1-1 — Registered donor separation remains sensitive to common replicate displacement

**E:652–674, 693–703, 1443, 2160. T:353–360. P:73, 107–108.**

The exact R2 test now returns:

```text
clean_acc             0.0
between_sep_norm      2.8284271247461903
within_sep_norm       2.8284271247461903
net_donor_separation  0.0
```

However, subtracting mean Euclidean distances does not generally eliminate replicate displacement.

I constructed four orthonormal skew-matrix prototypes \(R_i\), with held-out matrices

\[
R'_i=R_i+t\sum_jR_j.
\]

The additive displacement is identical for every donor. All donor differences are unchanged.

| Common displacement \(t\) | Clean accuracy | Net separation |
|---:|---:|---:|
| 0 | 1.00 | 1.414214 |
| 1 | 1.00 | 0.449490 |
| 10 | 1.00 | 0.049938 |

The equivalent vector construction produced the same values.

An arm differing exclusively through this common displacement receives an artificial positive separation contrast of approximately `0.964724`. Repeating that contrast yields:

- F2, 24 worlds and 11 Holm tests — adjusted `p = 1.3113021850585938e-6`.
- F3, 16 worlds and seven Holm tests — adjusted `p = 0.000213623046875`.

Both satisfy the registered directional significance threshold.

**Minimal fix:** Center the donor representations separately within each replicate before measuring separation, or use a balanced between-minus-within **squared** distance contrast. Register the resulting units and add the common-translation regression with distinct donor representations.

#### R3-P1-2 — Invalid donor prototypes and observations can still contribute favorable inferential evidence

**E:655–728, 1413–1428, 2135–2149, 2332–2359, 2362–2389. P:71, 105–108.**

The R2 zero-prototype exploit now correctly reduces classification accuracy to `0.75`. The missing prototype no longer wins against negative similarities.

The remaining accounting is incomplete.

| Synthetic input | Valid prototypes | Abstentions | Net separation |
|---|---:|---:|---:|
| Original missing skew prototype | 3 | 0 | 1.607206 |
| All prototypes flagged invalid, valid distinct evaluations | 0 | 0 | 1.414214 |
| All prototypes and evaluations flagged invalid, distinct arrays | 0 | 4 | 1.414214 |

A physically relevant zero-output example uses identical replicates containing `[0, v, v, v]`, with `v=[1,1]`. The scorer returns zero clean accuracy and positive net separation `0.70710678`.

The validity check occurs after distance accumulation at E:672–675. Cosine-margin averaging also drops invalid similarities, changing comparison populations. The `total_abstentions` field counts invalid evaluations exclusively.

**Minimal fix:** Require complete prototype and evaluation coverage for inferential living comparisons. Report prototype failures separately, define the treatment of invalid contrast observations prospectively, and prevent missing representations from generating positive discrimination evidence.

#### R3-P1-3 — H1d frame coverage disagrees with the registration

**E:1039–1065, 2321–2330, 2495–2498. P:63, 104. J:6671–6688.**

The implementation covers both determinant signs, both orders and both replicates at `dt=0.1`.

H1d specifies covariance under its both-resolution conjunction. The driver exclusively references `aux01`, six history steps per item, and eighty probe steps.

I independently exercised both resolutions on both dry worlds, including all four trajectories and both determinant signs.

| Resolution | Independently observed maximum conditional error |
|---|---:|
| 0.1 | `1.155e-14` |
| 0.05 | `2.220e-14` |

Both comfortably satisfy `1e-11`. The scientific expectation appears sound on the dry worlds. The confirmatory implementation still lacks the registered fine-resolution check.

**Minimal fix:** Iterate the covariance audit over both resolution configurations and retain separate maximum errors and expected observation counts. Alternatively, explicitly narrow H1d before locking the registration.

#### R3-P1-4 — Independent birth-solve interpretation understates observed non-gauge discrepancies

**E:1067–1089, 1236–1242. T:306–311. P:30–32. J:97–103.**

The receipt hardcodes a statement that iterative L-BFGS preserves the Gram matrix to approximately `1e-5`.

The accompanying measurements contradict it.

I independently repeated birth solves for transformed initial coordinates and compared both raw and optimally orthogonally aligned coordinates.

| Dry seed | det | Gram error | Coordinate error | After Procrustes alignment | Full-pipeline bivector error |
|---|---:|---:|---:|---:|---:|
| 2000 | −1 | 0.00037257 | 0.00018715 | 0.00018715 | 0.00023260 |
| 2000 | +1 | 0.00053698 | 0.00026977 | 0.00026975 | 0.00023245 |
| 2001 | −1 | 0.00086103 | 0.03922946 | 0.00043280 | 0.00710525 |
| 2001 | +1 | 0.00080485 | 0.03535170 | 0.00040472 | 0.00967363 |

All four transformed solves reported convergence. Their post-construction residuals were below `1e-6`.

The maximum recorded reflection Gram error exceeds `1e-5` by approximately **86 times**. The optimally aligned discrepancies establish a residual component beyond global gauge rotation.

The independent proper-rotation audit also reveals a larger full-pipeline discrepancy than the reflection audit currently records.

**Minimal fix:** Remove the hardcoded quantitative interpretation. Report independent reflection and rotation solves, actual streaming residuals, raw coordinate discrepancy, Procrustes-aligned discrepancy, Gram error and full-pipeline response error. Preserve the conditional scope of the primary covariance claim.

#### R3-P1-5 — The confirmatory narrative uniqueness guarantee is weaker than advertised

**E:1630–1673, 1727–1736. T:414–418. P:78–84, 108.**

Independent token-level verification established:

| Property | Result |
|---|---:|
| Unique training sentences | 68 |
| Unique dry sentences | 10 |
| Unique confirmatory sentences | 28 |
| Train/dry overlap | 0 |
| Train/confirmatory overlap | 0 |
| Dry/confirmatory overlap | 0 |
| Reserved legal words appearing in any split | 0/16 |
| Distinct confirmatory order passage pairs | 16 |
| Distinct ordered donor passage pairs | 16 |
| Distinct unordered donor passage pairs | **13** |
| Donor replicate-domain equality violations | 0/64 |

The three reversed donor pairs are:

| One-indexed scenarios | Source lines |
|---|---|
| 7 and 10 | E:1663, 1666 |
| 8 and 11 | E:1664, 1667 |
| 9 and 12 | E:1665, 1668 |

These remain distinct ordered train/evaluation assignments, and their bridge/probe contexts differ. They nevertheless reuse the same component donor narratives with their roles reversed.

The order validator has a separate defect. Replacing all sixteen order scenarios in memory with sixteen copies of the first scenario still permits `build_train_only_prose_manifold()` to succeed. E:1728 checks only list length.

Lastly, the current three-way split establishes disjointness among the v3 corpus definitions. The historical R2 receipt contains a test-corpus digest without the complete prior passage text, so historical dry-material exclusion cannot be independently certified from these artifacts alone.

**Minimal fix:** Replace the three reversed core donor pairs or explicitly register sixteen ordered assignments over thirteen distinct core pairs. Enforce uniqueness of actual retained-token narratives for both plans. Preserve a manifest of historically inspected passages and verify exclusion against it.

#### R3-P1-6 — The purported post-history freeze is a different intervention

**E:835–852, 958–979. S:1547–1588. P:15, 58.**

The meta-alignment fix is correct. Independent one-step recomputation matched the implemented K updates within `3.47e-18`. At zero K the ablation difference was exactly zero, and at nonzero K the difference was `2.2203e-5`.

The post-history control computes:

```python
K_post_frozen = 0.5 * (m_ab1.K + m_ba1.K)
```

It then initializes a new sensor at `Z0` and replays each history with that same fixed graph.

This establishes a frozen replay using a graph derived from living histories. It does not establish what happens when the actual history-conditioned state stops adapting at probe onset.

Additionally, the code defines `K_super` through Frobenius norm matching without a numerical supercriticality criterion. The present nomenclature exceeds the demonstrated property.

**Minimal fix:** Retain the averaged-K replay under an accurate name. Add a genuine history-preserving frozen-probe arm by cloning each evolved state and disabling the relevant plasticity during the probe. Define and verify supercriticality independently, or consistently name the existing arm norm-matched fixed K.

Preserve the existing dry negative. The averaged-K replay opens four of four cue-response gates at both resolutions, while the equilibrated frozen arm opens two of four. J:3288–3333, 3746–3791.

#### R3-P1-7 — The registered F3 control suite is incomplete

**E:1967–1987, 2077–2089. P:85. J:4989–5000, 5152–5311.**

The preregistration specifies `dyn_sym_clr_only` across prose order and prose donor tests.

The donor implementation includes that arm at E:2081. The order control list at E:1980–1984 omits it.

The receipt records thirteen arms in each task, which obscures the difference in actual arm identities. The order task contains `static_pull_q` where the donor task has `dyn_sym_clr_only`.

The comment at E:1880 also claims both independent and shared-order permutation controls in F3. The implementation only constructs independent permutations.

**Minimal fix:** Add the registered symmetric-only prose-order control or narrow the protocol prospectively. Validate named arm sets in the coverage manifest. Correct the shared-permutation comment or implement the control.

---

### P2 — Minor findings

#### R3-P2-1 — Held-out flip counts can be inflated by an independent training-contrast condition

**E:1023–1037. P:62, 101.**

The R2 example correctly produces decision vectors `[1,1]` and `[-1,-1]`, detecting both changes.

However, both flip increments also include:

```python
or (res_t_cosines[-2] <= 0.0)
```

Identical held-out decisions with a reversed training contrast therefore count as two flips.

**Minimal fix:** Compute held-out flips solely from decision-vector differences. Record training-direction reversals separately and register their acceptance rule if desired.

#### R3-P2-2 — Bessel accuracy and overflow claims remain too strong

**S:248–287. T:113–125. P:18.**

Independent 75-digit power-series evaluation and an 80-digit continued-fraction cross-check produced:

| K | Absolute error |
|---:|---:|
| 100.000001 | `1.9801e-16` |
| 100.01 | `2.0237e-16` |
| 129.631 | **`5.3767e-16`** |
| 150.0 | `1.4114e-16` |
| 150.000001 | `2.4329e-17` |

Both requested boundary cases pass. The advertised global `5e-16` bound fails inside the continued-fraction branch.

A separate reproduction using `K=1e-310` with floating-point overflow configured to raise produces an overflow in the continued-fraction division at S:265.

Neither issue is expected to materially affect the registered `k_cap=5` experiments.

**Minimal fix:** State an empirically supported bound over the tested range, use a stable small-argument treatment, and align the test threshold with the documented bound.

#### R3-P2-3 — Extreme finite tangent and residual norms remain unsafe

**S:146–162, 194–197, 310–322, 532–545, 823–832, 1435–1439. T:141–149.**

The anchor-row and explicit-zero-floor regressions pass.

Additional independent reproductions using `Z = eye(3)` and residual or velocity arrays filled with `1e200` produced:

- Decoder reports three active sites with `max_residual_norm=inf`.
- Oracle evaluates six pairs and reports `all_pairs_satisfy_lean_bound=True` after overflowing direction normalization.
- Exponential map reports three capped sites yet returns the original identity coordinates.
- A cold sensor queried directly with a finite vector filled with `1e200` reports Burg familiarity `1.0`, caused by normalization to zero.

**Minimal fix:** Validate finite norms at every normalization boundary, including tangents, residuals and one-dimensional cues. Use scaled normalization where extreme finite inputs are intended to be supported.

#### R3-P2-4 — Receipt and documentation overstate diagnostic granularity

**E:1703–1704, 1775–1798, 1995–2000, 2096–2101, 2487–2514. P:82–85. J:5629–5634, 6225–6230, 6594–6625.**

Three remaining documentation discrepancies:

1. Effective participation rank is calculated, but no minimum rank-diversity condition is enforced. All four numerical ranks equal eleven.
2. OOV and retained counts are aggregated across passages and replicates. Individual stream counts cannot be recovered from the receipt.
3. The coverage manifest reports arm counts without named arm identities, making equal-sized but different control suites difficult to detect.

The spectral difference check operates on the singular values of the domain embedding matrix. The registration calls these Gram singular-value spectra, whose nonzero values are the squares of those singular values.

**Minimal fix:** Identify the actual spectral object and enforced condition, preserve per-stream token counts, and serialize named arm coverage.

---

## 3. Independently verified strengths

### Solver, geometry and scoring

| Check | Independent result |
|---|---|
| Spherical transport norm discrepancy | `0.0` |
| Transported inner-product discrepancy | `5.3291e-15` |
| Maximum transported radial component | `1.6653e-16` |
| Transported curvature reciprocals checked, dry seed 2001 | 2,756 |
| Maximum reciprocal mismatch | `0.0` |
| Injected solver nonconvergence | Rejected in F1, F2 and F3 |
| Injected false convergence with large actual residual | Rejected in F1, F2 and F3 |
| Main birth residual maximum, F1 | `8.9082e-7` |
| Main birth residual maximum, F2 | `9.6745e-7` |
| Main birth residual maximum, F3 | `9.7499e-7` |
| F1 conditional reflection maximum, supplied receipt | `6.2172e-15` |
| F1 conditional proper-rotation maximum, supplied receipt | `7.9936e-15` |
| F1/F2/F3 maximum transplant anchor gaps | `0.0 / 0.0 / 0.0` |
| F1 maximum precision discrepancy | `2.3133e-15` |
| F2 maximum precision discrepancy | `1.4058e-15` |
| F3 maximum order precision discrepancy | `1.0778e-15` |
| F3 maximum donor precision discrepancy | `1.1111e-15` |
| Unequal-norm RMS calibration | `2.6457513110645907` |
| Relative-noise expected squared norm for `(1,1,1,5)` | `0.07` |
| F1 arm coverage | `22 / 22` |
| Holm family sizes | `11 / 11 / 7` |

### Known-input Motion coefficient bound

The coherent displacement example from T:209–218 was independently reproduced.

| Diagnostic | Result |
|---|---:|
| Fitted plane residual | `3.6906e-16` |
| Independently computed true maximum coefficient error | `0.09039259576730752` |
| Sensor-reported actual coefficient error | `0.09039259576730774` |
| Sensor-reported reference upper bound | `0.09039259576730768` |
| Ordered pairs checked | 6 |
| Numerical bound verification | PASS within tolerance |

The distinction between geometric consistency and reference-coefficient error is now meaningful. S:866 allows `1e-12` numerical slack, which should remain explicit whenever discussing runtime correspondence to M:151–175.

### Git, source purity and execution

| Check | Result |
|---|---|
| Protected existing `zero_nn/` modifications against base | **0** |
| Actual workstation-path leaks in audited files | **0** |
| Sensor banned AST selectors | **0** |
| Sensor and driver banned imports | **0** |
| Sensor and driver bare assertions | **0** |
| Git with `status.showUntrackedFiles=no` | Dirty detected |
| Synthetic clean porcelain with missing HEAD blobs | Rejected |
| Known tracked matching HEAD blob | Accepted |
| Known tracked blob with simulated one-byte discrepancy | Rejected |
| Ordinary Python tests | **10 passed, 1 deselected** |
| Optimized Python tests | **10 passed, 1 deselected** |
| Dry F1 replay | **Bit-exact** |
| Dry F2 replay | **Bit-exact** |
| Dry F3 replay | **Bit-exact** |

The driver contains seven sorting/selection AST occurrences in statistical, provenance and embedding code. The registered selector prohibition applies to the physical sensor module under P:5 and T:69–110.

Both test modes emitted the expected NumPy overflow warnings from the deliberate extreme-anchor regression. Optimized Python additionally emitted pytest's optimization warning.

The Git mismatch tests used process-local mocks for the clean-porcelain and altered-byte conditions. Actual Git blob retrieval and the actual untracked-file configuration bypass were exercised without changing persistent configuration.

---

## 4. Audit custody and replay

The four current source bytes match the embedded receipt hashes. The receipt sidecar, independently reconstructed ordered seed manifest and bundle digest all match.

| Artifact | SHA-256 |
|---|---|
| S | `2f2fc735884a6b4b0a795f28f2c4921b775a8e396e1f26fe4ded5504eaf245de` |
| T | `8adf48050c3aa593356f9f4ea4963add2b55e81cdbd4b2d35e0afb1620d84dbd` |
| P | `87b7fb6697c0f13389bfcecbec699fb2d5e0197f84eaeeb6fac342fd66887012` |
| E | `4741064ddde3dfcc9e97b5ae041730ba18448417c9f2c7a348010cc384693a7d` |
| J | `116c2012002a79868c43b36527f8525ecf751901b824ad9985978e31ff2ab019` |
| Ordered seed manifest | `2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50` |
| Pre-run bundle | `1da10c203b1a8e298fad1d959e5f410c54651c5aebde20ade76a75ed99eea5db` |
| Lexical diffusion embedding | `8e7a00786b5a3e21967034c7dfb7608e65f3bf42bac67565d190da8d3328a032` |

Independent replay used Python `3.11.2` and NumPy `2.3.5`.

I invoked the three family functions directly with their dry schedules, excluding only the top-level family elapsed-time field from the serialized comparison.

| Family | Replay digest | Match |
|---|---|---|
| F1 | `7b05ecf299b54ec6f45100e77837dc17ca1f5d9a17233ca8135d207cc406cbdc` | Yes |
| F2 | `779094c8e98a7462fbcee46e84419674f4844a0c21aac98bc91b20cc52b960a8` | Yes |
| F3 | `f0ad8019163f6ec7fd039f3149066427c0cd5f6c537da54b721ec7f003e45a26` | Yes |

### Read-only execution disclosure

The isolated CLI test at T:586–594 was excluded from both pytest invocations. Its rejection branch was inspected at E:2425–2426.

The synthetic verdict function was exercised with `is_confirmatory=True`, as required to test its acceptance logic. No confirmatory CLI invocation occurred. No confirmatory seed was evaluated experimentally.

Python bytecode, pytest caching, automatic third-party pytest plugin loading and optional Git index writes were disabled. No source, receipt, test or review file was created, edited or deleted.

---

## 5. Residual limitations and honest disclosures to preserve

1. **Evidence remains PRELIMINARY / EXPLORATORY.** The referenced Lean results establish mathematical identities under their premises. Runtime correspondence requires independent numerical validation.

2. **Conditional covariance is excellent.** Independent birth equilibrium selection remains sensitive enough to alter full-pipeline responses by approximately `1e-2` in the inspected worlds.

3. **Static information remains substantial.** Dry prose donor living and full-Z classification both achieve `0.875`. Their cosine margins are `0.372078` and `0.106927`, respectively. The flat matched readout achieves a larger cosine margin of `0.417304`. Preserve all three results. J:5025–5071.

4. **The orthogonal legal-domain control is engineered.** Sixteen unique legal labels map to the same reserved vector. Zero false triggers establish silence on that constructed axis.

5. **Noise fragility is severe.** At `σ=1e-8`, onset validity and CV fall to `0.375`, with zero blind separation. At `σ=1e-5` and `1e-3`, onset validity, CV and separation all reach zero. J:121–153.

6. **Finite-step effects remain measurable.** Median K drift is `3.895%`, A drift is `6.594%`, and bivector-difference amplitude drift is `3.824%` between resolutions. Directional cosine remains `0.998220`. J:3165–3171.

7. **Frozen controls retain useful information.** The norm-matched common-birth frozen arm separates both dry order worlds at both resolutions. The additional fixed-graph controls produce cue-gate openings. Preserve those outcomes alongside favorable living comparisons.

8. **The prose experiment is conditional on internally authored material.** Reused component passages, repeated probe vocabulary and paired narrative assignments limit claims about independent natural-language generalization.

9. **The embedding digest records the generated bytes.** The driver does not require a precommitted expected embedding digest. Cross-platform spectral reproducibility remains a separate question.

10. **The registration remains prospective and local.** The four source files are currently untracked, as accurately recorded by J:6714–6721. The clean-commit requirement remains necessary before any authorized confirmation.

---

## Final disposition

**BLOCK — 1 P0, 7 P1, 4 P2 findings.**

The highest-priority repairs are the verdict engine's incomplete reconstruction of evidence, displacement-sensitive donor endpoint, invalid-prototype accounting, and remaining differences between registered and executed controls.

Preserve the existing dry evidence and prior referee reports. Require a fresh independent pre-run review after remediation.

**Read-only custody maintained. No confirmatory benchmark executed.**
