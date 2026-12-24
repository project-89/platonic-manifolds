# M3D-26 (`tare3d01`) · Independent Pre-Run R1 Audit Review (Astra)

- **Reviewer:** `gpt-6.3-astra` (`reasoningEffort = xhigh`, independent read-only audit)
- **Commit audited:** `ab331707a9d146fd21b2b56df972dd378fceb4e4` (Commit 2a pre-audit)
- **Verdict:** `FIX BEFORE GPU RUN` (all 5 blocking findings + 4 P2 notes resolved in Commit 2 / `TARE3D_AMENDMENT_V1.md` prior to GPU execution)
- **Archival normalization note:** Local absolute workstation path prefixes in markdown links were normalized to repository-relative paths; all prose, numbers, and findings below are preserved verbatim.

---

The experiment asks whether correcting a model’s starting bias lets molecular geometry guide its answers, and whether carrying adaptation between environments improves performance. The molecular preparation and adaptive dynamics reproduced successfully. However, the analysis would stop during the replication check, and the current statistical rules could support a stronger conclusion than the evidence warrants. I recommend correcting these issues while the final outcomes remain unseen, preserving the existing molecules and calibration.

## Technical Audit Details & Receipts

**R1 verdict — FIX BEFORE GPU RUN**

Evidence tier: **PRELIMINARY / EXPLORATORY**, with a separately verified **PROVEN (Lean 4)** companion.

### Blocking findings

| Severity | Finding | Required correction |
|---|---|---|
| **P0** | **Deterministic analysis crash.** [GPU generation](tare3d_gpu.py#L479) names the primary arm `tared_live` and the replica `tared_chiral_live`. [Analysis](tare3d_analyze.py#L486) indexes the former using the latter, producing a `KeyError` before final adjudication. | Map the replica to `tared_live` for seed-one transcript lookup, preserving `chiral_live` for dose lookup. Add a CPU-only integration test covering both replica arms. |
| **P1** | **Exact reassignment requirement weakened.** [Analysis line 289](tare3d_analyze.py#L289) accepts 99% text correspondence and ignores token-ID differences. The [protocol](TARE3D_PROTOCOL.md#L54) requires exact deterministic correspondence. | Require every reassigned transcript and token sequence to match. Fail the affected confirmatory gate if correspondence fails. |
| **P1** | **Unjustified T5b mean inference.** [Analysis lines 667–679](tare3d_analyze.py#L667) apply independent sign flips to per-pair MSE differences. A zero mean does not establish sign symmetry. The deterministic comparator fits supply no randomized assignment establishing exchangeability. | Freeze a valid test for the stated mean estimand, with justified support bounds, or explicitly establish the stronger exchangeability premise and restrict the claim accordingly. |
| **P1** | **Confirmatory comparator drift.** The [original screen contract](TARE3D_SCREEN_PROTOCOL.md#L20) requires superiority over eight controls. The [subsequent protocol](TARE3D_PROTOCOL.md#L69) requires three CPU and two speech controls. The code implements the narrower rule. Direct single-channel speech is absent. | Reconcile the contracts prospectively. Restore the original comparison requirements or explicitly document an amendment and limit the resulting claim. |
| **P1** | **Wrong-ring puckering measurement.** The [cohort extractor](tare3d_cohort.py#L73) selects the first qualifying ring of matching size. Independent reconstruction identified eight molecules measuring another ring across four pairs. | Use the ordered stereo-addressed ring. Recompute affected metadata, preserve previous receipts and verify unchanged doses. This affects the mandatory mechanistic diagnostic, without invalidating cohort selection. |

The affected zero-based `B_test` pair indices are **4, 14, 88, 118**. For pair 4's cis molecule, the archived mean puckering amplitude is `0.196533 Å`. The addressed ring gives `0.359273 Å`. I reproduced the archived value directly from the incorrectly selected ring.

### Non-blocking findings

| Severity | Finding | Recommendation |
|---|---|---|
| P2 | [Lean theorem 12](lean/Tare3DClosure.lean#L475) assumes strict positivity at every endpoint. Its header calls the result unconditional. | Describe it as a conditional quantitative lower bound. |
| P2 | [Replication reporting](tare3d_analyze.py#L490) compares parsed verdicts without measuring exact transcript reproducibility. | Report text and token-ID agreement separately. Explicitly flag failed blind-mirror identity checks. |
| P2 | [T4 contingency reporting](tare3d_analyze.py#L590) permits overlap between same-sign and within-threshold categories. | Make categories mutually exclusive. T4 remains unavailable. |
| P2 | The dose audit omits full requested partner-difference quantiles. T2 lacks eligible prompt centers for meaningful shuffled-tare comparisons. | Complete the post-run descriptive audit and mark unavailable comparisons explicitly. |

### Independent verification

| Dimension | Result | Evidence |
|---|---|---|
| Commit custody | **PASS** | Verified `920a9f19 → 08e3945a → ab331707`, all 25 source pins and unchanged screen implementation. |
| Screen eligibility | **PASS** | Independently rescored 4,425 archived rows. Frozen calibration values matched exactly. T2 qualified 0/4 per recipient, T3 qualified 2/4, T4 and literal textual positive controls qualified 0/6. |
| Historical exclusions | **PASS** | Recovered 63/63 M3D-22 seals, independently verified all 1,200 L20 entries and reconstructed the 39,148-member flat-SMILES reference. |
| Cohort integrity | **PASS with puckering correction** | All 600 pairs globally disjoint under the checked identity rules. Maximum internal and historical ECFP4 similarities were 0.395349 and 0.397260. |
| Chemistry replay | **PASS with puckering correction** | Reconstructed all 600 pairs and 60 second-seed pairs. Confirmed A's zero nonaromatic rings, B's 36 pairs per cell, exact chiral reflection and zero blind-feature residuals. |
| Outcome blindness | **PASS** | Recomputed all 45 dose arrays byte-identically with both held-out label arrays removed. The dose lock contains no signed outcome summaries. |
| Living CLR mechanics | **PASS** | Continuous state handoff, fixed reference scale, completed horizons, positive amplitudes, bidirectional reallocation and matched regularization reproduced. |
| GPU intervention design | **PASS by inspection** | Effective-scalar coordinates, symmetric clipping, signed constant-route norm matching, common-budget routing matrix and amplitude factorial are consistent. All eight stored reassignment permutations reproduced exactly. |
| Statistical machinery | **PARTIAL** | Fixed Holm-5, inactive slots at 1, intersection-union aggregation, discordant-pair and KL calculations checked. T5b sign-flip validity remains unresolved. |
| Lean companion | **PASS with wording correction** | All 13 theorems compiled with warnings treated as errors. Axiom inspection returned only `propext`, `Classical.choice`, `Quot.sound`. |
| Existing Python tests | **PASS** | All 12 passed. They do not cover the replication-key failure. |

### Living CLR numerical certificate

| Measurement | Reproduced result |
|---|---:|
| Horizon per phase | 128 |
| Maximum budget error | 1.33 × 10⁻¹⁵ |
| Minimum amplitude | 0.018004 |
| Maximum refined state discrepancy | 0.001347 |
| Maximum refined capital discrepancy | 2.82 × 10⁻⁶ |
| Normal-channel allocation | 0.8015 → 0.5926 → 0.7248 |
| Chiral-channel allocation | 0.0896 → 0.1735 → 0.0905 |
| PRESS versus explicit calibration refits | ≤ 1.45 × 10⁻¹⁵ |

**T5a passes its numerical requirements.** Functional superiority remains untested.

### Verified SHA-256 receipts

| Artifact | SHA-256 |
|---|---|
| [Screen receipt](../../results/molecular_3d_reconstructed/tare3d01/tare_screen_receipt.json) | `bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8` |
| [Cohort bundle](../../results/molecular_3d_reconstructed/tare3d01/cohort_bundle.npz) | `ae490077bff9f25fe9284733156ad3666767b23a1e2441664602b69a46ce14cb` |
| [Dose bundle](../../results/molecular_3d_reconstructed/tare3d01/doses_bundle.npz) | `a1f9d89d97acf4aebf9e8c2c66ddb1ea6bd71b181f753c8e0b6a098afa707d10` |

The review remained read-only. No model inference, GPU execution or held-out functional adjudication occurred. Existing unrelated untracked entries were left untouched.

R2 should verify the five blocking corrections against the preserved calibration and cohort, within the established review cap.

**FIX BEFORE GPU RUN**
