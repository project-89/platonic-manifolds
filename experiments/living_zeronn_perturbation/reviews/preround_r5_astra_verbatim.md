# R5 Independent Adversarial Pre-Run Clearance Audit

**Verdict — BLOCK**  
**Disposition — 2 P0, 2 P1, 2 P2 findings**  
**Evidence tier — PRELIMINARY / EXPLORATORY**  
**Base commit — `f0a7a513443da6d21be7ee4052478baed5e5a8fa`**

## Story emerging from the audit

The v5 remediation makes substantial progress. All 13 original R4 verdict attacks are rejected, every genuine dry-run arm record passes validation, and all three experimental families replay bit-for-bit. The shared-order permutation correction and Bessel numerical remediation independently verify.

The remaining blocker is the distinction between a consistent summary and a physically possible observation. **The verdict engine still awards 8/8 hypotheses to physically impossible records.** I independently demonstrated a change from 7/8 to 8/8 by changing gate Booleans while leaving the underlying measurements incompatible with an open gate.

The favorable synthetic fixture itself remains physically impossible. Several additional contradictions survive validation, including a birth residual exactly at the prohibited threshold.

**Withhold confirmatory execution pending remediation and fresh independent review.**

## File reference key

All references are relative to the audited worktree.

| Key | Path |
|---|---|
| S | `zero_nn/living_perturbation_sensor.py` |
| E | `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` |
| T | `tests/test_living_perturbation_sensor.py` |
| P | `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` |
| J | `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T022430Z_4444dab2fde6.json` |
| R4 | `experiments/living_zeronn_perturbation/reviews/preround_r4_astra_verbatim.md` |

---

## 1. R4 closure matrix

| R4 finding | R5 status | Independent verification |
|---|---|---|
| P0-1 — Contradictory observations | **PARTIAL** | All 13 original attacks rejected. New impossible observations still earn 8/8. |
| P1-1 — Scenario identity and historical exclusions | **PARTIAL** | All six split intersections, four vocabulary exclusions, scenario tuples and strict donor indices verified. Historical source attribution remains inaccurate. |
| P1-2 — Inverse shared permutation | **CLOSED** | 59,130 independent permutation cases passed. Both actual dry scenarios verified. Archived v4 behavior reproduced. |
| P2-1 — Bessel accuracy | **CLOSED** | Independent 115-digit power series over 6,952 inputs. Maximum observed error `5.64224e-16`. |
| P2-2 — Malformed verdict structures | **PARTIAL** | All requested malformed cases reject structurally. A new valid-JSON integer overflow escapes the handler. |
| Fine-resolution covariance regression | **CLOSED** | T:285–304 exercises both transform signs at both resolutions. |
| Independent transformed-input birth regression | **CLOSED** | T:306–321 verifies convergence, residual, Gram and Procrustes errors for both signs. |

## 2. New and surviving findings

### R5-P0-1 — Physically impossible gate observations earn 8/8

**S:1710–1749. E:1240–1265, 2628–2642, 2681–2685, 3113–3148. P:24–26, 94–100, 106.**

The validator enforces Boolean gate types and nonnegative measurements. It does not enforce the physical relationships between them.

The sensor requires an open matrix gate to have valid onset, mass at least `0.15`, and power ratio exceeding `4`. An open cue-response gate requires an open cue-power gate and exposure at least `1.0`.

I extracted the favorable fixture and its reconstruction helper directly from T:480–697 into memory.

| Independent mutation | Result |
|---|---:|
| One living `mass_ab = 0.0`, matrix gate remains open | **8/8** |
| One living `ratio_ab = 2.0`, matrix gate remains open | **8/8** |
| One living `cue_exposure_ab = 0.0`, response gate remains open | **8/8** |
| All living cue-power gates false, all response gates true | **8/8** |
| All living masses, ratios and exposures zero, both response and matrix gates true | **8/8** |
| All living onset reasons `OK_TWO_SITE_ONLY`, with 100% multiview CV | **8/8** |

The single-field reproduction requires no summary regeneration.

```python
a["per_world_dt01"][0]["arms"]["living_frontier_ro"][
    "cue_exposure_ab"
] = 0.0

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

I also independently regenerated summaries after setting every living AB exposure to zero at both resolutions.

- Response gate false — **7/8**, H1a fails.
- Response gate true — **8/8**, H1a passes.

The physical measurements were identical.

Corrupting genuine dry-run records with zero mass, zero exposure and a closed cue-power gate while retaining open matrix and response gates also passed `_validate_order_arm_row` at both resolutions.

**Required remediation**

1. Preserve both AB and BA gate determinants, including cue transient mass, exposure, power terms and per-probe validity.
2. Reconstruct gate Booleans from the registered inequalities.
3. Enforce `cue_response_gate_open → cue_power_gate_open`.
4. Reconcile onset success and abstention reason counts with valid and multiview counts.
5. Apply equivalent checks to cold, unseen and OOD controls.

### R5-P0-2 — Impossible order and donor geometry survives validation

**E:674–703, 797–850, 2614–2626, 2748–2812. P:94–100, 106–113.**

The order validator checks the signs of normalized margins and SNR. Their magnitudes remain independently forgeable.

The donor validator checks several algebraic identities, but accepts impossible prototype coverage and cosine geometry.

| Independent mutation with regenerated summaries where necessary | Result |
|---|---:|
| Living scale-invariant order margins `1e6` | **8/8** |
| Living blind SNR `1e6` | **8/8** |
| Every living donor within cosine `1`, between cosine `−1`, margin `2` | **8/8** |
| Living donor RMS representation norm `0`, four valid prototypes | **8/8** |
| Frozen donor with one valid prototype, three failures and 100% accuracy | **8/8** |

These contradictions admit direct mathematical checks.

#### Order normalization

**ALGEBRAIC IDENTITY.** E:682–700 implies, for nonzero training contrast,

\[
|\mathrm{scale\_inv\_order\_margin}|
\leq \frac{2|s_{ab2}-s_{ba2}|}{\mathrm{diff\_norm}}.
\]

The fixture's living F1 record has `diff_norm = 0.65` and margin `0.52`. Its normalized margin cannot exceed `1.6`. Assigning `2.0` to every living record still earns 8/8.

The projected replicate discrepancies also lower-bound the denominator of `blind_snr`.

\[
r_n\geq
\sqrt{\frac{(s_{ab2}-d/2)^2+(s_{ba2}+d/2)^2}{2}},
\qquad d=\mathrm{diff\_norm}.
\]

For the same fixture, the resulting SNR upper bound is `8`. Assigning `9` still earns 8/8.

#### Donor accuracy

E:829–832 requires the correct prototype to be valid before awarding a classification success. Consequently,

\[
\mathrm{accuracy}\leq
\frac{\min(n_{\mathrm{valid\ prototypes}},n_{\mathrm{valid\ evals}})}{4}.
\]

E:2775–2778 checks the evaluation bound and the special case of zero prototypes. It omits the general prototype bound.

The impossible one-prototype reproduction was:

```python
r = b["per_world"][0]["arms"]["frozen_dormant_K"]
r.update(
    n_valid_prototypes=1,
    n_prototype_failures=3,
    complete_coverage=False,
    clean_acc=1.0,
    within_cos=0.0,
    between_cos=0.0,
    cosine_margin=0.0,
    centered_between_sep_norm=0.0,
    centered_within_sep_norm=0.0,
    centered_net_donor_separation=0.0,
    fisher_snr=1.0,
)
```

After rebuilding the bundle, the verdict remained **8/8**.

Likewise, four valid nonzero prototypes cannot have RMS norm zero. The donor validator accepted this mutation on both genuine F2 dry worlds.

**Required remediation**

- Preserve order normalization and replicate-error denominators, then reconstruct normalized scores.
- Enforce geometric feasibility bounds independently.
- Bound all three donor accuracies by both valid prototype and evaluation counts.
- Preserve sufficient donor similarity observations or representation-level evidence to verify classification, margins and coverage.

### R5-P1-1 — Birth equilibrium threshold bypass and overly permissive summary comparisons

**E:282–300, 2968–2970, 3007–3008, 3014–3028, 3053–3068. P:39, 95–100.**

The birth maximum is reconstructed from F1 coarse rows and F3 order rows exclusively. Fine and donor duplicates are compared with an absolute tolerance of `1e-12`.

This permits a prohibited residual on the omitted side.

```python
a["birth_max_endogenous_tangent"] = 2e-6

a["per_world_dt01"][0]["birth_endogenous_tangent"] = (
    math.nextafter(2e-6, 0.0)
)
a["per_world_dt005"][0]["birth_endogenous_tangent"] = 2e-6
```

Observed result — **8/8**, universal integrity accepted.

The equivalent F3 order-versus-donor reproduction also earns **8/8**.

The registration requires every birth residual to be strictly below `2e-6`. The underlying runner independently checks this at E:529–532, so this finding concerns serialized verdict integrity.

Additional accepted mutations:

| Supplied top-level value | Result |
|---|---:|
| Fine covariance `−1e-12` | 8/8 |
| Fine covariance `2e-11` | 8/8 |
| Matched-null maximum `5e-11` | 8/8 |
| Transplant gap `1e-14` against exact zero | 8/8 |
| Matrix gate count `48.000000001` | 8/8 |

The generic `1e-10` comparison tolerance exceeds several registered decision thresholds. Reconstructed maxima correctly govern most individual hypotheses, but the advertised strict consistency precondition remains incomplete.

**Required remediation:** Check every individual residual against the strict threshold, reconstruct maxima over all corresponding rows, require exact integer counts, and use field-specific comparison rules that preserve exact-zero and threshold semantics.

### R5-P1-2 — The favorable synthetic fixture is physically impossible

**T:475–478, 499–535, 548–573, 628–634. E:1287, 1308–1313, 1653, 1706–1723. S:1677–1680.**

The fixture is explicitly described as 100% physically realizable. Three independent contradictions disprove that description.

#### Full-Z displacement

The living record stores the normalized endpoint gap. The static full-Z record uses the same endpoint matrices.

Therefore,

\[
\mathrm{diff\_norm}_{\mathrm{static\_full\_Z}}
=\sqrt{24}\,\mathrm{z\_gap}.
\]

| Record | Required | Stored |
|---|---:|---:|
| Favorable synthetic fixture | `2.449489743` | `0.02` |

All four genuine F1 dry world-resolution pairs satisfy this identity.

#### Full-Z representation norm

Each full endpoint contains 24 unit anchor vectors, so its Frobenius norm is `sqrt(24)`.

- Synthetic F2 and F3 static full-Z RMS — `0.5`.
- Required RMS — `4.898979485566356`.
- Genuine dry F2 RMS — `4.898979485566356`.

#### Donor reassignment

E:1714–1721 reassigns the same living evaluation representations through a derangement.

With perfect original clean classification and four valid prototypes, reassignment must produce zero correct classifications. The favorable fixture claims original accuracy `1.0` and reassigned accuracy `0.50`.

The reassignment must also preserve the sum of all pairwise similarities, hence `within_cos + 3 * between_cos`. The fixture changes this quantity from `0.45` to `0.05`.

Both genuine dry worlds preserve it to floating-point roundoff and produce zero reassigned accuracy.

**Required remediation:** Generate favorable synthetic records from actual vector or skew-matrix constructions through the production scoring helpers. Derive dependent controls from the same constructed observations.

### R5-P2-1 — An uncaught overflow escapes structured rejection

**E:270–271, 2639–2641, 3276–3277. T:770–772.**

All explicitly requested R4 malformed cases returned structured rejection.

| Mutation | Integrity | Passed |
|---|---|---:|
| Empty decision vector | False | 0/8 |
| Missing conditional covariance | False | 0/8 |
| Non-dictionary F1, F2 or F3 | False | 0/8 |
| Missing arms | False | 0/8 |
| Missing score | False | 0/8 |
| Missing donor summary | False | 0/8 |

A new counterexample remains.

```python
a["per_world_dt01"][0]["arms"]["living_frontier_ro"][
    "mass_ab"
] = 10**400
```

Observed:

```text
OverflowError: int too large to convert to float
```

This integer can be represented in JSON. `_is_strict_real` converts it to Float64 before the exception handler can reject it structurally.

**Required remediation:** Make finite-real validation safe against overflow and include `OverflowError` in the structured rejection boundary.

### R5-P2-2 — Historical custody and version labels remain inaccurate

**E:2, 1873, 2207–2220, 2246–2253. P:82. J:7929–7932.**

The first 18 historical sentences independently reconstruct:

```text
9f149bd7572f5ce7701c348222c1fa297c1e8bc61b6d741dcad418e663528a9c
```

This exactly matches the archived `011002Z` **v2** test corpus.

The archived v1 receipt, `receipts/living_zeronn_dry_run_receipt.json:1649,1708`, instead records:

```text
cb4ca528806f270cdd06543e13e5ecabf89d0154ecf4ed91349a0b4bfcbc8fa0
```

The v1 review also describes templated vocabulary lists. The available evidence establishes the v2 reconstruction specifically.

The narrowed disclosure about unreconstructable v2.1/v3 intermediate dictionaries is appropriate. However, E:1873 still claims exhaustive coverage of every previously inspected sentence, and E:2 identifies the current driver as v4/Post-R3.

**Required remediation:** Attribute the reconstructed digest specifically to the archived v2 receipt, remove the exhaustive-history source comment, and update the driver version header.

---

## 3. Direct reproduction of all 13 R4 attacks

I extracted the test fixture and reconstruction helper into memory and independently introduced the mutations.

| # | R4 attack | R5 result |
|---:|---|---|
| 1 | One cosine across 96 F1 probes | 0/8 |
| 2 | One cosine across 64 F3 probes | 0/8 |
| 3 | Adjacent CV counts 0 and 8 | 0/8 |
| 4 | Reversed living decisions | 0/8 |
| 5 | Incomplete coverage with zero valid prototypes | 0/8 |
| 6 | Frozen opening canceled with `−1` | 0/8 |
| 7 | Living gate value `2`, regenerated summaries | 0/8 |
| 8 | F1 matched-null difference `0.1` | 0/8 |
| 9 | F3 matched-null difference `0.1` | 0/8 |
| 10 | F2 clean accuracy `1.25` | 0/8 |
| 11 | Reversed within/between similarities | 0/8 |
| 12 | Fractional registered seed | 0/8 |
| 13 | Negative birth residual | 0/8 |

For attacks 8 and 9, regenerating physically consistent decision vectors `[0,0]` together with the changed differences and summaries correctly produced **7/8**, rejecting H1b and H3 respectively.

Additional successful rejection checks included:

- All 14 individually tested large top-level maximum, covariance and reversal discrepancies.
- Non-Boolean gate values and Boolean onset counts.
- Invalid cosine ranges, nonfinite cosines and inconsistent medians.
- Contradictory blind separation, decisions and margins.
- Incorrect Fisher SNR and incomplete-coverage score zeroing.
- All 28 independent F3 scenario tuple and strict-index mutations.

## 4. Independently verified scientific strengths

### Genuine v5 receipt validation

Every serialized order and donor arm passed its applicable strict validator.

| Family | Records inspected | Rejections |
|---|---:|---:|
| F1, `dt=0.1` | 46 | 0 |
| F1, `dt=0.05` | 46 | 0 |
| F2 | 32 | 0 |
| F3 order | 30 | 0 |
| F3 donor | 28 | 0 |
| **Total** | **182** | **0** |

All independently reconstructed dry birth, transplant, history, matched-null and covariance maxima exactly match their corresponding receipt fields.

### Corpus disjointness and scenario identity

| Check | Independent result |
|---|---:|
| TRAIN / DRY / HISTORICAL_DEV / CONF sentences | 68 / 10 / 26 / 28 |
| Exact overlaps across six split pairs | 0 |
| Retained-token overlaps across six split pairs | 0 |
| Reserved legal-word leaks across four vocabularies | 0 |
| Unique retained-token order scenarios | 16 |
| Unique unordered retained-token donor pairs | 16 |
| Repeated cross-replicate donor-domain passages | 0/64 |

I injected exact overlaps and punctuation-modified retained-token overlaps separately into all six split pairs. All 12 mutations failed closed. Injecting `certiorari` into each of the four vocabularies independently also failed closed.

### Shared-order permutation

**E:239–259, 2307–2321. P:86.**

I used an independent block-expansion construction and exhaustively tested every reference permutation of lengths 1 through 7 against target lengths 1 through 10.

**59,130/59,130 passed.**

| Reference | Target length | Actual output |
|---|---:|---|
| `[2,0,3,1]` | 4 | `[2,0,3,1]` |
| `[2,0,3,1]` | 3 | `[2,0,1]` |
| `[2,0,3,1]` | 6 | `[3,4,0,1,5,2]` |

Both actual dry scenarios preserved complete token multisets. The `27→28` mapping matched the independent unequal-length construction. Both `29→29` mappings applied the reference permutation directly.

I additionally reinstated the old permutation function in memory for a separate dry-only replay. Both archived v4 shared-order arm records reproduced bit-for-bit.

| Dry scenario | Archived v4 margin | Corrected v5 margin |
|---|---:|---:|
| 1 | −0.003858065 | −0.018911390 |
| 2 | −0.044445206 | +0.077064066 |

The preserved v4 receipt and P:86 correctly document the earlier inverse-permutation behavior.

### Independent Bessel verification

**S:252–300. T:133–161. P:18.**

I independently evaluated the positive modified-Bessel power series for each order using 115-digit Decimal arithmetic.

The grid included all integers through 1000, increments of `0.01` through 60, neighboring floating-point values at branch boundaries, and all requested counterexamples.

| K | Absolute error |
|---:|---:|
| `1e-310` | Below Float64 reporting range |
| `59.999` | `9.50620e-17` |
| `60` | `4.48109e-18` |
| `60.001` | `7.12620e-17` |
| `129.631` | `1.74375e-17` |
| `140.88141386181718` | `1.33266e-17` |
| `1000` | `1.47341e-17` |

- Inputs checked — **6,952**
- Maximum observed absolute error — **`5.64224154039706e-16`**, at `K=49.11`
- Violations of `1e-15` — **0**

The old hexadecimal counterexample now returns `0.9964445725932194`. The subnormal returns `5e-311` under overflow-raising NumPy settings.

The revised empirical tested-grid statement is supported.

### Covariance and birth sensitivity

Both requested numerical regressions are present and execute successfully in normal and optimized Python.

The independently reproduced dry receipt retains the important discrepancy between conditional covariance and independent birth sensitivity.

| Diagnostic | Maximum |
|---|---:|
| Conditional reflection, `dt=0.1` | `6.217249e-15` |
| Conditional rotation, `dt=0.1` | `7.993606e-15` |
| Conditional reflection, `dt=0.05` | `3.552714e-14` |
| Conditional rotation, `dt=0.05` | `1.421085e-14` |
| Independent birth Gram error | `8.610345e-4` |
| Independent Procrustes-aligned error | `4.328029e-4` |
| Independent full-pipeline bivector error | `9.673626e-3` |

The conditional frame-covariance result remains strong. Independent birth sensitivity remains material.

## 5. Audit custody and bit-exact replay

All four source hashes, the ordered seed manifest, locked configuration, pre-run bundle and receipt sidecar independently match.

| Artifact | SHA-256 |
|---|---|
| S | `73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0` |
| E | `90b7fb5cb7b4df324e5993348ce7b2886ca0a6fd06bf75e664a356673839a23c` |
| T | `4b083aa4afd9da00d7fe9455228c93fa625ea48e9b8fb255e64a92f5c238619b` |
| P | `4fbc4996e145c637508a6461cb01cbc9b2821122648f648e62a15603312f5404` |
| J | `8e46a4b6b01ca01089424e9d668cf174f02faae5fbd211230f74d9d0a6a05b8d` |
| Ordered seed manifest | `2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50` |
| Pre-run bundle | `4444dab2fde63892abdcd59d6f81694ab6f891396a7060e0fcd09b84734890bc` |
| Archived v4 receipt | `c8f6b66f1149b546088ae93d98c379714be312a23885b7660fc2d3d474a504df` |

### Independent dry replay

Python `3.11.2`, NumPy `2.3.5`. Each family was invoked directly on its dry schedule. Comparisons used sorted JSON bytes, excluding only the family-level elapsed-time field.

| Family | Replay SHA-256 | Result |
|---|---|---|
| F1 | `9e79cc851c6bdba2c45415f711e7151e8fcf8f7f5d41fc6ebffa9ead03dff328` | Bit-exact |
| F2 | `9ec2aa23cca6841ee2ee6bcf01e868b7a495a79cc20aa9fc7b607ebdbb368167` | Bit-exact |
| F3 | `4f8a46daca36a1ff35b1b70d6394b28ec4a5b2005f31c38282fcdc34e13967d2` | Bit-exact |

### Purity and dual-mode tests

| Check | Result |
|---|---:|
| Existing protected `zero_nn/` edits | 0 |
| Bare assertions in S/E/T | 0 |
| Banned imports in S/E/T | 0 |
| Banned physical-sensor selectors | 0 |
| Workstation-path leaks in audited files | 0 |
| Ordered schedule entries / distinct seeds | 100 / 100 |
| Holm family sizes | 11 / 11 / 7 |
| Ordinary Python pytest | 10 passed, 1 deselected |
| Optimized Python pytest | 10 passed, 1 deselected |

The selector prohibition applies to S. The driver contains 18 sorting/selection references.

Both pytest modes emitted expected numerical overflow warnings from extreme-input regressions. Optimized Python additionally emitted pytest's optimization warning.

The isolated subprocess CLI test was excluded to respect the prohibition on confirmatory invocation. Its early rejection branch was inspected directly.

The four core files remain untracked at the audited HEAD. The receipt correctly records that the prospective source lock is incomplete.

## 6. Scientific limitations to preserve

The genuine dry evidence remains informative, including unfavorable observations.

- **Static controls remain competitive.** F3 living frontier, matched-flat and static full-Z each reach `0.875` donor accuracy. Matched-flat cosine margin `0.417304` exceeds living frontier `0.372078`.
- **Noise fragility remains substantial.** At observation noise `1e-8`, onset validity and multiview CV fall to `0.375`, with zero blind separation.
- **Birth sensitivity remains measurable.** Independent transformed-input discrepancies reach `0.009674` despite conditional covariance near `1e-14`.
- **Historical custody remains bounded.** The recoverable 18-sentence v2 corpus is verified. Exhaustive intermediate historical exclusion remains unestablished.
- **The evidence remains exploratory.** Dry reproducibility does not establish confirmatory effects or Lean-verified runtime correspondence.

---

## Final disposition

**BLOCK — 2 P0, 2 P1, 2 P2.**

The priority is to reconstruct gate decisions and physically constrained scores from sufficient underlying measurements, replace the impossible favorable fixture, enforce strict birth thresholds across every duplicate observation, and close the remaining structured-rejection and custody gaps.

The permutation correction, Bessel remediation, genuine dry-run receipt and both numerical regression additions should be preserved.

**Read-only custody maintained. No confirmatory experiment or confirmatory CLI invocation occurred. No source, test, receipt or review file was created, modified, moved or deleted.**
