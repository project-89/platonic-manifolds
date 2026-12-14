# R6 Pre-Run Clearance Audit — BLOCK

**Verdict — 3 P0, 4 P1, 0 P2.**  
**Epistemic tier — PRELIMINARY / EXPLORATORY.**  
**Confirmatory execution is not cleared.**

## Story Emerging from the Data

The v6 remediation successfully rejects every original R5 attack I independently reproduced. All 182 genuine dry-run arm records validate, and all three experimental families replay bit-for-bit.

The remaining vulnerability lies in how the verdict engine connects physical measurements to statistical evidence. It still accepts impossible gate observations, non-Euclidean donor geometry and fabricated separation measurements. Most importantly, an accuracy perturbation of approximately `1e-13` converts an exact statistical tie into a significant result and changes the overall verdict from 7/8 to 8/8.

These are demonstrated defects in serialized evidence validation. I found no corresponding corruption in the genuine dry-run receipt.

## 1. R5 closure assessment

| R5 finding | R6 disposition |
|---|---|
| P0-1 — Gate determinants and onset reasons | **PARTIAL.** All six original attacks reject 0/8. New physical contradictions survive. |
| P0-2 — Order and donor geometry | **PARTIAL.** Original attacks reject 0/8. Schur and centered-separation counterexamples survive. |
| P1-1 — Birth thresholds and summary tolerances | **CLOSED for original attacks.** All requested boundary cases reject 0/8. |
| P1-2 — Favorable synthetic fixture | **PARTIAL.** Requested cross-arm identities pass. Other physical contradictions remain. |
| P2-1 — Huge integer overflow | **CLOSED.** Structured rejection without an uncaught exception. |
| P2-2 — Historical attribution and headers | **CLOSED.** Correct v2 attribution, v1 distinction and v6 headers. |

### Source references

- **S** — `zero_nn/living_perturbation_sensor.py`
- **E** — `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`
- **T** — `tests/test_living_perturbation_sensor.py`
- **P** — `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md`

All counterexamples below were evaluated in memory using the synthetic fixture and reconstruction helper extracted from T:461–828. Summaries and contrasts were regenerated where applicable.

## 2. Blocking findings

### R6-P0-1 — Impossible gate powers can satisfy H1a

**S:1709–1749. E:2709–2738, 2780–2794, 3442–3476.**

The validator omits a necessary Cauchy–Schwarz inequality and allows excessive absolute slack near zero.

**ALGEBRAIC IDENTITY**

For each matrix and cue trajectory,

\[
P_{\rm current}\leq M^2\leq 8P_{\rm noise}.
\]

A zero noise integral therefore requires zero mass and zero current power.

I assigned every living AB/BA gate at both resolutions zero noise power, zero reported ratios and retained the fixture's positive masses and exposure. I synchronized the Boolean fields with the implemented inequalities.

| Matrix / cue current power | Integrity | Verdict |
|---|---|---:|
| `0 / 0` | Accepted | 7/8 — H1a fails |
| `1e-16 / 2.5e-17` | Accepted | **8/8** |

Additional accepted counterexamples:

- `transient_mass=100`, retaining `noise_power=0.02`.
- `cue_current_power=1`, `cue_noise_power=0.125`, `cue_transient_mass=1`, retaining matrix current power `0.16`.

The mass attack also passed direct validation on genuine dry F1 coarse, F1 fine and F3 order records after mutation.

**Required remediation:** Enforce both mass inequalities, exact zero-power implications, cue-to-matrix contraction bounds and the connection between gate powers and order representation norms.

### R6-P0-2 — Sub-tolerance score manipulation manufactures statistical significance

**E:325–381, 1070–1084, 3052–3062, 3086–3102, 3521–3545. P:96,100.**

The donor validator accepts near-quarter accuracies within `1e-12`. The Wilcoxon implementation treats differences greater than `1e-15` as observations.

Independent reproduction across all 24 synthetic F2 worlds:

```python
for r in b["per_world"]:
    r["arms"]["frozen_sym_chiral"]["fixed_noisy_acc"] = 1.0 - 1e-13
```

The living accuracy remains exactly `1.0`.

| Frozen accuracy | Nonzero pairs | Holm p | Verdict |
|---|---:|---:|---:|
| `1.0` | 0 | 1.0 | 7/8 |
| `0.9999999999999` | 24 | `1.311302185058594e-6` | **8/8** |

The second accuracy is impossible for a four-way classifier.

I independently obtained the same failure pattern for H2b by copying `frozen_norm_matched_K` into `dyn_sym_clr_only`, then adding `9e-11` exclusively to its `cosine_margin`.

- Identical observations — 7/8.
- Perturbed supplied margin — **8/8**.

A negative noisy accuracy of `-1e-14` also passed integrity.

**Required remediation:** Require exact membership in `{0,.25,.5,.75,1}`. Feed reconstructed canonical scores directly into statistical evaluation. Never consume tolerated discrepancies as independent inferential evidence.

### R6-P0-3 — Arbitrarily large centered donor separation earns H2c and H3

**E:885–899, 3092–3105, 1083, 1156, 3547–3553, 3575–3585.**

The validator checks subtraction and Fisher-ratio consistency without establishing that the supplied distances are compatible with the stored prototypes.

I applied the following to every living F2 and F3 donor row:

```python
r.update(
    centered_within_sep_norm=0.0,
    centered_between_sep_norm=1e6,
    centered_net_donor_separation=1e6,
    fisher_snr=1e18,
)
```

| Supplied centered separation | Integrity | Verdict |
|---|---:|---:|
| `0`, with consistent zero-distance fields | Accepted | 6/8 — H2c and H3 fail |
| `1e6` | Accepted | **8/8** |

The same impossible mutation passed direct validation on genuine dry F2 and F3 donor records.

**ALGEBRAIC IDENTITY.** The reverse triangle inequality gives

\[
|\mathrm{centered\_net\_donor\_separation}|
\leq \frac1{12}\sum_{i\ne j}\|p_i-p_j\|.
\]

The right-hand side is reconstructable from `proto_norms` and `proto_gram_cos`. The fixture's living F2 bound is approximately `0.636396`.

**Required remediation:** Enforce this bound immediately. Preserve evaluation norms and evaluation Gram geometry sufficient to reconstruct the centered distances independently.

### R6-P1-1 — Schur validation discards physically significant eigenmodes

**E:3013–3038. P:100.**

The validator omits eigenvalues at or below `1e-9` from the Schur quadratic form.

For one synthetic F2 `frozen_dormant_K` record, let \(J\) be the all-ones matrix and set

\[
G=5\times10^{-10}I+(1-5\times10^{-10})J,
\qquad
C=0.9J+2\times10^{-5}I.
\]

Set the corresponding within cosine, between cosine, margin and accuracy to `0.90002`, `0.9`, `0.00002`, `1.0`.

- Independently computed Schur quadratic form — approximately **1.410009**.
- Required upper bound — `1`.
- Observed verdict — **8/8**, integrity accepted.

An exactly singular all-ones prototype Gram with `C=0.5J+1e-7I` also earned 8/8 despite identical prototypes producing distinct classification winners.

**Required remediation:** Validate the augmented Gram geometry with scale-aware numerical handling. Preserve contributions from positive eigenmodes and reject material null-space inconsistencies.

### R6-P1-2 — Favorable synthetic fixture remains physically inconsistent

**T:469–494, 508–526, 552–581, 658–660, 696–712. S:1670–1675, 1728–1758. E:705, 1303–1309, 2426–2434.**

The actual endpoint matrices, orthonormal skew bases, production scoring helpers and donor derangement are genuine. The three requested R5 cross-arm identities now hold.

However, the gate dictionaries are independently fabricated.

For every gated order record,

\[
\mathrm{scale\_ref}=
\max\left(10^{-12},
\frac{\sqrt{P_{\rm AB}}+\sqrt{P_{\rm BA}}}{2}\right).
\]

| Record | Required scale | Stored scale |
|---|---:|---:|
| Living frontier | 0.400000 | 0.410030 |
| Frozen dormant | 0.014142 | 0.300375 |
| Permuted chance | 0.014142 | 0.401995 |

**All 1,104 synthetic gated order records violate this identity.** All 100 genuine dry gated records satisfy it, with maximum discrepancy `2.78e-17`.

The synthetic `static_pull_q` also uses `Z @ q` instead of the production normalized positive-weight endpoint readout. Its F1 scale ranges from `1.04649` to `1.59592`, whereas the genuine dry value is `1.0`.

**Required remediation:** Generate gate determinants and order scores from the same constructed trajectories. Use the production static endpoint transformation.

### R6-P1-3 — Cross-arm donor consistency remains insufficient

**E:1773–1791, 3281–3294, 3326–3327.**

Two independent mutations earned **8/8**:

1. Replace the reassigned donor cosine matrix with a constant matrix whose entries equal the original living matrix's grand mean. Set within and between to that mean and margin to zero. This preserves the checked sum and zero accuracy without being a derangement of the original observations.
2. Replace `static_full_Z.proto_norms` with `[1,1,1,sqrt(93)]`. RMS remains `sqrt(24)`, despite every individual endpoint requiring norm `sqrt(24)`.

**Required remediation:** Verify individual static norms, unchanged reassignment prototypes, masks and an actual derangement of evaluation similarity rows.

### R6-P1-4 — Locked multiview and shared-onset semantics can be contradicted

**S:780–802, 2011–2029. E:623–664, 2877–2889.**

The locked probe requires third-site CV. Frontier and flat readouts also share the same onset observation.

On one synthetic F1 flat record, I set:

```python
onset.update(
    n_multiview_cv=0,
    abstain_reasons={"OK_TWO_SITE_ONLY": 4},
    max_heldout_third_site_err=None,
)
```

Observed verdict — **8/8**, integrity accepted.

Replacing all four flat onset cosines with `-1.0` and updating their median while retaining frontier cosines of `1.0` also earned **8/8**.

**Required remediation:** Enforce the locked CV requirement and exact shared-onset consistency between paired frontier and flat readouts.

## 3. Independent verification receipts

### Original attack regression

All six original R5 gate/reason attacks returned structured **0/8** rejection. The impossible normalized margins, blind SNR, triangle and projection violations, donor cosine geometry, zero RMS and one-prototype accuracy attacks also returned **0/8**.

I independently verified rejection of all three accuracy fields above their joint mask ceiling, asymmetric/non-unit/non-PSD Gram matrices, malformed onset reasons, invalid onset flags and contradictory gate Booleans across all five gate structures.

The individual birth boundary, fine-resolution mismatch, F3 donor mismatch, negative covariance, excessive covariance, nonzero transplant gap, matched-null discrepancy and fractional count attacks all rejected. The representable float immediately below `2e-6` remained admissible when consistently supplied.

Both direct and nested `10**400` mutations returned `(False, 0, False)` for integrity, passed count and all-passed status.

### Genuine dry-run validation

| Family | Validated arm records | Replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **Exact** |

Replay used Python `3.11.2`, NumPy `2.3.5`, directly invoking only the six designated dry seeds. Comparison excluded only `elapsed_s`, matching the registered replay procedure.

### Provenance and purity

- Branch `research/living-zeronn`, HEAD `f0a7a513443da6d21be7ee4052478baed5e5a8fa`.
- All four source hashes, locked configuration, ordered seed manifest, pre-run bundle and receipt sidecar matched.
- Zero tracked protected `zero_nn/` edits, zero bare asserts, zero banned imports, zero banned physical-sensor selectors and zero workstation-path leaks.
- Normal pytest — **10 passed, 1 deselected**.
- Optimized pytest — **10 passed, 1 deselected**.
- CLI subprocess test deliberately excluded in both modes.
- Historical v2 digest independently reconstructed as `9f149bd7572f5ce7701c348222c1fa297c1e8bc61b6d741dcad418e663528a9c`. Archived v1 separately verified as `cb4ca528…`.

| Artifact | SHA-256 |
|---|---|
| Sensor | `73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0` |
| Driver | `3c2ee43728d650ed007627f7c484bd824d0a7ca180d55bb5f4509bb94f818e08` |
| Tests | `df9598df1a3f30d6b8dd9253278209544ad9f351ac8b2505b18b7373e0522760` |
| Preregistration | `fddbcb8aeebc8f3c275a68140db250524570f9e65f171d3bb929d9cd175abf42` |
| Dry receipt | `4d7e6e6d956c7a75679db4c95cdbae4f5834b01f59a0448cd2e9022fd3f9fb99` |
| Pre-run bundle | `e422270ee079670879d4f82c4e7dd6036b098cea3ecf7f95d7e9ee98f8b439e5` |

## 4. Final disposition

**BLOCK — 3 P0, 4 P1, 0 P2.**

Preserve the v6 receipt. Remediate the driver, synthetic fixture and preregistration, then obtain a fresh independent clearance audit before confirmatory execution. The unchanged physical sensor does not require modification for the demonstrated findings.

The audit remained read-only. No confirmatory experimental seed was evaluated, no confirmatory command was invoked, and no files were created or modified.
