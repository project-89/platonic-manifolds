# Verbatim Cold-Start Pre-Run Clearance Audit — Round 12 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R12) of v12 package (`living_zeronn_perturbation_v12`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5–R11)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: 1e41414a5368a562aff5424330bb4ac2bf541c91daf03c9343c4842400a066d8`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: 0873fd3f9d301a50168551020ac005c4c1f602c202c0f79395cd5065473abf7a`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: 5634c863aaea6e4e17b28cbd3b2cd9007dc318026038dbc10aca1d25b26ef89a`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T044129Z_1d3a6ad7aee6.json` (`sha256: 4423e15b7d7ac3ea752651bb3109c1a446c39aca518e11ffda29ee8711d3b318`)
  - `pre_run_bundle_sha256: 1d3a6ad7aee6224c599cb73c5d434690ade9694742e23efbaefe2bf4260f3f11`
- **Verdict:** **BLOCK — 2 P0, 5 P1.** (Remediated in v13 via direct 2-stage QR Euclidean coordinate witness architecture; preserved permanently below verbatim.)

---

# Story Emerging from the Data

The unchanged physical sensor produces reproducible dry-run evidence, and all five original R11 regression cases now pass. The new cancellation-safe distance representation substantially improves numerical reliability.

However, two independently reproduced integrity bypasses still change hypothesis outcomes. One manufactures H1a by allowing contradictory shared training histories. The other manufactures H2a by allowing unequal noisy similarities for identical prototypes. Four additional physical-evidence failures and one positive-mode Schur bypass remain.

**R12 VERDICT — BLOCK · 2 P0 · 5 P1**

**Epistemic tier — PRELIMINARY / EXPLORATORY**

The v12 package is **not cleared for locked confirmatory execution**.

All findings below concern explicitly registered §4 invariants or genuine physical sensor reliability. No additional simulator-image inequalities were imposed.

---

## 1. P0 findings — Verdict-changing integrity bypasses

### P0-1 — Contradictory shared training histories manufacture H1a

**Driver lines 4252–4267, 4377, 4474.**

`_check_shared_perm_train_history` compares the entire training Gram block using a tolerance determined by its largest entry.

```python
sc = float(np.max(np.abs(Gc)))
elif float(np.max(np.abs(Gc - Gs))) > 1e-13 * sc:
```

A large common component therefore conceals a completely different training contrast.

#### Independently reproduced counterexample

Using the synthetic 24/24/16 fixture and its existing orthonormal skew basis, I constructed

```python
x = 0.40 * B1 + 0.5e-8 * B0
y = 0.40 * B1 - 0.5e-8 * B0
```

Both permutation arms initially received `_score_order_pair(x, y, x, y)`.

I then changed only `permuted_chance_null` to `_score_order_pair(x, x, x, y)` across all 24 coarse worlds, preserving its gate observations and regenerating every summary and contrast.

The training Gram blocks became

```text
permuted_shared_order     permuted_chance_null

[[0.16,  5e-17],          [[0.16, 0],
 [5e-17, 1e-16]]           [0,    0]]
```

One arm has a nonzero training contrast. The other has exactly zero training contrast. Both individual Gram matrices are genuine PSD constructions.

| Result | Consistent | Contradictory |
|---|---:|---:|
| Permutation-control `blind_snr` | 10000 | 0 |
| Frontier-minus-control mean | −9994.436451 | +5.563549 |
| Wilcoxon W+ | 0 | 300 |
| Holm-adjusted p | 1.3113021851e-6 | 1.3113021851e-6 |
| Favorable direction | False | True |
| Universal integrity | Accepted | Accepted |
| H1a | Failed | **Passed** |
| Overall verdict | 7/8 | **8/8** |

The result survived a complete JSON round trip.

The discrepancy is `1e-16`, below the permitted `1.6e-14`, despite representing complete loss of the shared training contrast.

**Required remediation.** Enforce exact equality of the shared training Gram blocks and corresponding training evidence. All six genuine archived F1/F3 paired permutation constructions already satisfy exact training-block equality.

### P0-2 — Unequal noisy cosines for identical prototypes manufacture H2a

**Driver lines 3831–3842, 3852–3878.**

Section 4 explicitly requires exact duplicate-prototype equality. The implementation permits discrepancies through `1e-14`.

```python
if U_p[j][k] == 0.0 and abs(cos_j - cos_k) > 1e-14:
    return error
```

The `1e-12` strict-winner margin does not protect against a smaller discrepancy crossing an already-nearby decision boundary.

#### Independently reproduced counterexample

For every synthetic F2 `frozen_sym_chiral` record, I constructed genuine identical prototypes

```python
P = [B0, B1, B1, B3]
E = P
```

Consequently `U_p[1][2] == 0.0` exactly.

The initial fixed-noise cosine matrix was

```text
[[1.004e-12, 0, 0, 0],
 [0,         0, 0, 0],
 [0,         0, 0, 0],
 [0,         0, 0, 0.7]]
```

The synthetic frontier fixed-noise accuracies were `1.0` in 18 worlds and `0.0` in six worlds, satisfying the registered `0.75` mean threshold.

I changed only the control's `[0][2]` cosine from `0.0` to `8e-15`, updated its accuracy, and regenerated the summaries.

| Result | Equal duplicates | Unequal duplicates |
|---|---:|---:|
| Control fixed-noise accuracy | 0.50 | 0.25 |
| Frontier-minus-control mean | 0.25 | 0.50 |
| Wilcoxon W+ | 225 | 279 |
| Holm-adjusted p | 0.022655845 | 0.000022650 |
| Universal integrity | Accepted | Accepted |
| H2a | Failed | **Passed** |
| Overall verdict | 7/8 | **8/8** |

The complete JSON-round-tripped bundle passed all eight hypotheses.

**Negative control.** Increasing the discrepancy to `1.1e-14` caused immediate Schur null-space rejection and 0/8.

**Required remediation.** Enforce exact duplicate-prototype noisy cosine equality before classification whenever `U_p[j][k] == 0.0`. Apply this to both relative and fixed noise matrices.

---

## 2. P1 findings — Physical reliability and registered Schur validation

The physical donor stress tests below start from dry world `2100`, using the production birth solver, donor permutations, five streaming steps per item, `dt=0.1`, and the actual arm-specific noise schedules.

The unmodified `static_full_Z` and frontier records matched their archived counterparts exactly.

### P1-1 — Genuine zero donor readouts are rejected by the producer's own mask representation

**Driver lines 1097–1111, 3706–3712.**

The producer evaluates the diagonal condition before the validity mask.

```python
0.0 if j == k else distance if valid else None
```

An invalid diagonal therefore becomes `0.0`. The validator requires `None` for every invalid index, including its diagonal.

I retained the original first-replicate histories, expressed the second-replicate topic and bridge vectors in the orthogonal coordinate subspace `np.eye(12)[:,3:8]`, and used the shared probe `np.eye(12)[0]`.

All eight onsets were valid. The frontier response norms were

```text
Replicate 1
[0.0017935332827757734, 0.006568633607315574,
 0.004175921754738099, 0.0035114017037591993]

Replicate 2
[0.0, 0.0, 0.0, 0.0]
```

| Prototype failures | Abstentions | Validator |
|---:|---:|---|
| 0 | 4 | Rejected |
| 4 | 0 | Rejected |
| 4 | 4 | Rejected |

The first failure was

```text
living_frontier_ro: eval_unit_diff_sq_4x4[0][0]
must be None for invalid index
```

Changing only the invalid diagonal entries to `None` made all three records validate successfully.

**Required remediation.** Evaluate mask validity before the diagonal condition in both distance-matrix comprehensions.

### P1-2 — Converging evaluation histories falsely violate the Gcd distance lock

**Driver lines 1082–1093, 3690–3692, 3735–3749.**

The new representation protects the prototype-centered block. The evaluation-centered block is reconstructed through

```python
Gcd_e = _T8_CD[4:, :] @ Gcd @ _T8_CD[4:, :].T
```

When evaluation histories converge independently, this transformation subtracts much larger contributions. Its rounding error can exceed the tolerance derived from the small reconstructed evaluation block.

I retained the original first replicate and transformed only the second replicate.

```python
t2_new = [
    [normalize(x + eps * (y - x))
     for x, y in zip(t2[0], group)]
    for group in t2
]
```

| ε | Absolute distance-lock error | Allowed tolerance | Result |
|---:|---:|---:|---|
| 1e-3 | 1.3430e-15 | 9.6335e-16 | Rejected |
| 1e-4 | 4.8531e-16 | 6.4119e-17 | Rejected |
| 1e-6 | 1.1013e-15 | 6.4087e-19 | Rejected |
| 1e-8 | 5.0917e-17 | 7.3000e-21 | Rejected |
| 0 | 2.2204e-16 | 7.3000e-21 | Rejected |

At `ε = 1e-6`, for evaluation donors 0 and 1,

```text
Direct physical squared distance    1.7112888504505382e-12
Unit-distance reconstruction       1.7112888504485425e-12
Gcd evaluation reconstruction      1.7101875471325911e-12
```

The registered global Gram lock passed with `e_lock / scale_g8 = 6.11868e-16`.

Every tested decade from `1e-3` through `1e-12` failed when only the evaluation histories converged. The corresponding joint-convergence cases passed.

**Required remediation.** Preserve independently centered evaluation geometry or propagate the actual reconstruction error through the evaluation-block transformation.

### P1-3 — Near-coincident prototypes and near-coincident replicates still fail Schur validation

**Driver lines 3065–3167, 3753–3782.**

Cancellation-safe `U_p` preserves the small prototype mode. The cross-replicate cosine matrix remains susceptible to Float64 rounding in that mode.

I combined the existing R11 prototype interpolation with the existing R10 replicate interpolation.

```python
t1_new[2] = [
    normalize(x + eps * (y - x))
    for x, y in zip(t1[1], t1[2])
]
```

I then interpolated every second-replicate group and bridge toward the corresponding modified first-replicate group and bridge, using `eta = 1e-6`.

The two replicates remained physically distinct.

| Prototype ε | Schur quadratic form reported | Result |
|---:|---:|---|
| 1e-10 | 1.000000000004 | Rejected |
| 1e-12 | 1.000000179304 | Rejected |
| 1e-14 | 1.000442062784 | Rejected |

At `ε = 1e-12`, the combined Frobenius distance between the two sets of physical endpoint matrices was `5.232539297014034e-6`.

The exact repeated-replicate construction also failed at `ε = 1e-10` through `1e-14`.

**Required remediation.** Preserve cancellation-safe cross-replicate projection information sufficient to resolve the small positive modes. Retain unconditional rejection of genuinely excessive Schur quadratic forms.

### P1-4 — Identical prototypes falsely violate the reverse-triangle bound

**Driver lines 870–872, 3909–3913.**

I made the four prototype histories identical using the R11 convergence construction with `eps_p = 0`, while independently converging the evaluation histories.

The prototype pair bound and `scale_cd_p` were both exactly zero. Separate floating-point reductions of the four within-distances and twelve between-distances produced small nonzero differences.

| Evaluation ε | Canonical centered separation | Validator |
|---:|---:|---|
| 1e-2 | +5.204170427930421e-18 | Rejected |
| 1e-3 | −2.168404344971009e-19 | Rejected |
| 1e-5 | +1.6940658945086007e-21 | Rejected |
| 1e-7 | −2.6469779601696886e-23 | Rejected |

The mathematical centered separation is identically zero because every prototype is identical.

**Required remediation.** Canonically return exact zero separation for an exactly zero centered prototype block, or perform a cancellation-safe paired reduction that preserves this identity.

### P1-5 — Positive Schur pivots are silently skipped

**Driver lines 3129–3135, 3147–3167.**

Section 4 explicitly requires zero positive-mode skipping above `tol_min_piv = 1e-30`.

The implementation contains a second early-exit branch.

```python
if not off_ok:
    if s_max > Decimal("1e-14"):
        return error
    break
```

I independently reproduced execution of this branch using the synthetic skew basis.

```python
eps = 2e-15
a = 0.5
b = sqrt(1 - a*a)
x = B0
y = a*B0 + b*B1

P = [
    x,
    x + eps*(0.6*B1 + 0.8*B2),
    y,
    y + eps*(0.6*(b*x - a*B1) + 0.8*B2),
]
E = [B3] * 4
```

I supplied the first fixed-noise cosine row `[0, 8e-15, 0, 8e-15]`, with all other noisy rows zero.

The independently observed Decimal factorization reached

```text
Permutation             [0, 2, 1, 3]
Positive pivot          2.356539780789558e-30
Trailing off-diagonal  -5.551115123125701e-17
Registered pivot floor  1e-30
```

The implementation exited at line 3135, leaving the positive pivot unprocessed.

The omitted quadratic-form contribution alone is

\[
\frac{(8\times10^{-15})^2}{2.356539780789558\times10^{-30}}
=27.15846366003498.
\]

The donor record was accepted. Inserting it into all 24 synthetic `frozen_sym_chiral` records yielded universal integrity acceptance and 8/8.

**Required remediation.** Eliminate the unregistered positive-pivot early exit. Resolve ambiguous numerical geometry with sufficient precision while preserving genuine physical evidence and the registered positive-mode bound.

---

## 3. R11 closure assessment

| R11 finding | Independent R12 assessment | Disposition |
|---|---|---|
| P0-1 — Zero-diagonal column bypass | Original asymmetric attacks rejected in both orientations, including 4×4 and 8×8 matrices | Closed |
| P1-1 — Exact-zero held-out order readouts | Production world 2000 frontier, flat and cue-vector records accepted | Closed |
| P1-2 — Near-coincident prototypes | Original `3e-8`, `2e-8`, `1e-8`, `1e-12`, `0` cases accepted | Original cases closed. Combined near-coincidence failure remains |
| P1-3 — All-groups convergence | Every tested decade from `1e-3` through `1e-12` accepted under joint convergence | Original cases closed. Asymmetric convergence and exact-zero prototype failures remain |
| P1-4 — Explicit onset ceilings | Both exact boundaries accepted, both next-representable larger values rejected | Closed |

For world `2000`, I independently recovered the original frontier squared norms

```text
[8.369394479455838e-05, 0.0017889177583796216, 0.0, 0.0]
```

The reconstructed frontier `M_raw[3,3]` was `−3.3881317890172014e-19`. The revised cancellation bound accepted it correctly.

**All five original regression groups pass at their specified settings.** The stronger counterexamples prevent clearance.

---

## 4. Genuine dry-run and statistical verification

I executed two independent in-memory replays through the production family functions.

| Family | Validated arm records | Both replays |
|---|---:|---:|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **6/6 seeds** |

Additional verification passed.

- **216/216** gate observations.
- All applicable dry-row cross-arm checks.
- **2/2** canonical cross-resolution training cosines.
- **5/5** bit-exact reconstructed summaries.
- **3/3** bit-exact Holm families containing `11 / 11 / 7` contrasts.
- **120/120** independent brute-force signed-rank comparisons, including ties and uncertainty filtering.
- Independent Holm adjustment reconstruction.
- Exact locked configuration and embedding metadata.
- Zero sentence and retained-token overlaps across all six split pairs.
- Zero unseen-law vocabulary leaks.
- `16/16` unique order and unordered donor narrative pairs.

**Isolation qualification.** Protected schedules and prose were replaced in memory before experimental execution and synthetic verdict testing. The protected corpus digest and split properties were independently verified statically. After restoring that digest for comparison and excluding elapsed time, every archived family output matched exactly.

No protected prose was experimentally evaluated.

---

## 5. Provenance, purity and custody

| Check | Result |
|---|---:|
| Supplied artifact SHA-256 pins | 5/5 matched before and after |
| Archived receipt/sidecar pairs | 14/14 verified |
| Archived R1–R11 reviews | 11/11 present |
| Ordered seed manifest | 100 distinct entries, zero overlap |
| Protected existing `zero_nn/` edits | 0 |
| Banned imports | 0 |
| Bare assertions | 0 |
| Banned sensor selectors | 0 |
| Local workstation-path leaks | 0 |
| Normal Python pytest | 10 passed, 1 deselected |
| Optimized Python pytest | 10 passed, 1 deselected |

Both pytest modes disabled bytecode generation, pytest cache writes and automatic third-party plugin loading. The prohibited CLI test was deselected. Its early rejection guard was verified statically.

The generic workstation-path detection strings in the driver's own leak checker were excluded from leak counts.

Execution environment — Python `3.11.2`, NumPy `2.3.5`.

**HEAD**

`f0a7a513443da6d21be7ee4052478baed5e5a8fa`

**Sensor SHA-256**

`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Driver SHA-256**

`1e41414a5368a562aff5424330bb4ac2bf541c91daf03c9343c4842400a066d8`

**Dry receipt SHA-256**

`4423e15b7d7ac3ea752651bb3109c1a446c39aca518e11ffda29ee8711d3b318`

**Independently reconstructed seed-manifest SHA-256**

`2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50`

**Independently reconstructed pre-run bundle SHA-256**

`1d3a6ad7aee6224c599cb73c5d434690ade9694742e23efbaefe2bf4260f3f11`

All supplied pins match. The four core files remain untracked at the supplied base HEAD. Clean-commit and HEAD-blob custody remain outstanding as expected before locking.

---

## 6. Final disposition

**BLOCK — 2 P0, 5 P1.**

Preserve the unchanged sensor and all archived evidence. Correct the two verdict-changing integrity bypasses, four physical-evidence false rejections, and positive-pivot Schur bypass. Lock independent regression tests for all seven findings before fresh clearance review.

The audit was strictly read-only. No confirmatory benchmark, protected experimental seed, or held-out confirmatory passage was experimentally evaluated.
