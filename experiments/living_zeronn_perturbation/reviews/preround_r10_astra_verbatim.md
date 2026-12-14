# Verbatim Cold-Start Pre-Run Clearance Audit — Round 10 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R10) of v10 package (`living_zeronn_perturbation_v10`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5–R9)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: 7c1d73bac43cb205e77721a898941afe32e063df515ea5a8e61f2c2f9b8751d3`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: 1b646b6dfc35643292b08681e83e14ec6665bb6d9876421bd8a7e0b663ef562b`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: ab7c9a0beb7d90bff5418d2bf695664e0ba68cefaf8c7543c8fcc82ca987ce40`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T035836Z_492f43b64c9c.json` (`sha256: e82f7499360dc9682e4a98ca00cb3ab899ee4f62a9c02426c30e8d96dd57c011`)
  - `pre_run_bundle_sha256: 492f43b64c9cd7987dfc46430d54dc84efa289cfa91823786201d02c16b52908`
- **Verdict:** **BLOCK — 2 P0, 5 P1.** (Remediated in v11; preserved permanently below verbatim.)

---

# R10 pre-run clearance audit — BLOCK

**Verdict: 2 P0, 5 P1.**  
**Epistemic tier: PRELIMINARY / EXPLORATORY.**

The v10 package is **not cleared** for locked confirmatory execution.

## Story Emerging from the Data

The genuine dry-run evidence is internally consistent. All 182 arm records validated, all six experimental seeds reproduced their outputs bit-for-bit, and all eleven original R9 regression cases passed at their reported settings.

Two stronger counterexamples still manufacture favorable hypothesis verdicts. The validator accepts contradictory zero-norm representations and can bypass high-precision Schur verification through an ill-conditioned positive eigenmode. I also reproduced two false rejections using actual trajectories from the unchanged physical sensor.

These findings fall within the explicitly registered §4 invariants and valid-evidence requirements. None relies on an unenumerated higher-order simulator-image inequality.

## 1. Blocking findings

All line references below refer to the supplied v10 experiment driver, relative to `wt-living-zeronn`.

### P0-1 — Contradictory zero-norm evidence manufactures H1a

**Lines 3212–3228, 3292–3295, 4003–4009.**

The validator applies an additive tolerance when reconciling `raw_norms_sq` with the reconstructed Gram diagonal. Consequently, a representation can declare an exactly zero norm while retaining nonzero inner products that influence classification.

Using the R9 unit-vector construction, I independently obtained the following results across the 24 synthetic coarse worlds.

| Held-out scale | Declared held-out squared norms | Order margin | Verdict |
|---|---|---:|---:|
| 1 | `[1,1]` | 1.9899748742 | 7/8 |
| 1e-6 | `[0,0]` | 1.9899748742e-6 | **8/8** |
| 1e-8 | `[0,0]` | 1.9899748603e-8 | **8/8** |

Every construction passed integrity.

The same defect reopens R9-P1-1. An invalid held-out probe with physical norm `2e-8` initially failed validation. Changing only its serialized squared norm from `4e-16` to `0.0` restored **8/8**, despite a reconstructed inner product of `5.99999999684e-9` with the training representation.

**Required fix:** Enforce zero-vector consistency across the complete reconstructed raw Gram row and column, with cancellation-aware numerical bounds. Prevent contradictory zero flags from contributing to canonical scores.

### P0-2 — Ill-conditioned Schur verification manufactures H2a

**Lines 2975–3027, 3578–3597.**

The Decimal fallback runs only when the floating-point estimate already exceeds `1 - 1e-9`. An inaccurate underestimate can bypass that fallback entirely.

I constructed four prototypes from the test suite's orthonormal skew basis.

```python
P = [
    B[i] - sum(B[:4]) / 4 + 1e-5 * B[4]
    for i in range(4)
]
E = [
    p + 0.005 * (i + 1) * B[5]
    for i, p in enumerate(P)
]
```

The prototype correlation matrix has diagonal `1.0` and common off-diagonal `−0.3333333331555556`.

The first forged noisy cosine row was:

```text
[1.1518209712710966e-05,
 1.1633391809838075e-05,
 1.1518209712710966e-05,
 1.1518209712710966e-05]
```

The remaining rows cyclically rotate the winning coordinate.

| Quantity | Independent result |
|---|---:|
| Smallest eigenvalue | 5.3333337746e-10 |
| Float64 Schur estimate | 0.9999998918331794 |
| Exact rational quadratic form | **1.0000001** |
| Driver's Decimal quadratic form | **1.0000001** |
| Registered maximum | 1.0000000000001 |
| Validator | Accepted |

Replacing the synthetic `frozen_sym_chiral` fixed-noise rows across all 24 worlds produced the following complete verdict flip.

| Evidence | Fixed-noise accuracy | Integrity | Verdict |
|---|---:|---|---:|
| Genuine scorer output | 1.0 | Accepted | 7/8 |
| Infeasible cosine rows | 0.0 | Accepted | **8/8** |

**Required fix:** Use condition-aware numerical error bounds or unconditional high-precision verification for sufficiently ill-conditioned positive-definite blocks. The current proximity trigger is insufficient.

## 2. Additional blockers

| ID | Independently reproduced finding | Driver lines |
|---|---|---|
| **P1-1** | Physically valid near-coincident donor replicates are rejected because cancellation in the `G8` centered-distance reconstruction exceeds the fixed tolerance. | 812–841, 3649–3650 |
| **P1-2** | Physically distinct, nearly coincident donor prototypes are rejected because a small positive eigenmode is treated as an exact null direction. | 3017–3020 |
| **P1-3** | Donor `trans_matched_null` accepts nonidentical `G8` entries despite the registered bit-zero identity requirement. A `2.0122792321e-16` diagonal discrepancy passed **8/8** with zero `Gcd`. | 3976–3984 |
| **P1-4** | F3 metadata and token equality use Python dictionary equality, allowing Boolean-for-integer and float-for-integer substitutions. Each independently passed **8/8**, violating the explicit strict-count contract. | 3844–3854 |
| **P1-5** | Gate validation accepts `cue_exposure_mass=96.0000000005` and separately accepts `P_cur=1e-32`, `M=1e-18`, despite `P_cur/M²=10,000`. Both passed **8/8**. | 3081, 3103–3110, 3128 |

### Physical false-rejection reproduction

For P1-1 and P1-2, I regenerated dry world `2100` using the actual birth solver, living sensor, donor permutations, registered streaming settings and production scoring function. The unmodified baseline reproduced the archived `static_full_Z` arm exactly.

I then supplied synthetic, closely spaced input streams to the same physical sensor.

**P1-1 — Near-coincident replicates**

For each input pair, I used `normalize(x + ε(y − x))` for the second replicate.

| ε | Centered-distance reconstruction discrepancy | Result |
|---|---:|---|
| 1e-5 | 5.2380e-12 | Accepted |
| 1e-6 | 1.2259e-9 | Rejected |
| 1e-7 | 2.6288e-8 | Rejected |

**P1-2 — Near-coincident prototypes**

Bringing the third token group toward the second by the same normalized interpolation produced a genuine sensor trajectory rejected with:

```text
static_full_Z.schur_proto: row 0 violates null-space consistency
(|y|=1.054e-09 at lam=1.058e-15)
```

Neither reproduction required forged Gram matrices. Both arose directly from production sensor outputs.

## 3. Independent R9 closure assessment

| R9 finding | Original regression | R10 disposition |
|---|---|---|
| P0-1 — Joint Minkowski mass | Impossible `0.145` rejected, feasible `0.1608311744` accepted | Closed at original setting |
| P0-2 — Contradictory static endpoints | Cyclic Hadamard substitution rejected | Closed |
| P0-3 — Non-unit static pulls | Original `1e-5` rejected | **Reopened by P0-1** |
| P0-4 — Zero training cosine | Forged `1.0` rejected against canonical zero | Closed |
| P0-5 — Schur coordinate shrinkage | Original boundary accepted and perturbations rejected | **Reopened by P0-2** |
| P0-6 — Directional Wilcoxon ties | Filtered median exactly zero, 11 nonzero ranks, favorable direction false | Closed |
| P1-1 — Invalid held-out onset | Original `2e-8` representation rejected | **Reopened by P0-1** |
| P1-2 — Matched-null identity | Original `8e-13` order discrepancy rejected | Donor variant remains |
| P1-3 — Exposure and cap bounds | All three original attacks rejected | General gate-bound gaps remain |
| P1-4 — Corpus and manifold binding | Forged vocabulary and billion-token bridge rejected | Strict-type gap remains |
| P1-5 — Orthogonal rank-one Grams | Positive regression accepted, scope wording revised | Original case closed |

**All 11 original regression cases pass.** The remaining findings prevent full clearance.

## 4. Genuine dry-run verification

| Family | Validated arms | Experimental replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **6/6 seeds** |

Additional checks passed:

- **5/5** bit-exact canonical summaries.
- **3/3** bit-exact Holm families containing `11 / 11 / 7` contrasts.
- **216/216** gate observations.
- **68/68** additional cross-arm checks.
- **2/2** canonical cross-resolution training cosines.
- Exact locked configuration and reconstructed `prose_manifold_meta`.

Execution used Python `3.11.2` and NumPy `2.3.5`.

**Isolation qualification:** The dry F3 builder accesses protected prose for metadata checks. I substituted synthetic prose before module execution. The only resulting replay difference, excluding timing, was the protected corpus digest. I independently verified that digest through static byte-level canonicalization without evaluating the protected passages. All experimental outputs matched exactly.

## 5. Provenance and purity

| Check | Result |
|---|---|
| Supplied artifact SHA-256 pins | 5/5 matched |
| Archived receipt/sidecar pairs | 12/12 verified |
| Archived R9 review | Present |
| Protected tracked `zero_nn/` edits | 0 |
| Banned imports | 0 |
| Bare assertions | 0 |
| Banned sensor selectors | 0 |
| Workstation-path leaks | 0 |
| Normal Python pytest | 10 passed, 1 deselected |
| Optimized Python pytest | 10 passed, 1 deselected |

Both pytest modes used isolated substitute schedules and prose. The subprocess CLI test was deselected because it explicitly invokes the prohibited flag. Its early rejection guard was verified statically.

**HEAD**

`f0a7a513443da6d21be7ee4052478baed5e5a8fa`

**Sensor SHA-256**

`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Dry receipt SHA-256**

`e82f7499360dc9682e4a98ca00cb3ab899ee4f62a9c02426c30e8d96dd57c011`

**Pre-run bundle SHA-256**

`492f43b64c9cd7987dfc46430d54dc84efa289cfa91823786201d02c16b52908`

The bundle matched when reconstructed using the receipt's stored seed-manifest digest. Protected schedules were excluded from execution.

The package remains untracked at the supplied base HEAD. The clean-commit and HEAD-blob requirements remain outstanding, as expected at this stage.

## Final disposition

**BLOCK — 2 P0, 5 P1.**

Preserve the physical sensor and all archived evidence. Remediate the contradictory zero-norm handling, Schur verification, valid-evidence false rejections and remaining explicit integrity checks before fresh clearance.

The audit was strictly read-only. No confirmatory benchmark, protected experimental seed or held-out confirmatory passage was evaluated.
