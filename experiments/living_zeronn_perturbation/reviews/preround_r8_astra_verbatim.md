# Verbatim Cold-Start Pre-Run Clearance Audit — Round 8 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R8) of root-closed v8 package (`living_zeronn_perturbation_v8`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5–R7)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: 1fa83c5e447c7e9979f0fee71fcfd89a1a2ee0a7ff2756614d3d07e45b6e6fea`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: 563ced934f6d3f0150d49f4d7760f12402b0571dd076f480f766010f8985d175`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: 7280faeb1d778248558e2ef9c732a35d7359a299b62650b65e4a8a6333f84113`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T032401Z_0c82bf3bfcd1.json` (`sha256: 392efbd487d5837a793e07e78651791f49ecce62e6bc8d837c4c9f2ec50769b3`)
  - `pre_run_bundle_sha256: 0c82bf3bfcd1023372b23e05dfbdf3fa4efe10494ddb3ade5cecc8aa8ba48639`
- **Verdict:** **BLOCK — 6 P0, 6 P1.** (Remediated in v9; preserved permanently below verbatim.)

---

# R8 pre-run clearance audit — BLOCK

**Verdict — 6 P0, 6 P1.**  
**Epistemic tier — PRELIMINARY / EXPLORATORY.**  
**Locked confirmatory execution is not cleared.**

## Story Emerging from the Data

The v8 package closes all ten original R7 counterexamples at their reported settings. The physical sensor remains unchanged, all 182 genuine dry-run arm records validate, and all six dry seeds replay bit-for-bit.

The remaining vulnerability is the gap between numerical consistency and physical realizability. I independently manufactured favorable verdicts using impossible gate measurements, contradictory paired observations, impossible noisy classifications, invalid static-control masks, false donor reassignments, and sub-tolerance Gram perturbations.

I also found a genuine dry-run summary discrepancy that can cause the verdict engine to reject otherwise valid evidence. This is a reliability issue independent of adversarial manipulation.

## 1. Blocking findings

Source references below are repository-relative.

- **E** — `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`
- **S** — `zero_nn/living_perturbation_sensor.py`
- **T** — `tests/test_living_perturbation_sensor.py`
- **P** — `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md`

All fresh verdict attacks used the synthetic fixture and reconstruction helper from T:454–859, with regenerated summaries and Holm contrasts.

### P0-1 — Impossible gate evidence manufactures H1a

**E:2867–2890, 2933–3045. S:1830–1848.**

Construct the first coarse F1 frozen norm-matched arm with training amplitude `0.03` and common component

```python
common = sqrt((0.15 + 2e-12)**2 - 0.015**2)
```

Use a constant trajectory for `gate_ab`, with canonical current power `0.0225000000006` and power ratio `8`.

| Reported mass | Integrity | Verdict |
|---|---|---:|
| `0.150000000002` | Accepted | 7/8 |
| `0.149999999998` | Accepted | **8/8** |

The second mass violates `current_power <= transient_mass²`. The `1e-10` relative slack accepts it.

I independently reproduced another H1a flip by marking an open frozen probe's onset invalid while retaining `current_power = 0.09022499999999997` and mass `0.3003747659175117`. I synchronized onset counts, abstention reasons and decisions. Integrity accepted **8/8**.

Under the registered Burg-gated sensor, invalid onset forces zero readout weights.

**Required fix:** Enforce threshold-safe mass consistency and exact zero-readout implications for invalid onset, including both held-out representations.

### P0-2 — Shared exposure and onset discrepancies manufacture H1a and H1d

**E:280–305, 3583–3595. P:101.**

The preregistration requires exact paired observations. The validator uses approximate comparisons.

| Attack | Consistent baseline | Contradictory pair |
|---|---:|---:|
| Shared cue exposure | 7/8 | **8/8** |
| Shared raw onset cosine | 7/8 | **8/8** |

For exposure, lower the first 19 coarse living AB exposures to `1 - 5e-12` on both readouts. Then restore only the nineteenth frontier exposure to `1.0`, synchronizing its gate aliases. The frontier reaches the required 30 open cue gates.

For onset, set every coarse paired raw cosine to `0.99999 - 2e-10`, then increase only frontier values by `5e-10`.

Both contradictory bundles passed integrity.

**Required fix:** Enforce exact equality on shared observations. All genuine dry paired observations and all synthetic paired observations already satisfy exact equality.

### P0-3 — Schur tolerance admits impossible noisy winners

**E:2758–2777, 3290–3373.**

The actual Schur rejection threshold is `1 + 1e-8`, contradicting the asserted universal `<= 1e-13` tolerance.

For every F2 living row, let `G` be the prototype correlation matrix and construct

```python
V = np.eye(4) + np.roll(np.eye(4), 1, axis=1)
C = V @ G / np.sqrt(np.diag(V @ G @ V.T))[:, None]
C += delta * np.eye(4)
```

Use `C` as `fixed_noisy_cos_matrix` and synchronize accuracy.

| Delta | Fixed accuracy | Verdict |
|---|---:|---:|
| `0` | 0.00 | 7/8 |
| `2e-9` | 1.00 | **8/8** |

The favorable bundle has `diag(C G⁻¹ Cᵀ) - 1 ≈ 2.473388e-9`, violating the Euclidean Schur bound on every row.

Favorable Holm p = `1.3113021850585938e-6`.

**Required fix:** Reject infeasible noisy cosine evidence before classification. Establish a numerically justified Schur uncertainty bound that cannot manufacture strict winners.

### P0-4 — Impossible static validity masks manufacture H2a and H3

**E:836–848, 1806–1808, 2601–2603, 3200–3220.**

Construct four valid static endpoints using cyclic column shifts of two vertically stacked `12×12` identity matrices. Use identical training and evaluation endpoints, with corresponding actual `ZZᵀ` and static-pull readouts.

Every endpoint has norm `sqrt(24)`.

| Static prototype mask | Static cosine margin | Verdict |
|---|---:|---:|
| `[True, True, True, True]` | 1.0 | 6/8 |
| `[False, True, True, True]` | 0.0 | **8/8** |

The invalid mask passes integrity and erases a stronger static comparator.

The production static scorer receives no external validity masks. Its nonzero static representations must therefore be valid.

**Required fix:** Reconstruct static masks from canonical norms. Enforce complete coverage for `static_full_Z` and `static_gram_ZZt`, and norm-derived validity for `static_pull_q`.

### P0-5 — Mixed-scale identity reassignment manufactures H2a

**E:3700–3723.**

The global `1e-11 * scale` tolerance still permits incorrect assignments when prototype and evaluation norms differ substantially.

Use the fixture's orthonormal skew basis in the first four F2 worlds.

```python
P = B[:4]
E = [2e-12 * v for v in P]
V = E[1:] + E[:1]
```

Use `(P, V)` for living, `(P, E)` for the genuine reassignment, then replace reassignment with `(P, V)`.

| Reassignment | Holm p | Verdict |
|---|---:|---:|
| Genuine derangement | `0.064827323` | 7/8 |
| Identity copy | `0.0000133514` | **8/8** |

Both passed integrity. All evaluation norms exceed the registered validity threshold.

**Required fix:** Require exact permutation identity of stored Gram entries and masks, or compare locally normalized entries with threshold-safe reconstruction. Genuine dry reassignments agree exactly.

### P0-6 — Reverse centered-Gram perturbation manufactures H2c and H3

**E:3189–3203, 3374–3420.**

v8 closes the original R7 attack against `G_cd`. The converse attack against `G8` succeeds.

Construct living and flat donor representations using the fixture helper with `signal=1.8`, `common=1.2`, `rep_drift=0.08`. Start from canonical identical records.

Add `6e-14` to each flat evaluation diagonal of `G8`, leaving `G_cd` unchanged. Synchronize the reported net separation with the validator's canonical reconstruction.

| Flat evaluation diagonal increment | F2 mean advantage | Verdict |
|---|---:|---|
| `0` | 0 | 6/8 |
| `6e-14` | `1.47837298e-12` | **8/8** |

Favorable F2 Holm p = `1.3113021850585938e-6`.

The square-root reconstruction amplifies a permitted Gram discrepancy beyond the statistical zero cutoff.

**Required fix:** Propagate numerical uncertainty through centered-distance reconstruction. Require directional evidence to survive that uncertainty, or establish a single numerically stable evidence representation with independently validated consistency.

## 2. Additional blockers

| ID | Independently reproduced finding | References |
|---|---|---|
| **P1-1** | Genuine dry F3 matched-null median cosine margin is `−5.551115123125783e-17` in the receipt and `0.0` after canonical reconstruction. Repeating those two genuine null records across the synthetic F3 rows produces **0/8**, with `f3.donor_summary disagrees with per_scenario_donor rows`. | E:301, 1143–1160, 2651–2654, 3994–3995 |
| **P1-2** | An F2/F3 `static_gram_ZZt` construction using positive training matrices and their negatives as evaluations passes **8/8**. Two actual positive-semidefinite endpoint Grams cannot have negative Frobenius inner product. | E:3618–3643 |
| **P1-3** | Replacing F1 `living_cue_vec` with equal-norm training vectors and held-out vectors amplified by `100×` passes **8/8**. The held-out cue vectors violate the skew-matrix contraction bound. | E:3596–3616. S:1720–1733 |
| **P1-4** | Matched-null order arms with identical training representations but different AB2/BA2 representations pass **8/8**. Matched-null donor arms with four distinct orthonormal prototypes and identical evaluations also pass **8/8**. | E:550–598, 3911–3930, 4095–4097 |
| **P1-5** | F3 `unseen_phi_burg=0.01` with unseen exposure `95.0` passes **8/8**. The sensor imposes the stronger bound `exposure <= 96*phi_burg² = 0.0096`. Paired onset cap counts of `1,000,000,000` also pass. | S:1707–1726, 1795–1871. E:3031–3037, 3121–3125 |
| **P1-6** | The verdict engine accepts **8/8** with explicit prose metadata reporting train/confirmatory overlap and legal-word leakage, alongside negative retained-token counts. The favorable fixture omits these evidence fields entirely. Its identical constructed coarse/fine training contrasts also receive a hardcoded cosine `0.998` instead of `1.0`. | E:2131–2207, 2529–2537, 2640–2664, 3536–3575. T:655, 809–859 |

The first finding is particularly important because it occurs in the genuine dry receipt. Canonicalize rows before runner-side aggregation so the producer and validator use identical arithmetic.

## 3. Independent R7 closure assessment

| Original R7 finding | R8 disposition |
|---|---|
| P0-1 — Matrix and cue power ULP flips | Both original attacks rejected at canonical boundary checks. |
| P0-2 — `G_cd` shrinkage | Rejected independently in F2 and F3. Reverse `G8` attack survives. |
| P0-3 — Rescaled singular Gram | `s=0.125, delta=5e-14` rejected. Zero-delta baseline accepted. |
| P0-4 — Duplicate noisy accuracy | Duplicate ceiling `0.5` and all-identical ceiling `0.0` enforced. |
| P1-1 — Joint trajectory variance | Matrix ratio 8 and cue ratio 6 rejected. |
| P1-2 — Uniformly scaled identity reassignment | Original `1e-5` attack rejected. Mixed-scale attack survives. |
| P1-3 — Zero static Gram | Rejected across all five order/donor tables. |
| P1-4 — Impossible onset and exposure | Original `1e6` attacks rejected. |
| P1-5 — Shared permutation history | All 64 synthetic rows agree. Independent F1 and F3 mismatches rejected. |
| P2-1 — Direct Schur tests | Both positive modes rejected by Schur checks and singular mode rejected by null-space check. |

**All ten original counterexamples are closed at their original settings.**

## 4. Independent verification receipts

### Genuine dry-run evidence

| Family | Validated arms | Replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **Exact** |

I independently checked 216 gate observations, static bounds, donor classifications, centered geometry, paired observations and exact reassignment consistency.

- **Four of five** canonical summaries matched under the engine's comparator.
- **Three of three** Holm contrast families matched.
- Maximum genuine noisy Schur quadratic form was `0.9976594541395543`.
- All genuine paired observations agreed exactly.
- All genuine matched-null and donor-reassignment identity checks agreed exactly.

Replay used Python `3.11.2`, NumPy `2.3.5`, and exclusively dry seeds `2000–2001`, `2100–2101`, `2200–2201`. Comparison excluded only `elapsed_s`.

### Provenance and purity

- Branch `research/living-zeronn`, HEAD `f0a7a513443da6d21be7ee4052478baed5e5a8fa`.
- All five supplied SHA-256 pins matched before and after auditing.
- All ten archived receipt sidecars verified.
- Ordered seed manifest, locked configuration and pre-run bundle matched independently.
- Zero protected tracked `zero_nn/` edits, banned imports, bare asserts, banned sensor selectors or workstation-path leaks.
- Normal pytest — **10 passed, 1 deselected**.
- Optimized pytest — **10 passed, 1 deselected**.

The CLI subprocess test was deliberately excluded in both modes. Python write operations, bytecode generation and pytest caching were disabled during verification.

**Sensor SHA-256**

`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Dry receipt SHA-256**

`392efbd487d5837a793e07e78651791f49ecce62e6bc8d837c4c9f2ec50769b3`

**Pre-run bundle SHA-256**

`0c82bf3bfcd1023372b23e05dfbdf3fa4efe10494ddb3ade5cecc8aa8ba48639`

## Final disposition

**BLOCK — 6 P0, 6 P1.**

Preserve the unchanged physical sensor and archived receipts. Remediate the verdict engine, canonical aggregation and synthetic fixture. Lock the demonstrated counterexamples as regression tests and obtain fresh clearance before confirmatory execution.

The package remains untracked at the supplied base HEAD. The clean-commit safeguard remains outstanding.

The audit was strictly read-only. No confirmatory benchmark, confirmatory experimental seed or held-out confirmatory passage was experimentally evaluated.
