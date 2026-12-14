# Verbatim Cold-Start Pre-Run Clearance Audit — Round 11 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R11) of v11 package (`living_zeronn_perturbation_v11`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5–R10)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: e8f918b66181b3862ac3f19ef4eadd241652b8db0f0a21eaea0389c346b290ca`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: a5931b032fd5b287e2cb44da5969a3429d78abaa308036f93d9e709444eccfc0`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: 2b22a36b88c12f65c304073e36a0e1f42be123137b59bb76bcb492b1bcbfe6b0`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T042157Z_bafe4c1d0547.json` (`sha256: 95d1f1471e2644271d45db9c778e57b3a504d2f46266d8bacd9018b597448629`)
  - `pre_run_bundle_sha256: bafe4c1d0547b816c2dc1cb9375bb4197f6db4f5751cdb3888f3afa21b126933`
- **Verdict:** **BLOCK — 1 P0, 4 P1.** (Remediated in v12; preserved permanently below verbatim.)

---

# Story Emerging from the Data

The v11 sensor produces reproducible dry-run evidence, and all seven original R10 regression cases now pass. However, the validator still accepts a mathematically impossible Gram matrix that changes H1a from failure to success. I also independently reproduced three false rejections using genuine trajectories from the unchanged physical sensor.

The underlying problem is numerical representation. A zero-length vector can acquire a nonzero inner product during Gram symmetrization, while genuine small differences between physical states can disappear through floating-point cancellation.

**R11 VERDICT — BLOCK · 1 P0 · 4 P1**

**Epistemic tier — PRELIMINARY / EXPLORATORY**

The v11 package is **not cleared for locked confirmatory execution**.

All findings below concern explicitly registered §4 invariants or genuine physical sensor reliability. None introduces additional higher-order simulator-image requirements.

## 1. P0 — Zero-diagonal Gram bypass manufactures H1a

**Driver lines 2991–3029, 798–808, 3508–3543.**

`_validate_psd_gram` checks only the row corresponding to an exactly zero diagonal before symmetrization. A nonzero entry in the corresponding column survives the symmetry tolerance, acquires a symmetric counterpart, and escapes normalized correlation validation because that index is excluded.

### Independently reproduced counterexample

Using the synthetic 24/24/16 test fixture, I constructed the coarse `permuted_chance_null` and matching shared-order training representations from the existing orthonormal skew basis.

```python
x = 0.40 * B1 + 0.5e-8 * B0
y = 0.40 * B1 - 0.5e-8 * B0
rec = _score_order_pair(x, y, x, y)
```

The genuine difference Gram matrix is

```text
[[0.16000000000000003, 5e-17, 0, 0],
 [5e-17,               1e-16, 0, 0],
 [0,                   0,     0, 0],
 [0,                   0,     0, 0]]
```

I changed only `G4[1][2]` to `-4e-16`, regenerated the canonical row metrics and aggregate summaries, and repeated this construction across all 24 synthetic coarse worlds.

After symmetrization, `G4[1,2] == G4[2,1] == -2e-16` despite `G4[2,2] == 0`. This violates Cauchy–Schwarz exactly.

| Result | Genuine | Forged |
|---|---:|---:|
| Permutation-control `blind_snr` | 10000 | −9999.999999999998 |
| Frontier-minus-control mean | −9994.436451 | +10005.563549 |
| Wilcoxon W+ | 0 | 300 |
| Holm-adjusted p | 1.3113021851e-6 | 1.3113021851e-6 |
| Favorable direction | False | True |
| Universal integrity | Accepted | Accepted |
| H1a | Failed | **Passed** |
| Overall verdict | 7/8 | **8/8** |

The result survived a complete JSON serialization and deserialization round trip.

**Negative control:** Moving the identical perturbation to `G4[2][1]` instead caused immediate integrity rejection and 0/8. The validator therefore treats transposed versions of the same defect differently.

A related mutation of order `trans_matched_null`, setting only `G4[0][1] = 1e-16` with zero contrast diagonal, also passed 8/8.

**Required remediation:** Enforce exact zero rows **and columns** for every zero diagonal before symmetrization. Recheck this invariant on the canonical symmetric matrix before scoring. Apply the correction uniformly to G4, G8 and Gcd.

## 2. P1 — Genuine physical evidence and registered bounds

### P1-1 — Exact-zero held-out readouts falsely rejected

**Driver lines 3333–3345.**

The `p_idx == 3` zero-vector check computes

```python
tol_3q = 1e-13 * sqrt(raw_norms_sq[q_idx]) * s01
```

For `q_idx == 3`, this becomes exactly zero. The reconstructed diagonal of `M_raw`, however, is obtained through cancellation of nonzero floating-point terms.

I regenerated dry world `2000` with the production birth solver and unchanged sensor. The original static-pull baseline reproduced the archive exactly.

For the physical stress test, I retained the original first-replicate histories, generated the second-replicate histories using the same jitter procedure in `np.eye(12)[:,3:6]`, and used the shared probe `np.eye(12)[0]`. Streaming used six steps per item, `dt=0.1`, and 80 probe steps.

All four onset observations were valid. Burg familiarity was

```text
[0.2584065143829797, 0.25840651438298057, 0.0, 0.0]
```

Both held-out bivector integrals contained exactly zero nonzero entries.

| Genuine representation | Reconstructed `M_raw[3,3]` | Validator |
|---|---:|---|
| Frontier bivector | −3.38813179e-19 | Rejected |
| Flat gain-matched bivector | +2.168e-19 | Rejected |
| Living cue vector | +3.66341750e-20 | Rejected |

The frontier squared norms were exactly

```text
[8.369394479455838e-05, 0.0017889177583796216, 0.0, 0.0]
```

**Required remediation:** Bound cancellation error using the magnitudes of the contributing Gram terms. Retain exact declared-zero projection and the independent zero-vector identities.

### P1-2 — Near-coincident physical prototypes still falsely rejected

**Driver lines 3069–3117, 3676, 3717–3719, 3731–3745.**

I regenerated dry world `2100` using the production birth, donor ordering, living sensor, streaming procedure and actual `static_full_Z` scoring noise schedules (`2100*97+8`, `2100*97+9`). The unmodified record matched the archived arm exactly.

Following the R10 prototype interpolation construction,

```python
t1_n[2] = [
    normalize(x + eps * (y - x))
    for x, y in zip(t1[1], t1[2])
]
```

I obtained the following results.

| ε | Actual prototype distance | Stored cosine | Result |
|---:|---:|---:|---|
| 1e-7 | 2.63502523e-7 | 0.9999999999999986 | Accepted |
| 5e-8 | 1.31751257e-7 | 0.9999999999999997 | Accepted |
| 4e-8 | 1.05401004e-7 | 0.9999999999999999 | Accepted |
| 3e-8 | 7.90507532e-8 | 1.0 | **Rejected** |
| 2e-8 | 5.27005014e-8 | 1.0 | **Rejected** |
| 1e-8 | 2.63502510e-8 | 1.0000000000000002 | **Rejected** |
| 0 | 0 | 1.0 | Accepted |

At `ε = 3e-8`, the genuine clean evaluation cosine difference was `8.8448404156e-10`. The validator reported

```text
static_full_Z.schur_proto: row 0 violates null-space consistency
(|y|=4.473e-10 at pivot=-1.307e-17)
```

Sixty-digit Decimal arithmetic cannot recover information already lost when the producer rounded the correlation matrix to Float64.

**Required remediation:** Preserve cancellation-safe prototype differences or equivalent sufficient precision in serialized geometry. Distinguish demonstrably identical prototypes from distinct prototypes whose normalized cosine rounds to unity. Preserve unconditional high-precision rejection of the R10 forged positive-mode example.

### P1-3 — Centered donor Gram zero-sum check falsely rejects physical histories

**Driver lines 1081–1090, 3593–3599.**

Using the same genuine `2100` baseline, I brought all four token groups toward the first group independently within each replicate, preserving the donor permutations and bridges.

```python
T_new = [
    [normalize(x + eps * (y - x)) for x, y in zip(T[0], group)]
    for group in T
]
```

The current zero-sum tolerance scales exclusively with `max(abs(Gcd))`. Direct subtraction of a common mean introduces rounding error governed in part by the original uncentered representations.

| ε | Relative maximum block-sum residual | `e_lock / scale_g8` | Result |
|---:|---:|---|---:|
| 1e-2 | 7.027e-15 | 5.270e-16 | Accepted |
| 1e-3 | 2.870e-13 | 5.764e-16 | **Rejected** |
| 1e-4 | 1.750e-12 | 6.222e-16 | **Rejected** |
| 1e-5 | 1.502e-11 | 6.039e-16 | **Rejected** |
| 1e-6 | 1.679e-10 | 5.906e-16 | **Rejected** |

Every displayed construction satisfies the registered `e_lock <= 1e-14 * scale_g8` requirement.

**Required remediation:** Construct centered vectors from cancellation-safe relative differences, or propagate the original centering error into the zero-sum check while retaining the Gram lock and uncertainty-filtered inference.

### P1-4 — Explicit onset ceilings admit out-of-range evidence

**Driver lines 3443–3446.**

Section 4 registers maximum fitted residual `5e-2` and maximum held-out third-site error `1e-3`. The driver adds an unregistered absolute `1e-12` allowance to both.

I independently mutated the first synthetic coarse `frozen_norm_matched_K` onset record and regenerated the complete summaries.

| Field | Injected value | Integrity | Verdict |
|---|---:|---|---:|
| `max_fitted_plane_ratio_residual` | 0.050000000000500006 | Accepted | 8/8 |
| `max_heldout_third_site_err` | 0.0010000000005 | Accepted | 8/8 |

Increasing either excess to `2e-12` caused integrity rejection and 0/8.

The sensor itself uses the registered threshold comparisons. These are directly serialized residuals.

**Required remediation:** Enforce the registered ceilings without the additional absolute allowance.

## 3. R10 closure assessment

| R10 finding | Independent R11 assessment | Disposition |
|---|---|---|
| P0-1 — Contradictory zero raw norms | Original `1e-6`, `1e-8`, and invalid `2e-8` regressions rejected | Original cases closed. New P0 bypass and P1-1 false rejection remain |
| P0-2 — Ill-conditioned Schur bypass | Original forged `quad = 1.0000001` rejected | Closed |
| P1-1 — Near-coincident donor replicates | Genuine `1e-6`, `1e-7`, `1e-8` cases accepted | Original cases closed. Separate centering failure in P1-3 |
| P1-2 — Small positive prototype mode | Original `1e-7`, `5e-8` cases accepted | **Reopened** at `3e-8` and below |
| P1-3 — Donor matched-null discrepancy | Original `2.0122792321e-16` discrepancy rejected | Closed |
| P1-4 — Boolean/float substitutions | All four metadata and token regressions rejected | Closed |
| P1-5 — Gate additive slack | Original exposure and tiny-power attacks rejected | Closed |

For the original near-coincident replicate construction, the independently recovered centered-distance discrepancies were `1.2258829507e-9`, `2.6288485167e-8`, and `2.4898414441e-8`, respectively. All three passed the revised propagated bound.

**All seven original regression groups pass at their specified settings.** The stronger counterexamples prevent clearance.

## 4. Genuine dry-run verification

I executed two independent in-memory dry replays using the production family functions.

| Family | Validated arm records | Replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **6/6 seeds** |

Additional verification passed.

- **216/216** gate observations.
- **68/68** cross-arm checks.
- **2/2** canonical training-contrast cosines.
- **5/5** bit-exact reconstructed summaries.
- **3/3** bit-exact Holm families containing `11 / 11 / 7` contrasts.
- **80/80** independent brute-force signed-rank comparisons, including uncertainty filtering and ties.
- Exact locked configuration and embedding metadata.
- Zero sentence and retained-token overlaps across all six split pairs.
- Zero unseen-law vocabulary leaks and `16/16` unique order and unordered donor narratives.

**Isolation qualification:** I replaced protected schedules and prose in memory before executing the driver and test fixtures. The protected corpus digest was independently verified through static canonicalization. After restoring that digest for comparison and excluding elapsed time, all archived family outputs matched exactly. Protected prose was never experimentally evaluated.

## 5. Provenance, purity and custody

| Check | Result |
|---|---|
| Supplied artifact SHA-256 pins | 5/5 matched before and after |
| Archived receipt/sidecar pairs | 13/13 verified |
| Archived R1–R10 reviews | 10/10 present |
| Ordered seed manifest | 100 distinct entries, no overlap |
| Protected existing `zero_nn/` edits | 0 |
| Banned imports | 0 |
| Bare assertions | 0 |
| Banned sensor selectors | 0 |
| Workstation-path leaks | 0 |
| Normal Python pytest | 10 passed, 1 deselected |
| Optimized Python pytest | 10 passed, 1 deselected |

Both pytest modes used synthetic substitutes, disabled bytecode generation and disabled pytest cache writes. The prohibited CLI test was deselected. Its early rejection guard was verified statically at driver lines 4688–4689.

Execution environment — Python `3.11.2`, NumPy `2.3.5`.

**HEAD**

`f0a7a513443da6d21be7ee4052478baed5e5a8fa`

**Sensor SHA-256**

`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Dry receipt SHA-256**

`95d1f1471e2644271d45db9c778e57b3a504d2f46266d8bacd9018b597448629`

**Independently reconstructed seed-manifest SHA-256**

`2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50`

**Independently reconstructed pre-run bundle SHA-256**

`bafe4c1d0547b816c2dc1cb9375bb4197f6db4f5751cdb3888f3afa21b126933`

All supplied pins match. The four core files remain untracked at the supplied base HEAD, so clean-commit and HEAD-blob custody remain outstanding as expected before locking.

## 6. Final disposition

**BLOCK — 1 P0, 4 P1.**

Preserve the unchanged sensor and all archived evidence. Correct the zero-diagonal Gram bypass, cancellation-sensitive physical evidence checks, rounded prototype identity handling, and explicit onset ceilings. Lock corresponding regression tests before fresh clearance review.

The audit was strictly read-only. No confirmatory benchmark, protected experimental seed, or held-out confirmatory passage was experimentally evaluated.
