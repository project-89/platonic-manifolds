# Cold-Start Adversarial Pre-Run Clearance Review — Round 14 (Verbatim, Astra / gpt-6.3-astra)

> **Audit Metadata:**
> - **Reviewer:** Independent cold-start delegate (`codex / gpt-6.3-astra`, `reasoningEffort: "high"`, strictly read-only, zero confirmatory seeds/CLI/prose executed).
> - **Target Version:** `living_zeronn_perturbation_v14` (`pre_run_bundle_sha256: 6bda671ea57f12f6c20b591d38f38a3b74764a0093a5643c7b568080ea6b98b1`)
> - **Dry-Run Receipt Audited:** `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T054504Z_6bda671ea57f.json` (`sha256: 0b0bfa4a45c691955f0afdb4d458888356d17d7432a5fb3a5512d00bdb0dcca2`)
> - **Sensor Module:** `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, untouched since R5)

---

# R14 independent pre-run clearance review

**VERDICT — BLOCK · 4 P0 · 2 P1**

**Epistemic tier — PRELIMINARY / EXPLORATORY**

**Commit #1 and confirmatory execution are not cleared.**

## Story Emerging from the Data

The v14 Euclidean witnesses close the seven original R13 regression cases. The archived dry-run evidence reproduces successfully, and both Python test modes pass.

The remaining problem is numerical fidelity. The 60-digit arithmetic faithfully reconstructs the supplied coordinates, but some information has already been lost during float64 QR construction. I reproduced an H3 verdict reversal under an orthogonal coordinate permutation that leaves the exact mathematical problem unchanged.

I also manufactured three favorable H1a verdicts through inconsistent cross-arm geometry, underflow, and cross-resolution inner products. Every attack survived JSON serialization and complete canonical verdict reconstruction.

Finally, the revised donor floor preservation still aborts on a valid synthetic evaluation, and the new cue difference check rejects a mathematically valid skew contraction.

## 1. P0 findings

All driver references below are relative to `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`.

The reproductions use the synthetic fixture from `tests/test_living_perturbation_sensor.py`, lines 454–870, with replacement schedules and synthetic prose installed in memory before execution. `m` denotes the driver, `B` denotes the fixture's `skew_basis`, and `q_hat` denotes its unit probe.

Each finding was tested independently using the following reconstruction.

```python
def check():
    bundle = _build_consistent_bundle(
        r1_01, r1_005, r2, r3o, r3d
    )
    bundle = json.loads(json.dumps(bundle, allow_nan=False))
    return m.evaluate_preregistered_verdicts(
        *bundle, is_confirmatory=True
    )
```

### P0-1 — QR roundoff manufactures H3 separation under an orthogonal coordinate permutation

**Driver lines 778–958.**

Consider the exact matrices

\[
r_{1a}=x+y,\quad r_{1b}=x-y,\quad
r_{2a}=2x,\quad r_{2b}=-2x,
\]

with \(x\perp y\). Both held-out signed projections must be zero.

```python
for k in (2, 0):
    for row in r3o[:5]:
        a = row["arms"]["living_frontier_ro"]

        rep, _ = _mk_traj_order_arm(
            2e-7, .25, .1,
            is_open=True, is_f3=True,
            onset_dict=a["onset"],
        )

        x = .25 * B[1]
        y = 1e-7 * B[k]

        a.update(rep)
        a.update(m._score_order_pair(
            x+y, x-y, 2*x, -2*x
        ))

    print(a["s_ab2"], a["s_ba2"], check())
```

Exchanging `B[2]` and `B[0]` is an orthogonal change of ambient coordinates preserving the fixture's probe.

| Result | `k=2` | `k=0` |
|---|---:|---:|
| Exact AB projection | 0 | 0 |
| Exact BA projection | 0 | 0 |
| Reported AB projection | −1.05388e−11 | +2.41556e−11 |
| Reported BA projection | +3.16165e−11 | −7.24669e−11 |
| Blind separation | False | **True** |
| F3 separations | 11/16 | **16/16** |
| Universal integrity | Accepted | Accepted |
| Overall | 7/8 | **8/8** |

The initial QR operates on nearly coincident training columns. Subsequent subtraction and normalization amplify coordinate error. Increasing Decimal precision after QR cannot restore the original geometry.

**Required remediation.** Construct the training direction from the ambient difference before factorization. Independently verify the signed projections against cancellation-safe ambient arithmetic and ensure unresolved numerical uncertainty cannot determine a favorable classification.

### P0-2 — Joint cue contraction admits impossible antipodal responses and manufactures H1a

**Driver lines 3944–3979.**

The new individual and pairwise difference checks close the original zero-matrix attack. The global eigenvalue tolerance still admits a substantial violation confined to small held-out columns.

```python
x = .25 * B[1]
y = .325 * B[0]
z = 1e-8 * B[0]

for sign in (1, -1):
    for rows in (r1_01, r1_005):
        for row in rows[:3]:
            a = row["arms"]

            a["living_frontier_ro"].update(
                m._score_order_pair(x+y, x-y, z, sign*z)
            )
            a["living_cue_vec"].update(
                m._score_order_pair(
                    (x+y) @ q_hat,
                    (x-y) @ q_hat,
                    z @ q_hat,
                    z @ q_hat,
                )
            )

    print(check())
```

For `sign=-1`, the matrix responses are antipodal while their cue vectors are identical and nonzero.

The registered PSD contraction requires, for every coefficient vector \(h\),

\[
\|R_{\rm cv}h\|
\le \frac{\|R_{\rm lf}h\|}{\sqrt2}.
\]

Taking \(h=(0,0,1,1)\) gives the following measured values.

| Quantity | Observed |
|---|---:|
| Matrix sum norm | 9.0354e−41 |
| Cue sum norm | 8.16497e−9 |
| Minimum contraction eigenvalue | −1.00000e−16 |
| Universal integrity | Accepted |

| Verdict | Consistent | Contradictory |
|---|---:|---:|
| F1 block-one separations at each resolution | 9/12 | 12/12 |
| H1a | Failed | **Passed** |
| Overall | 7/8 | **8/8** |

The discrepancy exceeds the contraction bound by approximately 32 orders of magnitude.

**Required remediation.** Validate joint contraction using locally scaled, rank-aware geometry. Explicitly preserve nullspace relations, including antipodal columns. Adding a sum check alone leaves other linear combinations exposed.

### P0-3 — Squared-norm underflow bypasses the static zero-or-unit requirement and manufactures H1a

**Driver lines 894–954, 1527–1550 and 4089–4095.**

A nonzero witness column of magnitude `1e-200` has a squared norm that rounds to float64 zero. The static validator accepts that column as an exact zero.

The canonical scorer retains its nonzero direction and uses it to produce a normalized signed margin.

Minimal reproduction:

```python
z = 1e-200 * np.eye(12)[0]
a = m._score_order_pair(z, -z, z, -z)

print(a["raw_norms_sq"])
print(a["diff_norm"])
```

Observed:

```text
[0.0, 0.0, 0.0, 0.0]
2e-200
```

The following complete verdict reproduction exploits the surviving direction.

```python
u, v = np.eye(12)[0], np.eye(12)[1]

def pair(t):
    return [
        math.sqrt(1-t*t)*u + s*t*v
        for s in (1, -1)
    ]

lf = "living_frontier_ro"
sp = "static_pull_q"

for rows in (r1_01, r1_005):
    a = rows[0]["arms"]
    x, y = .25*B[1], .325*B[0]
    ts = [x+y, x-y, x, x]

    a[lf].update(m._score_order_pair(*ts))
    a["living_cue_vec"].update(
        m._score_order_pair(*(t @ q_hat for t in ts))
    )

for i, row in enumerate(r1_01[1:]):
    a = row["arms"]
    t = .95 if i == 0 else (
        a[lf]["scale_inv_order_margin"] - .01
    ) / 2
    a[sp] = m._score_order_pair(*pair(.5), *pair(t))

for eps in (0., 1e-200):
    a = r1_01[0]["arms"]
    a[sp] = m._score_order_pair(
        *(eps*t for t in pair(.5)), *pair(-.5)
    )
    print(check())
```

| Result | Exact zero | Underflow witness |
|---|---:|---:|
| Training powers | `[0,0]` | `[0,0]` |
| Training difference norm | 0 | 1.00000e−200 |
| Static scale-invariant margin | 0 | −1.00000e12 |
| Directional mean difference | −0.0105532 | +4.16667e10 |
| Adjusted p-value | 6.07967e−5 | 3.03984e−5 |
| Universal integrity | Accepted | Accepted |
| Overall | 7/8 | **8/8** |

This directly violates the registered static zero-or-unit invariant.

**Required remediation.** Check exact zero using witness coordinates themselves. Use overflow/underflow-safe vector norms for the unit branch. Reject nonzero columns whose serialized squared power has underflowed to zero wherever the registered contract requires exact-zero semantics.

### P0-4 — Additive cross-resolution Cauchy–Schwarz slack manufactures H1a

**Driver lines 1993–2002 and 4240–4252.**

The validator permits an additive `1e-30` beyond the product of nonzero training contrast norms. The cosine denominator independently floors that product at `1e-30`.

Together these permit an impossible positive inner product to eliminate a registered training-contrast reversal.

```python
for rows in (r1_01, r1_005):
    a = rows[0]["arms"]
    lf = a["living_frontier_ro"]

    rep, ts = _mk_traj_order_arm(
        1e-20, 0., .1,
        is_open=True, is_f3=False,
        onset_dict=lf["onset"],
    )
    lf.update(rep)
    a["living_cue_vec"] = m._score_order_pair(
        *(t @ q_hat for t in ts)
    )

p = lf["diff_norm"] ** 2

for ip in (0., 1e-30):
    r1_01[0].update(
        train_contrast_inner_dt01_vs_dt005=ip,
        train_contrast_cos_dt01_vs_dt005=ip/max(p, 1e-30),
    )
    print(check())
```

| Result | Zero inner product | Impossible inner product |
|---|---:|---:|
| Product of contrast norms | 1.00000e−40 | 1.00000e−40 |
| Declared inner product | 0 | 1.00000e−30 |
| Declared cosine | 0 | 1 |
| Training reversals | 1 | 0 |
| Universal integrity | Accepted | Accepted |
| Overall | 7/8 | **8/8** |

The accepted inner product exceeds its mathematical ceiling by a factor of \(10^{10}\).

**Required remediation.** Remove additive slack from the Cauchy–Schwarz bound. Compute the normalized cross-resolution comparison using safe scaling and define a conservative handling rule for contrasts below numerical resolution.

## 2. P1 findings

### P1-1 — Valid donor evaluation still aborts after permutation-dependent QR floor preservation

**Driver lines 1035–1054, 1144–1157 and 1388.**

The ambient validity masks are permutation-invariant. The constructed witness can still round back to the validity floor after the bounded correction loops.

```python
rng = np.random.default_rng(2100)

def skew():
    x = rng.standard_normal((12, 12))
    return (x - x.T) / 64

P = [skew() for _ in range(4)]
E = [skew() for _ in range(4)]

for _ in range(10):
    x = P[0] + .01 * skew()

E[0] = x * (
    math.nextafter(1e-12, math.inf) / m._safe_norm(x)
)

def score(e):
    return m._score_4way_donor_unified(
        P, e,
        rel_noise_std=.1,
        abs_noise_frob=.01,
        rng_rel=np.random.default_rng(2100*97 + 2),
        rng_abs=np.random.default_rng(2100*97 + 3),
        is_skew_matrix=True,
    )

score(E)
score(E[1:] + E[:1])
```

Execute the last two calls independently.

| Quantity | Original | Cyclic permutation |
|---|---:|---:|
| Ambient norm | 1.0000000000000002e−12 | Same |
| Witness `_safe_norm` | 1.0000000000000000e−12 | 1.0000000000000002e−12 |
| Ambient validity | True | True |
| Scoring | **TypeError** | Successful |
| Individual validation | Unreachable | Accepted |

The original ordering raises:

```text
TypeError: float() argument must be a string or a real
number, not 'NoneType'
```

The failure occurs at line 1157. The clean cosine row becomes `None` while coverage remains complete.

An independent 80-digit norm calculation confirms that the original ambient vector genuinely exceeds the floor.

**Required remediation.** Enforce the floor as a verified postcondition. Eight one-ULP multiplications of the small orthogonal component cannot guarantee movement in the rounded total norm. Ensure every ambient-valid evaluation produces usable clean coordinates under every permutation.

### P1-2 — Independent QR errors falsely reject an exact physical skew contraction

**Driver lines 3957–3966.**

The new pairwise check compares differences between independently rounded matrix and cue QR witnesses. Near-coincident columns can accumulate relative errors larger than the registered multiplicative allowance.

```python
def blade(i):
    u = np.outer(q_hat, np.eye(12)[i])
    return u - u.T

tr = [
    .25*B[1] + s*.325*B[0]
    for s in (1, -1)
]

x = .25 * blade(7)
y = (1 + 1e-10)*x + 1e-10*blade(9)

for rows in (r1_01, r1_005):
    a = rows[0]["arms"]
    a["living_frontier_ro"].update(
        m._score_order_pair(*tr, x, y)
    )
    a["living_cue_vec"].update(
        m._score_order_pair(
            *(t @ q_hat for t in [*tr, x, y])
        )
    )

print(check())
```

Every cue vector is produced directly from its corresponding skew matrix and the same unit probe.

The exact difference lies in the subspace saturating the skew contraction inequality.

| Quantity | Observed |
|---|---:|
| Ambient normalized contraction ratio | 1.0 |
| QR matrix difference norm | 1.4577379511934443e−10 |
| QR cue difference norm | 1.0307764114212875e−10 |
| QR normalized contraction ratio | 1.0000000203142203 |
| Allowed excess | 1e−12 |
| Universal integrity | **Rejected** |
| Overall | **0/8** |

The engine reports:

```text
F1.dt01[0]: living_cue_vec diff (2,3) violates skew
contraction ||dTq|| <= ||dT||/sqrt(2)
```

This is an algebraically exact synthetic skew-matrix construction. I do not claim an unmodified dry-run world produced it.

**Required remediation.** Preserve small differences accurately during coordinate construction and propagate numerical uncertainty through the contraction test. Address this jointly with P0-2 so a broader global tolerance cannot reopen the impossible-response bypass.

## 3. R13 closure assessment

All seven original regression cases passed in both interpreter modes.

| Previous finding | R14 assessment |
|---|---:|
| R13-P0-1 contradictory identical-vector powers | Closed for original attack |
| R13-P0-2 impossible held-out projection | Closed for original attack |
| R13-P1-1 noisy donor below clean floor | Original physical world 2100 case passes |
| R13-P1-2 clean/zero-noise discrepancy | Original physical world 2100 case passes |
| R13-P1-3 permutation-dependent validity | Original cases pass, broader floor guarantee remains open under R14-P1-1 |
| R13-P1-4 nonzero cue from zero matrix | Original attack rejected, joint contraction remains open under R14-P0-2 |
| R13-P1-5 asymmetric overflowing Gram | Original attack and overflow guards pass |

I additionally inserted the original R13 permutation constructions at both tested floor offsets into the complete synthetic verdict pipeline. Both passed universal integrity and the cross-arm derangement check.

## 4. Dry-run and statistical verification

| Verification | Result |
|---|---:|
| F1 coarse arm records | 46/46 |
| F1 fine arm records | 46/46 |
| F2 donor records | 32/32 |
| F3 order records | 30/30 |
| F3 donor records | 28/28 |
| **Total arm records** | **182/182** |
| Gate observations | **216/216** |
| Independent dry-world replay | **6/6** |
| Reconstructed Holm families | **11/11, 11/11, 7/7** |
| Independent brute-force signed-rank comparisons | **100/100** |
| Normal Python pytest | **10 passed, 1 deselected** |
| Optimized Python pytest | **10 passed, 1 deselected** |

The independently executed dry families matched every archived field after excluding elapsed time and the protected-corpus digest from comparison. Protected prose was replaced in memory before experimental execution.

Both pytest modes emitted two NumPy overflow warnings from the existing geodesic boundary stress test. Optimized Python additionally emitted its standard assertion warning. The benchmark tests use explicit `_expect` checks.

The CLI guard test was deselected. Static inspection confirms that the forbidden option combination aborts before seed verification, provenance collection, or family execution.

## 5. Provenance and permanent custody

All five requested SHA-256 pins match, including final re-verification following the review.

| Artifact | Verified SHA-256 |
|---|---:|
| Sensor | `73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0` |
| Tests | `ff85b8cb7a3494bcc0099b29d12e886db0142d1839ccdf9e1af58f4c63278994` |
| Preregistration | `d9a756efce31de47c8b50466b68184c61e628537ec28fa22728aca5409509a8a` |
| Driver | `af69c0b98b528935ebb676aa2b5cb10c7e6399a27404af5f2ae04a4a1daa0d93` |
| Dry receipt | `0b0bfa4a45c691955f0afdb4d458888356d17d7432a5fb3a5512d00bdb0dcca2` |

**Ordered seed manifest**

`2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50`

**Independently reconstructed pre-run bundle**

`6bda671ea57f12f6c20b591d38f38a3b74764a0093a5643c7b568080ea6b98b1`

| Custody check | Result |
|---|---:|
| Branch | `research/living-zeronn` |
| HEAD | `f0a7a513443da6d21be7ee4052478baed5e5a8fa` |
| Tracked `git diff HEAD` | 0 bytes before and after |
| Receipt/sidecar pairs | 16/16 verified |
| Prior review documents | 13/13 present and readable |
| Sensor hash continuity | Verified from v5 through v14 receipts |
| Home-directory paths in source and archival text | 0 |
| Review filesystem modifications | 0 |

Two pre-existing Git-ignored `.pyc` files contain embedded workstation paths. Consequently, a literal scan of every file including ignored bytecode is not clean. All 49 source and archival files passed the path scan. Both bytecode files were preserved unchanged.

Python execution used disabled bytecode generation, disabled pytest cache and logging, disabled third-party plugin autoloading, and a filesystem-write-denying audit hook.

No confirmatory CLI execution, confirmatory world simulation, or protected prose scoring occurred.

## 6. Final disposition

**BLOCK — 4 P0, 2 P1.**

The most consequential result is the orthogonal-coordinate H3 reversal. It demonstrates that exact producer/validator agreement can coexist with a scientifically incorrect directional decision. The static underflow and cross-resolution attacks independently establish additional verdict-changing failures.

The next revision should prioritize ambient difference preservation, scale-safe zero semantics, rank-aware joint contraction, and a verified donor normalization postcondition.

Preserve the confirmatory holdout and obtain a fresh independent review following remediation.
