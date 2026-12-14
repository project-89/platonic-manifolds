# Cold-Start Adversarial Pre-Run Clearance Review — Round 13 (Verbatim, Astra / gpt-6.3-astra)

> **Audit Metadata:**
> - **Reviewer:** Independent cold-start delegate (`codex / gpt-6.3-astra`, `reasoningEffort: "high"`, strictly read-only, zero confirmatory seeds/CLI/prose executed).
> - **Target Version:** `living_zeronn_perturbation_v13` (`pre_run_bundle_sha256: ce2ed70acc5e489f6bc9d2f7e003440c8252199247003f5cd8a525ec237af34a`)
> - **Dry-Run Receipt Audited:** `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T051213Z_ce2ed70acc5e.json` (`sha256: ebe95309857a694ef0667d9c1a0d9c4545205387b2e878e24238bad8acf5ce8d`)
> - **Sensor Module:** `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, untouched since R5)

---

# R13 independent pre-run clearance review

**VERDICT — BLOCK · 2 P0 · 5 P1**

**Epistemic tier — PRELIMINARY / EXPLORATORY**

## Story Emerging from the Data

The Euclidean donor witness successfully closes all seven original R12 findings. It removes several difficult numerical reconstruction problems and preserves the genuine zero-response and near-coincident physical cases.

The remaining weaknesses are concentrated in the order validator and donor classification boundaries. I independently manufactured favorable H1a and H3 verdicts from mathematically inconsistent order records. Both survived JSON serialization, complete summary reconstruction and universal integrity validation.

I also reproduced two scorer aborts using genuine sensor outputs from modified dry world 2100, plus a permutation-dependent validity mask in a synthetic skew-matrix construction.

**Commit #1 and confirmatory execution are not cleared.**

---

## 1. P0 findings

The following reproductions use the existing synthetic fixture in `tests/test_living_perturbation_sensor.py` at lines 454–870, with synthetic replacement schedules and prose. `m` denotes the experiment driver, and `B` denotes the fixture's `skew_basis`.

After each mutation I reconstructed the complete bundle and performed a JSON round trip.

```python
bundle = _build_consistent_bundle(
    r1_01, r1_005, r2, r3o, r3d
)
bundle = json.loads(json.dumps(bundle, allow_nan=False))
v = m.evaluate_preregistered_verdicts(
    *bundle, is_confirmatory=True
)
```

### P0-1 — Identical training vectors can carry contradictory gate powers and manufacture H1a

**Driver lines 3328–3349.**

When the training contrast is exactly zero, the two training vectors must be identical. Their squared norms must consequently agree exactly.

The validator permits a nonzero discrepancy through its globally scaled diagonal tolerance, then takes the independently supplied second squared norm as canonical gate power.

```python
a = r1_01[0]["arms"]["frozen_dormant_K"]

x = np.zeros((12, 12))
x[10, 11] = 0.125
x[11, 10] = -0.125

a.update(m._score_order_pair(x, x, x, x))

g = _gate_from_trajectory(
    x, osc_orth=0, cue_exposure=0.2
)
g.update(
    noise_power=0.015625,
    power_noise_ratio=2.0,
    matrix_gate_open=False,
)
a.update(
    gate_ab=g,
    gate_ba=g.copy(),
    mass_ab=g["transient_mass"],
    mass_ba=g["transient_mass"],
    ratio_ab=2.0,
    cue_ratio_ab=0.0,
    cue_exposure_ab=0.2,
)

cut = 0.03125 - 2e-15

for p in (0.03125, cut):
    a["raw_norms_sq"][1] = p
    a["gate_ba"].update(
        current_power=p,
        noise_power=cut / 4,
        power_noise_ratio=4 * p / cut,
        matrix_gate_open=p > cut,
    )
    a["matrix_gate_ba"] = p > cut
    # Rebuild and evaluate.
```

| Result | Consistent | Contradictory |
|---|---:|---:|
| Training contrast norm | 0 | 0 |
| BA matrix gate | Open | Closed |
| Universal integrity | Accepted | Accepted |
| H1a | Failed | **Passed** |
| Overall | 7/8 | **8/8** |

The attack also succeeds with `p = 0.03125 - 5e-15`.

**Required remediation.** Enforce exact equal-vector norm identities whenever the corresponding difference has exact zero norm. Prevent tolerated discrepancies between raw powers and reconstructed Gram geometry from deciding gate thresholds.

### P0-2 — Globally scaled Cauchy–Schwarz slack manufactures H3 blind separation

**Driver lines 3328–3333 and 3486–3510.**

The raw-vector Cauchy–Schwarz check adds `1e-13 * g4_sc`, irrespective of the magnitudes of the two vectors being compared. This admits held-out projections hundreds of thousands of times larger than their declared norms permit.

```python
for eps in (1e-20, 1e-14):
    for row in r3o[:5]:
        a = row["arms"]["living_frontier_ro"]

        x = 0.25 * B[1]
        y = 0.225 * B[0]
        z = eps * B[0]

        a.update(m._score_order_pair(x+y, x-y, z, -z))
        a["raw_norms_sq"][2:] = [1e-40, 1e-40]

    # Rebuild and evaluate.
```

Observed for the contradictory construction:

```text
|M_raw[0,2]|               2.248201624865942e-15
Cauchy–Schwarz ceiling       3.363406011768427e-21
s_ab2                      +1.0022846750088218e-14
s_ba2                      -1.0022846750088218e-14
```

The two declared held-out norms are each `1e-20`. Their difference cannot have a unit-direction projection greater than `2e-20`. The accepted score difference is approximately `2.00457e-14`.

| Result | Consistent | Contradictory |
|---|---:|---:|
| F3 blind separations | 11/16 | 16/16 |
| Universal integrity | Accepted | Accepted |
| H3 | Failed | **Passed** |
| Overall | 7/8 | **8/8** |

I independently reproduced the analogous H1a bypass using three rows at each F1 resolution.

**Required remediation.** Bind the order scores to cancellation-safe raw-vector geometry. At minimum, enforce the necessary projection bound

\[
|s_{AB2}-s_{BA2}|
\le \sqrt{p_{AB2}}+\sqrt{p_{BA2}}.
\]

A direct Euclidean order witness analogous to the revised donor representation would address the broader inconsistency.

---

## 2. P1 findings

### P1-1 — Genuine noisy donor evaluations crossing the norm floor abort the benchmark

**Driver lines 909–910 and 1231–1236.**

Using the existing world-2100 construction from test lines 1389–1398, preserve the original training histories and change the shared probe.

```python
q = m._unit_vec(
    Q21[:, 5] + 0.0024444007873535164 * Q21[:, 0]
)

def readouts(ts, bridge):
    out = []
    for ds in _don21(ts):
        s = LivingZeroNNPerturbationSensor(
            Z0_2100, K0_2100, config=cfg_2100
        )
        s.stream_sequence(ds + bridge, steps_per_item=5, dt=0.1)
        o = s.probe_perturbation(q, dt=0.1, n_steps=80)
        assert o.onset_raw_token.valid
        out.append(o.bivector_integral)
    return out

P = readouts(t1_21, e1_21)
E = readouts(t2_21, e2_21)

m._score_4way_donor_unified(
    P, E, rel_noise_std=0.10, abs_noise_frob=0.01,
    rng_rel=np.random.default_rng(2100*97 + 2),
    rng_abs=np.random.default_rng(2100*97 + 3),
    is_skew_matrix=True,
)
```

All eight clean representations exceed the validity floor. All eight onsets are valid.

```text
Clean evaluation 3 norm    1.0001059682079063e-12
Relative-noise RMS basis   1.5399337760951011e-12
Noisy evaluation 3 norm    9.965361416996989e-13
```

The scorer raises:

```text
RuntimeError: Valid donor eval 3 collapsed to norm <= 1e-12 under noise
```

This is an ordinary finite Gaussian realization.

**Required remediation.** Define the registered handling of noisy norms crossing the clean validity floor. A finite, nonzero noisy vector remains mathematically normalizable. Its treatment must preserve coverage accounting without aborting the entire benchmark.

### P1-2 — Clean and zero-noise classification disagree on genuine physical endpoints

**Driver lines 950–992 and 1237–1240.**

Using the existing `_sfz21` physical endpoint helper:

```python
eps = 2.629350638017058e-6
t = list(t1_21)
t[2] = [
    m._unit_vec(x + eps * (y - x))
    for x, y in zip(t[1], t[2])
]

_sfz21(_don21(t), _don21(t), e1_21, e1_21)
```

The two replicates are identical.

| Quantity | Clean | Zero noise |
|---|---:|---:|
| Evaluation 1 correct cosine | 1.0 | 1.0 |
| Evaluation 1 rival cosine | 0.9999999999989999 | 0.999999999999 |
| Accuracy | 1.00 | 0.75 |

The independent normalization and projection paths produce a one-ULP discrepancy across the strict winner boundary.

```text
RuntimeError: Unified classifier violated zero-noise identity!
```

**Required remediation.** Use the same canonical normalized coordinate representation and arithmetic for clean and zero-noise evaluations. Preserve a meaningful independent identity verification.

### P1-3 — QR validity-floor iteration is permutation-dependent

**Driver lines 1198–1209 and 4013–4056.**

A genuine evaluation permutation can change the evaluation validity mask because the second QR factorization depends on column order.

```python
rng = np.random.default_rng(2100)

def skew():
    x = rng.standard_normal((12, 12))
    return (x - x.T) / 64

P = [skew() for _ in range(4)]
E = [skew() for _ in range(4)]
E[0] *= math.nextafter(1e-12, math.inf) / np.linalg.norm(E[0])
D = E[1:] + E[:1]

def score(e, aid):
    return m._score_4way_donor_unified(
        P, e, rel_noise_std=0.1, abs_noise_frob=0.01,
        rng_rel=np.random.default_rng(2100*97 + 2*aid),
        rng_abs=np.random.default_rng(2100*97 + 2*aid + 1),
        is_skew_matrix=True,
    )

live = score(E, 1)
reassigned = score(D, 3)
```

Observed:

```text
Original ambient norm       1.0000000000000002e-12
Original QR witness norm    1.0000000000000000e-12
Permuted QR witness norm    1.0000000000000002e-12

Original mask               [False, True, True, True]
Permuted mask               [True, True, True, True]
```

Both individual records validate successfully. The cross-arm validator rejects their genuine derangement.

**Required remediation.** Make the validity decision permutation-invariant and preserve it during coordinate construction. Deriving the reassigned clean witness directly from the frontier witness would also avoid this inconsistency.

### P1-4 — Held-out cue contraction accepts a nonzero cue from an exactly zero matrix

**Driver lines 3853–3865.**

The global eigenvalue tolerance in `_check_f1_cue_vec_link` admits an impossible held-out cue response.

```python
a = r1_01[0]["arms"]

x = 0.25 * B[1]
y = 0.325 * B[0]
z = np.zeros_like(x)

a["living_frontier_ro"].update(
    m._score_order_pair(x+y, x-y, z, z)
)
a["living_cue_vec"].update(
    m._score_order_pair(
        (x+y) @ q_hat,
        (x-y) @ q_hat,
        1e-7 * np.eye(12)[9],
        np.zeros(12),
    )
)
r1_005[0]["arms"] = copy.deepcopy(a)
```

After reconstruction:

```text
Held-out matrix power         0.0
Held-out cue-vector power     9.999999999999998e-15
Minimum contraction eigenvalue −5.99633506e-15
Universal integrity           Accepted
Overall                       8/8
```

Increasing the cue amplitude to `1e-6` correctly produces rejection.

For every matrix $T$, $T=0$ implies $Tq=0$ exactly. The serialized raw norms already provide the information needed to enforce this identity.

**Required remediation.** Enforce the individual raw-power contraction for all four probes, including exact zero preservation, alongside the existing joint PSD check.

### P1-5 — Overflow disables the registered per-entry Gram symmetry guard

**Driver lines 3071–3080.**

The implementation computes `sqrt(diag[a] * diag[b])`. The intermediate product can overflow despite both diagonal entries and the mathematically correct bound remaining finite.

```python
a, _ = _mk_traj_order_arm(
    1e80, 1e80, 1e80,
    is_open=True, is_f3=False,
    onset_dict=_mk_onset(),
)
r1_01[0]["arms"]["dyn_no_meta"] = a

G = a["order_diff_gram_4x4"]
G[0][1] += 2e159
G[1][0] -= 2e159
```

The resulting asymmetric entries are approximately `7e159` and `3e159`. Their discrepancy exceeds the registered symmetry tolerance by more than twelve orders of magnitude.

The validator accepts the complete JSON-round-tripped bundle with **8/8**.

This is a synthetic finite-number stress case. I make no claim that the physical simulator ordinarily emits such magnitudes.

**Required remediation.** Compute the scale using separately evaluated square roots, guard finite intermediate results, and use overflow-safe symmetrization. The donor symmetrization at line 944 also emitted an overflow warning during the existing stress regression.

---

## 3. R12 closure assessment

| Previous finding | R13 assessment |
|---|---|
| R12-P0-1 shared training history | Closed. Contradictory training Gram blocks rejected. |
| R12-P0-2 duplicate noisy cosine | Closed. Forged derived cosines rejected. |
| R12-P1-1 zero donor readouts | Closed across all three original coverage combinations. |
| R12-P1-2 asymmetric convergence | Closed across tested decades through `1e-12`. |
| R12-P1-3 combined near-coincidence | Closed at the original prototype and replicate interpolation settings. |
| R12-P1-4 identical prototypes | Closed. Exact zero centered separation preserved. |
| R12-P1-5 skipped positive Schur mode | Closed. The original forged payload is rejected by witness reconstruction. |

**All seven original regression groups pass.** I additionally verified 22 physical asymmetric-convergence and identical-prototype cases spanning `1e-2` through `1e-12`.

---

## 4. Dry-run and statistical verification

| Verification | Result |
|---|---:|
| F1 coarse arm records | 46/46 |
| F1 fine arm records | 46/46 |
| F2 donor records | 32/32 |
| F3 order records | 30/30 |
| F3 donor records | 28/28 |
| Total validated records | **182/182** |
| Gate observations | **216/216** |
| Dry replay worlds | **6/6** |
| Reconstructed Holm families | **11/11, 11/11, 7/7** |
| Independent brute-force signed-rank comparisons | **100/100** |
| Normal Python pytest | **10 passed, 1 deselected** |
| Optimized Python pytest | **10 passed, 1 deselected** |

The independent production-family replay matched every archived family field after excluding elapsed time and restoring the archived protected-corpus digest solely for comparison.

The CLI guard test was deselected. Its early rejection behavior was verified statically. Both pytest modes disabled bytecode generation, cache writes, logging and third-party plugin autoloading. A Python audit hook blocked filesystem writes.

Protected schedules and passages were replaced in memory before experimental or synthetic verdict execution. No confirmatory world or protected prose was experimentally evaluated.

---

## 5. Provenance and permanent custody

| Artifact | Verified SHA-256 |
|---|---|
| Sensor | `73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0` |
| Tests | `aba12033e025469c79e3cdf9f8fa3089c1ac6064a15dafa4eaef9262846e8bb7` |
| Preregistration | `96cebe4aef71b7f5c5eea7dc73fb1a35b1fb80d9109f9d3e1e23761bb0acc684` |
| Driver | `6d8b00ad9f533fce54fc8da142be9d955b333274d810fc98bf737ea0a33b8646` |
| Dry receipt | `ebe95309857a694ef0667d9c1a0d9c4545205387b2e878e24238bad8acf5ce8d` |

**Ordered seed manifest**

`2c9221e760f1b84024e21bb00e41f0b831fb1b38f8202a87d880f9b0a6fbda50`

**Reconstructed pre-run bundle**

`ce2ed70acc5e489f6bc9d2f7e003440c8252199247003f5cd8a525ec237af34a`

| Custody check | Result |
|---|---|
| Branch | `research/living-zeronn` |
| HEAD | `f0a7a513443da6d21be7ee4052478baed5e5a8fa` |
| Tracked `git diff HEAD` | 0 bytes before and after |
| Receipt/sidecar pairs | 15/15 verified |
| Prior review documents | 12/12 present and readable |
| Home-directory paths in source and archival text | 0 |
| Review filesystem modifications | 0 |

Two pre-existing, Git-ignored `.pyc` files contain embedded workstation paths. They are outside the source and archival artifacts. I preserved them unchanged.

## 6. Final disposition

**BLOCK — 2 P0, 5 P1.**

The donor witness architecture represents genuine progress. The immediate priorities are cancellation-safe order geometry, exact zero and equal-vector consistency, and deterministic donor classification at numerical boundaries.

The two independently reproduced verdict-changing bypasses alone prevent clearance. All findings remain within serialized mathematical validation or demonstrated numerical reliability. None requires reconstructing the ODE trajectory or predicting a Gaussian draw from a receipt.

**Preserve the confirmatory holdout and obtain a fresh R14 review after remediation.**
