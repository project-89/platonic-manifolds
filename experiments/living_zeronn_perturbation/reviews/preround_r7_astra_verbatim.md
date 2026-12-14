# Verbatim Cold-Start Pre-Run Clearance Audit — Round 7 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R7) of Gram-closed v7 package (`living_zeronn_perturbation_v7`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5 & R6)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: e3a7f12a176e15bba820d49aeff4bf2863aff4425e55efa7497d8518301b8979`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: 6537c5ab8a53254b1a2776122456c7977f948ea818815d508414ff5715f3f2c7`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: 5fdc65d423bf4ad6d5160b8a01dbbeb2bd585d2610f9b2a55e131a8217b56a64`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T030701Z_7910857473b3.json` (`sha256: 72b89a4b7523ec0d5c30b3d3402b9b404dbcbe05d34d98f957a17006ab1d4028`)
  - `pre_run_bundle_sha256: 7910857473b3ea9bdf308a0210fef84738ae93b7857f2d78aa7e8cd00553bf43`
- **Verdict:** **BLOCK — 4 P0, 5 P1, 1 P2.** (Remediated in v8 root-closed architecture; preserved permanently below verbatim.)

---

# R7 pre-run clearance audit — BLOCK

**Verdict — 4 P0, 5 P1, 1 P2.**  
**Epistemic tier — PRELIMINARY / EXPLORATORY.**  
**Locked confirmatory execution is not cleared.**

## Story Emerging from the Data

The v7 reconstruction architecture successfully rejects the original R6 counterexamples at their original scales. All 182 genuine dry-run arm records validate, and all six dry seeds replay bit-for-bit.

Four independently reproduced attacks still manufacture favorable hypothesis verdicts. The underlying problem is that numerical tolerances in physical evidence validation remain substantially larger than the differences accepted as statistical evidence. The noisy classifier also accepts mathematically impossible accuracies.

I found no corresponding corruption in the genuine dry-run receipt. These findings concern evidence validation and the favorable synthetic fixture.

## 1. Blocking findings

Source references throughout this report are repository-relative.

- **E** — `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`
- **S** — `zero_nn/living_perturbation_sensor.py`
- **T** — `tests/test_living_perturbation_sensor.py`
- **P** — `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md`

All attacks used the synthetic fixture and reconstruction helper from T:454–845, with regenerated summaries and Holm contrasts.

### P0-1 — One-ULP gate manipulation changes H1a

**E:2859–2869, 2946–2954, 3450–3458, 3792–3799.**

The matrix-power boundary check only guards reported **open** gates. A falsely closed frozen-control gate survives.

For the first coarse F1 `frozen_norm_matched_K.gate_ab`, set `noise_power = nextafter(G4[0,0]/4, 0)` and synchronize masses, ratios and Boolean aliases.

| Reported current power | Canonical power | Verdict |
|---|---|---|
| `0.09022499999999997` | `0.09022499999999997` | 7/8 |
| `0.09022499999999996` | `0.09022499999999997` | **8/8** |

Both passed integrity.

I independently reproduced the converse attack on living cue gates. Setting cue power exactly at the canonical threshold yielded 7/8. Increasing it by one ULP yielded **8/8**.

**Required fix:** Reconstruct both open and closed gate decisions from canonical matrix and cue powers, including the strict threshold comparison.

### P0-2 — Centered-Gram tolerance manufactures H2c and H3

**E:3142–3147, 3251–3275, 3296–3308, 3883, 3914. P:100–102.**

Across every F2 and F3 donor row, I copied `living_frontier_ro` into `living_flat_matched_ro`, creating exact ties. I then multiplied only the flat `G_cd` by `0.9999999999` and rescaled its three centered distances by the square root of that factor. `G8` remained identical.

| Flat centered-Gram multiplier | F2 Holm p | Verdict |
|---|---:|---|
| `1.0` | `1.0` | 6/8 |
| `0.9999999999` | `1.311302185e-6` | **8/8** |

The manufactured F2 mean difference was `3.157107908e-11`. Integrity accepted both bundles.

**Required fix:** Prevent discrepancies permitted by the `G8`/`G_cd` consistency tolerance from becoming directional evidence. Preserve independently computed centered geometry while explicitly accounting for its numerical uncertainty.

### P0-3 — Rescaled singular Gram manufactures H2b

**E:2757–2776, 3205–3220, 3225–3232, 3876.**

The original R6 singular attack rejects at unit scale. It succeeds after scaling all representation vectors by `s = 0.125`.

Use the following geometry, with `J` the all-ones matrix and `H` the four-way centering matrix.

```python
C = 0.5*J + delta*I
G8 = s**2 * np.block([[J, C.T], [C, I]])
Gcd = np.zeros((8, 8))
Gcd[4:, 4:] = s**2 * H
```

Apply it across F2 `dyn_sym_clr_only`, with the frozen comparator using `delta=0`.

| Scale | Delta | Integrity | Verdict |
|---:|---:|---|---:|
| 1 | `5e-14` | Rejected | 0/8 |
| 0.125 | 0 | Accepted | 7/8 |
| 0.125 | `5e-14` | Accepted | **8/8** |

The favorable Holm p was `1.311302185e-6`.

**ALGEBRAIC IDENTITY.** Identical prototypes must yield identical inner products against every evaluation. The absolute `1e-15 * max(1, ...)` slack defeats this invariant after rescaling.

**Required fix:** Enforce scale-invariant null-space and identical-prototype consistency, including normalized classification scores.

### P0-4 — Impossible noisy accuracy earns H2a

**E:871–897, 3222–3244, 3298–3300, 3855–3863.**

I constructed eight F2 living worlds with identical prototype and evaluation lists `[B0, B0, B2, B3]`, using the fixture's orthonormal skew basis. Reassigned controls used genuine derangements.

The first two prototypes are identical. Under the registered strict-winner classifier, neither can ever win its own class, regardless of additive evaluation noise. Maximum possible noisy accuracy is therefore `0.5`.

I held the other 16 living worlds at fixed accuracy `0.75`.

| Supplied accuracy on eight worlds | Overall fixed accuracy | Verdict |
|---:|---:|---:|
| 0.5 | 0.666667 | 7/8 |
| 1.0 | 0.833333 | **8/8** |

Clean accuracy remained `0.833333`. Both bundles passed integrity.

The same weakness permits `rel_noisy_acc = fixed_noisy_acc = 1` on the fixture's all-identical `trans_matched_null` prototypes.

**Required fix:** Preserve noisy classification evidence and reconstruct both noisy accuracies. At minimum, enforce the strict-winner feasibility ceiling for duplicate prototypes.

## 2. Additional blockers

| ID | Reproduced finding | References |
|---|---|---|
| **P1-1** | Joint matrix/cue trajectory inconsistency. Retaining matrix ratio `8` while changing cue ratio to `6` earns **8/8**. A constant matrix trajectory necessarily produces a constant cue trajectory. | S:1709–1733. E:2834–2850 |
| **P1-2** | Reassignment validation loses scale invariance. Scaling the first F2 living and flat representations by `1e-5`, then copying the living record unchanged into `donor_reassigned_null`, earns **8/8**. Unit-scale identity reassignment rejects. | E:3499–3514 |
| **P1-3** | Replace every F1/F3 order and F2/F3 donor `static_gram_ZZt` representation with zero matrices using production scorers. Integrity accepts **8/8** despite every corresponding `Z` having squared norm 24. | S:1677–1680. E:3553–3565, 3589–3597, 3622–3629, 3650–3655 |
| **P1-4** | Set both paired F3 onset `max_heldout_third_site_err` values to `1e6`, retaining four valid multiview probes. Integrity accepts **8/8** despite the sensor's locked `1e-3` CV threshold. Paired exposure mass `1e6` also passes despite the physical upper bound of 96. | S:510, 729–735, 1457–1469, 1724–1726. E:3013–3020, 3437–3448 |
| **P1-5** | The favorable fixture violates shared training-history identity on **64/64** synthetic order rows. `permuted_chance_null` and `permuted_shared_order` use identical first-replicate inputs in production. Their synthetic training differences are `0.08` versus `0.03` in F1 and `0.08` versus `0.04` in F3. All six genuine dry order rows agree exactly. | E:1443–1463, 2514–2515. T:625–635, 737–745 |

Two additional necessary algebraic checks follow directly from the sensor construction.

- **Joint trajectory variance:** `8*cue_noise - cue_current <= 0.5*(8*noise - current)`.
- **Static endpoint Gram:** For 24 unit anchors in dimension 12, `48 <= ||ZZᵀ||²_F <= 576`.

All genuine dry-run records passed these additional checks.

### P2-1 — Schur regression tests can pass for the wrong reason

**T:897–909, 923–939. E:2739–2741.**

Both positive-eigenmode regression constructions already fail the earlier full-Gram PSD check, with minimum eigenvalue approximately `-1.4`. Consequently, these tests do not independently exercise the intended Schur protection.

Direct invocation of `_validate_schur_block` correctly rejected both examples. Add targeted assertions for the actual rejection mechanism.

## 3. R6 closure assessment

| R6 finding | R7 disposition |
|---|---|
| P0-1 — Gate powers | Original attacks closed. Boundary and joint-variance attacks survive. |
| P0-2 — Sub-tolerance scores | Original attacks closed. Centered-Gram and noisy-accuracy attacks survive. |
| P0-3 — Centered separation | Million-unit fabrication closed. Small coherent Gram inconsistencies remain exploitable. |
| P1-1 — Schur modes | Original scales closed. Rescaled singular attack survives. |
| P1-2 — Synthetic fixture | All 1,104 gated scale identities now hold. Permutation-history contradiction remains. |
| P1-3 — Cross-arm consistency | Original static norm attacks closed. Scaled reassignment and static Gram attacks survive. |
| P1-4 — Multiview and shared onset | Original count and shared-onset attacks closed. Impossible CV residuals remain admissible. |

## 4. Independent verification receipts

### Genuine dry-run validation

| Family | Validated records | Replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact |
| F3 donors | 28/28 | Exact |
| **Total** | **182/182** | **Exact** |

I independently recalculated the order and donor geometry and checked all **216 gate observations**. All five reconstructed summaries and three Holm contrast families matched the receipt.

Replay used Python `3.11.2`, NumPy `2.3.5`, and exclusively dry seeds `2000–2001`, `2100–2101`, `2200–2201`. Comparison excluded only `elapsed_s`.

### Provenance and purity

- Branch `research/living-zeronn`, HEAD `f0a7a513443da6d21be7ee4052478baed5e5a8fa`.
- All five supplied SHA-256 pins matched before and after auditing.
- Ordered seed manifest, locked configuration and pre-run bundle matched independently.
- All nine archived receipt sidecars verified.
- Zero protected tracked `zero_nn/` edits, banned imports, bare asserts, banned sensor selectors or workstation-path leaks.
- Normal pytest — **10 passed, 1 deselected**.
- Optimized pytest — **10 passed, 1 deselected**.
- CLI subprocess test deliberately excluded in both modes.

**Sensor SHA-256**  
`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Dry receipt SHA-256**  
`72b89a4b7523ec0d5c30b3d3402b9b404dbcbe05d34d98f957a17006ab1d4028`

**Pre-run bundle SHA-256**  
`7910857473b3ea9bdf308a0210fef84738ae93b7857f2d78aa7e8cd00553bf43`

The package remains untracked at the supplied base HEAD, consistent with its pre-run review state. The clean-commit safeguard must also be satisfied before execution.

## Final disposition

**BLOCK — 4 P0, 5 P1, 1 P2.**

Preserve the unchanged physical sensor and existing receipts. Remediate the verdict engine and fixture, lock the demonstrated counterexamples as regressions, and obtain a fresh R8 clearance before confirmatory execution.

The audit remained read-only. No confirmatory benchmark or confirmatory experimental seed was executed.
