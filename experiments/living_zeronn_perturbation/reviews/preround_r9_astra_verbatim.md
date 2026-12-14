# Verbatim Cold-Start Pre-Run Clearance Audit — Round 9 (Astra / `gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Scope:** Strictly read-only pre-run clearance audit (R9) of unified canonical v9 package (`living_zeronn_perturbation_v9`) on branch `research/living-zeronn` (`HEAD: f0a7a513443da6d21be7ee4052478baed5e5a8fa`) prior to locked confirmatory execution.
- **Target Artifacts Audited:**
  - `zero_nn/living_perturbation_sensor.py` (`sha256: 73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`, unchanged from R5–R8)
  - `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py` (`sha256: e3c89dbb65b72fc3d058032401e74ca6e1b255bd32aea56e482c57552dfceb7b`)
  - `tests/test_living_perturbation_sensor.py` (`sha256: cf5bdcb82ac800ad8d92604665e10d3b97a613098e778f2d8fcf234e825b3562`)
  - `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md` (`sha256: 5ed4e65d469fbb9eebd4b016afef65e6a384040b330da3a7c7ccee93b0f9d009`)
  - `experiments/living_zeronn_perturbation/receipts/living_zeronn_dry_run_20261214T034301Z_a6fdd2bd55d0.json` (`sha256: 0503c45c8682dd4f109a353ce4d386f9bb783a5c7ca6b536ab03c0d2981a15b0`)
  - `pre_run_bundle_sha256: a6fdd2bd55d0fbf13052ff54d7ac6ade072818c95d1e45e2e56bc80ad8349a95`
- **Verdict:** **BLOCK — 6 P0, 5 P1.** (Remediated in v10; preserved permanently below verbatim.)

---

# R9 pre-run clearance audit — BLOCK

**Verdict — 6 P0, 5 P1.**  
**Epistemic tier — PRELIMINARY / EXPLORATORY.**  
**Locked confirmatory execution is not cleared.**

## Story Emerging from the Data

The v9 package closes all twelve original R8 counterexamples at their reported settings. The genuine dry-run evidence is internally consistent, and the producer/validator arithmetic discrepancy has been repaired.

The remaining weakness is physical realizability across related observations. I independently constructed favorable verdicts using impossible joint gate measurements, contradictory static endpoints, invalid normalized readouts, impossible cross-resolution cosines, infeasible noisy classifications, and numerical differences below the registered statistical cutoff.

The physical sensor remains unchanged. The new blockers concern the verdict engine, evidence representation, synthetic fixture and preregistration.

## 1. Blocking findings

Repository-relative source references throughout this report use the following abbreviations.

- **E** — `experiments/living_zeronn_perturbation/exp_living_zeronn_perturbation_sensor.py`
- **S** — `zero_nn/living_perturbation_sensor.py`
- **T** — `tests/test_living_perturbation_sensor.py`
- **P** — `experiments/living_zeronn_perturbation/PREREGISTRATION_LIVING_ZERONN_SENSOR.md`

All fresh verdict attacks used the synthetic fixture with isolated substitute seed schedules and substitute prose, regenerated summaries and Holm families, and the unmodified v9 verdict function.

### P0-1 — Impossible joint matrix/cue mass manufactures H1a

**E:3052–3076, 3091–3099. S:1709–1726.**

The separate matrix and cue inequalities omit a necessary joint constraint.

For skew-symmetric trajectory matrices and a unit cue, orthogonal decomposition and Minkowski imply

\[
M^2 \ge P_{\mathrm{cur}}-2P_{\mathrm{cue}}+2M_{\mathrm{cue}}^2.
\]

I constructed the first coarse frozen norm-matched AB observation with these determinants.

| Determinant | Value |
|---|---:|
| Matrix current power | 0.0196 |
| Matrix noise power | 0.0032333333333333324 |
| Cue current power | 0.0032666666666666673 |
| Cue noise power | 0.0008 |
| Cue mass | 0.08 |
| Cue exposure | 0.2 |
| Required minimum matrix mass | 0.16083117442419756 |

Changing only the matrix mass and corresponding gate aliases produced the following result.

| Matrix mass | Integrity | Verdict |
|---|---|---:|
| 0.16083117442419756 | Accepted | 7/8 |
| 0.145 | Accepted | **8/8** |

The second observation is mathematically impossible. It eliminates a frozen matrix trigger and manufactures H1a.

**Required fix:** Enforce the joint mass inequality with threshold-safe arithmetic on every gate observation.

### P0-2 — Contradictory static endpoint geometry manufactures H2a, H2b and H3

**E:2011–2013, 2806–2808, 3850–3870, 3944–3950.**

Construct four mutually orthogonal length-24 sign vectors using repeated rows of a four-dimensional Hadamard matrix. Let

\[
Z_i=v_i e_1^\top,\qquad W_i=-Z_i.
\]

Every anchor row has unit norm. The full endpoint representations satisfy \(W_i=-Z_i\), which necessarily implies

\[
W_iW_i^\top=Z_iZ_i^\top.
\]

I scored these actual endpoints, then cyclically permuted only the evaluation matrices of `static_gram_ZZt`, preserving `static_full_Z`.

| Static Gram evidence | Integrity | Verdict |
|---|---|---:|
| Correct evaluation matrices | Accepted | 5/8 |
| Contradictory cyclic permutation | Accepted | **8/8** |

The forged static Gram cosine margin becomes `−0.3333333333333333`. The true margin is `1.0`.

This simultaneously manufactures H2a, H2b and H3.

**Required fix:** Cross-validate static representations derived from common endpoints. At minimum enforce

\[
\langle ZZ^\top,WW^\top\rangle_F
=\|Z^\top W\|_F^2
\ge \frac{\langle Z,W\rangle_F^2}{12}.
\]

Bind identical and opposite full endpoints to identical endpoint Grams. Serializing the underlying endpoint arrays would permit substantially stronger reconstruction.

### P0-3 — Non-unit static pulls manufacture H1a

**E:3912–3931. S:194–201, 1670–1675.**

The static pull validator accepts squared norms within `1e-8` of zero. Consequently, a vector with norm `1e-5` passes the zero-vector branch.

Using a unit cue \(q\) and orthogonal unit vector \(e\), construct

\[
u=0.1q+\sqrt{0.99}e,\qquad
v=0.1q-\sqrt{0.99}e.
\]

I replaced the coarse static pulls across the 24 synthetic worlds.

| Training and held-out representations | Scale-invariant margin | Verdict |
|---|---:|---:|
| `(u, v, u, v)` | 1.98997487421324 | 7/8 |
| `(u, v, 1e-5*u, 1e-5*v)` | 0.0000198997487421 | **8/8** |

Both passed integrity.

The production `_unit_vec` returns either an exactly zero vector or a normalized vector. The forged held-out representations cannot be produced.

**Required fix:** Require exact zero or a tightly bounded unit norm. For order representations susceptible to cancellation, preserve independent raw squared norms or explicit zero flags.

### P0-4 — Zero training contrasts receive a favorable cross-resolution cosine

**E:1695–1700, 3988–3991, 4168, 4261–4268.**

I constructed identical AB and BA living representations in one F1 world at both resolutions, synchronizing the corresponding cue representation and all gate evidence.

Both training contrast norms are exactly zero.

The producer computes their cosine using a denominator floor, necessarily returning `0.0`.

| Reported training cosine | Integrity | Verdict |
|---|---|---|
| 0.0 | Accepted | 7/8 |
| 1.0 | Accepted | **8/8** |

The forged value removes the only training-contrast reversal and manufactures H1a.

**Required fix:** Reconstruct cross-resolution cosine from a retained cross-inner-product and both canonical contrast norms. Enforce the producer's exact zero behavior.

### P0-5 — Schur coordinate shrinkage still admits infeasible noisy winners

**E:2960–2979, 3490–3532.**

The numerical upper bound is now `1 + 1e-13`. However, the validator subtracts `1e-14` from every absolute eigenbasis coordinate before computing the quadratic form.

This subtraction can conceal a much larger violation along a small positive eigenmode.

I constructed prototypes using the fixture's orthonormal skew basis.

```python
P = [
    B[i] - sum(B[:4]) / 4 + 0.001 * B[4]
    for i in range(4)
]
E = [
    p + 0.005 * (i + 1) * B[5]
    for i, p in enumerate(P)
]
```

The smallest prototype correlation eigenvalue was approximately `5.33332622e-6`.

I constructed tied noisy cosine rows on the Schur boundary and perturbed each row along the corresponding cyclic winner direction. I independently calculated the true quadratic forms using 60-digit decimal Gaussian elimination.

| Perturbation | True Schur excess | Verdict |
|---|---:|---:|
| 0 | −3.55e-14 | 7/8 |
| 1e-6 | +1.4645323e-12 | **8/8** |
| 3e-6 | +1.3464548e-11 | **8/8** |

Every favorable construction passed integrity. The largest violation exceeds the registered Schur allowance by approximately 135 times.

**Required fix:** Validate the actual quadratic form with an independently justified numerical error bound. Remove the unconditional coordinate shrinkage or use a higher-precision fallback for ill-conditioned classifications.

### P0-6 — Sub-cutoff differences still manufacture directional Wilcoxon success

**E:322–402, 423–456, 1266–1293. P:96–104.**

The new uncertainty cutoff filters the signed-rank sample. The directional mean and median are still calculated from the unfiltered differences.

I constructed F2 with eleven favorable living-versus-flat worlds and thirteen exact ties.

For the thirteen ties, I multiplied only the flat `donor_centered_diff_gram_8x8` by `1 - 2e-15`, retaining the same `G8`, then regenerated canonical metrics.

| Metric | Exact ties | Perturbed ties |
|---|---:|---:|
| Nonzero signed ranks | 11 | 11 |
| W+ | 66 | 66 |
| Holm p | 0.0009765625 | 0.0009765625 |
| Median difference | 0 | 6.661338147750939e-16 |
| Integrity | Accepted | Accepted |
| Verdict | 7/8 | **8/8** |

The individual reconstruction uncertainties were approximately `4.66e-15` and `4.00e-15`. The favorable median is smaller than either uncertainty and far below the registered zero-tie cutoff.

**Required fix:** Apply the zero-tie transformation before computing every directional statistic, including the mean and median. Preserve raw descriptive statistics separately.

## 2. Additional blockers

| ID | Independently reproduced finding | References |
|---|---|---|
| **P1-1** | An invalid held-out onset with a nonzero representation of norm `2e-8` passes **8/8**. Its reconstructed squared norm is `4.02455846e-16`. The validator applies a relative tolerance despite the registered exact-zero requirement. | E:3221–3226 |
| **P1-2** | A matched-null order arm with a genuine rep2 difference of `8e-13` passes **8/8**. Its difference Gram contains `6.4e-25`. The validator retains a `max(1.0, scale)` floor and permits nonzero differences. | E:3872–3893 |
| **P1-3** | F3 `unseen_phi_burg=1e-10` with exposure `9e-13` passes **8/8**, exceeding the physical ceiling `9.6e-19` by 937,500 times. Separately, `phi=0` with matrix power `0.0629` and mass `0.92139` passes **8/8**, despite zero Burg weights. Paired `total_step_caps=15360` with all four onsets valid also passes, although saturating every site eliminates eligible onset sites. | E:3207–3210, 3300–3306. S:1798–1848 |
| **P1-4** | The verdict accepts **8/8** with `vocab_size=1`, empty `domain_stats`, `embedding_matrix_sha256="x"` and a bridge containing one billion retained tokens. The synthetic fixture uses hardcoded token counts. Its metadata is only partially bound to the actual corpus and manifold. | E:3739–3796. T:768–821 |
| **P1-5** | A physically valid pair of rank-one endpoint Grams with direct inner product `0.0` is rejected **0/8** because difference-basis reconstruction produces `−1.1368683772161603e-13`. This is an independently reproduced producer/validator false rejection. | E:3850–3859 |

For P1-5, the construction uses `Z1 = outer(ones(24), q)` and `Z2 = outer([1]*12 + [-1]*12, q)` with the fixture's unit cue. Both endpoint arrays have unit rows.

The preregistration's universal `<= 1e-13` scale-invariance claim also requires revision. Several gate contractions, shared-history checks, matched-null checks and static norm checks still use larger tolerances or absolute floors.

## 3. Independent R8 closure assessment

| Original finding | R9 disposition |
|---|---|
| P0-1 — Mass threshold and invalid onset | Both original attacks rejected. Joint mass and held-out zero-readout gaps remain. |
| P0-2 — Shared observations | Original exposure and cosine discrepancies rejected. |
| P0-3 — Schur upper bound | Original `2e-9` attack rejected. Small-eigenmode attack succeeds. |
| P0-4 — Universal donor masks | Forged static mask rejected against canonical norm. |
| P0-5 — Mixed-scale reassignment | Identity reassignment rejected. |
| P0-6 — Reverse centered-Gram perturbation | Original `6e-14` attack rejected. Independent `1e-14` perturbation gives zero significant ranks. Directional median attack succeeds. |
| P1-1 — Canonical parity | Genuine five-summary and three-family parity restored. |
| P1-2 — Negative PSD inner products | Original negative-inner-product construction rejected. New roundoff false rejection reproduced. |
| P1-3 — Full cue contraction | Original held-out `100×` amplification rejected. |
| P1-4 — Matched-null identity | Both original counterexamples rejected. Sub-tolerance nonidentity survives. |
| P1-5 — Exposure and cap ceilings | Original `95.0` exposure and billion-cap attacks rejected. Boundary gaps remain. |
| P1-6 — Metadata and synthetic cosine | Original leakage and negative-token attacks rejected. Synthetic training cosine corrected to `1.0`. Metadata validation remains incomplete. |

**All twelve original R8 findings are closed at their original settings.** The stronger universal closure claims are unsupported.

## 4. Genuine dry-run verification

| Family | Validated arms | Replay |
|---|---:|---|
| F1 coarse | 46/46 | Exact |
| F1 fine | 46/46 | Exact |
| F2 donors | 32/32 | Exact |
| F3 order | 30/30 | Exact experimental outputs |
| F3 donors | 28/28 | Exact experimental outputs |
| **Total** | **182/182** | **6/6 dry seeds** |

Additional independent checks established the following.

- **5/5** canonical summaries matched exactly.
- **3/3** Holm families matched exactly, containing `11 / 11 / 7` contrasts.
- **216/216** gate observations passed, including the newly derived joint mass bound.
- **58/58** additional cross-arm checks passed.
- Maximum genuine noisy Schur quadratic form was approximately `0.9976594541395644`.

Replay used Python `3.11.2`, NumPy `2.3.5`, and exclusively experimental seeds `2000–2001`, `2100–2101`, `2200–2201`.

**Isolation qualification:** The F3 manifold builder accesses protected prose even during dry execution for its metadata checks. I substituted synthetic prose in memory to preserve isolation. After excluding `elapsed_s`, the sole F3 replay difference was the deliberately substituted `conf_corpus_sha256`. The original static corpus digest independently matched the receipt. Every experimental output matched bit-for-bit.

## 5. Provenance and purity

- Branch `research/living-zeronn`.
- HEAD `f0a7a513443da6d21be7ee4052478baed5e5a8fa`.
- All five supplied SHA-256 pins matched before and after auditing.
- All **11** receipt/sidecar pairs present verified successfully, comprising ten earlier receipts and the current v9 receipt.
- Ordered seed manifest, locked configuration and pre-run bundle matched.
- Zero protected tracked `zero_nn/` edits.
- Zero banned imports, bare asserts, banned sensor selectors or actual workstation-path leaks.
- Archived R8 review present.

| Pytest mode | Result |
|---|---|
| Normal Python | 10 passed, 1 deselected |
| Optimized Python `-O` | 10 passed, 1 deselected |

Both pytest runs used isolated in-memory fixture schedules and synthetic protected-prose substitutes. The subprocess CLI test was deliberately excluded. Bytecode generation, pytest caching, file capture and logging were disabled. Python write operations were guarded.

**Sensor SHA-256**

`73ffe5c5590c5b4533fe81b100418335dacde0e1b93096890213021f792983b0`

**Dry receipt SHA-256**

`0503c45c8682dd4f109a353ce4d386f9bb783a5c7ca6b536ab03c0d2981a15b0`

**Pre-run bundle SHA-256**

`a6fdd2bd55d0fbf13052ff54d7ac6ade072818c95d1e45e2e56bc80ad8349a95`

## Final disposition

**BLOCK — 6 P0, 5 P1.**

Preserve the physical sensor and archived receipts. Remediate the six demonstrated verdict flips, strengthen the five additional evidence checks, and add regression tests before fresh clearance.

The package remains untracked at the supplied base HEAD. The clean-commit safeguard remains outstanding.

The audit was strictly read-only. No confirmatory benchmark, confirmatory experimental seed or held-out confirmatory passage was experimentally evaluated.
