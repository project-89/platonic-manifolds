# Track A (`v16`) Pre-Run Audit — R1 Verbatim (`codex / gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Round:** R1 (Cold-Start Scientific & Mathematical Verification Audit)
- **Referee Model:** `codex / gpt-6.3-astra` (`reasoningEffort: high`)
- **Date (UTC):** 2026-12-14
- **Dry-Run Receipt Audited:** `experiments/active_geometric_reader_v16/receipts/active_geometric_reader_v16_dry_run_20261214T083419Z_c22621751d71.json` (`sha256: bebe6c1cddef139af489398209dfa396c3c5fe700637d608d722f689bcaeffae`)
- **Path-Hygiene Note:** Local workstation path prefixes in Markdown links were normalized to repository-relative paths to maintain zero local-path leaks; all technical findings, metrics, line numbers, and dispositions below are verbatim.

---

## Story Emerging from the Data

**R1 recommendation — HOLD Commit #1 pending targeted fixes.** The geometric inverse is mathematically faithful to Lean, and the dry-run results reproduce exactly. The principal scientific weakness is that `Mgate` is measured but never controls retrieval, making the claimed selectivity stronger than the implemented mechanism. The benchmark’s actual hybrid path is pre-onset causal, although its public API permits cue-dependent observations to masquerade as causal priors. The statistical calculations are sound, with several experimental-control and reporting issues to resolve before locking.

**Epistemic tier — PRELIMINARY / EXPLORATORY.**

## Ranked findings

**0 P0 · 5 P1 · 3 P2**

### P1 — Material findings

1. **`Mgate` selectivity is disconnected from retrieval.**  
   [Reader:844–868](zero_nn/active_geometric_reader.py) · [Driver:893–1029](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py) · [Preregistration:16](experiments/active_geometric_reader_v16/PREREGISTRATION_ACTIVE_GEOMETRIC_READER_V16.md)

   `use_mgate_selectivity` is never consulted in a decision. Both per-site and pooled rankings can select visits with closed gates. The [dry receipt:2387–2399](experiments/active_geometric_reader_v16/receipts/active_geometric_reader_v16_dry_run_20261214T083419Z_c22621751d71.json) demonstrates 4/8 correct selections, zero abstentions and zero gate openings. Explicitly separate ungated retrieval diagnostics from gated decisions, or enforce the advertised gate consistently and preregister its abstention semantics.

2. **The causal prior API accepts cue-dependent active probes.**  
   [Reader:662–707](zero_nn/active_geometric_reader.py) · [Reader:1237–1265](zero_nn/active_geometric_reader.py) · [Driver:1375–1385](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py)

   Arbitrary supplied probe banks receive `is_pre_onset_causal=True`. On dry world `860300`, two cue-derived banks `[q,-q]` produced accepted, non-abstaining priors differing by **0.613055** in maximum coordinate. H6 compares identical calls and therefore measures repeatability. Require a fixed precommitted bank or explicit acquisition provenance, and test distinct incoming cues against the same earlier history.

3. **Default observation noise cancels across endpoints.**  
   [Reader:591–627](zero_nn/active_geometric_reader.py)

   With `noise_rng=None`, each endpoint recreates `default_rng(0)`. Identical Gaussian noise cancels in the displacement. On dry world `860300`, changing σ from zero to `0.001` changed the recovered cloud by only `2.83×10⁻¹⁵`, versus `0.31945` with an explicit generator. Initialize a shared generator once per read. The benchmark supplies generators, so its existing noisy comparisons are unaffected.

4. **The purported chance null is a deterministic label derangement.**  
   [Driver:826–860](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py) · [Preregistration:67–70](experiments/active_geometric_reader_v16/PREREGISTRATION_ACTIVE_GEOMETRIC_READER_V16.md)

   Every correct active prediction becomes incorrect under the cyclic shift. This is a legitimate reassignment control, but it neither shuffles physical history nor estimates four-way chance. H3 also compares the hybrid against reassigned **active** predictions. Preserve the derangement as a diagnostic and use a separately specified matched permutation control for each tested reader.

5. **Passive prior construction discards inversion abstention.**  
   [Reader:865–882](zero_nn/active_geometric_reader.py) · [Reader:1255–1265](zero_nn/active_geometric_reader.py)

   The packet exposes `partial_anchor_inversion.Z_hat` while forwarding the outer displacement readout’s abstention. On dry world `860300`, the first coordinate probe yielded 11/24 valid sites, inversion abstention `True`, packet abstention `False`. Forward the inversion’s validity and reason when exporting its feature.

### P2 — Non-blocking findings

- **Dry-run verdicts report bypassed significance checks as passes.** [Driver:1616–1654](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py). All 17 actual dry Holm tests fail significance. Represent skipped checks as `NOT_EVALUATED`. The dry 5/6 headline cannot establish hypothesis support.
- **H6 continuity omits the bound helper’s satisfaction flag.** [Driver:1415–1448](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py) · [Sensor:895–902](zero_nn/living_perturbation_sensor.py). Preserve and require `all_pairs_satisfy_lean_bound`. Family C’s summary is also consumed directly at [driver:1608](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py), despite the stated recomputation contract.
- **Cost and control definitions need precision.** [Reader:946–947](zero_nn/active_geometric_reader.py) · [Driver:681–699](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py) · [Driver:1407–1412](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py). Cached observations conservatively charge the ordinary driven stream step. A/B static calibration uses the median of living prototype and test norms. Family C takes its scaling norm from a noisy test history but streams the clean prototype history. Document these distinctions and align the Family C histories.

## Explicit verification

| Area | R1 result |
|---|---|
| `AnchorRecovery.lean:14–73` | **PASS.** Correct projection, normalization, positive illumination premises and `4‖d′−d‖/‖u′‖` bound. All 535 dry eligible pairs satisfied it with zero maximum violation. Weighted multi-probe fusion remains an empirical estimator. |
| `HistoryAddress.lean:33–38` | **PARTIAL.** Actual fixed-bank and cached-history benchmark paths respect the prefix premise. Public API enforcement requires P1 #2. |
| v15 custody and splits | **PASS.** All 62 v16 world seeds are disjoint from the 100 reserved v15 seeds. Zero sentence and retained-token-sequence overlap across seen splits. OOV vocabulary and axis isolation verified. No tracked changes against `fa3172d`. |
| Step budgets and hybrid | **PASS under declared charging convention.** Active 27, repeated and extrapolated 54, passive 8, hybrid 8/35, cue direct 2, per-site 26, pooled 160. Clean dry hybrid mean `18.125 = 8 + 27 × 0.375`. Escalation uses passive confidence only. |
| Living/static isolation | **PASS with P2 qualifications.** Living `K` and `A` evolve. Static plasticity is disabled. No direct-state or true-label leakage into the active inversion was found. |
| Frames | **PASS.** Proper and improper covariance errors `9.77×10⁻¹⁵` and `8.27×10⁻¹⁵`. Crossed-frame probes remain local. Public-axis Procrustes alignment is valid and label-independent. |
| `Wilcoxon/Holm:499–577` | **PASS.** Independent sign enumeration matched 100 signed-rank cases and all 17 receipt contrasts. Correct tied midranks, zero removal, two-sided tails and monotone Holm adjustment within families of 10, 5 and 2. |
| Runtime purity | **PASS.** Zero runtime bare assertions, forbidden ML/SciPy imports or inverse `argmax` calls. Driver `argmax` is restricted to spectral sign canonicalization. |

## Reproduction and custody

- Tests passed **7/7 normally and 7/7 under `-O`**.
- All six dry worlds and statistical outputs reproduced bit-exactly in both modes, excluding elapsed time.
- Dry receipt SHA-256 and all five source hashes verified.
- Receipt SHA-256 `bebe6c1cddef139af489398209dfa396c3c5fe700637d608d722f689bcaeffae`
- Bundle SHA-256 `c22621751d71c90a2c1881345bc5b83ddf11a1a1a92cc9534b94543fdad27e87`

The noisy matched-unigram dry result remains an honest negative at **4/8 correct**, below the registered 70% threshold.

**Disposition — targeted R2 verification after the five P1 fixes.** No files edited, no confirmatory execution, and no Lean rebuild performed.
