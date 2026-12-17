# Sprint 7 Lane 1B (`v18`) — Pre-Run R1 Cold-Start Scientific Audit (Astra High — Verbatim)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: "high"`)
- **Audit Scope:** Read-only pre-run cold-start audit of `wt-living-zeronn` (`research/living-zeronn`, base commit `c5044c15453744955001c63ba06128055f69c7fc`)
- **Disposition:** `FIX_BEFORE_LOCK`

---

## Story Emerging from the Audit

**Disposition — `FIX_BEFORE_LOCK`**

The experiment asks whether a living lattice can remember word order, overcome an entrenched earlier memory, and discover useful language structure starting from nothing. The dry runs show promising behavior, but several controls leave the proposed explanation unresolved.

The most important discovery is that disconnecting the elastic interaction leaves the latest-memory result completely unchanged. Faster forgetting and shorter writes can explain the observed improvement. I also found that changing the coordinate frame while new words are still arriving breaks the promised symmetry, even though the existing tests pass.

The next step is to isolate those mechanisms, strengthen the comparison baselines, and make the mandatory symmetry checks exercise the actual claimed behavior. The statistical machinery itself checked out. The locked dependencies can remain untouched.

## Technical Details & Receipts

**Evidence tier — `PRELIMINARY / EXPLORATORY`**  
Cold-start R1 audit of branch `research/living-zeronn`, base commit `c5044c15453744955001c63ba06128055f69c7fc`.

All citations below are relative to `wt-living-zeronn/`. `driver` denotes `experiments/sprint7_layer23_blank_slate_v18/exp_sprint7_v18.py`.

### P0 — Scientific and causal blockers

#### P0.1 — Blank-slate covariance fails across new token births

**Citations:** `zero_nn/blank_slate_manifold.py:21–22,222–235,255–267`, `driver:946–969`, `tests/test_blank_slate_manifold.py:116–135`.

`apply_orthogonal_frame()` transforms existing coordinates but preserves no accumulated frame for subsequent random births. Both the driver and unit tests introduce the entire vocabulary before applying the reflection.

I reproduced this using identical dry curricula and birth seeds, applying the improper reflection immediately after the first episode.

| Dry seed | Coordinate error immediately after rotation | After next episode | Maximum probability error after sleep |
|---|---:|---:|---:|
| 980300 | 0 | 1.1931 | 0.07285 |
| 980301 | 0 | 0.9527 | 0.15874 |

Isotropic birth is covariant **in distribution**. The claimed pathwise covariance under coupled randomness fails.

**Required fix:** Maintain an accumulated birth frame and transform every subsequent birth through it. Exercise the transformation before and between vocabulary arrivals in Family D.

#### P0.2 — The elastic mechanism cannot cause the measured fast-channel improvement

**Citations:** `zero_nn/layer23_order_adapter.py:747–758,789–818,850–853`, `driver:477–514,547–557,1129`.

The elastic update writes exclusively into the slow lattice. The fast lattice receives no feedback from the slow couplings. Its novelty schedule depends on the slow precision matrix, whose updates depend on streamed tokens and elapsed exposure independently of the elastic coupling.

The current comparison also changes the decay rate and effective write duration simultaneously.

| Dry seed | Full elastic signed margin | Both elastic pulls zero | Single fast timescale with damping |
|---|---:|---:|---:|
| 980200 | 3.3414204e-5 | 3.3414204e-5 | 3.3414204e-5 |
| 980201 | 2.3563324e-4 | 2.3563324e-4 | 2.3563324e-4 |

The results were identical at full floating-point precision.

The elastic treatment uses `[5,4,4,4]` steps per token, totaling 67 ticks. The flat comparator uses `[6,6,6,6]`, totaling 88 ticks. A flat fast-decay comparator without novelty damping already predicts both dry reversals correctly.

**Required fix:** Include a decay-matched single-timescale comparator and an exposure-matched comparator. Either implement genuine slow-to-fast influence or narrow C08 to the combined decay-and-write-scheduling intervention. The present endpoint cannot establish an elastic cure.

#### P0.3 — The mandatory invariant gate already passes a preregistered failure

**Citations:** `PREREGISTRATION_SPRINT7_LAYER23_BLANK_SLATE_V18.md:63–67`, `driver:914–916,971–984`, `receipts/sprint7_v18_dry_receipt.json:239–254`.

The preregistered maximum error is `1e-12`. The driver accepts `1e-11` for anchor recovery.

Dry world `980400` records `l2_anchor_err = 1.6973679406451225e-12` and `world_invariants_ok = true`.

The directed-scar gate additionally compares the supplied probe banks, which are inputs. It never compares the observed scar contrasts or executes the directed discrimination.

I independently compared the actual cached contrasts and ran directed discrimination on both dry worlds. The observed covariance errors were below `4.6e-16`, and the selected hypotheses and probe indices agreed. This is encouraging evidence that the stronger check is feasible.

**Required fix:** Reconcile the anchor tolerance before locking. Gate actual scar observables and directed decisions.

### P1 — Material methodology and fairness fixes

#### P1.1 — Potential-force cancellation is approximate at the implemented probe duration

**Citations:** `zero_nn/layer23_order_adapter.py:14–20,206–232,310–312,355–358`, `tests/test_layer23_order_adapter.py:224–230`.

The infinitesimal antisymmetrizer has the expected reciprocity cancellation. The implemented estimator uses finite kicks and velocities averaged across moving tangent spaces. Its residual is measurable.

| Probe `dt` | Living score, seed 980100 | `A = 0` score |
|---|---:|---:|
| 0.1000 | 1.7561e-4 | −8.0089e-7 |
| 0.0500 | 5.0714e-5 | −9.4437e-8 |
| 0.0250 | 1.3660e-5 | −1.1264e-8 |
| 0.0125 | 3.5463e-6 | −1.3677e-9 |

At the registered duration, the residual exceeds the decision floor substantially. The second dry world also produces a nonzero symmetrized score.

I found no sign error in the seven-cue combination. Its noiseless swap antisymmetry is correct.

**Fix:** Describe finite-step suppression accurately and preregister a residual or convergence diagnostic. Preserve the empirical comparison against `A = 0`.

#### P1.2 — C02 conflates swapping query arguments with reversing the stored history

**Citations:** `zero_nn/layer23_order_adapter.py:468–485`, `driver:343–351,444–445,1122`.

The single kick genuinely consumes 70 clone steps and is invariant to exchanging the two query arguments on the same parent.

Its scalar projection can nevertheless change when the streamed history reverses.

| Dry seed | Forward-history projection | Reverse-history projection |
|---|---:|---:|
| 980100 | −6.16979e-4 | +2.46167e-4 |
| 980101 | +5.03613e-5 | −1.08194e-4 |

The driver assigns `single_kick_signed_sep = 0.0` without measuring history separation.

**Fix:** Retain the symmetric-kick identity as a diagnostic. For comparative capability, evaluate a precommitted single-kick decoder on both actual histories, or explicitly narrow C02 to the algebraic query-swap null.

#### P1.3 — C09 matches subsequent aging but changes the solitary write dose

**Citations:** `driver:549–571`, `zero_nn/layer23_order_adapter.py:789–797,820–827`.

The subsequent tick counts are correct. Each isolated episode starts with fresh familiarity, however, so all solitary writes receive five steps per token. The living sequence receives `[5,4,4,4]`.

| Dry seed | Registered solitary sum | Dose-matched solitary sum |
|---|---:|---:|
| 980200 | −9.3590e-6 | −1.0766e-5 |
| 980201 | −1.1101e-4 | −8.3579e-5 |

Both alternatives remain incorrect on these dry examples. The estimated magnitude of nonlinear divergence changes.

**Fix:** Preserve the current fresh-organ baseline and add a solitary sum that replays the actual per-episode exposure schedule with identical subsequent aging.

#### P1.4 — C06 and C10 compare against guaranteed cache misses

**Citations:** `driver:380–400,533–545,597,1126,1131`.

Both cache accuracies are hardcoded to `0.5`. This is mathematically defensible for a strict full-tuple exact-key cache under the chosen unseen queries.

A useful competing event cache can retrieve the latest event using the unchanged pivot and orient the endpoints by cosine similarity. It needs no semantic labels, private sensor state, or fitted parameters. The constructed synonym geometry gives the correct orientation a margin of `0.85` in every dry example I checked.

**Fix:** Keep the strict exact-key null, implement its lookup explicitly, and add a latest-event geometric retrieval comparator. Limit conclusions about superiority over event memory to the comparison actually established.

#### P1.5 — Family C spectral readouts and frozen-bond controls are incompletely matched

**Citations:** `driver:730–738,751–797,823–865`, `zero_nn/blank_slate_manifold.py:369–383,451–485,508–519`.

The smoothing prior and neighborhood/transport mixture constants match. The evidence entering the readouts differs.

- The spectral comparators use unweighted counts and `P_dir`.
- The living model uses decayed transition counts and a directional distribution mixed at weight `0.35`.
- Frozen bonds remove that directional probability mass without redistributing it to the ordinary transition distribution. Subsequent normalization changes the effective mixture weights.
- Freezing bonds also disables context scaffolding, so C15 measures removal of both mechanisms.

I injected the spectral coordinates into the same dry living readout in memory. The two-hop SVD losses changed from `3.29912` to `3.30139` and `3.29564`. The dry performance ordering survived.

**Fix:** Share the complete prediction head for the geometric comparison. When directional evidence is unavailable, define a normalized fallback. Explicitly identify the frozen-bond arm as a combined ablation or provide a scaffold-preserving control.

#### P1.6 — C16 cannot isolate a replay benefit

**Citations:** `zero_nn/blank_slate_manifold.py:508–524,585–603`, `driver:835–838,859–860,1138`.

Sleep genuinely replays only witnessed episodes and introduces no new external tokens. It also advances transition decay, rewrites directional evidence, and supplies 18 extra settling steps.

A settling-only control produced the following dry results.

| Dry seed | Wake-only NLL | Settling-only NLL | Full sleep NLL |
|---|---:|---:|---:|
| 980300 | 2.921868 | 2.501179 | 2.501179 |
| 980301 | 3.940808 | 2.739966 | 2.740139 |

The resulting coordinates agreed within `2.8e-16`. Replaying the entire archive in its original order scales the transition matrix uniformly, leaving normalized context geometry unchanged.

**Fix:** Add the equal-settling, zero-replay arm. The present evidence supports additional settling. It provides no demonstrated incremental replay advantage.

#### P1.7 — The two-cue fallback accesses private state indirectly

**Citations:** `zero_nn/layer23_order_adapter.py:386–410`, `zero_nn/living_perturbation_sensor.py:1812–1850,1911–1925`.

Runtime instrumentation of the parent sensor produced these method-call counts.

| Probe mode | `_effective_k` | `_effective_a` | Burg familiarity |
|---|---:|---:|---:|
| Seven-cue SVO | 0 | 0 | 0 |
| Four-cue polarized | 0 | 0 | 0 |
| Two-cue fallback | 2 | 2 | 2 |

The fallback calls the locked trajectory implementation, which computes private-state quantities even with flat weighting and the Burg gate disabled. Some calculations are discarded, but the blanket zero-access declaration is inaccurate.

**Fix:** Restrict the external-only guarantee to the verified modes, or implement an independent external fallback in the new adapter. Leave the locked module unchanged.

#### P1.8 — Additional preregistration and executable gate mismatches

**Citations:** `driver:1123,1138,1173`, preregistration lines `41,61,35`.

- C03 adds a living accuracy gate of `0.90`.
- C16 requires positive role-gap improvement, which the specification describes as diagnostic.
- Every confirmatory contrast receives a positive-median gate, though this convention is incompletely specified.

Reconcile these before locking so the registered verdict is unambiguous.

### P2 — Non-blocking notes

- **Derived seed reuse.** `driver:893–901` uses `seed + 11` for the Family D lattice. Five confirmatory lattice seeds coincide with other Family D frame-generator seeds, `984011..984015`. I found no dry/confirmatory or prior-suite world-seed overlap. Give the frame and lattice independent RNG namespaces.
- **Haar sampling.** `driver:261–265` uses raw QR without correcting the diagonal signs of `R`. All 256 sampled improper matrices in my check had negative first diagonal entry. They are valid orthogonal reflections, but the distribution is biased. Apply QR sign correction before enforcing determinant.
- **Receipt verification.** `driver:1233–1256` verifies the sidecar and recomputes primary decisions, but does not independently recompute the bundle digest, rebuild the curriculum splits, or compare the complete summary as promised in preregistration line 76. A minimal bundle comparison and direct summary equality check suffice.
- **Capital reporting.** The preregistration claims separate coherence-capital measurement. The driver records geometry and predictive performance, but contains no corresponding capital endpoint. Either add the intended diagnostic or narrow that statement.

### Checks passed

| Check | Result |
|---|---|
| Seven-cue external observability | PASS |
| Noiseless antisymmetry and reflection invariance | PASS |
| Parent and transplant nonmutation | PASS |
| Single-kick simulated step budget | PASS |
| Empty initial vocabulary and uninformative birth | PASS |
| Training same-role adjacency | Zero |
| Training/held-out bigram overlap | Zero |
| Prior-suite and dry/confirmatory world-seed overlap | Zero |
| Exact Wilcoxon, including ties and zeros | PASS, 1,287 exhaustive input multisets |
| Holm step-down adjustment | PASS, 1,000 independent randomized comparisons |
| Production-module and driver bare assertions | Zero |
| Normal Python unit tests | 13 passed |
| Optimized Python unit tests | 13 passed |
| Both dry-run modes | Identical raw rows and summaries |
| Existing receipt and sidecar verification | PASS in both modes |
| Workstation path leakage in receipts | Zero |
| Locked v15–v17 source modifications | Zero |

### Reproduction receipts

| Artifact | SHA-256 |
|---|---|
| Existing dry receipt | `120dc881c41ec8856745a59189a163050a0cf183d2914709576690ebd0cafdfa` |
| Pre-run source bundle | `a2635a74e7ee6dc4c5923787ad2c87e17a1e82f4a30efcd59b0ac26ec1e4db82` |
| Canonical dry raw rows, both modes | `e201196dd13163b2800ca5763275036f78259f58108a0d6f9a8b97daacb5640b` |
| Canonical dry summary, both modes | `b743af37ac9bd65878aec6c17e2a4b05ded900b9a9f432413924dc7e5ad84330` |

**R1 conclusion — `FIX_BEFORE_LOCK`.** Limit R2 to verification of the identified scientific fixes. No confirmatory execution, file edits, commits, or locked-source changes were made.
