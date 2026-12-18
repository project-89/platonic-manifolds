# Experiment R-X10 — Independent Post-Run Scientific Audit Archive

- **Auditor:** Independent cold-start read-only review (`gpt-6.3-astra`, `reasoningEffort: xhigh`)
- **Pre-run source lock (`PIN`):** `c1c547582d22460c8b12f78e5b4a5ba91b50b27f`
- **Immutable raw archive commit:** `eb320615f008ec1f937cbccc4a47db33b2513793`
- **Foundation pin:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`
- **Audit verdict:** **VERIFIED WITH CAVEATS** (`0 P0, 0 P1` defects; archived `FAIL 3/6 gates` verdict scientifically verified)

---

## Story Emerging from the Audit

**VERIFIED WITH CAVEATS.**

The experiment asked whether a living lattice could keep distinct symbols separate, discover the relationships connecting them, and protect those relationships when its observations became unreliable. The answer came back mixed, and the archived failure verdict is scientifically justified.

The strongest discovery is that the lattice remembers which connections deserve trust. When those connections were deliberately reassigned, the lattice lost much of its predictive ability. When previously trustworthy observations were suddenly corrupted, the living system generally weakened their influence and recovered. The new separation mechanism also eliminated a striking form of geometric collapse that affected the earlier design.

The weakness appears when the lattice must decide what to trust before it has fully discovered the underlying geometry. Some difficult worlds retained misleading connections or weakened genuine ones. A simpler competing mechanism sometimes predicted more accurately while preserving the underlying geometric relationships less precisely. Meanwhile, several statistical failures arose because the successful worlds converged to extraordinarily similar outcomes, making the registered uncertainty calculation unstable.

The next experiment should test whether allowing the geometry more time to organize before aggressive bond suppression improves reliability, while preserving the demonstrated benefits of persistent bond memory. The current evidence supports investigating that explanation. It does not establish it as the cause of every failure.

---

## Technical Details, Independent Checks & Required Caveats

**Empirical evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Formal evidence tier:** `PROVEN (Lean 4)` under the stated premises  
**Independent audit verdict:** `VERIFIED WITH CAVEATS`  
**Registered experimental verdict:** **`FAIL — 3/6 gates`**

I identified **no reachable P0 or P1 implementation, custody, mathematical, split-leakage, scoring, or gate-evaluation defect** that invalidates the archived result.

### 1. Independent verification

| Verification | Result |
|---|---|
| Detached source pin and clean checkout | PASS |
| Archive commit directly descends from source pin | PASS |
| Scoped source digests | PASS, 13/13 |
| Deterministic archive manifest | PASS, 105/105 files |
| Git blob equality against archive | PASS, 107/107 artifacts |
| NPZ inventory and numerical finiteness | PASS, 102/102 |
| Tracked workstation-path leakage, including decompressed NPZ members | PASS, zero |
| Locked `--check` under `-B` and `-B -O` | PASS, exact report reconstruction in both modes |
| Lean checker under `-B` and `-B -O` | PASS, 33/33 declarations in both modes |
| Lean admission and axiom boundary | PASS, zero `sorry`, standard allowlist only |
| Disjoint production world seeds | PASS, 184 unique |
| Independent transition, held-out, composition and group-table checks | PASS |
| Independent arm metrics | PASS, 1,328 world-arm evaluations across 74 family-arm archives |
| Independent summary reconstruction | PASS, 2,293 numerical summaries exactly equal |
| Independent statistical reconstruction | PASS, 53 comparisons and 766 result fields exactly equal |
| Independent gate reconstruction | PASS, all six decisions identical |
| Full deterministic replay | Reserved for parent, as requested |

The independent calculations used in-memory Python and did not import the experiment's physics or scoring implementation. No repository files were created, edited, or deleted.

#### Custody receipts

| Object | Git SHA or SHA-256 |
|---|---|
| Pre-run source | `c1c547582d22460c8b12f78e5b4a5ba91b50b27f` |
| Raw archive | `eb320615f008ec1f937cbccc4a47db33b2513793` |
| Foundation | `9cc45d6908cbe4944e436631ac2f9acaf7e82a65` |
| Pre-run bundle | `9fd8084665235ab17868fb689f6bb74f2e9c7078a4adba7acfcaa98fa1f7e8e4` |
| Archive manifest | `35989c46e6d200e696e3f9f0341be3802ccc29261429e85e036e225221824201` |
| Report | `2cc13bd2283484998de6c2f81c1c3f24d36deb8e2abbc81e881c797197d8b43d` |
| Lock | `b6097eae4516aa59d2e9df1478450cf6c67ce1c59864f4fe858b412ad03da4c1` |
| Lean source | `24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60` |
| Lean receipt | `7da4e0acfdb6e8fab167e81fbe88dc2fbd94fe9d528ca4808a374e530214edd7` |

The archive's volatile runtime metadata is intentionally excluded from the deterministic manifest. Its Git blob matches the archive commit.

### 2. Independent physics and numerical reconstruction

I reconstructed the coupled site, gauge and bond dynamics using direct gradient scatter, pairwise Gram contractions, the Bessel response, independent adaptive maintenance quadrature, tangent projection, Cayley retraction and midpoint RK2.

A second implementation reproduced the locked floating-point contraction order. It reached **bit-identical final states on all 16 selected trajectories**, including both refinement families, both shock families and both perturbation types. All three sampled intervention snapshots were also bit-identical.

Across the independent alternative arithmetic implementation:

| Numerical cross-check | Maximum observed discrepancy |
|---|---:|
| First five RK2 steps against matching-order implementation | `8.88e-16` |
| Terminal state against archive | `5.86e-13` |
| Free capital using independent `quad` maintenance | `4.05e-13` |
| One coarse step against DOP853 | `7.86e-4` |
| Five coarse steps against DOP853 | `1.39e-3` |
| Short-horizon error reduction under step halving | `4.05–4.55×` |

The observed refinement behavior is consistent with the expected second-order accuracy. DOP853 comparisons covered short horizons. They do not constitute a global trajectory-error bound.

#### Gate 1 — PASS, 12/12

| Registered measurement | Independently verified value |
|---|---:|
| Minimum monitored capital increment | `1.1797255616841085e-7` |
| Maximum telescoping residual | `3.055333763768431e-13` |
| Maximum orthogonality error | `1.6120438317557273e-13` |
| Maximum determinant error | `3.5482727867020003e-13` |
| Maximum sphere norm error | `2.220446049250313e-16` |
| Split C restoration discrepancy | `0.0` |
| Shock restoration discrepancy | `0.0` |
| Causal fork snapshot discrepancy | `0.0` |
| Sorted per-operator bond discrepancy | `0.0` |
| Perturbation snapshot discrepancy | `0.0` |
| Coarse refinement versus original evaluation | `0.0` |

The monitored archives cover 944 trajectories, including restarts. Their stored aggregate diagnostics agree with the report, and independently recomputed selected-state manifold errors reproduce the reported maxima.

| Refinement family | Absolute mean accuracy change | Absolute mean held-alignment change | Absolute mean relation-error change | Fine minimum capital increment |
|---|---:|---:|---:|---:|
| F19 | 0 | `1.30512e-7` | `1.21720e-5` | `3.72597e-5` |
| S4 | 0 | `5.27846e-6` | `3.23318e-6` | `3.19393e-5` |

Both families retained the same winning restarts on the refinement subset.

**Required qualification.** The telescoping residual establishes numerical bookkeeping consistency. It is not an independent physical energy-conservation law. Capital ascends during uninterrupted evolution. The kick and betrayal introduce external changes to the state or objective.

The archived NPZ files contain aggregate increment diagnostics and selected snapshots, so an independent reconstruction of every monitored increment requires the full replay.

### 3. Independent statistics and gate verdicts

I reconstructed arithmetic and group accuracy, held-out components, composition accuracy, both observation alignments, both shadow indicators, maximum cosine, participation ratio, commutator error, partial relations, recovered multiplier, CRT contrasts, weight ratios, AUROC and composition overlap.

Statistical reconstruction included the registered seeded stratified bootstrap, its confidence intervals, exact binomial McNemar probabilities, Holm correction, Wilcoxon diagnostics and bounded-mean mixture e-values. An independent direct-product calculation of the latter agreed with the logged implementation to within `2.78e-16`. Matching the registered arithmetic order reproduced every field exactly.

| Gate | Verdict | Decisive finding |
|---|---|---|
| 1 — Numerical integrity | **PASS** | All 12 checks satisfied |
| 2 — Composite arithmetic | **FAIL** | Frozen-control null and four unsuccessful geometric comparisons |
| 3 — Corrupted prime fields | **FAIL** | Huber IRLS accuracy comparison |
| 4 — Online perturbation | **PASS** | All eight primary comparisons satisfied |
| 5 — Non-arithmetic symmetry | **FAIL** | Tukey accuracy and Huber relation-fidelity comparisons |
| 6 — Causal bond memory | **PASS** | All three primary comparisons satisfied |

Every scalar performance threshold passed. The failed gates arise from the registered comparative tests.

### 4. Gate 2 — Genuine clean-control null and bootstrap instability

| Composite arm | Accuracy | Shadow rate | Mean maximum cosine |
|---|---:|---:|---:|
| Live InfoNCE | 95.159% | 0% | 0.47409 |
| Frozen-K InfoNCE | 95.063% | 0% | 0.47174 |
| Live Nematic | 92.032% | 7.5% | 0.59631 |
| Abelian SO(2) | 10.290% | 0% | 0.99433 |

The live-versus-frozen comparison produced two wins, two losses and 36 ties. Its mean advantage was `0.00095238`, with `p_holm = 0.877231`.

This is an honest null on the tested clean composites. There is no demonstrated clean-world accuracy benefit from adaptive bonds here. The frozen control also produced excellent separation.

The F17 dimension control passed with SO(9) accuracy `98.713%` versus SO(6) accuracy `60.968%`.

#### Exact diagnosis of the bootstrap behavior

I reconstructed every extreme resample in the four disputed comparisons.

| Comparison | Positive worlds | Extreme draws / 100,000 | Raw p | Holm p | Bounded-mean diagnostic p |
|---|---:|---:|---:|---:|---:|
| Z15 mod 3 | 19/20 | 12,013 | 0.120139 | 0.480555 | 0.200408 |
| Z15 mod 5 | 19/20 | 35,884 | 0.358846 | 0.717693 | 0.078929 |
| Z21 mod 7 | 18/20 | 12,021 | 0.120219 | 0.480555 | 0.108416 |
| Maximum-cosine separation | 40/40 | 4,298 | 0.042990 | 0.214948 | 0.446862 |

The correspondence was exact:

- Z15 mod 3 extreme draws omitted worlds 5 and 7.
- Z15 mod 5 extreme draws omitted world 5.
- Z21 mod 7 extreme draws omitted worlds 2 and 6.
- Pooled separation extreme draws omitted Z15 worlds 5 and 7 and Z21 world 11.

For each comparison, **every such omission produced an extreme draw, and every extreme draw had that omission pattern**.

The corresponding omission probabilities closely match the observed frequencies. For example, `(18/20)^20 ≈ 0.12158` and `(19/20)^20 ≈ 0.35849`.

No resample in these four comparisons crossed the explicit `1e-15` zero-standard-error branch. The instability arose inside the ordinary studentized calculation. Z15 mod 3 extreme-draw standard errors ranged from approximately `2.70e-15` to `1.15e-14`.

The resulting studentized confidence intervals include lower endpoints around `−1.21e11` and `−3.50e11` for the two Z15 contrasts, despite the mathematical contrasts being bounded by `[-2,2]`.

**Publication boundary.** This is a serious finite-sample limitation of the chosen inference procedure. The favorable signs and Wilcoxon diagnostics describe a compelling pattern, but they cannot retrospectively replace the registered pooled-mean inference. The bounded-mean diagnostics also fail the registered significance threshold. Gate 2 must remain failed.

### 5. Gate 3 — Perfect observed accuracy with insufficient comparative evidence

| Arm | Accuracy | Mean commutator error | Mean lie/true weight ratio |
|---|---:|---:|---:|
| Live InfoNCE | 100.000% | 0.076352 | 0.010431 |
| Huber IRLS Procrustes | 93.315% | 1.053389 | 0.308510 |
| Huber flow | 98.275% | 0.847932 | 0.328603 |
| Tukey flow | 93.269% | 1.112796 | 0.309843 |
| Live Nematic | 97.259% | 0.358655 | 0.055665 |
| Frozen-K InfoNCE | 67.469% | 2.184951 | 1.000000 |

The living arm achieved perfect arithmetic accuracy and exact generator recovery in all 32 worlds.

The repaired Huber IRLS baseline achieved 25 ties, seven losses and zero wins against the living arm. The registered comparison gave:

- Mean advantage `0.06685082`.
- `p_raw = p_holm = 0.060429395706042936`.
- Wilcoxon `p = 0.015625`.
- Bounded-mean diagnostic `p = 0.5959853`.

The failure is real under the locked criterion. Only 34 of the 6,042 extreme bootstrap draws were zero-variance resamples. The principal limitation is sparse and heterogeneous improvement against an effective rival.

Against matched Huber flow, live InfoNCE achieved approximately `11.1×` lower mean commutator error and `31.5×` lower mean lie retention. Both primary comparisons passed with `p_holm = 7.99992e-5`. The matched accuracy comparison remained inconclusive.

**Verdict:** Strong empirical geometric and suppression advantages coexist with insufficient evidence for universal predictive superiority.

### 6. Gate 4 — Genuine recovery with meaningful exceptions

#### Curvature kick

| State | Accuracy | Mean commutator error |
|---|---:|---:|
| Clean settled | 100.000% | `4.98785e-7` |
| Immediately kicked, independently scored | 81.503% | 2.168846 |
| Frozen-R continuation | 79.042% | 2.168846 |
| Live continuation | 100.000% | `1.95635e-6` |

The perturbation was physically substantial and the two continuation arms received identical perturbed states. The live system recovered the measured relationship and predictive performance.

The final multiplication matrices did not literally return to their original entries. Mean Frobenius displacement from the pre-kick matrices remained approximately `0.6274` on F13 and `0.5476` on F19. Gauge freedom makes functional recovery the appropriate claim.

The frozen-R reference cannot repair a matrix-only commutator error by construction. Its accuracy comparison remains informative. A matched adaptive-R, frozen-K continuation would be needed to isolate a specific contribution of bond plasticity to kick recovery.

#### Online betrayal

| Arm | Accuracy | Mean commutator error | Betrayed/true weight ratio |
|---|---:|---:|---:|
| Live | 98.197% | 0.287607 | 0.091807 |
| Frozen K | 86.955% | 1.843121 | 1.000890 |
| Ungated CLR | 90.039% | 1.747593 | 1.000533 |
| Huber | 98.117% | 0.826452 | 0.347304 |

All primary tests passed. The largest adjusted p-value was `0.0052599474`. Accuracy versus Huber remained an inconclusive secondary comparison, `p_raw = 0.157938`.

Independent mechanistic checks found:

- All 64 selected bonds were genuinely established before betrayal.
- Their initial mean strengths were `1.105529` and `1.103782`, with minima `1.087754` and `1.054448`.
- All 64 immediate post-betrayal alignments fell below `4/4.6`.
- All 64 had strictly negative initial predicted CLR drift.
- All 64 ended weaker than their pre-betrayal strengths.

**Important exception.** F13 world 0 ended at only `43.590%` accuracy, with commutator error `1.95951`. One betrayed bond retained strength `0.851056`, and its final alignment exceeded the threshold. F13 world 10 also remained imperfect.

The evidence establishes substantial average recovery and conditional immediate negative drift. It does not establish universal or irreversible cauterization.

The Huber continuation shares the same physical starting arrays but evaluates its own robust objective. Its objective value should not be described as bit-identical to the living free-capital objective.

### 7. Gate 5 — Strong shadow elimination alongside difficult S4 failures

| Arm | Group accuracy | Primary shadows | Mean partial relation error | Lie/true ratio |
|---|---:|---:|---:|---:|
| Live InfoNCE | 97.146% | 0/40 | 0.099541 | 0.028454 |
| Live Nematic | 86.042% | 38/40 | 0.099614 | 0.319977 |
| Huber flow | 99.247% | 0/40 | 0.349713 | 0.364103 |
| Tukey flow | 93.920% | 0/40 | 0.384904 | 0.383223 |
| Frozen-K InfoNCE | 71.372% | 0/40 | 0.895033 | 1.000000 |

The primary shadow result is robust under the registered definition:

- Exact McNemar `p_raw = 7.2759576e-12`.
- Holm-adjusted `p = 8.7311491e-11`.
- Live versus Nematic accuracy `p_holm = 0.0056699433`.
- Maximum-cosine separation improved in all 40 worlds.

The secondary all-observation shadow definition identified **zero shadows in both arms**. This apparent reversal is expected because rejected false observations depress all-observation alignment. Both definitions must be disclosed.

An additional numerical finding strengthens the interpretation of the Nematic collapse. On A4, 344 of 560 Nematic held/composition queries had top-two score margins below `1e-8`, including 85 below `1e-12`. The minimum corresponding live InfoNCE margin exceeded `0.499`. High nearest-site accuracy can therefore coexist with nearly indistinguishable representations.

#### The three imperfect S4 worlds

| World | Production seed | Midpoint accuracy¹ | Final accuracy | Final relation error | Weakest true K | Strongest false K |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 300165 | 36.944% | 45.000% | 0.85958 | 0.42572 | 0.90621 |
| 1 | 300166 | 50.278% | 48.889% | 1.25333 | 0.01024 | 0.86586 |
| 17 | 300182 | 41.528% | 91.944% | 0.79109 | 0.03041 | 0.71566 |

¹ Computed from the archived midpoint snapshots of the final-capital-selected trajectories, avoiding restart-selection confusion.

Both Huber and Tukey flow achieved perfect accuracy on these three worlds.

The trajectory reconstruction supports premature suppression of genuine bonds as a plausible mechanism in worlds 1 and 17. World 0 instead shows substantial retention of a misleading bond. World 17 was still improving appreciably at the cutoff, with reconstructed terminal continuous capital slope approximately `0.0251`.

Calling all three permanently trapped by early pruning would overstate the evidence.

The two decisive failed comparisons are:

| Required comparison | Result |
|---|---:|
| Accuracy versus Tukey flow, 10 wins / 3 losses | `p_holm = 0.28326717` |
| Relation fidelity versus Huber flow, 37 wins / 3 losses | `p_holm = 0.03101969` |

Huber flow has approximately `3.51×` higher mean partial relation error and `12.80×` higher mean lie retention. It nevertheless achieves higher observed accuracy, zero primary shadows and perfect pooled edge-ranking AUROC.

This is a genuine tradeoff between predictive accuracy, geometric fidelity and suppression strength. The Huber residual penalty is convex in residual magnitude. The full coupled manifold optimization remains nonconvex.

### 8. Gate 6 — Strong causal evidence for edge-specific bond memory

| Fork arm | Group accuracy | Mean partial relation error | AUROC |
|---|---:|---:|---:|
| Live continuation | 95.885% | 0.142982 | 0.996250 |
| Preserved and held K | 95.097% | 0.293602 | 0.994276 |
| Scrambled and held K | 57.069% | 1.082512 | 0.516990 |

I independently reproduced every selected scramble permutation from its seed and confirmed:

- Bit-identical pre-intervention site, gauge, bond and capital snapshots.
- Identical restart choices selected using pre-intervention capital.
- Exact per-operator sorted bond equality.
- Exact preservation of the held bond arrays.
- Bit-identical restored versus ordinary living endpoints.

Both accuracy comparisons yielded 34 positive differences and zero negative differences. Preserved-versus-scrambled relation fidelity yielded 39 positive differences and one negative difference. All three adjusted p-values were `2.99997e-5`.

The ordinary living endpoint additionally achieved `AUROC = 0.99828947` and mean lie retention `0.02845412`.

**Causal interpretation.** The assignment of bond strengths to specific observed edges contains functionally useful information beyond the overall distribution of strengths. The preserved-versus-scrambled held comparison is particularly strong because continued bond adaptation is disabled on both sides.

**Boundary.** This establishes the importance of the existing assignment relative to scrambling. It does not establish that continuing plasticity is necessary after the fork, that persistent memory beats every instantaneous estimator, or that the information stored in bonds cannot be reconstructed from the contemporaneous geometry.

The registered live fork and ordinary living endpoint select restarts at different times. Their restart choices differed in 10 of 40 worlds. Their performance figures must remain distinct.

### 9. Mandatory publication caveats

These qualifications should accompany the result in the experiment README, Geometry of Number documentation and user-facing report.

1. **Preserve the strict failure.** Report `FAIL 3/6` prominently, including every failed comparison. Avoid retroactive changes to thresholds, estimands, bootstrap handling or multiplicity families.

2. **Maintain the empirical tier.** The formal packet is kernel-verified. The simulator, finite-step convergence, predictive results, robustness and causal interpretation remain empirical.

3. **Bound the shadow theorem correctly.** The formal inequality compares the InfoNCE penalty under uniform exact-collision and separation premises. It does not prove global convergence, total-capital dominance or avoidance of every isolated collision. The theorem's nearby prose suggesting total-capital superiority at equal edge alignment requires the other capital terms to be equal or otherwise bounded as well.

4. **Preserve the Lean-to-Python mapping.** State the Nematic coefficient scaling, additive maintenance-reference offset, positive numerical floor and discrete midpoint/Cayley approximation.

5. **Explain the shadow proxy.** The registered binary endpoint combines collision proximity with true-observation alignment. A badly fitting collapsed system can escape this indicator. Report continuous maximum cosine, both alignment measures and both shadow definitions.

6. **Qualify statistical inference.** The studentized bootstrap is approximate and visibly unstable for nearly degenerate distributions. The bounded-mean diagnostics and signed-rank diagnostics remain secondary. McNemar exactness assumes discordant-pair sign symmetry. Holm correction operates within each registered gate.

7. **Disclose composition overlap.** Independently verified `3,878/5,472 = 70.87%` of reported composition queries had both true constituent transitions individually observed. The shock-family overlap figures refer to the clean starting observations. After betrayal, the corresponding counts become `249/416` and `375/608`. Composition performance cannot uniformly be described as recovery from wholly unseen constituent transitions.

8. **Preserve evidence of genuine extrapolation.** On the subset missing at least one constituent transition, live InfoNCE achieved `351/375` clean composite, `298/298` corrupted prime and `478/504` symmetry composition answers. These are additional exploratory diagnostics.

9. **State the corruption denominator.** The registered `frac_lie = 0.25` specifies lies relative to the number of true observations, with discrete rounding. It is not a uniform 25% fraction of the final observation set.

10. **Distinguish robust comparators.** Huber weights have a structural positive lower bound on unit-sphere residuals. Report the redescending Tukey comparisons alongside Huber, and distinguish IRLS Procrustes from matched continuous flow. Their regularizers, initialization streams and computational procedures differ.

11. **Limit dimensional and group claims.** SO(2) changes both commutativity and dimension. S4 is evaluated in SO(6), and the three power relations are necessary partial constraints. The experiment does not establish unique faithful recovery of a complete group presentation or physical three-dimensional coordinates.

12. **Limit recovery claims.** Kick recovery is functional and geometric. Betrayal survival is imperfect. Report the difficult F13 worlds and the surviving misleading bond. The instantaneous negative-drift theorem gives no permanent elimination guarantee.

13. **Limit memory claims.** The scramble fork establishes sensitivity to correct edge-strength assignment. Restoration is a no-evolution reversal-and-restore integrity check. It does not demonstrate recovery following sustained scrambled dynamics.

14. **Label the S4 explanation as a hypothesis.** The observed false-bond retention, genuine-bond suppression, varying restart choices and continued terminal evolution support several possible explanations. A matched intervention delaying or moderating early suppression is needed to establish causality.

15. **Keep the generalization boundary explicit.** These are small synthetic finite worlds, fixed operation families, finite integration horizons and five-restart selections. Their results cannot establish universal arithmetic discovery, universal group recovery or general intelligence.

### 10. Source references

- [Registered protocol](experiments/geometry_of_number/faithful_crystal/PROTOCOL.md)
- [Physics and integrator, lines 223–398](experiments/geometry_of_number/faithful_crystal/physics.py:223)
- [World construction and split isolation](experiments/geometry_of_number/faithful_crystal/world.py:87)
- [Perturbation and causal fork execution](experiments/geometry_of_number/faithful_crystal/run.py:272)
- [Independent scoring and inference target](experiments/geometry_of_number/faithful_crystal/score.py:404)
- [Formal shadow-gap theorem](experiments/geometry_of_number/faithful_crystal_proof/FaithfulCrystal.lean:327)
- [Formal continuous ascent theorem](experiments/geometry_of_number/faithful_crystal_proof/FaithfulCrystal.lean:562)
- [Archived report](results/geometry_of_number/faithful_crystal/run/report.json)

**Final recommendation:** Accept the archived scientific result with the qualifications above. Preserve the failed gates without modification. The parent’s full bit-exact replay remains the outstanding independent custody check.
