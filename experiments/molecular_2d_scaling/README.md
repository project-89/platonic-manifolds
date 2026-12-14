# 2D molecular geometry · How much data can a wider manifold use?

**M2D-01 · PRELIMINARY / EXPLORATORY · 14 December 2026**

## Story Emerging from the Data

**A wider manifold helped once there were enough structures to fill it.**
At 128 structures, going from 16 to 256 dimensions barely changed class
recall. At 768 structures the same change gained **2.31 percentage points**
with exactly the same 128 labeled references. The participation ratio at
256 dimensions rose from 18.6 to 120.4. The graph had more distinct
directions available to describe its molecules.

**Most of the gain came from additional labels.** Growing the graph from
128 to 768 structures gained **1.63 points** at fixed supervision. Using
the other 640 labels on that same graph added **9.00 points**. Recall at
fixed supervision flattened by 512 structures. A further 512 chemically
different, unlabeled structures gave no clear gain.

The strongest caution comes from the simple controls. Direct 2D similarity
beat the live representation on average. Freezing the query edges cost
nothing detectable at fixed supervision. Within a class, spelling was a
better predictor of frozen name vectors than the molecular geometry. A
paper can ask why a graph needs more dimensions as it grows. Claims about
adaptive superiority or recovery beyond names remain open.

[Interactive results](../../results/molecular_2d_scaling/scaling.html) ·
[Locked protocol](PROTOCOL.md) · [Iteration check](STEP_BUDGET.md) ·
[Reproduction](REPLAY.md) · [Independent audit](REVIEW_POST.md) · [3D handoff](R3D_HANDOFF.md)

## What we changed

All empirical results below are **PRELIMINARY / EXPLORATORY**. We reused
the 1,011-molecule R3D v1.1 development cohort for a purely 2D experiment.
A prediction is correct if the winning vote among the ten nearest
labeled neighbors matches the archived class. Macro recall gives each of the 27 classes equal weight.
This differs from the [408-molecule E7c steering experiment](../zero_nn_e7_frontier/README.md)
and from [matching E7c spelling profiles](../zero_nn_e7_frontier/NAME_ALIGNMENT_DEV.md).

Five fixed folds kept all 469 structure groups intact. Each molecule was
held out once per draw. No evaluation structure shared a connectivity
block or multi-ring Bemis–Murcko scaffold with an eligible training row.
The highest train–query ECFP4 similarity was 0.398. The same three nested
draws per fold served every graph size and width. The smallest reference
sets covered 25–27 classes. Missing classes stayed in the denominator.
Every live fit used Coherence Capital with p = ½ on the training graph.
Only the edges from each new query evolved under CLR. The median relative
change in those edges was 19.7%.

### Class-balanced recall with 128 labels held fixed

Percent correct, averaged over three draws. The final column uses every
available label on the **same** live coordinates, averaged over widths.
An asterisk marks the separate change in chemical composition.

| Structures | 16D | 32D | 64D | 128D | 256D | Mean, 128 labels | Mean, all labels |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 10.25 | 10.24 | 10.18 | 10.18 | 10.18 | 10.21 | 10.21 |
| 256 | 10.45 | 10.96 | 11.37 | 10.94 | 10.90 | 10.92 | 13.67 |
| 512 | 10.73 | 11.28 | 12.37 | 12.77 | 12.34 | 11.90 | 17.51 |
| 768 | 10.59 | 11.18 | 12.12 | 12.41 | 12.90 | 11.84 | 20.84 |
| 1,280* | 10.58 | 10.78 | 12.11 | 11.93 | 11.55 | 11.39 | 21.90 |

The separate extension uses 768 labeled molecules at most. It adds 512
from 632 eligible ChEMBL structures screened against the full main cohort.
The experiment changes graph normalization, neighborhoods and the anchor
solution together. Growth in labels also improves class coverage.

| Paired comparison | Recall change, percentage points | Conditional 95% range |
|---|---:|---:|
| Grow from 128 to 768, fixed labels, mean across widths | +1.63 | +0.69 to +2.72 |
| Widen from 16D to 256D, fixed labels, mean across main sizes | +1.08 | +0.53 to +1.65 |
| Extra width gain at 768 relative to 128, fixed labels | +2.38 | +0.89 to +3.88 |
| Add labels alone at 768, mean across widths | +9.00 | +6.30 to +11.78 |
| Grow structures and labels together from 128 to 768 | +10.63 | +7.75 to +13.76 |
| Add 512 further structures, keep 128 labels | −0.45 | −1.12 to +0.25 |
| Add 512 further structures, keep 768 labels | +1.06 | −0.17 to +2.31 |

Ranges are percentiles of 4,000 paired structure-group resamples of the
existing predictions with fixed inverse-class weights. They omit refit
uncertainty. These are descriptive comparisons on previously seen cohorts.
See [all contrasts and per-draw scores](../../results/molecular_2d_scaling/summary.json).

### Which part of the method helped?

Means across the 20 main cells, with the extension excluded. The raw kernel
uses graph size only to estimate the descriptor scales. Both fixed and
adaptive Capital share an anchor solution and labeled references. Only
the query insertion differs.

| Readout | 128 labels | All available labels |
|---|---:|---:|
| Direct E7c 2D similarities | **12.54%** | **18.93%** |
| Cosine between sparse edge profiles | 10.41% | 14.72% |
| Fixed Capital | 11.29% | 15.80% |
| Fixed edges rescaled to the live norm | 11.25% | 15.58% |
| Fixed supercritical strength | 9.95% | 12.88% |
| Live query CLR | 11.22% | 15.56% |

**HONEST NULL for an adaptation benefit.** At fixed labels, live minus
fixed was −0.07 points (−0.20 to +0.04) and live minus gain-matched was
−0.03 (−0.13 to +0.05). Against raw similarity the gap was −1.32
(−2.51 to −0.10). With all labels and 768 structures, live reached
24.26% at 256D, close to the direct kernel's 24.73%. In the separate
1,280 × 256 cell live reached 25.47%, raw 24.80% and fixed 25.97%.
That single comparison cannot establish a scaling threshold or an adaptive
advantage.

## How wide is the graph before we look at class predictions?

**Post hoc · PRELIMINARY / EXPLORATORY.** The [spectrum calculation](spectrum.py)
uses only training edges. It asks how many leading positive eigenvalues
carry 95% of the sum of squared positive eigenvalues. The cutoff was
chosen after the sweep. It provides a candidate rule for a future test.
The last two columns are participation ratios, which measure how evenly
the representation uses its available directions.

| Structures | Median width for 95% (range across 15 graphs) | Weight in first 16 | Weight in first 128 | Relaxed PR | Observed PR at 256D |
|---:|---:|---:|---:|---:|---:|
| 128 | 16 (15–17) | 95.42% | 100.00% | 18.16 | 18.58 |
| 256 | 34 (33–36) | 82.68% | 100.00% | 39.21 | 39.69 |
| 512 | 71 (66–73) | 64.80% | 99.58% | 80.12 | 81.15 |
| 768 | 106 (101–112) | 53.23% | 97.11% | 121.12 | 120.36 |
| 1,280* | 200 (194–208) | 36.56% | 87.66% | 225.68 | 173.92 |

**PROVEN (Lean 4)** · The [Foundation theorem and premises](../../docs/PLATONIC_FOLLOW_UPS.md#what-lean-establishes)
give a self-consistent positive-spectrum solution on the trace-constrained
problem at p = ½. **ALGEBRAIC IDENTITY** · For that Gram matrix proportional
to the positive part of the coupling, the participation ratio equals the
square of the sum of positive eigenvalues divided by their sum of squares.
The fitted anchor rows instead have unit norm and finite width. Their
participation ratio can lie on either side of this reference. Lean supplies
no empirical width or generalization guarantee. The change at 1,280 is
a useful warning against extrapolating from the smaller graphs.
[Per-graph eigenvalues](../../results/molecular_2d_scaling/spectrum.json)

## Can the geometry identify a molecule inside its class?

**PRELIMINARY / EXPLORATORY** · For each eligible pair we asked which of
two assignments to frozen BioMedBERT name vectors fit better. Each chart
used the same 128 training correspondences, projected to 16 dimensions.
The 5,752 overlapping pairs span 26 classes. We averaged within class
and then over classes and draws. An identical prediction for both members
always ties at 50%.

| Source | Bare name | Scrambled name |
|---|---:|---:|
| Live 2D | 57.96% | 51.65% |
| Fixed Capital | 57.78% | 51.86% |
| Sparse 2D profile | 59.25% | 51.45% |
| Spelling alone | 67.91% | 63.71% |

Live matching averaged 58.82% at 128 structures and 57.68% at 768.
Scrambling preserves much of the spelling information, including length.
This control cannot remove morphology. The fixed chart dimension also
limits what this endpoint says about extra source dimensions.

**Feasibility.** Requiring an unseen nonempty generic scaffold and no
listed name stem leaves 166 molecules in 123 groups across 24 classes.
At fixed supervision, mean class recall in this subset went from 9.10%
to 10.97% as the graph grew from 128 to 768. Only 113 of these molecules
have an eligible same-class partner in their fold, yielding 152 pairs
in 16 classes. Greedy selection without group reuse gives 39 pairs.
Shared training sets still create dependence.

For planning only, with independent binary decisions and no ties, a
one-sided exact binomial test at 5% rejects a 50% null from 26 wins
in 39 attempts. Its power at a true 60% is about 25%. Under those ideal
conditions 158 pairs and a cutoff of 90 wins give about 81% power.
The actual study needs a separate power calculation for paired gains over
spelling with scaffold clusters and multiplicity. These numbers cannot
justify treating overlapping pairs as independent.

## Did the solver have enough time?

**PRELIMINARY / EXPLORATORY** · 371 of 375 fits hit the 400-step limit.
Four met the step tolerance. We froze a [numerical check](STEP_BUDGET.md)
after observing those stop reasons and before looking at prediction scores.
The same four endpoint cells ran at a 1,600-step cap. Across those cells
the size effect changed from +1.53 to +1.57 points and the width effect
from +1.12 to +1.25 points with 128 labels. Both directions persisted.

| N × D | Recall at 400 → 1,600 | Median relative gradient at 400 → 1,600 | Converged out of 15 at 400 → 1,600 |
|---|---:|---:|---:|
| 128 × 16 | 10.25% → 10.27% | 1.29e−4 → 1.97e−6 | 1 → 14 |
| 128 × 256 | 10.18% → 10.21% | 1.49e−4 → 1.15e−5 | 0 → 3 |
| 768 × 16 | 10.59% → 10.54% | 3.51e−4 → 1.77e−6 | 0 → 11 |
| 768 × 256 | 12.90% → 13.08% | 7.85e−4 → 1.25e−4 | 0 → 0 |

32 of 60 longer fits still hit the limit. The result describes finite
iteration budgets. [Longer fits](../../results/molecular_2d_scaling/long_summary.json)
and [full grid diagnostics](../../results/molecular_2d_scaling/summary.json)
retain the stop counts and gradient ranges by size and width.

## Next experiment · HYPOTHESIS

Freeze a fresh, scaffold-disjoint 2D cohort. Vary graph size and label
budget independently. Compare fixed widths with the smallest width
covering 95% of each training graph's positive spectral weight, plus half
and double that width. Keep the raw kernel, fixed and gain-matched query
controls. Require a gain over spelling on the [residual name task](../../docs/PLATONIC_FOLLOW_UPS.md#decisive-study--hypothesis)
before claiming molecule-specific transfer. A width rule that misses the
fixed-width controls on new families should be retired. Compare 3D fields
on identical structures only after locking the 2D baseline.
