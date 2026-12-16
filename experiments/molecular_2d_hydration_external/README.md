# Does molecular similarity carry over to hydration?

## Story Emerging from the Data

We asked whether the way a molecule is built tells us how favorably it moves from gas into water. We also asked whether a rule fitted to descriptions of that process could tell which of two similar cases had the higher measured value.

**The answer was mixed.** On previously unscored compounds, molecules that were close in the structural map tended to have similar hydration measurements. This held up when we removed individual compounds and whole groups. The language rule struggled to order close cases. A simpler rule that knew only the order of the categories did at least as well on the strict sample.

There is a reason those findings can coexist. Knowing that two compounds are alike gives no direction to the difference. Our fixed word comparisons all combine into a single direction through the molecular map. That direction might work in some regions and fail in others. The next test should compare each molecule with nearby known examples and check whether that improves ordering on unrelated compounds.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · I5P** · [Protocol](PROTOCOL.md) · [Comparison](../../results/molecular_2d_hydration_external/comparison.html) · [Scores](../../results/molecular_2d_hydration_external/scores/report.json) · [Post hoc sensitivity](../../results/molecular_2d_hydration_external/influence/report.json) · [Review](REVIEW.md) · [Replay and source terms](REPLAY.md) · [Checksums](../../results/molecular_2d_hydration_external/receipts.sha256)

### What changed from the previous study?

**PRELIMINARY / EXPLORATORY** · [I5O](../molecular_2d_hydration_continuous/README.md) found that one group of 12 supplied nearly all the structure–hydration alignment. It also supplied the measured values to the text encoder. Here we eliminated that input and removed the requirement for a matching melting point. This tests hydration alone. We cannot claim that the effect holds at fixed melting point.

The source inventory contained 323 direct hydration identities after earlier exclusions. We removed the entire I5M candidate panel, kept 234 consistent structures and retained 73 after structural exclusions. They were screened previously and had never been scored in this series. These are new evaluations of existing compilations, with no new laboratory experiments. Direct refers to measured Henry or air–water partition data from which we derive hydration free energy.

We grouped compounds by direct source membership and the four negative bands separated at −6, −4 and −2 kcal/mol. A minimum of four members left 68 structures in nine groups. The 245 comparisons overlap. Each group gets equal weight for ranking. Group size and variation can affect contributions to centered kernel alignment (CKA).

### What went into each prediction?

**PRELIMINARY / EXPLORATORY** · Each test query used its 2D structure only, with 25 couplings adapting over eight updates against a fixed bath of 100,000 unlabeled structures in 512 dimensions. The relative edge motion was 0.267 across the full input panel. Frozen edges are a control. No test identity overlapped the bath by connectivity key. Of the 68 primary molecules, 32 reached ECFP4 similarity ≥0.40 to a bath entry. One reached 1.00 with different connectivity keys (query index 127 and bath index 27030). Exact exclusion leaves considerable structural familiarity.

On 48 prior FreeSolv reference pairs we fitted a map from the molecular chart to anonymous hydration descriptions in the 1,024D ZeroNN atlas. Reference bands provide supervision. We projected each test molecule onto a fixed contrast between the most and least favorable negative bands in held-out wording. Reference-only PCA reduced molecular coordinates to 32 dimensions. We averaged the 16 routes before ranking. No test value, test band, compound name or LLM entered the predictions. Source and measured bands enter the evaluation.

**PROVEN (Lean 4)** · [Three results](lean/README.md) show why ordering is a limited test of shared geometry. With linear maps and fixed contrasts, averaging the language scores is exactly equivalent to taking a dot product along one direction in the processed molecular coordinates. The formal result makes no claim about how well that direction predicts hydration.

### Primary results

| Strict panel · PRELIMINARY / EXPLORATORY | Score | Reassignment tail |
|---|---:|---:|
| Adaptive structure ↔ measurement, CKA | 0.1192 | 0.008 |
| Fixed structure ↔ measurement, CKA | 0.1202 | 0.008 |
| ECFP4 ↔ measurement, CKA | 0.0896 | 0.010 |
| Standardized descriptors ↔ measurement, CKA | 0.0264 | 0.309 |
| Adaptive structure → ZeroNN, correct ordering | 54.17% | 0.215 |
| Fixed structure → ZeroNN | 53.51% | 0.249 |
| ECFP4 → ZeroNN | 60.84% | 0.027 |
| Adaptive structure → rank alone | 56.91% | 0.104 |
| Adaptive structure → token counts | 47.81% | 0.648 |
| Molecular mass | 61.39% | 0.018 |
| Calculated logP | 63.37% | 0.006 |

**PRELIMINARY / EXPLORATORY** · The structural endpoint passed. The language endpoint missed both the test reassignments and the reference swaps (tail 0.283), so the joint test failed. The adaptive and ordinal directions had cosine 0.737 and agreed on 73.17% of decisions with equal group weighting. The paired difference favored ordinal by 2.75 percentage points. In the 139 comparisons with measurement ranges separated by at least 0.5 kcal/mol, ZeroNN got 48.87% and calculated logP got 73.16%. Control tails are descriptive. There is no demonstrated advantage from adaptation or language.

### How much did selection matter?

| Overlapping panels · PRELIMINARY / EXPLORATORY | Eligible | Adaptive CKA (tail) | ZeroNN order (tail) | Rank only |
|---|---:|---:|---:|---:|
| Strict primary | 68 | 0.1192 (0.008) | 54.17% (0.215) | 56.91% |
| Wider hydration bands | 71 | 0.0885 (0.027) | 57.18% (0.079) | 58.80% |
| Broader structural sample | 231 | 0.0636 (0.002) | 57.75% (0.010) | 55.84% |
| Strict structures, source only | 73 | 0.1599 (0.001) | 59.77% (0.010) | 58.28% |

**PRELIMINARY / EXPLORATORY** · Both endpoints passed in the broader sample and when we allowed comparison across hydration bands. Neither passed the added-language requirement. The broader sample changes size, composition and similarity simultaneously. The source-only comparison allows much larger gaps. These overlapping checks cannot isolate the cause of the change or replace the primary result.

**PRELIMINARY / EXPLORATORY · Post hoc** · The smallest remaining CKA contribution after leaving out a group was 0.0634 on the original scale. Recomputing centering and normalization after removing each individual gave a minimum of 0.0706. The minimum over all 2,278 two-molecule omissions was 0.0245, excluding groups that fell below four members. Sign stability allows substantial changes in effect size. When asked which of two neighbors was closer in hydration, the adaptive chart gave 55.52% (tail 0.017), fixed edges 56.27%, ECFP4 56.46% and mass 56.77%. The local ordering signal appears modest and is shared with simple comparators.

**HYPOTHESIS** · A local estimate from known molecules might preserve more of the useful structure than one global contrast. Compare both using the same reference labels. Hold out chemical families, select neighbors using structure alone and include fingerprint, descriptor, order-only and fixed-edge controls. An improvement that also appears without words would support a better molecular readout while leaving the language question open.
