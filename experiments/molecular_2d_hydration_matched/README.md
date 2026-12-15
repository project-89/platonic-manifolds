# I5H · Can a molecular map survive matching on logP?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · Inconclusive** · The original Qwen maps still assigned 14 and 15 of 19 pairs correctly when molecular size and calculated logP were similar. One direction narrowly missed the locked shuffle threshold. A second set of phrasings gave 12 and 8 correct. The correspondence depends on which words define the task. This small panel leaves open how much information the map carries beyond ordinary chemistry.

**PRELIMINARY / EXPLORATORY** · The most informative split is where the usual chemical ordering points the wrong way. Across those six pairs the original maps got two and four right. In six other pairs the calculated logP values were effectively identical. One map got all six right. All six comparisons came from the same chemical family, so they give limited evidence for generalization.

[Interactive comparison](../../results/molecular_2d_hydration_matched/comparison.html) · [Protocol](PROTOCOL.md) · [Independent review](REVIEW.md) · [Reproduce](REPLAY.md) · [Full results](../../results/molecular_2d_hydration_matched/scores/report.json) · [Hashes](../../results/molecular_2d_hydration_matched/receipts.sha256)

## What changed

**PRELIMINARY / EXPLORATORY** · The [prior experiment](../molecular_2d_hydration/README.md) found that an ordering by calculated logP, which describes partitioning between an organic phase and water, gave 104/121 correct. LogP is one of the 15 descriptors in our molecular representation. This time the two structures in each pair have the same heavy-atom count. Among the 19 primary pairs the median mass gap was 1.32% and the median logP gap was 0.0962. Maximum gaps were 9.03% and 0.2351. Both transfers were favorable, with a median energy separation of 2.80 kcal/mol and minimum of 2.01. We selected on the measured separation and candidate bands. These are intentionally separated alternatives.

**PRELIMINARY / EXPLORATORY** · We kept the original 96 reference molecules, 32D molecular chart and partial isometries for the two [original scales](../../results/molecular_2d_hydration/panel/texts.json). A describes favorability of hydration. B describes a reduction in free energy. Two [additional scales](../../results/molecular_2d_hydration_matched/texts.json), C and D, describe preference for water over gas and how sharply energy falls on entering water. We fit C and D on the same reference molecules. Every trial compares two possible assignments of two known bands. Only the 2D graph enters the driven molecular insertion, whose 25 couplings adapt for eight updates against the fixed 100k bath. No names, energies or text enter the molecular features. These are supervised assignments, with no generation or LLM intervention.

## Where the new pairs came from

**PRELIMINARY / EXPLORATORY** · FreeSolv yielded only five candidate pairs of unused molecules under the size, logP and energy rules, three after excluding near-reference structures. We used [Sander’s measured Henry solubilities](https://doi.org/10.5194/acp-23-10901-2023) for an additional primary panel excluded from both FreeSolv and the 113,412-key 2D history. The [selection record](../../results/molecular_2d_hydration_matched/panel/panel.json) includes source lines, citations and PubChem IDs. Each structure is at ECFP4 similarity below 0.70 to all references. Sixteen of 38 have a neighbor at or above 0.40 in the unlabeled graph.

**ALGEBRAIC IDENTITY** · For an ideal gas and an infinitely dilute aqueous solution with equal concentration standard states, HRT is the water-to-gas concentration ratio for Sander’s SI solubility H. We used −RT ln(HRT) for the transfer free energy at 298.15 K, converted to kcal/mol. [Definitions and screening](PROTOCOL.md)

**PRELIMINARY / EXPLORATORY** · As a check on sign and units, median absolute disagreement with FreeSolv on 218 overlapping full InChIKeys was 0.090 kcal/mol, with 90th percentile 0.621. These compilations may share primary references. The overlap was excluded from the new Henry panel. Of its 38 structures, 37 had just one retained observation. Extrapolated values, chemical reactions in water and source-specific errors are possible. There are no common experimental error bars.

## Why matching by itself is insufficient

**PROVEN (Lean 4)** · [Five checked statements](lean/README.md) show why an arbitrarily small descriptor gap can still give perfect ordering. Assigning equal total weight to agreement and reversal forces exactly 50% accuracy for any strictly monotone ranker of the chosen scalar, giving ties half credit.

**PRELIMINARY / EXPLORATORY** · We ranked logP to six decimals. Seven pairs agreed with its usual direction, six reversed and six tied. Ties kept their observed weight of 6/19. We divided the remaining 13/19 equally between agreement and reversal. The logP baseline moved from 52.63% ordinary to 50% balanced accuracy. This outcome depends on known order strata. It is a diagnostic weighting, with no guarantee about continuous margins, nonlinear relationships or combinations of other descriptors.

## Both wording tests were inconclusive · PRELIMINARY / EXPLORATORY

A positive margin gain favors the correct assignment over reference swaps. The tail includes the real fit among 999 within-reference-pair swaps. The joint rule required both directions to have gains above zero, balanced accuracy above 50%, tails at most 0.05 and positive gains after each source-group omission. The eight connected groups link test pairs by shared studies or multi-ring scaffolds. The ranges below are sensitivity checks, not confidence intervals.

| Qwen fit → test | Correct | Balanced accuracy | Margin gain | Tail | Gain after omitting one group | Rank of 24 |
|---|---:|---:|---:|---:|---:|---:|
| A → B | 14/19 | 72.31% | +0.01966 | 0.055 | +0.0136 to +0.0254 | 4 |
| B → A | 15/19 | 78.07% | +0.02612 | 0.023 | +0.0179 to +0.0394 | 2 |
| C → D | 12/19 | 62.59% | +0.01271 | 0.051 | +0.0102 to +0.0149 | 4 |
| D → C | 8/19 | 40.66% | +0.00336 | 0.348 | +0.0002 to +0.0073 | 11 |

**PRELIMINARY / EXPLORATORY** · The original B → A direction alone met the individual criteria. For D → C a positive average gain coexisted with more wrong assignments than right ones. Magnitude and frequency measure different aspects of the scores. Neither joint test passed. We retained the planned thresholds and number of draws.

| Qwen assignments · PRELIMINARY / EXPLORATORY | A → B | B → A | C → D | D → C |
|---|---:|---:|---:|---:|
| logP agrees | 6/7 | 7/7 | 5/7 | 5/7 |
| logP reverses | 2/6 | 4/6 | 3/6 | 1/6 |
| logP tied, all polychlorinated biphenyl pairs | 6/6 | 4/6 | 4/6 | 2/6 |
| Excluding the six ties | 8/13 | 11/13 | 8/13 | 6/13 |
| Excluding all biphenyl, peroxide and cyclic imine flags | 5/8 | 7/8 | 5/8 | 4/8 |

## Controls · PRELIMINARY / EXPLORATORY

| Balanced accuracy | A → B | B → A | C → D | D → C |
|---|---:|---:|---:|---:|
| Adaptive query → Qwen | 72.31% | 78.07% | 62.59% | 40.66% |
| Fixed edges → Qwen | 72.31% | 83.77% | 67.48% | 40.66% |
| Direct fingerprint → Qwen | 47.18% | 41.92% | 41.48% | 31.70% |
| Physical descriptors → Qwen, 12D | 40.73% | 56.58% | 52.07% | 63.03% |
| Adaptive query → Qwen, 12D | 62.53% | 68.67% | 58.08% | 57.27% |
| Adaptive query → standalone ZeroNN | 68.67% | 26.00% | 52.82% | 47.18% |
| Weighted token counts | 46.74% | 52.51% | 53.26% | 41.92% |
| Eight random token dictionaries, mean | 43.64% | 53.53% | 50.99% | 57.06% |
| Disjoint labels | 50.00% | 50.00% | 50.00% | 50.00% |
| Shared ordinal labels | 52.38% | 52.38% | 52.38% | 52.38% |

**PRELIMINARY / EXPLORATORY** · Fixed edges equaled or exceeded adaptive accuracy on every planned comparison. The 1,024D standalone ZeroNN language atlas showed a reversal on B → A. A single favorable comparison would overstate the consistency of transfer. No advantage specific to living couplings, independent molecular semantics or global isometry follows.

**PRELIMINARY / EXPLORATORY · Separate samples** · The three new FreeSolv pairs gave 2, 3, 2 and 1 correct Qwen assignments in A → B, B → A, C → D and D → C order. Rematching prior FreeSolv test molecules into 33 pairs gave 18, 18, 16 and 19 correct. Those previous molecules were already studied, so we keep these descriptive results separate from new evidence.

**PRELIMINARY / EXPLORATORY · Post hoc** · [All sixteen combinations](../../results/molecular_2d_hydration_matched/wording/report.json) help separate the choice of reference wording from the test wording. With the same C test phrases, the four Qwen reference maps gave 11, 12, 11 and 8 correct assignments. With the D reference map fixed, the four test wordings gave 12, 13, 8 and 10. We make no additional discovery claim from this grid.

**HYPOTHESIS** · A larger replication could hold the measurement source constant within each pair, cap representation by scaffold family and average over predefined wordings. A benefit beyond simple ordering should persist on logP reversals across new chemical families.
