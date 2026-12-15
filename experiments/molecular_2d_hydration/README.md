# I5G · Can a molecular match survive a change of words?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Yes, for these two ways of describing hydration. With no molecule names on either side, a map fitted on descriptions of how favorable hydration is assigned descriptions of free energy change correctly to **89 of 121 new molecular pairs**. Reversing the wording gave **75 of 121**. Both directions cleared the locked test. Restricting the comparison to two favorable transfers left clear evidence in just the first direction.

**PRELIMINARY / EXPLORATORY** · The simplest strong explanation starts with chemistry. Ordering pairs by calculated logP, a measure of preference for an organic phase over water, gave **104 of 121**. The 2D input includes this descriptor. A shared ordering of just five labels also worked. The experiment supports supervised transfer to a second verbal scale of an independently measured property. It leaves open whether the map uses anything more than an ordering that correlates with ordinary molecular features.

[Interactive figure](../../results/molecular_2d_hydration/comparison.html) · [Protocol](PROTOCOL.md) · [Pre-run review and independent replay](REVIEW.md) · [Reproduce](REPLAY.md) · [Raw score summary](../../results/molecular_2d_hydration/scores/report.json) · [SHA-256 manifest](../../results/molecular_2d_hydration/receipts.sha256)

## What had to transfer

**PRELIMINARY / EXPLORATORY** · [I5F](../molecular_2d_properties/README.md) compared natural descriptions of samples with potentially different physical forms. Here every observation concerns transfer from gas to water. We took experimental hydration free energies from [FreeSolv](https://github.com/MobleyLab/FreeSolv/blob/6c7d19b4b565537365ffd22006aa2cd4643200c6/database.txt), a [curated compilation](https://doi.org/10.1007/s10822-014-9747-x). We converted five ranges into [two authored scales](../../results/molecular_2d_hydration/panel/texts.json). For example, −4 to below −2 kcal/mol corresponds to “Hydration is moderately favorable” in A and “Moving from gas into water causes a fairly small drop in free energy” in B. These are ten verbal labels shared by many molecules. Neither wording supplies independent measurements.

**PRELIMINARY / EXPLORATORY** · The map received 48 pairs of reference structures and their correct assignments. For each held-out pair it received two structures and two candidate phrases. The assignment with the higher score wins. Swapping just the phrases for their equivalents on the other scale left the fitted map unchanged. This tests joint assignment, without model intervention, generated answers, guessing an energy from scratch or fitting a map from A to B.

**PRELIMINARY / EXPLORATORY** · Each molecular query starts as a 2D graph inserted independently into a 512D bath of 100,000 structures. Its 25 incident edges adapt over eight CLR updates, with relative edge motion 0.311. No energy, text or band enters insertion. The supervised partial isometry maps directions between pairs in a 32D molecular chart into a four-dimensional span of text differences. We separately used Qwen2.5-7B block seven and a standalone 1,024D ZeroNN language atlas built from a 9.2B-token pool. The latter needs no LLM.

**PRELIMINARY / EXPLORATORY** · The 338 selected identities were absent from the 113,074-key 2D history. Of the 242 test structures, 164 have ECFP4 similarity ≥0.40 to an unlabeled bath anchor. Pretraining overlap is unknown. The largest similarity between selected structures was 0.6842. Within each pair, heavy-atom counts match exactly and masses differ by at most 10% relative to the lighter molecule, with median test gap 1.47%. Selection required different bands and well-separated energies. The smallest test gap was 2.03 kcal/mol. The panel represents deliberately separated pairs. FreeSolv flagged default uncertainties for 220 of 242 test entries and combines measurements from different studies. Common physical process does not ensure identical laboratory conditions.

## Locked comparisons · PRELIMINARY / EXPLORATORY

Each positive margin favors the correct assignment. The primary statistic subtracts the mean of 999 fits with random swaps inside reference pairs. Intervals resample whole test pairs 10,000 times, conditional on these references and swaps. Tail fractions include the real fit. All four Qwen comparisons met the joint criterion. They share the same observations.

| Qwen fit → test | Correct | Shuffled accuracy | Margin gain [paired 95% interval] | Upper tail |
|---|---:|---:|---:|---:|
| A → A | 86/121 | 49.74% | +0.16108 [0.11554, 0.20743] | 0.001 |
| B → B | 77/121 | 49.62% | +0.13461 [0.08597, 0.18317] | 0.001 |
| A → B | 89/121 | 49.54% | +0.03946 [0.02782, 0.05121] | 0.001 |
| B → A | 75/121 | 49.72% | +0.03057 [0.01617, 0.04477] | 0.007 |

**PRELIMINARY / EXPLORATORY** · Changing the wording reduced the score magnitude sharply, even where accuracy rose. The intended phrase ordering ranked third out of 120 by mean margin for each crossed Qwen direction. Two alternative assignments did better in each case. The ordinal rank is descriptive. Arbitrary reassignments need not have equal plausibility.

### Can the map distinguish two favorable transfers? · PRELIMINARY / EXPLORATORY

The nonnegative band is the only B phrase with 15 tokens. The other four all have 14. All five A phrases have six. Both tokenizers give these counts. Excluding that band removes the easiest sign contrast and matches lengths. We retained the full-panel maps, so the references still include the nonnegative band.

| Fit → test | Correct on 83 pairs | Margin gain [paired 95% interval] | Intended rank among 24 |
|---|---:|---:|---:|
| Qwen A → B | 58/83 | +0.03302 [0.01862, 0.04837] | 3 |
| Qwen B → A | 43/83 | +0.01439 [−0.00219, 0.03129] | 3 |
| ZeroNN A → B | 42/83 | −0.00005 [−0.02334, 0.02412] | 13 |
| ZeroNN B → A | 45/83 | +0.00923 [0.00124, 0.01728] | 3 |

**PRELIMINARY / EXPLORATORY** · In the full panel, ZeroNN moved both mean margins in the right direction. A → B gained 0.02192 [0.00233, 0.04131] with upper tail 0.049 and rank 30/120. B → A gained 0.03101 [0.01945, 0.04288] with upper tail 0.003 and rank 5/120. Its accuracy gain interval included zero for A → B. These are secondary comparisons. On the 83-pair subset even the positive B → A interval came with an upper tail of 0.093.

## Which ingredients mattered? · PRELIMINARY / EXPLORATORY

| Representation | A → A | B → B | A → B | B → A |
|---|---:|---:|---:|---:|
| Adaptive query → Qwen | 71.07% | 63.64% | 73.55% | 61.98% |
| Adaptive query → ZeroNN | 71.90% | 65.29% | 58.68% | 63.64% |
| Fixed edges → Qwen | 73.55% | 64.46% | 74.38% | 61.98% |
| ECFP4 → Qwen | 72.73% | 71.90% | 67.77% | 67.77% |
| Descriptors → Qwen, 12D | 79.34% | 78.51% | 76.03% | 78.51% |
| Adaptive query → Qwen, 12D | 66.12% | 60.33% | 66.94% | 66.12% |
| Weighted token counts | 71.07% | 63.64% | 69.01% | 46.28% |
| Eight random dictionaries, mean | 71.18% | 63.74% | 45.35% | 47.83% |
| Disjoint orthonormal labels | 72.73% | 72.73% | 50.00% | 50.00% |
| Shared scalar ordering | 74.38% | 74.38% | 74.38% | 74.38% |

**PRELIMINARY / EXPLORATORY** · The scalar ordering supplies identical band order on both sides by construction. Comparing just mass gave 51.24%, while calculated logP gave 85.95%. Each comparator learned a sign on the references. The [post hoc breakdown](../../results/molecular_2d_hydration/diagnostics.json) shows that Qwen A → B and B → A correctly assigned 11 and 12 of the 17 pairs missed by logP, respectively. On the 104 logP hits they scored 78 and 63. Selecting on the comparator's errors makes that first subgroup unsuitable for claiming independent information or incremental predictive value.

**PRELIMINARY / EXPLORATORY** · The count vectors share only a period. Normalization changes its weight slightly, enough to yield 69.01% accuracy with just a 1.87 × 10⁻⁸ real mean margin and three ties in A → B. One of eight random dictionaries reached 69.42% and 68.60% in the two directions with margin gains of 0.00439 and 0.00420. A favorable accuracy in isolation can follow a weak shared direction. There is no demonstrated adaptive-edge advantage, language-specific necessity or global isometry.

## What Lean establishes

**PROVEN (Lean 4)** · [Five checked statements](lean/README.md) explain why fitting and evaluating with the same arbitrary codes is insufficient. Rotating both predictions and candidates preserves scores. With predictions held in the fitted contrast span, a new contrast orthogonal to that span gives a tie. Conversely any nonzero margin requires some shared direction, even if the assignment is wrong. The maps here use unit differences, so dividing each final contrast by its positive length leaves this zero criterion unchanged.

**PRELIMINARY / EXPLORATORY** · Every prediction was formed in the fitted span. The largest error reconstructing reference contrasts from the retained basis was below 3.5 × 10⁻¹⁵. Disjoint labels tied on all crossed comparisons. The numerical check is separate from the proof.

**HYPOTHESIS** · Replicate on new measured pairs with both energies negative. Match on calculated logP as well as size before seeing outcomes. Fit on disjoint references and evaluate previously unused phrasings in both directions. Require positive conditional margins in both directions and compare with the shared ordinal baseline before claiming transfer beyond generic ordering.
