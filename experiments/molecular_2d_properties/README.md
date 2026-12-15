# I5F · Can a 2D molecule pick out an anonymous physical description?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Yes, on a limited two-choice test with Qwen. Both alternatives were descriptions of liquids, or both were descriptions of solid forms. With the correct 96 reference pairings the molecular query picked the right description **114 times out of 192**. Reassigning those descriptions among references of the same physical state reduced average accuracy from **59.38% to 49.80%**. All 77 words in the selected vocabulary were checked. The language side has no drug names or naming stems.

**PRELIMINARY / EXPLORATORY** · This gives a concrete example of transfer from molecular structure to a property description without drug nomenclature. The standalone ZeroNN map gave the correct text a better average margin yet chose it only 97 times. Ordinary chemical descriptors also worked. The result supports a supervised relationship in this panel. We have no evidence here for a unique language geometry, a universal isometry or a benefit specific to adaptive couplings.

[Explore every group](../../results/molecular_2d_properties/comparison.html) · [Protocol](PROTOCOL.md) · [Independent review](REVIEW.md) · [Replay](REPLAY.md) · [Raw score summary](../../results/molecular_2d_properties/scores/report.json)

## What the map was given

**PRELIMINARY / EXPLORATORY** · In [I5E](../molecular_2d_orientation/README.md) some of the signal followed drug naming families. Here the target is an independently supplied description of the material. For example, the first group contains “dark red liquid”, “viscous liquid”, “bright yellow powder” and “pale yellow crystals”. These phrases came from the [PubChem description export](https://huggingface.co/datasets/liuganghuggingface/pubchem-mol-text/tree/3314680bb34241083e5edf9cc1c6b87c0be6e934) used in the earlier matrix. We removed generic openings, normalized punctuation and accepted only complete predicates in the fixed vocabulary. No property sentence was generated from the molecular features. The source gives descriptions of samples. Their temperature, purity and formulation are uncontrolled. The export lacks primary attribution for individual sentences.

**PRELIMINARY / EXPLORATORY** · We screened out 112,786 prior connectivity keys, including earlier prose tests and the 100,000-node molecular graph. The panel contains 288 distinct structures and texts with no repeated nonempty multi-ring scaffold and maximum pairwise ECFP4 similarity 0.6923. We used 48 references per state. Each held-out block contains two liquids or oils and two solid forms, all with equal token counts in both tokenizers. This selection uses broad state labels. The remaining 192 queries have no exact graph overlap, but 140 have graph neighbors at ECFP4 ≥0.40 and 15 share a multi-ring scaffold with a graph node. Pretraining overlap is unknown.

**PRELIMINARY / EXPLORATORY** · The molecular query is a 2D graph. Fingerprints, chemical keys and 15 descriptors supply 25 incident edges. The driven 512D query updates couplings for eight steps. Relative edge motion was 0.305 over the 288 insertions. Neither a target phrase nor a state label enters the insertion. The language side separately encodes each predicate using the mean of Qwen2.5-7B block-seven property token states or a weighted pool from the 9.2B-token, 1,024D ZeroNN atlas. In each arm, independent 32D PCA charts use the 96 references alone. A supervised orthogonal map uses the paired rows. The test ranks candidate vectors. There was no model intervention or generated answer.

## The primary test

**PRELIMINARY / EXPLORATORY** · We compared each molecule with both descriptions in its own state, scoring both query directions. A positive margin means the correct description has higher cosine than the alternative. The primary quantity was the mean Qwen margin with real pairings minus the average over 999 state-preserving reference shuffles. The matched margin was +0.04751 and the shuffled margin was −0.00184. Their **difference of +0.04936** had a paired 95% block interval of **[+0.01816, +0.08257]**. One shuffled mean equaled or exceeded the observed one, giving a descriptive upper-tail fraction of 0.002 including the real fit. This met the locked support criterion.

**PRELIMINARY / EXPLORATORY** · The corresponding accuracy gain was +9.58 percentage points [+3.24, +15.82]. The standalone ZeroNN margin difference was +0.03178 [+0.00061, +0.06361], but the accuracy difference was +0.70 points [−5.35, +6.85]. Margin measures how far a ranking moves. Accuracy counts whether it crosses zero. Intervals resample all 48 blocks as units 10,000 times, conditional on this reference set and shuffle bank. Only the first Qwen margin comparison was primary.

### Two-choice accuracy · PRELIMINARY / EXPLORATORY

| Readout and rival | Correct pairings | Shuffle within state | Shuffle freely |
|---|---:|---:|---:|
| Qwen · same state | 59.38% | 49.80% | 50.02% |
| Qwen · different state | 66.93% | 61.26% | 49.83% |
| ZeroNN · same state | 50.52% | 49.82% | 50.16% |
| ZeroNN · different state | 64.32% | 63.30% | 50.02% |

**PRELIMINARY / EXPLORATORY** · The same molecular predictions face both different-state rivals, one at a time. On those 384 choices, knowing only which reference descriptions describe liquids and solids already carries much of the signal. A nearest-centroid classifier for the two states in the molecular chart reached 68.75% across states. Heavy-atom count alone gave 53.65%. Each ties at 50% within a state by construction.

## What the math separates

**PROVEN (Lean 4)** · [The four-query identity](lean/README.md) separates the mean signed margin within a state W from the mean margin across states C. For two liquids and two solids, twice C minus W is exactly the dot product of the differences between the two groups' average predictions and average targets. A common target prototype cancels within a state. A prototype-only target ties both choices. This identity applies to final vectors and signed scores. It makes no accuracy or causal claim.

**PRELIMINARY / EXPLORATORY** · The group-mean term was 0.17026 in Qwen and 0.17666 in ZeroNN. All 10,781 fitted cross matrices retained the specified rank. The four-query identity agreed with direct calculation to 8.89 × 10⁻¹⁶ or better across all maps and groups. The terms can reflect any feature correlated with group membership.

## Which ingredients mattered?

### Controls · PRELIMINARY / EXPLORATORY

| Mapping | Same state | Different states |
|---|---:|---:|
| Adaptive query → Qwen, 32D | 59.38% | 66.93% |
| Frozen initial edges → Qwen, 32D | 57.81% | 66.67% |
| Direct ECFP4 → Qwen, 32D | 57.81% | 69.53% |
| Adaptive query → Qwen, 12D | 53.65% | 65.36% |
| 15 descriptors → Qwen, 12D | 60.42% | 71.61% |
| Adaptive query → ZeroNN, 32D | 50.52% | 64.32% |
| Adaptive query → weighted counts, 32D | 57.29% | 61.98% |
| Adaptive query → eight Gaussian token dictionaries, mean | 56.38% | 63.80% |
| Adaptive query → ZeroNN, 12D | 55.21% | 67.71% |
| 15 descriptors → ZeroNN, 12D | 60.42% | 72.14% |

**PRELIMINARY / EXPLORATORY** · Qwen's same-state difference against frozen edges was +1.56 points [−1.56, +4.69]. Token counts and Gaussian codes preserve repeated vocabulary. Descriptors include calculated size, lipophilicity and polarity proxies. The 12D control uses a matched-width adaptive comparison because the descriptor chart cannot support 32 dimensions. Common vocabulary and ordinary structure–property relationships remain plausible sources of transfer.

## How much survives identical form words?

**PRELIMINARY / EXPLORATORY · Post hoc** · A comparison within the solid group can still be a comparison of “crystals” with “powder”. We partitioned the original 96 pairs using exact sets of form words from the screening vocabulary. No new maps were fit. Across the whole panel, the Qwen map got both directions right on 32 pairs, one right on 50 and both wrong on 14.

| Rival description | Pairs | Qwen | State-preserving shuffle | ZeroNN |
|---|---:|---:|---:|---:|
| Same set of form words | 53 | 54.72% | 50.23% | 49.06% |
| Different form words in the same broad state | 43 | 65.12% | 49.27% | 52.33% |

**PRELIMINARY / EXPLORATORY** · Of the 53 pairs with identical form words, 45 are liquids and only eight are solids. Their Qwen accuracies were 57.78% and 37.50%, respectively. State and vocabulary are entangled in this partition. It cannot establish transfer of a specific attribute such as color or odor. [Subset indices and scores](../../results/molecular_2d_properties/forms.json)

**HYPOTHESIS** · For a stricter replication use an independent inventory with measurements for a specific property under comparable conditions. Hold the form word fixed, match molecular size, and test two independently worded descriptions of each property range. Require a positive within-form margin over shuffled pairings under both phrasings. Retain the direct descriptor and token controls and report both failures and successes.
