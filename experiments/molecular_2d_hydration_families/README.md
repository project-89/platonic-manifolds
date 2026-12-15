# I5I · Can a 2D structure pick the right hydration description across four wordings?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · The Qwen map assigned the correct descriptions to **29 of 43** new pairs with indirect hydration estimates. It got **15 of 20** right when calculated logP, a measure of preference for an organic phase over water, pointed the wrong way. The average advantage over shuffled reference fits remained positive after removing any one wording. The seven separate pairs with direct measurements gave **4 of 7**.

**PRELIMINARY / EXPLORATORY** · The most informative result came from a simpler control. Fifteen ordinary molecular descriptors mapped to Qwen reached **79.58%** weighted accuracy, including 18/20 reversals correct. The adaptive 2D manifold reached **68.80%**. With standalone ZeroNN language vectors, descriptors reached **69.29%** and the adaptive manifold **50.10%**. These comparisons suggest that the molecular representation can obscure information already accessible to the language readout. A geometry unique to the adaptive mechanism remains unestablished.

[Compare panels](../../results/molecular_2d_hydration_families/comparison.html) · [Locked protocol](PROTOCOL.md) · [Independent checks](REVIEW.md) · [Replay and sources](REPLAY.md) · [Per-arm results](../../results/molecular_2d_hydration_families/scores/report.json) · [SHA-256 manifest](../../results/molecular_2d_hydration_families/receipts.sha256)

## What a correct answer means

**PRELIMINARY / EXPLORATORY** · Take two structures and the two correct energy ranges in words. Which range belongs to which structure? No molecular name or description enters the query. We supply the set of candidate ranges. We also supply the correct associations on 48 earlier FreeSolv reference pairs. The result measures supervised transfer between 2D features and anonymous descriptions of a physical property. It leaves generation, causal steering, absolute energy prediction and the existence of an isometry open.

**PRELIMINARY / EXPLORATORY** · We reused four scales from [I5G](../../results/molecular_2d_hydration/panel/texts.json) and [I5H](../../results/molecular_2d_hydration_matched/texts.json). Each describes the same five bands. A map fitted to how favorable hydration is can be tested on how much free energy changes. Each of four maps used its own wording and was evaluated on the other three. Average the twelve signed margins before awarding one decision per pair. We compared that result with 999 fits that randomly swapped the two reference assignments in each pair, sharing the same swaps across wordings. Tails count the real fit and all swapped fits with at least its mean signed margin. They describe reference alignment conditional on this panel.

**PRELIMINARY / EXPLORATORY** · Each new molecule entered the existing 100,000-anchor, 512D bath independently. Its 25 query couplings evolved for eight updates. Relative edge motion was 0.306. The anchor bath stayed fixed. The 32D chart and polar fits used the 96 references alone. Qwen2.5-7B block seven and the 1,024D, 9.2B-token ZeroNN atlas supplied separate frozen language readouts. The atlas path uses no LLM. Both used archived phrase vectors. These tests measure readout quality, without a claim about coherence capital.

## How far the evidence travels

**PRELIMINARY / EXPLORATORY** · Only seven new direct pairs met the matching and diversity requirements. We therefore locked an indirect primary analysis before scoring, using [Sander V](https://doi.org/10.5194/acp-23-10901-2023) and [UFZ type 2](https://www.ufz.de/index.php?en=20939&pub_id=25888) estimates derived from vapor pressure and solubility. Each collection gets half of the combined weight. Within each collection the two strict logP orderings get equal weight, leaving the observed tie fraction intact. A monotone logP rule then earns exactly 50%. Raw counts are unweighted.

| Qwen with adaptive inputs · PRELIMINARY / EXPLORATORY | Correct | Weighted | Margin gain | Swap tail |
|---|---:|---:|---:|---:|
| Indirect primary | 29/43 | 68.80% | +0.01952 | 0.043 |
| Sander V | 13/18 | 72.66% | +0.02456 | 0.043 |
| UFZ type 2 | 16/25 | 64.94% | +0.01448 | 0.144 |
| Indirect, logP reversed | 15/20 | 75.10% | +0.01535 | 0.113 |
| Indirect, distant from earlier hydration panels | 13/22 | 60.19% | +0.01922 | 0.063 |
| Indirect, excluding three source or chemistry concerns | 27/40 | 69.45% | +0.02211 | 0.036 |
| Separate direct UFZ type 1 | 4/7 | 70.00% | +0.04341 | 0.004 |

**PRELIMINARY / EXPLORATORY** · The primary test passed its full conjunction. The unshuffled margin averaged 0.01944 versus −0.00008 after swapping. Weighted accuracy after swapping was 49.97%. Both collections had positive gains, as did all twelve individual routes. Dropping A, B, C or D gave gains of +0.01519, +0.01890, +0.01802 and +0.02597 respectively. Their tails were 0.053, 0.054, 0.055 and 0.023. The lock required a tail ≤0.05 only for the full primary panel. The reversal and omission checks required positive gains only. Qwen missed both logP ties. The intended labeling ranked second among the 24 permutations of the four favorable bands.

**PRELIMINARY / EXPLORATORY** · The 100 molecules had new connectivity keys, the same heavy atom count within each pair, mass ratio ≤1.10, logP gap ≤0.25 and distinct favorable bands separated by ≥2 kcal/mol. No multi-ring scaffold recurred across pairs. Maximum cross-pair ECFP4 similarity was 0.483. This limits close relatives. Independence remains uncertain. Fifteen Sander pairs share one citation. UFZ matches source category only. Fourteen molecules reached 0.50 similarity to a reference, and 71 reached 0.40 to an unlabeled anchor. The distant subset excludes close matches to any I5G or I5H molecule. The separate quality check removes two disagreements with direct measurements and one anhydride. See [audit details](REVIEW.md).

## Which representation carried the information?

| Indirect panel · PRELIMINARY / EXPLORATORY | Weighted accuracy | Correct on 20 reversals | Margin gain |
|---|---:|---:|---:|
| Adaptive 32D → Qwen | 68.80% | 15 | +0.01952 |
| Fixed edges 32D → Qwen | 67.04% | 13 | +0.01728 |
| ECFP4 32D → Qwen | 71.49% | 14 | +0.01768 |
| Adaptive 12D → Qwen | 68.22% | 13 | +0.02120 |
| Descriptors 12D → Qwen | 79.58% | 18 | +0.05939 |
| Adaptive 32D → ZeroNN | 50.10% | 10 | −0.00297 |
| Descriptors 12D → ZeroNN | 69.29% | 16 | +0.00929 |

**PRELIMINARY / EXPLORATORY** · The standalone adaptive-to-ZeroNN comparison missed its prediction (tail 0.789). The descriptor-to-ZeroNN control had a 0.155 tail. The descriptor-to-Qwen control had a 0.010 tail and ranked the correct assignment first. Controls used 199 swaps and remain descriptive. Different language geometries can have different margin scales. The shared ordinal control reached 41.89%, disjoint labels 50%, token counts 56.61% and the eight random dictionaries 30.79–64.06%. No comparison establishes superiority. Full per-route results are archived.

**PROVEN (Lean 4)** · [Four-wording identities](lean/README.md) show why the omission test matters. A positive average is possible with only three positive routes out of twelve. All four omission means are positive exactly when each wording's six incident routes average less than twice the full mean. The result applies to signed margins and linear contrasts, before converting them to wins.

**HYPOTHESIS** · Next, test what descriptors explain. On new data fit a reference-only projection that removes the 15-descriptor component from molecular coordinates. Compare descriptor-only, adaptive residual, fixed residual and combined predictions on the same held-out pairs, with the same wording average and separate language recipients. Require added value beyond the descriptor map under matched reference swaps. If the residual has no advantage, retain the simpler explanation.
