# I5J · Does the 2D manifold add information beyond ordinary descriptors?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · On the 39 new indirect hydration comparisons, the descriptor map assigned **32 of 39** pairs correctly with Qwen. It got **15 of 16** right even when the calculated logP ordering pointed the wrong way. Adding the residual molecular coordinates changed no decisions under one method. Under the other it changed one correct decision to an error on a pair with conflicting measurements. Neither method improved standalone ZeroNN. The locked added-value checks failed for both recipients.

**PRELIMINARY / EXPLORATORY** · The distinction matters for the paper. A supervised map can match structures with anonymous verbal descriptions of a physical property. Much of what makes that possible is already accessible using ordinary chemistry. This test found no incremental benefit from the adaptive representation for this task and these readouts. A residual could still carry information that a different readout or a different property exposes.

[Interactive comparison](../../results/molecular_2d_hydration_residual/comparison.html) · [Locked test](PROTOCOL.md) · [Independent review](REVIEW.md) · [Reproduce](REPLAY.md) · [All results](../../results/molecular_2d_hydration_residual/scores/report.json) · [Checksums](../../results/molecular_2d_hydration_residual/receipts.sha256)

## What was removed

**PRELIMINARY / EXPLORATORY** · We kept the 96 FreeSolv reference structures and four fixed ways of expressing the same energy bands from [I5I](../molecular_2d_hydration_families/README.md). We fitted each language map on 48 reference comparisons and scored each of the other three wordings, averaging 12 signed margins before deciding each pair. Only structure enters the molecular query. The reference assignments and the candidate descriptions supply supervision. Neither molecule names nor free generation enter the endpoint.

**PRELIMINARY / EXPLORATORY** · All 15 RDKit descriptors enter the baseline, including logP, mass, size, hydrogen bond counts, polar surface area and ring counts. The centered design has 14 independent directions. The adaptive insertion changes 25 couplings over eight updates on the 100,000-anchor bath. Relative edge motion was 0.295. We processed fixed edges the same way. All coefficients, standardization, principal directions and language alignments were fitted on references alone.

- **PRELIMINARY / EXPLORATORY · A, subtraction.** Predict each of the 512 coordinates from an intercept and the descriptors and subtract that prediction. This explained 37.09% of the reference variation. On all 88 new molecules the squared error was 2.06 times the error from predicting the reference mean. The fit extrapolated poorly.
- **PRELIMINARY / EXPLORATORY · B, projection.** Remove the 14 fitted slope directions from every centered vector. This removed 49.30% of centered squared length on the references and 23.82% on new molecules. It can remove unrelated information in those directions too.
- **PROVEN (Lean 4)** · [Ten theorems](lean/README.md) distinguish cancellation of a shared descriptor component from what happens when the relationship changes. For a fixed orthogonal projection, removing its image cannot increase centered lengths or pairwise distances. These statements concern the linear steps. Later normalization and transfer performance fall outside their scope.

## Main comparison

**PRELIMINARY / EXPLORATORY** · For each joint arm we gave descriptor and residual pair directions equal weight, concatenated them and fitted a new partial polar map. Percentages weight the two collections equally and balance logP ordering within each. Parentheses give ordinary correct counts.

| Input · PRELIMINARY / EXPLORATORY | Qwen2.5-7B, block 7 | ZeroNN, 1,024D |
|---|---:|---:|
| Descriptors | 84.23% (32) | 64.36% (25) |
| Adaptive manifold | 62.37% (27) | 49.74% (18) |
| A alone | 56.09% (21) | 52.95% (23) |
| B alone | 63.59% (24) | 53.53% (23) |
| Descriptors + A | 84.23% (32) | 61.09% (23) |
| Descriptors + B | 75.90% (31) | 56.60% (24) |

**PRELIMINARY / EXPLORATORY** · Qwen's residual-only reference-swap tails were 0.093 and 0.152. Standalone ZeroNN's were 0.352 and 0.754. The Qwen descriptor-only tail was 0.015, compared with 0.266 for ZeroNN. Against descriptors alone, the two Qwen joint margins changed by −0.02204 and −0.02252, with paired tails 0.895 and 0.905. A joint map can beat shuffled references yet fail to improve on descriptors. Both fixed-edge joint arms made the same decisions as their adaptive counterparts. These calibrations share 999 reference swaps. They do not test conditional independence.

## How sensitive was the comparison?

**PRELIMINARY / EXPLORATORY** · We excluded 113,714 earlier connectivity keys. Exact size matching left nine indirect pairs with no logP reversals. We allowed one heavy atom of difference, retaining the 10% mass bound, 0.25 logP bound, ≥2 kcal/mol separation and diversity screen. Thirty-four of 39 indirect pairs differed by one atom. All five equal-size pairs agreed with logP. The size-only rule assigning a lower-energy band to the larger count reached 69.46%, the opposite rule 30.54%. The reference pairs all tie on count, so they cannot identify the sign.

**PRELIMINARY / EXPLORATORY** · The primary panel uses indirect estimates from vapor pressure and solubility. Twelve of 16 Sander pairs share a citation. UFZ matches source categories only. Three Sander reversals each carry 8.33% of the weight. One involved the flagged source disagreement. Removing that pair leaves **31/38** with the descriptor and both joint Qwen maps. On the 14 pairs farther from past hydration molecules, descriptors scored 10/14, A and B alone scored 5/14 and 7/14. The five separate direct pairs gave the raw adaptive Qwen map 5/5 and descriptors 4/5. Both residuals alone gave 3/5. This small panel cannot resolve an advantage.

**PRELIMINARY / EXPLORATORY** · Retrospectively, the 43 earlier indirect pairs gave Qwen 79.58% with descriptors, 44.85% after subtraction and 52.75% after projection. Adding the residuals to descriptors gave 68.49% and 76.80%. We kept these outcomes separate from the fresh evaluation.

## A second subtraction can put descriptor information back into the score

**PRELIMINARY / EXPLORATORY** · One secondary check subtracted a descriptor prediction again after forming normalized pair differences. Its Qwen result looked promising at 26/39 (65.71%, tail 0.015). In a [post hoc analysis](DIAGNOSTIC.md) we froze these maps and reconstructed every score as a sum of two terms. The test descriptor correction contributed +0.02951 of the +0.04841 margin gain (60.94%). The remaining term contributed +0.01891. The correction term uses only the held-out descriptors at evaluation. The shared maps still use reference geometry. This is a decomposition of a signed margin, not a percentage of correct answers or a causal attribution. The same secondary check scored 46.31% on the earlier panel. [Diagnostic results](../../results/molecular_2d_hydration_residual/diagnostic/report.json)

**HYPOTHESIS** · Next ask how much of the descriptor result depends on the language recipient. Compare the same descriptor input with natural phrases, shared ordinal labels, shuffled band meanings and random token dictionaries. The earlier ordinal test used a different molecular input. Require a gain over those controls under unchanged pair assignments and unseen wordings before making a language-specific claim.
