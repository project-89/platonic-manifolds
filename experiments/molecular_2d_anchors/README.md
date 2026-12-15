# I5A · How far can we halve the molecular reference set?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** More named pairs help a molecule find its position in the language model. The first halving already costs five percentage points on Qwen2.5-7B, even though the 384 remaining pairs cover every direction in the 256D map. With just 96 pairs we can still pick the right state on 37.48% of trials, against 33.33% chance. All 24 draws at that size beat chance. The signal weakens gradually. By three pairs both Qwen and ZeroNN are near chance.

A model can recognize a better direction internally without changing the name it chooses. At 96 pairs we still get about as many correct choices as with 768. At 24 pairs both sampled maps return to exactly 274 correct choices out of 822. The output measurement uses only two draws. This experiment gives us no reliable minimum number of anchors.

[Explore both cohorts and controls](../../results/molecular_2d_anchors/comparison.html) · [All curves](../../results/molecular_2d_anchors/curves.csv) · [Working paper](../../papers/drafts/molecular_geometry/main.pdf)

## Same 822 drugs, fewer pairs

**PRELIMINARY / EXPLORATORY** · The same molecules form the 100,000-node molecular reference graph at every step. Only the pairing budget changes in the main comparison. The refit column additionally rebuilds both coordinate systems from the selected molecules.

| Pairs | 7B state | State shuffled | Refit 7B | ZeroNN | Name choice | Squared length retained (7B) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 44.65% | 36.13% | 44.65% | 37.96% | 35.16% | 100.00% |
| 384 | 39.64% | 33.06% | 39.47% | 36.53% | 34.55% | 100.00% |
| 192 | 38.30% | 33.40% | 38.27% | 35.85% | 34.37% | 77.25% |
| 96 | 37.48% | 33.29% | 37.45% | 35.91% | 35.34% | 41.16% |
| 48 | 36.48% | 33.75% | 36.05% | 35.05% | 34.67% | 21.23% |
| 24 | 35.16% | 33.53% | 34.96% | 35.09% | 33.33% | 11.14% |
| 12 | 34.68% | 33.32% | 34.36% | 34.44% | 33.03% | 5.90% |
| 6 | 34.28% | 33.52% | 34.22% | 34.13% | 33.03% | 2.97% |
| 3 | 33.63% | 33.41% | 33.67% | 33.41% | 32.97% | 1.53% |
| 2 | 33.40% | 33.64% | 33.43% | 33.59% | 32.66% | 0.99% |
| 1 | 33.36% | — | — | 33.37% | 33.64% | 0.48% |

**PRELIMINARY / EXPLORATORY** · The new 768-pair shuffle uses one permutation (36.13% state accuracy). The original I5 four-shuffle average was 33.97%. The 768 matched scores reproduce I5 exactly. The remaining rows average over different subsets of a fixed reference pool.

## Where the effect weakens

- **PRELIMINARY / EXPLORATORY** · The first halving costs 5.00 state-accuracy points (paired descriptive 95% interval 2.77 to 7.32). At 96 the advantage over shuffled matches is 4.19 points (2.74 to 5.63). Relative to full data, the decoder difference is +0.18 points (−1.78 to +2.08). The two 96-pair paths produce 296 and 285 correct choices. The full fit produces 289. This is too little evidence to establish equivalence or an optimum.
- **PRELIMINARY / EXPLORATORY** · At 12 pairs the mean advantage over a shuffle is 1.35 points for Qwen states (0.29 to 2.58) and 1.29 for ZeroNN (0.51 to 2.07). At six pairs both intervals cross zero. Subset variation is substantial. At 12, 21/24 Qwen draws and 15/24 ZeroNN draws beat chance. The latter range from 31.87% to 38.32%.
- **PRELIMINARY / EXPLORATORY** · Rebuilding both bases changes mean Qwen scores by at most 0.43 points across comparable counts. In the smaller ATC cohort Qwen state accuracy goes from 49.38% at 768 to 43.31% at 96 and 34.00% at three. The cohort has only 27 triples.
- **PRELIMINARY / EXPLORATORY** · Simpler explanations remain competitive. At 96, fixed query edges give 37.36% and direct ECFP4 gives 36.64%. Subtracting a spelling prediction from the native targets gives 32.25%. Random token dictionaries reach 35.63% in their own spaces against 35.91% for ZeroNN. The data do not establish a uniquely semantic or adaptive mechanism.

**HYPOTHESIS.** Additional examples may stabilize the map even after its rank saturates. A useful next test would hold the count fixed, vary coverage of molecular directions and compare against random selection on an independent cohort. Selecting examples using evaluation labels would invalidate that comparison.

## Reading the experiment

**PRELIMINARY / EXPLORATORY.** All percentages are three-way choices among the same held-out drugs. The main panel rotates all 822 drugs through 274 triples matched on exact stem field and Qwen token count. The separate 27 ATC triples are in the [interactive view](../../results/molecular_2d_anchors/comparison.html) and [CSV](../../results/molecular_2d_anchors/curves.csv). CSV scores are fractions. The state comparison asks which actual named state the mapped molecule most resembles. The name comparison intervenes after block 7 of frozen Qwen2.5-7B and ranks the three supplied completions by average log probability per token. The ZeroNN comparison stops before the language model.

- **Fewer known correspondences.** We keep the 100,000-molecule geometry unchanged throughout. Each 256D coordinate system uses all 768 references separately. We reveal only the specified number of pairings. Every smaller set is nested within the preceding one on each path. The last two counts bracket half of three.
- **Fewer references altogether.** We also rebuild both coordinate systems using only retained rows. The width can fall to n − 1 or less. With two references the ZeroNN refit ties for first place on 84.23% of assignments, with shared credit. Centering one reference leaves a zero vector, so this condition stops at two.
- **Uncertainty.** Both state and ZeroNN use 24 nested draws below 768. One full fit is shared. The decoder uses only the first two draws, with one shuffle matched to the first draw. The new full-budget control is one shuffle. The earlier [I5 study](../molecular_2d_replication_gpu/README.md) averaged four. Its ZeroNN shuffle was 32.51% versus 34.91% for this one. One pair has no within-set shuffle. A fixed choice is exactly one third. We did not run an unsupervised alignment at zero.
- **Dependence.** The same 822 drugs recur at every step. The 95% intervals in [report.json](../../results/molecular_2d_anchors/report.json) resample entire stem fields after averaging paths. Between-draw spread answers a separate question about which molecules were chosen. All comparisons are descriptive on previously inspected data. There is no corrected significance claim.

## Which directions can the map determine?

**PROVEN (Lean 4)** · [Five declarations](lean/README.md) establish a bound and its sharpness. Two orthogonal maps with the same anchor predictions can differ on a unit query by up to twice its distance from the anchor span. A reflection attains this limit. In a fixed 256D chart, 192 paired examples leave at least 64 directions undetermined. After fresh centering, 192 examples span at most 191 dimensions.

**PRELIMINARY / EXPLORATORY.** We discard unsupported directions and normalize the retained part before mapping it back at the original activation radius. This partial map deliberately avoids arbitrary completions of an underdetermined rotation. Retained length is the average fraction of squared query norm in its supported subspace before renormalization. At one pair the prediction can only point along or against one direction. The theorem specifies a geometric ambiguity, with no statistical assertion about the accuracy of this procedure.

[Locked protocol](PROTOCOL.md) · [Design and post-run reviews](REVIEW.md) · [Replay](REPLAY.md) · [Digests](../../results/molecular_2d_anchors/receipts.sha256)
