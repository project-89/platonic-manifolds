# I5E · What changes when we shuffle names on a fixed molecular map?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Correctly pairing molecular structures with reference names gave a clear descriptive advantage when the candidate names came from different naming families. Our primary test asked the harder question. Among candidates sharing a recorded USAN stem and both token counts, and after subtracting a spelling prediction, Qwen showed a small, uncertain advantage. The standalone ZeroNN result was close to chance. The primary test is inconclusive.

**PROVEN (Lean 4)** · The [orientation identities](lean/README.md) isolate what this test changes. At full retained rank, reshuffling a fixed set of reference pairings preserves the molecular span, the name span, and distances within the projected molecules. The direction of a molecular difference relative to the two candidate names can still change.

[Interactive results](../../results/molecular_2d_orientation/comparison.html) · [Protocol](PROTOCOL.md) · [Raw score summary](../../results/molecular_2d_orientation/report.json) · [Checks](REVIEW.md) · [Replay](REPLAY.md)

## A molecular query with no name

**PRELIMINARY / EXPLORATORY** · A held-out molecule enters the fixed 100,000-node graph through its 2D chemical features. Its representation uses eight adaptive updates. The correct name is withheld from this process. Independently estimated molecular and language charts use 768 reference rows each. We hold [96 selected anchors](../../results/molecular_2d_differences/anchors_96.csv) fixed and fit a partial orthogonal map with their names paired correctly, then repeat with 999 uniform reassignments. This is a supervised alignment. Test names enter candidate scoring and the spelling diagnostics. Neither generation nor decoder intervention is measured.

**PRELIMINARY / EXPLORATORY** · We ranked two candidate names in Qwen2.5-7B block-seven states and independently in the 1,024D ZeroNN atlas built on a partial 9.2B-token corpus. Each candidate takes a turn as the molecular query. Accuracy counts correct choices with 50% chance. The primary score is the average correct-minus-alternative dot product across both directions. A large positive score for one query can offset a loss on the other.

**PROVEN (Lean 4)** · Let d be the difference of the normalized molecular projections, U the isometry between retained spans, and e the candidate difference projected into the target span. The average signed margin is ⟨Ud,e⟩/2. Its two length factors are fixed across orientations. Only the angle can change. The theorem allows orthogonal reflections and does not assume that random reference permutations average to zero.

**PRELIMINARY / EXPLORATORY** · All 3,398 planned fits retained rank 96. Maximum absolute drift in query lengths and pair distances before and after normalization was 5.33 × 10⁻¹⁵. Within each arm the same two subspaces were used for every permutation. The different selectors and molecular feature controls each use their own spans.

## The primary test on 195 same-stem pairs

**PRELIMINARY / EXPLORATORY** · All 390 names share their stem with the competing name. Token counts match in both tokenizers. Across 149 stems the full spelling adjustment gave a Qwen mean margin of +0.001656 versus +0.000024 shuffled. The paired difference was **+0.001631**, with a 95% stem-bootstrap interval of **[−0.002378, +0.005733]**. Of 999 shuffled maps, 241 matched or exceeded the true mean margin. The descriptive upper-tail fraction including the observed map is 0.242. The same difference was +0.000955 [−0.002996, +0.004901] against 199 shuffles preserving reference Qwen token count.

### Same-stem results · PRELIMINARY / EXPLORATORY

| Readout and subtraction | Real accuracy | Shuffled accuracy | Mean margin difference [95% interval] |
|---|---:|---:|---:|
| Qwen, full · primary | 50.77% | 49.96% | +0.001631 [−0.002378, +0.005733] |
| Qwen, calibrated | 48.97% | 50.13% | +0.000504 [−0.002178, +0.003313] |
| Qwen, none | 45.90% | 50.17% | −0.000222 [−0.003337, +0.002979] |
| ZeroNN, full | 49.23% | 49.91% | −0.000622 [−0.006676, +0.005501] |
| ZeroNN, calibrated | 51.03% | 50.06% | +0.000930 [−0.005946, +0.008043] |
| ZeroNN, none | 51.54% | 50.02% | +0.001301 [−0.005661, +0.008628] |

**PRELIMINARY / EXPLORATORY** · The primary accuracy difference is +0.81 percentage points [−3.35, +5.13]. Intervals use 10,000 paired resamples of stems with all their pairs retained. They condition on the selected anchors and permutation bank. Reference permutations can disrupt naming regularities, so ranks are descriptive. Only the first margin was primary.

## How much spelling should we subtract?

**PRELIMINARY / EXPLORATORY** · A predictor that sees the query spelling and all 768 reference names identifies 96.15% of same-stem Qwen targets and 91.28% of same-stem atlas targets. We used the prior full subtraction as specified. Independently, four-fold prediction on reference names gave least-squares scales of **0.299 for Qwen** and **0.418 for ZeroNN** relative to the original subtraction. Each fold fit its own spelling vocabulary, charts, radius and map from the remaining names. These coefficients minimize reference prediction error in native coordinates. They do not estimate a fraction of the signal caused by spelling.

### Separate 386 different-stem pairs · PRELIMINARY / EXPLORATORY

| Readout and subtraction | Real accuracy | Shuffled accuracy | Mean margin difference |
|---|---:|---:|---:|
| Qwen, none | 66.06% | 50.72% | +0.031045 |
| Qwen, calibrated | 58.68% | 50.59% | +0.011765 |
| Qwen, full | 38.08% | 49.95% | −0.027271 |
| ZeroNN, none | 58.94% | 50.22% | +0.034126 |
| ZeroNN, calibrated | 54.27% | 50.16% | +0.013964 |
| ZeroNN, full | 47.02% | 50.03% | −0.017191 |

**PRELIMINARY / EXPLORATORY** · Real pairings beat every uniform permutation on mean raw and calibrated margins in both spaces here. Full subtraction reversed the direction in both. A unit spelling prediction can be too large and may remove chemically informative regularities. The reversal does not show how much signal is independent of language. This secondary panel uses 772 different drugs, so we also changed the competitors while keeping the queries themselves fixed.

## The same 376 molecules against different alternatives

**PRELIMINARY / EXPLORATORY · Post hoc** · We grouped 188 of the 195 primary pairs into 94 sets of four. Each set contained two naming stems and four drugs of equal token counts in both tokenizers. All six comparisons met the same chemical restrictions. The molecule, prediction, correct name and pool of candidate names remained fixed. For each drug we scored the original competitor and the two other-stem competitors in two separate rounds. The two new rounds are averaged. The 376 queries are a subset of the primary test, so this is a diagnostic on previously seen data.

| Readout | Same stem, real / shuffled | Other stem, real / shuffled | Change in real accuracy |
|---|---:|---:|---:|
| Qwen, none | 45.48% / 50.10% | 59.97% / 50.56% | +14.49 points |
| Qwen, calibrated | 48.67% / 50.06% | 54.92% / 49.89% | +6.25 points |
| Qwen, full | 50.53% / 49.92% | 41.89% / 49.13% | −8.64 points |
| ZeroNN, none | 51.33% / 50.06% | 59.84% / 51.04% | +8.51 points |
| ZeroNN, calibrated | 50.80% / 50.10% | 55.98% / 50.89% | +5.19 points |
| ZeroNN, full | 48.94% / 49.95% | 49.34% / 50.43% | +0.40 points |

**PRELIMINARY / EXPLORATORY** · The rival matters even for identical molecular predictions. The comparison changes the rival's spelling, reference similarities and potential pharmacology together. It cannot isolate one cause. With a fixed-edge control Qwen changed from 45.74% to 60.24% before subtraction. A Gaussian token dictionary changed from 52.39% to 58.51% in its own space. Random token vectors still encode token reuse. The data give no clear benefit specific to adaptive couplings or the ZeroNN dictionary. [Post hoc report](../../results/molecular_2d_orientation/alternatives/summary.json)

## Boundaries and controls

**PRELIMINARY / EXPLORATORY** · In the original 390 same-stem queries, direct ECFP4 gave 58.72% versus 49.73% shuffled before subtraction (+8.99 points [+4.69, +13.24]). After full subtraction it gave 48.46% versus 49.76%. The earlier individual coverage selector with living dynamics gave 53.33% versus 50.22% before subtraction and 49.23% versus 49.75% after. These controls used 199 uniform permutations. The raw fingerprint result merits separate replication. It prevents extending the primary result to every molecular representation.

**PRELIMINARY / EXPLORATORY** · The 1,162 test identities are disjoint from the earlier panels. Historical drug panels contain fingerprint or scaffold neighbors for 253 of 390 same-stem drugs and 443 of 772 different-stem drugs. Only 37 primary pairs clear both historical neighbor screens for both members. The unlabeled bath has 770 near neighbors by ECFP4 ≥0.40 and 268 scaffold overlaps counted by query. Pretraining exposure is unknown. These are name-vector rankings with supervised reference correspondences. They leave a shared isometry and any spelling-independent semantic mechanism open.

**HYPOTHESIS** · A direct next test would hold the molecules and alternative sets fixed and replace drug names with independently sourced descriptions of chemical properties that omit drug names and stems. Compare matched and shuffled reference maps on held-out property contrasts, retaining direct fingerprint and fixed-edge controls. A nonpositive matched-minus-shuffled margin would miss that prediction.
