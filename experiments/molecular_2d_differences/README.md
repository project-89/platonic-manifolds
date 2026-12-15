# I5D · Which molecular differences help distinguish names?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · We selected 96 reference molecules to preserve the differences between nearby structures. On 1,037 held-out drugs this kept more of those differences and less of each molecule as a whole. On 777 three-way queries, Qwen identified five fewer names and ZeroNN ten fewer than with ordinary coverage. The uncertainty allows modest effects in either direction. The primary prediction missed.

**PROVEN (Lean 4)** · Moving two predictions farther apart can make both choices wrong. The component along the line between the two candidate names determines their combined score advantage. [Proof and example](lean/ROTATION.md)

**PRELIMINARY / EXPLORATORY · Post hoc** · That distinction shows up in the data. Of 470 within-triple pairs whose molecular differences were better preserved, 239 improved Qwen's combined margin for the correct assignments and 231 lost ground. Greater separation by itself was a poor guide to which anchor set would help.

[Interactive results](../../results/molecular_2d_differences/comparison.html) · [96 references](../../results/molecular_2d_differences/anchors_96.csv) · [Locked protocol](PROTOCOL.md) · [Review](REVIEW.md) · [Replay](REPLAY.md)

## A fixed cost of 96 named correspondences

**PRELIMINARY / EXPLORATORY** · A query contributes a 2D bond graph with no name. Fingerprints, chemical keys and descriptors define its connections to a 100,000-molecule graph. The query evolves for eight steps with adaptive couplings. The earlier [I5 study](../molecular_2d_replication_gpu/README.md) describes the inputs. The graph and the independent 256D coordinate systems, each estimated from 768 reference rows, stay fixed across selectors. Only the 96 pairings used to orient the partial polar map change. All 768 reference names are available to define the target coordinates. The budget counts only the paired correspondences.

**PRELIMINARY / EXPLORATORY** · Ordinary coverage selects molecules whose span retains a large fraction of each reference vector's squared length. Local coverage applies that criterion to normalized differences from each reference to its five nearest reference rows at nonzero distance. We used directed neighbors, excluded zero differences and retained both orientations of reciprocal edges. The optimization uses molecular rows alone. It makes no use of test structures or names. Ten references occur in both sets. Neither greedy selection with exchanges nor the theory gives a global optimum.

**PROVEN (Lean 4)** · [Pair coverage](lean/README.md) explains the design. Giving every unnormalized ordered pair equal weight reduces to centered individual scatter times twice the sample size. Restricting the list and giving short differences equal weight allows a different selection. The gain from one additional direction can be computed exactly for a fixed list.

### Retained squared length · PRELIMINARY / EXPLORATORY

| Vectors projected into the anchor span | Mean of 24 random sets | Individual | Local |
|---|---:|---:|---:|
| Whole molecules, 1,037 drugs | 48.72% | 55.38% | 50.46% |
| Five-neighbor differences among the same 1,037 | 41.47% | 41.46% | 45.82% |
| Differences between alternatives in the 259 triples | 42.69% | 45.13% | 46.74% |
| Differences within 130 chemically similar pairs | 42.73% | 41.42% | 45.67% |

The five-neighbor comparisons use neighbors in the 256D molecular chart. The actual name contests use the separate [panel construction](PROTOCOL.md). No contest difference was zero. In the selection pool itself, five-neighbor retention rose from 46.80% to 56.38%. The held-out improvement was smaller.

### Correct name vector retrieved · PRELIMINARY / EXPLORATORY

Each drug took a turn as query against all names in its set. We scored the projection against block-seven Qwen2.5-7B states and separately against the standalone 1,024D ZeroNN atlas (partial 9.2B-token corpus, no LLM in the map). The grouping matched the recorded USAN stem and token counts in both tokenizers. No decoder was run. Intervals are descriptive paired 95% intervals from 10,000 resamples of name stems. The first row was primary. The 24 random fits reuse the same test molecules.

| Panel and readout | Random 96 | Individual 96 | Local 96 | Local minus individual, points | All 768 |
|---|---:|---:|---:|---:|---:|
| 777 queries · Qwen | 36.07% | 36.29% | 35.65% | −0.64 [−4.52, +2.93] | 42.08% |
| 777 queries · ZeroNN | 34.43% | 35.14% | 33.85% | −1.29 [−5.36, +2.72] | 34.62% |
| 260 close-pair queries · Qwen | 50.43% | 50.38% | 48.85% | −1.54 [−6.40, +3.08] | 55.00% |
| 260 close-pair queries · ZeroNN | 50.48% | 50.77% | 50.38% | −0.38 [−4.32, +3.54] | 50.38% |

**PRELIMINARY / EXPLORATORY** · Chance is 33.33% in triples and 50% in pairs. Local selection gave Qwen 277/777 hits versus 282/777 for individual selection, and ZeroNN 263 versus 273. The difference against random fits was −0.42 points [−3.24, +2.38] in Qwen and −0.58 [−3.25, +2.37] in ZeroNN. The separate pairs use different molecules. Differences between panels cannot isolate an effect of chemical similarity.

## How much of the signal survives controls?

**PRELIMINARY / EXPLORATORY** · On the 777 queries, shuffling the 96 local correspondences averaged 32.85% in Qwen. With the same indices, fixed-edge control reached 34.49% and direct ECFP4 reached 37.58%. Direct ECFP4 with the individual anchors reached 39.77%. A privileged spelling-only prediction using all 768 references reached 91.12%. After subtracting this prediction from candidate states, local selection reached 28.19%. Such adjustment may remove genuine chemical signal too. Eight Gaussian token dictionaries averaged 35.34% in their own spaces. Neither an adaptive advantage nor a unique ZeroNN alignment follows.

**PRELIMINARY / EXPLORATORY** · The prespecified alternatives gave 37.45% (one neighbor), 37.97% (25), 36.42% (five unnormalized) and 36.29% (centered) on Qwen. The respective ZeroNN results were 34.62%, 36.68%, 36.68% and 35.14%. Centering recovered the same set as ordinary coverage here. No selector was promoted on these outcomes. On the previously seen 165 class-matched I5C queries, local selection gave 46.67% versus 52.73% individual in Qwen and 37.58% versus 47.27% in ZeroNN. See [all panels and controls](../../results/molecular_2d_differences/report.json).

**PRELIMINARY / EXPLORATORY** · The 1,037 identities are disjoint from the earlier drug panels. There are historical fingerprint or scaffold neighbors for 599/777 three-way queries and 167/260 two-way queries. Among the 599, Qwen scored 35.89% local versus 37.56% individual. Among the remaining 178, the figures were 34.83% and 32.02%. Only 14 reserved triples have all three molecules clear of these neighbors. There local Qwen was at chance, 33.33% versus 21.43% individual, with a difference interval spanning −5.56 to +33.33 points. The unlabeled bath is a separate source of proximity, with ECFP4 similarity ≥0.40 for 738/1,037 and scaffold overlap for 235. Qwen pretraining overlap is unknown.

## Why the direction matters

**PROVEN (Lean 4)** · For two normalized predictions p and q and their correct candidate vectors a and b, the two correct-minus-alternative scores sum to ⟨p − q, a − b⟩. [The post hoc theorem](lean/ROTATION.md) also handles unequal radii. The sum can be positive even if one member loses. Three-way retrieval additionally requires beating the other candidate.

**PRELIMINARY / EXPLORATORY · Post hoc** · Each triple gives three unordered pairs. Across the 777 such pairs, the mean cosine between the predicted difference and the correct name difference fell from 0.0162 to 0.0076 in Qwen and from 0.0134 to 0.0053 in ZeroNN. We verified the raw projected lengths before normalization, then checked both the raw and normalized margin identities. Of the 470 pairs with greater retained length, the normalized combined margin increased in 239 in Qwen and 245 in ZeroNN. These comparisons share molecules and the fits change both span and orientation. The counts are descriptive. [Rows and summary](../../results/molecular_2d_differences/direction/summary.json)

**HYPOTHESIS** · A more direct test would hold the molecular projection fixed and vary only the correspondence used to orient it. On an independent panel compare correct and permuted reference maps by signed alignment of molecular and name differences, with the same spelling and token controls. Expect a positive matched-minus-permuted margin after controlling for spelling. A nonpositive difference would miss that prediction. Charge any additional named correspondences to the design.
