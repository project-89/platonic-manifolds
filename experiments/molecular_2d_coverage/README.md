# I5B · Which 96 reference molecules should carry the alignment?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · We chose 96 molecules for their ability to cover directions in the 2D molecular map. They covered more of the 822 held-out structures than any of 24 random sets of the same size. Yet when three candidate drug names shared a naming stem, Qwen and ZeroNN matched the molecule to its name about as often as they did with random references. Improving the molecular side of the map leaves open how well the selected directions correspond to language.

**PRELIMINARY / EXPLORATORY** · An intriguing exception appeared among 81 drugs matched by therapeutic class. Both language spaces improved there. That comparison uses just 27 triples. A direct chemical fingerprint beat the live map on Qwen with the same references. More evidence is needed to explain what transferred.

[Interactive comparison](../../results/molecular_2d_coverage/comparison.html) · [96 selected molecules](../../results/molecular_2d_coverage/anchors_96.csv) · [All budgets](../../results/molecular_2d_coverage/curves.csv) · [Protocol](PROTOCOL.md) · [Reviews](REVIEW.md)

## What changed

**PRELIMINARY / EXPLORATORY** · We held the 100,000-node PubChem graph, the 512D molecular state, 25 neighbors and eight adaptive CLR updates fixed. We chose which 96 of 768 reference rows would pair a structure with its name. The selection rule saw only molecular features. The test molecule supplied no text to the projection. The map still used supervision from those reference names. Both 256D marginal charts used all 768 rows separately. We also rebuilt both charts on just the selected pairs after selection.

Coverage means the mean fraction of each unit molecular vector's squared length captured by the selected directions. We compute it before using the language target. For retrieval we map each test molecule to either a Qwen2.5-7B block 7 state or a ZeroNN name representation from the partial 9.2B, 1,024D atlas. The latter route uses no LLM. We ask which of three candidates is closest, rotating all three donor roles. Chance is 33.33%. No decoder or generation was run. [I5A](../molecular_2d_anchors/README.md) reports decoder choices for random subsets.

**PROVEN (Lean 4)** · [Three declarations](lean/README.md) show how each eligible direction reduces ambiguity in the source chart. Choosing the largest gain is optimal for that one step. After greedy selection we also tried every single replacement, applying the best until improvement stopped. The theorem makes no claim about multi-step selection or language accuracy.

## Same 96-pair budget

**PRELIMINARY / EXPLORATORY** · All rows use a previously inspected panel. The locked primary comparison is Qwen on the naming-stem triples. The random column averages 24 fits. Differences are selected minus random in percentage points with paired descriptive 95% intervals resampling entire matched groups. These intervals describe variability across groups conditional on the fitted sets. No multiplicity correction or confirmatory test.

| Matching rule | Outcome | Random | Selected | Difference [95% interval] |
|---|---|---:|---:|---:|
| Stem, 822 drugs | Source coverage | 41.16% | 43.92% | +2.76 [1.17, 4.53] |
| Stem | Qwen retrieval | 37.48% | 36.86% | −0.62 [−2.81, 1.60] |
| Stem | ZeroNN retrieval | 35.91% | 36.01% | +0.10 [−2.42, 2.95] |
| Class, 81 drugs | Source coverage | 41.81% | 45.42% | +3.61 [1.37, 6.14] |
| Class | Qwen retrieval | 43.31% | 51.85% | +8.54 [−0.06, 16.96] |
| Class | ZeroNN retrieval | 40.38% | 50.62% | +10.24 [3.08, 17.65] |

**PRELIMINARY / EXPLORATORY** · The 768 reference rows contain 759 distinct connectivity keys. The optimized 96 and each of the 24 random 96 sets have 96 distinct keys. Within the reference pool, greedy selection covered 68.47% and 24 exchanges raised that to 68.79%, versus 58.52% at random. No remaining single exchange cleared 1e−10. Greedy alone covered 43.95% on held-out stem triples, slightly more than the final 43.92%. The optimization target is the reference pool. On the same test set, mean nearest-anchor cosine rose from 0.339 to 0.393 and nearest ECFP4 Tanimoto from 0.211 to 0.217 relative to random. Across the 24 random sets, coverage ranged from 38.67% to 43.66% and Qwen accuracy from 33.58% to 41.24%.

**PRELIMINARY / EXPLORATORY** · We also tried greedy span, regularized volume, nearest cosine and nearest fingerprint paths at budgets from one to 192, plus the last three at 384. None of the five policies at 96 beat the random mean on stem-matched Qwen retrieval. Even with full coverage at 384, the three policies gave 39.90–40.75%, below 44.65% with 768 pairs. The full fits reproduced I5A. See [curves.csv](../../results/molecular_2d_coverage/curves.csv) for both panels and the controls.

## Stress tests

**PRELIMINARY / EXPLORATORY** · In each of 24 overlapping pools of 576 eligible structures we selected 96 and compared them with a random 96 from that pool. Coverage improved on 23/24 stem runs, Qwen on 7/24 and ZeroNN on 8/24 with one tie. Mean retrieval differences were −0.76 and −0.72 points. On the class panel Qwen improved on 22/24 with one tie (+6.53 points on average), ZeroNN on 14/24 with one tie (+2.11). All reuse the same drugs. The runs measure sensitivity to the choice of eligible references.

**PRELIMINARY / EXPLORATORY** · We then [removed each of the 16 class prefixes in turn](../../results/molecular_2d_coverage/sensitivity.json) from scoring, keeping fits fixed. The primary selection's Qwen difference on the remaining class triples ranged from +6.56 to +10.15 points. ZeroNN ranged from +8.92 to +12.28. This post-hoc check addresses dependence on a single prefix. The two cohorts differ in composition and matching rules, so the contrast cannot identify a cause.

**PRELIMINARY / EXPLORATORY** · With the optimized references, shuffled pairing gave 32.42% Qwen on stem triples versus 36.86% matched. Rebuilding the charts gave 37.10%. Fixed edges gave 36.50%, direct ECFP4 38.93%, and adjusting the native targets for spelling gave 30.41%. Gaussian token dictionaries averaged 35.83% against 36.01% for ZeroNN. On class triples, direct ECFP4 reached 54.32% versus live 51.85%, fixed edges 50.62%, and spelling-adjusted live 18.52%. The results do not establish a unique advantage for adaptive coupling, spelling-independent transfer or a shared isometry.

**HYPOTHESIS** · Selecting molecular directions may help more when candidate names differ in their spelling. A fresh test should cross therapeutic class and naming stem, match token lengths, and reuse the same donor structures across distractor conditions. Freeze the 96 reference identities, random comparisons and fingerprint controls before examining the new cohort. A similar gain across spelling conditions would weaken this explanation.

[Reproduction steps](REPLAY.md) · [Score summary](../../results/molecular_2d_coverage/report.json) · [Raw matrix digests](../../results/molecular_2d_coverage/lock.json) · [All receipts](../../results/molecular_2d_coverage/receipts.sha256)
