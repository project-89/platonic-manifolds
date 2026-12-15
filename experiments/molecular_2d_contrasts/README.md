# I5C · When does more molecular coverage help identify a name?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Choosing 96 molecules to cover chemical directions gave a small average advantage on a fresh class-matched panel. The uncertainty still includes no advantage. When candidate names differed more in spelling, the benefit grew a little in Qwen and shrank in ZeroNN. The two readouts give us no common spelling explanation for [the earlier class result](../molecular_2d_coverage/README.md).

**PROVEN (Lean 4)** · There is a precise reason coverage can fail. A molecule can have a large component shared by both candidate names. Preserving it can leave the projection pointing closer to the wrong candidate. Even perfect alignment in the full space permits this reversal. The [proof](lean/README.md) explains a possibility. Whether it accounts for the difference between cohorts is an empirical question.

[Try the two-axis example](../../results/molecular_2d_contrasts/comparison.html) · [Protocol](PROTOCOL.md) · [Independent checks](REVIEW.md) · [Replay](REPLAY.md)

## The new test

**PRELIMINARY / EXPLORATORY** · We froze the [96 selected references](../../results/molecular_2d_coverage/anchors_96.csv) and all 24 random sets of 96. No new label or score influenced their identities. The test query is a molecular graph with no name. The transfer map uses reference names. We compared the resulting direction with three candidate name states in Qwen2.5-7B after block seven and in the standalone 1,024D ZeroNN atlas, using the same 256D charts as I5. We rebuilt the Qwen chart with all reference and test states on the same local backend. This measures internal retrieval. No decoder choices or generated text were measured.

**PRELIMINARY / EXPLORATORY** · The original structure exclusions left no new equal-length same-class triples. From 488 unused drug identities we formed 55 disjoint triples with the same three-character ATC prefix and equal token count in both tokenizers. Each of the 165 drugs took its turn as the query. We allowed historical structural neighbors and kept a separate subset with the old exclusions. The design and feasibility changes are documented in the [review](REVIEW.md).

### Three-way retrieval · PRELIMINARY / EXPLORATORY

Random is the average over the 24 draws. Chance is 33.33%. Intervals are descriptive paired 95% intervals over 23 ATC prefixes. Only the first row was primary. Reuse across fits gives 165 drugs in total.

| Readout | Random 96 | Selected 96 | Difference in points | All 768 |
|---|---:|---:|---:|---:|
| Qwen state | 49.47% | 52.73% | +3.26 [−1.44, +8.54] | 61.82% |
| ZeroNN, no LLM | 43.36% | 47.27% | +3.91 [−1.25, +8.39] | 56.36% |

**PRELIMINARY / EXPLORATORY** · The primary prediction remains inconclusive. Qwen found 87 of 165 correct name states. With the same selected references, shuffled correspondence averaged 33.18%, fixed edges achieved 52.12% and direct ECFP4 reached 57.58%. A privileged spelling-only prediction with all 768 names reached 100%. Adjusting the native targets for this prediction left 21.82% for the selected map versus 29.09% shuffled. Subtracting a correlated direction may remove genuine chemical signal too. On ZeroNN, fixed edges reached 47.27%, direct ECFP4 47.88%, and eight Gaussian token dictionaries averaged 49.24% in their own spaces. Adaptive or atlas-specific superiority remains unestablished.

**PRELIMINARY / EXPLORATORY** · Of 165 donors, 124 had a historical drug neighbor by fingerprint or scaffold. There Qwen scored 56.45% selected versus 51.85% random. Among the other 41 it scored 41.46% versus 42.28%. This subgroup check keeps the original alternatives, some of which can themselves have historical neighbors. Under the original structural exclusions, 15 two-way pairs across 29 drugs were available. Qwen scored 63.33% versus 60.69% and ZeroNN 70.00% versus 51.53%. Chance is 50% on pairs. The very small sample and a reused drug limit the comparison.

### Holding the query molecule fixed · PRELIMINARY / EXPLORATORY

We separately matched four alternatives for each of 123 focal molecules. Each query faced a closer and a farther spelling inside its class, then comparable spellings outside its class. We matched both token lengths and constrained molecular similarity. Across classes, average character overlap was 0.384 versus 0.382 for closer names and 0.196 versus 0.197 for farther names. Mean chemical similarity ranged from 0.114 to 0.123. These are relative spelling comparisons. No focal pair with both official stem fields recorded had an identical field. This design cannot reproduce the earlier exact-stem condition.

| Alternative | Qwen random → selected | Change | ZeroNN random → selected | Change |
|---|---:|---:|---:|---:|
| Same class, closer spelling | 62.16 → 64.23% | +2.07 pp | 57.66 → 62.60% | +4.95 pp |
| Same class, farther spelling | 66.16 → 69.92% | +3.76 pp | 60.54 → 60.98% | +0.44 pp |
| Other class, closer spelling | 64.80 → 71.54% | +6.74 pp | 58.50 → 61.79% | +3.29 pp |
| Other class, farther spelling | 68.67 → 73.98% | +5.32 pp | 60.33 → 68.29% | +7.96 pp |

**PRELIMINARY / EXPLORATORY** · The within-class selection advantage changed by +1.69 points for Qwen and −4.51 for ZeroNN as spelling distance increased. Only 10 of 19 ATC prefixes showed a positive Qwen contrast. Averaging both donor roles changed the magnitudes to +5.35 and −2.68. Shared alternatives and repeated donors limit inference. Holding these variables approximately fixed leaves other chemical and lexical differences. [Full comparisons and controls](../../results/molecular_2d_contrasts/report.json).

## What the mathematics predicts

**PROVEN (Lean 4)** · Let p be the original predicted direction, q the new one and a and b the final name vectors. The correct name's lead is its score minus the alternative's. The change in that lead is exactly ⟨q − p, a − b⟩. A component common to both final names cancels. A sufficiently large old lead survives a bounded perturbation. In the [exact counterexample](lean/NameMargin.lean), the query and correct target coincide at (0.6, 0.8) and the other name is (0, 1). Switching from the horizontal to the vertical axis raises coverage from 36% to 64%, yet the correct lead flips from +0.6 to −0.2.

**PRELIMINARY / EXPLORATORY** · On the fresh panel the new 96 covered 56.55% of mean squared molecular length versus 50.20% at random. Each of the 165 donors contributed two alternatives for each of 24 comparisons. Of 7,920 paired margins, 4,206 involved higher coverage. We checked the margin identity on every comparison. Among the 4,206, Qwen gained 873 previously lost rankings and lost 638 previously correct rankings. ZeroNN gained 993 and lost 769. These are correlated pairwise comparisons. A three-way choice requires beating both alternatives simultaneously.

**PRELIMINARY / EXPLORATORY** · To isolate the projection step, we also held the full 768-pair orientation fixed and changed only which source subspace the 96 structures spanned. This diagnostic has access to additional supervision. Even here Qwen gained 486 and lost 321 pairwise rankings as coverage increased. Losses occurred for 55 distinct drugs. ZeroNN gained 472 and lost 399. Fixed-orientation three-way scores changed by −0.43 points on Qwen and +1.62 on ZeroNN. Under the actual fitted maps, both effects were positive. This separates projection from the effect of fitting a new alignment.

**PRELIMINARY / EXPLORATORY** · In a [post-hoc comparison](../../results/molecular_2d_contrasts/diagnostic/summary.json) we applied the same count to the old panels. With orientation fixed, the Qwen stem panel had almost equal numbers of gains and losses (2,826 and 2,848), whereas the smaller class panel had 266 and 164. These differences describe how the earlier result arose. They do not establish the cause of the cohort difference.

**HYPOTHESIS** · A useful next test would choose references using only molecular contrasts between nearby candidate structures in the reference pool. Compare that rule against the present coverage rule and random sets on untouched drugs. Keep spelling controls and the direct fingerprint map. Require a reproducible improvement in name ranking before crediting the selection rule.

[Locked identities](../../results/molecular_2d_contrasts/panel/panel.json) · [Raw margins](../../results/molecular_2d_contrasts/scores/margins.npz) · [Lean receipt](lean/receipt.json) · [SHA-256 manifest](../../results/molecular_2d_contrasts/receipts.sha256)
