# Review of the literature scaling test

## Story Emerging from the Data

The distinction that matters most is what got shuffled. Breaking the
reference pairings hurt the map. Scrambling words within chemistry
articles left its shortlist nearly unchanged. Independent checks
supported that reading. They also highlighted a reason to test
independently written descriptions on fresh molecules.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · These summaries record bounded agent
checks. They do not confer audited status.

### Pre-score review

The first review covered the molecule exclusions, separation from
the calibration set, phrase filtering, disjoint paper IDs and hashes,
the window estimator and article boundaries. No blocking issue was
identified. Word shuffling preserves within-word structure and
article topics. All six 100M banks, including the shuffles, share
one support mask with weighted counts. The historic discussion
comparison against fresh molecules remains descriptive because the
older text screen predates those targets.

The final pre-score review checked the score and analysis code against
the [lock](PROTOCOL.md). It confirmed calibration on references only,
the common vocabulary, averaging draws before query resampling and
the joint decision criteria including both source directions.
No blocking issue was identified. The wording-adjusted measure is a
residual inner product on the original alignment scale. Per-token
exposures can still differ across journals.

### Independent check after scoring

A separate reviewer read the raw arrays without importing the scoring
or analysis helpers. The raw manifest, primary comparisons and paired
intervals matched. The reviewer also reproduced the post hoc endpoint
comparisons. The sign of 2,048D minus 256D was positive in every
draw–panel cell at 100M for chemistry, broader science and scrambled
chemistry. The earlier source-change test gave positive pooled
differences in both directions against broader science and counts.
The intervals over the 45 molecules include zero for those contrasts.
That small panel reuses the same molecules twice. No blocking
discrepancy was reported.

The independent check did not reconstruct the spectral maps or
validate the post hoc count decomposition. Those checks are part of
the separate author [replay](REPLAY.md). The [locked decision](../../results/molecular_2d_literature/analysis/decision.json)
has SHA-256
`f1f620f70d7b945d8770757897704665fb7f92319a7d700466dcbfcb3f1de90c`.

### Boundaries

The manuscript should distinguish supervised retrieval from spontaneous
alignment. The word-order control changes the input articles. Target
descriptions are always pooled as weighted bags of tokens, so the
experiment cannot directly test sensitivity to their word order.
Varying context, corpus size, projection, and width can change results.
The study uses one tokenizer, a fixed weighting rule estimated from
discussion corpora, one spectral estimator, a finite molecular solve,
a single shuffled fit per condition and one order shuffle per draw.
The 200M measurements pool the two smaller samples. Conditional
intervals say little about new journal populations or alternative
calibration choices.
