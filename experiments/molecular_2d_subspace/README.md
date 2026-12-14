# M2D-L3A · Can one rotation align a molecular and a language subspace?

**PRELIMINARY / EXPLORATORY** · Program 4B · 14 December 2026

## Story Emerging from the Data

A molecule's 2D structure gave its own description a small advantage over
other descriptions. Most of the apparent agreement was shared across the
English panel. In one set, the average cosine was 0.401 with the correct
text and 0.323 with a wrong text. The other set gave 0.386 and 0.320.
Systematic names behaved differently. Changing to the wrong name removed
almost all of the agreement. This distinction helps explain how the
[earlier retrieval result](../molecular_2d_matrix/README.md) can be strong
while the angles in the two views differ substantially.

**The earlier residual did not generalize reliably to the new English
panels.** Before fitting any projection we saw some similar neighborhoods.
After adjusting for wording the estimated association was slightly negative
in one half and slightly positive in the other. Simple weighted token
counts showed more raw neighborhood agreement than the ZeroNN atlas in
both halves.

**The selected 32D subspaces failed the approximate isometry test.** We
also let a rotation use every test answer while keeping the subspaces fixed.
Even this best possible rotation could only reach a mean cosine of 0.529
or 0.520 on the two English halves. The threshold was 0.90. Any attempt
to close the gap needs to change something beyond the rotation.

[Interactive results](../../results/molecular_2d_subspace/subspaces.html) ·
[Locked protocol](PROTOCOL.md) · [All 720 readouts](../../results/molecular_2d_subspace/analysis/subspaces.csv) ·
[Statistical results](../../results/molecular_2d_subspace/analysis/summary.json) ·
[Lean](lean/README.md) · [Replay](REPLAY.md)

## What the experiment held fixed

**PRELIMINARY / EXPLORATORY** · One 100,000-structure, 512D Coherence
Capital graph from M2D-06A, eight live CLR edge updates on each inserted
query, matched frozen edges as a control and a fixed 1,024D ZeroNN atlas
from 9.2B tokens. Only 2D structure enters the molecular query. The
language view pools token vectors. No LLM was run. The original anchor
fit reached its 12-step budget without convergence.

The 1,536 new queries have distinct exact non-isomeric multiring scaffolds,
connectivity keys and normalized texts. Two sets of 256 per task use the
same references. [English descriptions](../molecular_2d_matrix/PROTOCOL.md)
exclude natural-product wording. A challenge task uses only the repeated
origin template. Both use the original 4,096 prose references, the majority
with natural-product wording. The positive control uses 100,000 systematic
name references. These fresh panels share their data sources with the old
study. They test transfer within those sources, with a shift in wording.
No unseen-corpus or broad chemical-class generalization follows.

The initial selection omitted 632 historical supplements. Independent review
caught it before analysis. [First selection](../../results/molecular_2d_subspace/rejected_before_scoring/selection.json)
retained without scoring. The [accepted selection](../../results/molecular_2d_subspace/panels/selection.json)
changed 28 queries. Its highest ECFP4 similarity to the 105,835 earlier
matrix rows was 0.398. The maximum against the full 1,643 historical
ChEMBL entries and other fresh rows was 0.397. The [selection review](SELECTION_REVIEW.md)
also checked a sample of neighbor lists. A separate [scoring review](SCORING_REVIEW.md)
caught a dependency on the fresh vocabulary in the original random
dictionary generator. The corrected code indexes every code by global ID.

## Unfitted neighborhood comparison

**PRELIMINARY / EXPLORATORY** · U-centered linear CKA compares the shapes
of the similarity matrices. The residual removes each view's linear
overlap with the same text-derived kernels, retaining the original CKA
scale. Two controls capture weighted token and character-trigram overlap.
Six also capture word prefixes, length, sentence count and opening words.

| Panel | Raw atlas | Raw token counts | After two controls | After six controls |
| --- | ---: | ---: | ---: | ---: |
| English A | 0.05757 | 0.10960 | −0.00183 | −0.00050 |
| English B | 0.06185 | 0.12200 | 0.00448 | 0.00694 |
| Origin A | 0.01203 | 0.02134 | 0.00232 | 0.00313 |
| Origin B | 0.00956 | 0.02193 | −0.00189 | −0.00164 |
| Names A | 0.09255 | 0.12316 | 0.00917 | 0.00356 |
| Names B | 0.10342 | 0.13450 | 0.01684 | 0.01396 |

**PRELIMINARY / EXPLORATORY** · Primary tests use 1,999 row permutations
per English half within heavy-atom, aromatic-ring and length bins.
Each random family averages eight dictionaries. Positive evidence was
required on all six tests at Holm-adjusted p ≤ 0.05.

| Atlas residual relative to | A difference | A adjusted p | B difference | B adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Zero | −0.00050 | 1.000 | 0.00694 | 0.522 |
| Random token vectors | 0.00132 | 1.000 | 0.00785 | 0.522 |
| Frequency-reassigned vectors | 0.01028 | 0.270 | 0.01720 | 0.027 |

Only one contrast passed. The reassigned dictionary had a negative
mean residual, so beating it need not imply a positive residual against
zero. These tests assume conditional exchangeability of identities
within bins. They do not establish a general difference between two
representations under arbitrary shared structure. Removing wording
can also remove genuine chemically meaningful relationships. The result
limits the claim of an **additional** contribution from corpus context.

## Can a fitted subspace preserve angles?

**PRELIMINARY / EXPLORATORY** · Use only reference pairs to select the
leading left and right singular vectors of the centered cross-covariance.
Project held-out rows, retain the energy accounting, then normalize
each direction. These axes maximize training cross-covariance. Other
objectives could select different subspaces. The highest achievable
cosine column is a separate [in-sample upper bound](ORACLE.md) using
every answer. D measures discrepancy between U-centered pairwise
cosines relative to their combined size. An exact match gives zero.

| 32D task | Fitted cosine | Highest achievable cosine | D | Angle CKA | Count CKA |
| --- | ---: | ---: | ---: | ---: | ---: |
| English A | 0.401 | 0.529 | 0.953 | 0.094 | 0.124 |
| English B | 0.386 | 0.520 | 0.950 | 0.097 | 0.099 |
| Origin A | 0.114 | 0.294 | 0.996 | 0.009 | 0.033 |
| Origin B | 0.109 | 0.284 | 0.997 | 0.007 | 0.016 |
| Names A | 0.508 | 0.556 | 0.874 | 0.247 | 0.283 |
| Names B | 0.529 | 0.571 | 0.856 | 0.281 | 0.345 |

On the English halves, both the cosine ≥0.90 and D ≤0.35 criteria
failed. The 32 axes carried about 25–26% of centered molecular energy
and 56–58% of centered text energy, above the 5% minimum. Effective
dimensions fell below the minimum of eight in both views, about 4.9
for structure and 3.5–3.8 for text. The count baseline led on projected
CKA in both halves. Shuffling the training pairs gave fitted cosines of
−0.034 and −0.043. Frozen query edges gave 0.401 and 0.387. This leaves
little evidence of benefit from live query updates in this comparison.
The exploratory 8D fits reached 0.578 and 0.575 but D remained above
0.96. No width from 8 through 256 met the English tolerances.

**PRELIMINARY / EXPLORATORY · Post hoc** · Hold the map fixed and
compare each answer with the average of the 255 other texts in its
panel. Correct-minus-wrong cosines were 0.078 and 0.066 for English,
0.055 and 0.057 for origin, and 0.485 and 0.510 for names. With weighted
counts, the corresponding English differences were 0.119 and 0.104.
These contrasts use each view's own subspaces. They are descriptive,
with no between-model test or common-target retrieval claim.
[Pairing results](../../results/molecular_2d_subspace/pairing.json) ·
[Rotation ceilings](../../results/molecular_2d_subspace/oracle.json)

## What is formal and what remains open?

**PROVEN (Lean 4)** · [Five theorems](lean/README.md) give Gram
invariance, the cosine-deficit identity, and pair, weighted-panel
and off-diagonal bounds. Half the RMS cosine discrepancy lower-bounds
RMS row error under any one linear isometry. A small bound alone
cannot prove closeness. The theorem applies to the chosen directions.
The fitted axes, empirical thresholds and benchmark outcomes are
outside the theorem.

**PRELIMINARY / EXPLORATORY** · The [independent post-run review](REVIEW_POST.md)
recomputed both primary halves. [Checksums](../../results/molecular_2d_subspace/receipts.sha256)
cover the tracked records. These findings rule out the proposed
approximation for the fixed 32D subspaces. A different representation,
a local relationship or a shared low-dimensional feature remains possible.

**HYPOTHESIS** · Give the same molecule two independently authored
descriptions using different vocabulary. Compare molecule-to-description
agreement against agreement between descriptions of the same molecule.
Where authors disagree about the geometry, their disagreement supplies
a useful reference for interpreting the molecular result. Require
separation from matched wrong molecules and token-count controls in
both phrasings. [Program roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)
