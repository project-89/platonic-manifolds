# M2D-I3 · What survives matching drug names?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HOLD** · A model could still distinguish
two similar names when its input came from the actual name. Predicting
the same hidden states from two-dimensional structure was much harder.
On 18 tightly matched drug pairs the live molecular projection pointed
toward the correct pairing in 24 of 54 comparisons. Its average direction
cosine was effectively zero. None of the five molecular routes passed the
locked tests of hidden-state assignment or preference for the name.

**PRELIMINARY / EXPLORATORY** · The earlier exploratory
[I2 result](../molecular_2d_sites/README.md) was 58/81 on a different
panel with different class coverage. Only four pairs there had equal
lengths in all three tokenizers. The stronger pairing signal did not
replicate here. Changes in drugs, classes and matching prevent attributing
the difference to spelling alone. Five tightly matched pairs had two
eligible mechanism phrases. That is too little evidence to decide
whether any method can reliably steer mechanism preference.

[Compare controls and inspect pairs](../../results/molecular_2d_names/names.html)
· [Design](PROTOCOL.md) · [Panel](../../results/molecular_2d_names/panel/panel.json)
· [Results](../../results/molecular_2d_names/raw/summary.json)
· [Independent checks](REVIEW.md) · [Lean](lean/README.md)
· [Reproduction](REPLAY.md) · [SHA-256](../../results/molecular_2d_names/receipts.sha256)

**PRELIMINARY / EXPLORATORY · Follow-up** · [I4](../molecular_2d_triples/README.md)
kept one donor fixed against two spelling rivals. The apparent advantage
for distant names in I3 state assignment did not repeat.

## Where the comparison is informative

**PRELIMINARY / EXPLORATORY** · The 18 primary pairs cover 11 ATC
subgroups. Each model contributes one score per pair. Models are
averaged inside each pair, leaving 18 units for resampling. The
intervals below are descriptive 95% paired percentiles. The final column
counts cases in which changing donors actually changed the winning name,
in the correct direction then in reverse, across 54 comparisons.

| Route | Native-state pairing | Mean direction cosine | Name preference | Name flips + / − |
| --- | ---: | ---: | ---: | ---: |
| Live 2D | 44.44% | −0.00013 | 57.41% | 7 / 6 |
| Fixed edges | 46.30% | 0.0004 | 55.56% | 8 / 6 |
| ECFP4 | 57.41% | 0.0109 | 62.96% | 8 / 4 |
| Live → ZeroNN | 53.70% | 0.0017 | 53.70% | 6 / 4 |
| Live → Gaussian code | 46.30% | −0.0002 | 61.11% | 7 / 4 |
| Actual name → ZeroNN | 100.00% | 0.1489 | 90.74% | 14 / 1 |
| Reconstructed native | 100.00% | 0.5829 | 100.00% | 52 / 0 |
| Actual native | 100.00% | 1.0000 | 100.00% | 54 / 0 |

**PRELIMINARY / EXPLORATORY** · Direct state assignment was 44.44%
[29.63, 59.26] and name preference was 57.41% [44.44, 70.37].
Weighting the 11 subgroups equally gave 43.43% and 53.28%. Both
paired comparisons against the corresponding shuffled training and
unrelated donors included zero for each live endpoint. The two-leg
ZeroNN route led its Gaussian counterpart by 7.41 points [−9.26, +22.22]
on state pairing and trailed by 7.41 points [−24.07, +9.26] on names.
Holm-adjusted conditional swap probabilities across all ten primary
tests were at least 0.273. This small study cannot establish equivalence.

**PRELIMINARY / EXPLORATORY** · The last three rows are privileged
comparisons using actual held-out names. The native control transports
the early subject states. The reconstruction restricts these states to
the same 256D target space and centered radius as the molecular routes.
The actual-name ZeroNN comparison bypasses structure prediction. Its
perfect assignment despite a mean cosine of just 0.149 illustrates how
a preference for the right pairing can coexist with imperfect alignment.

## Two different ways to count success

**PRELIMINARY / EXPLORATORY** · Before decoding we compare the
difference of the two predicted six-token states with the difference
of the two true states. A positive cosine favors the matched pairing. A
small positive cosine earns the same credit as a large one. After decoding
we compare the two supplied name or mechanism answers under both patches
using mean token log probability. An improvement in relative preference
can leave the winner unchanged. On the five primary mechanism pairs
the live route scored 46.67% [20.00, 80.00], with one correct and one
reverse flip. The native state scored 73.33%. These labels are archived
phrases. Forced choice cannot validate a biochemical claim or show that
the decoder can produce an answer freely.

**PRELIMINARY / EXPLORATORY** · Including the 16 additional pairs that
do not share a trigram gives 34 pairs across 18 subgroups. On this
wider set live scores were 55.88% for state pairing, 60.78% for names
and 60.00% on the ten eligible mechanism pairs. These totals include
the primary sample.

**PRELIMINARY / EXPLORATORY · Post hoc** · In the [disjoint breakdown](../../results/molecular_2d_names/fragments.json)
the 16 additional pairs contributed 33/48 correct state assignments
(68.75%, mean cosine 0.0193) compared with 24/54 among the 18 primary
pairs. Only four subgroups occurred on both sides. Four primary pairs
shared listed stem hits, while none of the additional pairs did. This
suggests a follow-up in which the *same donor* faces more than one
matched alternative. The current difference is confounded by pair
composition.

## Cohort and provenance

**PRELIMINARY / EXPLORATORY** · Data from the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about),
using four frozen phase-4 small-molecule pages and eight mechanism
pages. The previous 27-class vocabulary supplied no usable additional
matched mechanism pairs. We used unambiguous three-character ATC
prefixes throughout I3. Neither the class inventory nor cohort is
identical to I2. The [source lock](../../results/molecular_2d_names/panel/lock.json)
pins the archived page bytes.

**PRELIMINARY / EXPLORATORY** · From 3,475 archived records the screen
retained 316 candidates in 255 structure groups. Independent matching
maxima fell from 121 same-subgroup pairs to 63 with equal token counts,
43 with equal listed stem hits, 39 with character length within two,
35 after matching nearest training-name similarity, and 18 sharing
a contiguous three-letter fragment. Jointly prioritizing mechanism
coverage and fragment matches yielded 34 disjoint pairs including all
18 primary pairs. No intervention outcomes entered selection.

**PRELIMINARY / EXPLORATORY** · All 68 donors have distinct connectivity
from earlier paired drugs. All 68 also appeared as unlabeled supplementary
structures in M2D-01. Seven of those links required matching by molecular
connectivity across database IDs. No wholly unseen pair survived. There
was no exact identity overlap with the 100,000 anchors, but 49 donors
had an anchor similarity ≥0.40, 16 shared an anchor scaffold and only
two pairs cleared both checks. The 512D bath stayed fixed during
insertion. Eight live CLR steps changed query weights by 28.45% in
relative norm. The I2 projection basis, 768 training references, early
span and three recipients were held fixed.

**PROVEN (Lean 4)** · [Five matching results](lean/README.md) show what
identical feature codes can remove from a two-answer contrast. Similar
spelling alone yields no numerical bound without assumptions on how
scores change. The old V3 list matches literal substrings and does not
cover every possible name family. This experiment cannot claim to have
removed every lexical effect.
