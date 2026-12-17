# A molecular family is easier to recognize than a molecule

## Story Emerging from the Data

How much can we learn about a molecule from its structure before
anyone tells us its name? In the earlier test, a structure could
help find a description written in the same style as the examples.
Here we changed the writer. We learned how structures correspond to
the language of a chemical dictionary, then asked new structures to
find their own entries in a cancer thesaurus or an encyclopedia.

The match survived. It even survived reversing the sources. Mixing
up the example pairs made the search much harder. Yet a simple
word count carried much the same information, and keeping more
detail in the language map helped most clearly when we kept the
original source.

One group of fatty acids shows why those findings fit together.
Many of the structures resemble each other, and their descriptions
share words about chain length and bonds. The maps can agree about
which molecules belong together while leaving the differences inside
that group unresolved. When we compared each description with the
one for the most similar structure, the advantage largely disappeared.

That distinction suggests a more demanding experiment. Give the
system descriptions that agree on the family and differ in one
chemical fact. Can the structure tell us which version is right?

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L6** · Follow-up for the discussion
of the molecular paper. This evaluates retrieval without an LLM in
the scoring path. It is separate from the frozen-model intervention,
the manuscript's locked evidence and the earlier English width study.

![Language width by source, paired controls and both directions of transfer](../../../results/molecular_2d_crosswidth/transfer.png)

**Figure.** A shows the percentage of structures with the correct
entry among the first ten results. Vertical scales and chance levels
vary with the candidate set. B compares chemistry with each indicated
alternative using paired 95% intervals. C reverses the source of
the reference descriptions. A molecule supplies the query in every
case. [Print figure](../../../results/molecular_2d_crosswidth/transfer.pdf)
· [Explore first place and Top-10](../../../results/molecular_2d_crosswidth/comparison.html).

### Which result belongs in the paper?

**The correspondence survives a change of source.** At 4,096 dimensions,
chemistry put the right text on the shortlist for 31.25% of NCIt pairs
and 14.96% of Wikipedia pairs. Shuffled calibration gave 9.66% and
8.03%. The paired gains were +21.59 [13.35, 29.83] and +6.93
[1.82, 12.23] percentage points. Each direction improved in both
article draws. First place was uncommon at 3.98% and 2.01% against
chance of 1.14% and 0.73%. Retrieving an entry from a list is a
different outcome from generating its name.

**What transfers remains open.** Broader scientific articles reached
32.95% and 16.06%, shuffled chemistry words 32.67% and 13.87%, and
weighted counts 32.39% and 14.23%. All four methods beat all 999
supplementary reference permutations on each panel (Holm p = .008
over eight tests). This asks whether completely mixing up the
references matters. The same experiment gives no clear advantage
to the original chemical word order. Shared chemical categories and
vocabulary remain plausible explanations.

**More language dimensions helped selectively.** The earlier English
panels improved from 16.70% to 18.36% as width doubled from 2,048
to 4,096. The paired change was +1.66 points [0.29, 3.13].
Counts also reached 18.36%. With a change of writer the gains were
+0.85 [−2.84, 4.55] for NCIt and +0.91 [−1.09, 2.92] for Wikipedia.
These data do not locate a ceiling. They also leave open whether
more paired references or more fitted axes would change the result.

### Why an impressive geometry score can coexist with a weak match

**Post hoc diagnostic.** Compare the pattern of similarities among
molecules with the pattern among their descriptions before fitting
a rotation. On the NCIt panel, their centered alignment (CKA) was
0.628. Counts alone gave 0.627. Omitting the largest group of
16 related compounds reduced the chemistry result to 0.370. The
shortlist advantage over shuffled references persisted among the
remaining queries at 28.82% versus 11.81%, keeping all candidates.

| At 4,096D | NCIt | Wikipedia |
| --- | ---: | ---: |
| Mean share of all rivals beaten | 67.39% | 57.53% |
| Wins against the closest fingerprint rival | 53.81% | 45.41% |
| Same comparison after shuffling references | 53.89% | 51.40% |
| Projected mean cosine with fitted rotation | 0.127 | 0.044 |
| Maximum projected mean cosine given all test answers | 0.530 | 0.472 |

A close rival is another test molecule with the highest ECFP4
Tanimoto similarity. Tied nearest neighbors share weight. The
comparison is descriptive and several queries can have the same
rival. The last row optimizes a separate rotation in each direction
after seeing the answers. Its ceiling applies only to unit directions
in the chosen subspaces. Together these observations support a
coarse correspondence. They do not establish that the two spaces
coincide under rotation.

### What actually crosses the gap

A query starts with bonds and atoms. The 100,000-structure graph
uses circular fingerprints, MACCS keys and calculated descriptors,
including QED. Each query has 25 neighbors and 8 adaptive coupling
updates, compared with a frozen-edge control. The original 12-step
anchor solve missed its convergence criterion. This is a finite
512-dimensional molecular representation.

The other side contains text. We rebuilt the language coordinates
from 42,602 published articles in the [Common Pile PMC collection](https://huggingface.co/datasets/common-pile/pubmed).
We removed passages sharing normalized five-word sequences with
screened descriptions, including masked candidates later excluded.
Two disjoint samples per journal group each supply 100 million tokens.
The chemistry shuffle preserves each article's token inventory and
within-word pieces. It disrupts local word order while retaining
the article's subject and much of its chemical vocabulary.

Each of six spectral ZeroNN maps has 4,096 coordinates. Taking
equal prefixes from both directional halves changes width while
keeping the underlying fit fixed. All methods share the same
vocabulary and inverse-frequency weights. Weighted counts replace
the spectral vectors with one coordinate per token. The common
vocabulary covers 99.972% of token occurrences. New screening
and a higher fitted rank mean that even the narrower maps differ
from those in [the previous experiment](LANGUAGE_SCALE.md).

Only the reference examples connect the two sides. We center each
space on the references, project onto principal axes and fit one
orthogonal map allowing reflections. Candidate scores use the full
centered text norm. A query sees no name, prose or class label.
Two AI readers screened descriptions before scoring. No language
model supplies coordinates or predictions.

### What changed with the writer

Each new structure has a [ChEBI](https://www.ebi.ac.uk/chebi/about)
description and a separately credited description from the NCI
Thesaurus or English Wikipedia. Fit on one source, rank all the
other source's test passages, then reverse the sources. The
molecule remains the query in both directions. Removing the
subject and known aliases, screening for copied passages and
requiring a common fact limits the problem. Different editors
can still share terms, facts and source material. The texts
need not describe exactly the same set of facts.

NCIt contributes 88 new identities, with 138 reference molecules.
Wikipedia contributes 137 previously unseen multiring scaffolds,
with 94 reference molecules. Both use 32 fitted axes. The earlier
English sets reuse 512 structures, 4,096 reference pairs and 128
fitted axes. One choice among 256, 88 and 137 candidates gives
different chance rates. Compare methods within a set. Across sets,
the writers, chemical families, calibration size and candidate
difficulty change together.

The interval calculation averages both article draws and reciprocal
directions inside each molecule, then resamples molecules 9,999
times, stratifying the earlier English panels. Intervals condition
on these fits and candidate sets. The same ChEBI collection and
overlapping references connect the two editorial tests. Eligibility
favored shared, recognizable facts. Close historical neighbors remain.

[Decision rules](../../../experiments/molecular_2d_crosswidth/PROTOCOL.md)
· [Full results and alternatives](../../../experiments/molecular_2d_crosswidth/README.md)
· [Cohort review](../../../experiments/molecular_2d_crosswidth/REVIEW.md)
· [Sources and replay](../../../experiments/molecular_2d_crosswidth/REPLAY.md)
· [Raw evidence](../../../results/molecular_2d_crosswidth/receipts.sha256)
