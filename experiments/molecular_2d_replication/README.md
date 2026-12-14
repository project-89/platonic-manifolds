# M2D-L3D · Can two molecular directions distinguish structure from function?

**PRELIMINARY / EXPLORATORY** · Program 4B · 14 December 2026

## Story Emerging from the Data

The earlier two-direction result did not generalize in this fresh-scaffold
test. When the NCI Thesaurus (NCIt) supplied the axes, the structural
axes did better on both sets of ChEBI structural descriptions. They also
did better on **functional** descriptions. This pattern is consistent
with two generally useful structural directions. It gives little support
to separate coordinates for structure and function.

Matching compounds on gross chemistry preserved the first result. After
adjusting for wording, the advantage changed sign on the second panel.
Removing the dominant molecular direction and fitting again gave the
same reversal. The reverse transfer from ChEBI to NCIt was also unstable.
No comparison cleared all controls. This leaves open other kinds of
molecular–language correspondence, including transfer through a recipient
language model. There was no LLM in this experiment.

[Interactive comparison](../../results/molecular_2d_replication/replication.html) ·
[Locked protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) ·
[Independent recomputation](REVIEW_POST.md) · [Replay](REPLAY.md) ·
[Geometric proofs](lean/README.md)

## What we could test

**PRELIMINARY / EXPLORATORY** · There were zero eligible unseen
scaffolds with four usable passages under the original common-molecule
rule. The [inventory](../../results/molecular_2d_replication/inventory/screen.json)
includes 2,961 additional [PubChem](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest)
lookups for the existing annotation pages. Only 31 fresh scaffold groups
even met the full-join structure and property requirements. The exact
same-compound replication is **unavailable**.

The separate experiment kept the [L3C](../molecular_2d_aspects/README.md)
fit set of 138 molecules. Each of the 688 new molecules had both
structural and functional prose from one source. The two evaluation
sources covered different compounds. The NCIt → ChEBI direction used
292 test molecules per panel, and ChEBI → NCIt used 52 per panel.
Each matched pair stayed together. All 688 multi-ring scaffolds and
connectivity keys were unique and absent from previous study sets.
The two panels share the same fit and atlas. They check generalization
on disjoint molecules without providing independent retraining.

We used three-star definitions from [ChEBI release 258](https://www.ebi.ac.uk/chebi/downloads)
and National Cancer Institute Thesaurus annotations from the [pinned
PubChem pages](../../results/molecular_2d_multiview/sources.json). AI
readers reviewed 1,034 pairs of passages blind to alignment scores.
We archived literal substring offsets and exclusions. Typical NCIt
structure passages were much shorter than its function passages.
ChEBI showed the opposite pattern. Differences between the source
directions cannot be attributed to the writing alone.

## How to read the experiment

**PRELIMINARY / EXPLORATORY** · The molecular input was a 2D graph.
Queries used E7c top-25 neighbors in the locked 100,000-anchor, 512D
bath with eight live CLR updates. The earlier bath hit its 12-step
budget, so convergence remains unestablished. Text used the same
9.2B-token, 1,024D ZeroNN atlas. Only earlier compounds supplied
the two fitted axes for each source and topic. The readout uses just two
directions of the 512D graph.

For a fixed language target, compare the neighborhoods of new molecular
projections against the target's neighborhoods. Subtract the score using
directions selected from the other topic. Positive gain means the
matching topic did better. The first metric uses U-centered kernel
alignment (CKA) on all sampled compounds. The next uses differences
within composition-matched pairs. The third also removes six measures
of shared wording from both sets of differences. Each score is a separate
association measure. Changes between them do not isolate causes.

| Transfer and target | Raw A / B | Matched A / B | Matched and wording adjusted A / B |
|---|---:|---:|---:|
| NCIt → ChEBI structure | +.0386 / +.0219 | +.0192 / +.0126 | +.0329 / −.0128 |
| NCIt → ChEBI function | −.0157 / −.0330 | +.0083 / −.0199 | +.0195 / −.0284 |
| ChEBI → NCIt structure | −.0520 / +.0070 | −.0946 / −.0092 | −.0736 / −.0167 |
| ChEBI → NCIt function | +.0212 / −.0124 | −.0066 / +.0224 | −.0776 / +.0365 |

**PRELIMINARY / EXPLORATORY** · In the strongest-looking raw result,
direct ECFP4 axes gained +.0883 and +.0435, both above the corresponding
live gains. The 95th percentiles over 199 joint identity shuffles were
+.0398 and +.0454. The wording-adjusted gain of +.0329 in panel A
exceeded its shuffle reference of +.0271, but fixed edges gave +.0330
and the gain reversed in B. With the first molecular principal component
removed before refitting, adjusted gains became +.0229 and −.0161.
The [48 comparisons](../../results/molecular_2d_replication/analysis/summary.json)
cover two topics, two source directions, two panels, three metrics and
two treatments of the leading component. These comparisons are dependent.
The required sign pattern failed and none cleared the full controls.
The design gives no equivalence claim or p-value.

## How much uncertainty remains?

**PRELIMINARY / EXPLORATORY** · For the ChEBI structural target,
the conditional delete-pair standard errors for +.0329 and −.0128
were .0197 and .0195. The 26-pair NCIt panels gave much less precision
on some comparisons. Both sources cleared the 16-pair minimum. Neither
reached the conservative 382-pair planning target. Estimates exclude
uncertainty in fitting, text selection and matching.

A [post-run proximity check](../../results/molecular_2d_replication/coverage.json)
found 487 of 688 new molecules at ECFP4 similarity ≥.40 to at least
one earlier 06A or L3A structure. Two had equal bit fingerprints despite
different connectivity keys and scaffold strings. Both were in A, one
per target source. Removing their respective pairs leaves the structural
wording-adjusted ChEBI gain at +.0331, with B unchanged. Only 4, 1, 6
and 15 pairs in NCIt A, NCIt B, ChEBI A and ChEBI B respectively had
both members below .40. The data cannot support a distant-analog claim.

**PROVEN (Lean 4)** · [Eight results](lean/README.md) cover removal
of one fitted direction, its Gram effect, matched differences and
coordinates orthogonal to the removed component. They explain why we
refit the axes. They do not certify the empirical result.

**HYPOTHESIS** · For a stricter semantic test, first obtain separately
authored structural and functional descriptions of the same unseen
molecules, with comparable lengths and held-out analog families.
Keep molecular donor interventions in a frozen LLM as a separate causal
study. The present null result concerns a two-axis geometric readout.
