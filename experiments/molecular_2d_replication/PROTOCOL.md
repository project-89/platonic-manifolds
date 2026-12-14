# M2D-L3D · Two directions, fresh scaffolds

**PRELIMINARY / EXPLORATORY** · Program 4B. Local lock after the
feasibility survey, passage review and matching, before new scores.
The [roadmap](../../docs/MOLECULAR_2D_ROADMAP.md) fixed rank two on
the basis of an exploratory rank in [L3C](../molecular_2d_aspects/README.md).

## Scope and decision

**HYPOTHESIS** · Two molecular directions chosen using structural language
carry more structural information to the other source than two chosen
using functional language, and conversely for function. This preference
should survive removal of the fit set's dominant molecular variation,
matching on composition and adjustment for wording.

**Exact replication unavailable.** The [inventory](../../results/molecular_2d_replication/inventory/screen.json)
found zero new scaffolds eligible under the full four-passage rule,
even after looking up 2,961 more PubChem structures for the pinned
annotations. The original common-compound claim stays on hold regardless
of the results here. The subsequent experiment keeps both topics for
each molecule and both transfer directions per panel, with **different
test molecules for each destination source**. It can test preference
within a source. Source differences are confounded with sample composition.

Use the four frozen 138-row L3C training views. Require at least 16
disjoint pairs per destination per panel. A directional screen requires
positive on-topic minus off-topic agreement for each topic, each source
direction and both disjoint panels A and B, on all three metrics both
before and after removing PC1. A second screen also requires each gain
to exceed the analogous gains for weighted-count fits, ECFP4 fits,
fixed-edge fits and the 95th percentile of shuffled live fits. No
choosing a winning rank, averaging away a reversed direction or using
one sample as a replacement. No statistical discovery claims or p-values.

## Precision and selection

The [planning calculation](precision.py) used only the earlier 45
molecules. Delete one molecule at a time and take the jackknife standard
error of each direct rank-two gain. Extrapolate to SE .02 using an
inverse square-root proxy. The four target counts range from 190 to 763
molecules. Round the largest up to 382 pairs per destination per panel.
This rough precision goal is separate from the prior 16-pair floor. It
ignores correlated pairs and selection of rank in L3C. The estimate
was made during lookup of missing structures, before selection and
before scoring. Use all feasible matches and report uncertainty even
if short of the target.

Reuse the L3B [ChEBI 258 export](../../results/molecular_2d_multiview/chebi.json)
and [NCIt annotation pages](../../results/molecular_2d_multiview/sources.json).
Require one NCIt record linked to one PubChem CID or a ChEBI three-star
definition. Use the original full join for the feasibility count. For
the separate panels verify the record's full InChIKey against RDKit,
use connected structures with 6–50 heavy atoms, and require a nonempty
multi-ring Murcko scaffold. Exclude previous connectivities and scaffold
keys across 06A, ChEMBL, L3A, L3B and L3C. Similar analogs can remain.

Mask the NCIt subject, title and IUPAC name or the ChEBI label and
first IUPAC name. Apply [L3C splitting](../molecular_2d_aspects/passages.py).
AI readers saw only the two passage strings and an index, one reader
per record. Retain literal trims or reject generic and contaminated
fields. Archive [offsets and hashes](curation.json). Remove repeated
passages using lowercase ASCII word tokens and exclude prior texts,
connectivities and scaffolds. Prioritize scarcer NCIt items. Broad
classes, metabolites, role labels, residual synonyms and differences
in reader judgment are limitations.

[Within each destination](prepare.py) require equal aromatic presence,
aromatic ring count gap ≤1, heavy atom gap ≤5, heteroatom gap ≤2,
topological polar surface area gap ≤25 square angstroms and character
length ratio ≤2.5 on each topic. Maximize pair count then minimize
sum of squared differences scaled by their limits, with log ratios
for lengths. Use weighted Blossom and integer costs at 1e−9 resolution.
Randomly assign whole pairs in alternation to A and B, with seeds
891272 (NCIt) and 891273 (ChEBI). Pairs are the sampling units.

## Test and controls

Use the unchanged L3C live E7c geometry (100,000 anchors at 512D,
12 steps on the anchor bath, top 25 edges per query, eight CLR updates)
and the same 9.2B-token × 1,024D ZeroNN atlas with SIF pooling. Fixed
query edges are a baseline. No LLM. Require byte-identical numerical
coordinates on the 138 refit queries. Use only archived fit-row Grams
for direction selection. No new text, label or molecule enters a fit.

1. Center unit molecular rows on the 138 fit rows. For each of live,
   fixed and unit binary ECFP4, also subtract projection onto its own
   first fit principal component from centered fit and test rows.
   Refit after removal, without row renormalization. Fit the top two
   left singular vectors of centered XᵀY separately for each source
   and topic. Use those same axes unchanged on held-out structures.
2. Hold the full opposite-source atlas target fixed. Compare linear
   Grams of structure-selected and function-selected two-coordinate
   readouts. Record on, off and the signed difference. Raw means the
   L3C normalized U-centered Gram inner product. Matched means the
   normalized inner product of strict upper Gram triangles of
   within-pair differences. Adjusted means matched after projecting
   both triangles off the span of six corresponding word-form profiles
   from [L3A](../molecular_2d_subspace/geometry.py) and normalizing.
   These profiles use SIF counts, character trigrams, five-letter word
   prefixes, token length, sentence punctuation count and starting
   phrase. This last adjustment uses the held-out wording as a nuisance
   covariate, so it is a descriptive association. It cannot guarantee
   removal of all lexical or semantic confounding.
3. On the same targets repeat with weighted counts in the fit, fixed
   query edges, ECFP4, eight Gaussian and eight frequency-reassigned
   fit vocabularies. The 16 random dictionaries are diagnostics. In
   each of 199 shuffles (seed 891275), permute the assignment of texts
   to fit molecules together across all views, refit and score. Reuse
   assignments across panels and both settings. Report percentile
   references without a significance interpretation.
4. For live atlas gains remove each matched pair in turn, including
   for the raw metric. Recompute normalization and lexical projection.
   Report the range and jackknife SE conditional on the fixed fit and
   matching. Rows sharing a molecule never count as independent draws.
