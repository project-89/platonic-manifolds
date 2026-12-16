# M2D-L4 · Does chemical subject matter improve the map?

## Story Emerging from the Data

Earlier maps found many systematic names and fewer descriptions. The
same pieces of a name repeat across molecules. To see whether language
adds anything through context, change the subject people write about,
keep the forms of writing similar and try the same molecular queries.
If chemistry helps, check whether that advantage follows the words
into another independently edited source.

## Technical Details & Receipts

**HYPOTHESIS** · Chemistry improves held-out description retrieval
over general prose when both can use exactly the same tokens. This
protocol is fixed after selecting and preparing inputs, before scoring.
The panels have been examined previously. Results remain
**PRELIMINARY / EXPLORATORY**. No LLM, generation, intervention or
inference about all corpora.

### Exposure and scale

Use [Stack Exchange contributors, HuggingFaceTB snapshot](https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/tree/fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0)
with per-post attribution and ContentLicense in the retained Parquet.
See [source digests](sources.json). Use title, question and answers
from shard zero of each site. Remove markup and URLs, exclude normalized
duplicates within site and any thread containing even one contiguous
five-word match to any reference or evaluation string used here (entire
string if shorter). Words are lowercase ASCII alphanumeric runs. This
screens near copies, with no guarantee against paraphrases, aliases or
shared facts. Exclusions also remove some ordinary chemistry terminology.

Prepare two disjoint random draws of threads per site. Take token prefixes
within each draw, allowing a partial final thread. General means equal
budgets of cooking, history, movies and travel. Compare with chemistry,
physics and equal parts chemistry and physics, all at 1M and 10M tokens
per draw, then 20M pooling the two 10M draws. Add organic-chemistry tagged
threads at 1M per draw. This subset can overlap chemistry. The combined
and pooled conditions also reuse threads. These are sensitivity checks.
Do not recycle documents to reach 100M or 1B.

Keep the GPT-2 tokenizer and directed harmonic window of five, without
crossing thread boundaries. Fit the ZeroNN shifted positive PMI spectral
atlas with shift 5, 4 power iterations and seed 42 on active coordinates.
Pack the leading 1,024 singular directions from each side in half
precision. Re-normalize each directional half at 256, 512, 1,024 and
2,048 total dimensions. This is a static language measurement. Common
SIF weights use pooled unigrams of the three pure 20M arms (+0.5 smoothing,
a=0.0001), fixed even in the smaller samples. Scale changes the word
contexts available to the atlas, with the weighting rule held constant.

### Molecular queries and readout

Reuse [L3A](../molecular_2d_subspace/PROTOCOL.md) with 100k unlabeled
structures at 512 dimensions, the earlier finite 12-step anchor solve
(which missed convergence), 8 live CLR updates on the query edges and
a fixed-edge control. Recheck all exclusions. Two groups of 256 each
for English descriptions, source-organism sentences and systematic
names. English and source use the 4,096 PubChem prose pairs. Names
use the first 4,096 systematic pairs. All queries come from structure
alone. Names are candidates or reference labels only. Descriptions
replace the subject with “The molecule” but retain chemical terms.

Use [the matrix readout](../molecular_2d_matrix/SCORING.md) with a
128-dimensional map in every primary panel. PCA and orthogonal
Procrustes including reflections use only paired references, separately
per atlas. Rank by full centered target cosine with fractional ties at
1e−10. Compare fixed edges and a shuffled reference pairing. Report
Top-1 and Top-10, fractional pairwise wins and true cosine. Local Top-1
uses the query and five closest alternatives within its panel by
standardized Euclidean distance on the 15 computed descriptors. This
controls for broad physical similarity, with no guarantee of a common
chemical family. Independently compare unfitted U-centered CKA and its
residual inner product after the six [L3A](../molecular_2d_subspace/PROTOCOL.md)
wording controls. Include raw weighted token overlap itself.

Test a change of writer on [L3C](../molecular_2d_aspects/PROTOCOL.md)
full masked descriptions. Use its 138 fit rows, 32 map dimensions
and 45 held-out molecules in both ChEBI to NCIt and reverse directions.
Fit the mean, axes and rotation on the source texts only. Score the
other source among 45 candidates. Directions share molecules. Do not
pool these trials into the main endpoint. Editorial differences include
content. Historical neighbors may occur in this set.

### Decision and alternative explanations

**Primary** · 10M tokens, 1,024 dimensions, English Top-10 with common
vocabulary across all eight 10M atlases. Require positive chemistry
minus general on each of the two panels in each of the two corpus draws
and a positive lower end of the pooled paired 95% percentile interval.
Average draws within molecule before resampling molecules within panel
(9,999 draws). This interval describes query sensitivity with candidates,
calibration pairs, models and texts held fixed. It cannot establish a
population effect over training corpora. No cell selection or independent
replication credit from reusing molecules.

**Specificity** · Also require a positive pooled gain over physics,
common-support weighted counts and the average of eight controls
reassigning chemistry vectors within adjacent frequency groups (256
tokens, per corpus draw). Require positive residual CKA on both halves
and draws before claiming supporting evidence from unfitted geometry.
No gain here can establish a unique rotation, superiority of live
updates or general semantic understanding.

**Diagnostics** · Native coverage uses each atlas's own supported
tokens. Common coverage intersects tokens with both directions present
across domains and draws at the given size. Report the fraction of token
occurrences covered. Compare both at all widths and budgets. Add a
single common vocabulary across the entire ladder at 1,024 dimensions
to isolate scale. Include weighted counts and a shared independent
Gaussian token dictionary on the primary mask. Any empty pooled string
gets the same zero vector before centering and is logged. No strings or
queries may be silently omitted. Preserve raw query ranks, controls,
all cells, code, environment and SHA-256 receipts. Repeat from the
clean local pins and recompute the summary from saved rows.

**Pre-score review refinement** · For specificity also require a positive
residual after adding the matching masked weighted-count cosine matrix to
the six full-text controls. A pure masked count dictionary should leave
zero by construction. As a separate diagnostic rank the ChEBI texts
against NCIt and back by raw text cosine, with no molecules or pairs
used for calibration. Suppress local metrics on cross-source panels.

**Numerical method** · When both text fit dimensions exceed 1,024,
use deterministic Lanczos (tolerance 1e−12) on the smaller centered
training Gram for its leading axes. Keep the same full test norms.
Check this against the dense PCA readout on synthetic inputs.
