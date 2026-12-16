# M2D-L5 · Does a larger chemistry library help on new molecular families?

## Story Emerging from the Data

The previous chemistry map put more correct descriptions on a shortlist.
We want to know whether that benefit survives a change from online
discussion to research articles and transfers to new molecular families.
If word order matters, keeping every word and shuffling its neighbors
within the same article should weaken the effect. If merely counting
words works as well, the evidence for a special benefit of local
language context remains weak.

## Technical Details & Receipts

**HYPOTHESIS** · This is a local, prospective scoring lock for the
[previously specified follow-up](../../docs/MOLECULAR_2D_ROADMAP.md).
Input and eligibility preparation precede the lock. No cross-domain
scores have been inspected. All results remain **PRELIMINARY / EXPLORATORY**.

### Queries

From the [L3A English pool](../molecular_2d_subspace/PROTOCOL.md)
continue after 13 historical batches in the original deterministic
order. Retain the first 512 eligible new structures, or one complete
panel of 256 if the second is unavailable. Reject shared connectivity,
exact multi-ring scaffolds and ECFP4 Tanimoto at or above 0.40 against
M2D-06A, the historical ChEMBL sets, L3A–D, the 11 later drug and
property panels named in panel.py and earlier selections. Reject
normalized text reuse against historical query/reference text and
new selections. Use the same anonymous subject style. Structural terms
and some names of related compounds remain. The descriptions are from
the same PubChem export as L3A. This does not supply independent
descriptions of the same facts.

The 100k molecular graph in 512 dimensions, its finite 12-step fit
which missed convergence, its fingerprints and computed descriptors,
8 live query edge updates, fixed-edge controls and 4,096 labeled
calibration structures are unchanged. Keep each reference and its
text together unless running the shuffled-pair control. Fresh query
vectors use structure only. No LLM inference or generation.

### Language experiment

Use two subsequent [Common Pile PMC](https://huggingface.co/datasets/common-pile/pubmed)
full-text shards 14 and 15. Select chemistry and related journals by
the fixed venue rule in acquire.py, including molecular, materials,
polymer and pharmaceutical venues. Sample a broad scientific comparison
from other journals with a deterministic ID filter excluding adjacent
titles. Texts differ in subject, length, editorial practices and term
frequencies. This is a venue-based contrast, not pure organic chemistry
or a contrast with everyday language.

Remove short paragraphs, selected markup and any paragraph sharing a
contiguous normalized five-word span with a study text, including
the older English, reference and editorial panels. Repeat the screen
after joining paragraphs. Keep whole words in the phrase screen
using ASCII alphanumeric runs. Reject duplicate article IDs and
identical normalized articles. This is not a guarantee against
aliases, shared facts or all paraphrases. Split by normalized article
hash, sort by hashed PMC identifier, then take matched token prefixes.
Only the last article in a prefix may be partial.

Construct disjoint A and B samples at 100M tokens per domain per draw.
Take nested prefixes at 10M, and pool both 100M draws for 200M.
The pool is dependent. At 100M add a chemistry control within each
draw. Randomize whitespace-delimited GPT-2 token runs independently
within each article, preserving subwords, all token counts and article
boundaries. Leave the last unit in place to handle truncation. Use
one locked seed per draw. This destroys local ordering while keeping
same-article co-occurrence. No token pairs cross articles. The two
domains do not share matched frequencies with one another.

Keep the L4 spectral atlas operator, harmonic window 5, shift 5,
four power iterations and seed 42. Reuse the original tokenizer and
fixed L4 pooled SIF frequencies for every comparison. Count windows
by source token with a compiled implementation checked against the
previous estimator. Retain the complete spectrum of 1,024 fitted
singular values, a digest of all token rows and the full evaluation
vocabulary slice. The vocabulary is selected after spectral fitting.
This language atlas is a static measurement.

### Decision

**Primary** · Fresh molecules only. Fit PCA and the 128-dimensional
orthogonal map on paired references only as in [L4](../molecular_2d_domain/PROTOCOL.md).
Fit separately for each atlas. Use 1,024 language dimensions and the
intersection of supported words across all six 100M atlases including
the order controls. Rank each correct description among its 256
candidates by full centered target cosine. Give fractional credit for
ties within 1e−10. The endpoint is the proportion in the first 10.

Require chemistry above broader science in every fresh panel and both
article draws and a positive lower end of the pooled 95% query interval.
Use the L4 stratified percentile bootstrap with 9,999 replicates. Average
draws within molecule before resampling within each panel. All intervals
are conditional on these candidate pools, fitted maps and corpora.

**Additional context claim** · Only if primary passes, require positive
lower endpoints against both the matched order shuffle and weighted
one-hot counts, plus positive direction in each article draw for each
comparison. This is a conjunction, with no selection among contrasts.
The stronger interpretation of transfer across wording also requires
a pooled positive difference against broader science and counts on
both directions of the older 45-molecule ChEBI and NCIt test with 138
other calibration molecules and 32 map dimensions. The reused small
panel is a diagnostic, never a fresh replication.

**Scale** · Compare 10M, 100M and 200M on a single shared vocabulary
across the journal grid at 1,024D. For directional evidence of a
10M to 100M gain require improvement in each draw and a positive
lower bound over fresh queries. Report the pooled 200M point
descriptively. Also report size-specific shared masks at 256, 512,
1,024 and 2,048 language dimensions. Never select a winning cell to
replace the primary. The molecular representation and map width stay
fixed. Do not infer a universal scaling law.

**Diagnostics** · Report first place, fraction of alternatives beaten,
mean correct cosine, local first among six descriptor-matched options,
raw U-centered CKA and the contribution remaining after L4 wording
and matched-count adjustment, fixed molecular edges and shuffled
reference labels. Retain the older English panels separately. Apply
the archived L4 discussion maps to fresh queries with their original
mask. Those older corpora were screened before the new texts existed,
so treat this as an unscreened, descriptive transfer check. Validate
the old ranks against their earlier receipts. Use no metrics to refit.
Preserve all raw ranks and checksums in the leaf and retain the full
source selections and dictionaries' evaluation slices locally.
