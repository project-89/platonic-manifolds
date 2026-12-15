# I5D · Independent review

Verbatim review before selection and measurement.

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1**
>
> The remaining inventory supports a substantial identity-disjoint test. Excluding all 488 I5C identities left 4,564 candidates. Recomputing historical similarities against I5C and requiring a recorded stem and peak ECFP4 below 0.70 left 2,248. An illustrative allocation produced 257 disjoint triples across 106 stems, matching both tokenizer lengths and excluding close neighbors within triples. Of 771 donors, 593 had historical neighbors. Applying strict historical fingerprint and scaffold exclusions yielded only 14 triples in this allocation. Report these populations separately.
>
> Nine reference pairs have exactly identical molecular coordinates. Exclude zero-length differences before nearest-neighbor selection. Freeze the distance tolerance, neighbor count, tie order and reciprocal-edge weighting. Measure held-out contrast coverage separately from retrieval. The candidate anchor span must use molecular rows, while the objective uses local differences.
>
> Primary comparison should be Qwen three-way accuracy against the frozen I5B set at 96 pairs, with paired stem-group intervals. Average the 24 random fits before secondary comparisons. Retain ZeroNN and fingerprint controls. Earlier panels are exploratory.

**Disposition · PRELIMINARY / EXPLORATORY** · The panel builder reserves triples with no historical fingerprint or scaffold neighbor before allocating the remaining triples. This gave 259 triples in the locked assignment, including 14 reserved triples. It also sets aside disjoint neighboring pairs from the remaining rows. The selector excludes zero-length edges before sorting. The original I5B individual set and the 24 draws are matched exactly.

## Pre-scoring verification

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R2**
>
> The local selector now optimizes normalized neighbor differences while retaining individual molecules as anchors. Zero-length differences are excluded before neighbor selection. The exchange calculation uses the same objective as the greedy pass. All 30 sets have 96 distinct indices.
>
> I verified 1,037 unique names, connectivity keys and ChEMBL IDs across 259 triples and 130 separate pairs, exact stem and both token-length matches, and 14 reserved triples. The screen excludes all I5 and I5C identities before allocation. All donor roles enter scoring, including zero-distance comparisons. Earlier panels are separate. No blocking issue found. No outcomes inspected.

## Independent reconstruction after scoring

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> Selecting for local differences preserved more of the geometry separating nearby molecules, yet produced no clear retrieval gain. Across 1,037 held-out molecules, five-neighbor retention rose from 41.46% to 45.82% while individual retention fell from 55.38% to 50.46%.
>
> On 777 three-way queries, local versus individual selection gave Qwen 277 versus 282 hits and ZeroNN 263 versus 273. Paired 95% bootstrap intervals across 106 stems were −4.52 to +2.93 and −5.36 to +2.72 percentage points, respectively. On 260 close-pair queries, Qwen scored 127 versus 131 and ZeroNN 131 versus 132.
>
> I independently reconstructed both maps from the archived charts and states. Margins agreed within 1.1 × 10⁻¹⁴. Geometric retention and paired intervals against individual selection and 24 random fits reproduced. The primary prediction missed. The data leave modest gains and losses plausible.

**PRELIMINARY / EXPLORATORY** · This check covers the prespecified comparisons. The later [pair-direction analysis](../../results/molecular_2d_differences/direction/summary.json) is a separate post hoc calculation.
