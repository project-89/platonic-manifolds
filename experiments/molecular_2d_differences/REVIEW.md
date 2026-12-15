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
