# M2D-L3B · What geometry do two descriptions of the same molecules share?

**PRELIMINARY / EXPLORATORY** · Program 4B. One matched source cohort.
This is a comparison of natural similarities with no fitted rotation,
language model, supervised axes or tuning on the outcomes. The comparison
covers all ten pairs among five views of the *same* molecules.

## Decisions before inspecting scores

**HYPOTHESIS** · The unprojected 2D structure, ChEBI and NCIt views have
a shared geometry beyond coarse chemistry and lexical overlap. Ask first
how well the two descriptions agree. Evaluate their agreement before
interpreting either comparison with structure.

- For all three links require positive matched agreement after Holm
  correction at 0.05 and a positive advantage over the corresponding
  weighted-count statistic in both effect size and the same family of
  tests. This is the screen for additional correspondence. Hold that claim
  if any component fails. Permutation probabilities refer to the specified
  exchangeability model, not a general test of equal representation quality.
- For a strong joint geometry require at least 0.90 normalized U-centered
  Gram agreement with *each* prose view on the primary cohort, in addition
  to the screen above. This is a stringent, newly chosen profile criterion.
  M2D-L3A used row cosines on different, projected data. By the
  [joint agreement bound](lean/README.md), an agreement between prose
  profiles below 0.62 precludes this target for **any** one unit profile
  on the same pairs, even a hypothetical structural representation. It
  leaves alternative language encodings, subsets and local geometry open.
- Match before measuring. If fewer than 16 disjoint matched pairs remain
  in the primary cohort, report descriptive scores only and hold both
  claims. Never promote a secondary result to rescue a failed screen.

## Source and scope

Use the [PubChem query manifest](../../results/molecular_2d_multiview/sources.json)
and [ChEBI export](../../results/molecular_2d_multiview/chebi.json).
Match single-CID NCIt records through PubChem properties to a single
ChEBI three-star definition by the **full InChIKey** and check it
against RDKit. Distinct editorial sources plus copy screening are a proxy
for independent prose. No assumption of disjoint references or authors.

Use the [selection code](prepare.py). Remove the introductory NCIt
subject. Remove the title, IUPAC name, ChEBI label and that subject from
both definitions where they occur as whole expressions. Exclude passages
with a six-word common run, word-set Jaccard ≥0.50, fewer than six words
or more than 3,000 characters. Exclude duplicate normalized texts.
Synonyms, individual terms and structural nomenclature can remain.

Screen all M2D-06A rows, both original ChEMBL pools and accepted M2D-L3A
queries. Exclude overlapping connectivity and ECFP4 ≥0.40 against these
or earlier accepted rows. The primary panel requires a new, unique
non-isomeric multi-ring Murcko scaffold. Report a separate challenge
panel of molecules without a multi-ring scaffold. No inference about
novel scaffolds for that panel. Structural eligibility is label-blind
apart from availability, identity, masking and duplicate screens.

1. Live 2D molecular directions reuse M2D-06A's 100,000 × 512D graph,
   E7c top 25, local sphere solve and eight CLR query edge updates.
   Matched frozen edges are a control. The anchor fit remained at its
   12-step budget. Report the ECFP4 Tanimoto kernel separately.
2. PubChem systematic names, ChEBI definitions and National Cancer
   Institute Thesaurus descriptions use the fixed 9.2B-token, 1,024D
   ZeroNN atlas with prior tokenizer, leading space, normalized halves
   and normalized SIF pooling. Controls use explicit unit weighted token
   counts, eight Gaussian codebooks and eight frequency-reassigned
   codebooks from M2D-L3A. Use the same vocabulary IDs across all texts.
3. PubChem molecular weight, XLogP, TPSA, hydrogen bond donors and
   acceptors, rotatable bonds and heavy atom count. Standardize each
   property across the complete panel then unit-normalize each row.
   These are computed 2D descriptors. E7c includes related descriptors
   at weight 0.10. A high structure–property score is a consistency
   check. It cannot establish independent prediction of lab measurements.

## Statistics

**PRELIMINARY / EXPLORATORY** · For each view take the strict upper
triangle of the U-centered Gram of unit rows, normalized to length one.
Their dot product is unprojected linear CKA. Pair ordering and row sets
must agree across views. Report all raw scores, including negative ones.

As a harder control, group rows by ring count (0, 1, 2, ≥3), presence
of any aromatic ring and presence of nitrogen. Sort within each group
by heavy atoms then CID. Greedily pair consecutive rows no more than
four heavy atoms apart, skipping the smaller row when the gap is too
large. These are coarse structural classes, with no therapeutic labels.
Use only matched rows for this contrast. For every pair i form the
difference of its two feature vectors. For i < j take the inner product
of those differences, i.e. the four-term contrast of the original Gram.
Normalize this vector across pair-pairs. The matched agreement is its
dot product with the corresponding vector from the other view. Swapping
members of pair i in one view flips every contrast involving i. The
original order within pairs comes from size, so use all signs when
building the randomization null. Never randomize individual edges.

Use 4,095 common independent sign draws from seed 891251 (primary)
or 891252 (challenge). Compare each observed agreement to the same
statistic under within-pair identity exchanges. Include ties at 1e−12
and the observation in the upper tail. Apply Holm across ten agreements
and the three predeclared atlas-minus-count comparisons, replacing all
text views involved in each link together. Hold the same swaps for
both sides of each difference. Only primary decisions use these tests.
The conditional null assumes exchangeability inside approximate matches.
Remaining variation in chemistry and size, especially consistently
ordered size differences, can give positive results under that model.
There is no treatment randomization or causal interpretation.

For the three text pairs also report mean correct versus partner-swapped
cosine directly in the common atlas and in the common count vocabulary.
Treat this as descriptive. Shared displacement and dictionary anisotropy
can inflate absolute cosine. A matched gap and agreement of neighborhoods
answer different questions. Neither certifies a molecule-specific effect
in a recipient LLM.
