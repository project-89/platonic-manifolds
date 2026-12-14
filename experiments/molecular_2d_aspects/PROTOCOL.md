# M2D-L3C · Does describing the same aspect improve agreement?

**PRELIMINARY / EXPLORATORY** · Program 4B. Decisions after text
selection and matching, before any aspect scores. No LLM, 3D inputs,
language-conditioned molecular queries or changes to the molecular graph.

## Three questions · HYPOTHESIS

1. On the **same 45 compounds**, is agreement across sources higher
   for structural descriptions paired with structure and function paired
   with function than for the two crossed comparisons? Record both
   individual differences against the full masked definitions too.
2. Does the live, unprojected molecular geometry agree more closely
   with one aspect? Keep the two authorship directions visible.
3. Does the *choice of language used to select molecular directions*
   matter? Holding each test text target fixed, compare axes picked
   using its own aspect to axes picked using the other aspect. Require
   a positive difference for **both** targets, in both source directions,
   with the same sign on the corresponding single-topic set. A general
   improvement on both targets from just one set of axes fails this check.

All comparisons are descriptive. The primary cohort has 15 disjoint
pairs, below the inherited 16-pair minimum. No discovery or equivalence
claims, significance testing, tuning to the extra samples or replacing
the primary cohort. Do not credit the atlas or CLR without replicated
improvement over counts, direct fingerprints and fixed couplings. Close
analogs, shared terms and editorial templates preclude a semantic claim.

## Samples

Use the pinned [ChEBI 258 and NCIt inputs and masking](../molecular_2d_multiview/PROTOCOL.md).
Require a verified full InChIKey, unique source records, full properties,
a connected molecule and 6–50 heavy atoms. [Extract](passages.py) a
chemical opening and up to two later functional sentences per source.
Two AI readers split the candidate list, one reader per item. They saw
the four fields without group, ID or score. They removed obvious
off-topic material by literal trims and rejected empty or generic-only
entries. Store the input digest, offsets into the rule-processed
strings and exclusion reasons in [curation.json](curation.json).
One of 222 reviewed candidates did not pass full eligibility.
Functional language includes biological effects, roles and use.
Structure includes broad chemical classes. Residual cross-talk, synonyms,
source errors and common references remain possible.

Prioritize the held-out partition. Exclude from it connectivity keys
of M2D-06A, L3A, L3B and both ChEMBL sets. Relegate earlier full-text
matches to fitting. Drop graph anchors entirely. Keep one connectivity,
one nonempty multi-ring Murcko scaffold and unique masked full definitions
in CID order. Remove exact normalized passage repeats across fit and test.
This yielded 138 fit and 45 test molecules. A short NCIt class recurs
in the test set. Historical scaffold and ECFP4 proximity outside this
split are allowed. Report these as diagnostics. No novelty claim.

After seeing the pair count, before scoring, freeze the [supplement](additional.json)
from records initially yielding only one usable topic pair, excluding
prior identities and overlaps with the common cohort. Same review rule.
Apply the same structural exclusions and remove exact common-cohort
passage repeats after trimming. Keep structure (87) and function (35)
separate. Their samples differ, so never compare their levels as an
aspect effect. Match within each set by rings capped at three, aromatic
presence and nitrogen presence, then pair adjacent heavy counts up to
four apart as in L3B. This yields 36 and 13 extra pairs respectively.

## Measurement

Use the [L3B representation recipe](../molecular_2d_multiview/PROTOCOL.md)
including the 100,000 × 512 molecular bath at the 12-step cap, E7c top
25 and eight live query CLR steps. Use fixed query couplings as control.
Use 9.2B-token × 1,024D ZeroNN, SIF weights, explicit weighted token
counts, eight Gaussian and eight frequency-reassigned dictionaries.

Measure text agreement first. Compute cosine between normalized
U-centered strict upper Gram triangles (CKA) and separately between
within-pair difference profiles as in L3B. Same minus crossed equals
(CS·NS + CF·NF − CS·NF − CF·NS)/2, where C and N denote ChEBI and NCIt.
For agreement c the upper bound on mean agreement with any shared unit
profile is sqrt((1+c)/2). Compare each text to the full molecular views
and ECFP4 Tanimoto. Report leave-one-molecule-out ranges on common-set
text agreement as influence checks, with no confidence interpretation.

Fit leading left singular vectors of centered XᵀY on **fit rows only**,
separately for each source and aspect. X has unit molecular rows. Y has
unit text rows. Save the live atlas directions. Primary k = 4, with
1, 2, 8, 16 and 32 descriptive. Compare training subspaces by the mean
squared overlap [certified in Lean](lean/README.md). Evaluate the linear
Gram of the projected test molecules against the other source's **full**
aspect vector Gram, without row renormalization. Average the two source
directions equally and keep individual values. No rotation or map is
fitted on the test data. No claim that an original coordinate has an
intrinsic label.

Refit with fixed queries and with unit binary ECFP4 (Tanimoto separately
for unprojected profiles). Refit with weighted counts and all 16 random
dictionaries on live molecules, keeping the atlas test targets identical.
Compare primary transfer and overlap to 199 training identity shuffles
(seed 891260), using one permutation shared across all four views per
draw. The shuffle preserves text-to-text correlations and molecular
anisotropy. Report medians and 5th–95th percentiles as references only.
For each of the first four live directions orient the largest absolute
fit Pearson correlation with 15 E7c descriptors positive. Report its
held-out correlation and rank-one agreement to both opposite-source
aspects. These input associations cannot validate an independent trait.
