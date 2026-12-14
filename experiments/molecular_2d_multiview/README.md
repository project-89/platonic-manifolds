# M2D-L3B · How much geometry do two descriptions of a molecule share?

**PRELIMINARY / EXPLORATORY** · 14 December 2026 · Program 4B

## Story Emerging from the Data

Two descriptions of the same molecule tended to point closer together
than descriptions of different, structurally matched molecules. But
the sources often disagreed about which *other* molecules were similar.
For the 32 new multi-ring structures, their neighborhood agreement was
0.085. On this particular set of texts and this encoder, even an ideal
single similarity profile could average at most 0.737 against both.

The molecular graph scored 0.127 against ChEBI and 0.201 against the
NCI Thesaurus. Both exceeded the 0.085 agreement between the descriptions.
That ordering changed on the larger panel with close historical neighbors.
Weighted token counts gave higher unadjusted neighborhood agreement on
all three links in all three panels. We have no evidence here for an
advantage unique to the corpus-derived atlas.

**Decision.** Keep both the strong joint geometry and additional
correspondence claims on hold. The primary screen produced 12 matched
pairs, below the predeclared minimum of 16. All panel results remain
descriptive. The incompatibility of the 0.90 target with these particular
text profiles is a finite-sample geometric statement. Its generality
across other words, molecules, encoders and domains remains open.

[Explore all pairs](../../results/molecular_2d_multiview/multiview.html) ·
[Protocol](PROTOCOL.md) · [Coverage design](COVERAGE.md) ·
[600 comparisons](../../results/molecular_2d_multiview/analysis/all_pairs.csv) ·
[Scores and controls](../../results/molecular_2d_multiview/analysis/summary.json) ·
[Independent review](REVIEW_POST.md) · [Replay](REPLAY.md) ·
[Formal results](lean/README.md)

## One cohort per comparison

**PRELIMINARY / EXPLORATORY** · We joined two separately credited
editorial sources using a single PubChem CID per NCIt record and
the full ChEBI and PubChem InChIKey. We reproduced the full key
from the structure. We removed explicit subjects and labels and
screened repeated passages, overlapping vocabulary and duplicates.
Aliases, shared references and chemical terms may remain. Independent
human authorship cannot be verified from these records.

[PubChem sources](../../results/molecular_2d_multiview/sources.json)
gave 3,449 candidate IDs. Of these, 2,024 had unique records in both
sources, 1,557 met size and property requirements and 1,471 also
passed masking, text and structure checks. Historical connectivity,
text and exact multi-ring scaffold exclusions left 437. Fingerprint
screening against historical data left 70. Deduplication and similarity
checks within the new set left 66. The primary and simple challenge sets
were sealed before preparing a disjoint coverage check.

| Descriptive panel | Molecules | Matched pairs | Structural scope |
| --- | ---: | ---: | --- |
| [Primary](../../results/molecular_2d_multiview/panel/selection.json) | 32 | 12 | Unique new multi-ring scaffolds and historical ECFP4 similarity below 0.40 |
| Simple challenge | 34 | 15 | Zero or one ring and the same fingerprint limit |
| [Coverage](../../results/molecular_2d_multiview/coverage/selection.json) | 244 | 113 | New connectivity, historical neighbors allowed, 135 multi-ring and 109 simpler structures |

In the coverage set, 239 of 244 had ECFP4 similarity ≥0.40 to some
previous matrix or L3A row, including four fingerprint ties at 1.0
despite distinct connectivity keys. All 310 have distinct connectivity
and pairwise ECFP4 below 0.40 among the new rows. The larger check
cannot supply evidence of distant transfer. Differences between panels
also reflect composition and sample size.

## Five views, ten links

**PRELIMINARY / EXPLORATORY** · Use a single common ordering of molecules
within each panel. Each entry is linear centered kernel alignment (CKA)
using U-centered off-diagonal similarities. It measures how similarly
two views arrange the same collection of molecules. There is no
between-view training, fitted rotation, LLM or molecular name input to
the 2D query. Higher agreement means more similar pairwise patterns.

| Pair of views | Primary | Simple | Coverage |
| --- | ---: | ---: | ---: |
| 2D structure × systematic name | 0.242 | 0.412 | 0.157 |
| 2D structure × ChEBI | 0.127 | 0.191 | 0.138 |
| 2D structure × NCIt | 0.201 | 0.138 | 0.136 |
| 2D structure × properties | 0.299 | 0.223 | 0.173 |
| Systematic name × ChEBI | 0.344 | 0.271 | 0.269 |
| Systematic name × NCIt | 0.109 | 0.180 | 0.194 |
| Systematic name × properties | 0.138 | 0.262 | 0.237 |
| ChEBI × NCIt | 0.085 | 0.173 | 0.218 |
| ChEBI × properties | 0.050 | 0.256 | 0.199 |
| NCIt × properties | 0.112 | 0.187 | 0.269 |

Use [the previous 100,000-structure graph](../molecular_2d_matrix/README.md)
at 512D with eight live CLR edge updates for each new query. The relative
edge motion was 0.313. Frozen-edge CKA on the primary set was 0.126
for ChEBI and 0.207 for NCIt. The anchor fit had reached its 12-step
budget without convergence. We see no consistent benefit of live updates
on these two links. ECFP4 Tanimoto alone gave name agreement of 0.375,
0.502 and 0.296 across the panels, above the live graph in each.

The property view includes molecular weight, XLogP, polar surface area,
hydrogen-bond donor and acceptor counts, rotatable bonds and heavy atoms.
All seven are computed. E7c incorporates related descriptors, so the
structure–property comparison is partly coupled by design. ECFP4 alone
scored 0.302, 0.246 and 0.306 with properties. None of these values
measure prediction of independently observed physical properties.

## Identity and lexical controls

**PRELIMINARY / EXPLORATORY** · For each structural match, compare
the two sources for the same molecule with the partner's text in the
shared 1,024D ZeroNN atlas built from 9.2B tokens. Each molecule in a
match contributes once. Match on ring category, aromaticity and nitrogen
presence with a maximum difference of four heavy atoms. These coarse
controls can leave chemical and size differences.

| ChEBI × NCIt cosine | Same | Matched alternative | Difference | Weighted-count difference |
| --- | ---: | ---: | ---: | ---: |
| Primary | 0.519 | 0.477 | +0.042 | +0.100 |
| Simple | 0.597 | 0.533 | +0.063 | +0.121 |
| Coverage | 0.536 | 0.481 | +0.054 | +0.114 |

The representation-specific cosine gaps use different coordinate
systems. They do not compare accuracy against one common target.
The count control also showed higher primary CKA for structure ×
ChEBI (0.217), structure × NCIt (0.291) and ChEBI × NCIt (0.213).
Eight Gaussian dictionaries and eight frequency-reassigned atlases
retain token reuse. All individual controls are in the CSV.

The matched geometry takes a difference vector inside each structural
pair, then compares how those differences relate across pairs. On the
primary panel, matched agreement was −0.008 for structure × ChEBI and
−0.009 for structure × NCIt. On coverage it was 0.045 and 0.124,
while counts reached 0.116 and 0.218. The raw randomization results
are preserved for audit. The sample minimum precludes a positive
primary decision regardless of those numbers.

## What the ceiling means

**PROVEN (Lean 4)** · For unit profiles on the same molecule pairs, if
the two text profiles have dot product c, any single unit profile has
mean agreement at most √((1+c)/2). To achieve at least 0.90 on both
requires c ≥ 0.62. This result is about normalized similarity profiles,
independent of their original feature widths. The two text vectors for
one molecule and the two full-panel similarity profiles are different
objects. [Five theorems and assumptions](lean/README.md).

**PRELIMINARY / EXPLORATORY** · The text inputs imply ceilings of
0.737, 0.766 and 0.780. The actual 2D averages were 0.164, 0.165 and
0.137. A ceiling below 0.90 prevents that joint target with the two
fixed language geometries. Much of the gap to the ceiling still remains.
No claim about optimal molecular encodings follows.

**HYPOTHESIS** · An experiment that holds the subject of the description
fixed could distinguish variation in wording from variation in content.
Compare both sources on structural descriptions alone, then separately
on functional descriptions. Require enough fresh pairs, masked aliases
and a gain over count and fingerprint controls before making a claim
about the atlas. [Roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)

## Data credit

ChEBI data is from [EMBL-EBI ChEBI](https://www.ebi.ac.uk/chebi/),
release 258, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the National Cancer Institute for the [NCI Thesaurus](https://evsexplore.semantics.cancer.gov/evsexplore/).
[PubChem](https://pubchem.ncbi.nlm.nih.gov/) provided annotation links,
systematic names, structure identifiers and computed properties.
The scripts mask names and strip markup for analysis. The full source
exports are retained locally with [digests](../../results/molecular_2d_multiview/chebi.json).
