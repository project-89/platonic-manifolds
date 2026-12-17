# Can a molecular graph say where an atom sits?

## Story Emerging from the Data

We moved a chlorine atom from beside another attachment on a ring
to the opposite side. Both molecules weigh the same. Their positions
in the molecular map still tell them apart. We asked whether the map
could also pick which sentence describes each structure.

It could, when examples explicitly taught the words for those sites.
Exchanging those words in the examples reversed almost every assignment.
With numbers in the answers instead, the same examples gave little
help. The molecule supplies the difference. The examples tell the
reader what to call it.

There is a catch. The reader often preferred the same description
for both partners. It could still assign the pair correctly by favoring
that description more strongly for the right molecule. The next test
should give the reader a single structure and independently written
descriptions that avoid the taught words.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L8** · [Locked protocol](PROTOCOL.md)
· [Paper, §§6–7](../../papers/drafts/molecular_geometry/structure_to_words/main.pdf)
· [Interactive results](../../results/molecular_2d_positions/comparison.html)
· [Review](REVIEW.md) · [Replay](REPLAY.md).

### The structural prerequisite passed

We screened eight million PubChem rows and verified relocation of
a single halogen in 960 pairs, one per new multiring scaffold. The
graph check reconstructs the second molecule from the first, allowing
symmetry-equivalent choices and preserving recorded stereochemistry.
Formula and atom inventory agree. The largest absolute discrepancy
in calculated exact mass was 1.71 × 10⁻¹³ Da. Across the 3 comparisons,
192 labeled pairs estimated directions in molecular coordinates.
The 768 test pairs were held out from that step and from text fitting.
Direct and language outcomes use **the same** test pairs.

The direct control recovered 751/768 (97.79%, conditional 95% interval
96.74–98.70%). The fixed-edge control also recovered 751. At this
sample size the planned one-sided binomial cutoff was 408, giving
86.0% idealized power at 55% under independent sampling without ties.
That calculation covers a single rate, not the full decision rule.

| Test sites | F / Cl / Br pairs | Direct correct | Primary assignment | Lower site alone | Higher site alone |
|---|---:|---:|---:|---:|---:|
| 2 / 3 | 105 / 115 / 36 | 254/256 | 97.27% | 86.91% | 72.66% |
| 2 / 4 | 126 / 106 / 24 | 250/256 | 94.73% | 69.53% | 76.37% |
| 3 / 4 | 96 / 113 / 47 | 247/256 | 93.75% | 61.13% | 71.48% |

### Transfer and independent choice passed for the primary vocabulary

All 4,095 reference structures are identical across calibrations,
with 455 per halogen × site cell. Each is inserted like a query.
The generated sentences say, for example, “The chlorine atom is
ortho to the other substituent on a benzene ring.” They also give
composition and ring and bond counts. The systematic names have
a site digit. The test molecule supplies no name or description.
Each question gives two possible positions and the role of each
clause. All alternative sentences have full token support and
match in token counts within question. Pooling the entire sentences
tied in both clause orders. Supplying the roles reduces the task
to comparing two affirmative alternatives.

| Reference text → answer | Paired assignment [95%] | Individual choice | Both correct independently |
|---|---:|---:|---:|
| **Generated → words (primary)** | **95.25% [93.75, 96.68]** | **73.01%** | **46.16%** |
| Generated → digits | 47.01% [43.62, 50.39] | 48.63% | 4.04% |
| Systematic → words | 63.09% [60.35, 65.89] | 53.22% | 9.70% |
| Systematic → digits | 67.71% [64.91, 70.44] | 55.01% | 12.50% |

The primary fit assigned 732 and 731 of the same 768 pairs correctly
in the two article draws. Individual choices scored 2,243/3,072
[71.32, 74.77]%. Both directions passed, including all 6 point
checks. The 709 pairs with two independent wins are counted over
1,536 pair-by-draw rows. Of the 1,463 correct forced assignments,
754 had only one correct individual answer (post hoc recount).
Chance is 50% for assignment or a single answer. The rate for two
wins depends on the dependence between choices.

A fixed within-element shuffle gave 32.88%. The broader null is
important. Across 999 additional within-element refits the mean was
49.80%, central 95% range 20.77–76.18%, maximum 90.10%. None reached
the observed primary (one-sided Monte Carlo p = .001). Each refit
affects all queries. The intervals above use 9,999 resamples of
whole pairs within comparison, averaging draws within pair. They
condition on the fits and alternatives. The shuffles test complete
loss of correspondence within halogen.

### What determined the answer?

| Control or reference edit | Primary assignment | Change from primary, points |
|---|---:|---:|
| Weighted token counts | 94.79% | −0.46 |
| Broader science | 95.05% | −0.20 |
| Chemistry with scrambled word order | 95.05% | −0.20 |
| Fixed molecular edges | 95.18% | −0.07 |
| Mask reference site words | 57.23% | −38.02 |
| Exchange reference site words | 5.08% | −90.17 |

The chemistry-specific criterion **failed**. The small chemistry
advantage over counts had a paired interval of +0.07 to +0.98 points.
Intervals against both text corpora touched zero. The difference
from fixed edges spanned −0.39 to +0.52 points. These data do not
establish a special benefit of the chemistry corpus or adaptation.

Masking was unstable across draws (65.76% and 48.70%). Targeted
swaps gave 5.08% in each. The protocol prespecified one refit per
comparison. In a [post hoc tally](../../results/molecular_2d_positions/transitions.json)
the swapped answers reversed 1,531/1,536 decisions, including 765/768
pairs in both draws. Counts also fell to 5.08% with the exchange.
Changing the digits in systematic references barely moved word
assignment (63.09% to 63.67%). No vocabulary-independent
interpretation follows from the strong primary result.

### Scope and provenance

The 100,000-anchor, 512-dimensional solver stopped after 12 steps
before convergence. The physical coordinates use ECFP4/6, MACCS and
empirical descriptors including QED. Query edges undergo 8 adaptive
updates on 25 neighbors. A scaffold split still permits similar
substructures. The median nearest reference ECFP4 similarity among
test molecules was 0.397, with 2 of 1,536 above 0.80. The language
side uses the two L6 article draws of 100M tokens per corpus at
4,096 dimensions. The supervised orthogonal fit allows reflections
on 32 reference-fitted axes. No LLM enters the scoring path. This
tests a particular readout, with no new model steering result or
test of full-space isometry.

**PROVEN (Lean 4)** · The [four score results](lean/README.md)
cover equal inputs, shared preferences and the implication from
two strict wins to a correct assignment. They do not certify the
graphs or empirical rates.

**PRELIMINARY / EXPLORATORY** · Scan commit `c68360e`, structural
and language lock `8e0f375`. [Panel](../../results/molecular_2d_positions/panel/setup.json)
· [Structural decision](../../results/molecular_2d_positions/direct/decision.json)
· [Language decision](../../results/molecular_2d_positions/analysis/decision.json)
· [All role scores by condition](../../results/molecular_2d_positions/analysis/grid.csv)
· [File hashes](../../results/molecular_2d_positions/receipts.sha256).

| SHA-256 receipt | Digest |
|---|---|
| Protocol | `118398e9151c40614d03b4d2d23f4b955dcf16b334fd4b8693a6d26a54fbccb1` |
| Language lock | `8d430149af8afcb407eea0025d8e5f9fcb6d05d56451a92ff111ef075ffcbf40` |
| Decision | `2d727b0edc44db2495f76a8525030b85b4956079c896fb3f3b6601e2ccc8fa72` |
| File hashes | `4071012d78c8ecf771339394356d2bcdb0fc3269911f070a6ad2431680488274` |
