# Can a molecular structure find its description when the writer changes?

## Story Emerging from the Data

We gave the system examples of molecules paired with descriptions
from one source. Then we gave it a new molecular structure with no
words and asked it to find the right description from another source.
It could narrow the search. Mixing up the examples made that much
harder. The effect held when we reversed the sources.

Keeping more detail in the language map helped on the familiar
English test. The extra detail gave no clear benefit when the
source changed. Maps built from broader science and simple weighted
word counts performed about as well. A large group of related fatty
acids made the shapes look especially similar in one test.

The hardest question was whether the system could tell a molecule
from its closest relative. Here the advantage largely disappeared.
A useful next test would ask for the particular fact that distinguishes
those relatives and give each answer the same chemical vocabulary.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L6.** [Scoring protocol](PROTOCOL.md)
· [Blind selection and review](REVIEW.md) · [Replay](REPLAY.md)
· [Interactive comparison](../../results/molecular_2d_crosswidth/comparison.html)
· [Paper note](../../papers/drafts/molecular_geometry/AUTHOR_TRANSFER.md)

### Three separate predictions

Each cell is a Top-10 hit percentage. For each editorial pair the
same molecules enter twice, with the reference source reversed.
Average both directions and both article draws within each molecule.
The two English panels are disjoint. Candidate sets differ in size
and in chemistry. Compare across methods within a row.

| Panel | Choices | Chance | Chemistry 4,096D | Shuffled fit | Broad science | Shuffled words | Weighted counts | Fixed edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier English | 256 | 3.91 | 18.36 | 4.59 | 18.21 | 17.87 | 18.36 | 18.07 |
| ChEBI ↔ NCIt | 88 | 11.36 | 31.25 | 9.66 | 32.95 | 32.67 | 32.39 | 31.53 |
| ChEBI ↔ Wikipedia | 137 | 7.30 | 14.96 | 8.03 | 16.06 | 13.87 | 14.23 | 14.23 |

* **Transfer passed.** Against the locked shuffled fit, both directions
  improved in both draws for each new source pair. Gains in percentage
  points were +21.59 [13.35, 29.83] and +6.93 [1.82, 12.23].
  These are paired percentile 95% intervals over 9,999 resamples of
  molecules conditional on the maps, references and candidate lists.
  The source panels share a dictionary source and some references.
* **General width gain failed.** English alone passed the rule for a
  gain from 2,048 to 4,096 dimensions. Editorial intervals include zero.
  A peak or saturation threshold remains unidentified.
* **Chemistry specificity failed.** None of the editorial differences
  against broad science, scrambled chemistry or weighted counts cleared
  its rule. NCIt gave −1.70, −1.42 and −1.14 points, respectively.
  Wikipedia gave −1.09, +1.09 and +0.73. A positive advantage for
  adaptive query edges is also unresolved.

| Intact chemistry | 512D | 1,024D | 2,048D | 3,072D | 4,096D | Last doubling, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 14.65 | 14.26 | 16.70 | 17.68 | 18.36 | +1.66 [0.29, 3.13] |
| NCIt | 24.15 | 25.85 | 30.40 | 32.10 | 31.25 | +0.85 [−2.84, 4.55] |
| Wikipedia | 13.14 | 13.50 | 14.05 | 15.15 | 14.96 | +0.91 [−1.09, 2.92] |

Each language width takes equal prefixes of the two directional halves
of one fit per sample. The molecular graph stays at 100k structures and
512 dimensions. The orthogonal map uses 128 axes with 4,096 English
references and 32 axes with 138 NCIt or 94 Wikipedia references.
This experiment varies the text representation. Neither molecular
width nor the number of fitted axes varies within a panel. See the
[paper methods](../../papers/drafts/molecular_geometry/AUTHOR_TRANSFER.md)
for the finite solver, descriptors, article filters and limitations.

### How much does the source matter?

| Fit language → candidate language | Chemistry Top-10 | Shuffled fit | Weighted counts |
| --- | ---: | ---: | ---: |
| ChEBI → NCIt | 41.48% | 7.39% | 34.09% |
| NCIt → ChEBI | 21.02% | 11.93% | 30.68% |
| ChEBI → Wikipedia | 17.88% | 8.03% | 19.71% |
| Wikipedia → ChEBI | 12.04% | 8.03% | 8.76% |

Every query is a structure. The arrows change which text supplies
the calibration and which text supplies the candidates. The method
often succeeds on the shortlist without placing the right answer
first. Top-1 reached 4.49% on English, 3.98% on NCIt and 2.01%
on Wikipedia. Broader science reached 3.52%, 5.97% and 3.10%.
With the reference and candidate source held the same, chemistry
Top-10 reached 36.36% / 33.52% on the NCIt set and 13.87% / 12.77%
on Wikipedia, ChEBI first in each pair.

On the half with lower word-set overlap, chemistry versus shuffled
fit reached 27.27% versus 9.09% on NCIt and 10.66% versus 5.51% on
Wikipedia. Counts reached 32.95% and 15.44%. Restricting queries
to fingerprint similarity below 0.40 to every calibration molecule
gave 29.73% versus 11.49% and 13.83% versus 7.95%. These are
descriptive subsets using the original pools, with no new gates.

### How much is shared before any rotation?

Compare the centered tables of pairwise cosine similarities directly
using U-centered kernel alignment (CKA). A score of one would mean
matching centered patterns up to scale. A large value can be driven
by groups of similar compounds. It does not imply a close rotation.

| Panel | Chemistry CKA | Counts CKA | Chemistry text vs counts CKA | Projected fitted cosine | Projected best with answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | .100 | .114 | .753 | .210 | .453 |
| NCIt | .628 | .627 | .838 | .127 | .530 |
| Wikipedia | .315 | .352 | .743 | .044 | .472 |

CKA uses the original geometry, averaged over the two candidate
sources or English strata and the article draws. The last columns
use unit directions after projection. The test-only optimum uses
one rotation per editorial direction or one across both English
sets per draw. It bounds the corresponding mean projected cosine.
It imposes no bound on shortlist hits. In the Wikipedia → ChEBI
direction the fitted mean projected cosine is −.046 even though
12.04% made the shortlist. Rank depends on rival scores too.
[Proof scope and SVD derivation](../molecular_2d_literature/ORACLE.md).
The grid's residual is the unnormalized centered inner product
after projecting both similarity vectors away from counts.

### A different question after seeing the results

**Post hoc, descriptive only.** We kept the 4,096D scores and asked
whether the true text beats the text belonging to the closest other
test structure by ECFP4 Tanimoto similarity. Give each molecule equal
weight, splitting equally among tied closest rivals. Score ties give
half credit. Several queries can share a rival.

| Panel | Mean fraction of all rivals beaten | Closest rival | Closest rival, shuffled fit | Closest rival, counts |
| --- | ---: | ---: | ---: | ---: |
| NCIt | 67.39% | 53.81% | 53.89% | 56.65% |
| Wikipedia | 57.53% | 45.41% | 51.40% | 48.91% |

At a 0.40 within-panel similarity threshold, the 40 NCIt molecules
and 30 Wikipedia molecules with a close neighbor showed chemistry
CKA .755 and .758. Against their closest rival, the same subsets
won only 51.19% and 51.67%. Among the 48 and 107 isolated structures,
CKA fell to .275 and .199. Removing just the largest connected NCIt
group (16 fatty-acid-related compounds) reduced CKA from .628 to
.370, yet Top-10 stayed at 28.82% versus 11.81% with mixed-up
references on the remaining queries. For CKA we recompute the
centered geometry within the subset. Retrieval always keeps all
candidates. Changing the population also changes CKA. This
diagnostic cannot identify a cause or establish chance equivalence.

### Checks and evidence

The [additional shuffle test](RECHECK.md) was specified before
retrieval. In both panels all four correctly paired methods exceeded
every one of 999 random pairings, including counts. One-sided
Monte Carlo p = .001 and Holm p = .008 across eight checks.
The chemistry null means were 11.31% and 7.25%. These tests assume
exchangeability under complete pairing loss. They cannot isolate
the effect of vocabulary or support a chemistry-specific claim.
The original gate uses the single locked shuffle and no adjusted p.

We rebuilt the candidate tables, source screen and selection from
cached inputs. Scoring, analysis, repeated permutations and the later
nearest-rival check each reproduced byte-for-byte from locked snapshots.
A separate reviewer recomputed the 18 primary differences and intervals
from ranks. The full corpus filter and six spectral fits ran once. A
second fit of those maps was outside this replay. The quick replay
verified all tracked checksums, 55 tests, the tables and both figures.

| Stage | Local commit |
| --- | --- |
| NCIt pool, expanded article screen, reviewed cohort | `c0fe0b9`, `7c42c12`, `8766b06` |
| Protocol and language build, scoring, supplementary permutation | `61f5ec5`, `9aaa633`, `56fdcc6` |
| Closest rival, archived data | `b986875`, `98d1590` |

[Decision](../../results/molecular_2d_crosswidth/analysis/decision.json) ·
[All 930 rows](../../results/molecular_2d_crosswidth/analysis/grid.csv) ·
[Geometry](../../results/molecular_2d_crosswidth/descriptive.json) ·
[Permutations](../../results/molecular_2d_crosswidth/permutations.json) ·
[Rivals](../../results/molecular_2d_crosswidth/neighbors.json) ·
[Checksums](../../results/molecular_2d_crosswidth/receipts.sha256)

Raw rank manifest SHA-256
`9545c284f132c953edc17a189e1e410e175ab13248d46b4c6ca2ed625512cb6d`.
Archive checksum list SHA-256
`dc208a30f16f70726deb29af36ded6121282eb34b752b04da4ce6380098031e9`.
