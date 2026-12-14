# M2D-06A · Do bigger molecular manifolds align better with language?

**PRELIMINARY / EXPLORATORY** · 14 December 2026 · Program 4B

## Story Emerging from the Data

**Scaling the number of matched examples helped systematic names much
more than adding structures by themselves.** A 2D graph found 472 of
512 new molecules' systematic names in the first ten candidates at the
strongest observed setting. A direct vote from chemical neighbors found
468. A random dictionary that reused the same word pieces found 480
in its own target space. Chemical structure carries a great deal of
information about a systematic name. These scores leave the contribution
of corpus context unresolved.

**The sharpest apparent width limit moved when the solver ran longer.**
On 100,000 molecules at 2,048D, a single unusually weakly penalized
direction carried 23% of the average squared norm of live queries.
Twelve more settling steps removed that concentration and raised
systematic-name Top-10 from 46.88% to 85.74%. A 512D molecular manifold
was a good operating point in this run. No universal ceiling follows.

**The two geometries shared some neighborhood structure and differed
in many angles.** Even at the highest retrieval setting, one pair's
cosine changed by 1.149. No shared orthogonal rotation of the original
unit vectors can make those similarities equal. A useful fitted
subspace remains possible.

[Interactive grid](../../results/molecular_2d_matrix/matrix.html) ·
[All 2,604 scored conditions](../../results/molecular_2d_matrix/grid.csv) ·
[Input and solver protocol](PROTOCOL.md) · [Scoring lock](SCORING.md) ·
[Replay guide](REPLAY.md) · [Lean proofs](lean/README.md)

## How the comparisons work

**PRELIMINARY / EXPLORATORY** · Every molecular graph uses only 2D
connectivity, fingerprints and descriptors. Cross five nested graph sizes
and five molecular widths using the E7c kernel, exact top-25 neighbors,
p=½ Coherence Capital and eight live query-only CLR updates. Controls
freeze the query edges. The 1,024D language target uses the [partial
9.2B-token atlas](../../atlases/partial_9b2_window5/README.md).
The three tasks use separate training-only PCA and orthogonal maps,
with full-space cosine ranking. Each held-out query supplies only
structure. Paired identities calibrate the map and the matching text is
among the candidates. No LLM inference, activations, generation or
steering entered this experiment.

| Task | Paired references available | Held-out candidates | Uniform Top-10 | Highest observed live Top-10 |
| --- | ---: | ---: | ---: | ---: |
| PubChem systematic names | Up to 100,000 | 512 | 1.95% | 92.19% |
| PubChem English descriptions | 4,096 | 256 | 3.91% | 21.88% |
| ChEMBL drug names | 768 | 203 | 4.93% | 21.67% |

These are maxima over many development settings with different candidate
sets. The live description scores tied at 5,000, 10,000 and 50,000
structures with molecular width 2,048 and map width 512. At 5,000 the
frozen control reached 22.66%. Drug names peaked at 50,000 structures, molecular width
1,024 and map width 256. The corresponding direct votes scored 19.92%
and 22.17%. The drug task reuses an earlier fold. The other panels
contain distinct new molecules. Queries face separate exclusions on
connectivity, multi-ring scaffolds and fingerprint similarity. See the
[exact selection rules and source links](PROTOCOL.md). Chemical
terminology, repeated templates, generic motifs and alias information
can survive these screens. The external drug and description references
are inserted into the systematic-name graph. They do not shape its fit.

## Hold the correspondence budget fixed

**PRELIMINARY / EXPLORATORY** · Main size comparison, Top-10 percent.
All rows use 256D molecular states, 768 paired examples and a 128D map.
The last column changes only the systematic-name pairing budget to N.

| Graph size | Systematic | Descriptions | Drug names | Systematic with N pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 57.23 | 13.67 | 16.75 | 61.52 |
| 5,000 | 52.54 | 13.67 | 15.76 | 67.77 |
| 10,000 | 51.37 | 10.94 | 13.79 | 69.73 |
| 50,000 | 54.69 | 10.16 | 18.23 | 75.00 |
| 100,000 | 50.39 | 10.16 | 17.73 | 70.12 |

For systematic names the main size contrast was −6.84 percentage points,
with a post hoc conditional resampling range of [−11.91, −1.76].
Adding pairs on the same 100,000 graph gave +19.73 points
[+15.43, +24.22]. More pairs also change the fitted principal directions.
In the primary width comparison at 100,000 structures, 768 pairs and a
128D map, widening the molecule from 128D to 2,048D cost 49.80 points.
The last width was sensitive to optimization. The [full contrasts](../../results/molecular_2d_matrix/analysis/contrasts.json)
condition on the fitted maps, graph draw, vocabulary and candidates.

## Where width helped

**PRELIMINARY / EXPLORATORY** · At 100,000 structures and 100,000
systematic-name pairs. All values in percent. The last three columns use
the listed map. The first score column holds map width at 128 throughout.

| Molecular width | Top-10 at 128D | Widest eligible map | Live Top-10 | Fixed Top-10 | Live Top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 78.91 | 128 | 78.91 | 79.10 | 36.91 |
| 256 | 70.12 | 256 | 87.50 | 87.89 | 50.78 |
| 512 | 65.04 | 512 | 92.19 | 92.19 | 61.33 |
| 1,024 | 57.03 | 512 | 87.11 | 87.11 | 49.02 |
| 2,048 | 29.10 | 512 | 46.88 | 30.86 | 19.53 |

The full 100,000-name training set used only 836 distinct vocabulary
items and had centered numerical rank 804. Hence 512 was the widest
eligible tested map for it. The 4,096 descriptions supported a 1,024D
map. The 768 drug names had rank 691. Even when rank permits a fit,
small singular values can affect its stability.

At 512D with the 512D map, Top-10 was 85.74% with 4,096 name pairs,
90.23% with 16,384 and 92.19% with 100,000. The corresponding full-budget
shuffled-pair and independent Gaussian source controls were 2.34% and
1.17%. The [post hoc vote](REFERENCE.md) was 91.41%. Random word pieces
scored 93.75% on their own dictionary and 91.60% after a second rotation
back to the real atlas. The latter uses the same final candidate vectors.
The strongest observed live result tied the frozen query on Top-10.

In a post hoc comparison of individual queries, the live map and vote
both placed 452 names in the first ten. The live map found another 20
and missed 16 found by the vote. At rank one the vote led 340 to 314
(66.41% vs 61.33%). The bridge recovered 469 of the live map's 472
Top-10 hits and no additional ones. The frozen and live Top-10 hits
were identical. There is no clear advantage here for corpus-specific
geometry or adaptive query edges. [Per-query ranks](../../results/molecular_2d_matrix/main/n100000d512.npz) ·
[Vote ranks](../../results/molecular_2d_matrix/reference/raw.npz)

## The 2,048D failure and recovery

**PRELIMINARY / EXPLORATORY · Post hoc** · [Diagnostic plan](DIAGNOSTIC.md).
Hold 100,000 structures, all systematic-name pairs, 512 held-out queries
and a 512D map fixed. Remove one eigendirection only during insertion,
for both references and queries, and refit. The last column measures the
mean squared component on the cheapest retained direction for live queries.

| Condition | Live Top-10 | Frozen Top-10 | Lowest-axis share |
| --- | ---: | ---: | ---: |
| 12 steps, all axes | 46.88% | 30.86% | 23.16% |
| 12 steps, omit median penalty | 46.68% | 30.86% | 23.19% |
| 12 steps, omit minimum penalty | 87.89% | 87.30% | 0.20% |
| 24 steps, all axes | 85.74% | 85.55% | 0.04% |

At step 12 the two smallest insertion penalties were 0.091 and 0.272.
For a unit query the direction with small penalty provides an inexpensive
way to fill the required norm. After an exact replay of the original
trajectory through step 12, the unrestricted step-24 fit gave 0.386
and 0.386 to three decimals. The 16.02-point live advantage at step 12
fell to 0.20 points. Treat the earlier advantage as specific to this
numerical state. The relative force still measured 0.120 at step 24.
[Axis controls](../../results/molecular_2d_matrix/remove/) ·
[Longer trajectory](../../results/molecular_2d_matrix/check24/extended.json) ·
[Longer readout](../../results/molecular_2d_matrix/more/full.json)

## How close is a single rotation?

**PRELIMINARY / EXPLORATORY** · Compare the original held-out unit
directions with no fitted map. After removing weighted token and
character-trigram overlap from the U-centered Grams, mean residual
CKA across the 25 settings was 0.0131 for systematic names and 0.0111
for English descriptions. These exceeded the random-token controls
in every setting (means 0.00075 and −0.0034). Drug names averaged
−0.0072 versus −0.0066, with just 9 of 25 positive residuals. The
same queries recur, so these signs do not represent independent
replications. This control leaves other lexical and class effects.

**PROVEN (Lean 4)** · A common linear isometry preserves inner products.
For unit inputs, half the largest matched cosine discrepancy lower-bounds
its worst Euclidean row error. [Five theorems](lean/README.md) cover the
bound, an obstruction, a perfect-retrieval counterexample and the local
quadratic minimization under exact premises. **PRELIMINARY / EXPLORATORY**
· Applying the bound at the strongest systematic-name setting gives
a worst-row error of at least 0.574 on unit vectors. The raw geometry
therefore rules out an exact angle-preserving map of those paired rows.
Centering, low-dimensional projections, and nonlinear transformations
are separate hypotheses.

## Verification and limits

**PRELIMINARY / EXPLORATORY** · A single nested graph draw and one
control seed per arm. Zero of 25 primary fits met the 1e−5 force
tolerance in 12 steps. The four 64-step checks also missed tolerance.
At the fixed pairing and map budget their Top-10 differences from
12 steps were at most 1.56 points. They did not cover the largest
graph. Independent scoring processes on the same frozen baths returned
identical raw outcomes. Analysis of the first 25 cells, four numerical
checks and 15 direct votes covers 3,017 conditions and 1,102,510
dependent query decisions. The later direction and step-24 probes are
separate. No claim of performance on fresh clinical or biochemical data.

[Structural review](REVIEW_R1.md) · [Scoring review](SCORING_R1.md) ·
[Independent aggregation](REVIEW_POST.md) · [Diagnostic review](REVIEW_DIAGNOSTIC.md) ·
[Verification checksums](../../results/molecular_2d_matrix/receipts.sha256) ·
[Main scores](../../results/molecular_2d_matrix/analysis/summary.json) ·
[Program roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)

**HYPOTHESIS** · Repeat the 512D and 2,048D settings with independent
structure draws, matched stopping tolerances and fresh description
panels. Freeze a rule for detecting weak directions on training data
before testing. Require an advantage over the direct vote and common
target random-token control before crediting a language-specific gain.
