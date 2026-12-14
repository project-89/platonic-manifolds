# M2D-L2 · 2D molecular geometry and ZeroNN language, without an LLM

**PRELIMINARY / EXPLORATORY** · Program 4B · 14 December 2026

## Story Emerging from the Data

A held-out molecule supplied only through its 2D structure can pick its
name out of a list substantially better than chance. The correspondence
weakens when training names are exchanged inside a drug class and nearly
disappears when all training names are shuffled. The chemical input and
the pairing both matter.

What about language context? Random vectors assigned consistently to word
pieces did just as well on name retrieval. We therefore compared entire
neighborhoods **before fitting any rotation**. After accounting for class
and one precise measure of shared spelling, the 9.2B-token atlas still
showed a small association with the molecular neighborhoods in all five
folds. Random token vectors averaged near zero on that diagnostic. This
post hoc difference is a promising question for new data. Drug naming
conventions remain a plausible source.

[Interactive results](../../results/molecular_2d_zeronn/direct.html) ·
[Protocol](PROTOCOL.md) · [Control definitions](NOTES.md) ·
[Atlas provenance](ATLAS.md) · [Replay](REPLAY.md) · [Lean](lean/README.md)

## What the two tests ask

**PRELIMINARY / EXPLORATORY** · The cohort has 1,011 previously studied
ChEMBL molecules in 469 structural groups and 27 pharmacological classes.
Five folds keep shared connectivity, multi-ring scaffolds and ECFP4
similarity ≥0.40 out of the train–test boundary. Generic motifs and
single rings may recur. Each of three training draws reuses the same test
molecules. All results below describe this development cohort.

1. **Retrieval with paired examples.** Build a 256D molecular manifold
   from 768 training structures using the E7c chemical kernel and
   Coherence Capital. Reinsert references without self-edges. Adapt the
   new query's edges for eight CLR steps. No names, text or class labels
   enter this construction. On the other side, pool ZeroNN token vectors
   for each candidate name using corpus-frequency weights. The fixed
   GPT-2 vocabulary supplies token IDs. No language model weights,
   activations, generation or inference enter either test.
   Fit a 256D orthogonal Procrustes map with the 768 paired references
   after training-only centering and PCA. Lift predictions back to the
   full target for cosine ranking. The answer is one of 202 or 203
   supplied texts. This is supervised correspondence, with no text input
   for the held-out chemical query. The map can cover only a subspace of
   the 1,024D target.
2. **Neighborhood agreement without a fitted map.** For each held-out fold
   compare all pairwise molecular similarities with the matching text
   similarities using hollow U-centered linear kernel alignment (CKA).
   The two spaces can have different dimensions. This uses known row
   identities for measurement. It includes related molecules within a
   fold, so it addresses a different question from between-group retrieval.
   CKA measures resemblance and cannot by itself demonstrate an isometry.

## Which inputs carry the retrieval signal?

**PRELIMINARY / EXPLORATORY** · All values in percent. For randomized arms,
average over five seeds. Training shuffles refit the map against the same
real text target. A random dictionary changes the target geometry while
keeping every token occurrence and its frequency weight.

| Molecular input | Text or training change | Name Top-1 | Name Top-10 | Name pairs | Mechanism pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| Live 2D | 9.2B spectral, 1,024D | 4.88 | 21.56 | 73.51 | 68.48 |
| Random molecular rows | Same atlas | 0.44 | 5.26 | 51.45 | 52.33 |
| Live 2D | Random word-piece vectors | 5.49 | 21.98 | 72.44 | 71.46 |
| Random molecular rows | Random word-piece vectors | 0.46 | 4.99 | 52.71 | 50.34 |
| Live 2D | Global pair shuffle | 0.49 | 5.19 | 50.78 | 50.55 |
| Live 2D | Within-class pair shuffle | 1.80 | 12.17 | 57.34 | 57.02 |
| Fixed query control | Same atlas | 4.68 | 21.69 | 72.07 | 68.26 |
| Uniform reassignment | Expected credit | 0.49 | 4.95 | 50.00 | 50.00 |

Pairs ask which of the two assignments is correct for two same-class
molecules from different structural groups. Average by class across 26
represented classes. There are 5,752 overlapping name pairs. For
[masked mechanisms](../molecular_2d_alignment/mechanisms.json), 910 molecules
have 339 distinct phrase sets. At map width 64, evaluate 4,636 overlapping
pairs with different texts. Repeated target terminology can remain.
These are dependent observations.

All 15 molecular fits reached the 400-step cap without numerical
convergence. They measure a finite trajectory. The fixed query control
ties the live query closely on Top-10, leaving no clear benefit for
these eight coupling updates. The [solver study](../molecular_2d_solvers/README.md)
separately examines how convergence affects class voting.

## Width and corpus size

**PRELIMINARY / EXPLORATORY** · Name Top-10 in percent with full target
scoring. The two columns vary the dimension of the fitted rotation.
Molecular width stays at 256 throughout. U and W denote the two sides
of the directional PMI factorization. They are separate views.

| Corpus | Language representation | Width | 64D map | 256D map |
| --- | --- | ---: | ---: | ---: |
| 1B | Capital | 512 | 15.03 | 19.91 |
| 1B | Window-5 spectral | 768 | 14.94 | 19.55 |
| 1B | Lag-two U | 1,024 | 18.93 | 22.88 |
| 1B | Lag-two W | 1,024 | 17.90 | 23.41 |
| 1B | Lag-one U | 2,048 | 18.17 | 22.88 |
| 1B | Lag-one W | 2,048 | 17.38 | 23.38 |
| 9.2B | Window-5 spectral | 768 | 16.09 | 19.39 |
| 9.2B | Window-5 spectral | 1,024 | 16.78 | 21.56 |

The [1B archive](../../atlases/atlas_v2_1b_multidomain/manifest.json)
has true 1,024D lag-two factors. Its [five-model benchmark](../../atlases/atlas_v2_1b_multidomain/benchmark_receipt.json)
reports 83.09% unredacted Top-10 for the 768D spectral view at map width
256. That language-to-model benchmark is a different task. We reconstructed
the [larger spectral view](../../atlases/partial_9b2_window5/README.md)
from 9,200,205,696 tokens available in an unfinished 10B archive.

At fixed corpus and map, the nested 1,024D spectral view gained 2.18
percentage points over 768D. Increasing map width at 1,024D gained 4.78
points. At 768D, changing from the 1B corpus to the 9.2B corpus gave
−0.16 points. Domain mix changed too. The 1B directional factors cannot
isolate a width effect because lag and operator also differ.

The [post hoc sensitivity check](../../results/molecular_2d_zeronn/sensitivity.json)
resampled 469 structural groups 4,000 times, keeping all fits fixed.
The middle 95% of paired Top-10 differences in percentage points was
[+1.09, +3.35] for spectral width, [−1.39, +0.98] for the corpus change
at 768D and [−2.72, +1.88] for the primary target minus random token
vectors. These descriptive ranges exclude refitting and multiplicity.

## What survives without a rotation?

**PRELIMINARY / EXPLORATORY** · Total CKA and the within-class permutation
mean were prespecified. The [post hoc decomposition](RESIDUAL.md) subtracts
class-pair averages, then projects out a single similarity matrix built
from the exact weighted overlap of word pieces. The last column is the
remaining contribution on the original CKA scale. These are scores,
not proportions of variance.

| Text | Total CKA | Class term | Token overlap | Remainder |
| --- | ---: | ---: | ---: | ---: |
| Name, 9.2B | 0.2468 | 0.1152 | 0.1046 | 0.0271 |
| Name, random tokens | 0.3355 | 0.1515 | 0.1845 | −0.0005 |
| Mechanism, 9.2B | 0.3980 | 0.2713 | 0.1200 | 0.0067 |
| Mechanism, random tokens | 0.4517 | 0.3021 | 0.1494 | 0.0001 |

For names, the five fold means for the atlas remainder were 0.0348,
0.0234, 0.0235, 0.0421 and 0.0115. Each exceeded its matched mean for
random dictionaries. For mechanisms, most of the difference came from
folds 2 and 4 (zero-based). The result is sensitive to what we choose
to remove. Other spelling patterns, subfamilies and repeated concepts
can survive. We have yet to establish a corpus-specific retrieval gain.

## Implication for the paper

**MEASURED (Audited)** · [E7c](../zero_nn_e7_frontier/README.md)
patched activations of five frozen models using a donor's 2D structure.
On 79 eligible donor–base pairs, class steering reached 34.68% against
2.03% for wrong-class donors. Named examples calibrated the maps. The
base prompt contained a name. The name-only comparison was inconclusive
and the class-centroid control reached 41.01%. The random intermediaries
in [M2D-L1](../molecular_2d_alignment/README.md) and the controls here
tested retrieval. Neither reran that intervention.

**HYPOTHESIS** · On unseen scaffolds, test whether the residual association
survives independent descriptions, stem and target-family controls and
removal of same-group pairs. Require improved matching on a common,
independent text target before crediting distributional language geometry.
For a steering claim, change the donor input inside the actual patch
experiment and compare same-class donors on a molecule-specific endpoint.

## Verification

**PRELIMINARY / EXPLORATORY** · Atlas preparation `ca7d3ec`, scoring lock
`41f9711`, raw results `54bb53c`, diagnostic lock `6be4e8f`, diagnostic
results `7a2263f`. Two runs of each calculation reproduced exactly from
the same frozen input slice. The full spectral atlas was prepared once.
[Pre-run review](REVIEW_R1.md) · [Independent aggregation](REVIEW_POST.md) ·
[Diagnostic review](REVIEW_RESIDUAL.md) · [Raw files](../../results/molecular_2d_zeronn/raw/) ·
[Checksums](../../results/molecular_2d_zeronn/receipts.sha256) ·
[Contrasts](../../results/molecular_2d_zeronn/contrast.json) ·
[Residuals](../../results/molecular_2d_zeronn/residual.json)

**PROVEN (Lean 4)** · [Five declarations](lean/README.md) cover expected
credit for uniform reassignments with ties and the orthogonal partition
under stated premises. They do not establish empirical correspondence.
