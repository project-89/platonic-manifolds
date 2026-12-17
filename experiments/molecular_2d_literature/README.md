# Can a larger chemistry library help a molecule find its description?

## Story Emerging from the Data

A molecular structure can help find its own description. We gave
the query no words. We did show the system other structures paired
with their descriptions so it could learn how the two maps line up.
Mixing up those examples took away most of the advantage over guessing.

We had a second reason to be excited. A map built from chemistry
discussions had done better than one built from general writing.
That advantage did **not** repeat on new molecular families. Reading
more papers gave no clear benefit either. Keeping more dimensions
helped even when we scrambled the words inside every chemistry paper.

The wider language maps preserved more of the similarities available
from counting words. Those counts alone gave the strongest shortlist
in the main comparison. This leaves a useful question for the paper.
Can molecular structure still find the right description when different
writers express the same facts using different words?

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · M2D-L5 · 16 December 2026 · Program 4B.
[Protocol](PROTOCOL.md) · [Interactive comparison](../../results/molecular_2d_literature/comparison.html) ·
[Print figure](../../results/molecular_2d_literature/scaling.pdf) ·
[Decision](../../results/molecular_2d_literature/analysis/decision.json) ·
[Full grid](../../results/molecular_2d_literature/analysis/grid.csv) ·
[Review](REVIEW.md) · [Replay](REPLAY.md)

### What the query knew

**PRELIMINARY / EXPLORATORY** · We held the molecular side fixed.
From the same PubChem export as [L3A](../molecular_2d_subspace/README.md)
we selected 512 previously unscored structures, in two panels of 256.
We excluded shared connectivity, exact multiring scaffolds and close
ECFP4 neighbors of the earlier pools and of one another. Screening
covered 114,000 historical connectivity keys. The maximum recorded
Tanimoto similarity was 0.398. Texts begin with an anonymous subject.
They can still mention fragments, related compounds and structural
features. The target descriptions come from one source.

Each query used its 2D graph, fingerprints including MACCS keys and
computed descriptors including QED. Its 512D coordinates came from the
100,000-structure graph. The anchor fit stopped after 12 steps before
convergence. The query performed eight CLR updates on 25 edges, with
relative edge motion 0.265. Fixed edges served as a control. No test
description or class entered the molecular coordinates.

We fitted a separate map per language condition using 4,096 other
structure–description pairs. Training-only principal components reduced
each side to 128 axes. An orthogonal map allowing reflections aligned
the paired reference directions. The query then ranked 256 descriptions
by cosine against the centered target, retaining the full target norm.
Ties at the cutoff receive fractional credit. This is supervised retrieval.
No LLM ran or generated text.

### What the language map read

**PRELIMINARY / EXPLORATORY** · We used
[Common Pile PubMed Central](https://huggingface.co/datasets/common-pile/pubmed/tree/648b8cfc93953ca0663a9c96a8d842a91b98fb64/data)
shards 14 and 15. We selected by journal title before looking at any
alignment scores. Chemistry includes materials, polymers and pharmaceutics.
Broader science includes multidisciplinary and biomedical venues, which
can also discuss chemistry. We removed paragraphs sharing a normalized
five-word sequence with study descriptions and screened the joined text.
Aliases, shared facts and paraphrases remain possible.

After deduplication and screening, 41,640 distinct articles contributed
400M tokens. In each domain, two disjoint samples supplied 100M tokens
each. Each sample also yielded a nested 10M prefix. Pooling the two
produced a dependent 200M point. At 100M we built two additional maps
by permuting words within each chemistry article, preserving subwords,
token counts, article topics and the last possibly truncated word.
The control disrupts local context. It leaves within-word structure and
within-article co-occurrence available.

We used the static spectral ZeroNN language estimator from
[L4](../molecular_2d_domain/README.md), with the same tokenizer, fixed
pooled frequency weights and five-token harmonic window. Descriptions
are weighted sums of token vectors. The weighted-count comparison
replaces those vectors by one-hot token identities and uses the same
calibration, candidates and mask. Of the 8,051 distinct token IDs used
by the evaluation and reference texts, 8,020 survived all six 100M
maps, covering 99.97% of fresh occurrences on average. The common
vocabulary prevents a coverage advantage within each comparison.
The two journal groups differ in token frequencies and editorial mix.

### Breaking the reference pairing erased most of the advantage over chance

**PRELIMINARY / EXPLORATORY** · Fresh panels at 100M and 1,024D.
Top 10 is the planned endpoint. Local first means beating five
alternatives chosen by standardized descriptor distance.

| Target representation | Top 10 | First | Rivals beaten | Local first | Raw CKA | Adjusted contribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chemistry | 15.14% | 3.71% | 62.22% | 26.07% | 0.0713 | 0.0080 |
| Broader science | 15.53% | 3.61% | 62.32% | 25.15% | 0.0743 | 0.0057 |
| Shuffled chemistry articles | 15.53% | 3.81% | 63.93% | 25.73% | 0.0805 | 0.0075 |
| Weighted token counts | 18.36% | 5.27% | 67.00% | 27.44% | 0.1141 | 0 by construction |
| Uniform random rank | 3.91% | 0.39% | 50.00% | 16.67% | — | — |

CKA compares U-centered pair similarities before any reference rotation.
The adjusted contribution removes the six L4 wording controls and the
exact masked count geometry without renormalizing. Values are small.

| Chemistry minus comparison | Top-10 change in percentage points | Paired 95% interval |
| --- | ---: | ---: |
| Broader science, primary | −0.39 | −2.54 to +1.66 |
| Words shuffled within chemistry articles | −0.39 | −2.34 to +1.66 |
| Weighted counts | −3.22 | −6.15 to −0.29 |
| Same chemistry map with shuffled reference pairs | +10.25 | +7.03 to +13.67 |
| Same chemistry map with fixed query edges | +0.59 | 0.00 to +1.27 |

The primary failed. Chemistry minus broader science was −1.56, −1.17,
−0.78 and +1.95 points across the four draw–panel comparisons.
After averaging draws, 32 queries gained shortlist credit, 36 lost it
and 444 were unchanged. Shuffling the **reference pairs** left only
4.88% Top-10. Shuffling **words inside articles** left 15.53%.
That distinction matters. The former breaks the calibration between
structure and language. The latter still allows a correctly calibrated
map to use the same terms and article topics.

The intervals use 9,999 paired resamples within query panel after
averaging article draws within molecule. They are conditional on the
fitted maps, reference set, article samples and candidate pools. Two
draws do not double the number of molecules or establish precision
across possible corpora. The additional comparisons have no multiplicity
adjustment. No advantage of changing query edges is established.

### Adding articles and keeping dimensions gave different answers

**PRELIMINARY / EXPLORATORY** · Top-10 at 1,024D using 7,509 evaluation
token IDs shared across the entire grid.

| Source | 10M | 100M | Pooled 200M |
| --- | ---: | ---: | ---: |
| Chemistry | 16.60% | 15.04% | 14.65% |
| Broader science | 16.60% | 15.04% | 15.23% |

Both changes from 10M to 100M were −1.56 points. The chemistry interval
was −3.42 to +0.29 and broader science −3.72 to +0.59. Both missed the
directional criterion. Allowing the vocabulary to grow changed chemistry
to 16.60%, 15.14% and 14.84%. We cannot infer that larger libraries
generally hurt. Data volume, language width and the width of the fitted
map are distinct. Only the first two varied here.

**PRELIMINARY / EXPLORATORY** · Top-10 at 100M with common vocabulary.

| Language dimensions | Chemistry | Broader science | Shuffled chemistry |
| ---: | ---: | ---: | ---: |
| 256 | 12.79% | 11.91% | 14.06% |
| 512 | 13.18% | 12.50% | 16.11% |
| 1,024 | 15.14% | 15.53% | 15.53% |
| 2,048 | 17.38% | 16.99% | 17.29% |

**PRELIMINARY / EXPLORATORY** · Full Top-10 grid for intact articles.
Here each size uses its own shared vocabulary. The 100M rows repeat
the two intact conditions above. Compare columns within each row for
width. Use the earlier fixed-vocabulary table to isolate text volume.

| Journal group and tokens | 256D | 512D | 1,024D | 2,048D |
| --- | ---: | ---: | ---: | ---: |
| Chemistry 10M | 14.06% | 14.84% | 16.60% | 17.38% |
| Chemistry 100M | 12.79% | 13.18% | 15.14% | 17.38% |
| Chemistry 200M pooled | 13.09% | 14.65% | 14.84% | 16.99% |
| Broader science 10M | 12.50% | 15.14% | 16.60% | 17.68% |
| Broader science 100M | 11.91% | 12.50% | 15.53% | 16.99% |
| Broader science 200M pooled | 12.50% | 12.89% | 14.84% | 16.80% |

The width grid was planned. The
[endpoint contrasts](../../results/molecular_2d_literature/post/sensitivity.json)
are post hoc. All 12 draw–panel endpoint differences favored 2,048D
over 256D. The changes were +4.59 points for chemistry (+1.86 to +7.32),
+5.08 for broader science (+2.54 to +7.62) and +3.22 for shuffled chemistry
(+0.88 to +5.57). At 2,048D chemistry led shuffled chemistry by only
+0.10 points (−1.76 to +1.86) and trailed weighted counts by 0.98
points (−3.81 to +1.76). We did not locate a ceiling.

### What might the extra axes preserve?

**PRELIMINARY / EXPLORATORY** · A [post hoc decomposition](../../results/molecular_2d_literature/post/overlap.json)
compares the similarities of descriptions in each atlas to similarities
from weighted counts. In chemistry their CKA rose from 0.372 at 256D
to 0.658 at 2,048D. With the width fixed at 1,024D and vocabulary fixed,
it fell from 0.671 to 0.550 to 0.521 as the library grew.

| Chemistry at 100M | Molecular–text CKA | Along count direction | Remaining contribution |
| ---: | ---: | ---: | ---: |
| 256D | 0.0423 | 0.0422 | 0.0001 |
| 512D | 0.0535 | 0.0509 | 0.0026 |
| 1,024D | 0.0713 | 0.0627 | 0.0086 |
| 2,048D | 0.0871 | 0.0752 | 0.0119 |

**ALGEBRAIC IDENTITY** · For normalized similarity vectors x (molecular),
y (text) and c (weighted counts), x·y equals (x·c)(y·c) plus
[x − (x·c)c]·[y − (y·c)c]. Compute within each draw and panel before
averaging. This removes only one count direction. The earlier adjusted
column also removes wording controls.

**PRELIMINARY / EXPLORATORY** · About 74% of the CKA increase lies
along the count direction. The rest also grows. This is a decomposition
of similarities, with no causal attribution of the retrieval gain.
Counting words retains real chemical concepts as well as phrasing.

### Can a single rotation make the maps coincide?

**PRELIMINARY / EXPLORATORY** · Even granting the best rotation all
512 correct answers, the mean cosine of full reference-centered
directions reached only 0.542 in the primary chemistry maps. In the
128D normalized projections, the reference fit reached 0.199 and
the best possible test-only fit reached 0.441. This rules out near
coincidence for these representations. It leaves local relationships
and other coordinate constructions open. [Derivation and separate
scoring objective](ORACLE.md).

### What carries over to another sample or source?

**PRELIMINARY / EXPLORATORY** · Applying the earlier discussion maps to
the original molecules reproduced the 17.97% chemistry and 15.31% general
scores. On the new structures the same maps scored 15.23% and 15.72%.
Those corpora predate the new text exclusion list. Applying the article
maps to the earlier panel gave 16.77% and 16.50%. The original advantage
appears sensitive to the combination of texts and molecules.

The reused source-change test is more encouraging. Fit on 138 molecules
from one editorial source and rank 45 descriptions from the other at
32D. Reversing direction reuses the same molecules.

| Target | Chemistry | Broader science | Shuffled chemistry | Counts |
| --- | ---: | ---: | ---: | ---: |
| NCIt | 57.78% | 50.00% | 46.67% | 46.67% |
| ChEBI | 43.33% | 41.11% | 38.89% | 37.78% |

Chemistry led in both pooled directions. Post hoc paired intervals over
the same 45 molecules, averaging directions and draws first, give +5.00
points against broader science (−1.11 to +11.67), +8.33 against counts
(−2.22 to +19.44) and +7.78 against shuffled chemistry (+1.67 to +14.44).
The locked transfer criterion required the fresh primary and context
results as well. It failed. These descriptions can change in facts as
well as wording. This small historical panel cannot settle the question.

**HYPOTHESIS** · Repeat the change of source on new structures with
independent, fact-matched descriptions. Control term exposure and compare
intact context to both within-article shuffles and weighted counts.
Require improvement in both directions before making a claim about
transfer across wording. The present test reaches 200M pooled tokens
per domain. A billion-token chemistry atlas remains open.

### Credit and custody

The [article dataset](https://huggingface.co/datasets/common-pile/pubmed)
retains article authors, identifiers and licenses in the source records.
The repository carries the selected identifiers and digests, with
article text retained locally. See [L3A](../molecular_2d_subspace/README.md),
[L3C](../molecular_2d_aspects/README.md) and
[L4](../molecular_2d_domain/README.md) for PubChem, ChEBI, NCI Thesaurus
and Stack Exchange credits. [Receipts](../../results/molecular_2d_literature/receipts.sha256).
