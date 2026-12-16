# Does chemistry writing help a molecular structure find its description?

## Story Emerging from the Data

Yes, for a shortlist. When people wrote about chemistry, the map picked
out the right description more often than when people wrote about
everyday subjects. The advantage appeared in both batches of writing and
both groups of molecules. The correct answer was just as hard to put first.

We held the available words fixed. What changed was how the text arranged
those words through their neighbors. That arrangement helped some
molecules whose descriptions contained detailed chemical terminology.
Others lost ground. Counting word fragments was competitive, and switching
to a different editorial source erased the advantage.

The next test should use new molecules, related alternatives and independently
written descriptions that give the same information in different words.
That would help distinguish useful chemistry context from familiarity
with the way a particular collection describes compounds.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · M2D-L4 · Program 4B · 16 December 2026.
[Interactive comparison](../../results/molecular_2d_domain/comparison.html) ·
[Locked protocol](PROTOCOL.md) · [Decision](../../results/molecular_2d_domain/analysis/decision.json) ·
[Full grid](../../results/molecular_2d_domain/analysis/grid.csv) ·
[Review](REVIEW.md) · [Replay](REPLAY.md)

### What entered the map?

**PRELIMINARY / EXPLORATORY** · A query supplied only 2D fingerprints
and descriptors, including expert-defined MACCS keys and empirical
descriptors such as QED. Its 512D molecular coordinates came from
the same 100,000-structure reference graph as [L3A](../molecular_2d_subspace/README.md).
The graph's anchor solve reached its 12-step limit before convergence.
Queries updated their 25 edge weights over eight live CLR steps, with
relative edge motion of 0.270 across the query panel. A control
kept those edges fixed.

The language side used spectral ZeroNN and a shared GPT-2 tokenizer.
The underlying texts were Stack Exchange discussions. General writing
covered cooking, travel, history and movies. The combined scientific
atlas split its budget evenly between chemistry and physics. Each
domain got two disjoint draws of threads. Within a draw, each atlas
had the same number of tokens, with different thread counts and word
frequencies. The pooled weighting rule was fixed across all conditions.
The input filter removed normalized five-word overlaps with reference
and target strings and entire shorter strings. The chemistry filter
excluded 1,925 of 40,960 examined threads. Remaining aliases, templates
and shared concepts are possible.

Each language atlas got its own calibration. Fit PCA and an orthogonal
map allowing reflections on 4,096 other structure–text pairs and keep
128 dimensions. Held-out text candidates were embedded in that atlas.
No test description entered the molecular coordinates or the fitted
map. No LLM ran. The previous scaffold-separated query panels are
held out from calibration but have been studied before.

### The locked test passed

**PRELIMINARY / EXPLORATORY** · At 10M tokens per draw and 1,024 language
dimensions, the common vocabulary comprised 25,216 tokens and covered
95.36% of English test token occurrences on average. English descriptions
hide the subject name but retain structural terms. Each query ranks 256
candidates. Score ties fractionally. These are two groups of 256 molecules
scored twice. The independent sample size does not double.

| English target, common support | First | Top 10 | Fraction of alternatives beaten | Unfitted CKA | Adjusted CKA contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chemistry | 2.49% | **17.97%** | 62.49% | 0.0967 | +0.0099 |
| General | 2.59% | 15.31% | 63.30% | 0.0963 | −0.0017 |
| Physics | 2.39% | 15.14% | 63.40% | 0.0980 | −0.0023 |
| Chemistry + physics | 2.78% | 16.11% | 62.45% | 0.0957 | +0.0073 |
| Weighted token counts | 2.49% | 16.21% | 66.64% | 0.1173 | 0 by design |
| Independent Gaussian token vectors | 2.10% | 14.65% | 62.90% | 0.1056 | −0.0032 |
| Reassigned chemistry vectors | 2.30% | 14.16% | 62.52% | 0.0900 | −0.0063 |
| Uniform random rank | 0.39% | 3.91% | 50.00% | — | — |

Both locked screens passed. The four chemistry minus general gains were
+3.52, +4.30, +0.88 and +1.95 percentage points. The mean gain was
**+2.66 points** with a paired 95% query bootstrap interval of
**+0.71 to +4.61**. Average the two draws within each molecule before
resampling within panel. This describes query sensitivity conditional
on the fitted maps and candidate pools. There are only two text draws.

The secondary screen required positive pooled differences over physics,
counts and reassigned vectors, plus positive original and matched
residuals on all four cells. The matched residual subtracts the span
of six wording controls plus exactly the masked token-count geometry
from the normalized similarity comparison, without rescaling the
remainder. It ranged from +0.0063 to +0.0159. The screen checks the sign
of these small residuals without a significance test. Unadjusted alignment was nearly
identical for chemistry and general writing. The experiment establishes
neither a common rigid geometry nor a unique mechanism for the gain.
[The existing angle-preservation result](../molecular_2d_subspace/lean/README.md)
explains why ranking alone cannot establish an isometry.

### How narrow is the effect?

**PRELIMINARY / EXPLORATORY** · Matching a molecule to its own text
through a map trained on shuffled reference pairings gave 4.54% Top-10
in the chemistry atlas. Freezing the query edges gave 17.58%. Among six
descriptor-matched candidates, chemistry placed the right description
first 25.15% of the time versus 24.02% for general writing. This does
not establish a live-edge benefit or resolve close chemical families.

[Post hoc sensitivity](../../results/molecular_2d_domain/sensitivity.json)
gives the same paired query intervals without multiplicity adjustment.
Chemistry minus weighted counts was +1.76 points (−0.68 to +4.20).
Using each atlas's own vocabulary gave +1.81 points against general
writing (−0.39 to +4.05). First place gave −0.10 points (−1.27 to +1.03).
The shortlist improved for 50 molecules and worsened for 29 after
averaging credit over draws. The other 433 were unchanged.

Two examples illustrate the variation. These rows were selected after
scoring. The substituted pyrimidine at English A index 44 ranked 47th
and 75th with general writing, 4th and 5th with chemistry, and 18th
with counts. The nitro-containing quinoline at index 93 moved the
other way, from 1st and 4th to 23rd and 49th. Eight molecules made the
full Top-10 in chemistry and missed it in general in both draws. Two
consistently switched the other way. See zero-based query ranks in
[draw A](../../results/molecular_2d_domain/raw/10a_chemistry.npz) and
[draw B](../../results/molecular_2d_domain/raw/10b_chemistry.npz).

**PRELIMINARY / EXPLORATORY** · Other targets, same 10M and 1,024D
common vocabulary. Each entry averages the two corpus draws and the
two respective panels or directions.

| Top-10 target | Candidates | Chemistry | General | Weighted counts |
| --- | ---: | ---: | ---: | ---: |
| Systematic name | 256 | 52.93% | 53.22% | 52.15% |
| Source organism sentence | 256 | 8.89% | 8.01% | 8.20% |
| Molecule to other editorial source | 45 | 42.78% | 43.33% | 43.33% |
| Text to text directly | 45 | 77.22% | 77.22% | 92.22% |

The last two rows use [L3C](../molecular_2d_aspects/README.md).
Fit the molecular rotation on 138 other molecules with one source,
then rank the other source for 45 test structures in 32 dimensions.
Swap ChEBI and NCIt and repeat. The direct text comparison uses raw
cosine with no molecular input. Both directions reuse the same 45
molecules. Content can change as well as wording.

### Width helped more reliably than extra text in the main draw pair

**PRELIMINARY / EXPLORATORY** · English Top-10 at 10M, shared vocabulary.

| Language dimensions | General | Physics | Combined | Chemistry |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 13.31% | 12.99% | 14.60% | 13.94% |
| 512 | 14.92% | 14.23% | 16.14% | 17.48% |
| 1,024 | 15.31% | 15.14% | 16.11% | 17.97% |
| 2,048 | 15.94% | 16.16% | 17.48% | 18.77% |

At 1,024D with the same 8,224 tokens available across **all** sizes,
chemistry scored 14.75%, 15.33% and 15.53% at 1M, 10M and 20M. General
scored 15.43%, 14.11% and 13.67%. Allowing the common vocabulary to
expand separately at each size changed chemistry to 14.75%, 17.97% and
16.41%. The pooled 20M reuses the two draws. Organic-only writing reached
16.31% at 1M on the shared mask. Neither a ceiling nor a consistent
data-scaling law follows. The chemistry shard supported 20M matched
tokens. The proposed 100M and 1B stages need larger independent sources.

**HYPOTHESIS** · Repeat the locked shortlist comparison on previously
unscored chemical families with independently written molecular
descriptions. Match subject frequency and vocabulary and include a
control that destroys local context while preserving token counts
within documents. Require a gain over weighted counts on fresh data and
transfer across sources before expanding the paper claim.

### Credit

Stack Exchange contributors via the [pinned HuggingFaceTB dataset](https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/tree/fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0).
Per-post licenses and author identifiers remain with the original data.
See [L3A sources](../molecular_2d_subspace/README.md) for the PubChem
exports and [L3C credits](../molecular_2d_aspects/README.md) for masked
[ChEBI](https://www.ebi.ac.uk/chebi/) release 258 under CC BY 4.0 and
National Cancer Institute [NCI Thesaurus](https://evsexplore.semantics.cancer.gov/evsexplore/) descriptions.
