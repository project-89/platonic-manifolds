# Can a chemical position name find its meaning?

## Story Emerging from the Data

Suppose we give the reader the answer to the chemistry problem. We
tell it the position is *ortho*. Can it then pick a sentence saying
the groups are neighbors over one saying they sit opposite each other?

The reader recognized a repeated position name every time. When the
answers described the locations without naming them, it did no better
than guessing overall. Given just the words, it even favored *opposite*
for *ortho* and *adjacent* for *para* in both article samples. That
striking reversal is one example. The larger test showed inconsistent
choices across the different ways of explaining the positions.

This matters for the earlier molecular experiment. A reader that cannot
reliably connect these expressions even when given the right term can
lose the distinction before any molecular translation occurs. The
molecular map could introduce further errors. This test cannot tell us
how much each stage contributed.

Other labeled descriptions helped, but counting shared words did even
better. A useful next test would take each term from passages where it
clearly refers to a position on a ring. Hide the name and the words that
give away the answer, then ask whether the surrounding language carries
the relationship.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L10** · Prespecified direct transfer
**failed**. [Comparison](../../results/molecular_2d_text_only/comparison.html)
· [Protocol](PROTOCOL.md) · [Review](REVIEW.md) · [Replay](REPLAY.md)
· [Companion draft](../../papers/drafts/molecular_geometry/structure_to_words/main.pdf).

### What was held fixed

Use the [L9](../molecular_2d_wording/README.md) query sentence “The
halogen is present at the [term] position.” with the correct term already
supplied. Pair each of the 3 queries with its correct answer and each
of 2 rivals in 15 [new triplets](prompts.json). A separate AI reader
correctly classified [45 shuffled sentences](screen.json) before the
run. The 3 AI writers used the same model family and reused motifs.
All 118 distinct token IDs across the full panel have support in all
6 corpora. The fresh answers share no token piece with the 3 bare
space-prefixed terms. The 8 old triplets and earlier example are separate.

The readout uses the original static spectral ZeroNN language tables at
4,096 dimensions. The 2 disjoint 100M-token chemistry samples reuse
the same questions. Each chemistry table has a corresponding broader
science and within-article shuffled control. All use the original
L4 frequency weights. The count control uses normalized weighted token
counts. The random control averages the same computation over 32
random tables. There is no molecule, structural insertion, rotation,
LLM inference or change in couplings in this diagnostic. It tests
a fixed text readout and cannot establish a benefit of living dynamics.

### Independent choices

**PRELIMINARY / EXPLORATORY** · Percent beating a single rival, 50%
balanced reference. The familiar control repeats the label in a
different sentence. The final column uses supervision on the text side.

| Representation | Familiar control | New wording | Bare term | Centered | Labeled descriptions |
|---|---:|---:|---:|---:|---:|
| Chemistry A | 100 | 46.67 | 50.00 | 46.67 | 57.78 |
| Chemistry B | 100 | 47.78 | 34.44 | 32.22 | 54.44 |
| Chemistry pooled | 100 | **47.22** | 42.22 | 39.44 | 56.11 |
| Broader science | 100 | 48.33 | 52.22 | 49.44 | 59.44 |
| Shuffled chemistry | 100 | 51.67 | 31.67 | 33.33 | 57.78 |
| Weighted counts | 100 | 50.00 | 50.00 | 43.33 | 62.22 |
| Random vectors | 100 | 50.07 | 50.87 | 51.77 | 61.39 |

The primary earned 85/180 comparisons with no ties. The denominator
counts repeated decisions, not independent facts. Within writers A,
B and C the two draws gave (46.67, 50.00), (46.67, 46.67) and
(46.67, 46.67) percent. Across draws, ortho, meta and para earned
31.67%, 56.67% and 53.33%. None of the 6 writer-by-draw cells exceeded
half. The intended mapping ranked fourth in each sample. The earlier
8 sets scored 53.13% and the original adjacent / separated / opposite
example 25.00%. The bare binary check had 0/4 correct decisions on
one pair of meanings. It cannot establish a general reversal.

**PRELIMINARY / EXPLORATORY** · Every global reassignment, expressed
as the definition slot assigned to each query in ortho, meta, para
order. O, M and P denote the intended sites. The reference fraction
at least as high as identity was 4/6 in both draws and pooled.

| Mapping | A | B | Pooled |
|---|---:|---:|---:|
| O M P | 46.67 | 47.78 | 47.22 |
| O P M | 43.33 | 37.78 | 40.56 |
| M O P | 48.89 | 55.56 | 52.22 |
| M P O | 45.56 | 45.56 | 45.56 |
| P O M | 57.78 | 56.67 | 57.22 |
| P M O | 57.78 | 56.67 | 57.22 |

**PROVEN (Lean 4)** · [Four local statements](lean/README.md)
count the permutations, give the 1/6 inclusive floor and 1/2 mean
under balanced relabeling, and equate the assignment margin to the
difference of two score contrasts. These facts concern fixed scores.
The relabeling is descriptive. There is no claim of exchangeable
real-world meanings or conventional statistical significance.

### What the other readouts see

**PRELIMINARY / EXPLORATORY** · On the new wording the chemistry
tables chose the correct nearest of three in 32.22% of queries.
Assigning both terms jointly gave 45.56% over all pairs. The separate
paired results were 36.67% for ortho–meta, 23.33% for ortho–para and
76.67% for meta–para. The correct complete assignment won 1 of 30
times. Mean cosine between the term change and the definition change
was −0.00318. This near-zero average cannot exclude local structure.

For the supervised comparison each held-out triplet uses the average
direction of 6 or 8 examples per position, excluding its writer and
its explanation family. Ortho scored 43.33%, meta 46.67% and para
78.33%. Only para cleared half. Repeated words remain
possible across families. Equal or higher performance from simple
controls leaves a chemistry-specific explanation unsupported.

Across the 2 chemistry samples, 129/746 exact ortho occurrences,
96/1,821 meta and 169/819 para had one of 7 literal chemical cues
within 12 tokens. The tokenizer split ortho into two pieces. Meta and
para each had one. These counts miss variants and cannot establish
which sense was intended, or explain the failure. See the [exposure
counts](../../results/molecular_2d_text_only/analysis/exposure.json).

### Provenance

* Material lock `ee1acae`, scoring lock `bbd918b`. Pre-run SHA-256
  `872b12badbe67964bc395b5f527f93975e56603ba575071dfede9c87e2300b3d`.
* Two clean runs gave byte-identical compact inputs, all scores and
  summaries. The 144 earlier full-space contrast cosines across six
  banks reproduced with maximum absolute difference below 6e−17.
  The 75-test suite and four Lean checks passed.
* [Raw tables](../../results/molecular_2d_text_only/raw/manifest.json)
  · [Decision](../../results/molecular_2d_text_only/analysis/decision.json)
  · [Full grid](../../results/molecular_2d_text_only/analysis/grid.json)
  · [61 checksums](../../results/molecular_2d_text_only/receipts.sha256).
  Checksum list SHA-256
  `6a6d827118f9f335441f7e541d38fccb8f6c153498cf32fc1ad536de7daacc70`.
