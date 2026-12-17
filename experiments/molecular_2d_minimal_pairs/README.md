# Can a molecular map tell a one-atom difference in words?

## Story Emerging from the Data

We showed the system close relatives and two answers that used
exactly the same words. Only the atom described as present changed.
The old reader added up the words and lost the difference. Even
after we supplied the grammatical roles, a map fitted on ordinary
English descriptions did no better than guessing.

The difference was still in the molecular coordinates. A separate
reader given labeled examples of these particular changes recovered
almost every pairing. A language map fitted on systematic chemical
names also did better. When we exchanged the element spellings in
those reference names, the answer usually went the wrong way.

The molecular map carries fine distinctions. Getting them into a
particular vocabulary depends on what the examples teach the reader.
Next, use the same reference structures for both styles of writing
and change the location of an atom while keeping the mass fixed.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L7** · [Protocol](PROTOCOL.md)
· [Scientific review](REVIEW.md) · [Replay](REPLAY.md)
· [Paper note](../../papers/drafts/molecular_geometry/ONE_ATOM.md)
· [Interactive exhibit](../../results/molecular_2d_minimal_pairs/comparison.html)

### Questions and controls

We searched 4 million entries in a pinned [PubChem export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data)
and found 5,704 literal candidate substitutions. After screening,
deduplication and historical exclusions, 748 F/Cl, 301 F/Br and
549 Cl/Br pairs remained. We kept 301 of each, all on different
multiring scaffolds. A separate implementation changed one atom
back, then checked the full graph including recorded stereochemistry,
connectivity keys, composition, exact mass and fingerprint similarity.
Each substitution contributed 241 test pairs and 60 pairs reserved
for the direct structural control. No test pairs supplied anchors
or language calibration examples.

Median ECFP4 similarity within the 723 test pairs was .782. Both
members were below .40 similarity to every language reference in
696 pairs for English and 573 for systematic names. The median
maximum similarity of a panel molecule to the earlier matrix pool
was .466. A new scaffold can have familiar parts.

The 2D query uses no text. It has 25 neighbors among 100,000
anchors, 512 coordinates and 8 adaptive CLR updates. Fixed query
edges form the baseline. The reused anchor solve stopped after 12
steps without satisfying its force tolerance. The representation
includes circular fingerprints, MACCS and empirical descriptors
including QED. The language maps are the [L6](../molecular_2d_crosswidth/README.md)
4,096D spectral ZeroNN controls, each from 100M article tokens.
The original pooled token weights, common support, reference-only
128D PCA and orthogonal alignment are unchanged. No LLM features
or predictions enter the experiment.

For instance the two answers can be “The molecule contains fluorine
and lacks chlorine” and “The molecule contains chlorine and lacks
fluorine.” The candidate set supplies both alternatives. Roles are
given explicitly in the main readout. Score each element via its
affirmative sentence, then take present minus absent. The ranking
is equivalent to comparing the two affirmative sentences. We can
reverse the clause order with the same result. This does not test
whether ZeroNN learned negation. The descriptions are constructed.

### The primary transfer failed

The assignment maximizes the sum of the scores subject to giving
each answer to exactly one structure. The independent readout allows
the same choice twice. The both-right column requires two strict
wins. For accuracy metrics each tie gets half credit. Pooled results
average the two draws within pair with the same count control.

| Reference / reader | Assignment | Individual | Both right |
| --- | ---: | ---: | ---: |
| Whole sentence, every arm | 50.00% tied | 50.00% tied | 0.00% |
| English / chemistry with roles | 47.16% | 50.59% | 5.33% |
| English / broader science | 43.29% | 49.17% | 3.53% |
| English / shuffled chemistry words | 41.01% | 49.48% | 3.87% |
| English / weighted counts | 48.27% | 50.14% | 5.81% |
| Systematic / chemistry with roles | 74.34% | 57.26% | 16.18% |
| Systematic / broader science | 81.54% | 59.09% | 19.64% |
| Systematic / shuffled chemistry words | 74.69% | 56.85% | 15.21% |
| Systematic / weighted counts | 72.48% | 57.81% | 18.26% |

English chemistry reached 45.50% and 48.82% in the two draws.
The stratified 95% interval was [44.05, 50.35]% for assignment and
[49.72, 51.45]% for individual accuracy. The fixed shuffled fit
gave 42.19%. Its apparent deficit of 4.98 points [0.83, 9.27]
is misleading in isolation. Of 999 shared calibration permutations,
713 tied or exceeded the real assignment (one-sided Monte Carlo
p = .714). The middle 95% of permuted results spanned 40.18–59.20%.
The correctly paired map beat broader science by 3.87 points and
shuffled words by 6.15, yet trailed counts by 1.11 and the fixed
edge control by 0.41. Transfer and specificity both failed.

| Changed atom | English assignment | English first / second member | Systematic assignment |
| --- | ---: | ---: | ---: |
| F / Cl | 42.53% | 89.21% / 9.13% | 62.45% |
| F / Br | 59.13% | 66.39% / 40.66% | 85.27% |
| Cl / Br | 39.83% | 23.24% / 74.90% | 75.31% |

The individual readout clearly favored some elements. Neither that
bias nor the one favorable substitution justifies general transfer.
Writing the answers with element symbols rather than full names gave
50.76% assignment for English and 57.33% for systematic references.
The [grid](../../results/molecular_2d_minimal_pairs/analysis/grid.csv)
contains all 1,008 rows, including each individual draw.

### Where did the distinction go?

The direct control averaged the molecular difference vectors of
the 60 labeled pairs per substitution. On unseen scaffolds, the sign
of the inner product with the test difference identified 722/723
adaptive assignments (99.86%) and 721/723 fixed assignments (99.72%).
Swapping test order alone gave 1/723 for the adaptive control. These
are paired decisions with explicit supervision. A scalar mass-order
rule would be perfect on this task because every pair changes only
one element. The result does not establish which physical feature
the system used or a benefit from adaptive edges.

**Post hoc.** Repeating that labeled difference test after the
molecular projection retained 86.86% in the English chart and
95.44% in the systematic chart. The primary projection therefore
retained useful information accessible to a different reader.

The two language calibrations used 4,096 distinct reference examples
each, with zero overlapping connectivity keys. Systematic examples
are anchor molecules and English examples are inserted molecules.
A higher score on systematic references does not isolate style.
For a within-set check we froze the systematic reference structures
and edited the spelling fragments fluoro, chloro and bromo before
refitting text axes and the rotation. They occurred in 836, 650
and 300 original names respectively.

| Systematic reference treatment | Chemistry assignment [95% interval] | Counts |
| --- | ---: | ---: |
| Original | 74.34% [71.50, 77.11] | 72.48% |
| Give all three one spelling, average all choices | 35.92% [33.43, 38.40] | 42.83% |
| Exchange the two tested spellings | 15.28% [13.00, 17.57] | 22.27% |

Each targeted swap uses a separate fit for the corresponding contrast.
Across 1,446 draw-by-pair comparisons, 873 flipped from right to wrong,
19 from wrong to right. Giving all three one spelling also dropped
below chance. Such edits change the statistical structure of the
names and can introduce systematic bias. They provide evidence that
the readout depends on naming fragments, without proving these are
its only source of information. See [the edit plan](WORDING.md).

All intervals resample whole pairs 9,999 times within substitution,
conditional on the references, three contrasts, reader and article
draws. Secondary and post hoc comparisons have no independent
confirmation or multiple-testing claim.

### Formal scope and reproducibility

**PROVEN (Lean 4)** · [Four template identities](lean/README.md) show
that fixed additive token pooling forces a tie, even after arbitrary
deterministic processing. Supplied roles preserve the comparison
under clause reversal. A positional shortcut reverses its sign.
The runtime confirmed equal token multisets and tied pooled scores.
The empirical result is outside the proof.

The [panel](../../results/molecular_2d_minimal_pairs/panel/setup.json),
[primary decision](../../results/molecular_2d_minimal_pairs/analysis/decision.json),
[spelling edits](../../results/molecular_2d_minimal_pairs/wording.json)
and [checksum list](../../results/molecular_2d_minimal_pairs/receipts.sha256)
were archived locally. Selection `5958cae`, protocol and Lean
`8fc0445`, scoring `9c2263d`, post hoc check `7ab4bb6`, archive
`df6ffc7`. The full score and control runs reproduced byte for byte.
The short replay passed 59 tests and rechecked all four declarations.

Raw rank and margin manifest SHA-256
`0d262b8040845862832fc73cafc029951fe3f37b37007c4a665623dda16f9629`.
Archive checksum list SHA-256
`1a9382772033c1d2d757eba4e55f335c715a34a481a68cded6133873fccba373`.
