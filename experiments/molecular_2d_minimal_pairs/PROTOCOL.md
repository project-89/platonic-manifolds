# One atom, same words

## Story Emerging from the Data

A structure could often lead us to the right chemical family. Here
the family is identical in both answers. Each answer uses exactly
the same words. Only which atom is present changes. Can a map fitted
to ordinary descriptions tell the relatives apart?

The previous reader adds up words. That loses which atom is present
and which is absent. We will measure that limitation directly. Then
we will give the reader the grammatical roles and ask if the
structural map already points toward the right atom. A separate
control learns the difference directly from labeled structural pairs.

## Technical Details & Receipts

**HYPOTHESIS · M2D-L7**. Prospective score lock following a structure
inventory, selection, vocabulary availability check and Lean derivation.
No retrieval or assignment scores inspected. All measurements will
remain **PRELIMINARY / EXPLORATORY**. No LLM, model intervention, new
language fitting or new molecular anchor solve.

### Held-out panel

From four million [PubChem records](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC)
use only identifiers and structures. Search for a literal one-symbol
change among F, Cl and Br. Require a single terminal halogen on an
aromatic carbon, one connected neutral structure, 6–50 heavy atoms,
a shared multiring Murcko scaffold and ECFP4 Tanimoto ≥0.60. Check
the graph including stereo by converting the second back into the
first. Check elemental composition and exact mass independently.
This search misses structures written with different atom traversals.

Exclude the prior connectivity keys and multiring scaffolds through
L6, including the unscored L6 Wikipedia candidates in its pairs file.
Take one comparison per scaffold in deterministic hash order. Balance
the three substitutions at the smallest available count capped at
320. The first fifth, rounded down, supplies only the direct structure
control. Each contrast has 60 calibration and 241 test pairs. No new
pairs enter the language fit. The 723 test pairs are the analysis
units. Separate scaffolds can have shared structural motifs.

The molecular source is the existing 100,000-anchor graph. Freeze
the 512D finite 12-step anchor solution, which missed tolerance.
Use 25-edge insertion and 8 adaptive CLR updates with fixed-edge
control. Circular fingerprints, MACCS and calculated descriptors
including QED can encode elemental differences. The measured change
is a halogen substitution. Its correlated mass, size, polarity and
other properties are free to vary. The selector sees the graphs.
The scoring map sees only molecular coordinates.

### Questions and readers

For A and B use full element names, then symbols as a diagnostic.
Build opposing answers for each pair, exchanging A and B.

* The molecule contains A and lacks B.
* The molecule lacks B and contains A.

Check token multisets in both orders. Each candidate has the same
words, length and term frequencies as its rival. Whole-sentence
weighted sums must tie under the [Lean result](lean/README.md)
given the stated premises. Test this in the actual scoring path.

For the main test provide the grammatical roles explicitly. Represent
each named element by the projected text vector of “The molecule
contains A.” Subtract the vector for the absent element. Score
by inner product with the mapped structure. Reversing the clauses
must leave the score unchanged, while using first mention as
present must flip the margin. This is a supplied parser. It makes
the ranking equivalent to the simpler choice between the two
affirmative descriptions. Do not count either order as replication.
The descriptions are constructed probes, not independently
authored passages. A control using symbols tests sensitivity to
the tokenization of the single element label.

Use the locked L6 maps, two disjoint 100M-token draws each of
chemistry, broader science and chemistry with shuffled word order.
Width 4,096, fixed common support, the L4 weights and weighted token
counts control. Fit the existing centered 128-axis PCA and orthogonal
map with reflections on the same 4,096 English description pairs as
L6. Keep the full centered text norm. Repeat with 4,096 historical
systematic names as a separate diagnostic. No answer text selects
coordinates, projections, directions or signs. The candidates are a
fixed choice set. The two queries can be exchanged without altering
their independent scores.

### Decisions

1. Primary endpoint is the fraction of structure pairs assigned to
   their correct two descriptions. Compare the sum of correct scores
   against the crossed sum. Allow half credit for a margin of absolute
   value ≤1e−10. This cancels any preference for a given answer shared
   by both queries. Also report independent single-query accuracy,
   both right without forced matching, and per-element direction.
   An assignment can be right even if both structures prefer the
   same description.
2. Primary transfer uses English calibration, chemistry, full names,
   supplied roles and adaptive edges. Require both article draws
   above half and a 95% lower paired bootstrap limit above half.
   Require a positive difference against the fixed L6 reference
   shuffle in both draws with positive pooled lower limit. Also
   require a one-sided Monte Carlo p ≤.05 vs 999 refits permuting
   the reference labels, sharing each permutation across the two
   chemistry maps and all queries. The latter controls a lucky
   shared orientation, conditional on exchangeability under a
   complete correspondence null. It is the only primary p-value.
3. A chemistry advantage additionally requires positive differences
   in both draws and positive pooled lower limits against each of
   broader science, scrambled chemistry and weighted counts. Require
   separate positive lower limits for both single-query directions
   against half to claim independent identification in both directions.
   Inspection of symbols, systematic names, three substitutions or
   fixed edges cannot replace the primary. A universal substitution
   claim requires each contrast above half in both draws.
4. Report stratified percentile intervals from 9,999 paired resamples
   of test pairs within substitution, after averaging draws inside
   each pair. These condition on the maps, reference sample and three
   word contrasts. For planning only, 385 successes in 723 independent
   fair binary trials cross a one-sided .05 binomial cutoff. Power at
   .55 is .837. Within one group of 241, 134 successes give .452 power
   at .55. The full conjunction can have lower power. Similar motifs
   and shared readouts limit generalization beyond the tested panels.

Finally, for each substitution estimate the mean difference of raw
512D molecular coordinates across the 60 reserved pairs. Project
test differences onto this vector. Report adaptive and fixed versions.
This is a supervised, language-free positive control. Keep it separate
from the claim about historical text. No relabeling or reversing
of a poor direction after reading outcomes.
