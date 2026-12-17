# Same composition, different position

## Story Emerging from the Data

Last time, weighing the molecules would have solved the comparison.
Now we move the same atom around the same ring. Can we still read
the change in the molecular map? If so, can we choose the right
sentence about its position?

We will use exactly the same reference molecules twice. Once we give
the map their systematic names. Once we give it short sentences that
explicitly teach position. These are controlled descriptions generated
from the chemical graph. A success would show that an example can
teach the correspondence. It would leave open whether independent
writers convey it as reliably.

## Technical Details & Receipts

**HYPOTHESIS · M2D-L8.** Locked before measuring any positions. The
inventory and token-support checks precede this protocol. All empirical
results remain **PRELIMINARY / EXPLORATORY**. CPU only, no LLM features
or predictions. The primary concerns one fixed molecular representation
and two text calibrations. Preserve failed outcomes.

### Design

Take the first four [PubChem structure export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data)
shards used by L7 plus the next four with file size above 160 MB
(005, 006, 010, 012). Larger shards yielded more eligible names in
the initial inventory. Search the systematic names for one digit
2, 3 or 4 preceding a fluorophenyl, chlorophenyl or bromophenyl
fragment. Pair names differing only at that digit. Independently
verify an isolated benzene ring, a single other attachment and the
shortest distance from that attachment. The ortho, meta and para
sites correspond to ring distances 1, 2 and 3. Both members must
reduce to the same parent after deleting the halogen. Check relocation
in the forward direction by editing the bond and matching the second
canonical graph with recorded stereo, including symmetry-equivalent
choices. Require distinct connectivity keys, identical formula and
exact mass within 1e−9 Da, neutral single components, 10–50 heavy
atoms, ECFP4 similarity ≥.50 and a shared multiring Murcko scaffold.

Exclude historical keys and scaffolds through L7. In fixed hash order
choose one pair per scaffold. Balance the 2/3, 2/4 and 3/4 comparisons
at the smallest pool capped at 320 pairs each. Reserve the first
fifth of each (rounded down) for a direct structural control. At
least 60 pairs per comparison before reservation. Keep all test pairs.
The language reference set uses singletons from the same search,
one per new scaffold. Balance across position × element cells at the
smallest size capped at 455 per cell. Read position from the graph
as well as the name. These examples do not enter the direct control.

Use L7's existing finite 512D state of 100,000 molecular anchors.
The 12-step solve missed its force tolerance. Each reference and
query uses insertion on 25 anchor neighbors with 8 adaptive CLR
steps and a fixed-edge query baseline. No query-query edges.
Fingerprint keys and calculated descriptors including QED may carry
position-dependent signals. Only the inserted vectors and candidate
alternatives reach the readout. The halogen itself is unchanged.

### Stop rule and power

First, test if position is recoverable. Average the raw molecular
difference vectors of the reserved pairs separately per comparison.
Use the inner product with each held-out difference. Require all
three assignment rates above half and a pooled paired 95% lower
limit above half. If this fails, stop before testing language.
Keep fixed-edge and mass/formula controls separate. Under exact
equality any scorer seeing only that shared input must tie by
[the Lean result](lean/README.md). The runtime checks the formula
and bounds numeric rounding. The structural control uses labels.

Unit of analysis is a test pair. For planning, use the exact one-sided
.05 binomial cutoff and power under .55 and .60 for the selected
sample size before looking at scores. At the design cap, 768 pairs
give at least 85% power at .55. This idealized calculation assumes
independent pairs and no ties. The conjunctions below are stricter.
All 95% intervals are conditional percentile intervals, 9,999
resamples of whole pairs within comparison, averaging draws inside
the pair first. Half credit at absolute margin ≤1e−10. Resampling
does not represent all possible scaffolds, facts or maps.

### Transfer

Use the two disjoint 100M-token chemistry article draws from L6
at 4,096D with the L6 common vocabulary and token weights. Use
the same 32 reference-only molecular PCA axes for all language
conditions. Fit separate 32-axis text PCAs and orthogonal maps
with reflections. Keep full centered text norms as in L7. Use
the identical reference structures in identical order for both
systems, including their insertion status.

* **Primary** · Calibrate on graph-generated sentences with explicit
  ortho, meta or para and other composition facts. Ask for those
  position words in a different sentence. The reference positional
  label is overt supervision.
* **Secondary** · Calibrate on the original systematic names, ask
  for the digits. Also report both cross-vocabulary combinations.
  The secondary cells cannot replace the primary.
* **Roles** · Each question offers two positions. Reverse the
  assignment of present and absent without changing the token bag.
  The reader is explicitly given these roles. Use the projected
  vector for the affirmative sentence about the present position
  minus that for the alternative. Check both clause orders. Also
  run whole-sentence pooling, which should tie. These tests do not
  measure learning grammar.
* **Endpoints** · Assignment compares the sum of correct scores to
  the crossed sum. Independent choices allow the same description
  twice. Report each position within each comparison, the overall
  independent rate and the fraction with two strict wins. A claim
  of independent identification needs positive lower limits against
  half for both the lower and higher locant query, and point accuracy
  above half for all six comparison-by-direction cells.

Require both chemistry draws and the pooled lower limit above half,
and all three comparison point estimates above half in each draw.
Require a positive gain in both draws and a positive pooled lower
limit versus a locked shuffle of the reference text rows within
halogen. Use another 999 within-halogen calibration permutations,
each shared across draws and test pairs. Refit the rotation, holding
the training PCA fixed. Require a one-sided Monte Carlo p ≤.05 for
the primary aggregated assignment under exchangeable pairings within
halogen. This tests complete correspondence loss within halogen.
This is the only primary p-value.

Separately require positive gains in both draws and positive lower
limits against broader science, shuffled chemistry word order and
weighted counts for chemistry specificity. Show fixed query edges.
Compare the two matched calibrations on the same output vocabulary.

### Reference interventions

Before inspecting any language outcomes, specify two controls on
each matched reference set. Mask just the target position in each
reference, leaving other numbers alone. Then exchange the two sites
being tested throughout the references (three separate refits).
Keep the positional queries unchanged. Evaluate both outputs under
chemistry and counts. Report the targeted combination of swaps as
a diagnostic, never as one fitted model. The common mask may alter
tokenization and other correlations can remain. Report both gains
and losses without changing signs. No post hoc label realignment.
