# The same words can describe different molecules

## Story Emerging from the Data

Consider two sentences.

> The molecule contains fluorine and lacks chlorine.
>
> The molecule contains chlorine and lacks fluorine.

Every word is the same. The difference is which atom is present.
Our earlier reader adds up the contributions of words. Both sentences
therefore occupy the same point. No rotation of that point can tell
the answers apart.

We gave the reader the missing grammatical distinction and asked
whether the structure could now choose the right sentence. With
ordinary English descriptions as examples, the answer was still
no. Yet when we showed another reader labeled examples of the
structural change itself, it recovered almost every pairing.

The result changed again when we aligned structures with systematic
chemical names. The map now matched most pairs. When we exchanged
the spellings for the two atoms in the reference names, many correct
assignments reversed. The words we used to establish the correspondence
could change which fact the system attributed to a structure.

This helps explain why a molecule can find a description of its
family and still lose to a close relative. The structure can carry
a distinction that the language examples fail to make useful.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L7.** A follow-up to the
[change-of-source study](AUTHOR_TRANSFER.md). The experiment concerns
retrieval and pair assignment. It uses no LLM and sits outside the
locked language-model intervention evidence.

![Pair assignments, atom contrasts and changes to the reference names](../../../results/molecular_2d_minimal_pairs/assignment.png)

**Figure.** A compares readers. A forced assignment gives each
description to one structure. B separates the three substitutions.
C changes reference text on the same systematic reference structures.
Intervals are paired 95% bootstrap intervals conditional on the
maps and samples. [Print figure](../../../results/molecular_2d_minimal_pairs/assignment.pdf)
· [Inspect independent choices](../../../results/molecular_2d_minimal_pairs/comparison.html).

### Three claims with different evidence

**The molecular coordinates retain a useful difference.** For each
substitution we averaged the coordinate changes in 60 labeled
reference pairs. We then asked which ordering of a test pair
pointed along that average. The answer was correct on 722 of 723
pairs, versus 721 with fixed edges. These are supervised comparisons
on known alternatives. The identity of the changed atom also orders
molecular mass perfectly. These results cannot tell us which of its
correlates the map uses.

**The primary language transfer failed.** The orthogonal map fitted
on 4,096 ordinary descriptions gave 47.16% correct assignments
[44.05, 50.35] against 50% guessing. Of 999 shuffled reference fits,
713 equaled or exceeded the result. Judged independently, the
structures chose correctly 50.59% of the time and both were right
in only 5.33% of pairs. The direct labeled readout still reached
86.86% after projecting into the molecular coordinates used by the
English fit. This last localization check was post hoc.

**Systematic names gave a useful, vocabulary-sensitive correspondence.**
Using 4,096 systematic reference names, the chemistry maps reached
74.34% assignment. Independent choice reached 57.26% and both were
right for 16.18% of pairs. Broader science reached 81.54% assignment
and weighted token counts reached 72.48%. The systematic reference
structures belong to the molecular anchor graph. The English
reference structures are inserted queries. The two sets are disjoint,
so the difference between their scores cannot isolate writing style.

In a post hoc intervention, we kept the systematic structures fixed.
We exchanged the relevant spellings among fluoro, chloro and bromo
in the reference names and refitted the alignment. Each comparison
had its own swap. Assignment fell to 15.28% [13.00, 17.57]. Across
the two article draws, 873 assignments changed from right to wrong
and 19 from wrong to right. Using a common spelling instead yielded
35.92%, averaging the three replacement choices. Below-chance
performance means the edits also introduced bias. This intervention
shows dependence on reference wording. It does not establish a
general understanding of chemical composition.

### Design and scope

We found 903 different multiring scaffolds with verified pairs of
[PubChem structures](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data).
Each pair differs at one terminal halogen. We reserved 180 pairs
for the structural control and held out 241 per substitution.
The structure-only query uses the previous 512D molecular map,
100,000 anchors and 8 adaptive query steps. The original anchor
solve missed its convergence target. Chemistry, broader science
and shuffled chemistry each use two 100M-token article draws with
4,096D language maps. We fitted 128-axis projections on references
alone and allowed reflections. Each bootstrap resampled complete
pairs within substitution after averaging the article draws.

**PROVEN (Lean 4)** · With fixed additive token contributions,
swapping the two atom names in these templates preserves the pooled
vector. All downstream scores must tie given that vector and the
same query. The runtime checked the actual token multisets. The
reader supplied with grammatical roles instead subtracts the absent
element's affirmative description vector from the present one's.
Its ranking is equivalent to choosing between two positive statements.
The reader receives the roles explicitly. The experiment tests neither
learning negation nor generating a description from scratch.

[Protocol](../../../experiments/molecular_2d_minimal_pairs/PROTOCOL.md)
· [Formal scope](../../../experiments/molecular_2d_minimal_pairs/lean/README.md)
· [Full results](../../../experiments/molecular_2d_minimal_pairs/README.md)
· [Replay](../../../experiments/molecular_2d_minimal_pairs/REPLAY.md)
· [Receipts](../../../results/molecular_2d_minimal_pairs/receipts.sha256)
