# What the site-label shuffle can establish

## Story Emerging from the Data

Can repeated descriptions make the shuffle test more precise? A shared
mapping changes all of them together. Adding wording variants leaves
the same small set of possible mappings. The true mapping can rank
first and still have a substantial upper-tail probability. Report
the complete ranking and check whether the answer holds across writers.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [TextOnly.lean](TextOnly.lean) contains four
results in the `Molecular2D` namespace. The three position labels
are indexed by `Fin 3`. A single permutation changes the correspondence
between labels and descriptions across all observations.

* `textOnly_maps` counts 6 permutations.
* `textOnly_tail` bounds the inclusive global upper tail below by
  1/6. Any real-valued score of the identity equals itself, so at
  least one permutation reaches it. This bound also applies when the
  score aggregates several phrasings or article draws.
* `textOnly_mean` gives a mean of 1/2 across the six permutations for
  a fixed query comparing two descriptions. Each permutation has a
  counterpart exchanging their roles. A score difference above ε earns
  1, below −ε earns 0, and otherwise earns 1/2, with ε ≥ 0. The same
  mean follows for an equally weighted average of such comparisons.
* `textOnly_contrast` equates the correct-minus-crossed assignment
  margin to a difference of row contrasts of the site score table.

These results concern exact score arithmetic. They establish neither
exchangeability of the real labels nor empirical language transfer.
The chance identity requires a fixed score function whose candidate
indices are permuted. Refitting a score function after each shuffle
would need a separate argument.

Replay from the leaf repository using prebuilt sibling Foundation
Mathlib with `python3 -B experiments/molecular_2d_text_only/lean/check.py`.
The [checker](check.py) verifies the kernel result, transitive axiom
dependencies, toolchain, Mathlib revision and source digest against
the archived [receipt](receipt.json).
