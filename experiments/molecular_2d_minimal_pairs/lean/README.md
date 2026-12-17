# What does the halogen sentence retain?

## Story Emerging from the Data

Changing which atom is present can reverse the meaning of a sentence
while leaving every word in it unchanged. Adding up the same weighted
word contributions gives the same answer for either meaning. No later
rotation can recover which atom was present from that sum alone.

A reader given the roles “contains” and “lacks” can keep the distinction
when the clauses change places. A reader that always takes the first
atom as present reverses its preference. The experiment must still test
whether the molecular scores point to the correct atom.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Clauses.lean](Clauses.lean) checks the M2D-L7
templates “The molecule contains A and lacks B.” and “The molecule
lacks B and contains A.” Each has a rival with A and B exchanged.
Each phrase, including a possibly multi-token atom, contributes a
fixed sum in an additive commutative group. Common tokens can be
grouped. The scorer receives only the molecular query and the pooled
candidate and can include arbitrary subsequent processing.

* `halogen_pool_tie` proves equal scores for the rival candidates,
  even if the two clause orders are chosen independently.
* `halogen_pool_margin` proves zero total correct-minus-swapped score
  across the two queries.
* `halogen_role_order` proves that a present-minus-absent encoding
  with supplied roles preserves the assignment margin when the
  clauses reverse. Each answer vector itself is unchanged.
* `halogen_position_flip` proves that first-minus-second encoding
  negates the assignment margin on reversal. Zero stays zero.

The premises require fixed contributions for the same tokens in both
positions. Actual tokenization, role assignment, finite precision,
empirical success and the molecular map are outside the proof.
The result for supplied roles makes no claim of learning negation.

### Verification

From the Platonic Manifolds repository, run

~~~sh
python3 -B experiments/molecular_2d_minimal_pairs/lean/check.py
~~~

The [checker](check.py) reads the existing prebuilt Mathlib tree
under the sibling Foundation checkout. Use `--foundation` to select
another prebuilt checkout. It runs Lean on the source, checks the
transitive axioms of all four declarations and compares the result
with the saved [receipt](receipt.json). Both initial verification
and receipt replay passed on Lean 4.31.0-rc1. The only dependencies
reported were `propext`, `Classical.choice` and `Quot.sound`.
