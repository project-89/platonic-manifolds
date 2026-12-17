# Can a correct pairing hide a wrong answer?

## Story Emerging from the Data

Moving an atom can change a molecule while leaving the formula and
mass unchanged. A reader given only those shared facts has no way
to choose which description belongs to which molecule. It can still
favor one description for both.

Even a reader with structural information can favor the same answer
twice. If it favors that answer more strongly for the right molecule,
it can correctly assign the pair while failing to identify the other
molecule on its own. Report both individual choices alongside the
pair assignment.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Positions.lean](Positions.lean) checks four
conditional measurement statements in the namespace `Molecular2D`.
Molecules x and y have correct answers a and b respectively. Write
xa for the score of a on x, and similarly for the other entries.
The forced margin is (xa − xb) + (yb − ya). A strict win requires
a margin above the common nonnegative threshold ε.

* `position_formula_mass_tie` gives zero forced margin when formula
  and mass are equal and the same deterministic scorer takes only
  these molecular inputs and the candidate text. The texts may differ.
* `position_shared_preference` shows that adding one bias to column a
  and another to column b leaves the forced margin unchanged. The
  biases must be shared across both queries. They may alter individual
  choices.
* `position_both_imply_pair` proves that two independent strict wins
  suffice for a strict paired win.
* `position_pair_without_both` gives an explicit counterexample to
  the converse for 0 ≤ ε < 1. Scores (1, −1) and (½, −½) make both
  queries favor a. Individual true-minus-rival margins are 2 and −1,
  so the assignment margin is 1.

The equalities are exact over real numbers. Approximate equality
of floating-point masses alone is insufficient for an arbitrary
scorer. The [graph checks](../verify_pairs.py), choice of atom
positions, feature construction, software behavior and observed
performance are outside these proofs.

### Replay

From the Platonic Manifolds repository, run

~~~sh
python3 -B experiments/molecular_2d_positions/lean/check.py
~~~

The [checker](check.py) uses prebuilt Mathlib in the sibling
Foundation checkout. Pass `--foundation` for a different prebuilt
checkout. It rechecks the source and compares the toolchain, Mathlib
revision, source hash and transitive axiom dependencies with the
[receipt](receipt.json). Verification used Lean 4.31.0-rc1 with
only `propext`, `Classical.choice` and `Quot.sound` reported.
