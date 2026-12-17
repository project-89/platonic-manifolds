# Why a correct pairing can hide an individual mistake

## Story Emerging from the Data

Could the reader match the descriptions correctly while giving both
molecules the same answer? Yes. It can favor that answer more strongly
for the molecule it actually describes. Scoring each molecule separately
then gives exactly half credit. To tell whether an unfamiliar wording
helps, check how often both choices are right and how often both are
wrong.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Wording.lean](Wording.lean) reasons about a
single pair of isomers with opposite correct answers. A margin is the
correct score minus its rival. Credit is 1 above ε, 0 below −ε, and
½ otherwise, for ε ≥ 0.

* `wording_balance` gives (u + v)/2 − ½ = (uv − (1 − u)(1 − v))/2
  for individual credits u and v. It survives any common weighted
  average of pairs with weights summing to 1. With ties, both
  products count fractional credit and can differ from strict joint
  win and loss indicators.
* `wording_same_choice` gives exactly ½ individual accuracy when
  the same candidate wins strictly for both molecules.
* `wording_pair_win_half` exhibits margins 2(ε + 1) and −(ε + 1).
  The forced assignment wins strictly at every nonnegative ε and
  the individual accuracy is ½.
* `wording_projection_tie` requires exact equality on every supplied
  normalized text coordinate. It implies a tie for each molecule
  for any scorer using only those coordinates and the query.
  Missing vocabulary alone does not establish that premise.

These conditional statements cover score arithmetic. The empirical
margins, floating-point operations and performance under new wording
are separate measurements.

From the leaf repository with the prebuilt sibling Foundation checkout,
run `python3 -B experiments/molecular_2d_wording/lean/check.py`.
The [checker](check.py) compares the source digest, toolchain,
Mathlib revision and transitive axiom dependencies with the
[receipt](receipt.json).
