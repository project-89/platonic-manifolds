# Can the clocks choose a missing answer?

## Story Emerging from the Data

Suppose the clocks begin with their hands pointing in random directions. Their
connections change while they try to satisfy the visible products. Which starts
end with every hand pointing up? Which end with distinct turns? We can ask each
arrangement to pick a missing answer, including arrangements still in motion.

There is a shortcut here. Accounting for how often each possible answer appears
already solves the missing entry. The test illustrates how agreement and choice
can come apart. Even a perfect score here would leave discovery open.

## Technical Details & Receipts

**HYPOTHESIS · R-G1 secondary diagnostic.** No decision threshold or comparison
of populations. Run after symmetry checks. The main protocol governs receipt
preservation, simulation and replay. See [free.py](free.py).

**Inputs.** (Period, seed) pairs are (3, 94203), (5, 94205) and (6, 94206).
Each NumPy default_rng first permutes the map from anonymous site IDs to
residues, then permutes the visible rows. Use every unordered pair, including
squares and identity roles, with addition modulo the period as the product.
Reserve the single square of residue 1 before construction. Every other pair
appears once. The solver gets the signed incidence matrix. The shared-frame
choice reader gets only final phases and the two query IDs. Only the audit
and grader use the hidden key.

**Arms.** Use 64 independent unaugmented starts per table with every site
uniform on [−π, π). Each arm uses the same draws. No drive, repulsion or
distinguishability cue. Use the R-G1 flow and maintenance cost with r = 8.
Record every trajectory at times 0, 0.5, 2, 6 and 24. The initial strengths
are uniform across edges. The live arm starts at 1 with η = 1. The fixed
controls hold strengths at 1 or 2 with η = 0. These controls compare rates
at equal physical time. They cannot isolate selective adaptation. A further
live arm permutes visible outputs after drawing the starts, then minimizes
the number of label changes needed to forbid each row's original answer
using linear assignment. This preserves the unordered slot counts and input
pairs. As in the original table a result may equal an input. Shuffling can
break consistency and alter the ordered counts. It is a descriptive ablation.

**Readout.** Record the mean of cos(Bθ) over each arm's own visible equations
and starts at the final checkpoint, final mean and minimum strength, and the
smallest per-start capital change between consecutive checkpoints. Use all
draws including small strengths, unresolved endpoints and ties. At period n,
call the endpoint resolved at j if every site of hidden residue a is within
complex chord 1e−5 of exp(2πi ja/n), j in 0 through n−1. Use the original
characters even when grading the shuffled arm. Count coincidence at j = 0,
full order at gcd(j,n) = 1, shorter order for the other nonzero j, and the
rest as unresolved. This checks proximity at a fixed time, without asserting
convergence or a stationary bond state.

Separately rank every candidate c by cos(θₐ + θᵦ − θ_c) on the reserved pair.
A tie within 1e−9 of the maximum counts as a miss. Report hits, ties and
unique wrong answers over all 64 starts, plus hits from unresolved endpoints.

**ALGEBRAIC IDENTITY · Interpretation.** In the full table each result has
exactly n ordered representations. Count each visible off-diagonal row twice
and each square once. The sole deficit gives the missing answer. Also, adding
any exact character to the phases preserves every true product score. Under
uniform initialization and equivariant evolution this symmetry alone predicts
equal probabilities for the disjoint character neighborhoods, conditional on
reaching one. A large share of full cycles can therefore arise by multiplicity.
These descriptive counts cannot establish a preference for differentiation.
