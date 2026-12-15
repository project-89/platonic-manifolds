# Program 4C · Native molecular atlas

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** The [atomic bridge](README.md) moved a
spectrum. Adding that spectrum after 2D settling [failed to improve
held-out retrieval](GEOMETRY.md). The printed name is identical through
a change of state, and a single snapshot can be shared by different
histories. Before asking how molecules align with language, we need an
observable that makes a lost distinction measurable.

## A hierarchy of testable claims

**HYPOTHESIS.** A molecular state may retain enough of its history to
predict a subsequent physical response. Given nuclei, charge, spin and
environment, distinguish electronic state P, geometry R, momenta, and
changing couplings K. For a history h define an observation X(h), a
retained trace L(h), a specified future drive u and an outcome Y(h,u).
A physical atlas relates states by their responses to the same probes.
Define the neighborhood rule before looking at probe outcomes. Compare
the transfer errors of X, (X,L) and simpler histories on unseen systems.
An advantage against X alone may reflect a missing velocity.

**PROVEN (Lean 4).** [NativeAtlas.lean](lean/NativeAtlas.lean) establishes
a necessary test. For one shared X and two real targets a and b, a common
prediction p has equal-weight squared loss

    (p − (a+b)/2)² + ((a−b)/2)².

Even a predictor given the pair mean pays the second term. Composing
arbitrarily many deterministic stages on exactly the same input preserves
its collisions. With different predictions p and q, the second term
becomes ((p−q)/2 − (a−b)/2)². Improvement requires the signed contrast to
cover any added mean error. An unrestricted exact two-view readout exists
for a nonempty target type iff the target is constant on every joint
observation fiber. These are statements about information available at
the readout. Neither locality, generalization nor a chemical law follows.
Run `sh experiments/molecular_3d_reconstructed/check_native_lean.sh` in
the leaf repository with the local Foundation Lean cache.

## Research sequence

1. **HYPOTHESIS · M3D-03.** Use the [locked path test](NATIVE_PROTOCOL.md).
   Reconstruct forward and backward finite-rate K from the LP096 drive.
   Let these variables define neighborhoods before ZeroNN settling.
   Predict a held-out electronic energy change. The missing traversal
   direction is deliberately hidden from a snapshot. These paths test an
   observation problem. They cannot establish causal control of nuclei.
2. **HYPOTHESIS · Independent physical test.** Withhold all configurations
   and related reactions of a system. Compare independent reference
   responses to a declared perturbation using identical visible geometry,
   velocities, spin, charge, drive and budget. Include history-free,
   last-step, direct electronic, permuted and restored controls. If K
   provides no benefit over those inputs, retire the incremental claim
   for that task. A path result alone cannot waive this gate.
3. **HYPOTHESIS · Composition.** Compare passing a settled state into a
   second encounter with resetting it, including a matched energy sink
   and explicit work for any renewed excitation. No product, selected
   bond or saddle may identify the answer. A coarse state must predict
   the next response within an independently fixed error tolerance
   across orientations and clocks. If it fails, preserve the omitted
   modes as an open issue. An energy budget and reciprocal forces would
   be prerequisites for a spontaneous assembly claim.
4. **HYPOTHESIS · Language.** Freeze a physically validated atlas first.
   Compare identity, property and process descriptions separately on
   disjoint molecular families, including same-name state changes. Check
   neighborhood agreement before paired rotations. Fit every basis and
   orientation on references only. Include matched spelling, token
   counts, shuffled correspondences, 2D and direct physical controls.
   If chemical response transfers while state-specific text fails,
   record a limit of the tested language observation. No global isometry,
   undiscovered chemistry or universal ascent law follows from retrieval.

Stages 2–4 need independent targets, explicit preregistrations and separate
authorization for major runs. The present work uses no names, language
vectors, new electronic calculations, inferred reactions or cloud resources.
It does not change the 2D program or the upstream physical model.
