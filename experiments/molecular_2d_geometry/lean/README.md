# What the molecular geometry proofs establish

## Story Emerging from the Data

**PROVEN (Lean 4)** · The query update preserves exactly which neighbors
are connected. If a useful neighbor disappears at graph construction, this
law alone cannot restore its edge. A second obstruction occurs when a readout
keeps direction alone. It can erase a distinction carried entirely by vector
length. Neither result estimates how often that loss occurs in molecules.

**PROVEN (Lean 4)** · A sorted nonnegative spectrum determines a minimum
width for a chosen fraction of squared spectral weight. One conservative
sufficient width for 95% is the smaller of the full dimension and the
ceiling of five times the **spectral** participation ratio. Measured anchor
participation at a chosen width is a different quantity. Passing the
spectral test gives no prediction guarantee.

These are companion modules in Platonic Manifolds. They do not change the
Foundation registry. [Local kernel receipt](local.json) ·
[upstream dependency receipt](upstream.json) · [campaign](../../../docs/MOLECULAR_2D_ROADMAP.md)

[Extended Foundation and Core survey](survey/README.md) adds seven
ranking and spectral results against the Rung 2.4 checkout. The original
25 proofs and their pinned replay below remain unchanged.

## New results in namespace `Molecular2D`

| Module | PROVEN (Lean 4) under the indicated premises | How to use it |
|---|---|---|
| [Width](Width.lean) | For nonzero total mass, a unique first width crosses a fraction r in (0,1]. Positive common rescaling preserves coverage. For descending nonnegative values, the leading d maximize squared mass over coordinate subsets of size at most d. The discarded mass obeys the bound below. | Clip the training spectrum at zero and sort descending, retaining the leading mode. Inspect the actual spectrum for a tight cutoff. |
| [QueryLaw](QueryLaw.lean) | For nonnegative weights, unit rate, coordination 25 and step 1/8, any sequence of alignments in [−1,1] preserves positive support. In eight steps each edge remains between 0.547 and 1.506 times its initial value. Alignment at most 4/25 strictly shrinks a positive edge in one step. | The proof uses Foundation's Bessel law. Cosine feedback can change on every step. This does not imply convergence. |
| [QueryLaw](QueryLaw.lean) | For a finite simple graph, assignment of intact connected components to folds is equivalent to excluding every supplied risk edge across folds. | Check the graph contains **all** forbidden pairs. Chemistry, extraction and floating-point threshold tests are outside the theorem. |
| [Readout](Readout.lean) | In a real inner-product space the assignment margin equals the inner product of two within-pair differences. Common offsets within each side cancel. A common orthogonal change of coordinates preserves the margin. Norm error bounds protect strict assignments and top-set membership. | Compare signs after projecting into one chart. Exact ties and data-dependent refitting require separate treatment. |
| [Readout](Readout.lean) | For distinct positive multiples of one nonzero vector a strict self-match becomes a tie for **any** common function of normalized direction alone. | Track radial diagnostics before projection. This is an existence result, not a claim that a specific query loses its label. |

### The width certificate

Write v for the clipped spectrum, T for the sum of its entries, M for
their sum of squares, and E for the squared mass discarded beyond d.
At a separating eigenvalue a, each discarded square is at most a times
its entry, and the head has trace at least d a. Thus E ≤ a(T − d a).
Completing the square yields **4 d E ≤ T²**. For positive total mass and
d > 0, E/M ≤ PR/(4d), where PR = T²/M. Consequently d ≥ 5 PR suffices
for E/M ≤ 1/20. Keeping all n modes also suffices if this exceeds n.
The formal steps are `tail_bound`, `five_pr_sufficient` and `prefix_full`.
The result concerns eigenmode subsets of a supplied spectrum. It does not
assert a finite-dimensional unit-row optimizer achieves this mass.

**PRELIMINARY / EXPLORATORY** · In the [M2D-01 spectra](../../../results/molecular_2d_scaling/spectrum.json)
the median sufficient width from this inequality for 768 structures was
606. The median actual first crossing was 106. This is a safety bound,
far too loose to use as a point estimate. The 95% threshold is an empirical
choice to test prospectively.

## What was checked upstream

[Upstream.lean](Upstream.lean) imports 28 Foundation declarations,
including all seven from the [follow-up brief](../../../docs/PLATONIC_FOLLOW_UPS.md#what-lean-establishes).
The check compares reported axioms and registered proof status with
`generated/registry.yaml` at Foundation
`6c11e65e3b7e018e47bd25559e6f657146140a76`. It covers spectral PR,
water filling, truncation, trace relaxation, Burg, fixed operators, exact
alignment, anchor identifiability, query equilibrium, Tanimoto, twin rows,
permutation-test premises and the three pre-existing EEG references.
The Bessel inequalities used directly in QueryLaw also have their
transitive dependencies checked through those new proofs.

A separate import checks 35 Core declarations on `research/organism-bridge`
at `fe6cf40cce1350e2a32bbe45a7728be5f73e0b25`, against Core's own Foundation
pin `43dc27a4ed687ed907223b62d27a88b3590e06dd`. The Core architecture and
source inventories cover all 35. The archived verification records for
Reflection, ChiralSurvival and ProbeSeparation additionally cover 23.
AnchorRecovery and HistoryAddress supply the other 12. The Core work
describes temporal histories, probes and margins under explicit premises.
A temporal lag field has no automatic interpretation as 2D stereochemistry.

## Replay

Use the three existing checkouts at those revisions with Lean
`v4.31.0-rc1`, populated Foundation Lake caches and Core's matching
`target/lean` dependencies. Supply paths explicitly if the worktrees have
other names. From the Platonic Manifolds root, run

```sh
d=experiments/molecular_2d_geometry/lean
python3 -B "$d/check_upstream.py" --foundation ../wt-foundation-rung23 \
  --core ../wt-organism-bridge --core-foundation ../foundation
python3 -B "$d/check_local.py" --foundation ../wt-foundation-rung23
```

The scripts check pinned Git sources, import previously compiled upstream
objects and run Lean's `#print axioms`. The local check elaborates all three
new source files with the kernel, including every theorem in each file.
Only `propext`, `Classical.choice` and `Quot.sound` are allowed. This is a
targeted dependency check with prebuilt libraries. It does not rebuild the
whole ecosystem or prove conformance of Python, BLAS or RDKit.
