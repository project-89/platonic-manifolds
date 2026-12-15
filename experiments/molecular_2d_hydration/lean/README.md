# What can transfer across two phrasings?

## Story Emerging from the Data

**PROVEN (Lean 4)** · When the prediction and both candidates move together under a linear isometry, every signed score stays the same. Even an arbitrary permutation of orthonormal labels preserves their entire table of contrast inner products. A test that keeps the prediction fixed and replaces only the wording asks an additional question. Does the new contrast have any component along the original reference directions?

## The span condition

**PROVEN (Lean 4)** · In [Phrasing.lean](Phrasing.lean), the margin for prediction p and two final target vectors a and b is

    M(p,a,b) = ⟨p, a − b⟩.

The prediction can also be the difference of two mapped queries. Let A be a set of reference contrast vectors and c − d the new contrast. The theorem `phrasing_span_iff` gives

    M(p,c,d) = 0 for every p in span(A)
        ⇔ ⟨u, c − d⟩ = 0 for every u in A.

For a prediction in that span, any nonzero margin therefore requires some nonorthogonal reference contrast (`phrasing_witness`). A negative margin supplies the same witness as a positive one. A shared direction can come from vocabulary, syntax or other correlations. It need not be specific to the property.

**PROVEN (Lean 4)** · `phrasing_shift` also gives the exact change when only the targets change,

    M(p,c,d) − M(p,a,b) = M(p,c − a,d − b).

The joint transformation and orthonormal label results are `phrasing_isometry` and `phrasing_code_permutation`. All five statements concern the final vectors used in scoring. Applying the span result to a numerical fit requires checking that its output lies in the specified span. Adding a component outside that span can invalidate the tie. These proofs make no assertion about the implementation of a fitting algorithm, experimental accuracy or the cause of a measured correspondence.

## Replay

From the Platonic Manifolds root run `python3 -B experiments/molecular_2d_hydration/lean/check.py`. The [checker](check.py) reads prebuilt dependencies from the Foundation revision in the [receipt](receipt.json). Pass `--foundation` for another checkout of that revision. It checks the source digest and the transitive axiom dependencies of each declaration.
