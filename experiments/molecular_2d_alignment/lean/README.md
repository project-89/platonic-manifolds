# Composing structure, text and model coordinates

## Story Emerging from the Data

**PROVEN (Lean 4)** · To guarantee a correct match using these bounds,
we need to check both alignment steps against the separation between
targets. For a pair of molecules, errors common to both cancel.
The error in their **difference** can suffice to certify the match.

[Rotation.lean](Rotation.lean) takes coordinates after projection. Let
`A` send chemistry to ZeroNN text and `B` send text to a frozen model
layer. Both are real linear isometries with inverses, including possible
reflections. Fit the same intermediate representation for both legs,
including the centering, PCA axes, width and normalization. Independently
refitting different text charts can invalidate direct composition.

- **`text_frame_cancels`** · Applying an orthogonal basis change at the
  output of `A` and its inverse at the input of `B` leaves the result
  unchanged.
- **`rotation_transfer`** · For any query or difference, the error
  `‖B(Ax)-y‖` is at most `e = ‖Ax-z‖ + ‖Bz-y‖` for text vector `z`.
- **`rotation_retrieval`** · A rival farther than `2e` from the correct
  target loses by distance. Checking every rival suffices for rank one.
  Distance and cosine rankings agree for unit vectors.
- **`rotation_match`** · Apply the error budget to the differences
  `x₁-x₂, z₁-z₂, y₁-y₂`. If `e < ‖y₁-y₂‖`, the sum of matched inner
  products strictly beats the swapped sum. This is sufficient only.

The [upstream check](../../molecular_2d_geometry/lean/upstream.json)
covers Foundation's matrix-level
`ZeroNNFrontier.cross_modal_procrustes_transfer_bound`. Here the bounds
are pointwise, with a decision criterion for the
[paired readout](../../molecular_2d_geometry/lean/Readout.lean).
These statements imply no empirical advantage for larger dimensions or
composed fits. They do not certify floating-point execution.

From the repository root run
`python3 -B experiments/molecular_2d_alignment/lean/check.py`.
The [checker](check.py) accepts `--foundation` for an existing prebuilt
checkout at the [receipt](receipt.json) pin. It reuses the M2D-02 axiom
allowlist and writes no files upstream.
