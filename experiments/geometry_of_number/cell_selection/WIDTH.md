# How much room does the wave need?

The clock can recognize waves that follow the gentle pattern and waves that follow the opposing one. Can a single field of unit quaternions contain an exact mixture? There is a restriction from keeping every site's arrow the same length. A full mixture needs enough coordinates to give each pattern its own perpendicular directions. The ordinary quaternion has room for either family separately.

This is an exact statement. It leaves the approximate mixing test open, along with mixtures across several independent runs.

## Technical Details & Receipts

**ALGEBRAIC IDENTITY · Finite graph step.** Let U=X+φY and V=X+(1−φ)Y be the 120×4 radius-two coordinates from the [exact construction](../cell_reference/README.md). Every field with its columns inside W has the form Q=UB+VC, where B and C are 4×d real matrices. Write Z=[U V] and H=[B; C][B; C]ᵀ, using vertical stacking. The unit constraint becomes

    diag(Z H Zᵀ) = 1.

The domain of this linear map is the 36-dimensional space of real symmetric 8×8 matrices. Its rank equals that of the 36 coordinate products of columns of [X Y]. Indeed, [U V] is an invertible change of that basis and off-diagonal products differ only by a nonzero factor of two. [width.py](width.py) verifies rank 35 modulo 101, so a nonzero 35-row minor also exists over the reals. Because every row of U and of V has squared length 4, the block diagonal matrix diag(I₄,−I₄) is in the kernel. Thus the real rank is exactly 35. This is an integer calculation and linear algebra argument outside Lean.

**ALGEBRAIC IDENTITY.** One solution is diag(I₄/4,0). All others differ by a multiple of that sole kernel direction. Consequently

    BBᵀ = m I₄,    CCᵀ = n I₄,    BCᵀ = 0,    m+n = 1/4.

Both coefficients are nonnegative. When both are positive, the eight rows of the stacked matrix are nonzero and pairwise perpendicular. That requires d ≥ 8. Conversely Q = [√m U, √n V] attains a mixture with exactly eight columns. This construct uses the answer key. It proves representability only.

For d=4, one coefficient is zero and its corresponding matrix vanishes. The other matrix is an orthogonal change of basis scaled by one half. In particular an exact single-branch hit means that the field recovered one whole coordinate frame up to an orthogonal transformation. Finite tolerances do not license this exact conclusion.

### Replay

Run from the Platonic Manifolds root. The exact obstruction was raised during the [pre-run review](REVIEW.md). This small certificate is a separate verification and does not enter the simulation or its criteria.

```sh
python3 -B -m experiments.geometry_of_number.cell_selection.width
```

**PROVEN (Lean 4) under the displayed Gram hypotheses.** The [rank argument](../cell_width/README.md) checks the lower bound and the vanishing branch with the kernel. The proof assumes the Gram identities. The modular rank computation and the constant-radius derivation above supply them outside Lean.
