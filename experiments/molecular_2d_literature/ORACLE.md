# If we knew all the answers, could we rotate the maps into one another?

## Story Emerging from the Data

Getting the right description onto a shortlist is useful. A claim
that the shapes themselves coincide asks much more. We can give a
rotation the answer to every question and ask how well it could
possibly match the directions. Even a perfect result in that exercise
would need a separate test on unseen structures.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Secondary diagnostic added after the
[retrieval lock](PROTOCOL.md), before reading the new article scores.
It does not modify any retrieval decision. Extend the
[L3A diagnostic](../molecular_2d_subspace/ORACLE.md) to the two fresh
panels jointly. Use all 512 test answers to optimize one map for each
geometry. Report each draw separately for the 1,024D primary and
fixed-vocabulary text ladder. Retain these distinctions.

* **Full directions.** Center the 512D molecular vectors and original
  pooled text vectors on their respective reference means and normalize
  rows. Allow a linear isometric embedding of the smaller space into
  the larger. The count baseline has a wider target space.
* **Projected directions.** Center and project as in the locked readout.
  Normalize both sets of 128D coordinates. Compare the fitted rotation
  to the best possible test-only one. This is the closest analogue to
  L3A, which used different subspaces, panel sizes and width.
* **Scoring objective.** Keep the text projection divided by the *full*
  centered text norm, exactly as for retrieval. Check its paired cosines
  against the original raw rows. Compare their mean with the maximum
  over orthogonal maps, without renormalizing the text projection.
  This limit on a mean cosine imposes no particular Top-10 accuracy.

**ALGEBRAIC IDENTITY** · Write the cross-product of paired rows as
XᵀY = U diag(s) Vᵀ. For a row isometry Q, mean agreement is
tr(QᵀXᵀY)/n. Each corresponding column of U after the isometry
has dot product at most one with its partner in V. Therefore the
sum of singular values divided by n is the maximum, attained by UVᵀ.
Reflections are allowed. For two sets of unit directions, a maximum
of c implies minimum RMS distance √(2−2c). Padding the smaller
space with zeros also reduces the rectangular problem to a square
one. The code checks attainment against row scores in floating point.

**PROVEN (Lean 4)** · Foundation's PlatonicProcrustes supplies the
square trace inequality, attainment, real SVD and orthogonal optimum.
[Panel.lean](../molecular_2d_subspace/lean/README.md) supplies angle
preservation and the unit-row distance identity. The numerical
pipeline, rectangular reduction, data and empirical interpretation
are outside these proofs.
