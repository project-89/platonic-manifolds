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

### Results on new families

**PRELIMINARY / EXPLORATORY** · With 100M tokens per draw at 1,024D,
the chemistry atlas could attain only 0.5420 and 0.5419 mean cosine
on the full reference-centered unit directions. A perfect match would
give 1. Even a separate rotation for each text draw with access to all
answers missed the 0.90 benchmark used for close agreement in L3A.

| Geometry, averaged over draws | Full best | 128D fitted | 128D best | Retrieval cosine fitted | Retrieval cosine best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chemistry | 0.5420 | 0.1992 | 0.4407 | 0.1776 | 0.3839 |
| Broader science | 0.5560 | 0.1935 | 0.4456 | 0.1698 | 0.3837 |
| Shuffled chemistry | 0.5777 | 0.1941 | 0.4487 | 0.1663 | 0.3733 |
| Weighted counts | 0.6677 | 0.2267 | 0.4645 | 0.1333 | 0.2825 |

The full chemistry optimum decreased from 0.5730 to 0.5412 to 0.5318
at 10M, 100M and pooled 200M with a fixed vocabulary. The projected
optima were 0.4547, 0.4411 and 0.4379. These are different geometries.
The optimum depends on dimension, anisotropy and the finite sample.
Comparing best achievable cosines across spaces is descriptive.
All estimates concern these particular coordinates and centering choices.
Other projections, local maps and nonlinear relations remain open.

[Per-draw results](../../results/molecular_2d_literature/oracle/summary.json) ·
[Row scores and singular values](../../results/molecular_2d_literature/oracle/rows.npz) ·
[Square proof dependencies](../../results/molecular_2d_literature/procrustes.json) ·
[Replay](REPLAY.md)
