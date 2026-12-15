# I5J · What does descriptor subtraction remove?

## Story Emerging from the Data

**PROVEN (Lean 4)** · An exact least-squares projection removes the fitted descriptor component from each coordinate on the reference molecules. The residual there is orthogonal to every descriptor column, including the intercept. On new molecules, the same fitted subtraction can leave a residual entirely explained by descriptors if their relationship to the coordinate changes.

## Reference projection

**PROVEN (Lean 4)** · In [DescriptorResidual.lean](DescriptorResidual.lean), let X and T be the reference and held-out design matrices. Their columns use the same descriptor definitions and a constant for the intercept. Let x and z be the corresponding values of one molecular coordinate. L is a fixed linear coefficient fit on reference rows alone. The fitted terms are XLx and TLx. We assume XLX = X, so any descriptor prediction on the references can be fitted exactly. Dependent descriptor columns are allowed.

- `projection_kills_residual` proves P(x − Px) = 0 for an idempotent P.
- `reference_residual_projected_zero` specializes this to P = XL.
- `reference_residual_orthogonal` adds the symmetry of P and proves the inner product of x − XLx with Xb vanishes for every b.
- `reference_residual_invariant` proves that adding Xb to x leaves the reference residual unchanged.

## Held-out limits

**PROVEN (Lean 4)** · `held_residual_invariant_iff` shows exactly when adding Xb and Tb to the two samples leaves the held-out residual z − TLx unchanged for every b. Each coefficient direction invisible on the references must remain invisible on the held-out design, or ker X ⊆ ker T. This holds in particular when X has full column rank. It does not imply that the test residual is orthogonal to the columns of T.

**PROVEN (Lean 4)** · `held_residual_coefficient_drift` makes the distinction concrete. Suppose the kernel condition holds, the reference coordinate is Xb and the test coordinate is Tc. The reference residual is zero while the test residual equals T(c − b). For example, doubling a descriptor slope on the test set can leave the entire original descriptor contribution in the residual.

**Scope** · The results apply before row normalization, pair normalization or any other nonlinear transformation. They do not certify numerical tolerances, empirical transfer, statistical independence or removal of nonlinear descriptor effects.

## Replay

From the Platonic Manifolds root run `python3 -B experiments/molecular_2d_hydration_residual/lean/check.py`. The [checker](check.py) verifies the [receipt](receipt.json) against the pinned Foundation revision, prebuilt mathlib and the transitive axiom dependencies of all six theorems. Use `--foundation` for another local checkout of that revision.

## Removing the entire fitted span

**PROVEN (Lean 4)** · [FeatureProjection.lean](FeatureProjection.lean) covers a different subtraction in [the perpendicular control](../measure.py). Here x is one 512D molecule row centered using the reference mean. P is the fixed orthogonal projection in feature space onto the retained span of the descriptor slope vectors. The intercept is handled by centering. Each residual is x − Px, even for a molecule whose descriptors would give a large extrapolated prediction.

- `feature_residual_shift` proves that adding Pu for any u leaves this residual unchanged. Only P² = P is needed for this statement.
- `feature_residual_partition` adds symmetry of P and proves ‖x‖² = ‖Px‖² + ‖x − Px‖².
- `feature_residual_norm_sq_le` bounds the squared length of every residual by that of its centered input.
- `feature_residual_dist_sq_le` applies the bound to differences. The squared distance between any two rows cannot grow.

**Scope** · The projector and reference mean must be fixed when comparing inputs. The distance bound applies before nonlinear normalization. Removing an entire span may discard other information in those directions. The bound gives no guarantee about descriptor dependence in other directions or improved assignment accuracy.

Replay these four theorems separately with `python3 -B experiments/molecular_2d_hydration_residual/lean/check_feature.py`. The [feature receipt](feature_receipt.json) uses the same Foundation pin and axiom checks.
