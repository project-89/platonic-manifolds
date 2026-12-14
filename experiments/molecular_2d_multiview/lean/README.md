# How strongly can a single structure agree with two descriptions?

## Story Emerging from the Data

**PROVEN (Lean 4)** · If two descriptions disagree about which molecules
are similar, there is a mathematical limit on how strongly one structural
profile can agree with both. Their mutual agreement alone does not set
the upper limit for either single comparison.

## Scope and bounds

**PROVEN (Lean 4)** · [Agreement.lean](Agreement.lean) takes three unit
vectors in the same real inner product space. Write $x$ for structure
and $y,z$ for the two descriptions. Let $a=\langle x,y\rangle$,
$b=\langle x,z\rangle$ and $c=\langle y,z\rangle$.

| Theorem | Consequence |
| --- | --- |
| `agreement_sum_sq` | $(a+b)^2 \le 2(1+c)$ |
| `agreement_mean_ceiling` | The absolute mean of $a,b$ is at most $\sqrt{(1+c)/2}$. |
| `agreement_difference_sq` | $(a-b)^2 \le 2(1-c)$ |
| `agreement_joint_target` | If $a,b \ge t \ge 0$, then $c \ge 2t^2-1$. |
| `agreement_residual_sq` | $(c-ab)^2 \le (1-a^2)(1-b^2)$ |

For instance, achieving at least 0.90 with both descriptions requires
them to agree by at least 0.62. This is a necessary condition. An
attainable score for molecular structure can be much lower.

For linear CKA, use the same ordered list of molecule pairs in each
view. Take the strict upper triangle of each symmetric U-centered Gram
with zero diagonal and divide by its nonzero Euclidean norm. Two such
profiles have inner product equal to the normalized full-matrix
Frobenius inner product, since both triangles contribute equally.
The underlying views can have different feature dimensions.

The unit-vector assumptions require care with residuals. Partialling
out wording and keeping the original scale can leave a profile shorter
than one. Recomputing unit directions changes that statistic. Likewise,
three comparisons from different subsets or different pair-specific
projections need not come from a common triple. The proof says nothing
about authorship, sample independence, numeric rounding or the empirical
size of the associations.

## Recheck

From the Platonic Manifolds root, run
`python3 -B experiments/molecular_2d_multiview/lean/check.py`.
For another prebuilt checkout of the pinned Foundation revision, pass
`--foundation` with the checkout directory. The [checker](check.py)
compares the source digest and transitive axiom lists with the archived
[receipt](receipt.json).
