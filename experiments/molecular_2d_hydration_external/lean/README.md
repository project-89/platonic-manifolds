# What can a ranking tell us?

## Story Emerging from the Data

Could a comparison that uses several wordings make exactly the same predictions as a simple rule that looks only at the molecule? Yes. Once the maps and wordings are fixed, we can combine them into a single scoring rule before we see any test molecule. Even a rule that looks different can give the same ordering if the extra information has no effect on the pairs we test. To learn what the words contribute, compare the rankings against simpler rules on fresh molecules.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [ContrastPullback.lean](ContrastPullback.lean) covers finite real matrices. For a molecular row vector $x$, route map $A_i$, fixed text contrast $c_i$ and fixed weight $w_i$, the identity is

$$\sum_i w_i \langle x A_i,c_i\rangle
=\left\langle x,\sum_i w_i A_i c_i\right\rangle.$$

- `contrast_pullback` gives this identity. Equal weights summing to one recover the mean over routes.
- `contrast_margin` compares the resulting direction with $a d + r$. If the residual $r$ is orthogonal to the tested difference $x-y$, the pair margin is exactly $a$ times the margin obtained using $d$ alone.
- `contrast_order` gives the same strict ordering whenever $a>0$. Ties follow from the margin identity.

The molecular coordinates may already include nonlinear transformations. The result concerns the subsequent linear scoring step. It presumes fixed contrasts, maps and weights across queries. It does not cover query-dependent normalization after projection, certify a numerical implementation, or establish the degree of agreement with any empirical comparator.

Run `python3 -B experiments/molecular_2d_hydration_external/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the prebuilt mathlib in the sibling Foundation checkout, with an optional `--foundation` override. It compares the source digest and transitive axiom dependencies with the [receipt](receipt.json).
