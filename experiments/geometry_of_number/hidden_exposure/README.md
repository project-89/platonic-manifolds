# Can a hidden deletion look like a preference?

We asked whether a group’s share of the unseen rows predicts how often a fair draw will land in that group when a row is secretly missing. It does if every unseen row is equally likely to be missing after the draws so far. Each group then loses opportunities in proportion to its size. If the earlier draws make the missing row more likely to belong to a particular group, even a fair draw will visit that group less often than its size suggests. Check how the earlier draws change the odds of a deletion before interpreting a shortfall as avoidance.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X7 · Conditional null model.** [HiddenExposure.lean](HiddenExposure.lean) fixes an observed prefix and a finite set R of unseen rows, including the hidden deletion. Let B ⊆ R be a bin fixed by that prefix, n = |R| > 1, b = |B| and p(d) the posterior probability of deletion d ∈ R. Write q = ∑_{d∈B} p(d). Conditional on d, the next row is drawn uniformly from R excluding d.

    P(B) = ∑_{d∈R} p(d) |B ∖ {d}| / |R ∖ {d}| = (b − q) / (n − 1)
    P(B) − b/n = (b/n − q) / (n − 1)

`remaining` counts surviving rows. `posterior` and `correction` give the identities above. The algebra needs only normalized real weights. Their probability interpretation also requires nonnegativity. `unchanged_iff` shows P(B) = b/n exactly when q = b/n, allowing unequal weights within each group. `uniform` proves this for every bin when each p(d) = 1/n.

For example, if a bin holds 2 of 4 unseen rows and the missing row certainly belongs to it, a fair draw visits that bin with probability 1/3. With equal odds of deletion across the unseen rows the probability is 1/2.

A uniform prior before the walk alone cannot justify assuming a uniform posterior for an arbitrary weighted walk. The [path likelihood packet](../exception_likelihood/README.md) treats how observing a path changes its relative likelihood under different deletions. This proof takes the posterior as input. It does not establish the accuracy of an empirical estimator, a weighted next-step model or a result about observed preferences.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The Mode B [checker](check.py) verifies the pins, compiles the local proof and compares the hashes and axiom dependencies against the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/hidden_exposure/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/hidden_exposure/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `5a70e9dc3e4e2302f7358b890890391769ddba3905075d86f406916752c94689`
- Receipt SHA-256 `46d0b3303cf31e415ad12083a5fec4f4dc610229666632796b9639adbdc507b7`
