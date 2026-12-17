# Checking the evidence for *When Numbers Are Words*

Start with the saved dictionary and the anonymous multiplication tables. The paper check reconstructs the measured comparisons and tests how much the answer changes when English words keep their positions. It also checks the mathematical sources separately, so a reader can distinguish a mathematical guarantee from a result that depends on this particular text archive.

## Technical Details & Receipts

### Numerical replay

**PRELIMINARY / EXPLORATORY.** From the Platonic Manifolds root, run the following offline. The [checker](reproduce.py) reads the [original empirical archive](../../../results/geometry_of_number/receipts.sha256). It imports no study code. It verifies each archived file's SHA-256 and compares its reconstructed [evidence](evidence.json) byte for byte in memory. The equality check applies to the paper evidence file. Floating-point recomputations against the original raw rows use explicit tolerances in the checker.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=papers/drafts/zeronn_geometry_of_number
python3 -B "$d/reproduce.py"
python3 -B -O "$d/reproduce.py"
(cd "$d" && shasum -a 256 -c evidence.sha256)
```

Checked with CPython 3.11.7, NumPy 2.4.6 and SciPy 1.17.1, and with CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0. The same [evidence digest](evidence.sha256) was obtained in both modes. Hardware or library changes can alter numerical rounding.

| Evidence key | Check | Scope |
|---|---|---|
| `R_A` | Recompute the nullspace from a Gram eigendecomposition, then test all 255 candidates on every withheld question across 8 masks and both output assignments. | Separate control with the additive rule supplied. Only the primary 4,096-row budget is replayed here. The original [integer checker](../../../experiments/geometry_of_number/anonymous/exact.py) covers all budgets. |
| `R_B` | Verify disjoint matched rings, signed increments, divisors and single-token membership. Reconstruct direct, frozen, adaptive, reassigned, token-overlap and frequency-permuted similarities and the 16-column adjustment fit on 504 unused numerals. Compute each contrast, paired advantage and one-sided fair-sign reference tail from the checked edge rows. | Primary 50 plain-digit rings. The stored support is checked against nearest-neighbor scores. Exact ties use archived IDs. The coupling replay checks all 16 updates and the objective trajectory on that support. Sign tails are descriptive. |
| `R_C` | Reconstruct the original comparisons and translations in English words and plain digits, including the English token-length change. The column order is crossing, then translated. | Prespecified secondary test, distinct from the wider grid. |
| `post_hoc_R_C_D` | Check grid completeness and disjoint categories. Recompute bags, pair separations, ordered and shuffled English slots, scores by gap and matching strata. Recompute the plain-digit comparison on the same grid. | Reuse of the original vocabulary. The order of `resolved` and `all_distinct` is pooled, ordered, then 8 scrambled controls. The `columns` key gives the order of the scramble scores. |

The replay begins at the extracted token vectors, token IDs and frozen cases. It does not rebuild the corpus, tokenizer, original spectral atlas or panel-selection search. The [original replay guide](../../../experiments/geometry_of_number/REPLAY.md) describes those inputs and the other views. The paper check does not parse or certify the manuscript prose.

### Mathematical checks

**PROVEN (Lean 4) under the stated hypotheses.** The Python replay checks hashes and the recorded axiom lists for the cited sources. For a separate kernel replay, use an existing prebuilt Foundation checkout. Set `FOUNDATION` to revision `e8c700f5854039655f18c672d0daee133d08f711` with the pinned mathlib. The original checker also accepts a prebuilt checkout with the specified toolchain and mathlib. Both commands are read-only.

```sh
g=experiments/geometry_of_number
python3 -B "$g/lean/check.py" --foundation "$FOUNDATION"
python3 -B "$g/ring_rotation/check.py" --foundation "$FOUNDATION"
```

The [original receipt](../../../experiments/geometry_of_number/lean/receipt.json) covers 22 declarations including endpoint cancellation, token permutations, scalar error and prime symmetry. The [isometry receipt](../../../experiments/geometry_of_number/ring_rotation/receipt.json) covers `ring_isometry` and `nearer_isometry`. Its SHA-256 is `2fa002a0f1dc48e91aae4eab64df379daf4effe91d35be886072ce5bfdf3304f`. Both checkers passed in ordinary and optimized Python. None of these statements verifies a tokenizer, a numerical score or an empirical hypothesis.

### Render the illustrated draft

From the draft directory run `python3 build.py`. The [builder](build.py) uses Pandoc 3.6.2 and XeLaTeX 2024 with Georgia and Arial. Compare the PDF digest with the [draft manifest](paper.json). The PDF uses relative links to local study material. Keep it in this directory to follow those links in a compatible reader. Regenerate the receipt hashes if the source or the rendered file changes.
