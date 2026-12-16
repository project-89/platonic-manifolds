# Which products does the table force?

**HYPOTHESIS** · Imagine giving every number a secret name and revealing only a few multiplication facts. Can we infer missing answers from those facts? We ask which answers must hold whenever products are represented by adding coordinates. A shuffled table should lose this ability even though every name appears equally often as before. This test measures the information in the relations given that rule. Whether adaptive couplings can discover or exploit the same information is a separate experiment.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · This is a static analytic control. No state evolves and there is no capital functional, external drive, history or physiological interpretation. We supply the additive rule and disjoint examples of the operation. The test cannot establish spontaneous discovery of that rule, a privileged metric, prime labels, ordinary magnitude or a physical realization.

### Frozen design

- Generate exponent vectors with 4 coordinates taking values 0 through 3. Exclude the identity. Keep exactly the unordered operand pairs, including squares, whose sum stays in the box. This finite partial multiplication table has 255 symbols and 4,752 facts. Each seed independently permutes the names and row order. Identity shortcuts, reversed duplicates and the evaluation pairs themselves are absent from every training prefix.
- For each seed 890101 through 890108 use the first 512 rows for testing. From the remaining rows, take nested training prefixes of 128, 256, 512, 1,024, 2,048 and 4,096 rows. Splits reuse the same underlying table. They measure masking sensitivity, with no independent population inference. The solver receives only the symbol count and the selected ID triples. The predictions use only the fitted coordinates and test operand IDs. All 255 output candidates remain eligible, including unseen ones.
- For each prefix independently shuffle the training outputs using NumPy default_rng seeded with [seed, budget]. Repair conflicts by swapping a conflicting row with a uniformly chosen compatible row. Each new output must differ from both inputs and the original output. The control preserves every input pair and exact symbol frequencies in each role. It deliberately breaks consistency. It is an ablation, not a randomization test or an alternative arithmetic preserving all algebraic laws.
- Form rows e(a)+e(b)−e(c) of the constraint matrix. Use double-precision SVD to recover the complete right nullspace, with no supplied dimension. A candidate is forced when its row relation vanishes on that entire basis. Count a correct answer only for a unique forced candidate equal to the held-out product. Count ties, no matches and wrong answers against the total. In particular a zero-dimensional solution ties every candidate. Use singular cutoff 1e−10 and closure tolerance 1e−9. Stop for intermediate values between either tolerance and 1e−7.
- The primary screen passes only if at 4,096 rows the observed nullity equals 4 and all 512 predictions are uniquely correct in **every** split, with pooled shuffled accuracy at most 5%. Otherwise record failure. All smaller budgets, per-split ranks, abstentions and counts conditional on all three IDs occurring in training are descriptive. No post hoc choice of the primary budget.

**ALGEBRAIC IDENTITY** · True exponent columns satisfy all unshuffled equations and have independent rows at the four generating symbols. Thus in exact arithmetic the unshuffled nullity is at least four. At equality the solution space equals their column span. The solver can recover every supported sum in any basis. The orthonormal basis selects an inner product convention. The equations themselves allow arbitrary invertible coordinate changes. This finite-box argument makes no claim that numerical tolerances constitute a proof.

### Replay

Run from a clean Platonic Manifolds checkout. Use fresh external directories and single-threaded BLAS.

```sh
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.anonymous
python -B -m unittest "$m.test_study"
python -B -O -m unittest "$m.test_study"
work=$(mktemp -d)
python -B -m "$m.study" "$work/one" > "$work/one-timing.json"
python -B -O -m "$m.study" "$work/two" > "$work/two-timing.json"
diff -qr "$work/one" "$work/two"
python -B -m "$m.study" --check "$work/one"
```

**PRELIMINARY / EXPLORATORY** · Each compressed seed archive stores the coordinate key for auditing, ordered table, control output IDs, training occurrence counts, singular values, predicted IDs and match counts. Answers of −1 are abstentions. The JSON report recomputes all summaries from those arrays. Save standard output separately for elapsed seconds and peak process memory. Timing varies across runs. The recorded checkout revision affects dependent digests.
