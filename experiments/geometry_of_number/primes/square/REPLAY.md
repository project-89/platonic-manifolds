# Rechecking the square study

The question is what a reader can safely conclude from a single reply. The raw files keep all the possible replies separate, so a second reader can check every conclusion without trusting the reported totals. Replaying the study also checks the anonymous relabelings.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P4.** From the leaf root on a clean checkout with local history and the NumPy and Python versions in [lock.json](../../../../results/geometry_of_number/primes/square/run/lock.json), run

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.primes.square
q=results/geometry_of_number/primes/square
lock=8f06aff352e7984ec847a22bc08226bf7d616065
python3 -B -m unittest "$m.test_square"
python3 -B -O -m unittest "$m.test_square"
(cd "$q" && shasum -a 256 -c SHA256SUMS)
(cd "$q/run" && shasum -a 256 -c receipts.sha256)
python3 -B -m "$m.run" check "$lock"
python3 -B -O -m "$m.run" replay "$lock"
python3 -B -O -m "$m.independent"
```

The original clean-lock invocation was `python3 -B -m "$m.run" run "$lock"`. It requires an unused output directory and the exact locked HEAD. Use replay after the results have been committed. The run and first optimized replay have separate timing records. Native peak RSS on Darwin is measured in bytes. The post-run figure and timing logs are outside the byte-replayed manifest.

### File guide

The [raw directory](../../../../results/geometry_of_number/primes/square/run/) contains one JSON per view. Seed 417999 is the excluded development tree. Sources 317300…317307 refer to the previous twin archives. The symmetric source includes every disjoint product. The label list maps old slots to anonymous slots. Only `visible` reaches the planner. Each policy's `actions` list represents a uniform draw over entries, including repeats in the operand control. A null question is unasked.

Each world has its own truth key. The binary world is scored once per view. Packed worlds store the ordered low and high indices of each coordinate in `order`. Branches are mutually exclusive, one per possible query plus a no-query reference. A numeric reply, including 0, is a site. ABSENT means the complete bounded table has no result for that square. UNASKED gives no evidence.

Null family or unit-set decisions are abstentions. The list `certain` gives the generator sites shared by every surviving candidate, even when the complete set is unknown. The field `binary` in a decision records whether that interpretation is still feasible. The remaining counts record compatible packed assignments and distinct possible generator sets.

The [report](../../../../results/geometry_of_number/primes/square/run/report.json) uses exact rational strings for rates. Means are over the question lottery, keys within each family and then relabeled views. `min_family_correct` takes the minimum over fixed view and key after averaging over the query lottery. `certain_correct` and `certain_wrong` are expected numbers of individual sites. `forced_wrong` refers only to the counterfactual policy that calls every certified absence binary. This field has no application to the no-query reference.
