# Checking the question budget

Every recorded reply can be read against the possible tables. A table is identified only when no other table would have given the same replies. The checks below reconstruct the choices and the remaining groups.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P6.** Run at the leaf root in a clean checkout with local history and the versions from the [lock](../../../../results/geometry_of_number/primes/depth/run/lock.json).

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.primes.depth
q=results/geometry_of_number/primes/depth
lock=a6a105d55d9997f316820e93c3ef68a3a0d92d73
python3 -B -m unittest "$m.test_depth"
python3 -B -O -m unittest "$m.test_depth"
(cd "$q" && shasum -a 256 -c SHA256SUMS)
(cd "$q/run" && shasum -a 256 -c receipts.sha256)
python3 -B -m "$m.run" check "$lock"
python3 -B -O -m "$m.run" replay "$lock"
python3 -B -O -m "$m.independent"
```

The original `python3 -B -m "$m.run" run "$lock"` required the clean source commit and unused results path. Replay compares every deterministic file in memory. The figure and time logs lie outside this manifest. Darwin's native peak RSS is in bytes.

### File guide

- [worlds.json.gz](../../../../results/geometry_of_number/primes/depth/run/worlds.json.gz) stores the anonymization, visible facts, candidates, all question pairs and predicted replies, true keys and independent lookup targets, both searches and strategy traces. A reply of 0 is a site. ABSENT is certified outside the complete table.
- Every group is a bit mask over the candidate list, with bit i representing candidate i. A singleton mask certifies that candidate's complete key. Use the [report](../../../../results/geometry_of_number/primes/depth/run/report.json) field `world_to_candidate` to map experimenter worlds to that order. In `product_to_square`, null means the disjoint union is already known. A numeric index refers to the question list, including the diagonal.
- Fixed layers store each distinct partition with one realizing list of question indices. Adaptive rows give current group, remaining budget, optimal worst group size and maximum singleton coverage. The latter two objectives are optimized independently. The report lists the same two values for each menu, budget and policy at the root.
- For every ordering of the 4 singleton handles, strategy traces in truth order give question index, reply and remaining group after each step. For a concrete history, follow just that world's replies. The reported unresolved collections include every nonsingleton group obtainable with **at most** that budget, including suboptimal questions. They are distinct from the unresolved groups left by the stated strategies.
