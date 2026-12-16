# Replaying the anonymous generator study

The saved measurements let a reader check the guesses without repeating the physics. A second path starts the clocks again, then compares every recorded byte. Both paths use the same locked source and leave the original run intact.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P1.** Run from the leaf root on the same numerical stack as [the lock](../../../results/geometry_of_number/primes/run/lock.json). Byte comparisons include the platform, dependencies, full floating-point arrays and compressed bytes. A different BLAS build or hardware can break parity. The normal and optimized executions below are local CPU only.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.primes
q=results/geometry_of_number/primes
lock=453bc57c8c75fc0b741a8a5fc1e4a52954633dab
python3 -B -m unittest "$m.test_primes"
python3 -B -O -m unittest "$m.test_primes"
(cd "$q" && shasum -a 256 -c SHA256SUMS)
(cd "$q/run" && shasum -a 256 -c receipts.sha256)
python3 -B -m "$m.run" check "$lock"
python3 -B -O -m "$m.run" replay "$lock"
python3 -B experiments/geometry_of_number/primes/independent.py
python3 -B -m "$m.diagnostics"
```

The original command on the clean preregistration commit was `python3 -B -m "$m.run" run "$lock"`. It requires a new output directory. Use `replay` on a clean results checkout. It checks that the source bytes match the lock, regenerates arrays in memory and compares the lock, each archive, the report and the checksum file byte for byte. The first timing log for each mode is separate. Native peak RSS on Darwin is in bytes. `check` verifies the archive digests and reconstructs decisions from the phase traces, visible rows and noise without integrating. No external data or paths are needed.

The [independent audit](independent.py) uses no production imports and reads the committed source and data objects from local Git history. It explicitly refuses optimized Python to prevent skipped assertions. The production driver, tests and byte replay work in either mode. The final [post-run diagnostic](diagnostics.py) prints the illustrative power lengths, checks agreement of the final prediction arrays and reproduces the sparse numerical caveat without changing the decoder.

### Reading the raw rows

Each numbered archive in [run](../../../results/geometry_of_number/primes/run/) is a compressed NumPy file. The fixture is separate from all summaries. Use `np.load(path, allow_pickle=False)`. The key maps anonymous slots to exponent vectors for scoring. The visible and hidden arrays give the unordered partition. The noise array contains standard normal errors before multiplication by the stipulated scale, in delay, sign, sensor, tap order.

For each physical arm, `_x` and `_k` have axes checkpoint, clone and site or bond. Clone order is quiet, all positive large kicks, negative large kicks, positive small kicks, negative small kicks. The phase-response matrix has sensor rows and tap columns, so transpose the differences across clones. The other arrays give times, accumulated pull, free capital, rate and step counts. The prediction suffixes `_axes`, `_rays`, `_counts`, `_rank` and `_spectrum` describe the selected sites, sites on all outer rays, integer guesses, retained dimension and singular values where applicable. Count columns follow the selected sites. Empty columns and rows of −1 receive no credit. `absent` is the no-output set. The [report](../../../results/geometry_of_number/primes/run/report.json) includes the complete panel ledger, including abstentions and all predeclared thresholds' decisions.
