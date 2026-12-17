# Replay the search

Rebuild the search from its locked sources, compare every file to the archive and reconstruct the chart. The timing files record two separate executions. The deterministic results match byte for byte.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X6.** From Platonic Manifolds use Bash, CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 to reproduce these exact bytes. Other platforms can change numerical bytes or metadata. The final commands use the post-run extractors from this edition. Their inputs are the original raw files. The outer manifest includes timings from the original runs, with peak RSS in bytes on Darwin.

```bash
g=experiments/geometry_of_number
z=results/geometry_of_number/exception
pin=9d9e1872279775987e54306bfed30c9b28c22976
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.exception
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$g/living" "$g/role_blind" "$g/compatibility" "$g/ask_once" "$g/ask_closure" "$g/discover" "$g/unknown_rules" "$g/exception" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B
    if test "$stage" = replay; then flag=-O; fi
    "$p" -B "$flag" -m unittest "$m.test_study"
    "$p" -B "$flag" -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    cat "$work/$stage-time.json"
    "$p" -B -O -m "$m.run" "$work/$stage" --check
    (cd "$work/$stage" && shasum -a 256 -c receipts.sha256 | tail -1)
  )
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$z/run"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B -m "$m.figure"
"$p" -B -m "$m.diagnostic"
```

The lock covers each archive source, including the earlier signed-chain and flow implementations. The checker recomputes the generator, decisions, energy accounting, and summaries from saved states. Only a new archive run re-integrates the trajectories. Keep the output directory for inspection. Use the companion guides for separate kernel replays of [membership search](../exception_proof/README.md), [weighted likelihood](../exception_likelihood/README.md) and [permutation cost](../exception_gap/README.md).
