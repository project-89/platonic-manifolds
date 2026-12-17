# Replay the two hidden-source searches

Each run starts from its own committed design in a fresh directory. The reader is identical across runs. The second test weakens the guide's preference, changes the sample and gives the informed benchmarks the corresponding weaker laws. Nothing in the commands below replaces the original measurements.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X7 and R-X7b.** Run in Bash from Platonic Manifolds. Exact byte replay here used CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64. Platform metadata and numerical bytes can vary across environments. Elapsed time and peak RSS in bytes are outside the deterministic comparison. Each scorer verifies the raw file manifest, rebuilds the inputs and costs and checks the report. The second fresh archive also reintegrates both banks.

```bash
set -eo pipefail
g=experiments/geometry_of_number
d=$g/hidden_source
z=results/geometry_of_number/hidden_source
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for design in strong weak; do
  pin=c122e217f87316c63b883c8fda78d175e6a77764
  dest=$z
  args=()
  if test "$design" = weak; then
    pin=9a448ebdf7323d69430ba19ed408c10464b4b234
    dest=$z/weak
    args=(--weak)
  fi
  work=$(mktemp -d)
  echo "$work"
  repo="$PWD"
  m=experiments.geometry_of_number.hidden_source
  for stage in run replay; do
    mkdir "$work/$stage-src"
    git archive "$pin" "$g/living" "$g/role_blind" "$g/compatibility" "$g/ask_once" "$g/ask_closure" "$g/discover" "$g/unknown_rules" "$g/exception" "$d" | tar -x -C "$work/$stage-src"
    (
      cd "$work/$stage-src"
      flag=-B
      if test "$stage" = replay; then flag=-O; fi
      "$p" -B "$flag" -m unittest "$m.test_study"
      "$p" -B "$flag" -m "$m.run" "$work/$stage" "${args[@]}" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
      cat "$work/$stage-time.json"
      "$p" -B -O -m "$m.run" "$work/$stage" "${args[@]}" --check
      (cd "$work/$stage" && shasum -a 256 -c receipts.sha256 | tail -1)
    )
  done
  diff -qr "$work/run" "$work/replay"
  echo 'Byte replay passed'
  diff -qr "$work/run" "$dest/run"
  "$p" -B "$g/hidden_source_audit/check.py" "${args[@]}"
done
(cd "$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B -m "$m.figure"
"$p" -B -m "$m.diagnostic"
```

The independent checker uses Python assertions. Run it without optimization. The independent implementation, chart and post-run diagnostic use the reporting revision. See [exposure](../hidden_exposure/README.md) and [mixture](../hidden_mixture/README.md) for local proof replay.
