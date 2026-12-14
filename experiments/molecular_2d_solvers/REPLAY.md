# Reproduce M2D-03

**PRELIMINARY / EXPLORATORY** · Two static diagnostics on the same exposed
development cohort. [Source and ChEMBL attribution](../molecular_2d_scaling/REPLAY.md#origins).
The checks need a local copy of Platonic Manifolds with the two locked
commits and their parent data. No network, GPU or language encoder is needed.

Use Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1 and RDKit 2025.09.1.
Run from the Platonic Manifolds root. Floating-point and cutoff ties
can depend on platform, BLAS or sort implementation.

## Verify the archives

```sh
set -eu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
r=results/molecular_2d_solvers
p=experiments.molecular_2d_solvers
for part in profile solver
do
  (cd "$r/$part" && shasum -a 256 -c receipts.sha256)
  python -B -m "$p.analyze_$part" "$r/$part/raw" | cmp - "$r/$part/summary.json"
done
(cd "$r/solver" && shasum -a 256 -c replay.sha256)
for i in 1 2
do
  python -B -m "$p.analyze_solver" "$r/solver/raw" --clocks "$r/solver/logs/clock$i" |
    cmp - "$r/solver/logs/timing$i.json"
done
python -B -m "$p.report" | cmp - "$r/comparison.html"
```

## Repeat from each locked revision

```sh
work=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$work/pm"
for part in profile solver
do
  rev=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["commit"])' "$r/$part/raw/lock.json")
  git -C "$work/pm" switch --detach "$rev"
  for opt in 0 1
  do
    out="$work/$part-$opt"
    (cd "$work/pm" && PYTHONOPTIMIZE=$opt python -B -m "$p.$part" --out "$out" --workers 3)
    diff -qr "$r/$part/raw" "$out"
    python -B -m "$p.analyze_$part" "$out" | cmp - "$r/$part/summary.json"
  done
done
```

The archived profile study used three workers twice, with normal Python.
Both normal and optimized analyses were checked independently. The solver
study used five single-thread workers and repeated the fits under optimized
Python. Original and replay clocks are separate. Byte equality applies to
the numerical records and summaries, excluding time and memory.

Each gzip file contains one input, draw and fold, with ordered training
and held-out IDs. Per-query vectors follow the test IDs. Neighbor indices
and recorded permutations address the eligible training prefix. Labels
and structure groups come from the [cohort](../../results/molecular_2d_scaling/raw/cohort.json).
A solver chart's radius vector follows training IDs then held-out IDs.
Clock traces use the raw record's `clock_name` and store elapsed seconds,
accepted iterations, evaluations, objective and relative force, in order.
Peak RSS is from macOS in bytes and describes individual processes.
