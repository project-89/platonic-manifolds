# Checking the missing marks and reversed replies

The original design is frozen in a local source revision. Use a clean copy for each replay and keep the saved observations untouched.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the Platonic Manifolds root run in Bash. The byte comparison uses CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64. Other platforms or library versions may change numerical bytes or metadata. Elapsed times remain outside the deterministic comparison.

```bash
set -eu
g=experiments/geometry_of_number
d=$g/ask_once
t=$g/ask_closure
z=results/geometry_of_number/ask_closure
p=python3
pin=60eb4157e0dd4253183fb631c9472d2570d51124
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.ask_closure
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$t" "$d" "$g/living" "$g/role_blind" "$g/compatibility" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay; then flag=-O; fi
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
```

For a rescore from the stored arrays without integrating a new trajectory, run

```sh
python3 -B -O -m experiments.geometry_of_number.ask_closure.run results/geometry_of_number/ask_closure/run --check
```

### Data dictionary

**PRELIMINARY / EXPLORATORY.** Use the [original dictionary](../ask_once/REPLAY.md) for the shared arrays. The two old cases are reported on their own. Each closure archive saves all propagation rounds, including the initial marks, and the conflict flag. The new masks also have reverse archives giving source row, inverted question index, graph and unchanged members. The reverse traces use the same time axis. Changed records store reworded choices and both predictions. For each changed question, flip the corresponding original reply bit and leave the other replies unchanged. No new information is needed to score this intervention.

The [worked comparison](../ask_once/figure.py) also verifies a concrete example against archived rows. Run it with python3 -B -m experiments.geometry_of_number.ask_once.figure.

**PROVEN (Lean 4) · Conditional.** Follow the [proof replay](../question_closure_proof/README.md). Formal statements and measurement checks are separate.
