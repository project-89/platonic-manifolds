# Checking the one-question test

The original design is frozen in a local source revision. Use a clean copy for each replay and keep the saved observations untouched.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the Platonic Manifolds root run in Bash. The byte comparison uses CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64. Other platforms or library versions may change numerical bytes or metadata. Elapsed times remain outside the deterministic comparison.

```bash
set -eu
g=experiments/geometry_of_number
d=$g/ask_once
t=$g/ask_closure
z=results/geometry_of_number/ask_once
p=python3
pin=5158a9f19761e30d711984e3324f69cce812cc3f
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.ask_once
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/living" "$g/role_blind" "$g/compatibility" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay; then flag=-O; fi
    "$p" -B "$flag" -m unittest "$m.test_pulse" "$m.test_observer"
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
python3 -B -O -m experiments.geometry_of_number.ask_once.run results/geometry_of_number/ask_once/run --check
```

### Data dictionary

**PRELIMINARY / EXPLORATORY.** Open NPZ files with NumPy and the default pickle prohibition. The unprefixed live, frozen and fine files record the initial event probe classes. A seed prefix identifies each mask.

- World holds the [unseen key](world.py), visible rows, all parity triples, public law assignment, anonymous targets and optional clues. The observer receives only the assignment, goals and clues alongside the recovered lookup. Rows without clues have a −1 sentinel.
- View follows the [R-X2 archive](../compatibility/REPLAY.md). Menu saves the readiness flag and, when available, the graph, target, representative triples and popularity scores. Ineligible rows use −1.
- Seeded live, fine and frozen files hold the [law-network pulse](pulse.py) in time-major order. The primary measurement is at checkpoint index 2.
- Choices records the complete decision set of each policy before opening the oracle, with predictions and remaining-law counts indexed by trial, question type and possible answer. Oracle contains the membership bits indexed by trial, type and possible law, with −1 at excluded entries. No individual forecast receives the entire table. Missing menus have no later files and count as abstentions.

**PROVEN (Lean 4) · Conditional.** Follow the [proof replay](../question_proof/README.md). Formal statements and measurement checks are separate.
