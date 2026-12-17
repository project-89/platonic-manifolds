# Replaying discovery and refusal

The reader commits to questions and to its forecast for either possible reply before consulting the answer key. You can reconstruct those decisions from the archived readings or rerun the instrument from the locked source.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X4.** Run in Bash from Platonic Manifolds. Byte replay uses CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64. Timing records are outside the deterministic run. Other environments may change numerical bytes or metadata.

```bash
g=experiments/geometry_of_number
z=results/geometry_of_number/discover
pin=94228787005d908a64b305eaee5cb602a8b48d7a
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.discover
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$g/living" "$g/role_blind" "$g/compatibility" "$g/ask_once" "$g/ask_closure" "$g/discover" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B
    if test "$stage" = replay; then flag=-O; fi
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
"$p" -B -m "$m.figure"
```

For just the original raw-row rescore, run

```bash
python3 -B -O -m experiments.geometry_of_number.discover.run results/geometry_of_number/discover/run --check
```

### Read the arrays

**PRELIMINARY / EXPLORATORY.** Use NumPy with pickle disabled. Family indices are tags, nonempty, free. Within a profile pair the order is no, yes. Minus one denotes unused data or an unresolved prediction. Absolute times are dimensionless.

- Unprefixed live, frozen and fine arrays store the [original clamped sensors](../role_blind/REPLAY.md).
- For each seed, world contains private address IDs, common positive groups, goals, prior examples and disclosed bits. View records the measured lookup, landmarks and initial marks. Closure saves every propagation pass. Only the current goal and its own priors enter a decision.
- Plan contains recovered profiles, deduplicated tables (family, table, profile), survivors (history, family, table), targets and the proposed triples and popularity scores per history. Index maps each history and family to the number of compatible tables and the row in the matching graph archive.
- Each graph archive stores complete surviving predictions and target indices. Each corresponding pulse archive holds checkpoints 0, 1/16, 1/4 for each graph, including free profile pairs, world phases, capital, clamp work and active bonds per world in profile order followed by the driver.
- Choices stores decisions, phase differences, distances, ambiguity and reply forecasts before private scoring. Oracle holds the target truth and hypothetical answers per compatible table and the exact pairwise separation test. Each reply is evaluated separately. No attempt combines them. See [score.py](score.py) for history and table weighting.
- [figure.py](figure.py) rebuilds the worked example from the first mask. It uses target 1233, question 1134 and disclosures on 1224 and 2223. It also checks changes of assumptions against the saved selections.

**PROVEN (Lean 4) · Conditional.** Replay [the finite family](../discover_proof/README.md) separately. The empirical comparison uses finite time.
