# Replaying the two experiments

Rebuild the decisions in a fresh directory, compare the results with the saved measurements and check the separate calculation of how often apparent rules occur by chance. The original samples and traces stay untouched.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X5.** Run from Platonic Manifolds in Bash. The byte comparison uses CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64. Other platforms can change numerical bytes or metadata. Elapsed time and peak resident memory (bytes on Darwin) are outside the deterministic comparison.

```bash
g=experiments/geometry_of_number
z=results/geometry_of_number/unknown_rules
pin=73f5bce2bd0c652bef688cba95e658e83167bf9d
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.unknown_rules
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$g/living" "$g/role_blind" "$g/compatibility" "$g/ask_once" "$g/ask_closure" "$g/discover" "$g/unknown_rules" | tar -x -C "$work/$stage-src"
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
"$p" -B -m "$m.calibration"
"$p" -B -m "$m.figure"
```

A rescore without regenerating the trajectories is also available.

```bash
python3 -B -O -m experiments.geometry_of_number.unknown_rules.run results/geometry_of_number/unknown_rules/run --check
```

### Array guide

**PRELIMINARY / EXPLORATORY.** Load the compressed archives with NumPy and pickle disabled. The unprefixed live, fine and frozen files are the [earlier event sensors](../role_blind/REPLAY.md). Each chain file records input bits in binary order, checkpoint times, angles, active couplings, free capital and external work.

- Part A has one prefix per mask. World contains the private addresses and ordinary triples. View contains the recovered lookup and initial marks. Closure records every propagation pass. Menu records types, representative triples, possible tables and membership flags ordered tags, nonempty, free.
- Tree lists the 729 histories in ternary order with −1 for unknown answers. Eligible rows pair a history and an unread coordinate. Adjacent offsets index the two-link codes comparing pairs of completions. Each policy stores a next coordinate or −1 to stop. Tree also holds the surviving family mask, full-table filter and expected remaining costs. Key opens the private replies and membership truth after the policies are recorded. Paths holds the actual queries, state indices and final family set per table. Stopped paths repeat their final state.
- Part B uses samples with 45 primary panels plus the separate boundary case. Each panel includes the column order, flips, admissible set, private key and training indices. The blind routine accepts only the paid example bits and the lookup, with prefixes handled independently. For each budget, blind records chain indices by example and nonempty subset, mean readings, and candidate constants (−1 rejects a subset). Challenge records which columns the selected test asks for on each unseen row, the split and the verdict (−1 means no decision). A consistent reply does not identify the source.
- [calibration.py](calibration.py) adds exact post-run probabilities without touching the locked report. [figure.py](figure.py) checks the displayed counts against the raw fitted subsets and the locked scores.

**PROVEN (Lean 4) · Conditional.** See the [fixed-table](../unknown_rules_proof/README.md), [blind search](../blind_rules_proof/README.md) and [transport](../sign_chain_proof/README.md) guides for independent kernel replay.
