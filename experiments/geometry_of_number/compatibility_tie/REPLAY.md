# Replay the tie intervention

Start with the archived source and give each replay a separate directory. The only difference between runs is whether Python optimizations are enabled. Both copies include the measurement apparatus and the reader.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from the Platonic Manifolds root in Bash. Use CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for the original byte comparison. Platform metadata and library differences can change bytes. The two timing logs sit outside the compared directories.

```bash
set -eu
g=experiments/geometry_of_number
d=$g/compatibility
t=$g/compatibility_tie
z=results/geometry_of_number/compatibility_tie
p=python3
pin=9d6cb8944229c8d9d692a6a466daa500168f027e
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.compatibility_tie
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$t" "$d" "$g/living" "$g/role_blind" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay; then flag=-O; fi
    "$p" -B "$flag" -m unittest "$m.test_tie"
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

**PRELIMINARY / EXPLORATORY · Read the results offline.** For a rescore only, run

```sh
python3 -B -O -m experiments.geometry_of_number.compatibility_tie.run results/geometry_of_number/compatibility_tie/run --check
```

The [original data dictionary](../compatibility/REPLAY.md) covers the shared arrays. Each swap file restores the original addresses after exchanging the last two candidates, preserving both hypotheses. In screen.npz, each row contains the seed, then degrees at ranks 8–11 followed by addresses at ranks 9–10 in A, the same six fields in B, and a selection flag. The ordinary failure is recorded under old. Only fresh rows enter primary. The array of fresh candidates is conditioned on the visible degree tie.

**PROVEN (Lean 4) · Conditional.** See [kernel replay](../cut_certificate/README.md) for the path and ordinary-world profile statements. No simulator or detection guarantee follows.
