# Replay the compatibility test

Start with the archived source and give each replay a separate directory. The only difference between runs is whether Python optimizations are enabled. Both copies include the measurement apparatus and the reader.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from the Platonic Manifolds root in Bash. Use CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for the original byte comparison. Platform metadata and library differences can change bytes. The two timing logs sit outside the compared directories.

```bash
set -eu
g=experiments/geometry_of_number
d=$g/compatibility
t=$g/compatibility_tie
z=results/geometry_of_number/compatibility
p=python3
pin=6f3d431c4ffd02e194375d9af7d6eaa0ae50ab08
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
set -eo pipefail
repo="$PWD"
m=experiments.geometry_of_number.compatibility
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/living" "$g/role_blind" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay; then flag=-O; fi
    "$p" -B "$flag" -m unittest "$m.test_compatibility"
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
python3 -B -O -m experiments.geometry_of_number.compatibility.run results/geometry_of_number/compatibility/run --check
python3 -B -m experiments.geometry_of_number.compatibility.figure
```

Use NumPy archives with the default pickle prohibition. Each key contains the bit-mask-to-address permutation indexed by mask minus one and the three ordered event lists, whose members are sorted by anonymous address. A and B in the key contain only the extensions. Divide visible and hidden rows as in [world.py](world.py). The lookup gives the visible third site, offer and gated give unfiltered and filtered answers and votes counts supporting witnesses. Use the upper triangle once. A missing answer is −1. Status and fixed are decisions on every pair (−1 unknown, 0 rejected, 1 supported). Unknowns leave offers untouched. Hubs are in rank order. Marks hold recovered relative bits and conflicts counts sites with both readings per column. Profile packs four sorted counts in base ten at this size. Catalogue contains the observed codes. The three instrument files store every boundary class, phase, bond, release force, capital and clamp work. Each job stores explicit sensor discrepancies. The [paired gate](score.py) scores classifications separately from completed answers. The [illustration](figure.py) is a post hoc selection from saved rows only.

**PROVEN (Lean 4) · Conditional.** See [kernel replay](../cut_certificate/README.md) for the path and ordinary-world profile statements. No simulator or detection guarantee follows.
