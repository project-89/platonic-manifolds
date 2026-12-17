# Replay the signed transport study

The numerical run sees the graph and its signs. The original shape is used afterwards to check the answer. The loop analysis and the simple competing arrangement were added separately and do not change any decision.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the Platonic Manifolds root use Bash and a Python environment matching [lock.json](../../../results/geometry_of_number/cell_transport/run/lock.json) for bit comparisons. The original used CPython 3.11.7, NumPy 2.4.6 and SciPy 1.17.1 on Darwin arm64. The checker reconstructs graph, starts, metrics, refinements and thresholds.

```bash
set -euo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p="$(command -v python3)"
g=experiments/geometry_of_number
d=$g/cell_transport
z=results/geometry_of_number/cell_transport
m=experiments.geometry_of_number.cell_transport
for flag in -B -O; do
    "$p" -B "$flag" -m unittest experiments.geometry_of_number.cell_reference.test_cell "$m.test_transport"
done
"$p" -B -O -m "$m.run" "$z/run" --check
"$p" -B -O -m "$m.diagnostics" | diff "$z/diagnostics.json" -
"$p" -B "$d/chart.py"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
```

Use the same shell for full replay. The original source snapshot precedes the independent review of the results, graph certificate and figure. Each archive contains only the three locked source folders. Wall times are kept outside the deterministic bundles.

```bash
work=$(mktemp -d)
echo "$work"
set -euo pipefail
repo="$PWD"; m=experiments.geometry_of_number.cell_transport
pin=0575b080754c096e5debc1a58e5991434d6a9f10
for stage in run replay; do
    mkdir "$work/$stage-src"
    git archive "$pin" "$d" "$g/cell_reference" "$g/cell_selection" | tar -x -C "$work/$stage-src"
    (
        cd "$work/$stage-src"
        flag=-B; if test "$stage" = replay; then flag=-O; fi
        "$p" -B "$flag" -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
        "$p" -B -O -m "$m.run" "$work/$stage" --check
        (cd "$work/$stage" && shasum -a 256 -c receipts.sha256 | tail -1)
        cat "$work/$stage-time.json"
    ) &
    if test "$stage" = run; then first=$!; else second=$!; fi
done
wait "$first"; wait "$second"
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
```

The input file contains the two permutations, signed matrices, opposite-site index p and initial states q0. Each graph and update rule has its own NPZ. Leading axes are time and seed. In q the last axes are site and component, in k the last axis follows row-major strict upper triangle order of the occupied links or has length one for a shared or frozen gain. F is total capital. Files ending in _fine repeat the first two starts at half step. The full report contains per-start endpoints and averages across starts for each recorded time. The effective rank reported here is the participation ratio (tr G)²/tr(G²) for G=QQᵀ.

**PROVEN (Lean 4) under premises.** Set FOUNDATION to the prebuilt e8c700f5854039655f18c672d0daee133d08f711 checkout. The checkers compare source hashes, axiom lists and upstream pins. These files are local to the domain repository.

```bash
for part in consensus penalty mirror survival tied cycle tradeoff; do
    "$p" -B -O "$g/cell_${part}_proof/check.py" --foundation "$FOUNDATION"
done
shasum -a 256 -c "$d/PROOFS.sha256"
```

**ALGEBRAIC IDENTITY.** The [integer checks](certificate.py) verify antipodes, both signed eigenvalue identities, shortest negative walk lengths, exact edge coverage by negative pentagons, and the counts for the line assignment. These finite computations and the graph sums are outside Lean. The [width argument](../cell_selection/WIDTH.md) supplies the separate Gram uniqueness calculation.
