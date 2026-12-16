# Replaying the order experiments

The complete input tables, hidden keys and observations are archived separately. To check a result you can rebuild the report directly, then check the calculations by a different route. To repeat the experiment, keep new runs outside the original archives.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Run from the Platonic Manifolds root. Original environment Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1. On the same machine ordinary and optimized Python produced byte-identical arrays and deterministic reports at the indicated locks. Timing files are separate. Other numerical backends can change bytes.

| Stage | Clean revision | Archived result |
|---|---|---|
| Map / dimension control | `7711295` | `36bcebb` |
| Panel generation | `00de5bc` | `e3f9ae2` |
| Predictions and evaluation | `ca6da64` | `00bee3c` |
| Post hoc single-clue analysis | `d24c098` | `5e1a0e2` |
| Post hoc cutoff scope | `5e1a0e2` | `03eae2b` |

### Archived checks

```sh
set -e
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
m=experiments.geometry_of_number.order_clues
n=experiments/geometry_of_number/order_clues
z=results/geometry_of_number/order_clues
(cd "$z" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_single" "$m.test_order" "$m.test_cone" "$m.metric.test_study"
python -B -O -m unittest "$m.test_single" "$m.test_order" "$m.test_cone" "$m.metric.test_study"
python -B -m "$m.metric.study" --check "$z/metric"
for module in report single bridge view; do
    python -B -O -m "$m.$module"
done
python -B -O "$n/rebuild.py"
python -B -O "$n/independent.py"
```

**PROVEN (Lean 4)** · The following require the pinned local Foundation mathlib and Lean toolchain. Use the optional `--foundation` argument to specify a different path to the local Foundation checkout. The mathlib commit and dependencies are recorded in each receipt. There are no admitted proofs or additional axioms.

```sh
for dir in lean sampling sampling/general; do
    python -B "$n/$dir/check.py"
done
```

### Clean CPU reconstruction

**PRELIMINARY / EXPLORATORY** · The routines require a clean checkout and new output locations. The predictions use the sealed panel data from the repository. At a later commit the recorded source revision and seals change, so compare deterministic arrays and report content separately from those metadata fields.

```sh
work=$(mktemp -d)
python -B -m "$m.metric.study" "$work/metric" > "$work/map-time.json"
python -B -m "$m.panel" "$work/panels"
python -B -m "$m.measure" "$work/scores" > "$work/run-time.json"
python -B -m "$m.report" "$work/scores" --write
python - "$z" "$work" <<'PY'
import json,sys
from pathlib import Path
old,new=map(Path,sys.argv[1:])
for path in old.rglob("*.npz"):
    relative=path.relative_to(old)
    if path.read_bytes()!=(new/relative).read_bytes():
        raise ValueError(relative)
for stage in ("scores","metric"):
    a,b=[json.loads((d/stage/"report.json").read_bytes()) for d in (old,new)]
    for k in ("commit","lock","seal"):
        a.pop(k,None)
        b.pop(k,None)
    if a!=b:
        raise ValueError(stage)
    print(stage,"matched")
PY
```

**PRELIMINARY / EXPLORATORY** · [Manifest](../../../results/geometry_of_number/order_clues/receipts.sha256) SHA-256 `020c7eba3f6ec185d373ad90ba0387d1248610aa088261c4b6d2ba9af37c3a15`. [Order report](../../../results/geometry_of_number/order_clues/scores/report.json) SHA-256 `8f542765cc65030f780c40cae089c2529dca87768cfb8d4afd5fcd01f12edd9e`. [Map control](../../../results/geometry_of_number/order_clues/metric/report.json) SHA-256 `f076c677798ed9f2335dedcfcbfbc392290ebfab7084e781f8f8f17213c6f44b`.
