# I5J · Reproduction and custody

**PRELIMINARY / EXPLORATORY** · Use the [I5I numerical environment and data instructions](../molecular_2d_hydration_families/REPLAY.md) from the leaf root. The archived replay uses Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1 and RDKit 2025.09.1. No GPU or LLM checkpoint is needed. Use a clean checkout and an empty external destination. Other numerical libraries can introduce small floating-point differences.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_residual
r=results/molecular_2d_hydration_residual
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_residual"
python -B -m "$m.report"
python -B -m "$m.diagnostic"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
python -B -m "$m.diagnostic" --run "$work/diagnostic"
for stage in scores diagnostic; do
    for f in "$r/$stage"/*.npz; do
        cmp "$f" "$work/$stage/$(basename "$f")"
    done
done
cmp "$r/scores/projection.json" "$work/scores/projection.json"
python - "$r" "$work" <<'PY'
import json, pathlib, sys
for stage,seal in [("scores","seal"),("diagnostic","pre_run_bundle_sha256")]:
    a,b = [json.loads((pathlib.Path(d)/stage/"report.json").read_bytes()) for d in sys.argv[1:]]
    for v in (a,b):
        v.pop(seal)
    assert a == b
PY
```

**PRELIMINARY / EXPLORATORY** · Pre-run commit fields change on later commits, as do seals derived from those records. The two runs at each original lock matched byte for byte, including seals. See [independent checks](REVIEW.md).

**PROVEN (Lean 4)** · Run [both kernel checks](lean/README.md) against the pinned Foundation checkout.

## Sources and physical inputs

**PRELIMINARY / EXPLORATORY** · Reuse [I5I's downloaded sources, PubChem records and attribution](../molecular_2d_hydration_families/REPLAY.md#data-and-attribution) with the same source terms. The [Sander 5.0.0 compilation](https://doi.org/10.5194/acp-23-10901-2023) and [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Ebert, Kühne and Schüürmann supplement, Table S4](https://ndownloader.figstatic.com/files/38565181) uses [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Selected records contain source identifiers, unit conversions, bins and pair assignments. Use the four download commands from I5I in the same external directory. Supply the cache paths described there. The panel and insertion commands below operate on original sources and the pinned molecular bath, respectively.

```sh
python -B -m "$m.panel" "$work/panel" "$work/sander.zip" "$work/table.pdf" "$work/chem.whl" \
    "$work/database.txt" "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$r/panel/panel.json" "$work/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$r/features.npz" "$work/inputs/features.npz"
```

## Files and indexing

**PRELIMINARY / EXPLORATORY** · The 94 held-out comparisons are ordered fresh UFZ direct (0–4), Sander V (5–20), UFZ type 2 (21–43), then I5I in its original order (44–93). The band and pair chart arrays prepend 48 reference pairs. The design matrix prepends 96 reference rows. Setup includes the reference pseudoinverse, both coefficient matrices, slope bases, order, wordings and swap signs. The two diagnostic term tables have the same trial-by-pair layout as the main margins.

**PRELIMINARY / EXPLORATORY** · For each of 16 arms and two recipients, retain all 1,000 × 94 signed decision margins after averaging the 12 wordings (real first), the actual margins for every route and the mean swapped margin per route and pair. Individual swapped routes can be rebuilt from the chart, phrase tables and sign matrix. The omission checks operate on linear gains. Percentages use the reported weights and sign tolerance, half credit for ties. The change columns compare corresponding fits directly. The separate post hoc diagnostic reuses the sealed main charts and actual and swapped reference fits.

**PRELIMINARY / EXPLORATORY** · Panel selection ran at 7cbbcca, insertion at 7c9fd91, inputs were archived at d00b314, main scoring ran at bbd09e9 and the primary receipts were committed at 6403d83. The diagnostic was specified and run at a83a55a.
