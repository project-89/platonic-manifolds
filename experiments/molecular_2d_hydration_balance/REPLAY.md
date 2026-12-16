# Replaying I5M

**PRELIMINARY / EXPLORATORY** · Use a clean Platonic Manifolds checkout with the [I5L environment and external paths](../molecular_2d_hydration_multi/REPLAY.md). The archived analysis needs no network access, model weights, Colab or GPU. Keep the original outputs and use an empty external directory. Floating-point results and MILP tie-breaking may vary on other numerical libraries.

## Offline analysis

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_balance
r=results/molecular_2d_hydration_balance
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_balance"
python -B -m "$m.report"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
for file in "$r"/scores/*.npz; do
    cmp "$file" "$work/scores/$(basename "$file")"
done
python - "$r" "$work" <<'PY'
from pathlib import Path
import json,sys
a,b = [json.loads((Path(d)/"scores/report.json").read_bytes()) for d in sys.argv[1:]]
for entry in (a,b):
    entry.pop("seal")
assert a==b
PY
```

**PROVEN (Lean 4)** · Check the [four mass-control proofs](lean/README.md) independently with pinned mathlib.

## Input reconstruction and attribution

**PRELIMINARY / EXPLORATORY** · Jean-Claude Bradley, Antony Williams and Andrew Lang, [Jean-Claude Bradley Open Melting Point Dataset v2](https://doi.org/10.6084/m9.figshare.1031637.v2). We filter the 28,645 observations, retain worksheet row and source and group eligible values by full InChIKey. This is the broader archive. I5L used the earlier high-redundancy subset. See the [source reader](panel.py) and its SHA-256 pin. The figures describe selected data from multiple compilations, not independent laboratory replications.

**PRELIMINARY / EXPLORATORY** · Follow [I5I downloads, attribution and terms](../molecular_2d_hydration_families/REPLAY.md#data-and-attribution) for the Sander v5 SQL, UFZ Table S4, chemicals 1.5.2 and FreeSolv inputs. Preserve Sander's CC BY 4.0 and the UFZ supporting information's CC BY-NC 4.0 separately from the code license. FreeSolv is CC BY 4.0. These retain their original citations and I5I parsing limitations. I5M uses the earlier PubChem structure pages and excludes earlier exact keys before selection. FreeSolv records held out from the earlier paired comparisons are separately identified. Use the archived [I5L language and molecular artifacts](../../results/molecular_2d_hydration_multi/receipts.sha256) for references and original wording. The new language tables require only the standalone ZeroNN atlas and GPT-2 tokenizer from the matrix inputs.

```sh
# Supply the four I5I downloads in the external work directory.
curl -fsSL https://ndownloader.figshare.com/files/1503990 -o "$work/bradley-open.xlsx"
python -B -m "$m.panel" "$work/panel" "$work/bradley-open.xlsx" "$work/sander.zip" "$work/table.pdf" \
    "$work/chem.whl" "$work/database.txt" "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$r/panel/panel.json" "$work/panel/panel.json"
python -B -m "$m.language" "$BASE" "$work/language"
python -B -m "$m.prepare" "$BASE" "$work/features"
for k in features language; do cmp "$r/$k.npz" "$work/$k/$k.npz"; done
```

## Archive layout

**PRELIMINARY / EXPLORATORY** · Language targets are in A–C, selected and remaining scale order. Calibration axes are hydration then melting. Each target uses its own rankings. Physical rows follow the fresh candidate inventory. The scoring setup prepends 120 references in fit-pair order. Test pairs follow direct, reserved, indirect, direct gap and indirect gap, melting then hydration in each. Setup arrays include both fits and tests except the sign and simple comparator rows, which cover tests only. The alternative matches are computed by the scoring run and stored in setup. Each assignment archive has real and 999 swapped margins by pair, observed three-by-three route margins and training polar ranks. Neighborhood files have raw/adjusted × draw × language arm × evaluation wording axes. Draw zero is observed.

**PRELIMINARY / EXPLORATORY** · Primary panel selection was locked at df54d94 and input extraction at 7b608bf. The later gap extension retained the primary matching, which the tests rebuild. Scoring and protocol were locked at a7408cc and raw outcomes at c5e52a0. Two independent builds of each stage matched byte-for-byte at their locks. Later commits change the commit field and dependent seals. See the [independent numerical checks](REVIEW.md).
