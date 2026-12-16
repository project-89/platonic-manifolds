# Replaying the direct hydration comparison

## Story Emerging from the Data

The structural relationship carried over to previously unscored compounds. The language-based ranking remained uncertain because nearby molecules can be similar without being easy to order. Replay the structure and ranking checks separately before using this result to design a local comparison.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Start at a clean Platonic Manifolds checkout. The [I5G numerical environment](../molecular_2d_hydration/REPLAY.md) and archived arrays suffice for the CPU replay. Use a fresh directory outside the repository. Other numerical libraries and machines may introduce roundoff differences.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_external
r=results/molecular_2d_hydration_external
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_external"
python -B -m "$m.report"
python -B -m "$m.influence"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
python -B -m "$m.influence" "$work/influence"
for stage in scores influence; do
    for file in "$r/$stage"/*.npz; do
        cmp "$file" "$work/$stage/$(basename "$file")"
    done
done
python - "$r" "$work" <<'PY'
from pathlib import Path
import json,sys
for stage,key in (("scores","seal"),("influence","pre_run_bundle_sha256")):
    a,b = [json.loads((Path(d)/stage/"report.json").read_bytes()) for d in sys.argv[1:]]
    for item in (a,b):
        item.pop(key)
    assert a==b
PY
```

**PROVEN (Lean 4)** · Run the [checker](lean/README.md) separately against the specified mathlib build.

### Source terms and rebuilding the inputs

**PRELIMINARY / EXPLORATORY** · Follow the [I5I data and attribution instructions](../molecular_2d_hydration_families/REPLAY.md#data-and-attribution) for pinned sources and parsing limitations. Preserve R. Sander's [v5 compilation](https://doi.org/10.5194/acp-23-10901-2023) under CC BY 4.0, R.-U. Ebert, R. Kühne and G. Schüürmann's [Table S4](https://doi.org/10.1021/acs.est.2c05623) under CC BY-NC 4.0 and [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6) citations and CC BY 4.0 separately from the code license. PubChem records and chemicals 1.5.2 resolve identifiers. Raw table rows or citation identifiers, derived observations, medians and ranges are preserved in the panel file. The source classes distinguish reported direct measurements from indirect estimates. Compilations can overlap. The test uses no new external downloads beyond the earlier inputs.

For an optional rebuild use the existing [I5M external directories](../molecular_2d_hydration_balance/REPLAY.md#input-reconstruction-and-attribution) and four named I5I source files. No melting file is needed. Use the original [I5G molecular references](../../results/molecular_2d_hydration/features.json) and [I5K language tables](../../results/molecular_2d_hydration_language/language.json). Both archives are pinned in the scorer.

```sh
python -B -m "$m.panel" "$work/panel" "$work/sander.zip" "$work/table.pdf" "$work/chem.whl" \
    "$work/database.txt" "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$work/inputs/features.npz" "$r/inputs/features.npz"
```

### Raw arrays

**PRELIMINARY / EXPLORATORY** · Prediction columns index all panel rows. Reference scores are fit × query. Routes are query × training wording × evaluation wording with the last two axes flattened. The pre-run file names scoring and geometry arms. For each panel, indices point to the full queries. Group order follows sorted cell labels with groups smaller than four skipped. Ordering credit has axes group × arm × draw, reference credit group × draw, geometry arm × draw. The identity draw is first. The post hoc influence archive refers to full query indices and stores neighbor credits by geometry arm × eligible anchor × draw.

Selection was locked at 08636bd, inputs at 0723417, scoring at c5026aa and post hoc inspection at 4c5e28a. Raw archives landed at 0723417, 7600181, 876f1f4 and 7b4aafb respectively. Each stage replayed twice with matching data bytes at its lock. Later checkouts change the recorded commit and dependent checksums. See [independent checks](REVIEW.md).
