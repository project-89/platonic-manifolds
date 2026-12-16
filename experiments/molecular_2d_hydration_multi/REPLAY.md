# Replaying I5L

**PRELIMINARY / EXPLORATORY** · Use a clean Platonic Manifolds checkout and the [I5G numerical environment](../molecular_2d_hydration/REPLAY.md). The saved inputs suffice for an offline CPU replay. Leave the originals intact and use a new external directory. Numerical libraries and hardware can affect floating-point results.

## Offline analysis

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_multi
r=results/molecular_2d_hydration_multi
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_multi"
python -B -m "$m.report"
python -B -m "$m.wording"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
python -B -m "$m.wording" "$work/wording"
for stage in scores wording; do
    for f in "$r/$stage"/*.npz; do
        cmp "$f" "$work/$stage/$(basename "$f")"
    done
done
python - "$r" "$work" <<'PY'
from pathlib import Path
import json,sys
for stage,key in (("scores","seal"),("wording","pre_run_bundle_sha256")):
    a,b = [json.loads((Path(d)/stage/"report.json").read_bytes()) for d in sys.argv[1:]]
    for entry in (a,b):
        entry.pop(key)
    assert a==b
PY
```

**PROVEN (Lean 4)** · Run the [kernel checker](lean/README.md) separately against pinned mathlib. It certifies the algebraic controls only.

## Measurements and attribution

**PRELIMINARY / EXPLORATORY** · We matched identity keys, summarized retained measurements and derived bands and comparison sets. Preserve source conditions separately from the code license.

- Jean-Claude Bradley, Andrew Lang and Antony Williams, [Jean-Claude Bradley Double Plus Good Melting Point Dataset v1](https://doi.org/10.6084/m9.figshare.1031638.v1). We use the published mpC, count, extrema and worksheet row. The file digest is pinned in [panel.py](panel.py). Multiple curated records need not come from separate laboratories.
- [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6) provides the I5G references. Only experimental values are used. Retain the per-row citations. The test data use R. Sander's [compilation v5](https://doi.org/10.5194/acp-23-10901-2023), CC BY 4.0, and R.-U. Ebert, R. Kühne and G. Schüürmann's [Table S4](https://doi.org/10.1021/acs.est.2c05623), CC BY-NC 4.0. See [I5I attribution and data instructions](../molecular_2d_hydration_families/REPLAY.md#data-and-attribution) for the structure index, table parsing limitations, terms and pinned downloads. Reuse only direct type M and type 1 rows. Sander measurements are converted from Henry constants and UFZ from air–water partition values. The derived hydration quantities are subject to uncertainty and possible shared underlying literature.
- Use the same external paths as I5I for prior-history exclusion and molecular insertion. Follow [I5K](../molecular_2d_hydration_language/REPLAY.md#rebuild-the-language-inputs) for the standalone atlas, Qwen configuration and tokenizer files. The optional Qwen rebuild requires the [recorded Metal environment](../../results/molecular_2d_hydration_multi/qwen.json) and streams the two pinned public shards through RAM. It verifies all shard bytes, reproduces 20 previous states and checks agreement of two extractions of the 54 new descriptions. No model training or cloud runtime is required.

```sh
# Download the four I5I files to the external work directory first.
curl -fsSL https://ndownloader.figshare.com/files/1503991 -o "$work/bradley.xlsx"
python -B -m "$m.panel" "$work/panel" "$work/bradley.xlsx" "$work/sander.zip" "$work/table.pdf" \
    "$work/chem.whl" "$work/database.txt" "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$work/features"
python -B -m "$m.language" "$BASE" "$QWEN" "$work/language"
python -B -m "$m.stream" "$QWEN" "$work/qwen"
for k in features language qwen; do cmp "$r/$k.npz" "$work/$k/$k.npz"; done
```

## Archive layout and custody

**PRELIMINARY / EXPLORATORY** · Phrase rows use A–F then cell number (three times hydration band plus melting band). Panel rows index all 150 reference candidates then 55 fresh candidates. Only the selected 120 fitting molecules enter the basis and rotation. The setup file stores their pairs first, followed by 20 melting and 13 hydration comparisons, then the six overlapping size reversals. Each margin file has molecular view × draw × test comparison, with draw zero observed. Routes are view × three fit wordings × three evaluation wordings × test comparison. Geometry files have axes view × raw/adjusted × draw × target × three evaluation wordings. The random seed groups are averaged after scoring. The wording archive is separate and excludes the six extra reversals.

**PRELIMINARY / EXPLORATORY** · Wording and extraction code were frozen at fb95965, panel at db89fce, insertion at 9552cc0, protocol and scoring at 2b253e2, and primary results at 2d4b550. The post hoc diagnostic was locked at 0dd6ed3. Two builds each matched byte-for-byte on panel, language, physical arrays, primary results and separate wording results at their respective commits. A later checkout changes pre-run commit fields and downstream seals. [Checksums](../../results/molecular_2d_hydration_multi/receipts.sha256) cover the archived inputs, runs and figure.
