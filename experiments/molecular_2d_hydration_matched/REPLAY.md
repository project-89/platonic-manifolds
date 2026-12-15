# Replaying I5H

**PRELIMINARY / EXPLORATORY** · The two builds of the panel, new embedded structures, Qwen states, standalone ZeroNN representations and all primary scores matched byte for byte. The post hoc wording grid also reproduced twice. Use the [I5G numerical environment](../molecular_2d_hydration/REPLAY.md) including Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, NetworkX 3.4.2 and RDKit 2025.09.1. Use a clean Platonic Manifolds checkout and a new external directory. Floating-point differences can occur with other builds.

## Archived scores without an LLM or GPU

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_matched
r=results/molecular_2d_hydration_matched
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_matched"
python -B -m "$m.report"
python -B -m "$m.wording"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
for f in "$r"/scores/*.npz; do
    cmp "$f" "$work/scores/$(basename "$f")"
done
python -B -m "$m.report" "$work/scores" --write
python -B -m "$m.wording" --run "$work/wording"
cmp "$r/wording/scores.npz" "$work/wording/scores.npz"
```

[Lean verification](lean/README.md) is separate. New commits change the pre-run records and seals. Compare numerical files directly.

## Sources and feature extraction

**PRELIMINARY / EXPLORATORY** · Source constants from [R. Sander (2023)](https://doi.org/10.5194/acp-23-10901-2023), [SQL download](https://www.henrys-law.org/henry/download.html). We parsed the archive as text and converted SI solubilities to energies. See [the selection protocol](PROTOCOL.md). The source line numbers identify the original measurements and bibliographic keys in the SQL file. The [PubChem structure pages](../../results/molecular_2d_hydration_matched/structures/manifest.json) are archived for deterministic replay. For each offset filename, [sources.py](sources.py) uses a sorted list of distinct full keys with a note-free M entry, 48 consecutive keys per page, comma-separated in the PUG REST URL. We retained only exact-key matches. No endpoint predictions were retrieved. The conversion cross-check and the small additional panels use [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6) by Mobley, Guthrie and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), filtered and paired as described.

Use the BASE, SUBSPACE, DUAL, ASPECTS, PAIRED, QWEN and WEIGHTS locations in the [I5G replay](../molecular_2d_hydration/REPLAY.md). The verified first two Qwen2.5-7B shards are needed only to reproduce ten anonymous phrase states on Apple Metal.

```sh
curl -fsSL https://www.henrys-law.org/henry_data/henry_5.0.0_sql.zip -o "$work/sander.zip"
url=https://raw.githubusercontent.com/MobleyLab/FreeSolv/6c7d19b4b565537365ffd22006aa2cd4643200c6/database.txt
curl -fsSL "$url" -o "$work/database.txt"
python -B -m "$m.panel" "$work/panel" "$work/sander.zip" "$work/database.txt" \
    "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$r/panel/panel.json" "$work/panel/panel.json"
cmp "$r/texts.json" "$work/panel/texts.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$r/features.npz" "$work/inputs/features.npz"
i5f=experiments.molecular_2d_properties
mkdir "$work/weights"
ln -s "$WEIGHTS/model-00001-of-00004.safetensors" "$work/weights/"
python -B -m "$i5f.getweights" "$work/weights" < "$WEIGHTS/model-00002-of-00004.safetensors"
python -B -m "$i5f.qwen" "$QWEN" "$work/weights" "$r/texts.json" "$work/qwen.npz"
cmp "$r/qwen.npz" "$work/qwen.npz"
```

## Indexing and locks

**PRELIMINARY / EXPLORATORY** · Consecutive rows in each panel form a pair. Pair order is Henry (0–18), unused FreeSolv (19–21), rematched earlier tests (22–54). The two phrase families in each file index four routes in AA, AB, BA, BB order or CC, CD, DC, DD order. Remaining axes are fit (real then swapped) and pair. Assignment arrays hold both crossed directions, all 120 permutations and the 55 pairs. Only the 24 permutations fixing the nonnegative band enter ranks. The exploratory wording array has axes reference wording, test wording, primary pair. Setup records the zero-based offsets, order strata and sensitivity mask.

**PRELIMINARY / EXPLORATORY** · Selection and Qwen extraction ran at e578a5d, insertion at 30910bd. Protocol ef06380 and inputs be41afb preceded the scoring lock bb01515. Scores were archived at 7f095d0. The later wording grid ran at e788206 and was archived at c484536.
