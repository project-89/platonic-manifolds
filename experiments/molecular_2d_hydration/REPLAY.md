# Replaying I5G

**PRELIMINARY / EXPLORATORY** · All ten Qwen inputs, the panel, the physical and ZeroNN arrays, and the complete paired score archives were built twice with identical bytes. The archived analysis uses Python 3.11.7 with NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.1 and NetworkX 3.4.2. Use the [I5 environment](../molecular_2d_replication_gpu/REPLAY.md). Other platforms and numerical libraries may introduce roundoff differences.

## Scoring from saved arrays

Start from a clean leaf checkout. The following needs no LLM checkpoint or GPU.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration
r=results/molecular_2d_hydration
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_hydration"
python -B -m "$m.report"
python -B -m "$m.diagnostics"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
for f in "$r"/scores/*.npz; do
    cmp "$f" "$work/scores/$(basename "$f")"
done
python -B -m "$m.report" "$work/scores" --write
```

The locked commit is recorded in each pre-run bundle. On later commits the bundle and seals change, so compare the raw arrays and statistics. [Lean replay](lean/README.md) is separate.

## Rebuild the source views

Use the same BASE, SUBSPACE, DUAL, ASPECTS, PAIRED, QWEN and two verified weight shards as [I5F](../molecular_2d_properties/REPLAY.md). Source data from [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6), Mobley, Guthrie and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Extracted the experimental columns, retained the reported reference identifiers, filtered structures and added band labels, pair order and verbalizations. No author endorsement is implied. The input SHA-256 is pinned in [panel.py](panel.py).

```sh
url=https://raw.githubusercontent.com/MobleyLab/FreeSolv/6c7d19b4b565537365ffd22006aa2cd4643200c6/database.txt
curl -fsSL "$url" -o "$work/database.txt"
python -B -m "$m.panel" "$work/panel" "$work/database.txt" "$BASE" \
    "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
cmp "$work/panel/texts.json" "$r/panel/texts.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$work/inputs/features.npz" "$r/features.npz"
```

To reproduce the ten Qwen vectors use Apple Metal and the [recorded environment](../../results/molecular_2d_hydration/qwen.json). The I5F utility verifies both full checkpoint shards. Use the first shard directly and retain only the required block-seven tensors from the second.

```sh
i5f=experiments.molecular_2d_properties
mkdir "$work/weights"
ln -s "$WEIGHTS/model-00001-of-00004.safetensors" "$work/weights/"
python -B -m "$i5f.getweights" "$work/weights" < "$WEIGHTS/model-00002-of-00004.safetensors"
python -B -m "$i5f.qwen" "$QWEN" "$work/weights" "$r/panel/texts.json" "$work/qwen.npz"
cmp "$work/qwen.npz" "$r/qwen.npz"
```

## Archive layout

**PRELIMINARY / EXPLORATORY** · Consecutive rows form a pair, first 48 reference pairs then 121 test pairs. The language tables contain five A phrases followed by five B phrases, each ordered by increasing free energy. The score axes are route (AA, AB, BA, BB), fit (real, then 999 paired swaps or 199 for controls), and test pair. The assignment axes are crossed direction (AB, BA), permutation, and test pair. Setup holds bands, swaps and permutations in evaluation order plus the two scalar controls. Post hoc diagnostics use zero-based indices into test pairs.

**PRELIMINARY / EXPLORATORY** · Selection ran at 4b8c561, physical and atlas inputs at d48dc21, Qwen at 14a9f10. Input receipts were archived at 30f8edb. Scoring ran at 8a8c3ff and was archived at e7a1e74. Post hoc partitions were specified at 0376a18.
