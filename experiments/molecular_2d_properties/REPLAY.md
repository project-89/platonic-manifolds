# I5F replay

**PRELIMINARY / EXPLORATORY** · Run inside a clean Platonic Manifolds checkout with an external work directory. Use the [I5 numerical environment](../molecular_2d_replication_gpu/REPLAY.md) with Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1 and RDKit 2025.09.1. The numerical archive includes all features and language states, so replaying the scores needs no GPU, model checkpoint or external service.

## Archived scores

```sh
m=experiments.molecular_2d_properties
r=results/molecular_2d_properties
work=$(mktemp -d)
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_properties"
python -B -m "$m.report"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
for file in "$r"/scores/*.npz; do
    cmp "$work/scores/$(basename "$file")" "$file" || exit 1
done
python -B -m "$m.report" "$work/scores" --write
```

Later runs record their own Git commit. Compare arrays directly across commits. Different numerical environments can cause floating-point differences. See [the proof notes](lean/README.md) for the separate kernel verification.

## Rebuilding the anonymous inputs

The [historical inputs](../molecular_2d_differences/REPLAY.md) provide BASE, SUBSPACE, DUAL, ASPECTS, PAIRED and QWEN. BASE also includes the [description CSV and 1,024D atlas](../molecular_2d_matrix/PROTOCOL.md). QWEN contains the pinned 7B tokenizer, configuration and index. The [panel](../../results/molecular_2d_properties/panel/panel.json) records the source revision, zero-based CSV row after the header, original standardized SMILES, connectivity key and sanitized property phrase. The data come from the [PubChem molecule-text export](https://huggingface.co/datasets/liuganghuggingface/pubchem-mol-text/tree/3314680bb34241083e5edf9cc1c6b87c0be6e934). The original text table is shared with earlier studies. Its SHA-256 is pinned. The selected molecular identities are disjoint.

```sh
python -B -m "$m.panel" "$work/panel" "$QWEN" "$BASE" \
    "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$work/inputs/features.npz" "$r/features.npz"
```

To rebuild Qwen states use the [recorded Torch environment](../../results/molecular_2d_properties/qwen.json) on Apple Metal. The model and both input shard hashes are pinned in [models.json](../molecular_2d_gpu/models.json). WEIGHTS holds the first two shards of Qwen/Qwen2.5-7B at revision d149729398750b98c0af14eb82c78cfe92750796. The extractor accepts the second shard on standard input. It verifies every byte while retaining just the three required tensors. The subset hash is also pinned.

```sh
mkdir "$work/weights"
ln -s "$WEIGHTS/model-00001-of-00004.safetensors" "$work/weights/"
python -B -m "$m.getweights" "$work/weights" < "$WEIGHTS/model-00002-of-00004.safetensors"
python -B -m "$m.qwen" "$QWEN" "$work/weights" "$r/panel/panel.json" "$work/qwen.npz"
cmp "$work/qwen.npz" "$r/qwen.npz"
```

## Array conventions

The first 96 panel rows are paired references. The remaining rows are 48 disjoint groups of four in liquid, liquid, solid, solid order. In each score archive the axes are fit, group, molecular query and candidate text. The diagonal is correct. Row zero is the real pairing. The next 999 rows are uniform shuffles, then 999 constrained shuffles. Controls use the first 199 of each bank. The setup archive holds the exact reference permutations, state labels and class-only baselines. The four-query score identity uses both directions of each comparison.

## Run history

**PRELIMINARY / EXPLORATORY** · Selection used bc5c9bb. Feature preparation and Qwen extraction ran from b11217b. The protocol was locked at 3f13fb8 and the scoring implementation at c63741d. Panel preparation, molecular and language extraction, all raw score files and the reported summary were reproduced byte for byte in the recorded environment. The small post hoc check used 2106a73. Run `python -B -m experiments.molecular_2d_properties.forms` to verify it. Pair indices there start at zero in the test set, with the liquid pair first in each block. The partition uses the same LIQUID and SOLID vocabulary as the panel script. It reuses the original within-state shuffles.
