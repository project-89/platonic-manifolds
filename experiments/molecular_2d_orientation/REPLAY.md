# Replaying the fixed-span orientation test

**PRELIMINARY / EXPLORATORY** · Run from the Platonic Manifolds root in a clean checkout using the [I5 numerical environment](../molecular_2d_replication_gpu/REPLAY.md). Use the posted arrays for CPU scoring. The panel, features and language states can also be rebuilt from the same input caches as [I5D](../molecular_2d_differences/REPLAY.md). Different devices and BLAS implementations may change floating-point results.

## From the archive

```sh
m=experiments.molecular_2d_orientation
r=results/molecular_2d_orientation
work=$(mktemp -d)
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_orientation"
python -B -m "$m.report"
python -B -m "$m.view"
python -B -m "$m.measure" "$r" "$work/scores"
for file in "$r"/scores/*.npz; do
    cmp "$file" "$work/scores/$(basename "$file")" || exit 1
done
```

**PROVEN (Lean 4)** · Run `python3 -B experiments/molecular_2d_orientation/lean/check.py` against the pinned Foundation environment. The [explanation](lean/README.md) gives the scope and hypotheses.

## From the pinned inputs

**PRELIMINARY / EXPLORATORY** · Use the [I5D directory definitions and prerequisites](../molecular_2d_differences/REPLAY.md). SOURCE holds the original 17 ChEMBL inventory pages. BASE includes the fixed graph inputs and ZeroNN atlas. The Qwen tokenizer, configuration and index come from QWEN. WEIGHTS contains shards one and two of the original Qwen2.5-7B checkpoint. Use the [recorded Torch environment](../../results/molecular_2d_orientation/qwen.json) for the Qwen step. The remaining steps use Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.1 and NetworkX 3.4.2.

```sh
python -B -m "$m.panel" "$work/panel" "$SOURCE" "$QWEN" "$BASE" \
    "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$QWEN" "$work/fresh"
python -B -m experiments.molecular_2d_contrasts.qwen "$QWEN" "$WEIGHTS" \
    "$work/fresh/prompts.npz" "$work/fresh/qwen.npz"
for file in charts.npz prompts.npz features/features.npz qwen.npz; do
    cmp "$work/fresh/$file" "$r/$file" || exit 1
done
python -B -m "$m.measure" "$work/fresh" "$work/fresh/scores"
python -B -m "$m.report" "$work/fresh" --write
```

The panel was fixed at 0c37630, the inputs at dfe7e5b and the protocol at ec64932. Later checkouts record a different Git commit. Compare numerical files directly. The [panel](../../results/molecular_2d_orientation/panel/panel.json) is a selected and annotated subset of [ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/about), release 37, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## Row conventions

**PRELIMINARY / EXPLORATORY** · In each score file, columns are in panel order with both directions of each pair adjacent. The first 390 columns are same-stem queries. The next 772 are different-stem queries. Each directed margin is the correct dot product minus its alternative. The matched map is row zero. The main files contain 999 uniform permutations followed by 199 blocked permutations. Controls use only the first 199 uniform draws. In setup.npz, index holds the two 96-row selectors in local and individual order, permutations acts on positions within a selector, lengths gives Qwen subject lengths for the local selector, and the calibration rows give fold, inner product and squared offset per reference.

The stored distance is between the two normalized source projections. The target length is the norm of the candidate difference in the 256D chart. The projected length is its norm in the 96D target span. Divide the sum of the two role margins by distance times the appropriate target length for each cosine. The primary margin is the mean of the two role margins. Only the two signed role scores determine accuracy. The corresponding [Lean identity](lean/README.md) applies to the projected target length.
