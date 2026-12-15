# Replaying I5D

**PRELIMINARY / EXPLORATORY** · Both scoring passes and both local Qwen extractions reproduced exactly. The CPU path checks the result using the saved arrays without a GPU or network. Start in a clean leaf checkout with the [I5 environment](../molecular_2d_replication_gpu/REPLAY.md). We used Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.1 and single-threaded linear algebra. Other devices or BLAS builds can produce floating-point differences.

## Archived results

```sh
m=experiments.molecular_2d_differences
r=results/molecular_2d_differences
work=$(mktemp -d)
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_selection" "$m.test_measure" \
    experiments.molecular_2d_contrasts.test_contrasts experiments.molecular_2d_coverage.test_selection
python -B -m "$m.report"
python -B -m "$m.measure" "$r" "$work/scores"
for name in margins.npz geometry.npz previous.npz; do
    cmp "$work/scores/$name" "$r/scores/$name" || exit 1
done
python -B -m "$m.direction"
python -B -m "$m.view"
```

**PROVEN (Lean 4)** · See [pair coverage](lean/README.md) and the post hoc [margin identities](lean/ROTATION.md) for the Foundation pin, scope and the two kernel checks.

## From source inventories

**PRELIMINARY / EXPLORATORY** · Use the [I5C source directories](../molecular_2d_contrasts/REPLAY.md), including all 17 clinical inventory pages, the frozen I5 references, graph, atlas and both tokenizer manifests. ASPECTS points to the extended directory and PAIRED to the paired directory. Use the [recorded local Torch environment](../../results/molecular_2d_differences/qwen.json) for the Qwen command, with the Qwen2.5-7B config and index in QWEN and the first two pinned shards in WEIGHTS. Run the other steps in the numerical environment above.

```sh
python -B -m "$m.panel" "$work/panel" "$SOURCE" "$QWEN" "$BASE" \
    "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$work/panel/panel.json" "$r/panel/panel.json"
python -B -m "$m.selection" "$work/selection.json"
python -B - "$work/selection.json" "$r/selection.json" <<'PY'
import json, sys
a, b = (json.load(open(k)) for k in sys.argv[1:])
a.pop("commit")
b.pop("commit")
assert a == b
PY
python -B -m "$m.prepare" "$BASE" "$QWEN" "$work/fresh"
python -B -m experiments.molecular_2d_contrasts.qwen "$QWEN" "$WEIGHTS" \
    "$work/fresh/prompts.npz" "$work/fresh/qwen.npz"
for name in charts.npz prompts.npz qwen.npz features/features.npz; do
    cmp "$work/fresh/$name" "$r/$name" || exit 1
done
python -B -m "$m.measure" "$work/fresh" "$work/fresh/scores"
python -B -m "$m.report" "$work/fresh" --write
```

**PRELIMINARY / EXPLORATORY** · The design reader uses the pinned copies of the panel and selection. Commits for panel, selection, features and Qwen were 9447f81, ec94209, 0735d6f and 09adb28. All 768 Qwen references were extracted together with the new rows. Raw agreement with the prior CUDA references had mean cosine 0.999942 and minimum 0.999911. Scoring at fa5742b stopped on [one SVD failure](../../results/molecular_2d_differences/attempt_fa5742b/README.md), then 1af25ec stopped on [a historical key](../../results/molecular_2d_differences/attempt_1af25ec/README.md). At ec79099 the same projections ran to completion, including one fallback to gesvd. The [post hoc analysis](direction.py) used 64460ed. Later checkouts change the recorded commit, so compare the numerical files directly. Compiled feature helpers are rebuilt from source.

## Reading the arrays

**PRELIMINARY / EXPLORATORY** · In [margins.npz](../../results/molecular_2d_differences/scores/margins.npz) each column is the correct candidate score minus an alternative. The edge indices are into [panel.json](../../results/molecular_2d_differences/panel/panel.json). The first 1,554 columns are the 259 triples in both directions, followed by 260 columns for the 130 pairs. The 30-fit arrays start with local five, individual, local one, local 25, raw five and centered, followed by the 24 random fits. The two-selector controls retain local five then individual. The [post hoc rows](../../results/molecular_2d_differences/direction/rows.npz) use the 907 unordered pairs, smaller row index first. Their margin sums correspond to the two opposite assignments. Only the normalized predictions determine retrieval.

The [test panel](../../results/molecular_2d_differences/panel/panel.json) and [reference roster](../../results/molecular_2d_differences/anchors_96.csv) are selected and annotated subsets of the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The test inventory uses release 37. The roster resolves existing [cohort identifiers](../r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json) after measurement. No 3D coordinates enter selection or scoring.
