# Replaying I5B

**PRELIMINARY / EXPLORATORY** · The measurement ran twice on a clean local checkout at `0297b96dd6775756c3c8e5f995084687d672709c`. All raw matrices, selections and the run lock matched byte for byte. We used Python 3.11.7, NumPy 2.4.6 and SciPy 1.17.1 with the [I5A environment](../molecular_2d_anchors/REPLAY.md), including the archived Qwen 7B reference states. No GPU is needed. Different linear algebra libraries can affect floating point ties, especially in early volume selection.

## Verify the archive

Use the leaf repository root and the current reporting scripts.

```sh
m=experiments.molecular_2d_coverage
r=results/molecular_2d_coverage
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_selection"
python -B -m "$m.report" "$r"
python -B -m "$m.sensitivity" "$r"
python -B -m "$m.view" "$r"
```

The source geometry, test triples, selected sets, pair permutations and candidate score matrices are saved. Each random geometry file uses the corresponding [archived random score matrices](../../results/molecular_2d_anchors/) in path order. The random summaries are recomputed from those scores. The selection file records zero-based positions in the I5 train array. For subset runs each logged swap uses local positions in that run's sorted pool. The roster joins names to final indices after scoring. Its row order represents slots after exchanges, with no rank interpretation.

## Recompute the measurements

Use a clean checkout. The updated reporting scripts are independent of selection and scoring. The regenerated lock records the current Git commit, so compare its list of raw file hashes when replaying on a later commit.

```sh
work=$(mktemp -d)
python -B -m "$m.run" "$work/run"
python -B -m "$m.report" "$work/run" --write
python -B -m "$m.sensitivity" "$work/run" --write
python -B -m "$m.view" "$work/run" --write
python -B - "$r" "$work/run" <<'PY'
import json, sys
from pathlib import Path
a,b = map(Path,sys.argv[1:])
for key in ("files","i5","i5a"):
    assert json.loads((a/"lock.json").read_text())[key] == json.loads((b/"lock.json").read_text())[key]
for name in ("comparison.html","curves.csv","sensitivity.json","anchors_96.csv"):
    assert (a/name).read_bytes() == (b/name).read_bytes()
PY
```

**PROVEN (Lean 4)** · Verify the three geometric declarations using the [pinned checker](lean/README.md). The Lean proof is independent of the empirical replay.

## Inputs and attribution

The [I5 panel](../molecular_2d_replication_gpu/PROTOCOL.md) and [historical reference archive](../r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json) provide identifiers derived from the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The [96-row roster](../../results/molecular_2d_coverage/anchors_96.csv) is a reordered subset with new reference indices under the same license. No 3D coordinates enter selection or scoring.
