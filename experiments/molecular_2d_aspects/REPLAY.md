# Replay M2D-L3C

**PRELIMINARY / EXPLORATORY** · The primary extraction and all summary
files replayed byte for byte. The expanded split also reproduced from
the pinned exports, including the masked texts, curation and query
features. Use [M2D-06A dependencies](../molecular_2d_matrix/REPLAY.md).
Pin the same ARM64 Mac, Accelerate and Python stack for identical bytes.
Run from the Platonic Manifolds root with a new output folder each time.

## Tracked records

No external data or weights are needed for the numerical reanalysis.
The tests require the Python dependencies. The final two commands
need the [pinned Foundation checkout](lean/README.md).

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
a=experiments.molecular_2d_aspects
u=experiments/molecular_2d_aspects
r=results/molecular_2d_aspects
src=$PWD
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m unittest "$a.test_aspects" "$a.test_shared" \
  experiments.molecular_2d_multiview.test_multiview \
  experiments.molecular_2d_subspace.test_geometry \
  experiments.molecular_2d_matrix.test_matrix
python -m "$a.analyze" "$r/raw" "$work/analysis"
diff -rq "$r/analysis" "$work/analysis"
python -m "$a.shared" "$r/raw" "$work/shared"
diff -rq "$r/shared" "$work/shared"
python -m "$a.report" "$r" "$work/aspects.html"
cmp "$r/aspects.html" "$work/aspects.html"
python -B "$u/lean/check.py"
python -B "$u/lean/check.py" --localization
```

[Raw tables](../../results/molecular_2d_aspects/raw/) store CIDs, fit
and panel indices, panel-local matched pairs, descriptor and packed
fingerprint rows, unit live and fixed coordinates and lengths. Each
dictionary NPZ contains strict upper triangles of cosine Grams in NumPy
order. Reinstate a unit diagonal. CS and NS identify structural passages
from ChEBI and NCIt, CF and NF functional passages. Unsplit masked views
use chebi and ncit. The recorded molecular directions refer to the
diagonalized M2D-06A bath. Subtract the stored fit mean before projection.
Axis signs in the JSON orient each fit descriptor correlation positive.
The saved covariance singular values use the unscaled centered product.

## Full reconstruction

Set base, recent and pinned to the [three L3B input directories](../molecular_2d_multiview/REPLAY.md).
Use the same data releases and verify their digests. The local cache
directory `m2d_aspects.545KypGN` holds the common panel in `panel`,
final input in `extended`, repeat selection in `repanel`, locked raw
and analysis directories, repeated extractions and the original text
review files. The tracked offset lists in curation.json and additional.json
are sufficient to reapply every decision to the pinned prose. Supplement
candidates were enumerated before scoring in CID order from initially
single-topic pairs, excluding earlier connectivity and text matches,
common-cohort connectivity, multi-ring scaffolds and passage repeats.
Masked source passages remain in the local cache. Compiler products
are machine-specific and excluded from manifests.

```sh
: "${base:?M2D-06A root}" "${recent:?L3A complete}" "${pinned:?L3B pinned exports}"
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach dc76805
python -m "$a.prepare" "$pinned" "$base" "$recent" "$work/common"
cmp "$src/$r/common/manifest.json" "$work/common/manifest.json"
git switch --detach 63b16ed
python -m "$a.prepare" "$pinned" "$base" "$recent" "$work/extended"
cmp "$src/$r/panel/manifest.json" "$work/extended/manifest.json"
git switch --detach 00fde4e
python -m "$a.study" "$base" "$work/extended" "$work/raw"
cmp "$src/$r/raw/manifest.json" "$work/raw/manifest.json"
python -O -m "$a.analyze" "$work/raw" "$work/reanalysis"
diff -rq "$src/$r/analysis" "$work/reanalysis"
git switch --detach 52d8d21
python -O -m "$a.shared" "$work/raw" "$work/reshared"
diff -rq "$src/$r/shared" "$work/reshared"
```

**PRELIMINARY / EXPLORATORY** · The pre-score checks used 27 tests in
normal and optimized Python. An initial test command referenced an
incorrect older test module name, corrected above before scoring.
The final suite adds an independent diagonalization of the mean
projector and rechecks the saved direction and correlations. See the
[post-run audit](REVIEW_POST.md) for the separate numerical refit of the
primary results. The [post hoc localization](POSTHOC.md) is separate
from that review.

## Pins

- Common selection `dc76805`, expanded selection `63b16ed`, primary
  extraction and analysis `00fde4e`, additional localization `52d8d21`.
- **PROVEN (Lean 4)** · Overlap `2eafdb9` and localization `147c302`
  have separate receipts. See [proof scope](lean/README.md).
- Pre-run bundle SHA-256
  `233ef81bddfdab2d74fdba91c8c5f35f53170039c3c6e7d86df2dc91e06db75a`.
- [Receipt list](../../results/molecular_2d_aspects/receipts.sha256) SHA-256
  `b6a84bdc165e46dd458798c83300edaaed489bf04daffc258282a1a2093cba9f`.
