# Reproduce M2D-L3B

**PRELIMINARY / EXPLORATORY** · Use the [M2D-06A dependencies](../molecular_2d_matrix/REPLAY.md).
For exact bytes use the same Python, library versions and Apple ARM64
Accelerate environment. Use a fresh directory per attempt.

## Tracked records only

Run in the Platonic Manifolds repository. No source downloads are needed
for these calculations. The final Lean command needs the pinned Foundation
and Mathlib environment in the [proof guide](lean/README.md).

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
a=experiments.molecular_2d_multiview
h=experiments/molecular_2d_multiview
r=results/molecular_2d_multiview
work=$(mktemp -d)
src=$PWD
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m unittest "$a.test_multiview"
python -O -m unittest "$a.test_multiview"
python -m "$a.analyze" "$r/raw" "$work/analysis"
diff -rq "$r/analysis" "$work/analysis"
python -m "$a.report" "$r" "$work/multiview.html"
cmp "$r/multiview.html" "$work/multiview.html"
python -B "$h/lean/check.py"
```

Each [raw NPZ](../../results/molecular_2d_multiview/raw/) stores the
ordered CIDs, matched row indices, unscaled property values and
strict upper triangles in NumPy row order. The diagonal of each
within-view Gram equals one. The array named `structure` uses live CLR.
For a language view T, `atlas_T` and `counts_T` are the atlas and
count Grams. Each Gaussian and frequency control also has its own
Gram. The cross-text arrays store two columns per matched molecule,
first the same text identity and then the partner's identity. The
[summary](../../results/molecular_2d_multiview/analysis/summary.json)
provides the column order for each 4,095-row swap archive. Nulls
and adjusted probabilities are technical records. The primary set
falls below the minimum sample size for statistical conclusions.

## Rebuild from frozen source exports and the 100k bath

The local Platonic Manifolds cache has these run directories.

- `m2d_matrix.7YpUddXO` for the original M2D-06A working set.
- `m2d_subspace.ocQus9Fj/complete` for the accepted M2D-L3A inputs.
- `m2d_multiview.Ye7iB6RF/pinned` for the 47 responses and ChEBI SDF.
  Original ChEBI files are retained separately in `ebi`. The former
  PubChem-only probe in `export` stopped at a batch with no description
  response. [Probe code](probe.py) and failed responses are preserved.
  No probe description was substituted for a ChEBI definition.

Set `base`, `recent` and `pinned` to the absolute directories above or
their reconstructed equivalents. Use the earlier [matrix](../molecular_2d_matrix/REPLAY.md)
and [subspace](../molecular_2d_subspace/REPLAY.md) replay guides as needed.

```sh
: "${base:?M2D-06A root}" "${recent:?accepted L3A inputs}" "${pinned:?pinned exports}"
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 9377b51
python -m "$a.prepare" "$pinned" "$base" "$recent" "$work/panel"
cmp "$work/panel/manifest.json" "$src/$r/panel/manifest.json"
git switch --detach 8a0da38
python -m "$a.prepare" "$pinned" "$base" "$recent" "$work/coverage" --exclude "$work/panel"
cmp "$work/coverage/manifest.json" "$src/$r/coverage/manifest.json"
git switch --detach 0c90ada
python -m "$a.study" "$base" "$work" "$work/raw"
cmp "$work/raw/manifest.json" "$src/$r/raw/manifest.json"
python -m "$a.analyze" "$work/raw" "$work/recomputed"
diff -rq "$src/$r/analysis" "$work/recomputed"
```

The [acquisition script](acquire.py) fetches PubChem by source and CID
into a new directory. Download the [ChEBI three-star SDF](https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_3_stars.sdf.gz)
alongside it. These public endpoints can change. Check against the
[PubChem hashes](../../results/molecular_2d_multiview/sources.json)
and [release 258 hash](../../results/molecular_2d_multiview/chebi.json)
before attempting an exact replay. An updated release is a new study.

**PRELIMINARY / EXPLORATORY** · A second extraction at `0c90ada` replayed
all numerical products from the fixed panels and bath. Optimized Python
also reproduced all summary bytes, CSV rows and sign-swap arrays.
The download and selection stages were held fixed. [Independent
calculation](REVIEW_POST.md) started with the saved Gram records.
