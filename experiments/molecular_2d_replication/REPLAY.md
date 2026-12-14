# Reproduce M2D-L3D

**PRELIMINARY / EXPLORATORY** · Use the [M2D-06A environment](../molecular_2d_matrix/REPLAY.md)
plus NetworkX 3.4.2. Reuse the pinned ARM64 Accelerate environment for
bit-exact replay. Run from the Platonic Manifolds root. Use a new
output directory per attempt. Selection, raw records, analysis and
optimized Python replay were checked byte for byte. Libraries compiled
by clang++ are excluded from manifests.

## From the archived tables alone

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_replication
v=experiments/molecular_2d_replication
r=results/molecular_2d_replication
work=$(mktemp -d)
src=$PWD
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m unittest "$x.test_replication" experiments.molecular_2d_aspects.test_aspects \
  experiments.molecular_2d_aspects.test_shared experiments.molecular_2d_multiview.test_multiview \
  experiments.molecular_2d_subspace.test_geometry experiments.molecular_2d_matrix.test_matrix
python -m "$x.precision" "$work/precision.json"
cmp "$r/precision.json" "$work/precision.json"
python -m "$x.analyze" "$r/raw" "$work/analysis"
diff -rq "$r/analysis" "$work/analysis"
python -m "$x.coverage" "$r" "$work/coverage.json"
cmp "$r/coverage.json" "$work/coverage.json"
python -m "$x.report" "$r" "$work/replication.html"
cmp "$r/replication.html" "$work/replication.html"
python -B "$v/lean/check.py"
```

The final command needs the [pinned Foundation build](lean/README.md).
L3C raw tables supply only the fit rows to the scoring run. The planning
script separately reconstructs uncertainty from the old test set.

The [panel](../../results/molecular_2d_replication/panel/selection.json)
lists source IDs in molecular row order. n denotes NCIt targets (PubChem
CID), c denotes ChEBI targets. A and B are disjoint matched panels.
Within each, adjacent rows are pairs. s means structure and f means
function. The raw language NPZ stores strict upper triangles with unit
diagonal implicit, lexical nuisance columns in U-centered triangle
order, and tokenizer lengths. The score tensors have axes (nA, nB, cA,
cB) × target (s, f) × selected directions (s, f) × metric (raw,
matched, adjusted). The same metric order applies to the leave-one-pair-out
arrays and coverage diagnostic. Both panels and every score are retained.

## From pinned text and structures

Use [L3C inputs](../molecular_2d_aspects/REPLAY.md) for base, recent,
dual (the parent of pinned, panel and coverage), and aspects (the
expanded L3C selection). In the local Platonic Manifolds cache,
`m2d_replication.xDgP36Q3` holds the new `pubchem` lookups,
`inventory`, `paired`, review records and repeated runs. The lookup
script accepts the earlier pinned folder and a fresh destination.
Public data can change. Compare the output to
[extra.json](../../results/molecular_2d_replication/extra.json)
before use. Input passages remain local. Tracked curation decisions
give hashes, substring offsets and exclusions.

```sh
: "${base:?matrix}" "${recent:?L3A complete}" "${dual:?L3B}" "${aspects:?L3C extended}"
# To fetch again if the original responses are unavailable
# python -m "$x.acquire" "$dual/pinned" "$work/pubchem"
# extra=$work/pubchem
: "${extra:?additional property responses}"
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach b326778
python -m "$x.inventory" "$base" "$recent" "$dual" "$aspects" "$extra" "$work/inventory"
cmp "$src/$r/inventory/manifest.json" "$work/inventory/manifest.json"
git switch --detach a88567b
python -m "$x.prepare" "$base" "$recent" "$dual" "$aspects" "$work/inventory" "$work/paired"
cmp "$src/$r/panel/manifest.json" "$work/paired/manifest.json"
git switch --detach 9a9133d
python -m "$x.study" "$base" "$aspects" "$work/paired" "$work/raw"
cmp "$src/$r/raw/manifest.json" "$work/raw/manifest.json"
python -O -m "$x.analyze" "$work/raw" "$work/reanalysis"
diff -rq "$src/$r/analysis" "$work/reanalysis"
```

## Provenance

The initial integer-program selection at `ad945cd` stalled before producing
a panel. The stopped attempt and lock are retained in the local cache
under `panel`. Weighted Blossom at `a88567b` kept the eligibility and
minimum-distance objective with 1e−9 cost rounding. No scores were seen.
A synthetic test initially made the target identical to a wording control.
The residual correctly vanished. The test now checks that condition and
uses separate inputs for the positive case. All 33 tests passed with
and without Python optimization. Prior attempts and logs remain local.

- **PROVEN (Lean 4)** · `cd6f0f9`, [receipt](lean/receipt.json).
- Pre-run SHA-256
  `431129535f4cce3919d237045f8d688b39028c4cf0b4569db21efd83a6d37789`.
- [Result checksums](../../results/molecular_2d_replication/receipts.sha256)
  SHA-256 `a4502ffdf0033a59c299a46c7952f0633eefd84104e679a374c77fc2b67fcffa`.
