# Replaying the subject and scale comparison

## Story Emerging from the Data

The saved rankings let a reader check the shortlist result and vary
the cutoff without rebuilding a language atlas. A deeper replay starts
with the original discussions and the existing molecular panels. Keep
the panels and references fixed when changing the subject of the text.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Local CPU run on arm64 macOS 15.6.1,
Accelerate, Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, PyArrow 26.0.1,
tokenizers 0.23.3, RDKit 2025.09.1 and pytest 9.2.0. Use the same stack
and toolchain for byte identity. Start in the Platonic Manifolds root.

### Recompute from the tracked rows

~~~sh
set -e
export PYTHONHASHSEED=0 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
m=experiments.molecular_2d_domain
r=results/molecular_2d_domain
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m pytest -p no:cacheprovider --import-mode=importlib -q experiments/molecular_2d_{domain,matrix,subspace,multiview,aspects}
python -B -m "$m.analyze" "$r/raw" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -B -m "$m.sensitivity" "$r/raw" "$work/sensitivity.json"
cmp "$r/sensitivity.json" "$work/sensitivity.json"
python -B -m "$m.report" "$work/analysis" "$work/comparison.html"
cmp "$r/comparison.html" "$work/comparison.html"
~~~

Each raw NPZ key is a condition and a panel separated by a slash.
Arrays index live, fixed and shuffled views, then query, then counts
ahead, tied (including self), true cosine, local ahead and local tied.
Ignore the two local columns for cross-source comparisons. Direct
text-to-text records have only the first three columns and no view
axis. The count and random controls use the shared 10M mask. Permuted
suffixes identify draws, all at 1,024D. Accompanying JSON files hold
coverage, direct geometry and adjusted contributions. The test set order
is inherited from [L3A](../molecular_2d_subspace/REPLAY.md) and
[L3C](../molecular_2d_aspects/REPLAY.md). The latter orders both
description sources by the same molecule IDs. The sensitivity curves
are post hoc. The locked decision is a function only of the main
predeclared fields and is independent of those curves.

### Rebuild all dictionaries and rankings

Set `base` to the absolute [M2D-06A](../molecular_2d_matrix/REPLAY.md)
input root, `sub` to the L3A complete directory and `asp` to the L3C
extended directory. The corpus command retrieves missing pinned
[public shards](sources.json). Prepopulate the raw directory with the
six files named by site plus .parquet to work offline. The original
files contain per-post credits. They are retained outside Git with the
large token streams and full fitted dictionaries. The local cache key
is `domain_20261216`. All stages require fresh output directories.

~~~sh
: "${base:?matrix root}" "${sub:?complete L3A}" "${asp:?extended L3C}"
root=$PWD
git clone --local --quiet . "$work/locked"
cd "$work/locked"
git switch --detach acf5e32
python -B -m "$m.corpus" "$work/raw" "$base" "$sub" "$asp" "$work/panels"
cmp "$root/$r/panels/manifest.json" "$work/panels/manifest.json"
git switch --detach 4bd9009
python -B -m "$m.build" "$work/panels" "$work/banks"
cmp "$root/$r/banks/manifest.json" "$work/banks/manifest.json"
git switch --detach dcdebfd
python -B -m "$m.score" "$work/panels" "$work/banks" "$base/gpt2_tokenizer.json" "$work/scores"
diff -qr "$root/$r/raw" "$work/scores"
~~~

Panel manifests exclude the platform-specific compiled helper. Input
preparation initially requested the old descriptor key at b245392
and stopped before corpus extraction or scoring. The corrected
preparation uses the archived descriptors field. The initial failed
directory and logs were preserved. The stage manifests pin outputs
from each clean snapshot. See [raw data](../../results/molecular_2d_domain/raw/),
[atlas checksums](../../results/molecular_2d_domain/banks/manifest.json)
and [tracked receipts](../../results/molecular_2d_domain/receipts.sha256).

### Verification record

**PRELIMINARY / EXPLORATORY** · The original and repeat panel manifests
matched, as did all 22 rebuilt language dictionaries. A fresh scoring
pass on the same locked inputs reproduced all raw and analysis files
byte for byte. Recomputing from the committed raw ranks reproduced
the analysis, sensitivity curves and chart. All 36 tests and 62 tracked
receipt checks passed. The public snapshot was retrieved once and
digested on both preparations.

| Stage | Clean local pin | SHA-256 of stage manifest |
| --- | --- | --- |
| Panels | acf5e32 | c1b5f3a44a8e5a9efbb02bad4a3091da8c7b11f2ae915b8f920cd9abd3c66540 |
| Dictionaries | 4bd9009 | 679ff100940d8994652693c81b4e33e5c764e36cd377fbfc64e2f143dfa9998e |
| Raw scoring | dcdebfd | ff65eeedb0b4a874dc2abe799f679242ee7c24e9e200819bb0bfb9c83e967860 |
| Tracked results and sensitivity | 4933edb | 7b6203f158fdb134fc56ade5ec1315528d79669b00d363550afa0b50b3dcb0f3 |

The last row hashes receipts.sha256. The other rows hash manifest.json.
