# Replaying M2D-06A

**PRELIMINARY / EXPLORATORY** · Run from Platonic Manifolds with CPython
3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.1, tokenizers 0.23.3,
pyarrow 26.0.1 and clang++ (C++17). The recorded run used ARM64 macOS,
Accelerate, a 64 GiB M1 Max, no cloud and no LLM. A platform or library
change can affect numerical paths. The 100k × 2,048 solver used about
10 GiB of peak resident memory. Reserve at least 8 GiB disk for a replay.
Use a fresh directory outside the repository per run. The source, raw
query outcomes and manifests remain available separately.

## Analysis from the tracked scores

```sh
set -e
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
x=experiments.molecular_2d_matrix
h=experiments/molecular_2d_matrix
w=results/molecular_2d_matrix
work=$(mktemp -d)
src=$PWD
(cd "$w" && shasum -a 256 -c receipts.sha256)
python -m "$x.analyze" "$w" "$work/analysis"
diff -rq "$w/analysis" "$work/analysis"
mkdir "$work/plot"
for stage in reference analysis more; do
  ln -s "$src/$w/$stage" "$work/plot/$stage"
done
python -m "$x.report" "$work/plot"
cmp "$w/grid.csv" "$work/plot/grid.csv"
cmp "$w/matrix.html" "$work/plot/matrix.html"
python -m unittest "$x.test_matrix"
python -O -m unittest "$x.test_matrix"
python -B "$h/lean/check.py"
python -B "$h/lean/check.py" --secular
```

In each `main/n{N}d{D}.npz` array the key is task / pair count / map
width / arm. Its three rows are counts ahead, counts tied including the
answer, and cosine of the paired target. Credit is clip((k−ahead)/tied,
0,1). Each query counts once per setting. Full-space cosine is calculated
by dotting the prediction with the retained projection of the full
unit-normalized target. The accompanying JSON includes solver traces,
ranks, held-out unrotated geometry and the locations of maximum
discrepancies. The long and reference results preserve the same three
rows. The post hoc direction diagnostic has a fourth row with each
query's component on the lowest retained eigenvector.

[Contrasts](../../results/molecular_2d_matrix/analysis/contrasts.json)
use 4,000 post hoc resamples of queries for the distinct new scaffolds
and of the original structure groups for the drug panel, seed 891221.
Average the paired differences with multiplicities, dividing by the
resampled query count. Bands are central 95% percentiles, conditional
on the fitted models and fixed candidate sets, without adjustment for
multiple comparisons, alternate graph draws, or repeated target wording.
The drug panel already uses all 768 references, so its all-minus-768
entry is zero by construction. The high-width corner uses the widest
feasible tested map in each task.

## Recreate the large intermediate files

The original run directory is named `m2d_matrix.7YpUddXO` in the
local Platonic Manifolds cache. Exact reference
coordinates and third-party source records stay outside Git. The
[preparation code](prepare.py) checks SHA-256 for each binary and
the historical [ChEMBL inputs](../molecular_2d_scaling/REPLAY.md).
Create a fresh replay, retaining the current checkout for comparison.

```sh
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
curl -fLsS --retry 2 -o "$work/shard_001.parquet" \
 https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/resolve/d4240af10be3a99139ae33e240afcd1807dcb52d/data/shard_001.parquet
curl -fLsS --retry 2 -o "$work/pubchem.csv" \
 https://huggingface.co/datasets/liuganghuggingface/pubchem-mol-text/resolve/3314680bb34241083e5edf9cc1c6b87c0be6e934/pubchem.csv
ln -s "$src/atlases/partial_9b2_window5/spectral_prefix.npz" "$work/spectral_prefix.npz"
ln -s "$src/experiments/exp_next_15_multimodel_harvesting/cache/gpt2_tokenizer.json" "$work/gpt2_tokenizer.json"
git switch --detach 2ac9bb5
python -m "$x.prepare" "$work" "$work/input" --workers 7
git switch --detach a8572b3
python -m "$x.graph" "$work/input" "$work/graphs" --workers 7
git switch --detach 5df5c38
python -m "$x.solver" "$work/graphs" "$work/baths"
git switch --detach 5ae8a81
python -m "$x.study" "$work" "$work/main"
python -m "$x.study" "$work" "$work/long" --extended
git switch --detach f780024
python -m "$x.reference" "$work" "$work/reference"
git switch --detach 3d8c88e
python -m "$x.extend" "$work" "$work/check24"
git switch --detach 4978b56
python -m "$x.diagnostic" "$work" "$work/remove"
python -m "$x.diagnostic" "$work" "$work/more" --more
for stage in input graphs baths main long reference remove more; do
  cmp "$work/$stage/manifest.json" "$src/$w/$stage/manifest.json"
done
cmp "$work/check24/extended.json" "$src/$w/check24/extended.json"
```

Use the [atlas reconstruction](../molecular_2d_zeronn/REPLAY.md) if the
1,024D spectral archive is absent. The original 9.2B-token counts and
local tokenizer are required for rebuilding inputs. The source CSV and
Parquet were acquired once. Two independent scoring processes at
`5ae8a81` used the same frozen 25 baths and returned byte-identical
[main](../../results/molecular_2d_matrix/main/manifest.json) and
[replay](../../results/molecular_2d_matrix/replay.json) manifests.
This replay covers insertion, maps, controls and geometry. The larger
input preparation, graphs and anchor fitting were not all rerun.
