# Replaying the position test

## Story Emerging from the Data

You can check the decisive comparison from the saved graphs and
scores. First verify that moving the marked atom gives the companion
molecule. Then check the structural test and match the descriptions.
Keep the two answers for each pair together when estimating uncertainty.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Use the [L7 environment](../molecular_2d_minimal_pairs/REPLAY.md)
and its pinned inputs, including RDKit, PyArrow and the tokenizer.
The original CPU run used Apple Silicon and Accelerate. Byte replay
from coordinates can depend on the linear algebra implementation.
Use a fresh output directory. From the leaf repository in Bash or Zsh,

~~~sh
set -e
set -o pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 RAYON_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=$PWD
n=experiments/molecular_2d_positions
m=experiments.molecular_2d_positions
r=results/molecular_2d_positions
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python "$n/lean/check.py"
python -m pytest -q -p no:cacheprovider --import-mode=importlib "$n" experiments/molecular_2d_{minimal_pairs,crosswidth,literature,domain,matrix,subspace,multiview,aspects}
python - "$r/panel" <<'PY'
import json, sys
from pathlib import Path
from experiments.molecular_2d_positions.verify_pairs import verify_pairs
from experiments.molecular_2d_positions.structure import layout
p = Path(sys.argv[1])
assert verify_pairs(layout(p)[1]) == json.loads((p/"setup.json").read_bytes())["check"]
PY
python -m "$m.structure" replay "$r/direct"
python -m "$m.analyze" "$r/raw" "$r/panel" "$r/direct" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -m "$m.transitions" "$r/raw" "$work/transitions.json"
cmp "$r/transitions.json" "$work/transitions.json"
python -m "$m.report" "$r/panel" "$work/analysis" "$work/comparison.html"
cmp "$r/comparison.html" "$work/comparison.html"
~~~

The [Lean checks](lean/README.md) need prebuilt Mathlib and are separate
from the empirical replay. Physical rows are references followed by
the flattened pairs in ascending locant order within pair. Direct
scores index edge variant, test pair and positional comparison.
Select the group-matched column from each row. Language archives
specify calibration source and edit. Each margin array indexes
adaptive, fixed and shuffled views, test pair, then member. Each
member's margin is correct minus rival. Their sum compares the
correct and crossed assignments. Ties within 1e−10 earn half.
Permutation arrays hold twice the credit per trial and pair. Average
the two article draws within trial and use the upper tail including
ties, with one added to numerator and denominator. Each targeted
swap uses its own refit for the indicated comparison.

### Rebuild the full run

Restore the [L7 source directories](../molecular_2d_minimal_pairs/REPLAY.md)
and use its absolute variables base, sub, mv, asp, repl, lib, xw and
old. Take base from the molecular matrix and xw from L6. The L8 cache
key is positions_20261216. Keep the outputs outside the repository.
The scan checks all eight source digests against the pinned [PubChem
export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data).
Input receipts cover the complete local extracts. This reconstruction
reuses the anchor solution and language tables.

~~~sh
mkdir "$work/source" "$work/inputs"
rev=d4240af10be3a99139ae33e240afcd1807dcb52d
url=https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/resolve/$rev/data
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
git switch --detach c68360e
for j in 001 002 003 004 005 006 010 012
do
  f=shard_$j.parquet
  if test "$j" = 001
  then
    source_dir=$base
  else
    source_dir=$work/source
    curl -fsSL --retry 2 "$url/$f" -o "$source_dir/$f"
  fi
  python -m "$m.panel" scan "$source_dir/$f" "$work/inputs/shard_$j"
  cmp "$work/inputs/shard_$j/manifest.json" "$root/$r/inputs/shard_$j/manifest.json"
done
git switch --detach 8e0f375
python -m "$m.panel" build "$base" "$sub" "$mv" "$asp" "$repl/paired" "$lib" "$xw" "$work/inputs" "$work/panel"
cmp "$work/panel/manifest.json" "$root/$r/panel/manifest.json"
python -m "$m.structure" run "$work/panel" "$work/direct"
diff -qr "$work/direct" "$root/$r/direct"
python -m "$m.score" "$work/panel" "$work/direct" "$xw/banks" "$old/banks" "$base/gpt2_tokenizer.json" "$work/raw"
diff -qr "$work/raw" "$root/$r/raw"
python -m "$m.analyze" "$work/raw" "$work/panel" "$work/direct" "$work/from_source"
diff -qr "$work/from_source" "$root/$r/analysis"
~~~
