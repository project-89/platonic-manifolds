# Replay the change of wording

## Story Emerging from the Data

There are two ways to check the experiment. Start with the choices for
each molecule and count which answers won. Or fit the reader again from
the archived coordinates and word vectors. Both use the same molecules
and the same examples for every change of language.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Run from the Platonic Manifolds leaf
with the [L8 environment and source guide](../molecular_2d_positions/REPLAY.md).
The CPU run used Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit
2025.9.1, PyArrow 26.0.1 and tokenizers 0.23.3 on Apple Silicon.
Bytewise equality of fits can depend on the linear algebra library
and compiler. The [Lean replay](lean/README.md) uses prebuilt Mathlib
separately. Use a new output directory in Bash or Zsh.

### Offline verification

~~~sh
set -e
set -o pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 RAYON_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=$PWD
n=experiments/molecular_2d_wording
m=experiments.molecular_2d_wording
r=results/molecular_2d_wording
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python "$n/lean/check.py"
python -m pytest -p no:cacheprovider --import-mode=importlib -q "$n" experiments/molecular_2d_{positions,minimal_pairs,crosswidth,literature,domain,matrix,subspace,multiview,aspects}
python - "$r/panel" <<'PY'
import json,sys
from pathlib import Path
from experiments.molecular_2d_positions.verify_pairs import verify_pairs
p=Path(sys.argv[1])
assert verify_pairs(json.loads((p/"pairs.json").read_bytes()))==json.loads((p/"setup.json").read_bytes())["check"]
PY
python -m "$m.familiar" "$r/pack" "$work/familiar.json"
cmp "$work/familiar.json" "$r/familiar.json"
python -m "$m.analyze" "$r/raw" "$r/panel" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -m "$m.report" "$work/analysis" "$work/comparison.html"
cmp "$r/comparison.html" "$work/comparison.html"
~~~

For a fresh offline fit, the scoring program requires the original
clean commit. The archived panel and reduced tables are sufficient.

~~~sh
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
git switch --detach 325cd5f
python -m "$m.score" "$root/$r/panel" "$root/$r/pack" "$work/raw"
diff -qr "$root/$r/raw" "$work/raw"
python -m "$m.analyze" "$work/raw" "$root/$r/panel" "$work/refit"
diff -qr "$root/$r/analysis" "$work/refit"
~~~

### Reading the archive

Each raw NPZ contains the three views in lock order (adaptive, fixed
query edges, shuffled pairing), ten wording sets, balanced test pairs
and two members in ascending site order. A margin is twice the score
of the correct sentence minus twice that of its rival. Count half
for ties within 1e−10. For independent accuracy, score each margin
first and average. For forced assignment, add the two margins before
scoring. The primary averages the first eight wording sets. The last
two sets are the separate example and familiar control. Cosines
index full or projected text space, wording and site contrast.
Ignore entries where the corresponding validity flag is false.

The permutation arrays in the chemistry files give twice the sum of
individual credits across eight phrasings and both members, by trial
and pair. Add the same trials across draws, count totals at least
as high as observed, then add one to numerator and denominator.
Resample scaffolds within the nine cells, keeping each scaffold's
full block of repeated scores together.

### From the original data

Use the absolute variables from the L8 source replay. Set prior to
the L8 cache containing its inputs folder, xw to the L6 root with
text and banks, and old to the L4 root with banks. Keep the working
directories outside the repository. The L9 cache key is
wording_20261217. The restoration requires the original article
draws and verifies all six archived full-table hashes. It exposes
additional vocabulary without using any test outcomes. The small
tracked pack contains exactly the retained codes and weights for
the supervised fit and all alternatives.

~~~sh
cd "$work/locked"
git switch --detach 876444b
python -m "$m.restore" "$xw/text" "$base/gpt2_tokenizer.json" "$work/banks" 3
cmp "$work/banks/manifest.json" "$root/$r/banks/manifest.json"
git switch --detach 5dfe1cf
python -m "$m.pack" "$work/banks" "$xw/banks" "$old/banks" "$base/gpt2_tokenizer.json" "$work/pack"
diff -qr "$work/pack" "$root/$r/pack"
mkdir "$work/source" "$work/inputs"
rev=d4240af10be3a99139ae33e240afcd1807dcb52d
url=https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/resolve/$rev/data
for j in 013 014 015 016 017 019
do
  f=shard_$j.parquet
  curl -fsSL --retry 3 "$url/$f" -o "$work/source/$f"
  python -m "$m.panel" scan "$work/source/$f" "$work/inputs/shard_$j"
  cmp "$work/inputs/shard_$j/manifest.json" "$root/$r/inputs/shard_$j/manifest.json"
done
python -m "$m.panel" build "$base" "$sub" "$mv" "$asp" "$repl/paired" "$lib" "$xw" "$prior/inputs" "$work/inputs" "$work/panel"
cmp "$work/panel/manifest.json" "$root/$r/panel/manifest.json"
~~~

Input manifests also cover the full local extracts, which can be
rebuilt from the pinned [PubChem export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data).
The [L6 credits and exclusions](../molecular_2d_crosswidth/REPLAY.md#source-and-credit-boundary)
apply to the reused article samples. No new source text enters the
map. The separately authored answer sets are in [prompts.json](prompts.json).
