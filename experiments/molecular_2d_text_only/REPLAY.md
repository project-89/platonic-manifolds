# Replaying the position test

## Story Emerging from the Data

To check what the reader chose, start from its scores for each possible
answer. To check how the scores arose, use the small archive of word
vectors and sentences. Neither step requires a molecule or a neural
language model.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · From the Platonic Manifolds leaf, use
Bash or Zsh and a fresh output directory. The local CPU replay used
Python 3.11.7, NumPy 2.4.6 and tokenizers 0.23.3 on Apple Silicon.
Different math libraries may change floating point bytes. The [Lean
replay](lean/README.md) uses a separately built Mathlib.

### Offline replay

~~~sh
set -e
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 RAYON_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=$PWD
n=experiments/molecular_2d_text_only
m=experiments.molecular_2d_text_only
r=results/molecular_2d_text_only
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m pytest -p no:cacheprovider --import-mode=importlib -q "$n"
python "$n/lean/check.py"
python -m "$m.analyze" "$r/raw" "$r/pack" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -m "$m.report" "$r/raw" "$work/analysis" "$work/comparison.html"
cmp "$r/comparison.html" "$work/comparison.html"
~~~

To repeat the scoring from the compact token tables, use the clean
scoring commit so its identity is included in the same lock.

~~~sh
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone '/experiments/molecular_2d_text_only/' '/results/molecular_2d_wording/analysis/cosines.csv' '/results/molecular_2d_wording/pack/setup.json'
git switch --detach bbd918bb9aa8316b2eedf4cf2ac7f9d711b6938e
python -m "$m.score" "$root/$r/pack" "$work/raw"
diff -qr "$root/$r/raw" "$work/raw"
python -m "$m.analyze" "$work/raw" "$root/$r/pack" "$work/refit"
diff -qr "$root/$r/analysis" "$work/refit"
~~~

### Interpretation of a row

The pack stores the token identifiers, the exact wording of each
sentence, the frequency-weighted token counts normalized to unit
length and the two retained spectral halves for every required token.
The exposure arrays index document, global token offset, a following
hyphen flag and the seven cue flags in setup order. The analysis
counts occurrences with any cue once even if several cues are present.

Each raw NPZ contains the cosine tables for one language bank or
control. The first index is the wording set, the second is the query,
the third the candidate. The order on both axes is ortho, meta, para.
For binary it is ortho, para against adjacent, opposite. Arrays ending
in _direction record cosines of query and candidate differences in
upper-triangle order. The primary has 15 frames in the order recorded
in raw/lock.json. For each query give credit against each rival if
the diagonal exceeds that rival by more than 1e−10, half credit within
tolerance, zero otherwise. Average over both rivals, all three queries,
the frames and the article samples. For each global mapping listed in
analysis/decision.json, reorder candidate columns together in every
frame before repeating the same calculation. The grid stores the
resulting six scores, best rank (one plus the number strictly higher)
and inclusive upper-tail count, as well as the other diagnostics.

### Rebuilding the compact input archive

Use the [L9 source guide](../molecular_2d_wording/REPLAY.md#from-the-original-data)
through its restoration of the six L6 banks. Set l9 to the L9 cache
with those restored banks, old to the L4 cache, base to the matrix
cache and xw to the L6 cache with the original article draws. All
variables should be absolute paths outside the clone. The [source and
credit rules](../molecular_2d_crosswidth/REPLAY.md#source-and-credit-boundary)
apply to these reused article samples. No article texts are distributed.

~~~sh
cd "$work/locked"
git switch --detach ee1acaea49b8f51d0567c3396e772d5f4501ea07
python -m "$m.pack" "$l9/banks" "$old/banks" "$base/gpt2_tokenizer.json" "$xw/text" "$work/pack"
diff -qr "$root/$r/pack" "$work/pack"
~~~
