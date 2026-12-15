# Replay M2D-I1

**PRELIMINARY / EXPLORATORY** · Run from the Platonic Manifolds root.
The reference environment was macOS ARM64, CPython 3.11.7, NumPy 2.4.6
with Accelerate, SciPy 1.17.1, RDKit 2025.09.1, tokenizers 0.23.3 and
NetworkX 3.4.2. Decoder runs used MLX 0.32.5 and mlx-lm 0.32.2. Pin
the numerical environment for byte comparisons. Changes in floating-point
kernels can affect close calls.

## Offline replay from tracked data

No model weights or atlas checkout are needed for these steps. Each raw
folder contains the named residuals for both tasks, match controls,
per-token log probabilities, candidate IDs, answer lengths and greedy
first token IDs. The SmolLM2 folder also stores the shared spectral and
Gaussian token pools. The physical folder has both query lattices, bits
as normalized rows, and anchor overlap. Each arm in a task archive has
shape (119 pairs, 2 donors, 2 answers, padded answer width). Sum along
the last axis and divide by the matching answer length.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_intervention
v=experiments/molecular_2d_intervention
r=results/molecular_2d_intervention
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m "$x.measure"
python -m "$x.report" --check-maps
python -O -m "$x.report"
python -m "$x.view"
python -m unittest "$x.test_intervention"
```

**PROVEN (Lean 4)** · Use the [pinned Foundation checkout](lean/README.md)
with Mathlib available and run `python -B "$v/lean/check.py" --foundation "$FOUNDATION"`.
This checks the eight scoring lemmas and compares their axiom sets.

## Exact extraction and decoder replay

**PRELIMINARY / EXPLORATORY** · Use a fresh clean local clone for the
historical commits. Set BASE to the [M2D-06A cache](../molecular_2d_matrix/REPLAY.md)
containing input, graphs, baths, gpt2_tokenizer.json and spectral_prefix.npz.
Preparation needs clang++ with C++17. Set SMOL, QWEN and GEMMA to local
directories containing the exact files in [models.json](models.json).
Weights and the 100k bath are external. Use a Python environment outside
the clone and make sure PYTHONPATH does not point at another copy of the
project. Keep the thread settings above.

```sh
src=$PWD
work=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$work/source"
cd "$work/source"
git switch --detach ff26cfa
python -m "$x.prepare" "$work/panel" "$SMOL" "$QWEN" "$GEMMA"
python -m "$x.molecules" "$BASE" "$work/physical"
diff -rq "$src/$r/panel" "$work/panel"
diff -rq -x '*.so' "$src/$r/physical" "$work/physical"
git switch --detach 47fec62
mkdir "$work/raw"
python -m "$x.run" smol "$SMOL" "$BASE" "$work/raw/smol"
python -m "$x.run" qwen "$QWEN" "$BASE" "$work/raw/qwen"
python -m "$x.run" gemma "$GEMMA" "$BASE" "$work/raw/gemma"
diff -rq "$src/$r/raw" "$work/raw"
cd "$src"
python -m "$x.report" --raw "$work/raw" --check-maps
```

The two commits differ because the outcome-blind panel and query coordinates
were prepared first. Locks include the run commit. Scoring also checks
the frozen forward pass against the ordinary model, prefix causality and
a zero-state perturbation on a synthetic sequence. Compiled libraries
stay in the external scratch directory.

## Observed checks

**PRELIMINARY / EXPLORATORY** · A second execution from the two locked
commits reproduced the selection, physical query data and all three
recipient directories byte for byte, including scores, states, patch
digests and control assignments. Generated shared libraries were excluded.
Rebuilding maps from the tracked states reproduced every patch digest.
Normal and optimized Python agreed on the summary and passed the five
unit tests. The standalone viewer also rebuilt exactly. These checks
establish repeatability on this machine. Independent recomputation and
pre-run findings are in [the review](REVIEW.md).
