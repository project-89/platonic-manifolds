# Replaying M2D-I3

**PRELIMINARY / EXPLORATORY** · From the Platonic Manifolds root, use
CPython 3.11.7 with NumPy 2.4.6, SciPy 1.17.1, NetworkX 3.4.2,
RDKit 2025.09.1 and tokenizers 0.23.3. The reference runs used Apple
Silicon, Accelerate, MLX 0.32.5 and mlx-lm 0.32.2. Numerical libraries
and hardware can affect byte comparisons. Only full inference needs
the model weights. The analysis and readout replay use the tracked I1,
I2 and I3 files.

## Tracked data

```sh
set -e
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_names
r=results/molecular_2d_names
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m "$x.verify" --check-maps
python -O -m "$x.verify"
python -m unittest "$x.test_names"
python -O -m unittest "$x.test_names"
python -m "$x.fragments"
python -m "$x.view"
```

The order in panel/panel.json is shared by the features, stored states
and maps. Every two consecutive rows form a pair. Mechanism archives
store their original pair IDs because only some pairs have two distinct
archived phrases. The per-token log probabilities are arranged by arm,
pair, donor, candidate and token. Padding is zero. State archives supply
six-slot named states and direction cosines. The verification command
reconstructs the projections, checks their independence from held-out
text, and recomputes the scores, paired intervals, exact tails, Holm
adjustment and decisions. [Lean replay](lean/README.md) uses the
specified Foundation and Mathlib checkout.

## Inputs and full decoder replay

Use a Python environment outside the checkout, with no other copy of
the source on PYTHONPATH. Set BASE to the [matrix cache](../molecular_2d_matrix/REPLAY.md)
with input, graphs, baths, gpt2_tokenizer.json and spectral_prefix.npz.
MECH holds the eight original archived R3D-v2 ChEMBL mechanism pages.
The [source pins](../molecular_2d_alignment/mechanisms.py) identify
these files. Four molecule pages are tracked in the repository. The
[I3 panel](../../results/molecular_2d_names/panel/panel.json) and
[page hashes](../../results/molecular_2d_names/panel/lock.json)
suffice for scoring without the external source archive. Supply the
exact [recipient files](../molecular_2d_intervention/models.json)
in SMOL, QWEN and GEMMA. Compiling the insertion operators requires
clang++ with C++17. Use fresh external directories and retain the
thread settings above.

```sh
src=$PWD
work=$(mktemp -d)
git clone -q --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 7cfed18
python -m "$x.panel" "$work/panel" "$BASE" "$MECH" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/panel" "$work/panel"
python -m "$x.features" "$BASE" "$work/panel/panel.json" "$work/features"
diff -rq -x '*.so' "$src/$r/features" "$work/features"
git switch --detach 086ef64
python -m "$x.run" "$work/raw" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/raw" "$work/raw"
cd "$src"
python -m "$x.verify" --raw "$work/raw"
```

The history subdirectory retains the outcome-blind preparation at
`f413a00`. Its supplementary flags used uncorrected database IDs.
The revised preparation links standardized connectivity blocks first.
Scoring used only the revised panel. Both versions produced identical
feature bytes and the same pairs.

## Observed checks

**PRELIMINARY / EXPLORATORY** · A fresh local checkout reproduced the
corrected panel, features and full raw decoder output byte for byte.
Compiled shared libraries remain in scratch. Both Python modes rebuilt
the locked summary and passed all five tests. Reversing every held-out
named state and both test name pools left all five structure predictions
and their ten randomized controls identical. The native, reconstructed
native and actual-name controls changed. The post hoc fragment
breakdown and interactive viewer rebuilt exactly. See [independent
recomputation](REVIEW.md) for the separate check of inference.

**PROVEN (Lean 4)** · The kernel checker reproduced the five matching
declarations and the recorded transitive axiom sets.
