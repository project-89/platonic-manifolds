# Replaying M2D-I2

**PRELIMINARY / EXPLORATORY** · Run from the Platonic Manifolds root with
Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, NetworkX 3.4.2, RDKit 2025.09.1
and tokenizers 0.23.3. Inference used Apple Silicon, MLX 0.32.5 and
mlx-lm 0.32.2 with bfloat16 model weights. Use matching kernels and a
single BLAS thread for byte comparisons. No new atlas or molecular bath
build is needed. The transfer sources are [I1's pinned query table and
pooled token codes](../molecular_2d_intervention/REPLAY.md).

## Offline analysis

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_sites
r=results/molecular_2d_sites
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m "$x.verify" --check-maps
python -O -m "$x.verify"
python -m unittest "$x.test_sites"
python -O -m unittest "$x.test_sites"
python -m "$x.directions"
python -m "$x.view"
```

Each task NPZ includes the common host and all named prompt IDs, the
slot start, the ordered pairs, two answer ID vectors per pair, answer
lengths, greedy first token IDs and the raw per-token log probabilities
in arm × pair × donor × candidate × token order. Sum the final axis and
divide by each candidate length. The unused scores are zeros. The
analysis checks stage links, recomputes summaries, selects the winner
from calibration alone and enforces the stop rule.

The post hoc directions command compares the pair differences before
decoding, requires identical target archives across the two tasks and
rebuilds every stored contrast. It uses 10,000 descriptive resamples of
pairs with seed 891385. Differences with absolute normalized dot product
below 1e−10 tie. This diagnostic never enters the stage controller.

The optional map check reconstructs the projected patches and checks
independence from held-out model states by swapping the two members of
every pair. Only the raw named state and its privileged reconstruction
may change in this perturbation. Replaying the full decoder below is
required to reproduce token likelihoods. Check the linked
[Lean proofs](lean/README.md) using the specified Foundation checkout
and `python -B experiments/molecular_2d_sites/lean/check.py --foundation "$FOUNDATION"`.

## Exact decoder replay

Set SMOL, QWEN and GEMMA to local directories containing the files pinned
by [models.json](../molecular_2d_intervention/models.json). Model weights
are external. Use a fresh checkout and an external Python environment.
Ensure PYTHONPATH does not include another copy of Platonic Manifolds.
Keep the environment variables above. The run retains its outputs on
failure. Use a fresh directory for another attempt.

```sh
src=$PWD
work=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 12ebd70
python -m "$x.panel" "$work/panel" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/panel" "$work/panel"
git switch --detach c737be7
python -m "$x.run" "$work/raw" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/raw" "$work/raw"
cd "$src"
python -m "$x.verify" --raw "$work/raw"
```

Preparation and inference require clean checkouts. The latter records
input hashes, model parity at all depths, prefix causality and the effect
of a synthetic zero-state patch before empirical scoring. Each phase
writes its lock before scoring, then its scores and SHA-256 manifest
before the following phase. The complete file names the last stage.

## Recorded checks

**PRELIMINARY / EXPLORATORY** · The second clean checkout reproduced
the complete panel and all three decoder phases byte for byte. Both
normal and optimized Python rebuilt the summaries and passed five
regression tests. Swapping all held-out named residuals left the
molecular predictions unchanged. The viewer and post hoc direction
file rebuilt exactly. Independent recomputation is recorded separately
in [REVIEW.md](REVIEW.md). Reproducibility on this system does not
replace a new sample.

**PROVEN (Lean 4)** · The local checker reproduced the receipts for
nine new patch and lift declarations. The earlier geometry checker
also reproduced 25 declarations including the assignment identity in
[Readout.lean](../molecular_2d_geometry/lean/Readout.lean).
