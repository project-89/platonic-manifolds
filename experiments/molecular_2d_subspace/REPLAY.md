# Replaying M2D-L3A

**PRELIMINARY / EXPLORATORY** · Run from Platonic Manifolds. Use the
[original matrix dependencies](../molecular_2d_matrix/REPLAY.md), the
same ARM64 macOS environment, Accelerate and the same toolchain to
compare exact bytes. Other BLAS versions can rotate near-tied bases
and change roundoff. The only Lean dependency beyond the pinned
toolchain is the prepared Foundation and Mathlib environment used in
[the proof check](lean/README.md).

## Check primary conclusions from tracked records

The following sequence needs no third-party molecular export, external
language atlas or graph reconstruction. The Lean check runs separately.

```sh
set -e
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
a=experiments.molecular_2d_subspace
h=experiments/molecular_2d_subspace
d=results/molecular_2d_subspace
src=$PWD
work=$(mktemp -d)
(cd "$d" && shasum -a 256 -c receipts.sha256)
python -m unittest "$a.test_geometry"
python -O -m unittest "$a.test_geometry"
python -m "$a.verify" "$d"
python -m "$a.pairing" "$d/analysis" "$work/pairing.json"
cmp "$work/pairing.json" "$d/pairing.json"
python -m "$a.report" "$d" "$work/subspaces.html"
cmp "$work/subspaces.html" "$d/subspaces.html"
python -B "$h/lean/check.py"
```

Every analysis NPZ stores one half. The native molecule vector `x`
contains the normalized, U-centered strict upper triangle in NumPy
row order. The three columns of `contrasts` contain residualized atlas,
atlas minus average Gaussian and atlas minus average frequency-reassigned
text Grams. `strata` indexes the joint permutation bins and `null`
stores the 1,999 draws. The projected x,y arrays store the 32 retained
coordinates before unit normalization for the real, fixed-edge,
count and shuffled fits. The ex,ey vectors are total squared lengths
after training centering and before projection. The [offline check](verify.py)
recomputes the contrasts, draws, adjusted probabilities, four 32D
readouts and their in-sample ceilings for all six halves.

## Recreate the full 720-condition analysis

The local cache directories are named `m2d_matrix.7YpUddXO` and
`m2d_subspace.ocQus9Fj`. The former holds the pinned exports, atlas,
tokenizer and earlier input, graph and bath directories. Either point
`base` there or rebuild through the bath step of the
[matrix replay](../molecular_2d_matrix/REPLAY.md). The latter preserves
both selection attempts, all held-out coordinates, all control Grams,
raw external rows and the independent replay. Third-party rows and
large intermediates are excluded from Git. Their SHA-256 manifests
are tracked. Keep each attempt separate.

```sh
: "${base:?Set base to the absolute path of the M2D-06A run}"
git clone --quiet --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 3ddb6c3
python -m "$a.prepare" "$base" "$work/complete"
cmp "$work/complete/manifest.json" "$src/$d/panels/manifest.json"
git switch --detach 822ee4b
python -m "$a.study" "$base" "$work/complete" "$work/coordinates"
cmp "$work/coordinates/manifest.json" "$src/$d/coordinates/manifest.json"
python -m "$a.analyze" "$work/coordinates" "$work/analysis"
diff -rq "$work/analysis" "$src/$d/analysis"
git switch --detach 8e0316e
python -m "$a.oracle" "$work/analysis" "$work/oracle.json"
cmp "$work/oracle.json" "$src/$d/oracle.json"
```

The rejected selection used `8af5503`. To audit that omission, run
the preparation command at that commit with a separate destination.
The rejected rows never entered a scoring command. The analytical
decision lock was `31749af`, and the code at `822ee4b` pins the accepted
selection manifest. The later ceiling uses all answers by design.
[Correct versus wrong](pairing.py) is a post hoc descriptive comparison.

**PRELIMINARY / EXPLORATORY** · [Recorded replay](../../results/molecular_2d_subspace/replay.json).
A second extraction and analysis at the same commits reproduced every
numerical file in the coordinate and analysis manifests and the in-sample
rotation ceilings byte for byte. The pairing comparison and chart also
reproduced from tracked scores. The accepted query selection and original
graph were fixed across runs. The two runs are a reproducibility check.
