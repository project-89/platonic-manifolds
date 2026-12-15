# Replaying M2D-I4

**PRELIMINARY / EXPLORATORY** · Use the pinned [I3 environment](../molecular_2d_names/REPLAY.md)
and three frozen recipient snapshots. Work from the Platonic Manifolds root with
no other checkout on the Python path. The reference platform used Apple
Silicon, Accelerate, CPython 3.11.7 and MLX. Other hardware can change bytes.
The tracked scores and panel suffice for summary replay without running an LLM.

## Recompute from tracked files

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_triples
r=results/molecular_2d_triples
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m unittest "$x.test_triples"
python -O -m unittest "$x.test_triples"
python -m "$x.verify" --check-maps
python -O -m "$x.verify"
python -m "$x.identity"
python -m "$x.decompose"
python -m "$x.view"
python -B experiments/molecular_2d_triples/lean/check.py
```

Each triple is ordered focal, shared fragment, no shared fragment.
The state archives include the unmodified six-slot states, three-by-three
cosine tables and two normalized difference cosines per arm. In the name
and mechanism archives the token log probabilities have axes arm, triple,
patch, candidate, token. Use the lengths to exclude padding. The mechanism
subset carries its original triple row IDs. The independent checker in
[review](REVIEW.md) covers the aggregation. The production checker also
reconstructs the fitted maps and reverses held-out names, native states and
token pools while retaining all molecular rows in their original order.

## Regenerate the inputs and raw tables

Supply BASE and MECH as in I3. MORE is the R3D v3 ChEMBL cache containing
the [18 pinned pages](pages.json). The three snapshot directories SMOL,
QWEN and GEMMA must match [models.json](../molecular_2d_intervention/models.json).
A C++17 compiler is needed for molecular insertion. Both input preparation
and scoring reject dirty checkouts. Use an external scratch directory.

```sh
src=$PWD
work=$(mktemp -d)
git clone -q --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 169f86e
python -m "$x.panel" "$work/panel" "$BASE" "$MECH" "$MORE" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/panel" "$work/panel"
python -m experiments.molecular_2d_names.features "$BASE" "$work/panel/panel.json" "$work/features"
diff -rq -x '*.so' "$src/$r/features" "$work/features"
git switch --detach d475bc9
python -m "$x.run" "$work/raw" "$SMOL" "$QWEN" "$GEMMA"
diff -rq "$src/$r/raw" "$work/raw"
cd "$src"
python -m "$x.verify" --raw "$work/raw"
```

The elapsed time and memory figures are stored separately from deterministic
outputs. Shared libraries and raw source archives stay in their external caches.

## Observed checks

**PRELIMINARY / EXPLORATORY** · Two preparations matched on every
panel and feature byte, excluding compiler outputs. Two clean detached
checkouts of the scoring lock reproduced all raw files byte for byte.
The primary verifier reconstructed every state table, and reversing
held-out names, language pools and named states changed the four
privileged controls while preserving all 15 molecular and randomized
patches. Normal and optimized Python reproduced the summary and six
unit tests. I3 also reproduced after extending its default group size
interface. [Runtime](../../results/molecular_2d_triples/resources.json)
records wall time and maximum process RSS separately from replayable files.

**PROVEN (Lean 4)** · Kernel replay matched the seven declarations and
their standard transitive axiom dependencies.
