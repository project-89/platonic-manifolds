# Offline reproduction · M2D-L1

**PRELIMINARY / EXPLORATORY** · Frozen [protocol](PROTOCOL.md),
[pre-run review](REVIEW_R1.md) and [kernel results](lean/README.md).
No model inference or external database requests enter the numerical replay.

## Recreate the experiment

From the Platonic Manifolds repository, use Python 3.11.7, NumPy 2.4.6,
SciPy 1.17.1 and RDKit 2025.09.1. Use the original BLAS implementation
and architecture to compare bytes. Keep the working checkout intact.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
study=experiments.molecular_2d_alignment
here=experiments/molecular_2d_alignment
results=results/molecular_2d_alignment
tmp=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$tmp/pm"
git -C "$tmp/pm" switch --detach 2192d7c7fadcde29b7647445ab4559225ca014bf
(
  cd "$tmp/pm" || exit 1
  shasum -a 256 -c "$here/inputs.sha256"
  python -m unittest "$study.test_alignment"
  python -m "$study.study" --out "$tmp/run" --workers 5
)
diff -rq "$tmp/run" "$results/raw"
```

## Recompute the report from the retained trials

From the results commit, run the following checks. The descriptive
component bands and interactive view were added after locking the run.

```sh
(cd "$results" && shasum -a 256 -c receipts.sha256)
python -m "$study.analyze" "$results/raw" | cmp - "$results/summary.json"
python -m "$study.diagnostics" "$results/raw" | cmp - "$results/diagnostics.json"
python -m "$study.report" "$results/summary.json" | cmp - "$results/alignment.html"
```

`raw/lock.json` pins commit, tree and input-list SHA-256. Its own digest
is the `pre_run_bundle_sha256` in `raw/cohort.json`. The latter includes the
fold allocation, screening checks, labels, mechanism set IDs and versions.
Each compressed JSON file holds a complete fold and training draw. Ordered
integer IDs point into the archived R3D v1.1 cohort. Higher indices address
the extra, unpaired ChEMBL structures in the cohort receipt.

- For a key like `live/768/256/128/64/q10`, the fields are source,
  graph size, source width, paired candidate count, requested rotation
  width and target. The extension has just 768 paired candidates.
  `text/1b_768/768/256/q10` starts with a name in the 1B spectral
  atlas. A `via_` target starts with structure and uses two rotations.
- `ahead` and `tied` are counts relative to each query's true target
  (ties include itself). Top-k credit is clip((k−ahead)/tied,0,1).
  `cos` stores the diagonal to seven decimals. Rank and assignment are
  computed before rounding. `swaps` encodes 0/1/2 for a swapped, tied
  or correct assignment. Pair order is the upper triangle in test order,
  retaining same-class, different-structure-group pairs. Mechanism scores
  restrict queries to nonempty descriptions and pairs to different sets.
- `diagnostics.json` verifies agreement with the M2D-01 restricted
  readout and reports post hoc conditional sensitivity bands. Average
  three paired Top-10 differences per query and resample 469 groups
  with replacement 4,000 times (20261214), dividing by sampled query
  count. These percentile bands omit refitting, shared-training effects
  and selection uncertainty. No multiple-testing claims.
- Wall time and maximum resident set size are recorded separately from
  deterministic results. The latter is not the sum of concurrent processes.

## Optional reconstruction of text inputs

The small [packed text archive](language.npz) contains ordered token IDs,
unigram frequencies and only the required frozen atlas rows, stored in
their original precision. To rebuild it, use a new clean staging directory
with access to the two full atlas binaries and tokenizer listed by
[language.py](language.py) and an absent output file. The supplied copy
is sufficient for replay. The original tokenizer was loaded by tokenizers
0.23.3. Hashes and data mixture are in the [20M manifest](../../atlases/atlas_v2_local_smoke_20m/manifest.json)
and [1B manifest](../../atlases/atlas_v2_1b_multidomain/manifest.json).
Slicing the 768D packed spectral halves and renormalizing is subject to
fp16 rounding. The 20M slice has one zero token. No name pools to zero.

Data from the ChEMBL Database. [Terms and attribution](https://chembl.gitbook.io/chembl-interface-documentation/about)
and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) apply
to the archived chemical records and mechanism derivatives. See
[upstream provenance](../molecular_2d_scaling/REPLAY.md) for the original
cohort. [mechanisms.json](mechanisms.json) binds the eight original
ChEMBL mechanism pages. Verify the derivative against those pages with
`python mechanisms.py DIR` from this directory. No retrieval of fresh
records is needed.

## Verification of the locked run

**PRELIMINARY / EXPLORATORY** · The original and optimized-Python runs
took 243.57 and 266.98 seconds respectively with five workers. Both
raw output directories were byte-identical. Recomputing the full summary
on the second run reproduced its SHA-256. The additional [clock and progress
digests](../../results/molecular_2d_alignment/replay.sha256) cover only
nondeterministic logs. Run 1 lock hash
`4ce4e51e48a32187ff894b9cbb5373364602a7d2006c1baa37ca2e5c642a0055`.
The 67 molecular regressions passed on the lock with
`python -m pytest -q --import-mode=importlib tests/test_molecular*.py tests/test_e7c_molecules.py experiments/molecular_2d_alignment/test_alignment.py`.
The results commit also supports default pytest collection via absolute
test imports.

## Full target follow-up

**PRELIMINARY / EXPLORATORY** · Post hoc [fixed-target scorer](common_target.py)
and [scope review](REVIEW_R2.md). Use a separate clean local copy at
`328cca1bc10a1278558c04fd35d57e55337d189b` with the same environment.
The original summary and lock remain unchanged. Refit only the original
768-pair, D=256 geometry and verify the width-matched cosine, rank and
swap outcomes before evaluating the additional targets.

```sh
git clone --quiet --local --no-hardlinks . "$tmp/full"
git -C "$tmp/full" switch --detach 328cca1bc10a1278558c04fd35d57e55337d189b
(cd "$tmp/full" && python -m "$study.common_target" "$tmp/rescore")
diff -rq "$tmp/rescore" "$results/full"
python -m "$study.common_target" --summarize "$results/full" | cmp - "$results/full.json"
(cd "$results" && shasum -a 256 -c full.sha256 && shasum -a 256 -c replay.sha256)
```

Full-space targets retain the same mean fitted on M=768 training rows.
For a predicted unit row p in R dimensions, PCA axes V and centered model
row y, the lifted cosine equals p · (Vᵀy/‖y‖). Equivalently, multiply
the original projected cosine by ‖Vᵀy‖/‖y‖ for each candidate. This
penalizes information lost by restricting the target. The script computes
the first expression without forming a full hidden prediction. It does
not invert information lost by the molecular projection.

The full-space results at `af40095` reproduced byte-for-byte across two
runs (71.96 and 70.06 seconds). The 68 molecular regression tests include
an explicit comparison with lifted full-space predictions. Independent
recomputation is recorded in the [post-run review](REVIEW_POST.md).
