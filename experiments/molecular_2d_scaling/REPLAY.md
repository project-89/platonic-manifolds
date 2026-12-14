# Reproduce M2D-01 offline

**PRELIMINARY / EXPLORATORY** · See the [protocol](PROTOCOL.md) and
[read-only pre-run review](REVIEW_R1.md). Code, protocol and all seven
inputs are bound by Git commit `903be66185f4692acb32949469ffd1a0b5a1a753`.
Use that exact tree for a byte comparison. The checkout must be clean.
The run writes to a new external directory and refuses to reuse one.

On the original machine the environment was Python 3.11.7, NumPy 2.4.6,
SciPy 1.17.1, RDKit 2025.09.1. Provision these once. No network, model
inference, external database, accelerator, 3D spectra or geometry files
are required by the measurement. Run from the repository root.

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$tmp/pm"
git -C "$tmp/pm" switch --detach 903be66185f4692acb32949469ffd1a0b5a1a753
cd "$tmp/pm"
shasum -a 256 -c experiments/molecular_2d_scaling/inputs.sha256
python -m experiments.molecular_2d_scaling.sweep --out "$tmp/run" --workers 5
python -m experiments.molecular_2d_scaling.analyze "$tmp/run" > "$tmp/summary.json"
```

For the numerical tables in a current checkout, run the analysis on
the retained predictions. This does not need RDKit. Use the same numerical
stack for byte equality. BLAS/LAPACK changes can affect floating-point bytes.

```bash
r=results/molecular_2d_scaling
(cd "$r" && shasum -a 256 -c receipts.sha256 && shasum -a 256 -c extras.sha256)
python -m experiments.molecular_2d_scaling.analyze "$r/raw" | cmp - "$r/summary.json"
python -m experiments.molecular_2d_scaling.analyze "$r/long" | cmp - "$r/long_summary.json"
```

## Reading the receipts

- `raw/lock.json` records the clean Git commit, tree and input manifest SHA-256.
  Its digest is the pre-run bundle identifier in `raw/cohort.json`. The latter
  maps zero-based main row IDs to the archived cohort, classes, component IDs,
  fold, strict eligibility, element coverage, versions and screening checks.
  Row 1011 and up indexes `extra_ids` from zero. Inputs remain in their
  original repository locations to allow the historical scripts to find them.
- Each `foldF_drawR.json` stores its ordered training permutation, query IDs,
  ordered pairs and spelling controls. `sizes[N].base` holds dimension-free
  controls once. `sizes[N].fits[D]` holds Capital diagnostics and all four
  query arms. Class vectors follow `test`, swap outcome strings follow
  `pairs`. A raw-kernel vote has no fitted alignment chart. `strict` in the
  summary restricts classification to the fixed subset. The separate
  assignment summaries use all eligible pairs. Arrays of three gradients or
  edge-motion statistics give minimum, median and maximum.
- Compute logs are separate from deterministic receipts. On macOS
  `/usr/bin/time -l` reports elapsed time and maximum resident set size in
  bytes. This RSS measurement is not a summed concurrent memory footprint.

## Origins

The original [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about#data-licensing)
pages and their cohort derivatives retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
attribution. See the [archived notice](../../.licenses/chembl_database_LICENSE.txt)
and the [four frozen response hashes](inputs.sha256). The page query used
`max_phase=4`, `molecule_type=Small molecule`, limit 1,000, offsets 0 through
3,000. This is a historical sample, with no current approval-status inference.
See the [cohort builder](../r3d_v1_molecular_resonance/compute_r3d_v1_1_cohort.py)
and [frozen name extraction](../r3d_v1_molecular_resonance/extract_r3d_v1_1_language_manifolds.py).
The original provenance also lists spectra and other artifacts unused here.
The protocol describes the additional filtering and grouping for this study.

## Replaying the additional analyses

**PRELIMINARY / EXPLORATORY** · The [addendum](STEP_BUDGET.md) uses the
same inputs and seeds. From the current repository root, with the thread
environment above, use a new directory for each clean run.

```bash
tmp=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$tmp/long"
git -C "$tmp/long" switch --detach d0de83bf6a4ba6f601f6a0fede781c588cd7d1d0
(cd "$tmp/long" && python -m experiments.molecular_2d_scaling.sweep \
    --long-corners --workers 3 --out "$tmp/long-run")
diff -qr results/molecular_2d_scaling/long "$tmp/long-run"
git clone --quiet --local --no-hardlinks . "$tmp/spec"
git -C "$tmp/spec" switch --detach 56f7904860f4ec848f2388ee833bd531671bb320
(cd "$tmp/spec" && python -m experiments.molecular_2d_scaling.spectrum) \
    > "$tmp/spectrum.json"
cmp results/molecular_2d_scaling/spectrum.json "$tmp/spectrum.json"
```

For the development power illustration, the one-sided exact cutoff at
sample size n is `int(scipy.stats.binom.isf(.05, n, .5)) + 1`. With cutoff k,
power under a 60% correct rate is `scipy.stats.binom.sf(k - 1, n, .6)`.
This idealization omits ties, shared training rows, class weights and
dependence. The greedy count is reproducible from `analyze.disjoint_count`.

## Execution record

**PRELIMINARY / EXPLORATORY** · On macOS arm64 each computation ran once
normally and once under `python -O`. All 17 raw files and the summary
matched byte for byte between the two runs at each step cap. The standalone
training spectrum also matched. Each deterministic result is stored once.
The [runtime logs](../../results/molecular_2d_scaling/logs/) preserve the
separate timing and scheduling records. The [post-run referee](REVIEW_POST.md)
checked both sets of classification and assignment outcomes. The subsequent
spectral diagnostic is outside that review.

| Computation | Workers | Seconds, original / replay | Peak RSS in bytes, original / replay |
|---|---:|---:|---:|
| Main grid | 5 | 147.37 / 212.19 | 638566400 / 619626496 |
| Longer corners | 3 | 162.50 / 128.58 | 462307328 / 489095168 |
| Post hoc spectrum | 1 | 17.82 / 17.40 | 573521920 / 604815360 |

Main grid = 25 cells × 3 draws × 1,011 held-out molecules = 75,825
query placements per Capital arm. Longer grid = 12,132 per arm.
Each placement produced both class readouts. Zero dropped predictions.
Dimension-free baselines were computed once per size, fold and draw.
Primary receipt manifest [SHA-256](../../results/molecular_2d_scaling/receipts.sha256)
`901e79ed4590a21498bc3e4cc35a4b7f33e6272eeb2aa92c3dde5c8853b1c70b`.
The [additional digests](../../results/molecular_2d_scaling/extras.sha256)
cover this manifest, execution logs, the interactive grid and eigenvalues.
