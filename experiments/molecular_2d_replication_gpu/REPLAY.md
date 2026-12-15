# M2D-I5 · Replay

**PRELIMINARY / EXPLORATORY** · Start at the Platonic Manifolds root.
The committed ZIPs contain the immutable numerical inputs and the original
7B Colab download. The CPU report requires only NumPy and SciPy.
It recalculates all per-triple choices, switches, contrasts, intervals,
cluster standard errors, Holm adjustments and gates.

```sh
WORK=$(mktemp -d)
m=experiments.molecular_2d_replication_gpu
a=experiments/molecular_2d_replication_gpu
r=results/molecular_2d_replication_gpu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m "$m.report" "$r" --seven
python -O -m "$m.report" "$r" --seven
python "$a/independent.py" "$r" --seven
python -m "$m.bridge" "$r"
python -m "$m.view" "$r/seven" "$WORK/seven.html"
python -m "$m.bridge_view" "$r" "$WORK/bridge.html"
python -m unittest "$m.test_report" "$m.test_stats"
python "$a/lean/check.py" --foundation "$PINNED_FOUNDATION"
```

[Lean replay](lean/README.md) uses the separate pinned build of Foundation.
The Lean result concerns the two cyclic donor permutations. It does not
certify the projector, neural inference or a performance result.

## From archive to cohort

Use a clean checkout at `552cf32`, Python 3.11, RDKit 2025.09.1,
NumPy 2.4.6, SciPy 1.17.1, NetworkX 3.4.2 and the I4 tokenizer environment.
Keep the single-thread variables above. WORK is a fresh external folder.
BASE contains the locked [matrix inputs](../molecular_2d_matrix/README.md),
graph, bath, tokenizer and atlas. SUBSPACE contains the [complete and
rejected panels](../molecular_2d_subspace/README.md) in complete/ and
panels/. DUAL is the [multiview](../molecular_2d_multiview/README.md)
working directory with panel/ and coverage/. ASPECTS is the extended
[aspect panel](../molecular_2d_aspects/README.md). PAIRED is the paired
[replication panel](../molecular_2d_replication/README.md). QWEN is the
directory containing the pinned tokenizer.json. Each panel or query
file is compared with an archived manifest.

```sh
mkdir "$WORK/source"
python -m "$m.panel" fetch "$WORK/source"
python -m "$m.panel" "$WORK/panel" "$WORK/source" "$QWEN" "$BASE" \
  "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
python -m experiments.molecular_2d_names.features "$BASE" \
  "$WORK/panel/panel.json" "$WORK/features"
```

Use the original 17 pages if the live ChEMBL API changes. The [page
hashes](pages.json) and [query](panel.py) identify the full inputs. The
raw pages and historical caches are retained outside Git. The selected
[panel](../../results/molecular_2d_replication_gpu/panel/panel.json) and
[features](../../results/molecular_2d_replication_gpu/features/manifest.json)
are committed so that inference and analysis do not require API access.

## From cohort to CUDA

Use a clean checkout at `0cb2d0c` with the same local environment.
The training charts and eight language dictionaries use the matrix
working directory. The validation uses old Qwen pilot states on I4
only. The unchanged I4 checkpoint loader, residual hook and teacher-forced
scoring loop are embedded in the ZIP. Only the projection and the second
geometry field differ. The code exports the spelling-residual score table
in place of the I4 pair-difference cosines.

```sh
python -m "$m.prepare" "$WORK/i5" "$BASE" "$QWEN" "$r/panel/panel.json" "$r/features"
python -m "$m.validate" "$WORK/i5" "$WORK/validation.json"
(cd "$WORK" && shasum -a 256 i5.zip > i5.sha256)
```

The exploratory first-leg targets were built at `d526cca` in a clean
checkout with `python -m "$m.bridge" "$r" "$BASE"`. They are distinct
from the Qwen inputs. The 7B archive was produced by the launcher at
`1fd8a65` on an L4 using the unchanged bundle. The optional `--seven`
offline report retains the six absent 14B slots for adjustment by
multiplying the six sorted p values by 12, 11, 10, 9, 8 and 7, then
taking the running maximum capped at one. This is an upper bound for
the complete-family adjustment. No 14B score or decision is imputed.
Use a fresh writable WORK directory throughout.

The reference archive SHA-256 is
`83ca4496640e274541b2995cfd9a373e5093ec60d20c9de66938dc151ed27872`.
The following optional step spends Colab compute units. The
`363ac09` launcher accepts a single checkpoint, avoiding a second 7B run.
It transfers 9 MiB chunks, verifies the full ZIP, runs batches of 16
complete triples and downloads the scores before requesting shutdown.
The wall-clock limit per session is 45 minutes. No Drive mount, model
credentials, full inventories or old scores are uploaded.

```sh
# Reproduce 7B alone if necessary
python -m "$m.cloud" "$r/i5.zip" "$WORK/l4" L4 7
# Independently complete 14B when a large GPU is available
python -m "$m.cloud" "$r/i5.zip" "$WORK/run" A100 14
cp -R "$r/panel" "$WORK/run/"
cp "$r/i5.zip" "$r/qwen-7.zip" "$WORK/run/"
python -m "$m.report" "$WORK/run" --write
python "$a/independent.py" "$WORK/run"
python -m "$m.view" "$WORK/run" "$WORK/replication.html"
```

Run the cloud commands from the clean launcher commit and the combined
report commands at the results commit. Use the saved original 7B ZIP
for the combined analysis.

Different CUDA kernels, runtime versions and CPU linear algebra backends
can change low-margin rankings. GPU archive timestamps and environment
metadata also vary. The primary offline verification uses the archived
raw tables and compares all reported values exactly.

## Session record

**PRELIMINARY / EXPLORATORY** · A100, H100 and G4 standard requests
returned HTTP 503 before and after the L4 run. High-memory A100 returned
503 and the backend rejected high-memory H100 and G4. No 14B inference
started. The sole allocated [L4 session](../../results/molecular_2d_replication_gpu/l4.log)
returned the [7B archive](../../results/molecular_2d_replication_gpu/qwen-7.zip)
and terminated. Colab displayed 1,878.38 units before and 1,877.92
after settlement. The [final check](../../results/molecular_2d_replication_gpu/shutdown.log)
found zero active assignments. The tracked logs retain allocation and
run events. Full local transport logs contain workstation paths and
remain external. No model was quantized, offloaded or moved to a
different provider. The same ZIP supports 14B alone at its original
precision when capacity returns.
