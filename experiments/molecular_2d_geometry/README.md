# M2D-02 · Which representation changes the vote?

**PRELIMINARY / EXPLORATORY · 14 December 2026 · Program 4B**

## Story Emerging from the Data

The largest drop in the original E7c readout came **before projection**.
Asking which molecules resemble one another directly gave different
neighbors from asking which ones have similar relationships to the rest of
the training set. With 128 labels, changing that question replaced about
four of the ten voting neighbors and cost 1.99 percentage points of
class-balanced recall. Fixed-edge settling later recovered 1.35 points
relative to the initial projection.

The live query changed 266 of 3,033 E7c decisions at that label budget.
Its net effect against fixed insertion was −0.09 points. Atom pairs offer
a useful follow-up, with the highest observed live recall at 128 labels,
but their advantage over direct atom-pair similarity disappeared with 768
labels. **HONEST NULL for a consistent advantage from live query CLR.**

[Interactive stage comparison](../../results/molecular_2d_geometry/stages.html) ·
[All scores and paired contrasts](../../results/molecular_2d_geometry/summary.json) ·
[Protocol](PROTOCOL.md) · [Pre-run review](REVIEW_R1.md) ·
[Independent post-run review](REVIEW_POST.md) · [Lean](lean/README.md) ·
[Roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)

## Six views of the same 2D structures

**PRELIMINARY / EXPLORATORY** · Percent class-balanced recall on 1,011
previously inspected molecules in 27 classes. Each row uses identical folds
over 469 structure groups, three draws, 768 anchors, D=128 and p=½. The
direct column uses each input's own dense similarities. Settled and live
use the same frozen anchor coordinates and the same reference readout.
Live updates only the query edges. All 90 fits hit the 400-step cap.

| Input | Direct, 128 labels | Settled | Live | Direct, 768 labels | Settled | Live |
|---|---:|---:|---:|---:|---:|---:|
| E7c mixture | 12.56 | 12.50 | 12.41 | 24.73 | 23.75 | 23.50 |
| ECFP4 | 10.17 | 11.19 | 11.07 | 23.42 | 22.85 | 22.05 |
| MACCS | 9.99 | 10.22 | 10.13 | 18.92 | 17.63 | 17.28 |
| Atom pairs | 11.93 | 12.86 | 13.23 | 21.46 | 21.08 | 21.16 |
| Bond heat | 4.59 | 4.10 | 4.24 | 5.48 | 5.01 | 4.74 |
| Equal mixture | 11.16 | 11.32 | 11.08 | 23.35 | 20.79 | 20.86 |

**PRELIMINARY / EXPLORATORY** · Live atom pairs minus live E7c was +0.82
points [−0.83, +2.40] at 128 labels. Live minus direct atom pairs was
+1.30 [−0.13, +2.77]. Neither comparison establishes superiority.
The bond-weighted heat trace omits explicit atom identities. Reversing
the atom order changed this trace by at most 1.95 × 10⁻¹⁵. That check
addresses indexing, leaving the biological usefulness of this input open.

### E7c pathway with 128 labels

| Operation | Recall | Change in points, conditional 95% range | Original neighbors retained |
|---|---:|---:|---:|
| Direct similarity | 12.56% | Reference | 100.0% |
| Cosine of full profiles | 10.57% | −1.99 [−3.49, −0.54] | 57.3% |
| Cosine of top-25 profiles | 11.06% | +0.48 [−1.17, +2.17] | 56.8% |
| Degree normalization | 11.33% | +0.28 [−0.26, +0.88] | 57.1% |
| Initial pull | 11.15% | −0.18 [−0.88, +0.47] | 56.0% |
| Fixed insertion | 12.50% | +1.35 [+0.15, +2.62] | 58.3% |
| Live query | 12.41% | −0.09 [−0.53, +0.37] | 58.5% |

The columns compare neighboring steps along this path. Differences use
unrounded scores. The first step changes the similarity function itself.
It cannot isolate a general loss of information in the manifold. Ranges
use 4,000 paired component resamples of fixed predictions and weights.
They omit refitting and simultaneous coverage. Reused rows, few draws,
solver stops and a single graph size restrict generalization.

**Control checks.** In 99.64% of E7c queries with 128 labels the top-25
graph had fewer than ten labeled edges. Voting directly over those sparse
edges would fill most shortfalls with zeros. Instead we used similarities
between full profiles, and saved positive-edge counts, cutoff ties and
top-ten overlap. The graph uses the M2D-01 NumPy `argpartition` cutoff,
whose choice among ties may differ by version. The final vote uses stable
sorting. Exact tenth-place ties affected 11.37% of direct ECFP4 queries
and 7.68% for MACCS with 128 labels. Keep tie sensitivity in M2D-03.

The gain, uniform high coupling, shuffled multiplier and extended quiet
controls reached 12.29%, 10.79%, 12.54% and 12.50% respectively for
E7c at fixed supervision. The quiet budget matches nominal solver steps,
with different early exits and operation counts. The [query law](lean/QueryLaw.lean)
proves support preservation under bounded alignment in exact arithmetic.
To test whether access to new neighbors matters, M2D-05 must explicitly
change the support while matching the budget for proposing candidates.

## Reproduce

[Inputs and ChEMBL attribution](../molecular_2d_scaling/REPLAY.md#origins) ·
[Raw rows](../../results/molecular_2d_geometry/raw/) ·
[Receipt digests](../../results/molecular_2d_geometry/receipts.sha256) ·
[Execution logs and chart digests](../../results/molecular_2d_geometry/extras.sha256)

From the Platonic Manifolds root with Python 3.11.7, NumPy 2.4.6, SciPy
1.17.1 and RDKit 2025.09.1, use a clean clone of the lock. All files
needed for measurement are in the repository. No GPU or network is needed.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
r=results/molecular_2d_geometry
(cd "$r" && shasum -a 256 -c receipts.sha256 && shasum -a 256 -c extras.sha256)
python -m experiments.molecular_2d_geometry.analyze "$r/raw" | cmp - "$r/summary.json"
python -m experiments.molecular_2d_geometry.report | cmp - "$r/stages.html"
tmp=$(mktemp -d)
git clone --quiet --local --no-hardlinks . "$tmp/pm"
git -C "$tmp/pm" switch --detach cfb167528c87aa69c1c7c09b8df68c6a4ac75015
(cd "$tmp/pm" && python -m experiments.molecular_2d_geometry.experiment \
   --out "$tmp/run" --workers 5)
diff -qr "$r/raw" "$tmp/run"
```

The original run took 116.29 seconds and the optimized-Python replay
118.91 seconds, with maximum RSS reported by macOS of 496,582,656 and
471,613,440 bytes. These are process measurements. Both produced identical
17-file outputs and summaries. The 36,396 common E7c predictions matched
M2D-01 exactly. The raw records store query and reference IDs and one
prediction per query, stage, label budget and representation. Replaying
the summary uses these predictions and the original cohort label map.
Numerical bytes can change with the BLAS or platform.
