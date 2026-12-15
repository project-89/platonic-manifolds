# M3D-02 · Does 3D geometry add information to molecular language retrieval?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · 15 December 2026**

Changing distances through the bond graph to distances through space
moved the [pilot spectra](README.md) substantially. That movement did
little to identify a molecule's language state. On 1,011 held-out
queries, adding 3D to the live 2D representation lost more correct
Qwen matches than it gained in each of three reference draws. ZeroNN
showed a smaller average decline. Both estimates remain compatible with
small gains or losses.

The clearest change was in the secondary question of *which drug class*
a structure belongs to. With 768 labels, class recall rose by 1.38
percentage points when we added 3D. Distances along bonds gave a similar
increase. The data support testing what the two extra measurements have
in common, including their charge and atom-pair information. We cannot
attribute that increase specifically to folding in space.

[Preregistration](GEOMETRY_PROTOCOL.md) ·
[Source review](GEOMETRY_REVIEW.md) ·
[Independent recomputation](GEOMETRY_REVIEW_POST.md) ·
[All endpoints and bands](../../results/molecular_3d_reconstructed/geometry01/summary.json) ·
[Raw receipts](../../results/molecular_3d_reconstructed/geometry01/receipts.sha256)

## What changed on the same molecules?

**PRELIMINARY / EXPLORATORY** · The query saw a structure without a
name. We asked where its own language vector ranked among the 202 or
203 held-out candidates in its fold. A hit means it ranked in the top
ten. The map had 768 paired references. The Qwen target is the cached
Qwen2.5-1.5B layer 14 state for “The pharmacological class of [drug] is”.
The secondary target is the ZeroNN name vector from the 1,024D window-5
slice of the partial 9.2B-token atlas. Neither target is a new 7B evaluation.

| 2D + 3D minus control | Qwen change in points [95% band] | ZeroNN change in points [95% band] |
|---|---:|---:|
| Live 2D | −0.89 [−2.40, +0.57] | −0.40 [−1.64, +0.81] |
| Live 2D + bond paths | −0.56 [−1.88, +0.73] | −0.26 [−1.54, +1.07] |
| Live 2D + wrong 3D references | +1.45 [−0.28, +3.28] | +1.32 [0.00, +2.77] |

The Qwen comparison with 2D had 150 gains, 177 losses and 2,706
unchanged hit decisions over 3,033 molecule–draw pairs. The differences
by draw were −0.30, −0.69 and −1.68 points. The three draws reuse
molecules. We averaged draws within each molecule and resampled the
469 structure groups together across methods 4,000 times. The bands
describe sensitivity to group composition with fitted maps and galleries
fixed. They exclude refitting uncertainty. Zero in the last row is
rounded. No independent-trial or multiplicity-adjusted claim follows.

**Primary decision · NO CLEAR GAIN.** All three Qwen bands include zero.
The primary test therefore fails even before applying the separate
graph clipping rule. Assigning correct shapes to references did better
on average than scrambling them, but the mean fell below 2D alone.
Beating a disruptive placebo would be insufficient evidence for a gain.

**One graph bin clipped.** Buprenorphine (row 917, CHEMBL511142) had
normalized bond-path power −0.0002007416777131362 at k = 4.059305 Å⁻¹
(index 20 of 24). A shortest-path metric need not be realizable by
atoms in Euclidean 3-space. We retained the log floor of 10⁻¹² and
kept the row in all 12 reference sets and three test sets where it
occurred. This can affect a whole fitted bond-path map. It also
independently blocks a positive interpretation under the plan.
No spatial power clipped. Neither 2D alone nor 2D + 3D uses the
clipped graph feature. There was no exclusion or change of control.

## What the controls tell us

**PRELIMINARY / EXPLORATORY** · All entries are percentages. Q and Z
denote Qwen and ZeroNN. Swap is balanced two-way matching within drug
class across 5,752 different-group pairs per draw, pooled within 26
represented classes. Pairs overlap. Recall is 27-class macro recall
using 10 neighbors and the first 128 or all 768 reference labels.

| Source | Q Top-10 | Z Top-10 | Q Top-1 | Z Top-1 | Q swap | Z swap | Recall 128 | Recall 768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D | 31.26 | 21.56 | 7.39 | 4.88 | 75.42 | 73.51 | 12.90 | 24.26 |
| 2D + bond paths | 30.93 | 21.43 | 6.89 | 5.28 | 73.66 | 73.18 | 13.70 | 25.83 |
| **2D + 3D** | 30.37 | 21.17 | 6.50 | 4.88 | 75.29 | 74.13 | 13.88 | 25.65 |
| 2D + wrong 3D references | 28.92 | 19.85 | 6.53 | 4.32 | 73.33 | 73.09 | 12.55 | 23.49 |
| 2D + 3D, frozen atoms | 30.37 | 21.17 | 6.50 | 4.88 | 75.29 | 74.13 | 13.88 | 25.65 |
| 2D + 3D, WK95 free H | 30.40 | 21.20 | 6.50 | 4.88 | 75.30 | 74.13 | 13.89 | 25.64 |
| 2D + 3D, permuted atomic shapes | 30.17 | 21.27 | 6.82 | 4.78 | 75.14 | 74.29 | 13.79 | 25.80 |
| Fixed 2D query | 30.83 | 21.69 | 7.32 | 4.68 | 75.98 | 72.07 | 12.82 | 24.35 |
| Fixed query + bond paths | 30.43 | 21.53 | 6.63 | 5.14 | 72.89 | 72.07 | 13.49 | 26.00 |
| Fixed query + 3D | 29.51 | 20.67 | 6.10 | 4.71 | 74.99 | 73.70 | 13.57 | 25.62 |
| Bond paths alone, 32D map | 9.40 | 8.74 | 1.58 | 1.19 | 56.48 | 58.13 | 6.08 | 11.47 |
| 3D alone, 32D map | 9.20 | 7.81 | 1.02 | 0.59 | 51.24 | 55.90 | 6.35 | 12.74 |
| Dense E7c | 23.28 | 16.78 | 4.02 | 3.56 | 75.35 | 71.60 | 12.56 | 24.73 |
| Spelling (privileged) | 50.81 | 59.12 | 15.43 | 21.20 | 91.14 | 93.42 | — | — |

- **Class information.** With 768 labels the paired 3D change was
  +1.38 points [+0.10, +2.63] over 2D and −0.19 [−1.28, +0.98]
  versus bond paths. With 128 labels the corresponding differences
  were +0.98 [−0.20, +2.07] and +0.17 [−0.70, +0.97]. Secondary
  endpoints cannot change the primary verdict.
- **Names.** Spelling alone was a strong privileged predictor. After
  subtracting its prediction from each native candidate, Qwen Top-10
  was 7.48%, 7.12% and 7.22% for 2D, 2D + bond paths and 2D + 3D.
  ZeroNN gave 4.15%, 3.69% and 3.40%. This subtraction changes the
  target. It cannot isolate semantics. Shuffling reference-to-language
  correspondences gave 5.41%, 5.34%, 5.84% on Qwen and 6.50%, 5.47%,
  5.90% on ZeroNN. Among the 166 strict queries against full galleries
  (unseen generic scaffold and no listed stem), Qwen gave 23.90%,
  24.30%, 24.10% and ZeroNN gave 15.66%, 16.87%, 15.46%.
- **Atoms and adaptation.** Living and frozen LP096 atomic solutions
  gave identical recorded ranks, swap outcomes, rounded cosines and
  class predictions. WK95 with free H was within 0.04 points on both
  Top-10 endpoints. Even permuting the density shapes at fixed electron
  count changed Qwen Top-10 by only 0.20 points. The fixed query
  control freezes incident molecular edges, a different intervention.
  No superiority of an atomic model or adaptive law follows.

## Scope and replay

**PRELIMINARY / EXPLORATORY** · This is one prespecified way to make
shape accessible. We held the 2D capital trajectory fixed across
additions and assigned 49/305 of squared source norm to a size- and
charge-residualized 49D block. PCA and the orthogonal map are refitted
on references only. Adding a block can displace useful directions in
the 256D map. These measurements do not bound all information about
3D shape available in language. The cohort was previously studied.
Each archived pH 7.4 geometry represents one best conformer of the first
isomer. Pairwise distances cannot distinguish mirror images. Both
distance arms share the [known charge symmetrization issue](../../papers/02_3d_molecular_resonance/FINDINGS_R3D_v1_1.md)
for warfarin, acenocoumarol, phenprocoumon and dicumarol.

All 15 fits reached the 400-step limit without convergence. Median final
relative gradient was 0.000785. Relative motion of the query couplings
over eight updates ranged from 0.126 to 0.159. These are finite-time
results. The 3D block enters only at readout. The experiment supplies
no energy budget, causal attribution to coherence ascent, zero-shot
naming or clinical prediction.

All 1,011 identity, atom, coordinate and charge checks passed. The ten
pilot spectra matched exactly and maximum legacy WK95 discrepancy was
1.65 × 10⁻¹⁴ or less. All requested projection widths were supported.
All 15 splits reproduced both archived live Top-10 decision vectors and
both label-pool predictions exactly. The CPU run used two workers,
one BLAS thread per worker, 122.96 seconds after imports and peak
RSS 964,591,616 bytes. No model inference, remote service or GPU was used.

Start from the platonic-manifolds root with the locked local inputs.
The [input hashes](geometry_inputs.sha256) extend [M3D-01](inputs.sha256).
The [extractor](geometry_features.py), [transfer code](geometry_transfer.py),
[summary](geometry_summary.py) and [driver](geometry_run.py) use Python
3.11.7, NumPy 2.4.6, SciPy 1.17.1 and RDKit 2025.09.1 on macOS arm64.
Byte equality depends on this environment. Use the following for
offline verification. The driver refuses to overwrite a recorded run.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
pkg=experiments.molecular_3d_reconstructed
d=experiments/molecular_3d_reconstructed
shasum -a 256 -c "$d/inputs.sha256"
shasum -a 256 -c "$d/geometry_inputs.sha256"
(cd results/molecular_3d_reconstructed/geometry01 && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$pkg.test_bridge" "$pkg.test_geometry"
python -B -O -m unittest "$pkg.test_bridge" "$pkg.test_geometry"
python -B -m "$pkg.geometry_run" --summarize geometry01
python -B -O -m "$pkg.geometry_run" --verify geometry01
```

All 14 unit and integration tests passed in both modes. Recomputing
from the archived trials returned the exact summary bytes. A full
optimized replay reproduced the lock, extracted features, cohort, all
15 trial records and summary byte for byte. The original resource
record was hash-checked separately.

**Local provenance**

- Preregistration `f7517bb8ad7bbb027b2cac102a4b1b816e08ac18`
- Locked code `de43e3a2946836fe53ac9c03e64921748cb26f6b`
- Raw and summary commit `5dd294448f83061f2d15fd28dd55440a040d17a0`
- LP096 SHA-256 `070adb72b410e7263fd62a9b30aa28003ca1f4481d3859a3066191fffc24c8eb`
- Lock SHA-256 `167199b4e7e889d22f6ec669d370fe30920b6e58f082ea1d3d4a64638b27b1bb`
- Features SHA-256 `81886bd5b576a23bcf615d473054a00cae4fc154cd1796f3184fbe4061434b2e`
- Summary SHA-256 `0f460335f6a1c9e021dff0ffd5fb82820e58ad4a7c5b2f236d492ca46d61a1fb`
- Receipt manifest SHA-256 `f0dc4d40e2441782ceef8f0786d2b9b00ebe803a0933104d26daa968153a7ff5`
