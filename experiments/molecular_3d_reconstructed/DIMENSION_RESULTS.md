# M3D-07 · Did the original atlas run out of dimensions?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HONEST NULL · 15 December 2026**

The original atlas had more structure than a participation ratio of
2.93 suggested. One direction held about 56% of the weight. It took a
median of **ten directions** to reach 95%. After subtracting the shared
average, the remaining variation had a participation ratio of 7.20.
The first number measures concentration and gives no count of the
independent coordinates of chemistry.

Doubling the available width barely changed that concentration. Increasing
the incentive to spread the reference points changed it substantially.
The surprise was how sensitive the result was to **how we placed a new
molecule**. At 16D, the stronger spread reward increased the ratio to
11.33. Force error rose 45.55% when we strengthened the corresponding
query rule as well. With the original rule and the same new reference
points, force error fell 3.57% relative to baseline. The two
substitutions, held out as one family, accounted for 98.34% of the
overall increase when both exponents changed together.

That improvement still lost to predicting no change. None of the 15
new live fits converged within the budget. This is evidence about the
finite-step procedure on the existing paths. It cannot settle what an
equilibrated, larger molecular atlas could do.

[Preregistration](DIMENSION_PROTOCOL.md) · [Prior sweep](SETTLING_RESULTS.md) ·
[Independent source review](DIMENSION_REVIEW_R1.md) · [Post-run audit](DIMENSION_REVIEW_POST.md) ·
[All spectra, comparisons and controls](../../results/molecular_3d_reconstructed/dimension01/summary.json)

## Which directions carried the weight?

**PRELIMINARY / EXPLORATORY.** Each row reports medians across five live
reference fits. The solver maximizes Cₚ = I × PRᵖ. I is weighted alignment
and PR is the participation ratio of the reference coordinates. The
exponent p controls the relative reward for spread. The two widths start
from the same 16 Gaussian columns, with an extra independent block
appended before normalization for 32D.

**ALGEBRAIC IDENTITY.** PR is (Σλ)²/Σλ² for the scatter eigenvalues λ.
The 95% count uses their cumulative sum. Centering subtracts the training
centroid before recomputing the spectrum. The leading share is the first
mode's share of the original trace. The centroid share measures how much
squared norm lies in the common mean. These are different quantities.
[Centering and eigendecomposition](dimension_spectra.py) were diagnostic
only. Forecasts always used the original coordinates.

| Width, p | PR | Centered PR | Modes to 95% | Centered modes to 95% | Leading share | Centroid share |
|---|---:|---:|---:|---:|---:|---:|
| 16D, ½ | 2.933 | 7.204 | 10 | 12 | 56.08% | 55.50% |
| 16D, 1 | 11.331 | 14.423 | 15 | 15 | 21.29% | 21.15% |
| 32D, ½ | 3.035 | 8.086 | 12 | 17 | 54.78% | 54.46% |
| 32D, 1 | 20.481 | 29.090 | 30 | 30 | 15.61% | 15.55% |

**PROVEN (Lean 4).** [Four results](lean/Dimension.lean) show that a
single mode with positive share a bounds PR by 1/a². One mode holding
half the weight keeps PR below four even when arbitrarily many residual
modes split the other half equally. Removing that mode then leaves PR
equal to the number of residual modes. Removing a mode and centering
need not coincide. These statements concern supplied spectra. All four
checks used only propext, Classical.choice and Quot.sound.

## What did capital reward?

**PRELIMINARY / EXPLORATORY.** Compare each capital column down the table,
using the same formula on all solutions. At 16D the stronger exponent
more than halved alignment. It raised C₁ and lowered C½. The original
training similarities already favored concentration. The positive part
of the affinity matrix had median PR 2.889. Its leading 16 eigenvalues
captured at least 99.999% of positive squared spectral mass in every
fold. The baseline reached a median 99.740% of the trace-relaxed upper
bound on C½. This explains why adding coordinates offered little room
to raise that score. A high fraction of this bound does not imply good
forecasts or a converged fit.

| Width, p | Alignment I | C½ | C₁ | C½ / bound | Live converged | Median relative gradient |
|---|---:|---:|---:|---:|---:|---:|
| 16D, ½ | 119.797 | 207.370 | 353.892 | 99.740% | 4/5 | 8.919e-7 |
| 16D, 1 | 51.950 | 175.075 | 590.012 | 84.162% | 0/5 | 1.480e-4 |
| 32D, ½ | 116.226 | 207.418 | 362.840 | 99.753% | 0/5 | 2.644e-5 |
| 32D, 1 | 36.786 | 166.621 | 754.706 | 80.043% | 0/5 | 5.675e-4 |

All fits had the same 6400-step ceiling. Four baseline live fits stopped
early. Every new live fit reached the ceiling. The numbers of native
convergence flags among all 60 arm-by-fold records in table order were
35, 1, 0 and 0. Some controls share a reference solve. No asymptotic
comparison follows.

## Separating the reference atlas from query insertion

**PRELIMINARY / EXPLORATORY.** The standard method uses insertion exponent
q = p. For the crossed control we held the reference positions fixed,
rescaled the insertion coefficient by q/p and restarted all eight
adaptive query updates from the same incoming edges. Comparing down a
fixed q column isolates the reference change at a common insertion rule.
It still includes the fitted alignment and covariance. Comparing across
q for one row holds all reference points fixed.

Targets are signed changes in force magnitude or energy per mass-weighted
path distance on six previously examined LP096 trajectories. The reference
set excludes each whole family, including the two substitutions together.
Divide path MSE by the best possible error for a shared forecast for both
approaches with oracle access to their mean. Average within families,
then equally over families. Lower is better. The [same 120 pairs and
controls](TRANSITION_PROTOCOL.md) are used throughout.

| Width, p | Force q=½ | Force q=1 | Energy q=½ | Energy q=1 |
|---|---:|---:|---:|---:|
| 16D, ½ | 2.06709 | 3.18967 | 2.39079 | 2.46060 |
| 16D, 1 | 1.99338 | 3.00867 | 2.43763 | 2.48442 |
| 32D, ½ | 2.08598 | 2.38482 | 2.61574 | 2.31430 |
| 32D, 1 | 2.18553 | 2.27960 | 2.70797 | 2.78483 |

Zero change scored **1.93593 on force and 1.05711 on energy**, ahead of
every live combination above. Direct snapshot force loss was 1.81622.
Direct previous-alignment energy loss was 1.00733. The standard arms
failed both original gates for older history and atlas transfer for
both targets at all four settings. No vote temperature hit its cap.

**Primary decision · HONEST NULL.** The planned 16D change raised PR in
all five families and improved force with q fixed at ½ in four. It
improved force with both rules in only three, short of the required
four. Overall force error increased with the standard rule. The secondary
32D comparison also failed to show lower force error from raising p,
even with q fixed. No alternate condition replaces the primary.

| Held-out family | PR change | Force baseline | Force p=1, q=1 | Force p=1, q=½ |
|---|---:|---:|---:|---:|
| Hydrogen exchange | 8.43809 | 3.67320 | 3.62261 | 3.45562 |
| Malonaldehyde | 8.36087 | 1.32395 | 1.57435 | 1.44222 |
| Two substitutions | 8.35945 | 2.31982 | 6.94958 | 2.22805 |
| Diels–Alder | 8.46975 | 1.25553 | 1.22095 | 1.20322 |
| Amide segment | 8.39933 | 1.76293 | 1.67587 | 1.63782 |

**PRELIMINARY / EXPLORATORY.** These are the four planned contrasts.
Positive gains mean lower loss. Fixed means q=½ throughout. A joint
win requires higher PR and lower error with both rules in the same
family. The exponent changes from ½ to 1 and width from 16 to 32.

| Change | Δ median PR | Force gain | Fixed gain | Joint | Energy gain | Fixed gain | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exponent at 16D | 8.39766 | -0.94159 | 0.07370 | 3/5 | -0.09363 | -0.04684 | 2/5 |
| Exponent at 32D | 17.44599 | -0.19362 | -0.09955 | 0/5 | -0.16909 | -0.09223 | 1/5 |
| Width at p=½ | 0.10151 | -0.01889 | -0.01889 | 3/5 | -0.22495 | -0.22495 | 1/5 |
| Width at p=1 | 9.14984 | 0.72907 | -0.19215 | 0/5 | -0.30042 | -0.27035 | 1/5 |

The exponent effect at 32D minus that at 16D was +9.04833 for median PR.
The corresponding force gain difference was +0.74796 with native
insertion and −0.17325 with fixed q. The energy differences were
−0.07546 and −0.04540. These are descriptive interactions on shared data.

**HYPOTHESIS.** The insertion rule may distort which references matter
for the two substitutions. A focused follow-up could hold the anchors
fixed and measure which votes move when q changes, checking ordinary
geometric and electronic similarity alongside physical errors. No new
reaction, independent chemistry or language claim is supported here.

## Verification and custody

**PRELIMINARY / EXPLORATORY.** The baseline reproduced all M3D-06
endpoint folds byte for byte before scoring the new settings. Direct
forecasts were unchanged. The [driver](dimension_run.py) used one CPU
worker and one BLAS thread, 152.81 s after imports and peak RSS
407,977,984 bytes. Exact kernel sharing reduced 240 arm-by-fold records
to 180 reference solves. There were 34,560 standard forecasts and 960
additional crossed forecasts per target, with no abstentions.

Independent rescoring reproduced the spectra, votes, losses and
decisions. All 57 tests passed with and without Python optimization. Reverse-arm
replay reproduced the lock, four compressed raw files and summary
byte for byte. The resource receipt is hash checked. The [environment
lock](../../results/molecular_3d_reconstructed/dimension01/lock.json)
records the Python stack. Use local Foundation Lean 4.31.0-rc1.
Only the bridge and geometry tests require RDKit 2025.9.1.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/dimension_inputs.sha256"
(cd "$r/dimension01" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Dimension.lean"
python -B -m unittest "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -O -m unittest "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -m "$pkg.dimension_run" summarize
python -B -O -m "$pkg.dimension_run" verify
```

- Plan `f5b1338a78bbef60174aed72ce76a2f0936dc783`, code `3feaeec2331d432805a33d65d29bae5c5c78f61e`, receipts `3ae4684fb6fb3a7a6d048a8b0b927a5667665c59`.
- Pre-run bundle SHA-256 `6a42e413b63b56bcc614a898db99ca5dddf4415e0e898399d3b2685d082a19dd`.
- Summary SHA-256 `5cff2f9c45d06f4af44c44a78842b92d3d3b5bd3956449fc366b7c5de85279d5`.
- [Manifest with all four raw hashes](../../results/molecular_3d_reconstructed/dimension01/receipts.sha256) SHA-256 `4cb277feaf100982ea208d6e74d716a5fb7fe03ee9361d127fbf8a1f19c5f0e3`.
