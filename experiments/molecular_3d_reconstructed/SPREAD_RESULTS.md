## Story Emerging from the Data

We asked whether a map could predict how an unfamiliar molecule bends
more accurately if its examples covered a wider range of squeezes and
stretches. It could, and the biggest gain came from stretched bonds.
Swapping in those examples while keeping their old influence made the
predictions worse. Choosing neighbors again helped, and a direct
comparison slightly outperformed adaptive settling. Next we should
test molecules where one bond stretches while another compresses.

## Technical Details & Receipts

**M3D-13 · PRELIMINARY / EXPLORATORY · 16 December 2026.**
[Interactive comparison](../../results/molecular_3d_reconstructed/spread01/comparison.html)
· [Preregistration](SPREAD_PROTOCOL.md)
· [Machine summary](../../results/molecular_3d_reconstructed/spread01/summary.json).

### Wider reference coverage passed

**PRELIMINARY / EXPLORATORY · primary 6-31+G(d,p) · PASS.** At the
same library size, doubling the spread of bond lengths reduced live
split RMSE **29.9%**. Every held-out composition improved on average,
as did every scale averaged across compositions. The largest relative
gain by composition was FCO⁺ at 68.8%. Of 16 individual forecasts, 10
improved and 6 got worse. Error here is RMSE in Hartree/bohr².

| Reference library | Overall error | Error at 90% | Error floor¹ | Outside interval | Signs correct |
|---|---:|---:|---:|---:|---:|
| Original | 0.024108 | 0.016770 | 0.005951 | 3 | 15/16 |
| Shorter only | 0.024896 | 0.012691 | 0.006601 | 3 | 15/16 |
| Longer only | 0.018932 | 0.017479 | 0.003834 | 2 | 15/16 |
| **Wide** | **0.016899** | **0.013488** | **0.002571** | **1** | **15/16** |

¹ Lower bound on error over normalized nonnegative votes with the
specified concentration limit. The map may have additional constraints.
The single-sided replacements are descriptive controls.

| Test group | Original | Wide | Correct signs, original → wide |
|---|---:|---:|---:|
| FCN | 0.032468 | 0.023332 | 4 → 4 |
| FCO⁺ | 0.018137 | 0.005663 | 4 → 4 |
| HCC⁻ | 0.026192 | 0.021576 | 3 → 3 |
| NNH⁺ | 0.015990 | 0.010018 | 4 → 4 |

The preregistered decreases in overall error, 90% error and the floor
each exceeded 0.0002. No group lost sign accuracy or exceeded the
allowed error increase. Both original and wide caught 4 of 5 negative
responses with no false alarms. No vote hit its concentration cap.
No true sign was excluded by either library's bounds.

The main benefit was **more accurate magnitudes**. The 108% structures
accounted for 63.9% of the net reduction in squared error, versus 8.4%
at 90% (descriptive breakdown). The compression-only library helped at
90% while increasing error overall. The extended side supplied weaker
resistance values that brought forecasts down for stretched molecules.
The mean of the reference resistance B rose from 0.102678 to 0.121986
even at equal mean length. A uniform average with local tension got
worse, from 0.050848 to 0.059650.

### What changed in the map?

**PRELIMINARY / EXPLORATORY.** The usable range of B expanded at both
ends. The observed reference extremes and the tighter voting limits
were as follows.

| Library | Smallest B | Largest B | Vote minimum | Vote maximum |
|---|---:|---:|---:|---:|
| Original | −0.001956 | 0.262911 | 0.037525 | 0.184430 |
| Shorter only | −0.001956 | 0.441131 | 0.040905 | 0.263180 |
| Longer only | −0.020154 | 0.262911 | 0.025480 | 0.181139 |
| Wide | −0.020154 | 0.441131 | 0.027432 | 0.260555 |

- Compressed FCO⁺ required B = 0.194013. The larger upper limit allowed
  a forecast near the target. For total response k = −0.051109, the
  original forecast was −0.078178 and wide gave −0.052395.
- Stretched NNH⁺ needed B = 0.029805. The lower limit moved below
  that value. Total response error fell from 0.030093 to 0.018340.
- Stretched HCC⁻ needed B = 0.017147. This is still below the wide
  voting limit. It accounts for the entire remaining interval floor.
  At 96% its answer was inside both intervals, yet both forecasts
  missed the sign. Coverage alone cannot diagnose that sign miss.

The most informative control was changing B in the replacement slots
while retaining the old weights. Error rose from 0.024108 to **0.039575**.
Recomputing the weights for the wide library then improved 15 of 16
forecasts relative to that intermediate step, bringing error down to
0.016899. That last step includes restandardization, geometry and
neighbor selection. It does not isolate the contribution of plasticity.
The wider interval also leaves most error open to other explanations.
The interval floor squared is 2.3% of the actual wide mean squared
error. This ratio is a lower bound on what cannot be removed.

### Settling did not pass its separate test

**PRELIMINARY / EXPLORATORY · HONEST NULL.** Wide-library RMSE by method,
using local T plus a vote on B except where indicated.

| Method | Overall | Signs correct |
|---|---:|---:|
| Response, adaptive | 0.016899 | 15 |
| Response, direct similarity | 0.016094 | 15 |
| Response, fixed insertion | 0.017625 | 15 |
| Response, shuffled links | 0.046456 | 15 |
| Base, adaptive | 0.016783 | 15 |
| Static overlap, adaptive | 0.017264 | 15 |
| Mean resistance | 0.059650 | 15 |
| T alone | 0.099692 | 13 |
| Zero | 0.136107 | 0 |
| Response, adaptive, whole k | 0.055398 | 14 |

Adaptive insertion beat fixed insertion by more than 0.0002 in each
group in the primary calculation. The broader test required that
margin against every named control and at least as many total correct
signs. Direct similarity won on FCN and HCC⁻ and had lower overall
error. Base and static feature controls each beat adaptive response on
FCN. The direct forecast itself improved as coverage widened, from
0.022573 to 0.016094. The benefit therefore extends to simple matching.
The shuffled control preserves initial link strengths as a multiset
and changes their assignment. The adaptive versus fixed comparison
also allows a change in overall link strength.

### Sensitivity and scope

**PRELIMINARY / EXPLORATORY.** All 16 independent energy bends at fixed
lengths agreed with k−T within 1.79×10⁻⁶ Hartree/bohr². Scoring their
reconstructed k gave 0.024108 versus 0.016899, with both decisions
unchanged. The smaller 6-31G calculation also retained both decisions
(0.022701 versus 0.014293). Its HCC⁻ at 96% had k = +0.001978,
compared with −0.001411 for the primary calculation. This was the
only sign reversal, and it brings both methods to 16/16 in the smaller
basis. The adaptive advantage over fixed insertion on every composition
did not survive the smaller basis check. Neither calculation establishes
the experimental sign.

**HYPOTHESIS for a later test.** All the present length changes move
both bonds together. Separate their common change from their difference.
A next test could hold the mean length and the reference count fixed,
compare common scaling with equal and opposite changes, and predict
bending on fresh asymmetric geometries. Compare against direct
similarity again. The current result covers a single bending response
on a small set of linear systems. No further run is part of this study.

### How the comparison was run

**PRELIMINARY / EXPLORATORY.** [Plan](SPREAD_PROTOCOL.md) ·
[Inputs](spread_inputs.sha256) · [Libraries and votes](spread_atlas.py) ·
[Scorer](spread_score.py) · [Driver](spread_run.py).

Each library kept 5 length choices for each of CO₂, N₂O, HCN, HNC
and FHF⁻. For the wider library we replaced 96% and 104% of design
length with 84% and 116% for every identity. The other slots stayed
at 92%, 100% and 108%. Mean length was unchanged for each identity,
and the standard deviation doubled. Shorter only and longer only
replace one slot per identity. Their means change. Replacement was
set by geometry alone. All libraries used the same measurement budget
per example and reused shared measurements. No test composition
occurs in the references or the previous test set.

The LP096 restricted Hartree–Fock instrument measured how the sideways
force on the center changes under small transverse displacements of
prescribed straight structures. Positive k pushes back. Negative k
encourages the bend. T is the contribution of tension already present
along the bonds. The resistance B = k−T is what remains for bending
at fixed adjacent lengths. The primary calculation uses 6-31+G(d,p)
for T and k. The test supplies T from straight center forces, withholds
k and checks B independently from cold energies at fixed lengths.
The smaller 6-31G calculation provides input features, including axial
stiffness. It also supplies a separate sensitivity check with its own T
and k. Units for all three responses and their RMSE are Hartree/bohr².
The test has 4 composition groups with correlated lengths, no independent
laboratory measurements and no claim of ground-state stability.

Every forecast uses a reference-only scale for each feature. The
16-dimensional reference map uses spectral capital, rewarding alignment
and spread. For each new molecule the reference coordinates stay fixed
and the incident links adapt over 8 updates. Each split forecast adds
the test molecule's T to a weighted mean of reference B. The settled
map and its controls use the same effective size of 10 for the
similarity votes. A uniform average uses all 25. The imposed geometries
supply the perturbation. Adaptation changes the choice of examples,
with no reciprocal force on the nuclei. This study leaves molecular
assembly and language alignment open.

**ALGEBRAIC IDENTITY and bound.** For a normalized nonnegative vote w,
write w·B = h + w·(B−h). Discarding negative terms in the second
summand and applying Cauchy gives an upper limit h + √c ‖(B−h)₊‖₂
when ‖w‖² ≤ c. Use −B for the other end. **PRELIMINARY / EXPLORATORY.**
We saved a vote reaching each computed endpoint within 1e−8 for
c = 1/(10−1e−8). For each query we shifted this range by its known
tension before measuring the bend. Distance to that interval gives
a lower bound on absolute error. The floor in the table is the root
mean square of those distances. Falling inside the interval alone
gives no evidence the specific map knows which vote to choose.

**PROVEN (Lean 4) under stated premises.** [Spread.lean](lean/Spread.lean)
proves that, for aligned slots and fixed query tension, the forecast
change is the sum of old weights on new minus old B and changed weights
on new B. For change d from original prediction p and truth y, the
reduction in squared error is d·(2(y−p)−d). The proof covers arithmetic
on supplied values. It leaves the choice of weights and the physical
model to empirical checks. The intermediate forecast depends on which
slot receives each replacement.

### Verification and custody

**PRELIMINARY / EXPLORATORY.** [Independent pre-run review](SPREAD_REVIEW_R1.md)
· [Independent outcome audit](SPREAD_REVIEW_POST.md). The audit covers
the recorded test. This small correlated panel cannot show population
accuracy.

[Blind phase](../../results/molecular_3d_reconstructed/spread01/blind_resources.json)
and [outcome phase](../../results/molecular_3d_reconstructed/spread01/outcome_resources.json)
ran sequentially with one CPU worker and one BLAS thread. The first
phase performed 484 electronic solves and the second 288, with no
abstentions. The phases took 119.83 and 94.02 seconds respectively,
with a peak of 200,212,480 resident bytes. The 24 reference fits include 2 calculation settings,
4 libraries and 3 feature sets each. Only 4 reached the step tolerance.
The primary wide response fit did at step 3,766. Its original comparator
exhausted the 6,400-step budget. All comparisons use the registered
stopping rule. No concentration caps were hit.

Both Python modes passed 107 tests. The first legacy test invocation
could not import RDKit. The full rerun used the cached 2025.09.1 version
for those tests. Lean 4.31.0-rc1 checked Spread, Tension, Readout and
Settling with warnings treated as errors and only standard axioms.
The same electronic and atlas calculations in reverse case and fit
order reproduced the scientific records byte for byte. Timing and
peak memory are checked by hash and excluded from byte replay.

From the leaf root use the [recorded environment](../../results/molecular_3d_reconstructed/spread01/lock.json),
RDKit for the legacy tests and the local LP096 source and basis in the
input manifest. The summary check requires no new solves. Full verify
recalculates both phases. Neither command overwrites existing records.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/spread01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/spread_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in Spread Tension Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$d"/test_*.py
done
python -B -m "$pkg.spread_run" summarize
python -B -m "$pkg.spread_view"
python -B -O -m "$pkg.spread_run" verify
```

- Plan `9d412d2`, reviewed source `ea864a5`, sealed forecasts `138d6ce`, outcomes `16f6177`.
- Input manifest SHA-256 `54f770eaefd287af989a6421fc4f60989a6889c0c2a50eab9daaac108bfc3e0e`.
- Pre-run bundle SHA-256 `195745d07f2b2e995e8d9e319cd5ffe8eb6e9af704310b9ae166755e0868521d`.
- [Blind manifest](../../results/molecular_3d_reconstructed/spread01/blind.sha256) SHA-256 `449df0b107f22b239ac3da720b19ad8f2bde3bd46fdf12d7f01e034788a53a99`.
- [Forecasts](../../results/molecular_3d_reconstructed/spread01/forecasts.json.gz) SHA-256 `868925d7f67ba80741f2bd538d3217561a90441fc10056f70afe4a50585b14ad`.
- [Complete manifest](../../results/molecular_3d_reconstructed/spread01/receipts.sha256) SHA-256 `ed5fdc037ad1a01a4965c7df1fffa094347e80a14050d756bfcabfa53fed0d35`.
- [Summary](../../results/molecular_3d_reconstructed/spread01/summary.json) SHA-256 `a5167589f4254acce1f61709d84a0f4d26651cc1dcb78da7b8454f96a24154ac`.
- [Comparison](../../results/molecular_3d_reconstructed/spread01/comparison.html) SHA-256 `961dc5b2a92c79150ec54492a103d97375559fa8073ead94ef713b05b5cfd961`.
