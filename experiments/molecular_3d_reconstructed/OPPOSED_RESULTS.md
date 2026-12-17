## Story Emerging from the Data

We asked whether the map would predict bending better if it saw
one bond shorten while the other lengthened. It didn't. The map
got the direction right while treating the molecules as too stiff
in the main calculation. Tension and resistance changed in opposite
directions, so the measured tension alone gave away that direction. The next useful
test is whether measuring resistance at a starting shape lets the
map predict how much resistance changes as the molecule moves.

## Technical Details & Receipts

**M3D-14 · PRELIMINARY / EXPLORATORY · 17 December 2026.**
Both preregistered gates returned **HONEST NULL**.
[Interactive comparison](../../results/molecular_3d_reconstructed/opposed01/comparison.html)
· [Machine summary](../../results/molecular_3d_reconstructed/opposed01/summary.json)
· [Preregistration](OPPOSED_PROTOCOL.md).

### Changing which bond gets squeezed

**PRELIMINARY / EXPLORATORY · primary 6-31+G(d,p).** Each library
shows the same individual bond lengths. Together changes both lengths
in the same direction. Opposed replaces 10 of those 25 examples with
oppositely directed movements. All tests reverse the squeeze at fixed
distance between the ends. All errors below are root mean square
errors in Hartree/bohr². Lower is better.

| Library | Total bend k | Pair mean M | Reversal D | k signs | D signs |
|---|---:|---:|---:|---:|---:|
| Together | 0.020773 | 0.019521 | 0.007100 | 15/16 | 8/8 |
| Opposed | 0.023982 | 0.022850 | 0.007282 | 15/16 | 8/8 |

Opposed increased overall bend error **15.5%** and reversal error
**2.6%**. It improved 6 individual shapes and only 1 composition
on average. The criterion required both errors to decrease by more
than 0.0002, with no composition's total bend error increasing by
more than 0.0002. All three conditions failed. The other conditions
passed, including improvement over predicting no reversal effect.

| Molecule | Together k error | Opposed k error | Together D error | Opposed D error |
|---|---:|---:|---:|---:|
| FCN | 0.025173 | 0.030096 | 0.006048 | 0.006003 |
| FCO⁺ | 0.015027 | 0.009626 | 0.012158 | 0.004963 |
| HCC⁻ | 0.027138 | 0.030049 | 0.003541 | 0.006497 |
| NNH⁺ | 0.011402 | 0.019980 | 0.002176 | 0.010453 |

**The sign alone was easy to get right.** The resistance score
uses B = k−T. Even the zero total-response control implies B = −T
after subtracting the known tension. Its reversal sign was correct
in all 8 pairs while its reversal error was 0.058433. In contrast,
the T-only total forecast implies B = 0 and gives zero change, with
D error 0.011163. Both maps beat that no-change baseline, by 36.4%
for Together and 34.8% for Opposed. This is evidence that the
predictions carry some information about the size of the change.
There is no basis to credit sign accuracy to adaptive settling.
Reversing the predicted B values within pairs while preserving T
worsened total RMSE to 0.031117 and 0.028314 respectively.

### How the two physical contributions combined

**PRELIMINARY / EXPLORATORY · post hoc description.** Switching from
negative to positive displacement changed the tension contribution
and the fixed-length resistance in opposite directions in every pair.
The change in resistance partly canceled the change in tension.
The fraction canceled, −(B₊−B₋)/(T₊−T₋), was fairly similar across
the two displacements of a given molecule in the primary calculation.

| Molecule | 0.10 bohr | 0.20 bohr |
|---|---:|---:|
| FCN | 18.7% | 17.8% |
| FCO⁺ | 4.7% | 4.8% |
| HCC⁻ | 27.5% | 26.6% |
| NNH⁺ | 20.8% | 19.3% |

This fraction compares two contributions to a constrained bend
derivative. Energy transfer and time-dependent feedback remain
untested. The opposing
directions persist under the independent fixed-length check and
smaller basis. The percentages change with the calculation.
For example, the smaller NNH⁺ calculation gives 15.1% and 14.3%.
The pattern motivates a simple tension baseline on fresh cases.
No ratio was fitted to score these test outcomes.

### What accounted for the miss?

**PRELIMINARY / EXPLORATORY · descriptive error breakdown.** In the
primary calculation, Opposed overpredicted B in all 16 shapes. Its
error on the mean resistance of each pair accounted for **90.8%**
of its total squared error. The corresponding fraction was 88.3%
for Together. Of the increase in squared error between libraries,
98.2% came from the change in the mean term. These shares follow
directly from the paired identity below. Divide the M mean squared
error by the k mean squared error for the first two shares. Divide
their between-library differences for the third share.

For example, when the second FCN bond was shortened by 0.20 bohr,
the calculated B was 0.100338. Opposed predicted 0.121186. With
T = −0.106287, this left a predicted k of +0.014899 against a
calculated −0.005949. Both maps ranked that shape above its partner
in resistance. Both missed the sign of the total response.

The permitted reference vote interval for B **narrowed**, from
[0.034649, 0.214185] to [0.039870, 0.171277]. Both intervals
excluded the same 3 targets (HCC⁻ at both negative shifts and NNH⁺
at the larger positive shift). Neither interval ruled out any
correct k sign. The lower bound on total RMSE increased from
0.001691 to 0.003683. Most of the observed error lies above these
limits. The narrower interval alone cannot explain the result.

### Did adaptive connections help?

**PRELIMINARY / EXPLORATORY · HONEST NULL.** Within Opposed, all
rows except the last two transfer B and retain the local tension.

| Predictor | Bend error k | Reversal error D |
|---|---:|---:|
| Adaptive response | 0.023982 | 0.007282 |
| Fixed links | 0.023844 | 0.007128 |
| Fixed proportions, matched strength | 0.023736 | 0.007164 |
| Direct similarity | 0.023674 | 0.007441 |
| Shuffled links | 0.064265 | 0.017650 |
| Base measurements, adaptive | 0.022900 | 0.007123 |
| Static overlap, adaptive | 0.020930 | 0.005713 |
| Mean reference resistance | 0.040638 | 0.011163 |
| Local tension only | 0.078979 | 0.011163 |
| Zero total response | 0.110102 | 0.058433 |

The gate required an advantage of more than 0.0002 on both errors
against every control and no fewer correct signs on either quantity.
The adaptive method passed against shuffled, mean, tension and zero.
It failed against the rest. Keeping the initial links in the same
proportions and matching their final total strength gave slightly
lower error on both quantities.

**PRELIMINARY / EXPLORATORY · diagnostic only.** In Opposed, keeping
each pair's measurements together improved adaptive reversal RMSE to
0.005453 and worsened total error to 0.026916. Direct comparison of
the same features gave 0.004317 and 0.026381. For Together, the
corresponding adaptive reversal error grew to 0.026363. This ordering
choice did not generalize across the two libraries. Together with
base inputs alone had errors of 0.017191 on k and 0.003267 on D.
None of these controls replaces the primary method.

### Calculation sensitivity

**PRELIMINARY / EXPLORATORY.** Independent cold energy bends at fixed
lengths agreed with k−T within 1.30×10⁻⁶ Hartree/bohr² and reproduced
both nulls. In the smaller 6-31G basis the overall ranking reversed.
Moving from Together to Opposed improved k RMSE from 0.017681 to
0.017166 and D RMSE from 0.008040 to 0.005764. HCC⁻ and NNH⁺ still
lost more than the allowed margin. Both gates remained null.
Only FCO⁺ at +0.20 bohr changed its total sign across bases, from
+0.009187 to −0.039500. No true D sign changed. The aggregate ranking and the overestimate on every primary
shape are sensitive to the calculation. The broader claim that
opposed examples always hurt is unsupported.

### Next discriminating test

**HYPOTHESIS.** In the primary results, changing displacement size
changed each molecule's calculated pair mean by at most 0.001050.
Test whether a single fixed-length resistance measurement at an
unshifted geometry can anchor the predictions for that molecule.
Give every calibrated comparator the same measurement. Compare the
map's predicted change with holding resistance constant, using
direct neighbors and a simple tension-based rule on new displacements.
Keep predictions without that calibration as a separate baseline.
This would test prediction after a measurement on the new molecule.
It would not establish prediction from an unseen composition alone.
No calibration run or larger benchmark was launched.

### What was held fixed

**PRELIMINARY / EXPLORATORY.** [Preregistration](OPPOSED_PROTOCOL.md)
· [Input manifest](opposed_inputs.sha256) · [Instrument](response_force.py)
· [Atlas](opposed_atlas.py) · [Scoring](opposed_score.py) · [Driver](opposed_run.py).

Each library contains 25 structures across N₂O, HCN, HNC, OCN⁻ and
HCO⁺. HCN and HNC share a composition. The ends are distinguishable
so that moving the center in opposite directions produces physically
distinct labeled geometries. For each identity both libraries retain
92%, 100% and 108% of both design lengths. The other two slots
either move both lengths together by ±0.26 bohr or increase one
by exactly as much as the other decreases. Every adjacent bond has
the same list of lengths in both libraries, including its mean.
This intervention changes how those lengths occur together, the
end-to-end distance distribution and the resulting electronic inputs.
It cannot separate these effects from each other.

We retained the M3D-13 test identities FCN, FCO⁺, HCC⁻ and NNH⁺.
Each received 4 new shapes at signed displacements −0.10, +0.10,
−0.20, +0.20 bohr. The first bond changes by d and the second by −d.
The mean bond length stays fixed within each molecule. No test
composition occurs in the reference libraries. Hashes also exclude
geometry overlap with all 67 previous common-scale structures.
The old test outcomes are absent from both fits. Paired rows are
correlated, and the effective evidence is limited to 4 test identities
on the same straight triatomic scaffold. The reference pool differs
from M3D-13 to avoid duplicate reversed geometries with identical ends.
Only comparisons within this run are controlled.

The LP096 instrument uses restricted Hartree–Fock at prescribed
coordinates. T is the sum of the inward terminal forces divided by
their respective adjacent distances. The total sideways response k
is the negative derivative of generalized force under displacement
of the center relative to the ends with center of mass preserved.
Positive k opposes bending. The primary calculation uses 6-31+G(d,p)
for k and T. We transfer the remaining fixed-length resistance B = k−T.
An independent energy path holds both adjacent lengths fixed while
bending. Both paths use the same electronic model. The smaller 6-31G
calculation supplies the visible stretch probes and its own
sensitivity test. There is no laboratory ground truth here.

**PROVEN (Lean 4), conditional.** [Opposed.lean](lean/Opposed.lean)
uses supplied real responses, tensions and predictions. For each
pair M = (B₊+B₋)/2 is mean resistance and D = (B₊−B₋)/2 is half
the change on reversal. Positive D means greater resistance when
the second bond is squeezed. Each prediction subtracts its own
known T before comparison. The mean squared error of k across the
pair equals squared error on M plus squared error on D. A prediction
with common B across the pair therefore incurs at least D² even
if it gets M exactly right. Swapping only the two predicted B values
increases the pair's squared error on average by four times the
product of true and predicted D. A negative increase means the swap
performed better. These are arithmetic identities. They make no
assumptions about how well the electronic model represents nature.

**PRELIMINARY / EXPLORATORY.** All primary forecasts were sealed
before measuring any fresh test bend. The 19 inputs include the
current forces and the resistance to stretching along each pair,
as well as T. The original representation orders each measured field
separately. The diagnostic representation keeps the measurements
of each pair together, in distance order. None of the maps sees
the identity, displacement label or other test structures as features.
Scaling uses references only. The reader combines T with a weighted
reference vote on B, with an effective size of 10 for similarity
votes and 25 for the plain mean.

The reference map balances alignment and spread through spectral
capital. Its 16-dimensional unit rows stay fixed during test insertion.
The incident couplings change over 8 updates per query. We compare
against keeping links fixed, uniformly multiplying initial links to
match each final total, shuffling link targets, and using direct
similarity. The physical probes are externally imposed. Atlas
dynamics change the predictions and exert no force on the atoms.
No spontaneous assembly, language alignment or universal mechanism
is inferred.

### Verification and custody

**PRELIMINARY / EXPLORATORY.** [Independent pre-run review](OPPOSED_REVIEW_R1.md)
· [Post-run audit](OPPOSED_REVIEW_POST.md). Both Python modes passed
116 tests. Lean 4.31.0-rc1 checked all four local declarations with
warnings treated as errors and standard axioms only. Of 8
primary-basis maps, 5 reached the step budget. Overall, 11 of 16 maps reached the
6,400-step budget without convergence. Both primary response maps
reached that limit. Their incident coupling totals changed by factors
of 1.135–1.175 for Together and 1.159–1.180 for Opposed. The strength
control multiplies each initial row by its own measured factor.
No concentration cap was hit. The driver used
one CPU worker and one BLAS thread. We reused 13 archived references,
measured 22 new reference configurations and 16 test geometries and
fit 16 reference maps. The [blind phase](../../results/molecular_3d_reconstructed/opposed01/blind_resources.json)
recorded 796 electronic solves and the [outcome phase](../../results/molecular_3d_reconstructed/opposed01/outcome_resources.json)
recorded 288. The measured phases took 202.65 and 119.54 seconds
after imports. Peak resident memory reached 191,561,728 bytes. No accelerator, omissions or abstentions.
Reverse case and fit execution under optimized Python reproduced each
scientific receipt byte for byte. Resource metadata is checked by hash.

Run from the leaf repository with the [locked environment](../../results/molecular_3d_reconstructed/opposed01/lock.json),
the local sibling LP096 checkout in the input manifest and RDKit
2025.09.1 for legacy tests. Summary verification reads saved rows,
weights and forecasts. Full verify reruns the solver without replacing
the originals.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/opposed01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/opposed_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Opposed.lean"
for opt in "" "-O"; do
  python -B $opt -m unittest "$d"/test_*.py
done
python -B -m "$pkg.opposed_run" summarize
python -B -m "$pkg.opposed_view"
python -B -O -m "$pkg.opposed_run" verify
```

- Plan `1c8ab81`, reviewed code `fcb6904`, blind predictions `d8d0198`, outcomes `9ce6941`.
- Input manifest SHA-256 `a7c5ea2fbda405cdd6b65caf86ca345da57faa4d2dc660b8aafeddc6c82b62db`.
- Pre-run bundle SHA-256 `1506fd5a7916ef351190116a021990552fefa48c31c27fa4392ee8366d6fa2e5`.
- [Blind manifest](../../results/molecular_3d_reconstructed/opposed01/blind.sha256) SHA-256 `5e7d8a9450bf48ddff7d421515db839d42a0b850de9b5ed45c50d5b66ddc1a8d`.
- [Forecasts](../../results/molecular_3d_reconstructed/opposed01/forecasts.json.gz) SHA-256 `f09b824ec3a67cf8c6b711b88ccb011342cf2ffef54dc242c9abee52da1c64f1`.
- [Complete manifest](../../results/molecular_3d_reconstructed/opposed01/receipts.sha256) SHA-256 `75a90caebefed71dc7d4961c1505d3507d3f2b8aaf12eefb309a49cc78fe7ec0`.
- [Summary](../../results/molecular_3d_reconstructed/opposed01/summary.json) SHA-256 `9749366aeb193261e712534cb874aab9e7bd57d8298a543e646ab03fe11c542c`.
- [Comparison](../../results/molecular_3d_reconstructed/opposed01/comparison.html) SHA-256 `2ae8bcef9754b539e7d246a918656cd14501ecc8fd7066eaf1aa540a9b51e2ba`.
