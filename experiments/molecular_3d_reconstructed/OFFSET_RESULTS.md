## Story Emerging from the Data

We asked whether measuring how stiff each molecule is at the start
would help the map predict bending when a bond is squeezed. The result
was mixed. Correcting a persistent overestimate brought every main
forecast closer, but it pushed a weak response across zero. The map
knew which side would resist more, yet it predicted that
switching sides would matter less as the squeeze grew, when the
calculation showed the reverse for every molecule. Next we should
test whether the map can borrow the rate at which resistance
changes from similar molecules.

## Technical Details & Receipts

**M3D-15 · PRELIMINARY / EXPLORATORY · 17 December 2026.**
[Preregistration](OFFSET_PROTOCOL.md) ·
[Interactive comparison](../../results/molecular_3d_reconstructed/offset01/comparison.html)
· [Raw receipts](../../results/molecular_3d_reconstructed/offset01/receipts.sha256).

### Primary decisions

**PRELIMINARY / EXPLORATORY · Opposed · 6-31+G(d,p).**
All errors below are root mean squares in Hartree/bohr². Lower is
better. The main comparison uses 4 equally weighted molecules, each
at 4 fresh displacements. Each of 8 pairs reverses the squeeze while
holding the end-to-end distance fixed.

| Preregistered question | Decision | Decisive observation |
|---|---|---|
| Does the starting correction help without losing correct bend signs? | **HONEST NULL** | Error fell 53.23% and every individual error fell, but signs dropped from 16/16 to 15/16. |
| Does the corrected map predict more than holding resistance fixed or using tension linearly? | **PASS** | Both overall errors beat both controls by more than 0.0002 and neither sign count declined against either control. |
| Can we credit the advantage specifically to adaptive settling? | **HONEST NULL** | Fixed links and strength-matched links both gave smaller errors on both measures. Direct similarity also gave smaller total error. |

Total bend k is positive when the molecule resists a sideways displacement.
D measures the effect of switching the squeeze from one bond to the
other after removing the straight tension. Its sign identifies the
higher-resistance side. The measured k signs split 12 positive and
4 negative, and D signs split 6 positive and 2 negative. None fell
within the ±0.0001 unresolved region. No vote hit the concentration
cap. All gates are descriptive, without statistical significance claims.

| Forecast | Total k | Mean M | Reversal D | k signs | D signs | Change signs |
|---|---:|---:|---:|---:|---:|---:|
| Original map | 0.026842 | 0.024757 | 0.010373 | 16/16 | 8/8 | 9/16 |
| **Corrected map** | **0.012554** | **0.007071** | **0.010373** | **15/16** | **8/8** | **13/16** |
| Hold starting resistance | 0.014804 | 0.001211 | 0.014755 | 14/16 | 0/8 | 0/16 |
| Reference tension rule | 0.012773 | 0.003543 | 0.012272 | 14/16 | 8/8 | 11/16 |
| Direct similarity | 0.012292 | 0.006050 | 0.010700 | 15/16 | 8/8 | 12/16 |
| Fixed links | 0.012257 | 0.006685 | 0.010274 | 15/16 | 8/8 | 13/16 |
| Matched strength | 0.012486 | 0.007032 | 0.010318 | 15/16 | 8/8 | 13/16 |
| Shuffled links | 0.022141 | 0.006705 | 0.021101 | 14/16 | 2/8 | 5/16 |
| Static overlap with live links | 0.013239 | 0.009132 | 0.009585 | 15/16 | 8/8 | 11/16 |
| Base features with live links | 0.013495 | 0.008087 | 0.010803 | 15/16 | 7/8 | 11/16 |
| Pair-preserving live, exploratory | 0.012390 | 0.009897 | 0.007455 | 16/16 | 8/8 | 11/16 |
| Pair-preserving direct, exploratory | 0.010425 | 0.007671 | 0.007060 | 15/16 | 8/8 | 15/16 |

All alternatives to the original map above receive the same measured
starting value. Change means B−B₀, relative to that starting value.
Its numerical error equals the k error. The hold rule predicts zero
change and zero D, counted as misses on resolved signs. All primary
M signs were correct for the methods above.

### A smaller error can cross zero

**PRELIMINARY / EXPLORATORY.** The original map overestimated k at
all 16 shapes. Its mean term accounted for 85.1% of squared error.
After calibration that share fell to 31.7%. The correction subtracts
the same starting error in both directions, leaving D unchanged.
The 3 cyclic mismatches of molecule and correction gave k errors
0.022456, 0.013838 and 0.022761. Each helped relative to the original
map. The correctly paired correction was best of these four assignments.
This diagnostic has no gate.

| Molecule | Starting B₀ | Map at start | Original k error | Corrected k error | Tension rule k error | Corrected k signs |
|---|---:|---:|---:|---:|---:|---:|
| FCN | 0.088025 | 0.113701 | 0.032146 | 0.011816 | 0.011658 | 4/4 |
| FCO⁺ | 0.110531 | 0.114855 | 0.009537 | 0.005873 | 0.005067 | 4/4 |
| HCC⁻ | 0.037831 | 0.066711 | 0.033023 | 0.009312 | 0.010180 | 3/4 |
| NNH⁺ | 0.057123 | 0.066985 | 0.025829 | 0.019224 | 0.019682 | 4/4 |

For HCC⁻ at +0.15 bohr, B = +0.046806 and T = −0.046044 nearly
cancel. The calculated k is +0.000762. Calibration moved the forecast
from +0.024906 to −0.003973. The absolute error shrank while the
predicted response changed sign. The independent energy check also
gave +0.000762 to six decimals. The preregistered sign safeguard
therefore matters even though the correction improved both displacement
sizes and every molecule.

### The stronger squeeze

**PRELIMINARY / EXPLORATORY.** The reference tension rule adds
β(T−T₀) to the starting B₀, then adds each shape's T. Its slope
β = −0.030354 uses only the 10 outer reference changes from the 5
reference designs, with no intercept. The corrected map beat that rule
by **0.00021898** on total response, just **0.00001898** beyond the
required margin. The corresponding D advantage was 0.00189828.
The total advantage came from the smaller displacements. For the
larger displacements the tension rule gave lower k error.

| Size in bohr | Original k | Corrected k | Hold k | Linear k | Corrected D | Linear D |
|---|---:|---:|---:|---:|---:|---:|
| 0.15 | 0.022240 | 0.005824 | 0.010513 | 0.008994 | 0.004825 | 0.008845 |
| 0.25 | 0.030763 | 0.016771 | 0.018106 | 0.015665 | 0.013854 | 0.014932 |

**PRELIMINARY / EXPLORATORY · post hoc reading of the sealed pairs.**
The change in magnitude across the two squeeze sizes was not a
decision gate. The primary calculation gave a larger absolute reversal
effect for every molecule. Both the original and corrected maps
predicted a smaller absolute effect in all 4 cases. They nevertheless
got all 8 reversal signs right. The tension rule got the growth
direction right in all 4 and underestimated the absolute effect in
all 8. Here D retains its sign.

| Molecule | Calculated D, small → large | Live D, small → large | Linear D, small → large |
|---|---:|---:|---:|
| FCN | +0.009511 → +0.016516 | +0.006219 → +0.001668 | +0.001579 → +0.002928 |
| FCO⁺ | +0.003502 → +0.006667 | +0.008730 → +0.004940 | +0.002221 → +0.004143 |
| HCC⁻ | +0.008195 → +0.014060 | +0.003997 → +0.003367 | +0.000917 → +0.001640 |
| NNH⁺ | −0.016460 → −0.028035 | −0.010352 → −0.007300 | −0.002481 → −0.004656 |

Direct similarity, fixed links and matched strength all showed
the same reversal shrinkage in this library. Their common inputs,
distance calculation and voting rule remain possible causes.
The comparison does not isolate one cause. Keeping pair data together
with direct similarity lowered primary overall error in an exploratory
arm, yet captured the increase only for HCC⁻. Its total error rose to
0.037794 with Together. It has no claim to be a selected winner.

### What the map knew

**PRELIMINARY / EXPLORATORY.** This is a conditional forecast for
new geometries of familiar molecules. The starting shapes and the four
test compositions were known from earlier work. The 16 displaced
geometries were distinct from all 83 earlier sealed geometries.
The four displacements per molecule are related observations. The
reference set excludes all four test compositions. Each library has
25 rows for N₂O, HCN, HNC, OCN⁻ and HCO⁺ from the
[archived design](OPPOSED_PROTOCOL.md). Opposed exchanges length
between bonds in its outer reference slots. Together moves both
bonds in the same direction. The two libraries share the same
individual bond lengths.

Every test changes the first length by d and the second by −d.
The starting lengths in bohr are FCN (2.40, 2.19), FCO⁺ (2.40,
2.12), HCC⁻ (2.02, 2.35) and NNH⁺ (2.10, 1.95). These are imposed
straight shapes. No equilibrium assumption enters the calculation.
At each new shape the map sees straight geometry, electronic pair
observations, axial forces, the response to small stretches and
the straight tension T. [The solver](response_force.py) uses the
sibling LP096 kernel and basis data pinned by [the input manifest](offset_inputs.sha256).
It uses restricted Hartree–Fock with tolerance 1e−10. Responses have
units Hartree/bohr². There are no laboratory labels.

The [atlas](offset_atlas.py) refits each reference map from the
archived observations and checks exact equality to the earlier
coordinates and scales. The spectral objective balances alignment
and spread of 16-dimensional reference coordinates. During independent
insertion, incident links change through 8 updates with fixed anchors.
Each vote uses effective size 10. The imposed displacements supply
external work. Adaptive links act on the readout. They exert no force
on atoms. The link dynamics establish neither physical free-capital
ascent nor spontaneous assembly.

**PROVEN (Lean 4), conditional algebra.** Write k for total bend
response, B = k−T for fixed-length resistance and p for the voted B.
Each starting measurement B₀ enters only after voting. The forecast
changes from T+p to T+B₀+p−p₀. [Offset.lean](lean/Offset.lean)
shows that the new error equals the error in predicting the change
of B. If the old error is e and the starting error is e₀, the
squared-error reduction is 2ee₀−e₀². A common correction shifts the
pair mean M by −e₀ and leaves the signed half-difference D unchanged.
For B₊ and B₋ at opposite d, M = (B₊+B₋)/2 and D = (B₊−B₋)/2.
The [paired identity](lean/Opposed.lean) gives MSE(k) = MSE(M) +
MSE(D) with the same T. [Scoring](offset_score.py) checks the
identities numerically. The proofs assume real inputs and say
nothing about how accurately the physical calculation models nature.

### Sensitivity and limits

**PRELIMINARY / EXPLORATORY.** Each row uses the same sealed shapes.
The energy check reuses the main forecasts and obtains a separate
outcome from cold fixed-length energy differences plus T, using the
same electronic model. The smaller basis has its own starting
measurement and separate maps. All 3 Opposed rows give HONEST NULL
for calibration, PASS for prediction and HONEST NULL for settling.
All 3 Together rows give HONEST NULL on every gate.

| References | Calculation | Corrected k | Corrected D | Hold k | Linear k | Corrected k signs |
|---|---|---:|---:|---:|---:|---:|
| Opposed | 6-31+G(d,p) | 0.012554 | 0.010373 | 0.014804 | 0.012773 | 15/16 |
| Opposed | Energy check | 0.012554 | 0.010373 | 0.014804 | 0.012773 | 15/16 |
| Opposed | 6-31G | 0.009051 | 0.008516 | 0.012383 | 0.010599 | 14/16 |
| Together | 6-31+G(d,p) | 0.017351 | 0.011102 | 0.014804 | 0.028436 | 15/16 |
| Together | Energy check | 0.017352 | 0.011102 | 0.014804 | 0.028437 | 15/16 |
| Together | 6-31G | 0.017578 | 0.012629 | 0.012383 | 0.025433 | 14/16 |

Together lost to holding B fixed on total k error. Its reference
slope was −0.262718 in the main basis. The independent energy
check agreed with force-derived k to within 1.81×10⁻⁶ at all 16
shapes. Halving the fixed-length step changed B by at most
7.27×10⁻⁷. All convergence, translation, torque and numerical
resolution checks on the electronic probes passed.

Changing basis flipped the calculated k sign at FCN +0.15 bohr
(+0.045506 to −0.001195). No measured D signs changed. Under 6-31G
the corrected Opposed map beat fixed links and direct similarity
on k by just 0.000080 and 0.000047, below the margin. Matched
strength still beat it on both errors. The stronger-squeeze trend
was correct for HCC⁻ alone under 6-31G. A smaller-basis sensitivity
check cannot establish laboratory accuracy.

**Reference fitting.** Of 16 fits, 11 stopped at the 6,400-step
limit, including all response maps. The others met the step
tolerance. The result describes a finite budget. Primary Opposed
query link totals grew by factors of 1.155–1.178 across starting
and stressed shapes. The strength control multiplied each initial
row by its own factor. This distinguishes changing total strength
from changing proportions. No vote caps or excluded rows.

| Basis and references | Base | Response | Static | Pair-preserving |
|---|---:|---:|---:|---:|
| Main Opposed | limit | limit | 2,626 | limit |
| Main Together | limit | limit | 5,900 | 3,884 |
| Smaller Opposed | limit | limit | 2,452 | limit |
| Smaller Together | limit | limit | limit | 3,912 |

### What to test next

**HYPOTHESIS.** A map of local response rates might preserve
the magnitude of a push or pull better than averaging neighboring
resistances separately at each shape. A next test could estimate a
signed rate from the opposed reference pairs alone, carry it to a
query using starting-shape neighbors, then multiply by the known
displacement. Include a single pooled rate, the tension rule and
fixed-link and direct votes. Multiplication already builds in growth,
so score the signed magnitude error on fresh shapes and require a
win against those simple controls. Recheck sign changes near zero.
No new experiment is launched here.

This result concerns local bend forecasts with a measured starting
value and straight-state inputs. It does not show transfer to unseen
chemical identities, reactions, a universal coupling manifold or
language. A future language comparison would need to show that
matching a molecule's name or starting properties alone cannot
explain retrieval of its response under a specified perturbation.

### Reproduction and custody

**PRELIMINARY / EXPLORATORY.** [Independent pre-run review](OFFSET_REVIEW_R1.md)
· [Independent post-run review](OFFSET_REVIEW_POST.md)
· [Driver](offset_run.py)
· [Design tests](test_offset.py)
· [Scoring tests](test_offset_score.py).
The dedicated suite passed all 125 tests in both Python modes. Lean
4.31.0-rc1 checked all 4 local identities with warnings treated as
errors. The axiom reports contain only standard axioms.
Reverse order of cases and fits under optimized Python reproduced
the scientific files byte for byte. Timings and memory are verified
by hash. The [blind phase](../../results/molecular_3d_reconstructed/offset01/blind_resources.json)
recorded 332 electronic solves and 16 fits in 273.16 seconds.
The [outcome phase](../../results/molecular_3d_reconstructed/offset01/outcome_resources.json)
recorded 288 solves in 151.76 seconds. Peak resident memory across
phases was 191,086,592 bytes. One local CPU worker, one BLAS thread,
no accelerators or network calls, no abstentions. No larger run.

From the leaf repository, use the [locked environment](../../results/molecular_3d_reconstructed/offset01/lock.json),
the local sibling LP096 checkout specified by the input manifest
and RDKit 2025.09.1 for legacy tests. The summary check reconstructs
votes' predictions and all scores from saved inputs, weights and
raw measurements. Full verification repeats the solver and map fits
without replacing the sealed files.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/offset01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/offset_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Offset.lean"
for opt in "" "-O"; do
  python -B $opt -m unittest "$d"/test_*.py
done
python -B -m "$pkg.offset_run" summarize
python -B -m "$pkg.offset_view"
python -B -O -m "$pkg.offset_run" verify
```

- Preregistration `ec0d0b4`, reviewed source `b3d320e`, blind predictions `838465d`, outcomes `66c18c3`.
- Input manifest SHA-256 `b5c5fa3d11252b1d6d1c940e2125cd83b4d9f50cf7a9ed37260cdeacc12d8d4d`.
- Pre-run bundle SHA-256 `4541ed17ff5b3b86d439ff7dec082a3ecf8741ad094511369f388a57d7fcd132`.
- [Blind manifest](../../results/molecular_3d_reconstructed/offset01/blind.sha256) SHA-256 `a80918fc76f4d29a643999c160d58efb7b62084513eafbcf7557daa8613629d9`.
- [Forecasts](../../results/molecular_3d_reconstructed/offset01/forecasts.json.gz) SHA-256 `ad41a389cb4a2513dd0d141a8026aee1962d7bb3aa2adfea8b51ca3865df382d`.
- [Complete manifest](../../results/molecular_3d_reconstructed/offset01/receipts.sha256) SHA-256 `755c2535db7e5c71ec486cc4325071a35a21c7df8d71d27c5d631e3274f15d89`.
- [Machine summary](../../results/molecular_3d_reconstructed/offset01/summary.json) SHA-256 `a0b5f607c9dda51f2e045227cd081ffa3bc7450196c355566dd72df1cc709be1`.
- [Comparison](../../results/molecular_3d_reconstructed/offset01/comparison.html) SHA-256 `a644dddeac88ca17a57d42d801ec13f016c130107a34937bb412b6b49c84bf78`.
