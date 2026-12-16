## Story Emerging from the Data

We asked whether a stronger push away from crowded regions of the map
makes a substitution pick misleading neighbors as soon as it arrives.
**Yes. Most of the extra force error appeared during placement, before
the incoming molecule changed its connections.** The reference points
stayed exactly where they were.

In the symmetric substitution, the stronger push gave much more weight
to hydrogen exchange. In the asymmetric substitution, it gave more
weight to the amide example. Those examples could predict a large
increase in force when the archived force actually fell. The placement
rule was doing what we asked of it. Avoiding a crowded part of the map
didn't guarantee a better chemical comparison.

Letting the connections adapt helped both rules on the main map. The
gentler rule still lost to predicting no change. Shuffling how much the
connections had changed did surprisingly well, largely because it
reduced oversized forecasts. The next question is whether the specific
connections carry information beyond the size of the forecast. We'd
test that against repeated shuffles and matched forecast sizes before
using these neighborhoods to compare molecules with language.

## Technical Details & Receipts

**M3D-08 · PRELIMINARY / EXPLORATORY · PASS for locating the force gap ·
16 December 2026.** No positive claim of predictive transfer.
[Preregistration](INSERTION_PROTOCOL.md) · [Prior comparison](DIMENSION_RESULTS.md) ·
[Interactive traces](../../results/molecular_3d_reconstructed/insertion01/trace.html) ·
[Full summary](../../results/molecular_3d_reconstructed/insertion01/summary.json) ·
[Pre-run review](INSERTION_REVIEW_R1.md) · [Independent recalculation](INSERTION_REVIEW_POST.md)

### Where the extra error appeared

**PRELIMINARY / EXPLORATORY.** On the fixed p=1 reference map, G is
the change in normalized squared error from raising placement q from ½
to 1. Positive values favor gentler placement. Stage 0 is the full
placement on initial links. Stages 1–8 reinsert the approach after
each link update. R3 and R6 were held out together throughout.

| Outer stage | Force q=½ | Force q=1 | Gap G | R3 gap | R6 gap |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.39564 | 9.91482 | 4.51917 | 5.47881 | 3.55954 |
| 1 | 4.98230 | 9.69069 | 4.70840 | 6.19776 | 3.21903 |
| 2 | 4.58625 | 9.26460 | 4.67836 | 6.53191 | 2.82480 |
| 3 | 4.08587 | 8.98033 | 4.89445 | 7.22579 | 2.56311 |
| 4 | 3.62104 | 8.60517 | 4.98413 | 7.59728 | 2.37098 |
| 5 | 3.28120 | 8.19195 | 4.91074 | 7.59476 | 2.22673 |
| 6 | 2.88942 | 7.73993 | 4.85051 | 7.57961 | 2.12141 |
| 7 | 2.45835 | 7.31321 | 4.85485 | 7.66689 | 2.04282 |
| 8 | 2.22805 | 6.94958 | 4.72153 | 7.46329 | 1.97977 |

**Decision.** G(0)/G(8) = **95.71%**. G(0) exceeded half of G(8)
by 2.15841. Both path gaps were positive at both stages. There were
zero capped votes. The initial common weighted-average placement scored
2.0058 for both rules. With those same links, the gap first exceeded
half the final gap and stayed above it at inner budget 11 of 40. The
solver can stop early. This index describes a numerical iteration budget,
with no calibration to molecular time.

Adaptive links changed the gap by +0.20236 overall, +1.98449 on R3 and
−1.57977 on R6. For the final gap, 3.93210 came from errors in the
mean forecast across opposite approaches, 0.78944 from errors in their
directional difference. At initial placement the directional component
actually favored stronger placement by 0.37957. The early failure was
mostly a wrong forecast shared by opposite approaches.

### Which neighbors changed?

**PRELIMINARY / EXPLORATORY.** Each row averages all 38 directed arrivals
on that path at stage 8. Percentages give the vote share. The contribution
column partitions G relative to the zero-change origin. Positive terms
increase error, negative terms offset it. Magnitude depends on the
reference labels and the query residual as well as on vote share.

| Query | Reference path | Gentler | Stronger | Force gap contribution |
|---|---|---:|---:|---:|
| R3 symmetric | R1 hydrogen exchange | 7.58% | 33.56% | +5.01005 |
| R3 | R2 proton transfer | 0.06% | 5.05% | −0.00807 |
| R3 | R4 cycloaddition | 91.95% | 38.53% | +0.71718 |
| R3 | R5 amide segment | 0.41% | 22.86% | +1.74414 |
| R6 asymmetric | R1 hydrogen exchange | 5.70% | 7.73% | −0.15747 |
| R6 | R2 proton transfer | 0.60% | 2.98% | +0.06268 |
| R6 | R4 cycloaddition | 83.69% | 59.50% | −0.23814 |
| R6 | R5 amide segment | 10.02% | 29.79% | +2.31271 |

The leading reference changed in 32/38 R3 and 25/38 R6 approaches.
Average total variation was 0.605 and 0.346 respectively. At stage 0
the strongest positive contribution already came from R5 on both paths
(+2.444 and +3.171), followed by R1 (+2.216 and +0.752). The dominant
source of the extra R3 error shifted during the updates.

For R3, the mean vote-weighted standardized discrepancy rose from 2.020
to 3.837 for current geometry and from 0.512 to 0.683 for electronic
descriptors. For R6 the geometric discrepancy **fell** from 1.709 to
1.636 while the electronic discrepancy rose from 0.390 to 0.396.
Geometric proximity alone did not explain the result. The two descriptor
blocks independently choose their best channel matching. Neither block
measures complete molecular similarity.

**Extreme cases selected by the preregistered largest loss increase.**
Values below are signed changes in force magnitude per mass-weighted
distance in Hartree/(bohr² √u). Image indices start at 0 on the first
archived endpoint. Signs on indices denote increasing or decreasing
archive traversal.

- **R3 image 5, decreasing.** Target −0.02876. At stage 0 both rules
  ranked R1 image 12 (+) highest. At stage 4 the gentler rule shifted
  to R4 image 1 (−), and its forecast turned negative at stage 7. It
  ended at −0.00290. The stronger rule kept R1 image 12 (+) highest
  throughout and ended at +0.05461.
- **R6 image 11, decreasing.** Target −0.03429. The gentler rule moved
  from R1 image 11 (−) to R4 image 8 (−) on the first update. Its
  forecast fell to +0.02519. The stronger rule kept R5 image 10 (+)
  highest and ended at +0.08809. Both missed the sign.

### The placement rule and the links it left behind

**PRELIMINARY / EXPLORATORY.** Swap only the rule used for the last
placement, with no further link update. All entries are family force
losses on the same primary reference map.

| Source of final links | Read with q=½ | Read with q=1 |
|---|---:|---:|
| Adapted under q=½ | 2.22805 | 5.73292 |
| Adapted under q=1 | 3.58543 | 6.94958 |

Averaging the two row differences gives **3.43451** for the final
placement rule. Averaging the column differences gives **1.28702** for
link history. Their sum is the final gap, with interaction −0.14071
between the factors. This answers a different question from the 95.71%
timing result. The links can affect the final placement substantially
even when the gap barely changes from start to finish.

**PRELIMINARY / EXPLORATORY.** Other controls and secondary outcomes
on the primary map follow. Scaling preserves relative initial links.
Shuffling permutes the final-to-initial gains across references and
restores each row's mean link strength. Inverse permutation recovered
the gain array exactly. Separately, rereading untouched final links
reproduced the archived predictions exactly.

| Diagnostic | Force q=½ | Force q=1 | Energy q=½ | Energy q=1 |
|---|---:|---:|---:|---:|
| Initial links | 5.39564 | 9.91482 | 3.75486 | 5.24264 |
| Final links | 2.22805 | 6.94958 | 4.96969 | 4.17065 |
| Initial links scaled to final mean | 4.69875 | 9.88850 | 3.65302 | 5.22910 |
| Shuffled gains at final mean | 1.59345 | 1.21175 | 1.64079 | 0.97274 |

Zero change scored **1.23222 force, 1.03088 energy**. The direct
live-input vote scored 4.86157 and 1.71517 respectively. Energy's
gap reversed from +1.48778 to −0.79904. The final energy change
favored stronger placement on R3 and gentler placement on R6.

The stronger shuffled control narrowly beat zero on both family means.
On force it beat zero on R3 by 0.48901 but lost on R6 by 0.44807. On
the fixed sensitivity map (p=½), the same permutation with q=1 scored
6.03394 force and 2.97985 energy. There the native force gap grew from
3.91571 to 4.92475, with persistent half-gap crossing at budget 34.
This was a single prespecified shuffle. Its ranking gives no estimate
of performance over permutations.

**Post hoc · PRELIMINARY / EXPLORATORY.** To understand the surprise,
[decompose the saved forecasts](insertion_audit.py) without rerunning
placement. In the same normalized units, loss equals zero-change loss
plus mean prediction squared minus twice the mean prediction × target.
On the primary map at q=1 the shuffle reduced the squared-size term from
5.16840 to 0.61913 and raised the signed agreement term from −0.54897
to +0.63960. Reduced size accounts for **79.29%** of the improvement
over the unshuffled strong rule. The rest came from better agreement.
This partition is an **ALGEBRAIC IDENTITY**, with the
[additional receipt](../../results/molecular_3d_reconstructed/insertion01/forecast_terms.json)
kept separate from the preregistered results.

### Scope, implementation and reproducibility

**PRELIMINARY / EXPLORATORY.** These are exposed LP096 paths from
[the existing transition study](TRANSITION_PROTOCOL.md). Each path's
MSE is divided by the mean squared half-difference between opposite
directional targets, then the two losses are averaged equally. The
physical target comes from the same electronic solver that supplied
the path. The live molecular coupling history was held fixed. Only the
incident links to the incoming point adapted. The primary reference
fit had reached 6400 steps without convergence. The sensitivity fit
stopped at 5791 steps with convergence. No anchor was refitted.

The [trace](insertion_trace.py) saved 41 inner budgets at each of 9
outer stages for 76 approaches, 2 rules and 2 maps. Each local cost
descended within tolerance. The adaptive reader uses an effective
vote count of 10 and recomputes temperature without labels. The
[summary](insertion_summary.py) rebuilds its votes from the saved points.
All final points, link motion, weights, forecasts and standard fixed-link
and direct forecasts matched M3D-07 exactly. The [driver](insertion_run.py)
recorded 29.15 s wall time after imports, 482,082,816 peak RSS bytes,
1 local CPU worker, 1 BLAS thread, no accelerator and no abstentions.

**PROVEN (Lean 4).** Existing [pair](lean/NativeAtlas.lean),
[vote](lean/Readout.lean) and [loss](lean/Settling.lean) results checked
again with Lean 4.31.0-rc1, with axioms contained in propext,
Classical.choice and Quot.sound. They constrain the arithmetic of
supplied forecasts. They do not prove the behavior of this solver.
The local [tests](test_insertion.py) and predecessor suites passed
64/64 in both normal and optimized Python. Reversed-rule replay matched
the environment lock, both compressed raw files and summary byte for
byte. Resource measurements were hash checked separately.

From the leaf root, use the [locked environment](../../results/molecular_3d_reconstructed/insertion01/lock.json).
The legacy bridge tests also need RDKit 2025.9.1. The verification
commands only read the original measurements.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/insertion01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/insertion_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in NativeAtlas Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$pkg.test_insertion" "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
done
python -B -m "$pkg.insertion_run" summarize
python -B -O -m "$pkg.insertion_run" verify
python -B -m "$pkg.insertion_audit" | cmp - "$r/forecast_terms.json"
python -B -m "$pkg.insertion_view"
```

- Plan `07bf711893ac00fefd1809aa15ad7af55706d9c9`, code `46362c4a8af1f9b229e527bbeeb86c1edea771c5`, receipts `06998867684d42c863b40c9c536b83298f22a1af`, independent audit and supplements `8dcc23eaa6464c5a1208a8d36bc2b14710e4b5aa`.
- [Input manifest](insertion_inputs.sha256) SHA-256 `5de5a00bfd5082f40cc5071248e9f2507bd44083e107b877552689b3fe003292`.
- Pre-run lock SHA-256 `eaa3a4aed28f79c7e8fcfc11e3fc9e870dc480a1f6ecff7edad63088353153c8`.
- [Receipt manifest](../../results/molecular_3d_reconstructed/insertion01/receipts.sha256) SHA-256 `b80f4d4c2cd6f3d73cbec0a17a23091a80eb54ea47c277a4fcfa5e947784fd9c`.
- Summary SHA-256 `479a731e359f64765b6bb0251da144d60e4b87cb07b0b08055309951e7808aff`.
- Supplemental forecast terms SHA-256 `2f809426b207ea08e9c10b4085f918fc773dc2239c29584ffde8659c9e9d48ac`.
- Interactive trace SHA-256 `6e621f40dc2c6216d9292fc4550878671cdaa359cd905d4ca59c50576c8fa680`.
