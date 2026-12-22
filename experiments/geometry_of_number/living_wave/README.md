# Can changing connections predict a hidden wave?

## Story emerging from the data

A ring of springs was pushed, then left to ring in silence. We asked a second ring to predict the motion of a point it had never seen. It could listen to other points during the push. After release it received no measurements. Would links that change as they stretch make a better prediction?

**The living ring forecast real motion, but we found no reliable advantage from changing the links.** It easily beat a guess of silence. An ordinary spring model that adjusted its pull immediately as it stretched had the lowest average error among the independently tuned predictors. Freezing the living links at release also gave slightly lower average error than leaving them active. The comparison rules did not establish a winner among those alternatives.

The strongest pushes revealed the main problem. The simulated source recovered its stiffness with the current stretch. The predictor remembered the earlier stretch. Its links often stayed soft, and its forecasts frequently fell behind the motion. Timing accounted for only part of the difference. A separate check with fresh pulses showed that giving the predictor a slower adjustment option helped substantially. Even then, spreading the same average strength across the whole ring worked at least as well on average as preserving a pattern of distinct strengths.

Our next question is whether the **location** of a past stretch matters after the visible motion fades. We would test a material that really does recover slowly, push different sides, then give the same small probe and ask which side responds differently. A model that knows only the overall stiffness must get the same chance to predict it.

## Technical Details & Receipts

**MEASURED (Audited) · R-J5a · HONEST NULL.** [Protocol](PROTOCOL.md) · [Interactive trial viewer](../../../results/geometry_of_number/living_wave/comparison.html) · [Scored decisions](../../../results/geometry_of_number/living_wave/summary.json) · [Independent audit](POST_RUN_REVIEW.md) · [Replay](REPLAY.md). This is a short-horizon simulated forecast of one hidden point on a family of eight-site strain-softening rings. No hardware, autonomous oscillation, arithmetic, language or general learning result follows.

### The primary comparison

The source uses memoryless nonlinear springs with heterogeneous strengths. The predictors see the same two-frequency drive, clock and noisy even-site measurements for 120 ticks. They predict site 7 across the next 60 ticks with no input or teacher correction. The driver writes all forecasts before computing the reference decay. Each of six families selected among 27 settings using only 48 independent development histories at site 1. There were 128 new test histories and no exclusions. Timing, gain updates, cost, equal query budgets and the unequal numerical costs are detailed in the [protocol](PROTOCOL.md) and [runtime record](../../../results/geometry_of_number/living_wave/runtime.json).

**MEASURED (Audited).** Lower is better. Loss is the mean over histories of the squared displacement error divided by target energy with a sensor-noise floor. Each history counts once. The amplitude columns are descriptive. The same settings serve both.

| Predictor | All 128 | Weaker 69 | Stronger 59 |
|---|---:|---:|---:|
| Instantaneous nonlinear elasticity | 0.10376 | 0.09648 | 0.11229 |
| Fixed sine ring throughout | 0.10720 | 0.10373 | 0.11126 |
| Simpler adaptive rational gain | 0.11140 | 0.09618 | 0.12920 |
| Linear damped Kalman observer | 0.12186 | 0.10138 | 0.14581 |
| Freeze at release | 0.13180 | 0.09653 | 0.17305 |
| **Continuous inertial CLR** | **0.13573** | **0.09583** | **0.18240** |
| Predict zero | 0.92857 | 0.88157 | 0.98355 |

The only decisive comparison was live vs zero, with 126 wins and 2 losses, Holm-adjusted p = 9.22 × 10⁻³⁴. Each of the other 18 comparisons was unresolved. The protocol requires a strict 2% margin per trial, retains ties in the denominator, adjusts across all 19 comparisons and requires a mean effect in the same direction. This deliberately conservative screen can miss small or heterogeneous effects. A failed advantage claim is not evidence of equivalence or universal harm.

- **Ongoing adaptation failed.** From identical release positions, velocities and strengths, continuing feedback gave 29 wins, 42 losses and 57 practical ties vs cutting it. The independently tuned stop-at-release policy selected the same settings as that matched cut. Their traces were identical. They are not independent replications.
- **Spatial specificity failed.** Supplying the spatially uniform, time-varying mean of the live strengths scored 0.13118. Reassigning links scored 0.13237 and resetting them to their mean at release scored 0.13476. Undoing the permutation before evolving recovered every live forecast bit for bit.
- **Written-memory benefit failed.** Holding the written strengths scored 0.13180. Erasing them while keeping the release motion fixed scored 0.12086. Holding only their mean scored 0.12943 and shuffling then holding scored 0.12709. None of the required comparisons cleared the rule.
- **Specificity to the Bessel gain failed.** The rational model selected the same rest stiffness, drag and recovery time as live. Its matched and separately tuned predictions coincide. A rational rule deliberately matched to the local derivative of the live drift scored 0.13504, with 108 practical ties against live. Those similarities are not an identity away from the matching point.

The median target RMS was 0.08867 against a sensor noise SD of 0.015. All trials were retained, including difficult ones. The live predictor's aggregate RMS amplitude was 0.957 of the true signal. Its success against zero cannot be explained by simply dying away.

### Why the intervention is informative

**PROVEN (Lean 4) under the stated smoothness and model premises.** The [work balance](../ring_response_note/WaveBalance.lean) accounts for external torque, damping and the cost of changing bonds. It concerns continuous segments. The runner charges each discrete observation correction separately. The [release lemma](Release.lean) shows why feedback can be hard to see in displacement. Equal states imply equal initial acceleration. For a unit-mass site, the difference in jerk is the sum of each incident strength derivative times the sine of its neighbour-minus-centre angle. This can be nonzero even without another input. The change of squared loss is a separate exact identity. Neither theorem establishes predictive skill or correctness of a solver.

**MEASURED (Audited).** Quiet drive work was zero. The balance residuals were at most 5.09 × 10⁻⁷ during the push and 1.93 × 10⁻⁷ afterward. All 128 live trajectories increased free capital minus kinetic energy in silence and all changed their prediction on cutting feedback. Halving the numerical time steps shifted no forecast point by more than 6.29 × 10⁻⁶ and changed none of the 19 decisions or 5 gates. [Refined archive](../../../results/geometry_of_number/living_wave/refinement.json) · [Work and trial rows](../../../results/geometry_of_number/living_wave/raw.json).

**PRELIMINARY / EXPLORATORY · Descriptive mechanisms.** The following checks explain the limits of the primary finding. They cannot rescue a failed gate.

- **Direction of the correction.** Write the frozen forecast as $f$, the true motion as $y$ and the live change as $d$. The improvement in squared error is $2(y-f)\cdot d-\|d\|^2$, divided by the same positive denominator as the primary loss. On stronger pulses the direction term was nonpositive on 37 of 59 trials. Two further changes overshot, and 20 helped by any amount. The mean improvement was −0.00935, of which −0.00892 came from the final third. These counts use zero as the boundary, unlike the primary 2% rule. [Calculation](decompose.py) · [Results](../../../results/geometry_of_number/living_wave/contributions.json).
- **Testing the timing explanation.** On stronger histories the mean live strength was 0.896 at release and 0.889 at the end, from an initial 1. The mean within-device correlation of written and true edge strengths was −0.015. The [post-run projection](timing.py) separates amplitude, a first-order delay direction orthogonalized against amplitude, and remaining waveform error. A positive delay coefficient occurred in 47 of 59 live traces with median 0.127 time units, versus 0.115 for cut and −0.013 for instant elasticity. The live-minus-cut loss difference of 0.00935 splits into 0.00012 amplitude, 0.00455 timing and 0.00467 remaining shape. This linear projection is order-dependent and is not a causal identification of delay. [Projection rows](../../../results/geometry_of_number/living_wave/timing.json).
- **State estimation.** A [development-only diagnostic](development_diagnostic.py) gave the methods private, exact release positions and velocities while preserving their inferred links. With this extra information, live fell from 0.13961 to 0.04872 error, cut to 0.04380 and instantaneous elasticity to 0.03272. Release uncertainty matters. Correcting it still left a gap. These privileged predictions are ineligible for the main comparison. [Diagnostic rows](../../../results/geometry_of_number/living_wave/development_diagnostic.json).
- **Matching recovery speed is not matching sensitivity.** At the chosen initial strength of 1 and recovery time of 12, the coefficient of a small drop in local agreement in the bond update was 0.404 for live and 0.250 for the ordinary rational rule. The tangent comparator matches the first value. A smaller response can reduce lingering softening. The critical angles discussed in the review apply to the limiting growth rate at near-zero strength with sustained fixed agreement. Crossing an angle transiently does not establish bond collapse.

### The wider search on new pulses

**PRELIMINARY / EXPLORATORY.** Every original family chose the largest available drag. All adaptive models chose the slowest available adjustment. On development traces alone, increasing the live recovery time from 12 to 24 at fixed drag reduced loss from 0.13961 to 0.12193. Extending it further to 48 increased loss again to 0.12915. The selected policy was at the boundary of a finite grid. It was not an optimum over all rates.

We fixed a [separate diagnostic](SENSITIVITY.md) after seeing that boundary. On **48 new selection histories and 128 new evaluation histories at site 5**, every family used the same original 27 settings and a wider superset of 75. Both columns below use the exact same fresh evaluation pulses. Neither column is the audited sample above. No additional significance tests or model searches were run on these outcomes.

| Mean error · PRELIMINARY / EXPLORATORY | Original range | Wider range |
|---|---:|---:|
| Continuous inertial CLR | 0.15344 | 0.11998 |
| Matched freeze at release | 0.14465 | 0.11891 |
| Mean strength over time | 0.14103 | 0.11537 |
| Freeze the uniform mean at release | 0.13883 | 0.11504 |
| Instantaneous nonlinear elasticity | 0.11565 | 0.11565 |
| Fixed sine ring throughout | 0.12409 | 0.12409 |
| Simpler adaptive rational gain | 0.12230 | 0.12230 |
| Linear damped Kalman observer | 0.14764 | 0.14764 |

The live setting changed from recovery time 12 and drag 0.20 to 24 and 0.15. It reduced mean error by **21.8%** on this fresh batch. Both parameters changed, so this check cannot attribute the full effect to speed alone. Live now had a lower mean than fixed, linear Kalman and the tuned rational rule. It remained behind instantaneous elasticity, the matched freeze and the scalar controls. The better setting helps explain the size of the original deficit. It supplies no evidence that continuing to write local links is necessary. [Settings](../../../results/geometry_of_number/living_wave/sensitivity/selection.json) · [All means](../../../results/geometry_of_number/living_wave/sensitivity/means.json) · [Receipts](../../../results/geometry_of_number/living_wave/sensitivity/receipts.sha256).

### What to test next

**HYPOTHESIS.** Stop tuning the single-pulse benchmark. [Neon's initial design](IDEATION.md), [independent audit](POST_RUN_REVIEW.md) and [fresh-pulse feedback](SENSITIVITY_REVIEW.md) point toward a paired probe of locality. The uniform explanation is sufficient to challenge the advantage claim here. The observed means do not prove that the adaptive mechanism can only act uniformly.

Use a second source with passive local relaxation alongside the original memoryless device. Hold the probe site, readout and device fixed. Randomize whether a prior conditioning pulse hit that site or its opposite. Use equal and opposite probe copies after several quiet gaps, plus a no-probe twin to measure residual motion. Freeze both predictions before simulating any future. Compare the response to the same probe across conditioning sites. The [next-test sketch](NEXT.md) specifies how to separate stored stiffness from ordinary residual waves. This test has not been run.

### Source locks and independent review

- [Original review](REVIEW_R1.md) of candidate `cf39afe` caught a real verdict-ordering issue. [Fix verification](REVIEW_R2.md) cleared it before development or confirmation. Finalization now compares both time steps before writing the report, lists any changes and withholds positive claims on any gate flip. [Tests](test_wave.py) include that branch.
- [Primary source lock](lock.sha256) at `b35392235686f180200f4899466b5e9439de2c49`, SHA-256 `2991e147d745bc51baededa92ccdd15fbd5b402d2c4bbcd82385ab5bb71c8277`. [Primary archive](../../../results/geometry_of_number/living_wave/receipts.sha256) at `173e3adb519862076b65e9187679939f9c2d10f2`, receipt-list SHA-256 `10fff10ef780e5263fbf6bb917dc5037ed7eb0d49159b6e4933024c8575cd9e3`. Optimized reverse replay matched all 8 deterministic files. Resource use is recorded separately.
- [Supplement source lock](sensitivity.sha256) at `03ae06f07487da281d220fc947114615942c9ce9`. [Separate exploratory archive](../../../results/geometry_of_number/living_wave/sensitivity/receipts.sha256) at `60382ca83d9447ed7360432fec849ae9d7e48eff`, receipt-list SHA-256 `2e87f89dc190990bf62573d524b28343a9a52e0289a2988aa6e4e46cdf148288`. All 6 deterministic data files reproduced in reverse order. Across practice and both batches the 376 device, pulse and observation digests were unique within each category.
