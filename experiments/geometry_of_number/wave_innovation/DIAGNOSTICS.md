# What made the forecasts miss?

When a second tap arrives, some motion from the first push may still be traveling around the ring. On the hardest examples, that motion almost erased the response we would have seen from the soft springs alone. The predictor got much of the direction right but expected too little cancellation.

Giving it the true movement just before the tap helped only a little. Changing how the springs reacted to that movement reduced the largest mistakes. It also worsened many ordinary forecasts, where two errors had partly canceled each other. A more accurate force law by itself did not solve the problem.

We also tried an observer that knew less about the simulated material. Its timing still contained useful information, but it began to mistake ordinary bending for lasting softening. The next check should separate what the observer knows about bending from what it knows about differences between individual springs.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · all results on this page.** These checks were designed after the primary result. The motion interventions reuse the 128 held-out devices for diagnosis. The observer change uses only the 24 practice devices. Neither is a new independent confirmation. [Neon review](DIAGNOSTIC_REVIEW.md) · [Original study](README.md).

### Motion at the second tap

**PRELIMINARY / EXPLORATORY.** Use the saved local states at each probe boundary. The true memory-only reference is the same target with motion reset, including the subsequent effects of the tap. The motion contribution is intact minus reset, including nonlinear interaction. The reported fraction is the projection of the predictor's motion contribution onto the target's, divided by the squared norm of the target's contribution. A value of one recovers the component along the true signal. It can still carry perpendicular error. [Design](CANCELLATION.md) · [all device rows](../../../results/geometry_of_number/wave_innovation/cancellation/base_scores.json).

| Probe force and motion input | Mean loss | Median loss | Median projected fraction | Worst 10 mean | Other 118 mean |
|---|---:|---:|---:|---:|---:|
| Native sine, estimated motion | 0.6163 | 0.2184 | 0.220 | 5.101 | 0.236 |
| Native sine, exact motion | 0.5704 | 0.2165 | 0.234 | 4.508 | 0.237 |
| Nominal material force, estimated motion | 0.4677 | 0.3098 | 0.795 | 2.158 | 0.324 |
| Nominal material force, exact motion | 0.3815 | 0.3048 | 0.930 | 0.725 | 0.352 |
| True device with estimated motion | 0.1779 | 0.0315 | 0.906 | 1.264 | 0.086 |

The 10 largest native guided losses define the same outcome-selected subgroup for every row. Their median reset signal RMS was 0.00901. The motion contribution had median RMS 0.00895 and a median cosine of −0.971 with the reset response. The resulting intact signal had median RMS 0.00271. The normalized score gives these near-cancellations leverage. The original ten contributed 64.7% of the total normalized loss and 29.8% of the total unnormalized squared error.

The exact-motion and true-device forks require hidden information. The nominal-force intervention uses the reference family's shape with fixed coefficient 0.9 during the probe only and retains the original evolving bond law. Its signed correction is counted as external work. Every restart preserved the recipient's strength and recorded its boundary jump. The intervention changes the entire trajectory during the tap. It does not establish that the initial tangent alone caused an error.

**PROVEN (Lean 4) · local identity only.** The fixed-state curvature magnitude of the normalized tangent stiffness at zero stretch is $3\alpha$ for the material and $a^2$ for the sine law. At scale 0.55 and nominal coefficient 0.9 their ratio is about 8.93. The [Lean check](ProbeCurvature.lean) gives a ratio strictly between 6 and 11 throughout the simulation range. [Kernel log](curvature_lean.log). These identities do not bound finite trajectories.

**PRELIMINARY / EXPLORATORY · why fixing the force was insufficient.** With estimated motion, the force change lowered loss on only 60/128 devices. With exact motion, it lowered loss on 54/128 against the matched exact-motion baseline. Unnormalized mean squared error with estimated motion changed from 0.00001911 to 0.00001926. The median native reset response had 0.572 times the true reset amplitude, measured as the median of within-device RMS ratios. On the 118 devices outside the selected tail, the normalized memory-error term was 0.385, the motion-error term 0.247 and their cross term −0.395. Two sizeable errors partly canceled. Changing the force raised that group's mean loss even as it greatly improved the motion projection. The balance of the two errors matters.

### Recovery time

**PRELIMINARY / EXPLORATORY.** The guided rule chose recovery time 6. Split by the true device's hidden recovery time after the test. The ratio is the median of predicted over true RMS at the longest gap. Counts use the original strict margin against predicting zero. These subgroups do not replace the pooled late decision. [Recomputed distribution summaries](../../../results/geometry_of_number/wave_innovation/report_stats.json).

| True time | Devices | Ratio | Guided mean loss | Zero mean loss | Wins |
|---|---:|---:|---:|---:|---:|
| 3 to below 4 | 29 | 3.13 | 2.083 | 0.209 | 4 |
| 4 to below 5 | 38 | 1.30 | 0.714 | 0.438 | 23 |
| 5 to below 6 | 32 | 0.62 | 0.253 | 0.519 | 28 |
| 6 to below 7 | 29 | 0.49 | 0.204 | 0.787 | 29 |

The strongest overprediction was on fast recovery. This is an association within one benchmark. The fixed clock, observer lag and force response can interact.

### What if the observer does not know the material law?

**PRELIMINARY / EXPLORATORY · practice only.** [Design](SINE_CONTROL.md) · [raw score rows](../../../results/geometry_of_number/wave_innovation/sine_control/base_scores.json). The active ring still uses the same guided update. Only its signal generator changes. The control uses the predictor's own fixed sine reference in place of the paired elastic EKF. It also changes the parameter estimation, process noise, covariance, gain and assumed shadow relaxation. The result cannot isolate any one prior.

| Practice diagnostic | Elastic reference | Sine control |
|---|---:|---:|
| Correct gate beats uniform exchange | 23/24 | 22/24 |
| Correct gate beats instant exchange | 23/24 | 22/24 |
| Final driven gate, local / uniform / instant | 0.987 / 0.0004 / 0.00002 | 0.999 / 0.954 / 0.885 |
| Uniform-control error ratio | 0.213 | 0.585 |
| Instant-control error ratio | 0.164 | 0.476 |
| Local vs uniform difference loss, mean / median | 0.831 / 0.213 | 0.596 / 0.625 |
| Local vs instant difference loss, mean / median | 1.002 / 0.277 | 0.607 / 0.553 |

Correct timing can matter even when the gate eventually opens on almost every material. The sine control had larger RMS errors on both controls in all 24 paired devices. These ratios compare the mean RMS error to the mean true local RMS. They differ from the pooled development screen. Looking at the differences alone, the sine control had lower errors on only 1/24 uniform contrasts and 6/24 instant contrasts. Its lower means reflect a very large error on practice seed 531002 with the original reference, including instant-contrast loss 17.899 versus 3.703. Retaining that device and reporting both summaries prevents the group mean from being mistaken for broad improvement. This is a reason to isolate observer assumptions on independent devices.

### Verification and boundaries

- **PRELIMINARY / EXPLORATORY.** [Motion check](carry.py) at `275596b8` with [archive](../../../results/geometry_of_number/wave_innovation/cancellation/receipts.sha256) `164c6f6a`. Native and true reference reconstructions were bit-exact. Maximum ledger residual was below $4.87\times10^{-9}$ nominal and $3.96\times10^{-10}$ refined. Maximum absolute shift in a mean loss across the two resolutions was below 0.00000111. Optimized replay matched all eight files.
- The [first diagnostic launch](../../../results/geometry_of_number/wave_innovation/cancellation_attempt_1/ATTEMPT.md) stopped before simulation. The file digest list had the right entries in a different order. Only sorting and the retained record of that stop changed before the successful launch.
- **PRELIMINARY / EXPLORATORY.** [Practice check](sine_control.py) at `d04677c0` with [archive](../../../results/geometry_of_number/wave_innovation/sine_control/receipts.sha256) `854f46c8`. Both time steps used the same practice histories and selected settings. Optimized replay matched all ten files. The [independent review](DIAGNOSTIC_REVIEW.md) covers both checks.
- The audit's 8-device subgroup is based on loss above 1.5. The restart analysis uses the largest 10 errors as recorded in its separate plan. Both are post hoc. The original gate decisions and all full-device scores remain the basis for the [main report](README.md).
