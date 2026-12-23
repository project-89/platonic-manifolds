# Can unexpected motion tell a spring when to change?

**The readings helped the ring recognize local softening. The living spring rule still fell short as a forecaster.** We pushed matching rings made of different simulated materials, let them coast, then asked how a small tap would move a hidden point. Some rings stayed soft near the push, others softened everywhere, and others sprang back immediately.

When we exchanged only the signal that told each spring whether to change, forecasts usually got worse. The benefit came mainly from avoiding false memories on the other materials. On rings that really did soften locally, the signal often arrived after some of the stretch had passed. A simpler spring rule given the same signal had lower average error. A direct estimator that knew the possible materials did better still.

The largest mistakes revealed another problem. On some rings, lingering motion nearly canceled the effect of the softened springs. The predictor expected too little cancellation, even when we gave it the true motion in a separate check. Correcting its force response reduced the largest misses but worsened the typical forecast.

The next question is how to distinguish ordinary bending from lasting change when the observer has to infer both from motion. We should test that distinction before trying another version of the spring update.

## Technical Details & Receipts

**MEASURED (Audited) · R-J5c · HONEST NULL for the joint claim.** [Locked protocol](PROTOCOL.md) · [Full decisions](../../../results/geometry_of_number/wave_innovation/summary.json) · [Interactive comparison](../../../results/geometry_of_number/wave_innovation/comparison.html) · [Neon audit](POST_RUN_REVIEW.md) · [Reproduction](REPLAY.md). This extends [the paired probe](../wave_locality/README.md) on fresh draws. Its estimators use analytical mechanics and causal filtering. The external elastic reference knows the form of the instantaneous spring law and opposite-edge symmetry. The direct filter bank also knows all three material law families. Neither sees a test label, actual constants or observations after release.

### What the experiment established

**MEASURED (Audited).** One independent unit is a simulated eight-site device including all three materials, both conditioning sides, three gaps, two probe signs and the absent probe. Each history provides 480 noisy position readings on the four visible sites during conditioning. The held-out site never receives a direct force. All forecasts were saved before the hidden response was generated at each resolution.

The spatial signal is the difference between near and far conditioning in the signed response to the tap. The material contrasts subtract the corresponding spatial signals on the two different controls. For each device, the error is the mean squared waveform error divided by the target mean square plus 0.001 squared. Lower is better. Mean losses are averages of these device scores, so a small true signal can still have substantial influence. [Per-device rows](../../../results/geometry_of_number/wave_innovation/base_scores.json).

| Predictor | Local spatial loss | Local vs uniform | Local vs instant | Local at longest wait |
|---|---:|---:|---:|---:|
| Guided living rule | 0.6163 | 0.4011 | 0.5624 | 0.7935 |
| Same settings, ungated | 0.8435 | 0.6728 | 0.6507 | 1.4479 |
| Tuned strain alone | 0.4406 | 0.8071 | 0.7823 | 0.4628 |
| Tuned force alone | 0.4855 | 0.9608 | 0.9570 | 0.3325 |
| Weighted ring-wide gate | 0.5157 | 0.4313 | 0.4888 | 0.4289 |
| Slope-matched rational rule | 0.5617 | 0.3760 | 0.5092 | 0.6170 |
| Tuned gated rational rule | 0.5428 | 0.4716 | 0.5043 | 0.3701 |
| Simple gated relaxation | 0.4005 | 0.3223 | 0.3735 | 0.4799 |
| Direct three-model estimator | 0.1690 | 0.1410 | 0.1553 | 0.2659 |
| Predict zero | 0.9553 | 0.9608 | 0.9570 | 0.4854 |

**MEASURED (Audited).** A check required a one-sided exact win test on all 128 devices, Holm correction at 0.05 over all 62 checks, and a matching mean improvement. Ties stayed in the denominator. The usual strict margin was 2%. The [protocol](PROTOCOL.md) states the larger margins for signal quality, false responses and improvement over no material difference. All groups except the reference had to pass. **Six of eleven required groups passed.** The separate reference group passed. In total 41 of 62 individual checks passed at both resolutions. A missed check never establishes equivalence or a reverse significance claim.

| Group | Passed | Interpretation |
|---|---:|---|
| Device | 3/3 | Both controls had smaller spatial signals. Resetting motion retained the local signal and eliminated it on the controls. |
| Tracking | 2/2 | Guided beat silence on raw displacement and on signed tap response in every device. |
| Gate exchange | 2/2 | Keeping the correct gate beat exchanging only the gate on 125/128 uniform pairs and 124/128 instant pairs. |
| Full sensor exchange | 2/2 | Keeping the correct readings beat exchanging the whole history on 127/128 and 125/128 pairs. |
| Material discrimination | 8/8 | Both difference losses beat no difference, matched and tuned ungated strain, and disabled conditioning writes. |
| False responses | 4/4 | Control RMS errors were below half the local signal by the required tests, including the late checks. |
| Local accuracy | 2/6 | Beat silence and disabled writing. Missed against matched and tuned strain and both force-only arms. |
| Location | 7/9 | Beat frozen, averaged and reassigned strengths and arithmetic-mean gating. Missed two mean margins against weighted scalar gating. |
| Longest wait | 0/2 | Missed against both zero and tuned strain. |
| Special CLR advantage | 5/15 | Missed all three checks against simple gated relaxation and all three against the slope-matched rule. |
| Direct estimator | 0/3 | Guided won by the margin on only 27, 26 and 24 devices for the three main outcomes. |
| Reference only | 6/6 | Direct estimator beat silence and the equal-weight mixture on each main outcome. |

### What the signal contributed

**MEASURED (Audited) · correctly paired readings matter.** The gate compares past pre-correction sensor errors with the predicted change in observed motion from weakening one spring. Only the next interval can use a reading. The gate-only exchange keeps each material's own measurements for motion tracking. The correctly assigned versus exchanged mean errors were 0.3116 versus 0.8200 for the uniform control and 0.3664 versus 0.8419 for the instant control. Holm-adjusted probabilities were $5.75\times10^{-32}$ and $1.72\times10^{-30}$. These are paired assignment scores. A global material cue could also help this test, so a strong claim about per-edge selection still needs the weighted scalar control.

**MEASURED (Audited) · false responses and magnitude.** On the uniform and instant controls, mean RMS errors divided by mean local RMS were 0.195 and 0.155. At the longest gap, with the registered floor, the ratios were 0.203 and 0.181. The guided rule beat tuned strain alone on the two material differences in 117/128 and 116/128 devices. On the local signal alone the corresponding count was 62, with 61 losses and 5 ties. Against the matched ungated rule it was 45 wins, 81 losses and 2 ties despite a lower mean loss.

**PRELIMINARY / EXPLORATORY · where the improvement came from.** Hold scale, recovery and motion observer fixed. Split the change in difference loss between the two changed forecasts, averaging over which changes first. Positive terms reduce error. [Derivation](ATTRIBUTION.md) · [full decomposition](../../../results/geometry_of_number/wave_innovation/profiles.json).

| Mean change from matched ungated strain | Local contribution | Control contribution | Net gain |
|---|---:|---:|---:|
| Local vs uniform | −0.3433 | +0.6150 | +0.2717 |
| Local vs instant | −0.2684 | +0.3567 | +0.0884 |

Both gains came from avoiding false local softening on the other material. The change to the local forecast worked against those gains on average. This decomposition concerns the **difference** score. The local-only error uses a different target and denominator.

**PRELIMINARY / EXPLORATORY · timing.** The signal allowed a mean of 61.1% of the stretch-weighted writing opportunity on the driven edge locally, 7.2% on uniform and 5.6% on instant. Around 31% of the local opportunity had already passed by the midpoint. The mean local gate ended at 0.991, while the control gates ended below 0.001. The median projection of the local forecast onto the true waveform fell from 0.983 without the gate at the same settings to 0.593 with it. This pattern is consistent with delayed writing. Selection of a particular clock by itself cannot establish why the clock won. [Timing traces](../../../results/geometry_of_number/wave_innovation/base_timing.json).

### Why the mean changes the answer

**MEASURED (Audited).** Against the gate that broadcasts one strength-weighted signal to all springs, guided won on 107/128 devices on the local outcome. The adjusted win test passed, yet the mean was 0.6163 compared with 0.5157. The late comparison against silence had 84 wins but mean loss 0.7935 compared with 0.4854. Both comparisons failed the required mean screen. Against simple gated relaxation the local count was 63 wins, 63 losses and 2 ties. The lower mean of the simpler rule does not imply it wins on most devices.

**PRELIMINARY / EXPLORATORY.** Median local losses were 0.2184 for guided, 0.3648 for weighted scalar gating, 0.3020 for simple gated relaxation and 0.0650 for the direct estimator. The worst 10 guided local errors contributed 64.7% of its normalized error and 29.8% of its unnormalized squared error. No device was dropped. The [probe restarts](DIAGNOSTICS.md) test why this happened. The [practice-only observer comparison](DIAGNOSTICS.md#what-if-the-observer-does-not-know-the-material-law) tests reliance on the material prior. Neither alters the verdict.

### Calibration and resources

**MEASURED (Audited).** Each family got 12 settings on the same 48 development devices, disjoint from the 24 practice and 128 held-out devices. Selection gave each gap equal weight in the false-response screen, then minimized local error plus the worse material difference. No candidate met the screen for strain or force alone. In both cases the prespecified fallback retained the best unconstrained rival. Guided hit the upper end of the angle grid. The matched and tuned rational arms coincided at the selected settings and give no independent replication. [All candidates](../../../results/geometry_of_number/wave_innovation/development.json).

| Family | Selected scale or cost | Recovery | Feasible |
|---|---:|---:|---:|
| Guided CLR | 0.55 | 6 | 11/12 |
| Ungated CLR | 0.45 | 6 | 0/12 |
| Gated rational | 0.55 | 6 | 11/12 |
| Force alone | 0.55 | 4 | 0/12 |
| Simple gated relaxation | 0.75 | 6 | 12/12 |
| Ungated relaxation | 1.50 | 4 | 3/12 |
| Direct estimator | 0.435 | 4.5 | 12/12 |

**MEASURED (Audited).** Confirmation took 283.47 seconds with peak process RSS 718,733,312 bytes on Apple arm64. At the base resolution the shared reference and gate took 4.68 seconds, the additional two bank components 9.97 seconds and the guided rule with its matched interventions 35.99 seconds. These overlapping components and unequal numbers of diagnostic forks preclude a standalone runtime ranking. [Runtime record](../../../results/geometry_of_number/wave_innovation/runtime.json).

### Scope, verification and receipts

**PROVEN (Lean 4).** [Driven energy balance](GuidedBalance.lean) · [kernel log](lean.log) · [finite error identities](Attribution.lean) · [fixed-state curvature](ProbeCurvature.lean). All use standard axioms. Continuous identities and finite algebra carry no guarantee of numerical correctness or forecast accuracy. Observation jumps and the signed external contribution from guiding the bonds are separately accounted. Static springs serve as controls.

**MEASURED (Audited).** Both resolutions passed conservation and work checks. Maximum nominal source and guided residuals were $2.86\times10^{-9}$ and $8.74\times10^{-9}$ or smaller. Quiet applied work and the paired absorbed-work difference were zero. Restoring reassigned springs restored every prediction bit for bit. Halving mechanical steps moved a forecast by at most $7.26\times10^{-7}$ and changed no decisions. It kept the discrete observation and covariance clocks fixed. [Independent scoring script](check_pairs.py) · [reversed replay log](../../../results/geometry_of_number/wave_innovation/replay.log).

- [Neon design feedback](IDEATION.md) · [pre-run GO](REVIEW_R1.md) · [verbatim independent outcome review](POST_RUN_REVIEW.md). The pre-run note about missing reproduction instructions was closed before the source pin. The full author replay completed after the independent review began.
- Source pin `0d6f7d1831018665ab02d0f568d56b5089dbbd54` and archive `8088220571ddcfda9fd19df44a4227f064a384d0`. Only the 93 archive files changed in that commit.
- [23-file lock](lock.sha256) SHA-256 `0e059053841cd9155520a67a8a0d5db3baaf93d4314a77d99e4059ce1e38b55f`. [92 receipt digests](../../../results/geometry_of_number/wave_innovation/receipts.sha256) SHA-256 `d7c9a115f263c3b27ee94ecc861bef802cc1ac269ab25ba2072c390c8298d732`.
- [Summary](../../../results/geometry_of_number/wave_innovation/summary.json) SHA-256 `52d6e80a49cdb814a1ab83818e8d5bd7f750e65735bd1aaaddc55b54d7fbbb25`. Optimized reverse replay matched all 91 deterministic files. The runtime record is checked separately.
- **HYPOTHESIS** · [Next falsifier](NEXT.md). All positive findings here concern the fixed synthetic family, geometry and noise regime.
