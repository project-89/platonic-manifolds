# Is the problem the remaining motion or the springs' response to it?

Some of the biggest misses occurred when the last ripples from the first push opposed the effect of the softened spring. We can stop the motion just before the second tap in both the real simulation and the forecast. This separates the effect of the stored change from the effect of motion still in progress.

We will also give the predictor the true movement at that instant and give the simulated material the predicted movement. If poor motion tracking is the main problem, supplying the true movement should help. If the forecast still barely reacts to the movement, we should examine how its force changes with stretch.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · after inspecting R-J5c.** This plan and code are downstream of archive `80882205`. The initial inspection found that the 10 devices with the largest normalized guided local loss account for about 65% of that loss and have a median cosine near −0.97 between reset and carry contributions. This outcome-selected group describes the tail only. It supplies no new significance test or predictive claim. Report every device, the full distribution and unnormalized squared errors. Keep every original result unchanged.

Use the same stored states just before each tap at both numerical resolutions. Only the local target is involved. No parameter search, new conditioning or choice among new predictors. All probes include both pulse sides, both signs and the absent tap. Retain entire traces. With $a=0.55$ convert true positions and velocities into internal angles by multiplication by $a$, and convert predicted states back by division. Never change the recipient's strength or softening variable at the boundary. Record the change in the recipient's energy or capital at each replacement.

1. Reconstruct the true intact and motion-reset traces from the recorded material states. In a third true fork replace only motion at the tap with the guided estimate. Check reconstruction against the sealed targets.
2. Reconstruct the guided forecast with native sine forces, then repeat with motion set to zero and with exact target motion. Check native reconstruction against the sealed predictions.
3. Repeat those three guided forks with a single diagnostic force replacement **during the tap window only**. In raw displacement units use the same instantaneous elastic shape as the nominal reference, $d/\sqrt{1+0.9d^2}$, in place of $\sin(a d)/a$. Keep evolving the CLR couplings with $\cos(a d)$ exactly as before. At every RK stage treat the difference from the old force as signed external torque and integrate its power separately. No unforced ascent claim applies. This intervention gets source-family knowledge. It can fail by reacting too much to the estimated motion. It cannot validate the law as a predictor.
4. Check the signed ledger and finite positive adaptive strengths, including exact restarts at both resolutions. Keep the original error floors. Do not revise any gate. The diagnostic tests the entire probe-window force substitution, which affects all subsequent motion and writing. It cannot attribute any effect solely to the initial tangent.

Use the [same odd spatial waveform](PROTOCOL.md) throughout. Let $T=T_0+C$ and $P=P_0+V$ denote intact true and predicted waveforms, with subscript zero for the motion reset. The increments include the subsequent nonlinear interaction of the initial motion with the entire tap. With $D=\|T\|^2+10^{-6}$, decompose the intact normalized squared error into $\|P_0-T_0\|^2/D$, $\|V-C\|^2/D$ and $2\langle P_0-T_0,V-C\rangle/D$. Report their sum, the actual error against the reset target using its own floor, the projected fraction of $C$ recovered, and amplitude and shape of $V$. Report descriptive losses across all devices and the original high-error tail. The exact-state forks are inaccessible to a forecaster.

**HYPOTHESIS · interpretation limits.** A closer result from exact motion in the native predictor would implicate state estimation. A small native response even with exact motion would implicate the propagation model. Improvement from the diagnostic force with exact motion but deterioration with estimated motion would indicate an interaction. A wholesale loss by the adapted force is also informative. No result from this exercise can rescue a missed primary gate or rank a newly selected method.

### Local force comparison

**ALGEBRAIC IDENTITY.** At fixed internal state divide each tangent stiffness by its own zero-stretch value. The two normalized tangent functions in the previous [derivative calculation](../wave_locality/ResponseConstraint.lean) are $\cos(a d)$ for the live predictor and $(1+\alpha d^2)^{-3/2}$ for the material. Their second derivatives at zero are $-a^2$ and $-3\alpha$. Thus the initial change of tangent stiffness with squared stretch is much weaker at the selected angle. [ProbeCurvature.lean](ProbeCurvature.lean) addresses the derivatives of the normalized tangent functions only. They do not bound the response to a finite tap. In particular neither the memory variable nor the motion is held fixed in a full probe.

**PRELIMINARY / EXPLORATORY · reproduction.** Use the [same environment](REPLAY.md) and a checkout containing the diagnostic archive. The raw diagnostic is under `results/geometry_of_number/wave_innovation/cancellation/`. In the diagnostic traces the dimensions are device, side, gap, sign and time. In the changed-force ledger the four integrated rates are total applied power (already including the correction), drag dissipation, writing and the correction power on its own. The final rows give score change and residual. Each jump records the separate boundary replacement.

```sh
shasum -a 256 -c diagnostic.sha256
innovation_python -O test_carry.py
innovation_python -O carry.py replay
(cd "$results/cancellation" && shasum -a 256 -c receipts.sha256)
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$study/ProbeCurvature.lean")
```
