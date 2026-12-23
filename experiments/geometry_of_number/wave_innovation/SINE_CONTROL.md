# How much does the spring rule need to know?

The original surprise signal comes from an observer that already knows how an ordinary spring in this simulation bends. Try the same task with only the predictor's own sine spring as a reference. If ordinary bending now looks like lasting damage, the ring should expect local softening even on the control materials.

This is a small design check on the familiar practice examples. It helps decide what to investigate next. It cannot change the original test.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · after the [independent audit](POST_RUN_REVIEW.md).** No new development or test access. Use all 24 practice devices and both mechanical step sizes. Freeze the settings chosen by the main study before this check, with guided scale 0.55, recovery 6, drag 0.12, pristine strength 1 and the same signed evidence gate with prior log odds −2. Do not optimize or replace the result. This simultaneously changes several parts of the observer. Any loss of discrimination implicates that bundle and cannot identify a single necessary prior.

- Retain the living CLR prediction, its ordinary motion observer, known geometry, sampling protocol and noise. Change only the input to the bond gate. The new reference is an explicit fixed-strength baseline control. Its raw-unit tension is $\sin(a d)/a$. It has no variable material parameter, paired-edge information, target elastic law or material label. Use the existing linear motion observer gains, their own innovation covariance and the existing discrete velocity-noise parameter. The comparison arm uses the original reference. The third arm uses ordinary ungated strain. Neither the input pulse nor the target history changes.
- To propose an edge's shadow softening in the baseline, linearize the native CLR relaxation around pristine strength, dropping products of the strength change and $1-\cos(a d)$. Use $\dot m=\eta R(1)(1-\cos(a d))-m/\tau$ with the reference's midpoint stretch. This is an approximation, retaining both nominal time and angle scale. Use the same midpoint transition and conditional fixed-gain sensitivity construction as in the main study. The acceleration source is $B^\top\operatorname{diag}(m_e\sin(a d_e)/a)$. Compute signed gate evidence from the past only. Ordinary active dynamics resume at release in both guided forecasts.
- Keep all simulated traces and gate-only exchanges. Report local and both material-difference losses, exchange counts with the original strict 2% margin, control errors relative to local signal, and mean ending gate at the push site. The check of interest is whether exchanging only the signal hurts and whether control errors stay small together. Use descriptive values only. No inferential test, effect selection, new gate or multiplication of the sample size.
- This is one reference control, not an impossibility theorem about sensing material with other spring laws or observers. A quieter gate could also fail by suppressing the local response. A strong result on practice would need independent fresh devices.

### Reproduce

Use the [same interpreter](REPLAY.md) in the study directory. The archived motion traces have the same layout as the primary, with the original practice site. In the observer file, sine and reference are the gate streams. The remaining fields document the fixed sine baseline. Both signs and the unforced probe are retained.

```sh
shasum -a 256 -c sine.sha256
(cd "$results/sine_control" && shasum -a 256 -c receipts.sha256)
innovation_python -O sine_control.py replay
```
