# Where does a better material forecast come from?

A ring can improve the predicted difference between materials by getting the softened side right. It can also improve by leaving the other material alone. These changes interact because the score measures their difference. We can separate their contributions by giving each change a turn at going first.

A second question is whether the predicted wave has the wrong size or the wrong shape. We can measure how much of the forecast follows the true wave and how much points in other directions. This uses the answer after the test and cannot help any predictor.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · descriptive analysis specified before confirmation.** This is separate from the [locked decision](PROTOCOL.md). Use both resolutions. No additional significance tests, tuning or changes to any forecasts. [Script](profiles.py) · [identities](Attribution.lean) · [kernel log](attribution_lean.log).

**PROVEN (Lean 4) · finite identities.** For one device, compare the material contrast of the guided rule to its matched strain control. Let $T$ denote the true difference in spatial waveforms, $P$ the matched strain prediction of this difference, $U$ the change to the local prediction and $V$ **minus** the change to the control prediction. Then $P+U+V$ is the guided prediction. For mean inner products and common denominator $C=\langle T,T\rangle+10^{-6}$, the change in loss (positive means improvement) is

$$
\frac{\|T-P\|^2-\|T-P-U-V\|^2}{C}
=\frac{\langle U,2(T-P)-U-V\rangle}{C}
+\frac{\langle V,2(T-P)-U-V\rangle}{C}.
$$

Each term is the average reduction in loss from making that change first or last. This is a decomposition of the forecast error. It does not identify the cause of a response inside a spring.

For each single prediction $Y$, project it onto the target with $a=\langle Y,T\rangle/\|T\|^2$, taking zero when the target vanishes. The loss equals $[(1-a)^2\|T\|^2+\|Y-aT\|^2]/C$. The first term measures amplitude mismatch along the target. The residual includes phase, shape and relative changes across gaps. Do not interpret it as phase alone. Use the same formula for local and both material differences. The kernel proofs are for sums before the common normalization. The script checks the identities and matches the archived means.

Run from the study directory using [the reproduction environment](REPLAY.md).

```sh
shasum -a 256 -c descriptive.sha256
innovation_python -O profiles.py | cmp - "$results/profiles.json"
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$study/Attribution.lean")
```
