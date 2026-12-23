# What did the sensors add?

One ring stays soft near the push. Another softens everywhere. Both receive exactly the same push. If we give the predictor the other ring's readings instead, does its answer get worse?

For the main living predictor, the correct readings helped on about half the devices. For the separately calibrated version, they helped on nearly all of them. That version usually changed its answer in the right direction, but by too little. A simpler spring rule did much the same thing.

We also returned to the practice rings to separate the settings. Speeding up the updates made the sensors matter more. At the original scale it also made some links far too soft, and forecasts became very inaccurate. Shrinking the internal angles along with speeding up the updates avoided much of that problem. The next test should ask whether a bond can change only when the measurements give a reason to expect a different material response.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** The scale arms were specified before the main run. The exchange analysis and practice crossover were designed after seeing the result. No selection, test forecast, headline or primary comparison has changed. [Analysis source](sensor_exchange.py) · [all paired rows](../../../results/geometry_of_number/wave_locality/sensor_exchange.json) · [profiles](../../../results/geometry_of_number/wave_locality/response_profile.json).

### Matched material exchange

The two histories for each matched material pair have the same applied forces, sensor sites and additive noise draws. The predictor processes them separately with exactly the same selected settings, without a family label. Reassigning their stored predictions therefore implements the counterfactual exchange of **all** sensor histories across the two materials. Keep both conditioning sides together. No new forecast is fit, and no oracle is used to improve a score. The material signal in the paired readings is real. Median RMS difference between the two near-side observed traces was 2.47 noise SDs for local versus shared and 2.96 for local versus instant. These are paired differences with the common noise canceled. They do not establish classification accuracy on a single noisy trace.

**PROVEN (Lean 4) · [finite identities](SensorExchange.lean), [log](exchange_lean.log).** Write $a,b$ for the actual spatial-contrast waveforms of the two materials and $p,q$ for the matched predictions. Let $\langle x,y\rangle$ be the sample mean of the elementwise product and $\|x\|^2=\langle x,x\rangle$. Use the same $C=\|a-b\|^2+0.001^2$ on both assignments. Define $G$ as crossed minus correctly assigned mean squared error, averaged over the two materials and divided by $C$. Then

$$
G=\frac{\langle a-b,p-q\rangle}{C},\qquad
\underbrace{\frac{\|a-b\|^2-\|(a-b)-(p-q)\|^2}{C}}_{\text{improvement over predicting no change}}
=2G-\frac{\|p-q\|^2}{C}.
$$

The Lean proofs use sums before common normalization. A positive $G$ means the observations were paired usefully for this contrast. The second identity explains why this can coexist with poor prediction. Overreacting carries its own squared penalty. Predicting the same thing from the push alone gives zero for both terms.

**PRELIMINARY / EXPLORATORY · base trajectories.** The counts below require the correctly assigned error to be at least 2% lower, using a strict comparison. They are descriptive counts out of 128, without a new significance test. The two material pairs share the same local device and must not be pooled as independent cases.

| Predictor | Local vs shared, count | Mean G | Local vs instant, count | Mean G |
|---|---:|---:|---:|---:|
| Primary live | 52 | −0.0104 | 60 | −0.0110 |
| Force alone | 0 | 0 | 0 | 0 |
| Simple recovery | 70 | 0.0446 | 74 | 0.0577 |
| Joint filter | 73 | 0.0201 | 78 | 0.0750 |
| Rescaled live | 125 | 0.0870 | 124 | 0.0992 |
| Rescaled rational | 123 | 0.0560 | 122 | 0.0641 |

With any strict improvement, the primary counts were 62 and 65 and rescaled live counts were 127 and 124. Both resolutions give the same counts for these four checks. The largest change in mean G across all arms and control pairs was below $1.3\cdot10^{-7}$. All arms use the same held-out histories, so this is a numerical check only.

The rescaled living arm chose scale 0.45, recovery 6, stiffness 1 and drag 0.12. The median cosine of predicted versus true **between-material changes** was 0.982 for shared and 0.980 for instant. Median norm ratios were only 0.080 and 0.095. The corresponding normalized losses were 0.804 and 0.789. Its intact local loss was 0.625, compared with 0.683 for primary live and 0.282 for simple recovery. The rescaled rational arm selected a different clock, angle and drag. None of this isolates a special Bessel effect.

### Return to practice

**PRELIMINARY / EXPLORATORY · [plan](CROSSOVER.md) · [all cells and effects](../../../results/geometry_of_number/wave_locality/practice_crossover/scores.json) · [resolution check](../../../results/geometry_of_number/wave_locality/practice_crossover/resolution.json).** Cross only the two living configurations on the original 24 practice devices. Use identical settings for CLR, rational and tangent rules. Hold drag at 0.12. Each code indexes angle (1 or 0.45), recovery time (192 or 6) and nominal strength (0.9 or 1), in that order. Mean G averages the two matched material pairs within a device. No additional test histories are used.

| CLR cell | Scale | Recovery time | Strength | Mean G | Mean local loss | Median local loss | Median weakest release strength / initial |
|---|---:|---:|---:|---:|---:|---:|---:|
| 000 | 1 | 192 | 0.9 | −0.0170 | 0.5884 | 0.4812 | 0.968 |
| 001 | 1 | 192 | 1.0 | −0.0125 | 0.5776 | 0.5019 | 0.976 |
| 010 | 1 | 6 | 0.9 | 2.3541 | 964.6496 | 634.8246 | 0.163 |
| 011 | 1 | 6 | 1.0 | 3.1233 | 645.7913 | 142.6256 | 0.411 |
| 100 | 0.45 | 192 | 0.9 | −0.0039 | 0.8119 | 0.8284 | 0.994 |
| 101 | 0.45 | 192 | 1.0 | −0.0030 | 0.8436 | 0.8552 | 0.995 |
| 110 | 0.45 | 6 | 0.9 | 0.1493 | 1.1947 | 0.2175 | 0.900 |
| 111 | 0.45 | 6 | 1.0 | 0.0929 | 0.5796 | 0.2152 | 0.930 |

The speed change at scale 1 drives large errors in **all** practice devices for CLR. Its smallest local loss was 55.35 at strength 0.9 and 9.85 at strength 1. The average exchange gains in those cells look impressive only because they compare two very poor assignments. Mean material-difference losses averaged across the control pairs rose to 25.21 and 49.16. At scale 0.45 with the faster clock those losses fell to 0.713 and 0.790. Mean local losses remain sensitive to outliers. In cell 110 the maximum was 9.715.

Mean changes in G under each switch are below. The interaction is the speed change at the smaller scale minus that change at the original scale, averaged over both nominal strengths. Extreme unscaled fast responses dominate these contrasts. They measure sensitivity, with no implication of an optimal setting.

| Rule | Scale 1 → 0.45 | Clock 192 → 6 | Strength 0.9 → 1 | Interaction |
|---|---:|---:|---:|---:|
| CLR | −1.3031 | 1.4390 | 0.1795 | −2.6289 |
| Rational | −0.6459 | 0.7235 | −0.1658 | −1.3518 |
| Tangent | −1.3562 | 1.4739 | 0.1717 | −2.7352 |

In both smaller-angle fast cells, average G over the two material pairs was positive on all 24 practice devices for **each** law. Even the matched tangent, with mean local loss 0.5294 in cell 111, remained competitive with CLR. This is evidence for testing calibration and sensor dependence together. The observed response is not unique to the living gain function.

[Halving the predictor step](practice_resolution.py) at fixed input and target moved any sample by at most $6.04\cdot10^{-7}$ and changed local loss by at most $2.81\cdot10^{-6}$ times one plus the original loss. Release fractions in the table use this finer run. The practice replay reproduced all eight deterministic files in reverse order. Practice source pin `6f0d47dc`, archive `00b49971`, [receipt digest list](../../../results/geometry_of_number/wave_locality/practice_crossover/receipts.sha256).
