# Does a living ring know which spring stayed soft?

## Story Emerging from the Data

The ring remembered where the push landed. It struggled to tell what kind of spring it had hit.

We pushed one side of a simulated ring, waited and gave it a small tap. Then we moved the first push to the far side, keeping the tap and the hidden sensor in place. The ring with slowly recovering local springs gave a different answer. When we stopped all motion on copies of the rings, only that material kept the difference. The test really did expose a memory in the springs.

The living predictor put its changes in a useful place. Moving them to the other side made its forecasts much worse. But the push itself gave away the location. Ignoring the sensors worked about as well, and the predictor often expected a local change on rings that could only soften everywhere or spring back immediately.

The timing was revealing. The real effect faded while the predicted effect grew slightly. A simple recovery rule and a filter that knew the kind of material both forecast the local response more accurately on average. Even the filter struggled to tell the materials apart when we changed the material under the same push.

An exploratory check found a way to make the readings matter. Faster updates combined with a smaller internal angle made the predictor react in the right direction, but usually by too little. A simpler rule did this too. The next test should hold the push fixed, hide which material is present, and ask whether the readings predict how much the response changes.

## Technical Details & Receipts

**MEASURED (Audited) · R-J5b · HONEST NULL for the joint claim.** [Locked protocol](PROTOCOL.md) · [summary](../../../results/geometry_of_number/wave_locality/summary.json) · [interactive comparison](../../../results/geometry_of_number/wave_locality/comparison.html) · [reproduction](REPLAY.md). The previous [single-pulse result](../living_wave/README.md) is unchanged.

### What passed and what failed

**MEASURED (Audited).** The independent unit was one simulated device, including three materials, both conditioning sites, three gaps, and positive, negative and absent probes. The primary spatial score measures the whole near-minus-far difference in the signed probe response at a hidden sensor. Lower mean normalized squared error is better. The score pools all gaps within each of 128 held-out devices. A one-sided exact sign test requires a strict practical improvement, counts ties in the denominator, adjusts all 30 directions by Holm at 0.05, and also screens mean effects. The full decision table records 18 passes. Reverse counts are descriptive. No claim of equivalence follows from a miss.

| Preregistered question | Decision | Evidence |
|---|---|---|
| Did the source express local memory? | Pass | Median intact spatial RMS 0.00575 locally, 0.00130 for uniform recovery and 0.00110 for instant elasticity. After stopping motion, local RMS was 0.00740. Both control contrasts and all flattened reset contrasts were exactly zero. |
| Did the living predictor track motion? | Pass | It beat silence on raw displacement and the signed tap response in 128/128 cases each. |
| Did placement matter? | Pass | All 11 spatial controls passed. Live beat uniform recovery 118/128 times and half-turn bond reassignment at probe onset 127/128 times. Inverse reassignment reproduced live bit for bit. |
| Did ongoing changes help? | Miss | Live cleared the margin against freezing at release in 47/128 cases and freezing just before the tap in 12/128. |
| Did observations add value? | Miss | Live beat force alone in 45 cases, the reverse in 61, with 22 practical ties. Tuned and matched force-only forecasts were identical. |
| Did this rule have a specific advantage? | Miss | Live beat the simple recovery rule in 5 cases and the joint filter in 9. The matched tangent rule tied within the margin on every device. |
| Did it distinguish materials? | Miss | Neither material-difference comparison passed against predicting no change. Neither control passed the false-response limit. |
| Could an informed estimator see the local effect? | Pass, separate reference | The joint filter beat silence and the uniform ring in 119/128 cases each on the local target. It assumed the local family and did not know each device's constants. |

### Which forecast was accurate?

**MEASURED (Audited).** The first numeric column addresses the local target. The next two ask whether a predictor changed its spatial forecast correctly when the same push was applied to a different material. A force-only predictor must produce the same response across these matched inputs. The last two columns are descriptive for rivals. Only the primary living rule had registered discrimination tests.

| Predictor | Local spatial loss | Local vs uniform | Local vs instant |
|---|---:|---:|---:|
| Joint state and stiffness filter | 0.2476 | 1.3091 | 1.3165 |
| Simple local recovery | 0.2816 | 0.9520 | 0.9703 |
| Force alone | 0.6392 | 0.9578 | 0.9530 |
| Rational adaptive rule | 0.6761 | 0.9823 | 0.9870 |
| Living CLR | 0.6831 | 0.9908 | 0.9965 |
| Predict zero | 0.9423 | 0.9578 | 0.9530 |
| Instant elasticity | 0.9778 | 0.9942 | 0.9894 |
| Frozen ring | 0.9833 | 0.9963 | 0.9914 |
| Uniform adaptation | 1.0156 | 1.0248 | 1.0219 |

At the short, middle and long gaps, median local contrast RMS was 0.00775, 0.00557 and 0.00094. Live predicted 0.00257, 0.00329 and 0.00361. The joint filter predicted 0.00812, 0.00605 and 0.00101. These medians describe size alone. Timing and sign enter the primary error. At long gaps the true signal is small, so the 0.001 loss floor matters.

### What the diagnostics say

**PRELIMINARY / EXPLORATORY.** [State transplants](../../../results/geometry_of_number/wave_locality/transplants.npz) and [response decomposition](../../../results/geometry_of_number/wave_locality/response_profile.json) separate a plausible location from an accurate change.

- Median cosine with the true pattern exceeded 0.998 at every gap even for a two-edge direction read from the **public torque alone**. Relative written strength differences were a median 0.25, 0.47 and 2.02 times the true differences. The location was easy to guess.
- On motion-stopped local copies the living predictor's mean spatial loss was 0.4404. Supplying the true effective stiffnesses reduced it to 0.1519. Putting the living ring's relative changes into the true device instead gave 0.5394. These privileged diagnostics use a different target from the primary test. They implicate the stored state, while leaving a residual error from its use. The first transplant also supplies the true base stiffness variation.
- Development selected the slowest available living recovery time (192), nominal strength 0.9 and drag 0.12, all on grid boundaries. A slower optimum is possible. The source recovery times were 3–7. The [development rows](../../../results/geometry_of_number/wave_locality/development.json) show the steep cost of fast writing at the original scale. No held-out settings were changed.

**PROVEN (Lean 4) · conditional.** [The local response constraint](CONSTRAINT.md) explains a calibration tension. At pristine strength, the immediate tangent stiffness and initial softening per recovery time are tied together more tightly in the living law than in this material. Matching the normalized stiffness at the stated nonzero strains forces too much initial softening in recovery units. Slowing the common clock also delays healing. The theorem does not establish that this caused the observed losses or that accurate forecasting is impossible. [Energy accounting](ProbeBalance.lean) and [the predictor balance](../ring_response_note/WaveBalance.lean) likewise have no empirical performance conclusion.

### Did the right sensor readings help?

**PRELIMINARY / EXPLORATORY.** [Observation exchange and practice results](EXCHANGE.md) · [finite exchange identity](SensorExchange.lean). The two scale arms were specified in advance. The exchange readout and practice analysis came afterward.

We kept the forced motion inputs identical and exchanged which material's sensor-based prediction was scored against which target. For primary live, correct assignment reduced paired error by more than 2% on 52/128 devices versus the uniform twin and 60/128 versus the instant twin. For the separately calibrated living rule those counts were 125 and 124. For the rescaled rational rule they were 123 and 122. Median magnitudes of rescaled live's predicted between-material differences were only 8.0% and 9.5% of the true differences. A material-sensitive response can be much too weak to give an accurate forecast.

The [practice-only crossover](CROSSOVER.md) separated the angle, clock and initial strength settings on the original 24 practice devices. With rapid updating at the original scale, even the **smallest** CLR spatial loss exceeded 9 across those two settings. At the smaller scale and faster clock all three rules showed positive average exchange benefit for each practice device. No replacement winner was selected, and no new settings were run on the test sample.

### Boundaries and next decision

**MEASURED (Audited) · scope.** This uses half-turn paired rings, matched conditioning noise, noiseless repeated probe readouts and sites related by symmetry. Calibration used only the local source family. Models had no incentive during calibration to distinguish the control families. The experiment tests transfer without a family label. It does not establish that the available observations are intrinsically insufficient or that adding observations is harmful. The filter has an informed prior over local materials. Its success on the local target does not imply a general material classifier.

[Neon's independent audit](POST_RUN_REVIEW.md) is preserved verbatim. Its references to sensors hurting or a rival beating live describe sample averages. The registered tests are directional and provide no reverse decision. Softening remained too large over the observed window. It need not be permanent. The joint filter also updates the internal state from innovations. Its assumed evolution law still favors local recovery. The review covers the primary archive. The later exchange analysis and practice crossover remain exploratory.

**HYPOTHESIS.** [One next test](NEXT.md) asks if prediction errors during the push should govern which bonds change. The requirement is a material-specific forecast on fresh rings that beats both an equally calibrated strain rule and a simple direct estimator. No expansion of the old test grid.

### Provenance

- [Design feedback](IDEATION.md), [cold pre-run review](REVIEW_R1.md) and [independent result audit](POST_RUN_REVIEW.md) from Neon. First-round GO. Source pin `8a89c0b5d53a03048d4c02d717203f469cfbb88a` and primary archive `faca212a2c53b79a2382a1a7d60764d301960c7a`.
- [Source list](lock.sha256) SHA-256 `71c91c599eab21374eef69cd098bb024905f620d9e54ed134505055ed4b2f5d1`. [Receipt list](../../../results/geometry_of_number/wave_locality/receipts.sha256) SHA-256 `a4641c806e1f08e1422cfed685643cf2cd18928b35ece2edb5675aa9bfce71f0`. [Summary](../../../results/geometry_of_number/wave_locality/summary.json) SHA-256 `22fe9089b79a9e2fbd4e87d3c7e8ce28444a86dc8723e106213fab29c1f8484f`.
- [Independent statistical check](../../../results/geometry_of_number/wave_locality/pairs.log) reproduced all 30 comparisons at each resolution. [Optimized reverse replay](../../../results/geometry_of_number/wave_locality/replay.log) reproduced all 64 deterministic files. All 65 digests passed including [runtime](../../../results/geometry_of_number/wave_locality/runtime.json). No abstentions, 149.76 seconds, peak RSS 663,388,160 bytes in the primary run.
- [Primary balance](../../../results/geometry_of_number/wave_locality/base_physics.json) and [refinement](../../../results/geometry_of_number/wave_locality/fine_physics.json) show maximum absolute residuals below 3.03 × 10⁻⁹ for the device and 2.91 × 10⁻⁸ for the predictor, zero absorbed-work mismatch and no gate or comparison changes. Maximum waveform shifts were 2.32 × 10⁻⁸ or less for targets and 9.33 × 10⁻⁷ or less for forecasts.
- Descriptive analyses `b0bde1bc` have [separate receipts](../../../results/geometry_of_number/wave_locality/supplements.sha256). The [practice crossover archive](../../../results/geometry_of_number/wave_locality/practice_crossover/receipts.sha256) has its own replay and [resolution check](resolution.sha256).
