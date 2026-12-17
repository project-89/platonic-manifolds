# Independent post-run review

The test asked whether measuring how strongly a clock pulls back helps recover both turns when the wait is hidden. It passed the agreed test for complete delays. The pull revealed enough about the wait to separate replies that repeated readings could confuse, but after longer waits even histories at the same delay became indistinguishable within the allowed error. A better cutoff could recover some of the missed delays, so the next test should fix a new cutoff in advance and use fresh schedules.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U8.** No blocking scientific defect found. Independent calculations from the raw arrays used neither the author’s scoring routines nor a rerun of the dynamics.

- The six R-U7 calibration knots agreed within `8.89e-16`. The new permutation, cue sites, signs, disjoint waits, exact forks, resets, adaptation, silence, mirror, static and replacement controls passed.
- The locked probe recovered `168/168` clean and `102/168` robust histories, covering all twelve histories at waits `8, 18, 36, 50, 64, 72, 76`. The fixed repeat reader scored `114/168`, `102/168` and three complete waits. The gain concerns complete waits. Individual robust counts tied.
- Exhaustive enumeration of `16,384` subsets per instrument and resolution confirmed unique hindsight maxima of **6 complete waits for repetition and 9 for the joint readings**. Equal absolute velocity noise gave the same joint maximum and locked coverage. All reported conflict witnesses and midpoints checked out.
- The locked cutoff missed opposed turns at `78` and `80` even though the rectangles remained separable. At `84, 104, 136, 168, 184` a within-wait overlap precluded complete recovery. Reversing the second reading’s schedule gave `120` clean, `90` robust and one complete wait. Substituting the unavailable global mean or summing matched solitary replies reproduced the locked probe’s totals. These results give no evidence that specifically local structure or nonlinear interaction was necessary.
- All decisions, robustness flags and conflict pairs survived refinement. Maximum changes in final strength, first reading and second reading were `7.97e-8`, `6.33e-8` and `3.70e-8`. Independent checkpoint capital and probe work calculations agreed within `3.42e-13`.
- Verified all `81` lock entries at `9cd0f8773e78cb7173ee159f7fdf126d1afc90b6`, all `33` prior receipts at `c50460a753ef7c82430644f5b502ccf4965416ca`, and all `37` current receipts at `d4d7b70880013a407888a4c6350e59976c550c0a`, which includes the raw arrays. Current manifest SHA-256 `2d1e627000beb0bf84cb5072b89b5d0f77b1368775f8062e5b187531549fa8d3`. Pre-run bundle SHA-256 `40dbbec3767f939c70110c1422d7dbd9c4375a1cacd25cc544314d8002fdb77b`.

This is a finite, deliberately sampled panel on one table with known cues and exact read copies. It supports a bounded-error information comparison. It does not establish population accuracy, energy parity, general memory capacity or a benefit over direct storage.
