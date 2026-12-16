## Story Emerging from the Data

We tested whether keeping each molecule’s own tension and borrowing its remaining bend resistance would improve predictions, and whether letting the map settle would help. The physical separation held up, but neither prediction claim passed. Averaging improved overall accuracy while underestimating resistance in compressed molecules, sometimes enough to reverse the predicted direction. Next, test whether references covering stronger resistance can resolve that limitation on fresh molecules.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M3D-12 · Both primary verdicts HONEST NULL.** No blocking scientific issue found.

I independently recomputed stiffness, tension, fixed-length curvature, input scales, direct similarities, forecasts from saved similarities and weights, controls, bounds and gates. All 13 receipt checks passed. Maximum fixed-length discrepancy was 1.79×10⁻⁶ Hartree/bohr².

Split versus raw RMSE improved from 0.07720 to 0.05967 overall but worsened from 0.05695 to 0.07961 for N₃⁻. Correct signs rose from 13 to 15 of 16, with one new false alarm. For compressed NO₂⁺ the split upper bound was −0.02867 against observed +0.07057. Fixed insertion and static controls slightly beat live response overall.

Fixed-length scoring preserved both nulls. The smaller basis reversed that NO₂⁺ sign and passed split transfer only. Four correlated groups limit inference. Audit used saved rows through `863e037`, without fresh solves or fits.
