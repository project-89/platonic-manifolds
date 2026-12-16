## Story Emerging from the Data

The test asks whether keeping each molecule’s own tension improves bend predictions and whether settling helps choose better neighbors. The design passed review. It compares the same neighbors with and without the tension correction, then checks the explanation by bending molecules while preserving bond lengths. Proceed with the blind run and report the two outcomes separately.

## Technical Details & Receipts

**M3D-12 · R1 · HYPOTHESIS · PASS for execution.** Reviewed protocol `5bc0867`, study sources and dependencies. All pinned input digests matched. Confirmed 25 references, 15 reusable larger-basis records and 16 queries across 4 disjoint compositions. The force sign, fixed-length correction, reference-only scaling, controls, sign deadband, equal group weighting and independent gates agree with the plan. Forecasts precede fresh bend labels. Expected totals are 767 solves and 8 fits.

All 9 synthetic tests passed in standard and optimized Python, including reversed fit order. Lean source review covers conditional algebra only. No electronic measurements or Lean build performed. Report basis sign changes explicitly from the paired truth arrays. Evidence ceiling remains **PRELIMINARY / EXPLORATORY**.
