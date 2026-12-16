# I5L · Independent checks

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Two read-only pre-run reviewers checked the inputs and measurement code separately. The largest concern was a physical shortcut. Higher mass correctly orders 19 of 20 melting pairs. Neither review found a blocking defect. No model outcomes were inspected before locking the protocol. One round sufficed.

### R1 · Cohort and inputs

> R1 input review · PRELIMINARY / EXPLORATORY. The 20 melting pairs have a severe mass-order imbalance. Inspection of the input rows shows only the 158/161 pair reverses larger mass → higher melting point. Include the simple mass-order control and report that unique reversal, so these pairs cannot isolate transfer beyond size. The 13 reverse pairs reuse 17 molecules from melting (49 distinct overall). Keep the panels separate, never pool swaps as independent. Fit comprises 28 melting and 32 hydration pairs with all nine cells represented. No model scores inspected.

**PRELIMINARY / EXPLORATORY** · Kept the original matching, added all eligible mass reversals as an overlapping descriptive check and included simple orders on each panel. The reviewer found that just four disjoint reversals were possible. The published minima and maxima of melting measurements crossed a cut on two reference rows (54 and 57) and no selected test row. We kept the published mpC rule.

### R1 · Scoring

> Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1 scoring review found no blocking science or implementation errors. Conditioning uses the correct held axis, the U-centering and independent block projections are correct, both tasks reuse the same reference-only polar fits, and paired draw indices plus mean-of-seed credits agree with the protocol. Clarify in reporting that the adjusted CKA pass requires both raw and adjusted flags (report.py stores them separately) and the ordinal comparator is one joint two-coordinate target. The swap tails are descriptive reassignment screens, as specified. No outcomes computed.

### Independent post-run reconstruction

> Independent geometry cross-check passed. I regressed unordered similarity edges on their two node effects within each held band, then removed equality and ordinal edge products by block. Adaptive ZeroNN melting CKA 0.270848493 (tail .026), adjusted 0.000659231 (.037). Hydration 0.320406099 (.003), adjusted 0.000280059 (.460). All 1,000 draws for ZeroNN, Qwen and five controls matched <1e−11. The tiny residual passes only on melting.

> Independent assignment replay passed. From live features and language tables, dual-Gram PCA + direct QR of full phrase tables reproduced all 25 arms over 1,000 reference assignments within 1e−9 and every ZeroNN paired control tail. ZeroNN margins yielded 7/20 (.425), 13/13 (.001), joint ordinal 16/20 (.053), 12/13 (.004), Qwen 12/20 (.141), 12/13 (.017). Hydration ZeroNN vs ordinal tail .386. On six overlapping mass reversals ZeroNN got 1, Qwen 2, ordinal 5. No numerical defects. Melting survives only the direct geometry screen, with a tiny adjusted score and an unresolved size confound.

**PRELIMINARY / EXPLORATORY** · This reconstruction covers the primary adaptive analysis. It does not independently audit the sources of individual laboratory measurements, every secondary molecular view or the separate post hoc wording exercise.
