Ordinary local adaptation mostly led to agreement across the graph. Discouraging agreement uncovered the smooth waves under shared or fixed strengths. The strongest reconstruction combined deliberately opposed experiments with an external fit. A useful next test would ask whether the dynamics can preserve both families without supplying those interventions.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-V1 independent reconstruction.** No blocking discrepancy. I used independent NumPy and SciPy calculations without importing the study.

- Verified 9 source hashes and 25 raw files against commits `b75b7c1` and `ec9482d`. Manifest SHA-256 `c4f01ce23422d589293b44fccfe5f8ffd98a485b6cd56154df9f42fb9faf6202`.
- Reconstructed the eigenspaces from adjacency, evaluated the clock polynomial, and checked all 18 arms, the split fits, combined diagnostics, refinement comparisons and decisions. Maximum endpoint difference `2.1×10⁻¹³`, fitted overlap difference `1.6×10⁻¹⁵`.
- Independently recomputed the first 4 RK4 steps and all 9 capital snapshots for the first start of every arm. Maximum state difference `4.5×10⁻¹⁶`, capital difference `4.3×10⁻¹¹`.
- Free live mean uniform share was 97.72%, with 0/16 wave matches. No arm achieved full or across-start coverage. Balanced shared and frozen controls each had 16/16 smooth matches. Opposed frozen had 4/16 opposite matches.
- Combining balanced and opposed frozen endpoints gave 99.29% fitted overlap and 94.70% held-out energy retention. The corresponding local live values were 33.71% and 22.60%. These are external rank-eight diagnostics, with no evidence of spontaneous arithmetic.
