# I5E · Independent checks

## Before analysis

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1**
>
> At full effective rank, reshuffling the same 96 named references changes orientation while preserving both spans. Verify rank after thresholding for every fit, nonzero projected query lengths and invariant pair distances. Keep the marginal charts and spelling predictor fixed throughout.
>
> The primary risk is over-subtraction. The inherited 768-name spelling predictor uses the mean native radius. Subtracting it at full scale and renormalizing can reverse margins or remove chemically meaningful naming signal. Freeze the primary scale and report raw margins plus sensitivity to a scale calibrated exclusively on held-out reference folds. A positive residual advantage would remain conditional on that adjustment.
>
> Average both donor directions and compare each pair with its mean across shuffles before resampling stems. Report accuracy separately because one large margin can outweigh a wrong choice. Uniform anchor permutations break naming regularities. Treat their ranks as descriptive. No blocking design issue found. No outcomes inspected.

## Pre-scoring verification

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R2**
>
> The implementation isolates orientation within each fixed span. The reduced QR calculation orders the reference permutation correctly, checks effective rank and distance invariance on every fit, and compares selected fits against the full partial polar map.
>
> I verified 1,162 distinct names, connectivity keys and ChEMBL IDs with no overlap against I5, I5C or I5D. All 195 primary pairs match on stem and both token counts across 149 stems. The 386 additional pairs match both token counts and differ in stem.
>
> The inherited spelling adjustment is checked against I5D. Calibration refits vocabulary, charts and mapping within each reference fold. Both donor roles are averaged before paired stem resampling. Permutation ranks remain descriptive.
>
> No blocking issue found. No outcomes inspected.

## Independent post-run replay

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> The primary same-stem test remains inconclusive. After full spelling subtraction, Qwen’s matched-minus-shuffled margin was +0.001631 across 195 pairs, with a 95% stem-bootstrap interval of [−0.002378, +0.005733] and descriptive upper-tail fraction 0.242. Accuracy was 50.77% versus 49.96%.
>
> Across 386 different-stem pairs, Qwen’s accuracy advantage fell from +15.34 percentage points raw to +8.09 with reference-calibrated subtraction, then reversed to −11.87 with full subtraction. These distinct panels cannot isolate a causal stem effect.
>
> I independently reproduced the main Qwen and ZeroNN contrasts, permutation ranks and paired intervals from raw margins. Four full 256D Qwen fits, including matched, uniform and length-blocked assignments, agreed with archived primary margins within 3.1 × 10⁻¹².

This review covers the locked analysis. The subsequent same-query comparison is post hoc.
