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
