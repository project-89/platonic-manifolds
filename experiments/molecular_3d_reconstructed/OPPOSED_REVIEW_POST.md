## Story Emerging from the Data

We asked whether showing examples squeezed at opposite ends improves predictions and whether letting the map adjust adds value. Neither claim passed. Both maps predicted which squeeze increased resistance, but the measured tension already gave away the direction, and the new examples mostly worsened estimates of average resistance. Next, test cases where tension gives a misleading directional cue and compare against a simple tension-based forecast.

## Technical Details & Receipts

**M3D-14 · PRELIMINARY / EXPLORATORY.** Independent read-only review of protocol `1c8ab81`, sources `fcb6904`, blind `d8d0198`, outcomes `9ce6941`. Verified hashes, composition separation, fresh geometries, matched bond marginals and unchanged blind files. Recomputed force slopes, tension, fixed-length curvature, forecasts from saved votes, signs, errors and gates without refitting.

Both gates **HONEST NULL**. Together → Opposed RMSE (Hartree/bohr²) was 0.020773 → 0.023982 for k and 0.007100 → 0.007282 for D, beating zero D at 0.011163. Pair means explain 98.2% of increased k MSE. Static-feature live and strength-matched controls both had lower errors than Opposed live. Both response fits reached 6,400 steps.

Both scored 15/16 k and 8/8 D signs. Every Δk followed ΔT and opposed D. Even predicting k=0 gives 8/8 D signs after tension subtraction. T remains an input. Fixed-length checks agree within 1.30×10⁻⁶. Smaller-basis aggregate rankings reversed, but HCC and NNH worsened. Both nulls stand.
