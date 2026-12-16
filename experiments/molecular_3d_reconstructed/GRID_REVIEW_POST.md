## Story Emerging from the Data

We asked whether changing the spacing between observations would preserve a molecule’s neighbors and help predict how the force would change. Most of the weight stayed with the same neighbors, even though the closest match often changed. Keeping the same span of past motion made the neighborhoods steadier still, which suggests that changing how far back we look explains much of the shift. Predicting no change beat the map on every tested path at both spacings. The next test should keep that span fixed and check forecasts on fresh observations.

## Technical Details & Receipts

**M3D-10 · PRELIMINARY / EXPLORATORY.** Stability **PASS**. Force benefit **HONEST NULL**. No blocking scientific defect found.

I checked `experiments/molecular_3d_reconstructed/GRID_PROTOCOL.md` at `c4f4849`, code `a01b8e4` and `results/molecular_3d_reconstructed/grid01/` at `6559abc`. All source, input and output digests matched. Independently rebuilding from `inputs/exp_lp096_results.json` confirmed six distinct paths, 84 reference and 56 test arrivals, two-sided support, prefix-only observations and separate outgoing targets. Maximum coupling discrepancy was 2.34×10⁻¹⁵ or less.

I recomputed forecasts, normalized losses, overlap and bounds from raw votes. All votes were uncapped. R3/R6 retained 86.54%/85.47% on both meshes, above 75%. Mesh-only retention exceeded 99.9998% throughout. Fixed lookback retained 98.83%/97.52%. Removing the native interval alone retained 32.99%/38.28%. A constant interval left common-grid affinities unchanged.

Family force loss was 5.136 and 4.775 versus 1.338 for zero change. Both paths lost at both cadences. Of 17 fits, 16 reached the 6,400-step ceiling, including every primary fit. These findings concern finite-budget maps on exposed records. I did not refit anchors.
