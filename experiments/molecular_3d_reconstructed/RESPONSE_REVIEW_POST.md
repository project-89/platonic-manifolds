## Story Emerging from the Data

We tested whether knowing how molecules resist stretching helps predict how an unfamiliar molecule responds to a sideways push. The test failed. Averaging neighbors always predicted a push back toward straightness, even when compression encouraged further bending. The next test should separate the effect of existing tension from the resistance to bending at fixed bond lengths.

## Technical Details & Receipts

**M3D-11 · PRELIMINARY / EXPLORATORY · HONEST NULL.** Preregistration `58c30ba`, implementation `9068ade`, receipts `0744db4`. All source, input and receipt hashes matched. I independently recomputed signed responses, reference scales, votes, predictions and errors from saved rows without rerunning solves or fits.

Equal-group RMSE in Hartree/bohr² was 0.065873 live, 0.065785 static/live and 0.062927 response/direct. Direct beat live in every group. No group cleared all 8 controls. No votes capped. Only 7/12 fits converged. Live captured 0/5 negative responses. Terminal tension captured 5/5 with 6 false positives. Cold energy curvature agreed within 4.96×10⁻⁷ under the same Hamiltonian.

The fixed-length chain rule correctly gives k−T. All 25 residuals were positive. The larger basis preserved all 5 nominal signs but shifted N₂O by +0.106189. No negative cases received that check. These restricted Hartree–Fock calculations establish neither experimental accuracy nor causal molecular feedback.
