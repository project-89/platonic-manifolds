# M3D-02 · Independent post-run review

Verbatim review of the committed predictions by a separate reviewer.

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

Adding reconstructed 3D distances did not clearly improve retrieval of the correct language state. With 768 labels, class recall improved over plain 2D, but bond paths did at least as well. The evidence leaves open whether a different readout could exploit spatial information.

I independently recomputed fractional Top-10 scores and 4,000 paired structure-group resamples from all 15 trials at `5dd2944`. Across 1,011 molecules in 469 groups, Qwen Top-10 was 30.37% with 3D. Differences in percentage points and conditional 95% bands were −0.89 [−2.40, +0.57] versus live 2D, −0.56 [−1.88, +0.73] versus bond paths and +1.45 [−0.28, +3.28] versus sham. All crossed zero. Graph row 917, bin 20 independently triggered the clipping veto. No spatial bins clipped.

Macro recall with 768 labels was 25.65% versus 24.26% for 2D and 25.83% for bond paths. At 128 labels the 3D–2D band crossed zero. All fits reached 400 steps without convergence. Bands omit refitting uncertainty.

Input and receipt hashes, source lock `de43e3a`, split isolation and archived baseline decisions checked out. I reviewed saved predictions without rerunning fits. No blocking discrepancy found.
