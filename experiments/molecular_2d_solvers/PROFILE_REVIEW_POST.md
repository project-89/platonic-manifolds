# Independent post-run review · M2D-03A · Verbatim

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
A molecule’s strongest direct matches sometimes lost rank because their evidence helped competing profiles. Masking that evidence separately returned 2,703 of 12,950 lost E7c neighbors at 128 labels and 5,453 of 17,900 at 768. Restoring the direct term helped profiles more at the larger label budget. Neither input at either budget showed a clear advantage over direct voting.

**M2D-03A post-run audit — PASS. Primary verdict — HONEST NULL.** No P0/P1 findings. At 128 E7c labels, combined minus profile was +0.332 percentage points [−0.439, +1.100], combined minus direct −1.659 [−2.920, −0.498], and combined minus permuted +0.916 [+0.085, +1.852]. The locked three-comparison criterion failed.

I verified all 37 receipt entries, input and parent manifests, 15 ordered splits, 469 intact groups, permutation seeds and M2D-02 parity. Reconstructing votes from ordered neighbors, counting individual mask returns and independently resampling 4,000 paired group draws reproduced all 24 contrasts and reported summaries within 2.23 × 10⁻¹⁶. Normal and optimized analysis reproduced `summary.json` byte for byte. Both timing logs cover all 30 tasks. I used the archived ranks and predictions without rerunning molecular fits.

The ranges condition on fixed predictions and case weights across reused development folds. Individual masks do not constitute a joint vote. Edge rates pool query and reference rows. These static controls establish no adaptive advantage or fresh-family generalization.

Lock `0fd13ed` · Results `153f84b` · `results/molecular_2d_solvers/profile/receipts.sha256` SHA-256 `c9450035395399462268a8852214dc6d8c4af8540d321180c1a69638838bf8b3`
