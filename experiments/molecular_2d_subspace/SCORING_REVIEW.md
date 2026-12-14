# Scoring review before opening outcomes

## Round one

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

R1 found one correctable dependency before scoring. Gaussian control vectors were indexed by the sorted union of training and held-out tokens. A new test-only token could change training vectors at the same seed. Assigning vectors by global vocabulary ID removes this dependency.

The anchor graph, reference means and cross-covariance projections otherwise exclude test rows. CLR and frozen comparisons use matched support. U-centering, residual projection, distortion, pooled energy, effective dimension, row permutations and six-test Holm adjustment match the protocol. The permutation probabilities assume within-bin exchangeability. They cannot establish an atlas advantage under arbitrary shared structure–text association. This was static review without outcome access.

## Round two

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

**R2 PASS.** Gaussian controls now use global vocabulary IDs. I ran `test_random_codes_stable_by_id` on synthetic data. All eight Gaussian and eight frequency-permuted dictionaries preserved the exact vectors of retained tokens when the vocabulary shrank. The R1 dependency is resolved. No experimental outcomes were accessed.
