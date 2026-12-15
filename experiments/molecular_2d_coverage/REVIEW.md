# I5B · Pre-run design review

Verbatim independent R1 design review, before selection. No confirmatory status.

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1**
>
> I5A lost five points at 384 pairs despite retaining every direction. Selecting anchors could improve coverage at 96, while additional pairs may still stabilize the rotation after coverage saturates. Prior ZeroNN work found D-optimal selection helped in the downstream text chart. Raw molecular novelty also beat projected surprise, which motivates measuring chemical proximity separately. No design blocker found.
>
> - Freeze the nested ordering from `live_x` alone before scoring. For each candidate’s normalized orthogonal residual \(u\), maximize \(\|Xu\|^2\). Reorthogonalize, specify saturation tolerance, fix tie-breaking and log-determinant regularization. Document greedy selection without claiming global optimality.
> - Measure held-out squared projection onto the **source span** independently of partial-polar retained length. The latter can lose rank through the target. Report nearest-anchor raw fingerprint similarity alongside chart cosine.
> - At 96 compare Qwen stem accuracy with the 24-path mean using paired stem-cluster intervals and report random-path spread. Treat ATC, ZeroNN, other policies and budgets as secondary. Reused panels make this exploratory.
> - Keep selected IDs identical across controls. Rebuild ZeroNN and Gaussian rotations from selected `_x` rows. Cached aligned `_q` predictions use all 768 pairs. Distinguish strict refit from fixed target PCA and the full-pool spelling adjustment.
> - Verify 768 matches I5A. No decoder or causal steering claim follows from state retrieval.

**Disposition · PRELIMINARY / EXPLORATORY** · Incorporated in the protocol. Added a chemistry-only Tanimoto selector alongside the three paths that use the live chart. The primary 96-set receives a separate exchange pass. All other budgets retain their nested ordering.

## Independent post-run check

Verbatim read-only reanalysis of the locked raw records, before the deletion diagnostic.

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> Selecting 96 references improved coverage of unseen molecular directions without a clear improvement in language retrieval. Direct QR projection verified all 24 exchanges and found no further single swap improving pool coverage above tolerance. Selection used reference structures alone. The test and reference structures were disjoint, and both 768-pair fits reproduced I5A exactly.
>
> I independently recomputed scores and paired 95% descriptive intervals across 100 stem groups. Against 24 random fits, held-out squared projection rose from 41.16% to 43.92% (+2.76 points, 1.17 to 4.53). Qwen fell from 37.48% to 36.86% (−0.62, −2.81 to 1.60). ZeroNN moved from 35.91% to 36.01% (+0.10, −2.42 to 2.95). Direct fingerprint mapping reached 38.93% on Qwen with the same references.
>
> Across 24 overlapping eligibility pools, coverage improved 23 times, Qwen seven times and ZeroNN eight times with one tie. Independent reconstruction matched both primary score matrices within 1.2 × 10⁻¹⁴. No blocking issue found.
