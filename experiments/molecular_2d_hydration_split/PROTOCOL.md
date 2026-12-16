# I5N · Does sharing a rotation cost molecular information?

**HYPOTHESIS** · A separate partial rotation for each property will improve held-out assignment on both direct tasks, particularly where mass order gives the wrong answer. If the tasks compete, the intact shared map should also do unusually poorly relative to shared maps with only the other property's assignments randomized.

**PRELIMINARY / EXPLORATORY** · This is a paired reanalysis of [I5M](../molecular_2d_hydration_balance/README.md). The shared scores are known. We lock the decision before computing split outcomes. This cannot provide an independent replication. The user-requested comparison keeps the same molecules, reference pairs, candidates, language and calibrated words.

## What changes

- Reuse the I5M 512-dimensional live queries on the 100,000-structure bath, all 120 reference molecules, reference-only 32-PC chart, unit pair differences, three fitting and three evaluation wordings, 1,024D ZeroNN atlas, test groups and all 999 reference swaps. No bath, PCA, scale choice or physical features are refitted. The prepared coordinates come from the earlier eight adaptive updates of the 25 query couplings. Fixed edges are a control.
- Under each fitting wording, the shared polar factor used all 60 paired contrasts. Each pair varies exactly one band. The separate factors use the original 28 melting and 32 hydration contrasts respectively. Each reference contributes once in both designs. Remain in the same molecular basis. Keep the complete two-property phrase vectors, including the common clause. Route by which candidate band varies, independent of molecule order, labels of the correct assignment and mass order. There is no open-ended generation.
- Use the original solver with each training contrast span and zero action off supported singular directions. Record the ranks. Each independent map has fewer fitting pairs, and support and effective rank may change. The comparison tests the whole change in fitting and routing. It cannot alone identify interference. For each candidate average the nine signed compatibility margins before scoring with half credit within 1e−10. All targets, including controls, get their own separate fits.

## Primary comparison

**HYPOTHESIS** · Use adaptive molecular coordinates and I5M text-calibrated ZeroNN as primary. Each test pair carries equal weight within its task. The direct panels share 18 molecular identities. Report the tasks separately. Evaluate three nested decisions, requiring each condition on both direct panels.

1. Transfer requires split accuracy above half separately in each mass direction and a positive signed-margin screen on the full task.
2. Improvement additionally requires more correct mass reversals than shared and a positive screen on the paired accuracy increase over shared ZeroNN.
3. Added value also requires positive paired accuracy screens against the original shared two-rank target and the split numerical ranks, scalar cell number, joint and per-axis category codes, token counts, Gaussian and frequency-matched token families, and cubic mass with numerical ranks. Average credits across dictionary seeds. Split scalar and two-rank targets give the same unit direction up to the active axis. Check their margins agree and count them as one piece of evidence.

A positive screen requires the observed statistic to exceed zero by 1e−12 and exceed the average over 999 within-reference swaps. The upper tail including the observation and counting ties within 1e−12 must be ≤0.05. Use the same swap column for a pair in all fits. These are descriptive sensitivity tests to reassignment, not equal-performance null tests. Keep wins, losses, unchanged decisions, sign-specific totals and all margins. No familywise discovery claim.

## Mechanism and scope

**PRELIMINARY / EXPLORATORY** · For the primary target run two explanatory controls on the same test panels.

- In a shared fit preserve all assignments of the queried property and swap only the other property's pair signs. A lower tail ≤0.05 for both shared accuracy and signed margin would support harmful cross-property assignments. The opposite direction suggests benefit. Report each tail separately.
- Contrast the split fits with 999 random complementary partitions of 28 and 32 intact reference pairs, assigning the first subset to melting. The first draw is the true partition. Compare true split accuracy and mean margin with the partition distribution. This controls sample counts, but random subsets have different effective spans. Both controls count the real result in the denominator of 1,000.

Record observed training alignment and held-out candidate contrast length retained in each map's supported right singular space. Training scores are the mean dot products of mapped reference differences and the corresponding fitting differences. Larger training scores alone cannot show better predictions. [Lean scope](lean/README.md) concerns exact maxima with fixed objectives. Ranks and thresholds in the numerical solver are measured separately.

Report original ZeroNN wording, Qwen2.5-7B on original wording, other molecular views, indirect, previously unpaired and mass-gap rematched panels as diagnostics. The latter overlap the main pairs. No outcome changes the primary choice. The unfitted neighborhood comparison in I5M has no fitted map and stays unchanged.
