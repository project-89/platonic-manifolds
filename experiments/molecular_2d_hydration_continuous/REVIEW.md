# I5O · Independent checks

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · The direct two-band comparison uses 47 structures. Only 12 additional direct structures have enough neighbors in the same cell. Those inputs were screened previously. Small groups limit what can remain after projection. Replay checks address numerical agreement, without verifying the underlying laboratory measurements independently.

## Pre-run R1

> Story Emerging from the Data — R1 finds no blocking science defect in the four I5O files. The three links, unit conversions, within-cell U-centering, triplet direction, synchronized permutation contrasts and numeric/control aggregation agree with the protocol. Keep this PRELIMINARY / EXPLORATORY. The 18 previously unscored structures were screened earlier and only 12 are eligible, so they are a sensitivity check. Within-cell shuffles preserve bands, not original gap or pair-selection constraints. A size-four cell has only two U-centered edge degrees of freedom, so nuisance projection can exhaust its molecular residual. Report that limitation if interpreting the residual arm. No scoring or edits performed.

**PRELIMINARY / EXPLORATORY** · Pre-run synthetic tests caught a NumPy indexing error while constructing the two neighbor indices for each comparison. Converting the pair of index arrays to one two-row array fixed the crash. The six tests then passed, including exact linear distances, complete ties, unit conversions, full-matrix equivalence, one-sided shuffling and the full scorer on synthetic input. No experimental outcomes informed these fixes.
