# I5O · Independent checks

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · The direct two-band comparison uses 47 structures. Only 12 additional direct structures have enough neighbors in the same cell. Those inputs were screened previously. Small groups limit what can remain after projection. Replay checks address numerical agreement, without verifying the underlying laboratory measurements independently.

## Pre-run R1

> Story Emerging from the Data — R1 finds no blocking science defect in the four I5O files. The three links, unit conversions, within-cell U-centering, triplet direction, synchronized permutation contrasts and numeric/control aggregation agree with the protocol. Keep this PRELIMINARY / EXPLORATORY. The 18 previously unscored structures were screened earlier and only 12 are eligible, so they are a sensitivity check. Within-cell shuffles preserve bands, not original gap or pair-selection constraints. A size-four cell has only two U-centered edge degrees of freedom, so nuisance projection can exhaust its molecular residual. Report that limitation if interpreting the residual arm. No scoring or edits performed.

**PRELIMINARY / EXPLORATORY** · Pre-run synthetic tests caught a NumPy indexing error while constructing the two neighbor indices for each comparison. Converting the pair of index arrays to one two-row array fixed the crash. The six tests then passed, including exact linear distances, complete ties, unit conversions, full-matrix equivalence, one-sided shuffling and the full scorer on synthetic input. No experimental outcomes informed these fixes.

### R1 addendum and correction

> One nonblocking R1 correction to my note. In measure.py evaluate(), link 1 live uses xdraw @ Y, while fixed, descriptors, mass use yd @ control. Those three controls therefore use inverse reassignments relative to live, despite the protocol specifying same-side draws. Marginal null laws are identical and report.py never takes a paired difference there, so no gate is affected. For literal protocol consistency use reordered(control, groups, orders) @ Y for those three controls, or specify the orientation in the protocol. The tested language contrasts already are synchronized.

**PRELIMINARY / EXPLORATORY** · This addendum arrived during the first run. Before inspecting any scores, we synchronized those three controls with the molecular permutation and added a draw-by-draw test using identical adaptive and fixed inputs. The protocol and every decision rule stayed fixed. The original run at f844066 remains archived separately.

## Post-run checks

**PRELIMINARY / EXPLORATORY** · The original and corrected runs each replayed byte for byte at their respective locks. Every primary draw and all language and adjusted draws agreed across the correction. Only the three numeric controls needed different shuffle draws. All seven observed numeric scores agreed within 1e−13. The final primary scores and report also replayed from a later clean checkout, allowing for the new commit field and dependent digests.

Independent numerical reconstruction of the locked analysis, verbatim —

> Story Emerging from the Data · PRELIMINARY / EXPLORATORY. Independent numerical reconstruction found no material defect. From I5M rows/features, I5O token counts, dictionaries and archived molecule permutations, I formed squared distances and removed additive endpoint effects by QR projection. All 954,000 within-cell score entries across the six panel/property pairs match within 1.11e−11 (numeric ≤1.85e−13, raw language ≤1.73e−13). All 186 tails and decisions checked agree exactly, including the paired dictionary contrasts. All 24 live/mass/atlas/count neighbor means agree within 1e−12. The two partial positives stay on different properties and neither direct chain passes. I checked row identity, bands, values, disjointness and permutation validity but did not regenerate original measurements, tokenization, dictionaries or random draws. No production scoring code used.

**PRELIMINARY / EXPLORATORY** · The bare-number sensitivity was added after readout and lies outside that independent check. Two clean builds matched byte for byte. Stripping the fixed prefixes and unit suffixes directly from the 1,824 archived sentences, retokenizing those spans and counting their weighted tokens reproduced the control inputs within 3.34e−16.
