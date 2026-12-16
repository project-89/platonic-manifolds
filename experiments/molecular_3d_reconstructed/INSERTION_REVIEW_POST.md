## Story Emerging from the Data

We asked whether pushing arrivals away from crowded directions makes their neighbors misleading before their connections change. The test passed. Most of the extra error appeared during placement, and later adjustments widened the gap on one path while narrowing it on the other. Shuffling the adjustments unexpectedly helped, partly by making forecasts smaller. The next test should check whether that benefit survives repeated shuffles and fresh paths.

## Technical Details & Receipts

**M3D-08 · PRELIMINARY / EXPLORATORY · PASS.** No reachable P0/P1 finding. Plan `07bf711`, implementation `46362c4`, receipts `0699886`. All locked input, source and `results/molecular_3d_reconstructed/insertion01/receipts.sha256` digests matched.

Independent recalculation from committed raw rows verified the disjoint held-out paths, exact predecessor anchors and endpoints, signed targets, path-specific normalization, equal averaging, uncapped votes, descending local costs, link updates, crossed controls and signed donor accounting.

- Primary force gap rose from 4.519172 to 4.721534. R3 rose from 5.478806 to 7.463295. R6 fell from 3.559539 to 1.979773. The first persistent half-gap crossing occurred at budget 11.
- Terminal placement contributed 3.434514 and link history 1.287020. R1 contributed 5.010047 on R3 and R5 contributed 2.312706 on R6, relative to zero change.
- The stronger shuffled control scored 1.211748 against zero-change 1.232218. R3 improved by 0.489008 while R6 worsened by 0.448067. The sensitivity map scored 6.033944 under that shuffle.
- The sensitivity force gap rose from 3.915709 to 4.924747. Primary energy reversed sign. The primary reference solve remained unconverged.

One permutation and previously exposed paths cannot establish general predictive benefit.
