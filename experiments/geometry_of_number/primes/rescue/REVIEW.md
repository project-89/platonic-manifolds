# Cold review of the rescue comparison

The study asks whether checking visible multiplication clues can safely recover answers the reader declined to give. The design passes review. The check can reject a guess that contradicts a clue, while the paired examples show how different hidden answers can agree with every clue. Lock the design and run the planned comparison, keeping newly introduced errors separate from errors the reader already made.

## Technical Details & Receipts

**R-P3 pre-run R1 verdict — PASS.** No reachable P0/P1 findings. No required changes.

- The living flow, frozen controls, equal-pull comparison, visible projector and shared noise match the protocol. Neither hidden products nor either scoring key enters prediction.
- The twins share 21 products and one set of readings. Their visible nullity is 4 by induction on support size. Packing preserves visible addition while changing the generator set. The scorer keeps the keys separate.
- Guarded rows agree with the rounded proposal wherever issued. Rescue preserves them, so differences in wrong counts measure newly introduced errors. The scorer uses one global column alignment and counts partial tables as abstentions while retaining issued rows.
- Source binding, split checks, raw rescoring and byte replay are in place. Prior sources match `6c2020505272b2248971c1d1f05376e9bf7015f6`. All 7 development tests passed under both ordinary and optimized Python. No assessment panel or driver was run.

**P2 reporting note.** Label the all-strata and visible-veto decisions as living-arm results. The other arms are comparisons, and their errors remain visible in the summaries.

---

**PRELIMINARY / EXPLORATORY · Author disposition.** The preceding text is the fresh native referee's final response verbatim. Accepted the reporting note. No changes to the reviewed code or thresholds. Only hand examples and the disjoint development fixture were run before lock.
