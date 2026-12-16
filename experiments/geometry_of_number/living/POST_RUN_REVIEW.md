# Independent check after the run

Dense tables passed the hidden-choice test. Their visible equations already determined every answer, and fixed connections given the same total pull made identical choices. Sparse tables left more ambiguity and missed some answers the equations did determine. Free starts often ended with indistinguishable choices, and counting alone solves the missing square. The next test should isolate an advantage that changes in speed cannot explain.

### Technical Details & Receipts

**PRELIMINARY / EXPLORATORY. No blocking scientific defect found.** I verified the raw checksums, rebuilt all 24 masks, checked hidden-pair separation and shuffle constraints, and independently rescored the saved arrays without new simulations.

| Outcome | Smaller box | Larger box |
|---|---:|---:|
| Dense live, fixed, stronger fixed, equal-pull, analytic, forced | 144/144 | 192/192 |
| Dense role, shuffled, cosine hits | 15, 5, 0 | 11, 13, 0 |
| Sparse live, equal-pull, analytic | 40/144 | 47/192 |
| Sparse fixed, stronger fixed, forced hits | 27, 45, 63 | 27, 52, 102 |

Live, equal-pull and analytic decisions matched at every checkpoint. The maximum live versus equal-pull response difference was `3.58e−8`. The sole sparse hit without a forced solution was `probe_94105_31`, zero-based query `30`. The correct candidate also ranked nearest under the static projector, with nonzero residual `0.37257`.

Free-start live hits were `33, 44, 20` of `64` for periods `3, 5, 6`. Both fixed arms scored `35, 50, 19`. Counting solved all three distinct questions. Repeated starts and overlapping masks support descriptive conclusions only.

---

**Owner's note.** The text above the divider is the independent reviewer's final report, verbatim, for raw commit `600a10479e7b4716597d8ee58977498957fd306e`. The subsequent weakest-bond breakdown is an author diagnostic outside this review. The [replay](REPLAY.md) tests deterministic reproducibility separately.
