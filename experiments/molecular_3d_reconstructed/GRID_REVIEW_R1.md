## Story Emerging from the Data

The question is whether a molecule keeps the same neighbors when we space observations farther apart. The design passes review and is ready to run. It keeps the forecast destination fixed, uses only the observed past to build each case, and separately checks what happens when the window for measuring motion stays fixed. Run the comparison and report neighborhood stability separately from forecast accuracy.

## Technical Details & Receipts

**R1 pre-run verdict — PASS.** No reachable P0 or P1 findings. The hypothesis remains untested. The evidence ceiling is **PRELIMINARY / EXPLORATORY** because the archived paths were previously examined.

I checked preregistration `c4f4849`, the prospective implementation and its imported routines. All 64 manifest digests matched. All 8 synthetic tests passed under optimized Python with single-threaded BLAS. I computed no real-row features or scores.

The directed prefixes preserve endpoint initialization and exclude outgoing observations. The reference-only scales, independent insertions, crossed queries, matched labels, equal-path scoring, overlap thresholds and separate force vetoes follow the plan. Fixed-window comparisons isolate changes in carried coupling. The primary comparison also changes the motion window.

**P2 — Replay order.** `grid_atlas.measure` reverses each seed group internally but always runs the primary group first. Reverse the combined fit list for a literal reversal of all 17 solves, or describe replay as reversed within each seed.
