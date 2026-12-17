# Independent review of the extension

The extension asks whether the reader can still identify a guide’s preference when the clues are subtler. The design passes review. It uses fresh histories and gives the informed comparisons the weaker rule while keeping the blind reader’s decisions unchanged. Lock the extension separately and report its results alongside the original failure to beat counts.

## Technical Details & Receipts

**R-X7b pre-run review — PASS.** No blocking findings. Evidence tier remains **PRELIMINARY / EXPLORATORY**.

- Compared the working diff against `c122e217f87316c63b883c8fda78d175e6a77764`. Read-only review, no evaluation.
- Weak seeds `110101–110340` are disjoint from primary `109101–109460` and test fixtures. Each source gets 240 histories across 16 complete locus cycles.
- Generator, exact mixture, fixed preferences and independent true-source likelihood reconstruction all use base `1.5` under `--weak`. The default remains `4`.
- Blind plans precede benchmark generation and answer disclosure. Reader, control schedules, scoring, thresholds and refinement checks are unchanged. Use `--weak` for both creation and rescore.
