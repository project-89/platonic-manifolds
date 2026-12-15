# M3D-05 · Verbatim independent post-run audit

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

Older coupling history changed forecasts without reliably improving them. Against the matched one-interval reset, live atlas loss increased from 2.23799 to 2.32237 for gradient-norm change and from 2.53410 to 2.54468 for energy change. Live won only one and two of five families, respectively. Its directional error worsened for gradient norm but improved for energy, where larger pair-mean error erased the gain.

I independently reconstructed signed next-step changes per absolute mass-weighted spacing from LP096 `g_norm` and `E`. Archived live weights reproduced both forecasts exactly. All five splits excluded whole families, including R3 with R6. I found no partner leakage. Incoming features matched, carried K agreed exactly with M3D-03, and independent last-interval integration agreed within 3 × 10⁻¹⁵.

K changed above 10⁻¹² on 139/240 rows. With references fixed, 108 gradient and 100 energy forecasts changed. Rebuilding references changed all 101 remaining rows, of which only 31 had exactly equal K. All paired losses, margins, counts and four HONEST NULL decisions reproduced. No votes capped. All 60 solves reached their step limit. These six exposed paths establish no generalization advantage.
