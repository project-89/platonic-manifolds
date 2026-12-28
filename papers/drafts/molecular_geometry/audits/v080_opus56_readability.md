# Opus 5.6 Editorial & Readability Review — Preprint v0.8.0 (`claude-opus-5-6`)

- **Reviewer:** Claude Opus 5.6 (`effort: "high"`, cold-start read-only editorial review)
- **Thread:** `[Opus 5.6 Editorial \& Readability Review: Preprint v0.8.0](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Adfbada1e-8e66-4fda-8afc-1771cc62927c%3Adelegate-task%3Apaper-mwn-v080-readability-opus56)`
- **Verdict:** No structural blockers, no new experiments needed; 7 P1 + P2 editorial, figure/table legibility, and formatting improvements recommended — all applied before commit.

## Point-by-Point Disposition

| Priority | Finding | Resolution in v0.8.0 |
|---|---|---|
| `P1-1` | Abstract was 2,895 chars (exceeds arXiv's 1,920-char limit) and dense with undefined terms | Rewrote Abstract to `< 1,900` chars (zero undefined jargon, mentions OLMo `raw_lp` drop, 13B/14B isomer prose failure, `Desc15D` win, and query-time adaptation parity); mirrored identically in `paper.json`. |
| `P1-2` | Five wording precisions (OLMo `raw_lp` dip beside `60.4%`, soften "decouples" -> "begins to separate", "becomes strongly positive" for clause routing, no "matches ridge" equivalence, "reaches 32.5%" vs "preserves 32.5%") | All 5 applied across Abstract, Sections 7–8, captions, and `README.md`. |
| `P1-3` | Undefined/colliding gate codes (`B1/B2` had 3 meanings; `A1–A4_fg`, `B1–B3_fg`) | Replaced with plain-English test names in Sections 6–8, added gate-code key in Appendix B, relettered Figure 9 panels `A–D`. |
| `P1-4` | Restructure Section 7 into plain-English subsections; move preflight wall out of opener | Split into Subsections `7.1–7.4`; moved preflight/provenance mechanics to new Appendix C. |
| `P1-5` | Restructure Section 8 into plain-English subsections; move Frobenius/clip/sign counts to appendix | Split into Subsections `8.1–8.4`; moved orthogonality/clip/sign/supplementary metrics to Appendix C. |
| `P1-6` | Illegible ~4–6 pt printed type in Figures 9–10 and Tables 4–5 | Redrew Figs 9 & 10 at 2-row `~7.8 in` width (~8 pt printed labels, distinct panel palettes, all 7 Part 2 arms plotted); split Table 4 into Tables 4–5 and Table 5 into Tables 6–7 (~9 pt natural type, no `resizebox` crushing). |
| `P1-7` | Limitations was a single 245-word sentence | Converted into a 7-item numbered list with bold lead-ins, putting `raw_lp`, `Desc15D`, and prose failures first and numerical tolerances last. |
| `P2` | Contributions bullets in Sec 1; unified `prior_cal` & "spherical settling"; clarify `ZeroNN`, `L75`, Stiefel, property-label-free, 6 pairs; remove internal process jargon (`0 P0`, `Astra-verified`, `LIVE_WIN`, `crown-jewel`, `literally doubled`, `!`); reconcile study counts (`6` / `8`); add `caption` skip, `placeins` `\FloatBarrier`, `pdftitle`/`pdfauthor`, drop version from author block | All P2 polish items applied cleanly across `main.tex` and `paper.json`. |
