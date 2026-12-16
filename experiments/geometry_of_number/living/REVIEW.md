# Review of the arithmetic lattice study

## Story Emerging from the Data

The comparison needed to count every equally close example. A development case showed that ordinary rounding could give some examples an extra vote. We restored the missed ties before locking the study. The independent reviewer found no blocking problem with the proposed physics or the hidden questions.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R1 pre-run, cold-start independent Codex referee, verbatim final response**

> The study can test whether a small disturbance reveals a hidden product. The design passed review. Matching the total pull lets the researchers check whether changing the connections simply changes the timing. Before running, I recommend correcting a rounding issue that can exclude equally close examples from a comparison.
>
> ## Technical Details & Receipts
>
> **R1 — PASS with one P2 note.** No blocking defect in the dynamics, scoring, controls or held-out splits. All 21 development tests passed in ordinary and optimized Python. No assessment fixtures or seeds were run.
>
> In `worlds.py:99`, include boundary ties with `distances <= radius[:, None] + 1e-12`. On development seed `43`, query index `5`, neighbors `18` and `24` are mathematically tied with the fifth neighbor at `log(2)`, yet floating-point rounding excludes them. Document the tolerance and retain this case as a regression test. Run the clean archive with Python’s `-B` flag to keep bytecode files out of the source inventory.

**PRELIMINARY / EXPLORATORY · Author disposition.** Applied the specified role-distance tolerance. The dev fixture now retains all eight votes and both execution modes pass 22 tests. The first development test invocation used unittest discovery on namespace directories and failed to import. Explicit module invocation fixed that issue. An earlier development check expected all identity-response queries to tie. Six of seven tied on the development box. The square has a unique incorrect winner at the kicked site. The corrected test distinguishes the instantaneous identity response from the pre-kick silent picture. No study arms were run during development.
