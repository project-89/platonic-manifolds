# Independent pre-run audit

The study asks whether changing bonds can remember missed opportunities well enough to guide a search. The design passes review, and the outcome remains open. The reader gets the same clues in both settings and commits to its questions before seeing any answers. The comparisons separate the usefulness of those clues from any advantage of changing the bonds. Proceed with the locked run and fresh replay.

## Technical Details & Receipts

**R-X6 R1 · HYPOTHESIS · PASS for execution.** No reachable P0/P1 defects found. No required fixes. Results remain **PRELIMINARY / EXPLORATORY**.

- `exception/reader.py:8–61` and `run.py:49–61` isolate reader inputs and fix all orders before opening answers. `score.py:19–39` independently reconstructs ordered sequence likelihoods, including the first draw. Uniform deletion odds are equal. The walk likelihood uses the correct pre-draw pool.
- `memory.py:11–72` implements symmetric cancellation, joint probe dynamics and capital accounting consistent with `living/flow.py`. The independent identical probes commute with permuting bonds. Inverse restoration is an implementation check, not independent evidence.
- `score.py:42–92` checks every possible deletion and the matched full table. The optimal bound and conditional averaging use the appropriate unit of observation. Report the supplied transition model and distinguish sampled ranks from conditional expectations.
- Off-grid `python3 -B -m unittest experiments.geometry_of_number.exception.test_study` passed both tests. No evaluation seeds or driver executed. Use `-B` for archived runs because source inventory checks count bytecode files. Protocol SHA-256 `ff65a5086a7ba9c6e502f6101934b7c374d45db3f16f0f589cc31f8bd52f5655`.
