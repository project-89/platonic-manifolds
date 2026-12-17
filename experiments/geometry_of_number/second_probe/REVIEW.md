# Independent pre-run review

The study asks whether measuring how strongly a clock pulls back can reveal both turns when repeating the original reading leaves them ambiguous. The design passes pre-run review. The new reading tracks connection strength as the lattice rests, while repetition can reproduce the same ambiguity under the allowed errors. Proceed to the locked run and report separately what the fixed reader recovers and what any reader could recover with hindsight.

## Technical Details & Receipts

**HYPOTHESIS · R-U8 · R1 PASS.** No reachable P0/P1 blockers. No second review needed. I ran only unit tests and made no edits.

- Verified the R-U7 manifest at `c50460a753ef7c82430644f5b502ccf4965416ca` and the calibration inputs. Only the designated positive early-only history supplies the six knots. Assessment waits exclude R-U6 and R-U7 schedules. Neither wait nor truth enters the primary reader.
- Checked the projected quaternion gradient, live bond update, reset and fork logic, both response formulas including repeated occurrences, frozen controls, replacement diagnostics and refinement checks.
- The strict rectangle margins, same-cue conflict graph, loop exclusion and maximum compatible subset implement the stated worst-case comparison. The primary gate requires strictly beating the repeat ceiling. The selected waits and symmetric cues support a finite-panel result only.
- All 12 R-U8 and inherited R-U7 unit tests passed under both ordinary and optimized Python. Use `-B` or `PYTHONDONTWRITEBYTECODE=1` for the archive lock. Reviewed protocol SHA-256 `c477c355302558a0c248a99feb4b6703a9cc00ef16d71561ccd513589abae15f`.
