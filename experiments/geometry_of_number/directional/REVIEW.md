# Independent review before locking

We matched an earlier turn to the same turn left alone, then repeated the measurement using smaller time steps. The reviewer caught a missing comparison in that last check. The corrected design applies it to both kinds of histories.

## Technical Details & Receipts

**HYPOTHESIS · R-U6.** The two independent referee messages below are verbatim, from one cold-start referee. See also the [separate mathematical review](../directional_proof/REVIEW.md).

### Initial review

> The study can separate fading from disturbance by matching each turn’s age in the solitary controls. I found one gap in the promised numerical check. The finer simulation saves those solitary states, but the current reader checks agreement only on the combined histories. Include solitary readings in the refinement comparison before locking, or explicitly verify them from saved states.
>
> Technical Details & Receipts
>
> PROTOCOL.md lines 17, 23 apply stability to the primary gate, which includes both solitary readings. study.py lines 115–128 produce early and late only for live. score.py lines 59–61, 129–137 compare fine vs live for combined only. This is an actual check omission, with no evidence yet of an actual flipped decision. A fine isolated arm using K[data['solo']] on both cues plus the matching clean, margin and velocity checks would close it.

### Verification of the fix

> The design can distinguish a fading turn from one disrupted by a later write. The revised checks cover the solitary records as well as the paired writes, so either can now withhold a pass if the answer changes under finer simulation. The review passes and the study can be locked. A positive outcome would establish readability under the specified sensor errors on the supplied table.
>
> ## Technical Details & Receipts
>
> **HYPOTHESIS · R-U6 pre-run review. R1 finding resolved, R2 PASS, 0 outstanding P0/P1.** In `study.py` lines 116–117 each fine solitary snapshot comes from its own slot, triangle and sign. `score.py` lines 59–63 and 130–139 check the velocity discrepancy, clean choice and strict primary classification against the corresponding coarse results. `test_study.py` lines 52–54 exercise this path. I found no other substantive issue with the inherited dynamics, age matching, mirrored or fixed controls, cue-only reader, error bounds, shared noise, summary recomputation or archive lock. Use `-B` for a clean archive. No assessment simulation was run in this review.
