# Pre-run review of matched tables

The smaller tables check that renaming symbols preserves the result. They do not count as independent new mathematical structures. The review also found a count that included questions outside the scoring rule. We corrected both issues before the assessment.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R1 independent review, verbatim**

> The smaller double exchange is also a renamed development rule. Renaming the symbols changes the addresses but leaves the underlying interactions intact. Keep both smaller cases as symmetry checks and reserve fresh structural evidence for the larger ones.
>
> ## Technical Details & Receipts
>
> P1 scope clarification in PROTOCOL.md. At n=8 the permutation (1 3)(5 7) composed after (3 7) carries `trade` to `two`. The first applied swap toggles all three block exchanges, leaving AC and BC, then the linear XOR automorphism swaps A,C, giving AC and AB. P2 in probe.py:156, intersect changed[a,b] with mask for memory. Cyclic changed diagonals are ineligible yet currently counted.

**PRELIMINARY / EXPLORATORY · R2 verification by the same reviewer, verbatim**

> The proposed test can distinguish immediate interaction from a trace left in changing connections. The review passed after clarifying which rules are genuinely new and fixing the count of eligible questions. Both smaller rules reproduce familiar interactions under renamed symbols. Proceed with the locked run and use the larger rules for fresh evidence.
>
> ## Technical Details & Receipts
>
> **PRELIMINARY / EXPLORATORY · R2 PASS.** No remaining P0/P1 findings. Verified the order-8 `trade` → `two` permutation and both symmetry regressions. `probe.py` now intersects changed cells with eligible queries, excluding cyclic diagonals. All 10 development tests passed under `python -B`. No assessment seeds or fresh dynamics were run. The continuous law, clone isolation, controls, scoring and separation of instantaneous versus finite responses match the protocol. Supplemental Lean work was outside scope.

**Owner disposition.** Both findings fixed and covered by tests. The 10 tests also passed under optimized Python. The [protocol](PROTOCOL.md) records the four development operations and the two structurally new cases at n = 16.
