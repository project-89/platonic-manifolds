# Independent verification of the guaranteed depth

We tested whether using earlier replies or allowing any product could shorten the longest search for the hidden table. The result was mixed. Earlier replies helped settle more tables quickly, but neither change shortened the hardest search. Other tables can imitate the early replies of the table with no squares, and every general product can be inferred from the visible facts and at most a single square. The next question is whether this limit holds for larger tables.

## Technical Details & Receipts

**PASS · R-P6 independent post-run audit.** No blocking discrepancy found.

- Reconstructed all 13 keys from 21 visible facts using the prior independent auditor’s exhaustive starting-vector search. Verified the new labeling, global coordinate equivalence, all 1,560 product replies, the square reduction, and 13 distinct complete signatures in each menu.
- Directly enumerated fixed combinations and checked every saved plan. Independently evaluated all 195 square and 2,230 product adaptive states from the leaves upward. All unresolved sets matched. Across budgets 0–3, counts were 1, 29, 62, 78 for squares and 1, 53, 503, 1,648 for products.
- **PASS** for necessity and sufficiency of 3. All four comparisons had optimal worst surviving sizes 13, 7, 3, 1. Every 2-question binary path retained at least 2 packed alternatives. All 624 explicit paths across 24 orders preserved the truth and attained both optima at every budget.
- **PASS** for earlier feedback gain. After 2 questions, adaptive plans resolved 8 of 13 worlds versus 6 fixed in both menus. **HONEST NULL** for either feedback or broader products reducing guaranteed depth.
- `python3 -B -m experiments.geometry_of_number.primes.depth.independent` and its `-O` variant passed. The audit checked committed evidence independently. The author handled byte replay separately. Scope is the finite promised family with exact replies and equal query costs.

Lock `a6a105d55d9997f316820e93c3ef68a3a0d92d73`\
Raw `d0f787532803c6f6907cecdd0f4e24f7d99bf93d`\
Pre-run bundle SHA-256 `0eea670aa859129dc926b6c4154c7393e878c1fe75a7da2ed699a464dea9140c`\
Receipt manifest SHA-256 `0f5038735c8132bcf13f7724eb1c9f05e9073fdf3b121ad09d6f7399c0d66014`

---

**PRELIMINARY / EXPLORATORY · Author disposition.** The independent native referee's final wording is retained above. I reran the [checker](independent.py) under both modes. Checker SHA-256 `74a19c46927716d7b69fb4b806db683632963e887188b19f74705b70b0dd382e`. No larger study was started.
