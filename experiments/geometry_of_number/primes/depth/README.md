# The shortest guaranteed search

## Story Emerging from the Data

Can a clever follow-up or a wider choice of products shorten the longest search? **Neither helped in the hardest case.** Waiting for a reply settled more tables early, but a table with no squares could still look exactly like a table with hidden doubles. For a guarantee, choose distinct candidate ingredients in advance and ask for their squares.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P6.** [Lock protocol](PROTOCOL.md) · [Cold review](REVIEW.md) · [Independent audit](POST_RUN_REVIEW.md) · [Interactive groups](../../../../results/geometry_of_number/primes/depth/paths.html) · [Exact scores](../../../../results/geometry_of_number/primes/depth/run/report.json) · [Replay](REPLAY.md).

**Minimum worst-case cost is 3 questions** for all 4 combinations of square-only or arbitrary products and fixed or adaptive planning. The guarantee includes binary and every packed inventory. PASS for necessity, sufficiency and early feedback gain. HONEST NULL for saving a worst-case question through feedback or general products.

### What remains unresolved

**PRELIMINARY / EXPLORATORY.** Both menus give the same optima. The two objectives were optimized separately, and the explicit plans below attain both simultaneously. All 24 orders of the singleton labels gave these sizes. Each unidentified world is an abstention. No false commitment occurred.

| Budget | Smallest worst group, either plan | Fixed identified / 13 | Adaptive identified / 13 | Unresolved group sizes, fixed | Unresolved group sizes, adaptive |
|---:|---:|---:|---:|---|---|
| 0 | 13 | 0 | 0 | 13 | 13 |
| 1 | 7 | 0 | 0 | 7, 2, 2, 2 | 7, 2, 2, 2 |
| 2 | 3 | 6 | 8 | 3, 2, 2 | 3, 2 |
| 3 | 1 | 13 | 13 | None | None |

For example, the [first recorded order](../../../../results/geometry_of_number/primes/depth/run/worlds.json.gz) is slots 3, 4, 7, 8. After 2 questions the fixed plan leaves candidate groups {0,11,12}, {1,2} and {7,8} in the raw candidate numbering. Adaptation separates {1,2}. Both plans still have {0,11,12} after two misses. The square of slot 7 is absent for binary candidate 0, returns slot 3 for candidate 11 and slot 4 for candidate 12. These slot labels have no numerical meaning.

**All reachable unresolved sets.** An individual adaptive path can be asked as a fixed list, so the collections of possible single groups coincide for those planning modes. Whole decision trees can still differ. At budgets 0, 1, 2, 3 the numbers of distinct nonsingleton groups reachable with at most that many questions were 1, 29, 62, 78 for squares and 1, 53, 503, 1,648 for products. Every square group appears in the product collection. These counts include unhelpful questions and early stopping. They do not describe errors or groups left by the optimal plans. The [report](../../../../results/geometry_of_number/primes/depth/run/report.json) lists the exact memberships as bit masks and their differences.

### Strategy and lower bound

**ALGEBRAIC IDENTITY · Under the [R-P4 promise](../square/README.md).** The visible rows express all 15 sites as the nonempty subsets of 4 symbols that never appear as results. Call them A, B, C, D in any order. In the binary table each is an independent unit. In packed tables two are units (low digits), and the others are their matched doubles (high digits). There are 6 choices of lows and 2 matchings per choice. The result label or certified absence comes from the entire bounded box. A missing visible row supplies no such certificate.

**Fixed upper bound.** Ask for the squares of A, B and C. If all 3 are absent, the table is binary. If 2 hit, they name both doubles. If only 1 hits, D is the other unit. Its double is the remaining unmatched high. Now add the singleton vectors in each visible subset to reconstruct every row. **Adaptive upper bound.** Ask A, then the first unused singleton other than its returned double, then the first remaining unused singleton. These are still 3 distinct squares, so the same decoding works.

**Lower bound even for adaptive products.** Follow the replies binary would give. Disjoint supports always return their union in every table. For each overlapping query mark one site in the intersection. With ≤2 queries there are at most 2 marked sites. Make them highs, filling out the high pair as necessary. Repeating any high overflows its coordinate, so both matchings of the remaining lows reproduce all the binary replies. The same earlier answers force the same follow-ups. Thus at least 3 candidates survive, even with arbitrary products. With just 1 question there are at least 3 choices of high pair and 2 matchings each, plus binary. This proves the worst sizes in the table together with the strategies.

**Why more products cannot improve either optimum.** For a nonempty intersection I of the operands' supports, ask for the square of the site I. The rest R is the symmetric difference. If the square is absent the product is absent by nonnegativity. Otherwise the square gives the high partners of I. Overlap with R overflows a coordinate. If disjoint, the union of those partners with R gives the answer. This simulation needs at most one square per product and its question can be fixed in advance. It was checked on all 120 × 13 replies. The search also evaluated the products directly. Extra questions can create different ambiguous groups by discarding distinctions a square would reveal.

### Verification and limits

**PRELIMINARY / EXPLORATORY.** One fresh anonymous permutation (seed 618000) of the 21-row source 317300. The same finite arithmetic and 13 keys are reused deliberately. All 13 complete answer signatures were distinct in each menu. We checked the entire count matrix up to one common coordinate permutation. Fixed search retained one realizing list per distinct partition. Adaptive search computed the best continuation within each reply group. No assumptions about response probabilities or independence. Results require the promised boxes and exact replies including result identities. This is discrete identifiability with equal lookup costs. It makes no claim about planning time, the living dynamics, integer prime distribution or RH.

All 5 development tests passed in ordinary and optimized Python. The [run](../../../../results/geometry_of_number/primes/depth/run-run.json) took 0.352 s with 40,861,696 bytes peak RSS. The [optimized replay](../../../../results/geometry_of_number/primes/depth/run-replay.json) took 0.493 s with 40,960,000 bytes peak RSS. All 4 deterministic files matched byte for byte including the manifest. The [independent reconstruction](independent.py) used the [prior independent auditor](../square/independent.py) to enumerate starting vectors from visible facts. Direct combinations reproduced every fixed partition. A bottom-up search matched all 195 square and 2,230 unrestricted adaptive states, including budgets, all unresolved sets and strategy outcomes. The checker passed both Python modes.

- [Clean lock](../../../../results/geometry_of_number/primes/depth/run/lock.json) `a6a105d55d9997f316820e93c3ef68a3a0d92d73` · Pre-run bundle SHA-256 `0eea670aa859129dc926b6c4154c7393e878c1fe75a7da2ed699a464dea9140c`
- Raw commit `d0f787532803c6f6907cecdd0f4e24f7d99bf93d` · [Manifest](../../../../results/geometry_of_number/primes/depth/run/receipts.sha256) SHA-256 `0f5038735c8132bcf13f7724eb1c9f05e9073fdf3b121ad09d6f7399c0d66014`
- [Report JSON](../../../../results/geometry_of_number/primes/depth/run/report.json) SHA-256 `9661e7884b10e96fa1116beee480f6e9e32cafdd1acefb923c1774a3eac5dd2b`
- [Results checksums](../../../../results/geometry_of_number/primes/depth/SHA256SUMS) SHA-256 `ce1d7ea99911ab4c6c8abad8b23a17491104a075ed4cbaa6f9e93f2aace535c4`
