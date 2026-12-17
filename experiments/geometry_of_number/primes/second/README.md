# When the first square changes the next question

## Story Emerging from the Data

Can we recover more complete inventories by waiting for the first reply before choosing the follow-up? **Yes, with no extra mistakes.** When a square names a double, asking about that double wastes the next question because its own square is already known to fall outside the table. Simply skip it and ask about another candidate. That rule matched exhaustive planning, although some replies still leave different inventories possible.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P5.** [Locked protocol](PROTOCOL.md) · [Cold review](REVIEW.md) · [Independent review](POST_RUN_REVIEW.md) · [Exact results](../../../../results/geometry_of_number/primes/second/run/report.json) · [Interactive comparison](../../../../results/geometry_of_number/primes/second/comparison.html) · [Replay](REPLAY.md).

### What changed

**PRELIMINARY / EXPLORATORY · Inventory gain PASS.** At the same cost of 2 exact square lookups, the best fixed questions certified 6/12 packed inventories. Choosing the follow-up after seeing the reply certified **8/12**. For every fixed packed key on every view, averaging over the strategies' tied choices gave the same gain of 1/6. Binary was always unresolved under both strategies. At equal family weights, complete recovery rose from **1/4 to 1/3**, leaving 2/3 unresolved under the adaptive strategy. There were zero wrong commitments at any endpoint in any policy.

| Strategy, packed cases | Complete inventory | Exact generator set | Family |
|---|---:|---:|---:|
| Best fixed pair for inventory | 1/2 | 1/2 | 5/6 |
| Best adaptive for inventory | 2/3 | 2/3 | 5/6 |
| Two random distinct nonoutputs, fixed | 1/2 | 1/2 | 5/6 |
| Skip the returned site | 2/3 | 2/3 | 5/6 |
| Random distinct symbols, fixed | 1/15 | 19/105 | 13/35 |

All rates include abstentions in the denominator. The remaining fraction in each cell was withheld. With no issued binary decisions, a conditional error rate there is undefined. Complete recovery requires every count at all 15 sites to match under a single coordinate permutation.

**Beats skip · HONEST NULL.** Choose uniformly among the 4 symbols never shown as product results. Then choose uniformly among the remaining candidates, excluding the first result if there was one. This simple selection rule needs no planning search. It still uses the same two-reply decoder. The fixed control differs only in having to choose the second site before seeing the result.

**Units gain PASS · Family gain HONEST NULL.** Optimizing each endpoint separately gave the same 6/12 versus 8/12 maxima for the generator set, and 10/12 for family under both designs. Their optimal strategies differ. Under uniform tie breaking, the adaptive generator-set optimizer identified only 7/12 complete inventories. The adaptive family optimizer identified 13/42. Some actions that achieve a secondary goal leave count assignments open.

### A specific redundant question

**PRELIMINARY / EXPLORATORY · Example from [view 518000](../../../../results/geometry_of_number/primes/second/run/518000.json.gz), first packed key.** Symbols 2, 3, 4 and 14 are the visible nonoutputs. These numbers are anonymous labels. The square of 2 returns 14. The two remaining inventories disagree on which of 3 and 4 is a generator.

- If the fixed pair happens to be 2 and 14, the square of 14 is certified absent. Both candidates predicted that answer.
- If the follow-up asks about 3, its certified absence fixes 4 as the other generator. The square of 4 must then be 3. This determines all counts.

These are alternative histories. Each uses just the first reply and one follow-up. A certified absence means the complete bounded table contains no result. A missing visible product supplies no such certificate.

### Why these limits are sharp

**ALGEBRAIC IDENTITY · Conditional on the [R-P4 promise](../square/README.md).** Visible decompositions identify every site with a nonempty subset of the 4 singleton symbols. In the binary table all singletons are units and no square exists. In a packed table 2 singletons are units (low digits), the others their doubles (high digits). There are 6 choices of lows and 2 matchings to the highs. Their supports determine the complete count matrix. A square exists just for a low singleton or the union of both lows. A hit returns its high partner or the union of the highs. The returned identity matters because both matchings on the same low pair have exactly the same pattern of square existence.

**Fixed pairs.** For distinct singleton questions A and B, both hit in 2 packed assignments and the returned labels determine which matching holds. If only A hits, a returned high outside the queried pair leaves B as the other high. The remaining low and its high partner are forced. That resolves 2 more assignments, plus 2 with the roles reversed. If A returns B, the orientation of the other two sites remains free. Two misses also leave ambiguity.

| Fixed questions | Unordered pairs | Packed assignments uniquely resolved per pair |
|---|---:|---:|
| Distinct singletons | 6 | 6 |
| A singleton and a two-site subset containing it | 12 | 4 |
| All other choices | 87 | 0 |

In the middle row, both queries hit for 2 assignments. The singleton result distinguishes their matchings. A singleton hit naming a high outside the subset together with a subset miss resolves 2 more. A disjoint pair cannot clarify a singleton hit. Two nonsingletons cannot distinguish matchings, and supports larger than 2 always miss. The counts sum to 105 pairs and explain the uniform baseline (6 × 6 + 12 × 4)/(105 × 12) = 1/15.

**Adaptive questions.** Ask about singleton A first. In the 6 hit cases, the result leaves a choice between the two orientations of the unmatched sites. Asking about either of them separates the candidates even if that question misses. After an A miss, a different singleton B resolves 2 additional cases by naming a high other than A. If B names A the other orientation is free. A two-site question after the miss cannot split matchings. This gives 6 + 2 = 8. Starting with a two-site support resolves at most 2 on a hit and 2 on a miss, by following with a constituent. A larger first support leaves only one useful question, insufficient to identify a full inventory.

For the **set** objective a two-site hit after A misses can certify both low slots in 2 cases even though both matchings survive. This ties the best singleton continuation for that branch. For **family**, along any two-miss path choose one singleton from each queried support to be high. At least 2 sites remain available as lows. Both matchings of that low pair and the binary key produce identical misses. Hence no binary decision is certain, and at most 10/12 packed assignments can be distinguished from binary. Two distinct singletons reach it.

The bound holds for randomized strategies because averaging cannot exceed the best deterministic value. The uniform simple strategies are symmetric across all 12 assignments, so they attain their mean on every packed key. Any deterministic tree still has a defeating key. The worst case including binary remains zero for both designs.

### Search, scope and custody

**PRELIMINARY / EXPLORATORY.** For each visible view the search compared all 210 ordered distinct pairs. It held the second choice constant across first replies for fixed questions and maximized separately within each reply for adaptive ones. There were 12 optimal ordered fixed pairs and 768 optimal deterministic adaptive trees for complete recovery. There are 4 first sites and 3 continuations on a miss. After a hit, either unmatched singleton or its product with the first singleton works. These 4 choices for each of 3 possible hit labels give 4 × 3 × 4³ = 768. Generator-set and family optima had 1,536 and 32,928 adaptive trees respectively. Only reachable replies count. A direct [post-run check](REPLAY.md) matched the fixed-pair census and adaptive bounds in every view.

We reused 8 masked sources from R-P3 and the symmetric source from R-P4 with 2 fresh anonymous permutations each. All policy choices and decisions agreed after undoing the permutations. The 18 views contain 18 binary and 216 packed worlds with **49,140 mutually exclusive two-query transcripts**. The development tree was separate. These finite alternatives share structure and give no independent-sample or population inference. The result requires the two-family promise, visible decompositions and reliable replies including hit labels. Planning time was not matched. This is discrete feedback in query selection. No new physical, learning, prime-distribution or RH claim follows.

All 8 development tests passed in both Python modes. The [ordinary run](../../../../results/geometry_of_number/primes/second/run-run.json) used 3.874 s and 76,955,648 bytes peak RSS. The [optimized replay](../../../../results/geometry_of_number/primes/second/run-replay.json) used 3.118 s and 79,380,480 bytes. All 22 deterministic files matched byte for byte, including the manifest. The [independent rescore](independent.py) rebuilt the hypotheses by exhaustive subset sums using the [previous independent checker](../square/independent.py). It evaluated every deterministic tree on reachable replies. Each view has 4 singleton starts with 4 replies, 6 pair starts with 2 replies, and 5 larger starts with 1 reply. With 14 choices after each reply, this gives 4 × 14⁴ + 6 × 14² + 5 × 14 = 154,910 trees. The independently rebuilt action values, decisions and complete report agreed in both Python modes.

- [Source lock](../../../../results/geometry_of_number/primes/second/run/lock.json) `0c166dc57b80831de0155eff80f460812eb30586` · Pre-run bundle SHA-256 `012ba3c215766db227a570b30685205d2a3abac53537e6b351955b40eea1f8a5`
- Raw commit `95a786af0680f8225c4bdbf9ebacea5de36e0062` · [Manifest](../../../../results/geometry_of_number/primes/second/run/receipts.sha256) SHA-256 `c1ca4932977a74d92a6efb589e7e70be7c511ea83ead0ba72f0a3652d8f16828`
- [Report](../../../../results/geometry_of_number/primes/second/run/report.json) SHA-256 `4157a9adcf6c94ba9bb2a6976052beffc0115420475537e3ad53c2ef8a7bf9cd`
- [Results checksums](../../../../results/geometry_of_number/primes/second/SHA256SUMS) SHA-256 `097ba2876d1a99b62a0472c5fcbb318eca5baca301eb7a26d1b0cfa9b2669fcc`
