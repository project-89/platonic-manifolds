# Independent rescore of the square replies

Can choosing which symbol to square reveal the hidden table more often than guessing? The answer was mixed. Choosing among symbols that never appear as products beat random guessing and matched the more elaborate search. A returned square rules out the binary table, but a missing square still fits either table. If the goal is to identify all the ingredients, ask about a product of candidate ingredients instead.

## Technical Details & Receipts

**R-P4 independent post-run review — PASS.** No scientific blocker found. The independent checker passed in ordinary and optimized Python without importing production code.

- Exhaustive subset-sum reconstruction recovered 1 binary and 12 packed inventories per view up to axis exchange. I verified the relabelings, hidden keys, individual replies, decisions, lottery weights, costs and all reported aggregates across 18 views, 234 worlds and 3,744 branches. The development tree was excluded.
- **Target vs random — PASS.** Packed coverage was 1/2 targeted, 1/5 uniform and 238/675 by operand occurrence. Equal-family coverage was 1/4 targeted versus 1/10 uniform. No certificate errors occurred.
- **Better than simple, both families and target recovers set — HONEST NULL.** Nonoutput matched target exactly. Frequency tied its mean but fell to 0 in the worst fixed case. Binary coverage was 0. Pair queries attained 1/6 packed exact-set coverage. No reply uniquely identified the inventory.
- The 1/2 packed family bound follows because each possible question hits at most 6 of 12 packings and every miss remains ambiguous. Uniform singleton selection attains that bound for every packing. These conclusions depend on the promised boxes, visible decompositions and authoritative replies. Costs match oracle calls only. Repeated views are dependent.
- Source `8f06aff352e7984ec847a22bc08226bf7d616065` · Raw `0b13d25e9d819db00c212ef2c419ae9b3fd7e5b1` · Verified manifest SHA-256 `356421b5446e2022dc4b6fbc22658bd408ab57bedc3a37f0b22fafb4f69971fe`.

---

**PRELIMINARY / EXPLORATORY · Author follow-up.** The independent native referee's final response appears verbatim above. I ran the [separate checker](independent.py) in ordinary and optimized Python. Both reproduced the [locked results](../../../../results/geometry_of_number/primes/square/run/report.json). Checker SHA-256 `bbc09a7519a2ac5d2ddb8b45997abbe095897f207803a1f49ed0bf6df0510b0a`.
