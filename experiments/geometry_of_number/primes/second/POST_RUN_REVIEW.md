# Independent reconstruction of both query strategies

The question was whether waiting for the first reply could help recover more complete inventories without making mistakes. It did. A reply can reveal a double whose own square is already known to be absent, so asking about it wastes the follow-up. Simply skipping that double matched exhaustive planning. The next question is whether the advantage survives when a reply says only that a square exists and leaves its identity hidden.

## Technical Details & Receipts

**PASS · Independent R-P5 post-run audit.** No scientific discrepancies found.

- Verified source lock `0c166dc57b80831de0155eff80f460812eb30586`, raw commit `95a786af0680f8225c4bdbf9ebacea5de36e0062`, bundle SHA-256 `012ba3c215766db227a570b30685205d2a3abac53537e6b351955b40eea1f8a5` and manifest SHA-256 `c1ca4932977a74d92a6efb589e7e70be7c511ea83ead0ba72f0a3652d8f16828`.
- Used the hash-bound independent R-P4 reconstruction to enumerate admissible starting vectors from visible equations. All 13 candidate inventories per view, source permutations, seed and fingerprint splits, 2-query costs, replies, retained candidates, commitments and abstentions matched. Whole inventories were compared under a single common column permutation.
- Enumerated all 154,910 deterministic adaptive trees per view, including 210 fixed ordered pairs. The inventory, generator-set and family optima respectively had 768, 1,536 and 32,928 maximizing trees. All action values and tied choices matched.
- All 9 policy lotteries and semantic outputs agreed after undoing relabelings. All 49,140 assessment transcripts yielded zero wrong commitments. Exact summaries matched for all 18 views, the 16 masked views and the 2 symmetric views separately. The practice tree was excluded.
- **Inventory gain PASS.** Packed recovery rose from 1/2 to 2/3, gaining 1/6 on each of 216 packed view-key cases under the specified lotteries. Binary remained unresolved on every branch. Balanced recovery rose from 1/4 to 1/3.
- **Units gain PASS** at 6/12 versus 8/12 packed. **Family gain HONEST NULL** at 10/12 for both. **Beats skip HONEST NULL** at 8/12 for both.
- The independent checker passed ordinary and optimized Python without production imports. Its SHA-256 is `ce82b948d4b3587543095f334cca5f4cdcea4960155082926b46e3035c47f930`.

These bounds depend on the promised finite inventories and exact replies with hit identities. Planning time was unmatched. Relabeled views share arithmetic and supply no independent population evidence.

---

**PRELIMINARY / EXPLORATORY · Author disposition.** The fresh native referee's final report appears verbatim above. I ran the [independent reconstruction](independent.py) in both Python modes and verified the [replay](REPLAY.md). No further experiment was started.
