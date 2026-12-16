# Independent rescoring

The experiment asked whether a paired touch reveals the built-in rule and whether changing connections remember an earlier touch. Both tests passed, with a caveat. Fixed connections worked equally well for simultaneous touches, while delayed retrieval depended on the pattern of changed strengths. One rule missed half its edited entries in a single direction. Next, test why reversing the touches changes those answers.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · Independent post-run PASS.** No P0/P1 defects or timing or truth leakage found. Source `8d6fb93`, receipts `c62b11a`. Verified source and panel hashes. Independently recomputed scores, edited-cell masks, controls, and instrument checks from all four NPZs. No dynamics rerun. Timings cover whole invocations. Timing files alone cannot establish replay identity.

Only order 16 adds structures. Both order-8 relabelings verified. Joint recovery was 105/105 at order 16 for every rule and strength mode. Reset and natural reads on `two` scored 202/210, edited 8/16, versus `closed` 210/210, edited 24/24. Shuffle scored 10/210 each. Uniform, residual-only and fixed controls tied throughout both cases. Donor and restoration checks passed. `closed` had 768 associativity failures. All eight `two` misses occurred when the earlier operand failed to undo the edited product. This is exhaustive wired retrieval, with no generalization claim.

---

**Owner note.** The independent review is reproduced verbatim above. The operator compared all scientific files from both executions byte for byte. The later division-error analysis is a separate descriptive observation.
