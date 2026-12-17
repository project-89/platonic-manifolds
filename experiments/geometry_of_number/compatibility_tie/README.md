# Should the names of the symbols matter?

The previous test broke down when two sites appeared equally often. Exchanging their anonymous names could change what the reader believed was possible. Can the groups themselves resolve that tie?

**On every fresh tie we tested, one choice led to contradictory readings while the other stayed consistent.** Following the consistent choice let the reader answer correctly in both worlds under either naming. The reader used only the relationships it had seen to choose between the two maps.

This gives us a way to diagnose some mistakes before seeing the answer. It leaves a harder question. What should the reader do when several maps are internally consistent and they disagree about the next answer?

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X2b PASS.** [Original failure](../compatibility/README.md) · [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Replay](REPLAY.md) · [Raw rows and scores](../../../results/geometry_of_number/compatibility_tie/run/report.json) · [Interactive comparison](../../../results/geometry_of_number/compatibility/comparison.html).

### A controlled exchange

**HYPOTHESIS.** Change only the order of the two tied addresses at the landmark boundary in A. Keep the B reader fixed. Apply the original observer to each naming. Undo the address exchange on axes and third-member values. Cross-check against direct substitution of the alternate landmark. Accept a map only if exactly one choice has zero contradictions. A contradiction occurs when paths from visible groups say that a symbol both separates and keeps together the same two points. Unknown or unresolved paired classifications fail.

**PROVEN (Lean 4) · Conditional.** With genuine landmarks and parity-preserving rows, [the path theorem](../cut_certificate/CutCertificate.lean) excludes contradictory readings. Contradictions therefore rule out a proposed landmark assignment under the parity premise. Absence of contradictions alone does not establish a correct assignment. Both choices could be consistent, or both could fail.

### Fresh stress sample

**PRELIMINARY / EXPLORATORY.** Selection used visible degrees alone. The first six qualifying masks occurred within 168 scanned. Each has exactly two candidates across ranks 9 and 10 in A and a strict gap in B. The named site with lower address wins under the original ranking. Each mask has 945 held questions for each direction of the rule change. Success requires a correct explicit decision in both worlds for the same pair.

| Fresh mask | Contradictions before / after exchange | Correct before / after exchange | Consistency check |
|---:|---:|---:|---:|
| 98305 | 381 / 0 | 0 / 1,890 | 1,890 |
| 98311 | 381 / 0 | 0 / 1,890 | 1,890 |
| 98314 | 0 / 381 | 1,890 / 0 | 1,890 |
| 98342 | 0 / 762 | 1,890 / 0 | 1,890 |
| 98354 | 0 / 381 | 1,890 / 0 | 1,890 |
| 98467 | 0 / 381 | 1,890 / 0 | 1,890 |

**PRELIMINARY / EXPLORATORY.** The original and exchanged namings scored 7,560 and 3,780 out of 11,340, respectively. Their equally weighted expectation was 5,670. The consistency rule gave 11,340/11,340 under either naming. Actual completion with illegal rejection also gave 11,340/11,340. The hidden keys confirmed each chosen set contained all 9 landmarks. These are repeated questions in a deliberately selected stress family. The comparison concerns this specific address exchange. It cannot establish unrestricted invariance, population accuracy or an advantage of moving bonds over the matched frozen and direct controls.

**PRELIMINARY / EXPLORATORY · Post hoc diagnosis kept separate.** On the original failed mask 98204, the unchanged reader reproduced both original A and B archives byte for byte. The alternate landmark reduced contradictions from 127 to 0 and raised joint correctness from 337/1,890 to 1,890/1,890. The old result remains a failure under the original protocol.

### Provenance

- Lock `9d6cb8944229c8d9d692a6a466daa500168f027e` · [bundle](../../../results/geometry_of_number/compatibility_tie/run/lock.json) SHA-256 `e0c05162e82d08a4d3b156e2d684abf744617cd8e9fc03dfb7d68c3ff1751f68`.
- Raw `cbc7f2a9cf78903bead6a281d6de06c6875881fd` · [manifest](../../../results/geometry_of_number/compatibility_tie/run/receipts.sha256) SHA-256 `9ca8619c297a682cc44643614ff274213956ae651a6a2dab2848fc9391989367`. All 35 run files matched the optimized replay.
- [Full archive](../../../results/geometry_of_number/compatibility_tie/SHA256SUMS) SHA-256 `3b2a48b762c33cea36f4baa275adbd06fa971d499bc6b4d8a402aa859d547ef2`.
