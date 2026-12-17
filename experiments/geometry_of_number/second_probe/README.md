# The second question can change what we remember

## Story Emerging from the Data

Could a different question tell us something that asking the original one again could never guarantee? **Yes, on this set of hidden delays.** We turned the same clocks on successive visits, brought the hands back to their starting positions, and asked which way each turn went. A reversal after a shorter rest could produce the same noisy reply as reinforcement after a longer rest. Feeling how strongly a clock pulled back separated these cases.

There is a catch. The new reader protected every possible turn at more delays. It protected exactly as many individual histories overall. It gained protection for some shorter waits and lost it for some longer ones. At the longest waits even the extra reading left room for confusion.

The extra reading appears to supply a useful clue about the background strength. Replacing it with the actual average strength gave the same decisions. The next test should vary how strongly the connections start, so that time and strength no longer move together in the same predictable way.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U8.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent audit](POST_RUN_REVIEW.md) · [Interactive comparison](../../../results/geometry_of_number/second_probe/comparison.html) · [All readings](../../../results/geometry_of_number/second_probe/run/report.json) · [Replay](REPLAY.md).

### What the reader received

**PRELIMINARY / EXPLORATORY.** Each trial began with exactly two signed writes at a known location on the same order-16 XOR table. The quaternion positions were reset after each write. The directed strengths evolved under CLR during the writes and rest. Each reader got two scalar measurements from copies of the final reset state. The repeat condition read the normalized signed transverse velocity y twice. The new probe paired y with a normalized restoring speed z from a single local pulse. Both used a fixed calibration from prior studies, without access to the delay. The new reader uses six earlier solitary histories and a piecewise linear cutoff T(z). It takes the sign of y for the first turn, with |y| above T predicting reinforcement. The repeat reader keeps the earlier constant cutoff. The comparison with an unrestricted repeat reader below removes that calibration advantage.

**PRELIMINARY / EXPLORATORY.** A complete delay requires both signs in order for all 4 histories at all 3 cues, for every possible normalized reading error in [−.001,.001] on each coordinate. These are symmetry checks with 14 fresh waits concentrated near the expected loss of precision. Neither measurement draws nor cues are independent random samples. Both instruments use two reads. Their impulse counts and external work differ. The log records both.

| Instrument | Clean correct /168 | Robust correct /168 | Complete delays /14 | Best possible complete delays /14 |
|---|---:|---:|---:|---:|
| Repeat, old cutoff | 114 | 102 | 3 | 6 |
| Second probe, fixed calibration | 168 | 102 | 7 | 9 |

**PRELIMINARY / EXPLORATORY · Primary PASS, full coverage HONEST NULL.** The calibrated pair covered 7 delays, strictly above the 6 possible with any single repeat rule on this panel. It protected all histories through the sampled wait 4.75. The 7th success was narrow, with minimum remaining y margin about .0000176. Both coordinates together permitted at most 9 complete waits. The two additional possible waits, 4.875 and 5, are calibration misses. At each of the last 5 waits, distinct labels at a single cue can give exactly the same noisy pair. No claim of erasure or of a universal critical time follows.

### A short check of the bound

**PROVEN (Lean 4) · Conditional theorem.** A [common reading](../second_probe_proof/README.md) exists exactly when both gaps are at most twice their respective error budgets. One possible common reading is the midpoint. Repetition under the same worst-case bound preserves that obstruction even if the observer repeats arbitrarily often. Independent random errors would pose a different question. On a family with no conflicting labels, an observer knowing the full family can return any compatible label. This is an existence result.

**PRELIMINARY / EXPLORATORY · Finite witnesses.** On the recorded y values the last 5 delays have internal conflicts. Of the remaining 9, the following 3 disjoint pairs of waits each conflict across different labels at the same address. At most one wait in each pair can be covered in full. This leaves at most 6. The first 6 are jointly feasible. With z included all 9 are jointly feasible. The actual rule was fixed before measuring them.

| Wait with +− | Wait with ++ | Possible common y | Row IDs in report |
|---:|---:|---:|---:|
| 2.25 | 4.75 | .004372388 | 25, 72 |
| 3.125 | 4.875 | .004368305 | 37, 84 |
| 4 | 5 | .004267712 | 49, 96 |

**PRELIMINARY / EXPLORATORY.** For example, +− at 3.125 and ++ at 4.75 can both report y ≈ .004419. Their z values are about 2.08351 and 2.36667. The second probe separates them easily. At 11.5, ++ and +− can both report (y,z) ≈ (.00145023, 3.03524028). See the stored full-precision midpoints.

### Controls that limit the conclusion

**PRELIMINARY / EXPLORATORY.** The new rule gained 42 robust histories and lost 42 versus the old rule. This is a change in which distinctions survive the error bound. No ties occurred. Matching the two instruments by absolute velocity error instead gave the same complete counts. Reassigning z from the opposite end of the ordered schedule list dropped complete coverage to 1/14. Replacing z with the true global mean, which the primary reader cannot access, preserved all clean and robust decisions. Substituting the sum of the separately written y signals with the same z also preserved them. A simple time-dependent calibration remains a plausible account.

**PRELIMINARY / EXPLORATORY.** Frozen writers at unit and double strength, pair averaging and uniform replacement gave no directional signal. Transposition flipped y and preserved z. The probes were order independent and left all saved strengths untouched. No comparison with an explicit register was won. We have no evidence here of a benefit specific to nonlinear interaction between memories.

### Reproduction

**PRELIMINARY / EXPLORATORY.** Both ordinary and optimized Python passed 17 tests. The doubled integration resolution changed final K, y and z by at most 7.98 × 10⁻⁸, 6.34 × 10⁻⁸ and 3.71 × 10⁻⁸. Decisions, robust flags and conflict edges were unchanged. All 38 deterministic files matched a fresh optimized replay byte for byte. The first results commit contains the measurements report and hashes. A follow-up adds all 35 NPZ files excluded by the default ignore rules. Use the latter commit for the full raw archive.

- Source `9cd0f8773e78cb7173ee159f7fdf126d1afc90b6` · [Bundle](../../../results/geometry_of_number/second_probe/run/lock.json) SHA-256 `40dbbec3767f939c70110c1422d7dbd9c4375a1cacd25cc544314d8002fdb77b`
- Report data `f428723102de64569449915ee2f742516d7811c7` · Complete raw `d4d7b70880013a407888a4c6350e59976c550c0a` · [Raw manifest](../../../results/geometry_of_number/second_probe/run/receipts.sha256) SHA-256 `2d1e627000beb0bf84cb5072b89b5d0f77b1368775f8062e5b187531549fa8d3`
- [Checksums with timing and figure](../../../results/geometry_of_number/second_probe/SHA256SUMS) SHA-256 `ded714abd051ae3572789862c2a87c008a298ea0ac1aead8b1bf4f0ef6bd9097`
