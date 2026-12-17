# Two turns with the clock hidden

## Story Emerging from the Data

Could the size of a single reply reveal which way we turned the same clocks on each visit, even if we hid the time between visits? **Yes for the shorter waits we tested.** We used an old calibration and new places to write. When we waited longer, the second turn left a fainter mark. Eventually, turning the same way after a long wait could sound just like changing direction after a short wait.

Why would the newer event leave the weaker mark? The connections kept changing while every clock looked quiet. Just before the return visit, we shifted their overall strength while preserving the differences between them. With weaker connections the later turn won every clean conflict. With stronger connections the earlier turn won every clean conflict. Some victories were so narrow that the allowed reading error could reverse them.

The next question is whether an extra measurement can tell these histories apart. A finer estimate of elapsed time can help at the first difficult delay. At the longest delays even knowing the time leaves room for confusion.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U7.** [Protocol and amendment](PROTOCOL.md) · [Pre-run reviews](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Explore the replies](../../../results/geometry_of_number/turn_code/comparison.html) · [Full report](../../../results/geometry_of_number/turn_code/run/report.json) · [Replay](REPLAY.md).

### What the reader knew

**PRELIMINARY / EXPLORATORY.** We drove the same ordered triangle twice, with signs ++, +−, −+ or −−. After each write the clocks returned to identity by external reset. The directed strengths K kept evolving under CLR. A pair of probes at a supplied location gave a single signed transverse velocity at its known partner, divided by sin²(.2). The reader knew the frame and that both writes occurred. It saw only this scalar, without a time stamp. Three triangles supplied six unused cue sites, with previously encountered partner sites. These are symmetry checks on one order-16 XOR table. They support no population estimates.

**PRELIMINARY / EXPLORATORY.** We took the early-only and late-only positive amplitudes A = .00597404 and B = .00430284 from [R-U6](../directional/README.md) at zero gap. The nearest of ±A ± B gives the ordered signs. Robust means correct for every additive reading error up to .001 in either direction, with a further 10⁻¹² numerical guard. This is a worst-case test on the normalized reading only. The control with timing information uses extra solitary measurements at each schedule.

| Extra wait (w/16) | Fixed clean /12 | Fixed robust /12 | Timing-informed robust /12 |
|---:|---:|---:|---:|
| .25 | 12 | 12 | 12 |
| .75 | 12 | 12 | 12 |
| 1.5 | 12 | 12 | 12 |
| 3 | 12 | 6 | 12 |
| 6 | 6 | 6 | 0 |
| 12 | 6 | 0 | 0 |

**PRELIMINARY / EXPLORATORY · Interpolation PASS, extension and pooled gates HONEST NULL.** We required perfect robust recovery for each range. The shorter waits gave 36/36, the longer waits 12/36. Overall the fixed reader scored 60/72 clean and 48/72 robust, without ties. The timing-informed control scored 72/72 clean and 48/72 robust. At wait 6 the fixed rule always prefers opposing signs, protecting those cases at the expense of the others. Neither rule can protect all four labels there.

**PROVEN (Lean 4) · Conditional limit.** The [reader theorems](../turn_code_proof/README.md) give the exact open decision intervals and a constraint on every deterministic scalar reader. When error intervals for two different labels overlap and side information is identical, both can report the very same value. No rule can guarantee both labels from that observation.

**PRELIMINARY / EXPLORATORY · Witness.** At the same cue, +− after .25 gave .001969858 and ++ after 12 gave .001708650. Both can report .001839254 with absolute error about .000130604. Even within wait 6 or within wait 12, the smallest half-gaps (.000828767 and .000382360) fall below .001. This limits the instrument. It establishes neither erasure from the full state nor an error frequency.

### Changing the background

**PRELIMINARY / EXPLORATORY · Joint switch HONEST NULL.** At waits .25, 1.5 and 6 we forked each history and shifted all K values equally to mean .8 or 1.6 before the second write. We accounted for that external work and immediately resumed live evolution. The shift preserved directional differences at the fork. It could alter both subsequent retention and the new write. The late-only contrast grew by at least .00508999 in the weaker arm. On opposite writes, the reply followed the later turn in 18/18 clean weaker cases and the earlier one in 18/18 clean stronger cases. The stronger arm cleared the .001 requirement throughout. The weaker arm cleared it in only 6/18, with absolute replies .000941190, .000782366 and .002863657 by wait.

**PRELIMINARY / EXPLORATORY · Controls.** Adding the age-matched solitary responses gave the same fixed decisions on 72/72 natural histories. This leaves simple addition sufficient for those decisions. Copying just the sign scored 36/72. An ideal register given both signs scored 72/72. Frozen unit and double writers, mean-only and symmetrized reads gave zero within tolerance. Transposition reversed the signal. Equal synthetic gains cancel opposite turns exactly. The study establishes no advantage over explicit storage.

### Reproducibility

**PRELIMINARY / EXPLORATORY.** The [first run](../../../results/geometry_of_number/turn_code/aborted/STOP.md) stopped before scoring when the strength discrepancy at wait 12 exceeded 10⁻⁶. We doubled integration steps for that second slot at both resolutions and repeated the full experiment with unchanged criteria. All 29 unaffected NPZ files matched. Maximum final strength and normalized reply discrepancies across the rerun were 6.12 × 10⁻⁷ and 4.11 × 10⁻⁷. All 34 deterministic files matched the optimized replay byte for byte. The independent audit reconstructed every paired decision directly from the arrays.

- Stopped source `95ebe0a517db201644ff1827cbb11a068735c5c0` · archive commit `95574a53090a51f542244e25d19f092333cd2c4d`
- Amended lock `652241ba459890d4a00bf8b34c992d55e503dc53` · [Source bundle](../../../results/geometry_of_number/turn_code/run/lock.json) SHA-256 `b10d875dd252dc437ff18ed5463a9c32da9ca93bc57f633442c5ed882013981b`
- Raw commit `c50460a753ef7c82430644f5b502ccf4965416ca` · [Raw manifest](../../../results/geometry_of_number/turn_code/run/receipts.sha256) SHA-256 `f829c5d29a577d750171d6ad925cfd2a00f4c4de536dfc78d0afe68603a51316`
- [Results checksums](../../../results/geometry_of_number/turn_code/SHA256SUMS) SHA-256 `8368add07ac620e5885fd4debebe28b272ec35ef307bffcfcb60638e9c8492fe`
