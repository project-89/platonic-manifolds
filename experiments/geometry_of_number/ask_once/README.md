# One question can settle a prediction while the world stays ambiguous

We gave a reader several possible rules that agreed with every group it had seen. They disagreed about a new group. We let the reader ask whether a different group was allowed. Could the response to a pulse tell it which question to ask?

The first test failed. Where the reader finished its map, it chose a decisive question every time. Elsewhere a single blank on the map stopped it asking anything. The examples already on the page suggested a way to fill those blanks. We tested that separately in [the follow-up](../ask_closure/README.md).

The useful question had an unexpected property. Everyone who accepted the target rejected the other group, and everyone who rejected the target accepted it. So either reply settled the prediction even though more than one rule remained possible. A question that divided the possibilities just as evenly along a different line was useless.

[Try both replies and reverse the question](../../../results/geometry_of_number/ask_once/comparison.html) in a worked example from the follow-up.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X3 · Both primary gates failed.** The [protocol](PROTOCOL.md) required at least 95% correct, no errors and at least 20 percentage points over random and popularity in each mask and setting. Seeds 103101–103108 each expose 2,268 of 3,025 ordinary unordered groups on 255 anonymous sites. The [instrument](../role_blind/README.md) recovers the group relationships. The [path reader](../compatibility/README.md) attempts to recover relative marks and classify proposed groups. We count a failure to finish as an abstention on every affected prediction.

### Where the information enters

**PRELIMINARY / EXPLORATORY.** The world generator publishes a new assignment of 6 special group types to pairs of 4 possible laws in every mask. The 7 ordinary types are common to all. The reader knows the family, the target group and sometimes an extra true group that reduces the possibilities to 2. It does not know which law holds. It chooses from unseen groups sharing neither a symbol nor a type with the target or clue. A trusted answer supplies the only new bit. Replay tests every possible law and averages ties over separate one-question attempts. No attempt combines answers.

**PRELIMINARY / EXPLORATORY.** The second oscillator graph connects each type to the surviving laws that accept it. With the target clamped to 0.9 rad, each active coupling follows the [Bessel update with maintenance](pulse.py) from strength 1. The observer chooses the smallest absolute phase at time 1/4 and returns a forecast only if all laws compatible with that reply agree. We supplied the graph construction, the policy and the read time. Neither phase dynamics nor a reader of the common history alone can reveal the true law.

### Results

**PRELIMINARY / EXPLORATORY.** Entries are correct forecasts, including exact expectations under uniform tie breaking. Each column uses repeated cases within a finite design. There are no independent-sample significance claims.

| Policy | 4 possible laws, out of 192 | 2 survivors, out of 384 |
|---|---:|---:|
| Quietest live pulse | 144 | 288 |
| Frozen pulse control | 144 | 288 |
| Fewest common positive neighbors | 144 | 288 |
| Exact logical selection | 144 | 288 |
| Loudest live pulse | 0 | 288 |
| Even split | 28.8 | 288 |
| Uniform | 12 | 86.4 |
| Most popular or no new reply | 0 | 0 |

**PRELIMINARY / EXPLORATORY.** The original reader abstained 48 and 96 times respectively with zero wrong forecasts. With 4 laws none of the 144 successes identified a unique law. Removing the complementary type left zero successes. With 2 survivors all 288 successes identified the law. In masks 103104 and 103107 the only missing entries were (site 200, column 8) and (site 159, column 2). The [independent reconstruction](POST_RUN_REVIEW.md) found 47 and 44 visible groups supporting the respective missing bits. This observation motivated the new test. The original totals stand.

**PROVEN (Lean 4) · Conditional.** The [question criterion](../question_proof/README.md) requires the reply to separate every pair of compatible histories with different predictions. For example, with target AB, asking about CD guarantees a prediction, while asking about AC cannot. Initial angular acceleration reflects the number of shared positive neighbors under the stated starting and differentiability conditions.

**PRELIMINARY / EXPLORATORY.** The largest recorded change on step refinement for the law graph was below 1.15 × 10⁻⁸. At the primary time in complete four-law cases the live and frozen phase error radii were about 0.00533 and 0.00525 radians. Those are margins on the measured choices. There is no proof of the finite-time ranking, advantage for plasticity or spontaneous generation of the question.

### Reproduce

[Protocol](PROTOCOL.md) · [Pre-run reviews](REVIEW.md) · [Raw record and scores](../../../results/geometry_of_number/ask_once/run/report.json) · [Independent audit](POST_RUN_REVIEW.md) · [Replay and data dictionary](REPLAY.md) · [Checksums](../../../results/geometry_of_number/ask_once/SHA256SUMS)

- Source lock `5158a9f19761e30d711984e3324f69cce812cc3f`, data `56deff028fa0312d67cdaea6949b5326cca95d03`
- Pre-run bundle SHA-256 `977816a9cdea13a4ac9d435c67ea6140e2515c584c9ee7afa882ed857ee5b9c3`
- Run manifest SHA-256 `6aa1beb50872175bc6faf246d3e7cc5977c6b8990fcd5e9ad4ba93fd4f831c3b`
- Report SHA-256 `e15984f8ff98470421fb0eca510e1ba60d1a8591c266ae265a402ae14a5d63a6`
