# A question worth asking

When several explanations fit the same history, can a reader work out which question would settle a disputed prediction? This time we gave it instructions for building possible explanations and withheld the list. It constructed the list, ruled out explanations that contradicted the observations, and proposed its own questions about groups it had never seen.

The reader found a decisive question whenever there was one. More often, none could work. It recognized those cases too. Giving every group type an independent answer removed the ability to predict one from another, even though the observations looked the same.

The most revealing failure came from excluding a single possibility. A small imbalance appeared, and an observer following any measurable difference started asking useless questions. Waiting for both possible replies to match the target's pattern, directly or in reverse, avoided that trap. The fixed connections did just as well.

The instructions we supplied still matter. The next challenge is to learn which rules the observations justify when several ways of building explanations are themselves possible.

[Explore the loop and change the assumptions](../../../results/geometry_of_number/discover/comparison.html) · [Earlier test with a supplied list](../ask_closure/README.md)

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X4.** The [protocol](PROTOCOL.md) separates two decisions. First, before opening an answer, does any eligible question guarantee the target? Second, given one trustworthy reply, what can the reader safely predict? A reader can waste a question and then correctly abstain. Forecast errors alone miss that failure.

### What was learned and what was supplied

**PRELIMINARY / EXPLORATORY.** Eight new masks, seeds 105101–105108, each reveal 1,512 of 3,025 ordinary positive groups on 255 anonymous sites. The [earlier instrument](../ask_closure/README.md) recovered the unordered lookup. The reader found landmarks, then used the supplied parity constraint to fill 142 missing comparisons across these masks. Each reconstructed map passed the private check. Motion in the live measurements was verified. The frozen measurements recovered the same lookup.

**PRELIMINARY / EXPLORATORY.** Using that map, the [observer](observer.py) generates valid parity triples and sorts the four cell counts of their cuts. All types with an empty cell are ordinary and always allowed. The remaining six types are special. In the main family, assign an unknown bit to each positive cell size, reuse it wherever that size occurs and take the parity of each group's four bits. The reader enumerates assignments, removes duplicate truth tables and filters against the current history's disclosures. No precomputed truth table, cycle, true-world ID or target answer enters this construction. The [independent private enumeration](world.py) checks the resulting set after selection.

**PRELIMINARY / EXPLORATORY.** The histories cover each target, all choices of 0–2 other types and every reliable labeling of those prior examples. The common positive groups reveal the map but cannot distinguish laws. The disclosures carry additional information and cost the same for all methods. Candidates must be unseen, of distinct type and symbol-disjoint from the target and prior examples. The reader constructs one representative per eligible type. The policy, grammar, address restrictions, measurements and precision are supplied. The lattice does not invent the grammar.

### How the question is chosen

**PRELIMINARY / EXPLORATORY.** The [second network](pulse.py) connects each still-possible table to its predicted no or yes oscillator for every type and to the driver of its predicted target answer. The drivers are clamped at ±0.9 radians. All free pairs, including a target reference, start at rest. Each table has seven initially unit bonds following the Bessel coupling law with maintenance in the [protocol](PROTOCOL.md). Each fresh clamp is external work.

At time 1/4 the primary policy chooses a pair matching both target phases, directly or exchanged, within 10⁻⁷ rad. The alternative asks whenever the strongest absolute yes-minus-no difference exceeds 10⁻⁷ rad. It takes the largest difference, sharing ties within 10⁻⁹. Neither selection sees the true law. The observer commits to predictions for both possible replies and the [scorer](score.py) evaluates each counterfactual separately. One attempt can use at most one new bit. A prediction requires agreement among all survivors.

### Which questions actually worked?

**PRELIMINARY / EXPLORATORY · Primary passed.** Each family has 306 histories per mask. The 8 masks test reconstruction, address changes and menu construction. The same abstract cases recur. No independent-trial inference. Each row below counts a history once per mask, irrespective of how many compatible tables remain.

| Family | Initial tables | Solvable histories | Correct refusals by matching | Unnecessary requests by contrast |
|---|---:|---:|---:|---:|
| Size tags | 32 | 384 | 2,064 | 0 |
| Size tags excluding the all-no table | 31 | 384 | 2,064 | 672 |
| Independent answers | 64 | 0 | 2,448 | 0 |

**PRELIMINARY / EXPLORATORY.** Paired matching exactly reproduced the logical set of decisive questions across all three families. The frozen control tied it throughout. In each constrained family, per mask, 0/6 histories without a clue, 0/60 with one and 48/240 with two had a decisive question. In the unrestricted control the target could always change on its own. No reader obtained a guaranteed prediction there.

**PRELIMINARY / EXPLORATORY.** The table below counts a separate trial for every compatible truth table in each history. Each cell counts correct forecasts rather than offers. Random ties are exact expectations. Every remaining outcome was an abstention. All methods used the same conservative decoder and made zero wrong forecasts.

| Family | All trials | Decidable trials | Live match | Frozen match | Contrast | Uniform | Popular | Logical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Size tags | 24,576 | 3,072 | 3,072 | 3,072 | 3,072 | 1,024 | 0 | 3,072 |
| Exclude all-no | 23,808 | 2,976 | 2,976 | 2,976 | 2,976 | 992 | 0 | 2,976 |
| Independent | 49,152 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**PRELIMINARY / EXPLORATORY · Contrast failed in the restricted family.** It requested 10,752 replies against 2,976 for matching. Every unnecessary request occurred where the all-no table would otherwise still have fit and no question could guarantee the forecast. In the [example](figure.py) with no prior answers, the four combinations of target and candidate answers start equally frequent at 8 each. Excluding only the no/no entry of one table changes the counts to 7, 8, 8, 8. A 5.85 milliradian contrast appears even though all four combinations remain. This interpretation of the archived example is descriptive.

**PRELIMINARY / EXPLORATORY · Checks.** Across 708 distinct graphs, the largest saved live discrepancy on halving the step was below 1.79 × 10⁻⁸. The largest measured distance for a true match was zero. Minimum distances for nonmatches were 0.04420, 0.03597 and 0.06657 radians respectively in the live readout. These separations concern these noiseless trials. No finite-time robustness theorem or advantage from adaptive bonds follows.

### Why the loop matters

**PROVEN (Lean 4) · Conditional.** The [finite proof](../discover_proof/README.md) reduces the four cell sizes to a pair by cancelling repeated tags. The six resulting edges are 16, 25, 34, 14, 12 and 23. The last four form a loop with even parity. Under the disclosure budget a question can settle the target precisely when the two known edges, target and question make up this loop. The same criterion survives removing the all-no table. It disappears under independent answers.

**PROVEN (Lean 4) · Post-run explanation.** The [initial acceleration proof](../discover_acceleration/README.md) applies more broadly to any finite set of equally weighted explanations with a disputed binary target. Let S count agreements between the proposed answer and the target minus disagreements. Under the stated unit-start torque, differentiability and initial velocity premises, the initial acceleration difference is S sin(a). For nonzero sine its magnitude reaches N |sin(a)| exactly when a reply guarantees a forecast. A single dissent in either orientation costs at least 2 |sin(a)|. This certifies an instantaneous criterion. The sampled phase comparison above remains empirical.

### Reproduction and next test

**HYPOTHESIS.** Withhold the choice of grammar too. Require the reader to consider the union of plausible rules and propose an observation that distinguishes them. A more permissive rule class may include every prediction of a stricter one. In that case one contradiction can exclude the stricter class, but agreement alone cannot prove which class generated the data. Report that asymmetry and charge for every disclosure.

[Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Replay and array guide](REPLAY.md) · [Report](../../../results/geometry_of_number/discover/run/report.json) · [Checksums](../../../results/geometry_of_number/discover/SHA256SUMS)

- Source `94228787005d908a64b305eaee5cb602a8b48d7a`, data `a68dd12169dac8c07fa1b36c209ccc2c709e833e`
- Finite proof `f01662614819b70734a92e655ed52399a734da93`, post-run proof `769c9c77561af65acc4fe2e7035fd3021cd177c5`
- Pre-run bundle SHA-256 `299b19b4a57c4940a449d4b81d9bd437f865dca17cfd1e074199a6499d2d6afb`
- Run manifest SHA-256 `e27a96508abe7291104e705c07b76d5f41f178f17f29e2cb894c0f0ce7a45e97`
- Report SHA-256 `ddf1a6dff97a98bdcbd23b9926fbf957f31df2a2ab78290d9e1f908101a4ffba`
