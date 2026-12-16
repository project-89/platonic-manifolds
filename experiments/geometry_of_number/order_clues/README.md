# What tells the map which way is larger?

## Story Emerging from the Data

Imagine two worlds that agree on every multiplication fact. A symbol stands for a small prime in one world and a larger prime in the other. Rename its products consistently and the entire multiplication table still works. Can an observer tell which world it is in?

**It can, once we supply order clues about other quantities.** When we reversed the clues, the observer followed the new order. A reader that knew how to combine products did especially well. Even then, several ways of spacing the points fit the same evidence.

We also tried letting the connections between symbols change as the system settled. The observer could use the clues, but a direct reading of the original relationships worked better. This test gave the changing connections access to the multiplication facts. The order clues arrived only after the connections stopped changing.

**The surprise was how much the choice of examples revealed.** When we left out large products, smaller factors often had more ways to appear. Counting appearances became a good guide to order. We proved when that shortcut is safe and found a concrete case where it points in the wrong direction.

The next test should keep the facts equally visible and let the order clues reach the system while its connections are still changing. The hardest questions are the ones that require combining clues. Those are where a benefit from adaptation would be especially interesting.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-E** · [Locked protocol](PROTOCOL.md) · [Interactive comparison](../../../results/geometry_of_number/order_clues/comparison.html) · [Primary report](../../../results/geometry_of_number/order_clues/scores/report.json) · [Independent reviews](REVIEW.md) · [Replay](REPLAY.md) · [Checksums](../../../results/geometry_of_number/order_clues/receipts.sha256).

### Change the clues and hold the products fixed

**PRELIMINARY / EXPLORATORY** · We used four finite exponent boxes with 80–255 anonymous nonunit symbols and eight relabelings and masks per box. In paired worlds we exchanged the first d prime weights in reverse order. The comparison bank used 60% of symbols rounded down. Test symbols were absent from all order clues but available in multiplication facts. The primary test pairs have the same multiset of prime exponents and switch order between worlds. Calibration pairs have different total exponent counts, preventing any one clue from repeating a test ratio or a power of it.

**PROVEN (Lean 4)** · On reversals an unchanged answer always averages 50% across the two worlds with half credit for ties. With an independent additive direction, a finite list of strict comparisons permits nonproportional additive scales. This leaves room for very precise estimates. See the [six statements and assumptions](lean/README.md).

**PRELIMINARY / EXPLORATORY** · 4,753 reversal instances among 92,224 test pairs across 32 masks. All primary percentages below average within each mask, then equally across worlds and masks. The same quantities recur across masks. These are descriptive results with no independent-pair inference. The additive control imposes that multiplication adds positive scores. We measured whether every allowed scale agrees on the answer and separately guessed using the mean of the extreme scales. The other readers receive no additive rule.

| Transfer clues | Order forced | Positive margin | Additive guess | Direct roles | Fixed | Living | Distance error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 50.00% | 50.00% | 50.00% | 50.00% | 32.23% |
| 4 | 4.24% | 1.67% | 62.24% | 56.81% | 57.28% | 57.28% | 31.26% |
| 16 | 21.58% | 14.26% | 80.65% | 62.45% | 62.60% | 62.41% | 23.19% |
| 64 | 73.81% | 55.47% | 95.49% | 75.11% | 73.90% | 73.85% | 8.25% |
| 256 | 96.36% | 86.31% | 99.29% | 81.07% | 76.74% | 76.14% | 2.49% |

**PRELIMINARY / EXPLORATORY** · Positive margin requires a gap even in the closure where ties on calibration inequalities are allowed. Distance error is the relative L2 error of the additive estimate's absolute gaps for **all** held-out pairs against the log of the assigned integer values, normalized to mean one over the full symbol list. Mean admissible score width on held-out identities fell from 1.4860 to 0.0592. [Integer replay](independent.py) established the full additive span on every mask and matched every sign classification. The [construction](CONE.md) uses no assumed log weights in fitting.

**PRELIMINARY / EXPLORATORY** · Against ordinary answers alone, changing the clues from ordinary to exchanged dropped the additive guess from 99.29% to 0.70%, direct from 80.76% to 18.63%, and living from 76.41% to 24.14%. Keeping all pairs would have obscured the issue. Even with no order clues the additive mean got 88.09% on all pairs and tied on every reversal. The unrestricted bank at 256 clues gave 98.72% forced, 99.83% additive, 87.40% direct and 82.69% living.

### What can one clue settle?

**PRELIMINARY / EXPLORATORY · Post hoc** · In mask `d3c4_892101`, compare anonymous symbols A (ID 7) and B (ID 98). In the first world their hidden values were 2 and 5. Clue 144 compared 81,000 with 101,250. Canceling common factors yields A² < B, which settles A < B. In the exchanged world A and B were 5 and 2. Clue 27 compared 5,400 with 6,750, giving B² < A. These are explanations after opening the key. The observer never saw the written numbers.

**PRELIMINARY / EXPLORATORY · Post hoc** · At 256 transfer clues, 60.03% of reversal answers followed from a single clue together with positivity and the product equations. A further **36.33% required combining clues** and 3.64% were still open. The subset requiring multiple clues was 38.51% at 64 clues. [Integer witness test](single.py) · [Derivation](CONE.md) · [Witnesses](../../../results/geometry_of_number/order_clues/single.json). This partitions the available information. It does not identify the computational strategy of a successful reader.

### What did changing the connections add?

**PRELIMINARY / EXPLORATORY** · Information, representative, transfer and cutoff gates passed. **FALSIFIED / RETIRED** · The specified plastic advantage failed. At 256 transfer clues the living reader beat degree (50.00%) and relabeled live directions (49.49%). It fell behind direct, frozen and reassigned (76.77%). Direct won over living in every box. The weakest living cell was the 4-axis cap-2 box at 57.34%, compared with 68.78% direct. The strongest was 4-axis cap-3 at 85.20%, compared with 85.69% direct.

**PRELIMINARY / EXPLORATORY** · All 16 steps increased capital on every star. Mean gain was 3.7685, mean absolute bond movement from initialization 0.5364, mean change of unit direction versus fixed 0.02168, and mean final RMS bond gradient 0.3071. There is no equilibrium claim. Adaptive and fixed states draw on the same static bath and neighbors. The imposed order readout uses the mean similarity difference to high and low endpoints. This design cannot attribute the benefit of comparisons to adapting to those comparisons.

**PRELIMINARY / EXPLORATORY** · Secondary product completion without order clues gave 3,072/3,072 under supplied additivity. The similarity vote gave 192 living, 196 fixed, 186 reassigned, 48 direct, 185 degree and 2 relabeled correct. The modal product gave 130. Abstentions count as errors, including 9 each for living, fixed and reassigned. Product closure under an imposed law is a calibration check.

### Which examples are visible?

**PRELIMINARY / EXPLORATORY** · In a separate diagnostic with no comparison clues, retaining the smallest half of observed products and ranking by negative operand frequency reached 84.41% on reversals. A uniform half scored 50.00%. The selected rows can involve the probe symbols themselves. This measures information carried by selection and is outside the matched-input reader comparison.

**PROVEN (Lean 4) · Post hoc** · A [single exchange of two exponents](sampling/README.md) on a complete symmetric domain gives the smaller factor at least as many operand slots under an inclusive size cap, counting squares twice. **FALSIFIED / RETIRED** · Extending that rule to arbitrary permutations fails. With exponents 0…2 on primes 2, 3, 5 and 7 and a ceiling of 1,764, the smaller factor 50 appears 8 times while 63 appears 9 times. [Kernel-checked counterexample](sampling/general/README.md).

**PRELIMINARY / EXPLORATORY · Post hoc** · The [scope check](bridge.py) restored missing rows and included all boundary ties at each actual cutoff. Among 4,262 single-exchange instances counting both worlds, the complete version had 0 wrong directions and 1,088 ties. Removing 96 facts again gave 103 wrong directions. Truncating the boundary then gave 107. Other permutations produced 34 wrong directions even in the complete version. These are pooled diagnostic counts with repeated pairs. [Per-mask tallies](../../../results/geometry_of_number/order_clues/bridge.json).

### Do matching products imply matching distances?

**PRELIMINARY / EXPLORATORY** · A separate [constructed control](metric/PROTOCOL.md) preserved every product under a shear. On disjoint identities, mean absolute relative distance error was 14.66% after orthogonal alignment, 22.38% after adding a global scale and below 5 × 10⁻¹⁶ after a full linear map. Worst errors were 61.25% and 123.90% for the restricted fits. The fitted scale minimized position error on anchors, so it need not improve relative distance error on held-out pairs. Rotations alone aligned the rotated control to roundoff.

**ALGEBRAIC IDENTITY** · For n points in d dimensions at unit mean squared separation the RMS error in squared separation from one is at least √((n−1−d)/(nd)) when d < n. **PRELIMINARY / EXPLORATORY** · At d = 4 the mean absolute distance error of projected simplices rose from 17.45% at n = 8 to 27.22% at n = 128. At n = 128 it fell to 4.94% at d = 64 and roundoff at d = 127. The worst pair at d = 64 still missed by 26.55%. [Raw summaries](../../../results/geometry_of_number/order_clues/metric/report.json) · [Review](metric/REVIEW.md).

**HYPOTHESIS** · These tests isolate sources of numerical order. They supply no evidence of a common metric with language, molecules or EEG, or a spectral connection to zeta zeros. See the [program and next test](../../../docs/GEOMETRY_OF_NUMBER.md).
