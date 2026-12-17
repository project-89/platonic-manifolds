# Can a learner work out which absences matter?

## Story Emerging from the Data

Imagine following a guide through rooms. You suspect a door is locked. The guide has walked past it repeatedly. Should you check that door first? It depends on whether the guide usually enters nearby rooms, seeks distant ones, or chooses freely.

Last time we told the observer how the guide chose. Here we hid that information. We gave the observer a way to measure each step. It kept separate records of the steps taken and the steps available. A guide may take many short steps simply because there are more short steps to take. Comparing the records helps distinguish opportunity from preference.

The observer recognized strong preferences and found the locked door sooner. When we made the preferences subtler, it still saved a little searching, even though it often called the guide neutral. Its search used the full pattern of responses. A separate rule for naming the guide ignored small shifts in that pattern.

Changing the connections let a quiet system store the evidence. Keeping ordinary counts also worked. The strongest result is that the order of the examples helped identify useful questions. We have yet to establish a reason to favor changing bonds over counting. A revealing next test would change the guide's habits mid-route and ask how quickly each observer can adjust.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X7 and R-X7b.** [Protocol](PROTOCOL.md) · [Primary review](REVIEW.md) · [Weaker extension review](WEAK_REVIEW.md) · [Post-run check](POST_RUN_REVIEW.md) · [Comparison](../../../results/geometry_of_number/hidden_source/comparison.html) · [Replay](REPLAY.md).

### What was supplied?

**PRELIMINARY / EXPLORATORY.** In the [previous study](../exception/README.md) the physical reader received the local transition model. Here it saw only the 17 ordered positive examples per synthetic history. It had a supplied parity language, six-bit Hamming distance, an estimator organized by jump distance and a fixed search procedure. The hidden source favored nearby rows, favored distant rows or sampled uniformly. It never changed within a history. We neither fitted across episodes nor gave the physical reader the source menu, its parameters, labels or test replies. This is retrospective within-history inference. It leaves open how a system could discover distance or decide to search by itself.

**PRELIMINARY / EXPLORATORY.** The [reader](reader.py) first recovered the unique parity from the signed R-X5 chain. One bank of opposing clamps recorded the actual and available shares of jumps of each length. The center stayed at rest as the two bonds changed. A common pulse revealed the changes. We divided each response deficit by the corresponding availability deficit with a supplied one-event correction in both terms. This profile assigned a weight to each distance. A second bank replayed the same path and recorded how much of the remaining weight each unvisited candidate had held. A smaller response was checked first. Both banks use [the R-X6 dynamics](../exception/memory.py) with external clamp work separated from autonomous free capital changes. The profile and ranking rules are designed readouts.

**PRELIMINARY / EXPLORATORY.** Each history cost 17 positives or 102 individual input bits. The 15 unseen rows plus full permission remained logically possible. We charged one extra exchange for each complete proposal and its membership reply. Every policy located each matched deletion or correctly certified full support by question 15. Without a rejection, the reader abstained until all 15 checks were paid. Matched full histories are compatibility controls. The search means condition on a deletion. They exclude the common initial examples.

### How well did it work?

**PRELIMINARY / EXPLORATORY.** The primary had 360 histories per source. The preference factor per bit was 4, a contrast of 1,024 between distances 1 and 6. After opening it we locked a separate stress test using 240 fresh histories per source and a factor of 1.5, a contrast of 7.59375. The threshold and reader stayed fixed. Both panels include equal numbers of uniform histories. Keep the panels separate.

| Locked criterion | Strong | Subtle |
|---|---:|---:|
| Three-way recognition, living | 1,073/1,080 · pass | 298/720 · fail |
| Three-way recognition, counts | 1,073/1,080 | 299/720 |
| Recognition after shuffling | 362/1,080 | 238/720 |
| Recognition with the exact source menu | 1,079/1,080 | 567/720 |
| Search and order criteria | pass | pass |
| Added value over counts | fail | fail |

**PRELIMINARY / EXPLORATORY.** Each cell below is an average number of questions. Expected cost weights each possible deletion by its conditional probability given the history and actual sampling law, then averages equally over histories. Realized cost uses the single sampled deletion. Smaller is better. The exact hidden-source comparator integrates over all three supplied laws. Its optimality applies to the model average given a history. Finite sampled outcomes can favor other methods.

| Search order | Strong expected | Strong realized | Subtle expected | Subtle realized |
|---|---:|---:|---:|---:|
| Living | 7.209 | 7.060 | 7.895 | 7.776 |
| Simple count adjusted for availability | 7.210 | 7.086 | 7.898 | 7.789 |
| Count with log correction | 7.204 | 7.069 | 7.898 | 7.782 |
| Living profile with direct sum | 7.201 | 7.051 | 7.895 | 7.792 |
| Raw frequencies | 7.574 | 7.440 | 7.974 | 8.010 |
| Frozen | 8.007 | 8.134 | 8.003 | 8.110 |
| Shuffled visits | 7.866 | 7.696 | 7.995 | 8.115 |
| Shuffled preference, intact route | 7.834 | 7.770 | 7.994 | 8.156 |
| Always assume near | 7.484 | 7.694 | 7.975 | 7.826 |
| Always assume far | 7.607 | 7.597 | 7.987 | 8.050 |
| Exact hidden-source model | 7.115 | 7.152 | 7.836 | 7.868 |

**PRELIMINARY / EXPLORATORY.** Near, far and uniform expected live costs were respectively 6.967, 6.659 and 8 in the primary, then 7.833, 7.852 and 8 in the extension. The blind controls use identical ties and the frozen arm falls back to equal preference. The estimated saving versus counts never reached the locked minimum of 0.05. No significance or equivalence claim. Both archives passed refinement with zero changed live orders and maximum state differences below 4.61 × 10⁻⁷. [All primary policies and budgets](../../../results/geometry_of_number/hidden_source/run/report.json) · [All extension results](../../../results/geometry_of_number/hidden_source/weak/run/report.json).

### Why did the weak label fail?

**PRELIMINARY / EXPLORATORY · Post-run.** The direction diagnostic calls shifts of at most half a bit from the uniform mean neutral. The search never sees that label. Of 480 subtly biased paths, 421 were labeled neutral. Among those 421, the sign of the shift still agreed with the actual bias in 402 living cases and 403 count cases. The live order cost 7.849 expected questions there, compared with 7.992 after shuffling the preference history and keeping the search route intact. This [descriptive breakdown](../../../results/geometry_of_number/hidden_source/diagnostic.json) selects known biased cases after the run. It cannot identify which neutral calls truly come from uniform sources. The original three-way failure stands.

### What did we prove?

**PROVEN (Lean 4) · Conditional.** [Availability](../hidden_exposure/README.md) gives the exact correction when a hidden deletion can change the chance of a fair draw landing in a particular distance bin. Uniform posterior deletion probabilities cancel the correction. [Hidden sources](../hidden_mixture/README.md) proves when knowing the guide has strictly positive value. There must be two compatible sources that strictly disagree about the order of some pair of candidates. Indifference alone creates no penalty. The proofs take the probability models as inputs.

**PRELIMINARY / EXPLORATORY.** For the exact model, telling the reader the source saves an estimated 5.8 × 10⁻¹⁰ question in the strong panel and 0.009827 in the subtle panel. This averages the difference between the optimal marginal cost and posterior-weighted source-specific optima at each path, before rounding. It measures the price of hiding the source from a reader already supplied the true menu. It is distinct from the cost of estimating the profile from scratch.

### Provenance

**PRELIMINARY / EXPLORATORY.** Two fresh archives per protocol agreed byte for byte. [Independent reconstruction](../hidden_source_audit/check.py) · [Primary manifest](../../../results/geometry_of_number/hidden_source/run/receipts.sha256) · [Weak manifest](../../../results/geometry_of_number/hidden_source/weak/run/receipts.sha256) · [Edition manifest](../../../results/geometry_of_number/hidden_source/SHA256SUMS).

| Artifact | Commit or SHA-256 |
|---|---|
| Conditional proofs | `0881049e6f4c2702abd1b2134ac39630c555d2ca` |
| Primary lock | `c122e217f87316c63b883c8fda78d175e6a77764` |
| Primary raw | `9fb8127d9c9beb3bc9e74beaf5659b1132adb0b8` |
| Primary raw manifest | `4b0c1a93546856aa7b4f684d8bd779d307d8bce7b8cd93b08a00c74d8e2344dd` |
| Extension lock | `9a448ebdf7323d69430ba19ed408c10464b4b234` |
| Extension raw | `cac80d8bc511075ecf4a0cf7c0cdbe69dacd1579` |
| Extension raw manifest | `bff941be378fdcc69db21ca037db8d81276d5dbab7f234379b434813dffc33ab` |
| Edition manifest | `8ad0bcd19d150e334562c353ddfb6405f34fe4dec5b8491389ccb82c357c3770` |
