# Can a learner find the exception to its own rule?

## Story Emerging from the Data

Imagine you watch a guide walk through a building. You work out which doors the guide can use. Every step fits your rule. But suppose a door that ought to open is locked. Where would you check first?

If the guide chooses freely and uniformly, every unvisited door is equally suspicious. Even the whole route gives you no evidence that there is a lock anywhere, provided its location was chosen uniformly. If the guide usually takes a nearby door, a door they keep passing over becomes a good place to check. The guide could still have missed it by chance. A useful question and a certain answer are different achievements.

The living system used that clue. As it replayed the route, stronger missed opportunities slowed the growth of the corresponding connections. The visible hands stayed still. When we gave every candidate the same push, the weaker connections moved their hands less. Checking those candidates first saved questions. Freezing the connections or mixing up which candidate owned them erased most of the saving.

A simple running sum did slightly better. We had provided the guide's preference and worked out each opportunity for the system. This result shows how a quiet system can remember where to check. The harder next step is to hide the guide's preference. Can the observer work out what was likely to happen before it uses what failed to happen?

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X6 · Mixed.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Search comparison](../../../results/geometry_of_number/exception/comparison.html) · [Replay](REPLAY.md).

### What counts as an observation?

**PRELIMINARY / EXPLORATORY.** In [R-X5](../unknown_rules/README.md) a parity rule fit the examples yet admitted a forbidden row. R-X6 uses a synthetic extension with six anonymous binary columns and a hidden four-column parity. A positive row satisfies the rule. The converse is under test. We drew 480 histories per sampler, with a uniformly chosen deletion before each history, cycling every choice of four columns. The reader saw 17 distinct ordered positives. Reading them bit by bit would cost 102 responses for the same information. No negative draws or exhaustion signal were visible. The [reader](reader.py) searched all 63 nonempty parity subsets with the R-X5 signed chain. Live, frozen, refined and direct readers recovered the same unique rule in all 960 histories.

**PROVEN (Lean 4) · Conditional.** [The decision tree](../exception_proof/README.md) allows a full rule or any one unseen deletion. All 15 possible deletions and the full rule remain logically compatible with every positive transcript. A separate intervention proposes a complete 6-bit row for one exact yes/no response. A no locates the exception. Each yes eliminates at most one candidate. Until a no, every adaptive policy follows its all-yes path. Certifying full permission requires at least 15 questions. A scan without repeats attains this bound. Its mean is 8 with equally weighted deletion locations or 135/16 with the full rule given the same weight as each deletion.

**PRELIMINARY / EXPLORATORY.** Each order was fixed before opening the answer key. For every history, we replayed the same questions against all 16 compatible worlds. On a yes-only prefix of length b below 15 the reader abstained, leaving 16 − b worlds. All policies resolved every case without false certification by question 15. The full-rule alternatives are matched compatible histories. They were not sampled independently. Counting them all as separate observations would inflate the evidence.

### Where does the clue enter?

**PROVEN (Lean 4) · Conditional.** [The likelihood and ordering proof](../exception_likelihood/README.md) assumes positive weights shared before deletion on each observed prefix. With uniform sampling every compatible deletion multiplies the path likelihood by 32/15 relative to full permission. Only 15 of the 32 possible deletions are compatible, so the mixture ratio is exactly 1. In the biased walk the corresponding factor is (32/31) ∏ₜ 1/(1−qₜ), where qₜ is a candidate's share of the full remaining weight before draw t. Testing in decreasing order of the resulting conditional probabilities minimizes expected cost. The actual sampler and a uniform deletion prior before seeing the path supply the premises.

**PRELIMINARY / EXPLORATORY.** The biased sampler weights neighbors by 4^(1−Hamming distance). Both arms use this same local model in the reader. It reconstructs the prefix normalizers retrospectively from the inferred rule and supplies qₜ to [the oscillator](memory.py). Each candidate has an independent center and two initially equal bonds. We set opposing clamps with cosine 1−2qₜ. The equal torques cancel while each bond obeys K′ = R(K)(1−2qₜ)−K/4, with R = I₁/I₀. The common read pulse replaces the opposing clamps with identical ones. External clamp work is separated from free capital change. Reversing the presentation preserves the set of those q values. It does not recompute a reversed path. Restoration undoes a relabeling of identical independent probes.

### Search costs

**PRELIMINARY / EXPLORATORY.** Lower is better. Conditional cost averages over possible deletion locations given each history and the true sampling law. Sampled cost uses the single actual hidden location. Neither includes the common 17 examples. For uniform sampling every conditional cost was exactly 8 up to rounding. A fresh independent random ordering also costs 8 in expectation on the walk. The table includes a finite seeded realization of that policy.

| Walk policy | Conditional questions | Sampled questions |
|---|---:|---:|
| Living bonds, refined or restored | 6.903306 | 6.927083 |
| Frozen, common strength or seeded random | 7.995999 | 7.785417 |
| Shuffled strengths | 7.976309 | 8.064583 |
| Reversed presentation | 6.907362 | 6.854167 |
| Sum of raw neighbor weights | 6.936057 | 6.858333 |
| Sum of normalized opportunities | 6.899132 | 6.877083 |
| Exact conditional order | 6.897516 | 6.900000 |

**PRELIMINARY / EXPLORATORY · Search passed.** The live mean cleared the locked conditional threshold of 7 and beat all memory removal controls. The realized mean cleared 8. Identical rankings after refinement and restoration preserved the verdict. The largest live versus refined state discrepancy was below 4.16 × 10⁻⁷. Fixed-clamp capital gains met tolerance. The frozen reader’s candidate responses tied, as did those with common strength. Both used the same seeded tie order. These controls share evidence.

**PRELIMINARY / EXPLORATORY · Added value failed.** The live reader failed to improve by 0.05 question over both sums and reversal. A simple sum of qₜ narrowly beat it on the conditional criterion. The optimal order minimizes expected cost, so a sampled realization can favor another order. There is no evidence here of spontaneous curiosity, discovery of the sampling rule, or a property specific to arithmetic or primes.

### Why do different orders cost almost the same?

**PROVEN (Lean 4) · Post-run.** [The exact cost difference](../exception_gap/README.md) holds for any permutation of a finite list. Reversing a pair with probabilities p ≥ q costs p − q in expected questions when the two are adjacent. Sorting by adjacent swaps reverses each inverted pair once. Thus excess cost equals the sum of probability gaps over the inverted pairs.

**PRELIMINARY / EXPLORATORY · Post-run.** The [diagnostic](diagnostic.py) checks this identity against the [saved ranks](../../../results/geometry_of_number/exception/diagnostic.json). Compared with the exact order, the living reader chose a different first question on 58 of 480 walks and a different complete order on 459. Its 1,566 inverted pairs had mean probability gap 0.001775. Together they cost only 0.005791 question per history. The living order recovered 99.47% of the potential saving relative to random ordering, and the normalized sum recovered 99.85%. These are fractions of a search cost difference, not accuracies. Before rounding, the pulse preserved the ordering of the written bonds, including ties.

### Archive

**PRELIMINARY / EXPLORATORY.** [Original report](../../../results/geometry_of_number/exception/run/report.json) · [Source lock](../../../results/geometry_of_number/exception/run/lock.json) · [Raw checksums](../../../results/geometry_of_number/exception/run/receipts.sha256) · [Edition checksums](../../../results/geometry_of_number/exception/SHA256SUMS). A second clean archive in optimized mode reproduced every deterministic byte.

| Item | Revision or SHA-256 |
|---|---|
| Conditional Lean proofs | `8ace8c7fbda134f29c5daf39782b059f3b6a45b2` |
| Pre-run lock | `9d9e1872279775987e54306bfed30c9b28c22976` |
| Source bundle | `059d35fcf137b7ad9980047ed7d7283455950edf10e8cad1823b45be86c634b3` |
| Raw data | `b294adc88156b88f48b1f784bb798e0ebbdaac0d` |
| Report | `af3b29fe2a7af8dd8d14406f2feb85f0ce724a1472e85e2e3252c3fce7c506b4` |
| Raw manifest | `bedf41ab6ce788d95315bb1cef8beba0907c73ae74e140ba0f92a8abed138065` |
| Edition manifest | `0566ead34dec7fa647bc5a4f665d4e3b54cfad5104af23b936b1a8bfc58d2269` |
