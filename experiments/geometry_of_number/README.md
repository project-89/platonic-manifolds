# Riemann · What gives numbers their distances?

## Story Emerging from the Data

We asked whether a map built from relationships alone can tell us what numbers mean. The answer depends on what we want to recover.

**Missing products were recoverable.** We replaced every name with a random label and gave the solver a rule for combining coordinates. When enough examples were available, every missing answer followed. We could still stretch the map in different directions without changing a single product.

**Recognizing an amount and knowing its size came apart.** The language map often preferred a number that sounded similar over one that was closer. Initially the reader even confused phrases made from the same words in different orders. Giving every word a separate place fixed these collisions. It did little to help the reader judge distance. Its connections also grew more aligned without uncovering a reliable preference for shared factors.

**Clues about order changed the recovered scale.** We could even guide the reader toward an unfamiliar ordering while leaving every multiplication fact intact. The choice of which products to show also gave away information about size. We now want to test whether changing connections can help combine clues when the clues arrive during settling.

## Technical Details & Receipts

[Order experiment](order_clues/README.md) · [Research notebook](../../docs/geometry_of_number/README.md) · [Choosing a missing product](choice/README.md) · [Operations and paths](operations/README.md) · [Research charter and next experiment](../../docs/GEOMETRY_OF_NUMBER.md) · [Explore results](../../results/geometry_of_number/comparison.html) · [Formal results](lean/README.md) · [Arithmetic review](anonymous/REVIEW.md) · [Language and proof reviews](REVIEW.md) · [Replay](REPLAY.md) · [Checksums](../../results/geometry_of_number/receipts.sha256)

**MEASURED (Audited) · HONEST NULL** · [R-J5a, can changing connections predict a hidden wave?](living_wave/README.md) The ring predicted motion after release. Its changing links did not establish an advantage over the matched alternatives. [Protocol](living_wave/PROTOCOL.md) · [Replay](living_wave/REPLAY.md) · [Review](living_wave/POST_RUN_REVIEW.md).

**MEASURED (Audited) · HONEST NULL** · [R-J5b, can a later tap reveal which side stayed soft?](wave_locality/README.md) The living ring used the location of the push, but did not reliably use its sensors to distinguish local memory from uniform recovery or instant elasticity. [Independent audit](wave_locality/POST_RUN_REVIEW.md) · [Replay](wave_locality/REPLAY.md). **PROVEN (Lean 4)** · [Local calibration constraint](wave_locality/CONSTRAINT.md). **PRELIMINARY / EXPLORATORY** · [Exchanging observations and changing the recovery clock](wave_locality/EXCHANGE.md).

**MEASURED (Audited) · HONEST NULL for the joint claim** · [R-J5c, can unexpected motion tell a spring when to change?](wave_innovation/README.md) The guided ring distinguished local softening from both control materials and suppressed false responses. It missed the local and long-wait forecasting tests. A simpler rule using the same signal had lower mean error. [Independent audit](wave_innovation/POST_RUN_REVIEW.md) · [Reproduction](wave_innovation/REPLAY.md). **PRELIMINARY / EXPLORATORY** · [Remaining motion and the observer’s assumptions](wave_innovation/DIAGNOSTICS.md).

### What the relationships determine

**PROVEN (Lean 4)** · [The formal results](lean/README.md) classify multiplicative relabelings on the naturals. Each permutation of the primes extends uniquely to one such relabeling. A distance invariant under them gives every distinct prime pair the same separation. In a fixed finite-dimensional real normed space this collapses the images of all primes, assuming coverage of infinitely many primes. Finite samples, boundary choices, ordinary order and asymmetric weights change the premises. Under a different assumption, a monotone real score additive over products on all positive integers must equal a nonnegative multiple of log. The constant zero score is allowed.

### R-A · What an incomplete table forces

**PRELIMINARY / EXPLORATORY · PASS** · [Protocol](anonymous/PROTOCOL.md) · [Results](../../results/geometry_of_number/anonymous/report.json). The source was a symmetric box of 4 prime exponents ranging from 0 through 3, excluding the unit. It contained 255 symbols and 4,752 unordered valid products. The solver received anonymous triples. It searched all real coordinate assignments consistent with the supplied product-addition rule. It received neither the answer key nor the target dimension. Ties and impossible matches counted as misses.

| Revealed facts · PRELIMINARY / EXPLORATORY | Unique correct / 4,096 | Accuracy | Free directions across masks |
|---:|---:|---:|---:|
| 128 | 7 | 0.17% | 127–128 |
| 256 | 3,056 | 74.61% | 23–42 |
| 512 | 4,021 | 98.17% | 5–10 |
| 1,024 | 4,096 | 100% | 4 |
| 2,048 | 4,096 | 100% | 4 |
| 4,096 | 4,096 | 100% | 4 |

**PRELIMINARY / EXPLORATORY** · The primary budget was 4,096. At 512 facts, every miss involved an unseen symbol. The output shuffle preserved counts and scored zero throughout. At the largest budgets this deliberately inconsistent control forced every symbol to coincide, so all candidates tied. The 8 masks share a table and reuse 512 test rows per mask across budgets. The [independent integer replay](anonymous/exact.py) reproduces all 49,152 answers, including abstentions, across budgets, masks and controls.

**ALGEBRAIC IDENTITY** · When the nullity reaches 4, the exponent columns X span the complete solution space. Any invertible mixing of those columns preserves sums. Choosing orthonormal columns Z fixes ZZᵀ = X(XᵀX)⁻¹Xᵀ. The exponent box gives diagonal 896 and off-diagonal 576 in XᵀX. Thus the squared distance between any two generator rows is 2/(896−576) = 1/160 under this convention. This is a consequence of the imposed gauge and symmetric sampling. Recovery of a preferred physical metric or spontaneous discovery of the supplied rule remains untested.

### R-B · Does the language map favor common factors?

**PRELIMINARY / EXPLORATORY · HONEST NULL** · [Protocol](PROTOCOL.md) · [Results](../../results/geometry_of_number/language/report.json). The direct arm uses a 1,024-dimensional spectral map from a partial 9.2B-token text archive. No LLM or alignment fit enters it. The primary comparison uses 50 disjoint sets of 6 integers represented by single tokens without leading spaces. Alternate pairs share a factor with no divisor 2, 3 or 5. The others are coprime. Both sides use every number once and exactly the same absolute gaps.

| Mean shared minus coprime cosine · PRELIMINARY / EXPLORATORY | Raw | Adjusted | Raw positive sets |
|---|---:|---:|---:|
| Direct atlas | −0.00675 | −0.00190 | 20/50 |
| Frozen neighborhood | −0.00436 | −0.00256 | 22/50 |
| Adaptive neighborhood | −0.00443 | −0.00263 | 22/50 |

**PRELIMINARY / EXPLORATORY** · Neither direct nor adaptive criteria passed. The adjustment uses disjoint calibration endpoints and accounts for specified digit, gap, ratio, token and frequency effects. The raw direct advantage over the frequency-permuted dictionary was positive in 27/50 sets. The adaptive advantage over fixed weights was positive in 19/50. These are descriptive comparisons. The data do not exclude more complex arithmetic relations.

**PRELIMINARY / EXPLORATORY** · Each adaptive query evolved 25 couplings on a fixed support for 16 steps. Mean local capital rose from 4.55 to 13.32 for plain digits. The fixed bath and the test queries draw from the same 900 values. There is no evidence here of better factor recognition through local adaptation. The experiment tests this probe rather than all coupled systems.

### R-C · The same distances in different words

**PRELIMINARY / EXPLORATORY** · In the original check the nearer value was 10 away and the farther one 20 away. At each source hundred boundary the English reader preferred the wrong value in 160/160 cases. Translating the same gaps inside the hundred gave 160/160 correct. Phrase length changed with every original crossing. Plain digits without a leading space gave 71/160 and 107/160 correct. These choices overlap and the perfect reversal is specific to those templates.

**PRELIMINARY / EXPLORATORY · Post hoc** · [Design](POSITION.md) · [Full grid](../../results/geometry_of_number/position/report.json). The wider check covered all 56,034 admissible triples in 100…999 with a near gap of 1…33 and a far gap twice as large on the opposite side. Average each gap equally. “Crosses” refers to hundreds in the source integers.

| Form · PRELIMINARY / EXPLORATORY | Inside | Near crosses | Far crosses |
|---|---:|---:|---:|
| English words | 54.8% | 16.1% | 83.4% |
| Plain digits | 60.6% | 48.9% | 70.3% |
| Leading-space digits | 63.8% | 40.9% | 79.0% |
| Digits separated by spaces | 59.5% | 23.0% | 77.8% |

**PRELIMINARY / EXPLORATORY** · Matched for length, gap, orientation and anchor hundred, English scored 49.2% inside and 20.2% crossing. Only 96 strata at gaps 20 and 22–26 remained. None matched gap 10. Plain digits gave 61.0% and 45.1% in 533 strata. These results do not isolate a single linguistic cause. Converted units can move a boundary. The original source crossings disappeared in kelvin and the corresponding comparison reversed direction.

### R-D · Keeping word order separates identities

**PROVEN (Lean 4)** · [Position.lean](lean/Position.lean) shows that a deterministic reader of a sum cannot distinguish any permutation of its token contributions. The number words for 123 and 321 meet this condition given the stated token boundaries. One of their absolute prediction errors must be at least 99 for any scalar decoder of that sum alone.

**PRELIMINARY / EXPLORATORY · Post hoc** · [Position control](ORDER.md) · [Results](../../results/geometry_of_number/order/report.json). Of 900 English names, 648 belong to 324 pairs with identical token multisets. The remaining 252 are singletons. The 576 distinct multisets imply a 64% ceiling on exact identification under a uniform prior. Putting tokens in separate slots resolved every pair, making all 900 representations distinct. This tests separability without decoding the numbers.

| Same dictionary · PRELIMINARY / EXPLORATORY | Inside | Near crosses | Length-matched near crosses |
|---|---:|---:|---:|
| Sum | 54.8% | 16.1% | 20.2% |
| Ordered slots | 55.2% | 14.2% | 7.8% |
| Random occupied slots, mean of 8 seeds | 50.9% | 37.9% | 45.0% |

**PRELIMINARY / EXPLORATORY** · Identity separation passed. Magnitude repair failed. Absolute token position alone does not implement the arithmetic role of each position. Scrambling can also break accidental ties. Neither this result nor R-A establishes a relationship between the language and arithmetic maps up to rotation. No inference about the zeta zeros follows.
