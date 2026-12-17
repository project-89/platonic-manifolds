# What can we discover if nobody tells us the rule?

We removed the answer key in stages. First the reader knew several ways a world could work, but had to decide which ones its observations ruled out. It found the cheapest way, on average, to give the complete list of remaining explanations. Often several explanations survived every question it could ask.

Then we took away the list entirely. The reader saw successive sheets of anonymous answers. It could look for groups of columns where the number of yeses was always even or always odd. It had to discover which columns belonged together, how many mattered and whether the pattern survived new examples. It recovered a relationship that was invisible in the separate frequencies of the answers and even in their smaller groupings.

The surprising result was how easy it was to find a convincing rule by accident. Early on, an apparently unique rule occurred more often in the unrestricted samples than in the ones built around a genuine constraint. More observations exposed the accidents. But even after the genuine pattern was clear, the reader missed an exception to it every time.

The reader found a shared constraint within a search we designed. To distinguish a law from an appealing fit, the next question is which observation could actually break it.

[Explore the sample sizes](../../../results/geometry_of_number/unknown_rules/comparison.html) · [Earlier case with a supplied grammar](../discover/README.md)

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X5.** Both primary tests passed. The stronger claim of complete characterization failed. Direct arithmetic and fixed bonds tied the living instrument. The [locked design](PROTOCOL.md) assigns different information budgets to the two tests. The [review](REVIEW.md) records the preflight repair. The [independent reconstruction](POST_RUN_REVIEW.md) checks the saved measurements and decisions.

### A · Identify everything that still fits one table

**PRELIMINARY / EXPLORATORY.** The reader recovered a map from 1,512 ordinary groups on 255 anonymous sites for each of 8 new masks. It used clamped event measurements, landmark paths and the supplied parity propagation rule. It then proposed 6 unseen, mutually disjoint triples representing the special types. One new reply reveals one bit of the fixed table. The ordinary observations are common setup. They cost the same for all methods and do not identify its family.

The [reader](fixed.py) knew the definitions of the nested families. Size tags enforce even parity on a particular loop. The restricted family also forbids the all-no table. The free family permits every table. For each unread bit, the reader compared completions differing only in that bit. It used the signed-chain readings to choose the bit changing the most family memberships. The policy for every possible history was recorded before opening the answer key.

**PRELIMINARY / EXPLORATORY.** In every mask the complete set was correct for all 64 distinct tables. Repetition changes the address map, not the mathematical sample size. Every family capable of producing a given table yields the same transcript under this policy.

| Observation on the full table | Distinct tables | Families still possible |
|---|---:|---|
| Odd loop | 32 | Free only |
| Even loop with any yes | 31 | All three |
| All no | 1 | Free and size tags |

**PRELIMINARY / EXPLORATORY.** Live, fixed, direct and optimal readers each spent 262 replies over the 64 tables. They used 4 questions on 60 tables, 5 on 2, and 6 on 2. The mean was 4.09375 versus 5.61458 for a uniformly random next unread question with the exact stopping rule. The weighting is uniform over tables. It gives equal weight to two tables even if one has more possible sources.

**PROVEN (Lean 4) · Conditional.** The [query bound](../unknown_rules_proof/README.md) covers all finite deterministic binary decision trees correct on every table. Each must read the 4 loop bits. If they all say no, it must find a yes elsewhere or finish the table. The worst case is 6 and the optimal total is 262. Observing a table permitted by several families cannot identify which one produced it.

### B · Find an unnamed relationship across tables

**PRELIMINARY / EXPLORATORY.** This [reader](blind.py) got no candidate families, cut coordinates, column meanings or true constraint order. It got aligned six-bit rows from one source at a time. The search language was supplied. Test all 63 nonempty subsets for constant parity and, only when one survives, ask for those columns in a fresh table. The challenge stage evaluates the chosen parity directly. The reader can reject the proposed rule when a reply contradicts it. A passing reply establishes consistency with the test.

Columns were permuted and binary labels independently inverted, fixed within a panel. There were 15 panels per family covering every position of the hidden four-column relation, plus a separate worst-case demonstration. Prefixes sample without replacement and reuse the same histories. These are constructed finite examples. The two constrained families have 32 and 31 possible rows respectively. The unrestricted one has 64.

| Distinct examples | Correct unique fit, size tags | Correct unique fit, exception | Spurious unique fit, free |
|---:|---:|---:|---:|
| 1 | 0/15 | 0/15 | 0/15 |
| 4 | 0/15 | 0/15 | 0/15 |
| 6 | 9/15 | 6/15 | 12/15 |
| 8 | 14/15 | 14/15 | 4/15 |
| 12 | 15/15 | 15/15 | 0/15 |
| 16 | 15/15 | 15/15 | 0/15 |
| 17, locked primary | 15/15 | 15/15 | 0/15 |

**PRELIMINARY / EXPLORATORY.** The primary costs 102 observed bits per panel. All 30 constrained panels recovered the location and sign. Choosing a four-column subset uniformly hits its location in 1 of 15 choices before considering sign. Searching only groups of up to 3 measurements recovered none of the true four-column checks. The free controls had no constant parity at the primary exposure, so no fresh question was issued there. This does not prove unrestricted generation.

**PRELIMINARY / EXPLORATORY · Held-out challenge.** Across the constrained panels the resulting questions each cost 4 further replies per challenge table. We evaluated all 47 unseen rows per panel. The reader accepted 435/435 unseen permitted rows and rejected 960/960 parity violations. In the restricted family it also accepted **15/15 forbidden exceptions**, one per panel. The stronger hypothesis failed. These counts are exhaustive tests, not frequencies under a deployment prior.

**PROVEN (Lean 4) · Conditional.** In the complete uniform catalogues the frequencies of every pattern on at most 3 columns agree between the full parity family and unrestricted tables. This statement excludes the family with a missing row. The [blind-rule proof](../blind_rules_proof/README.md) shows that any independent rival parity cuts the 32 legal tables in half. Therefore 17 distinct valid examples force a unique parity within the search language. The designed boundary retained 3 candidates at 16 and one at 17. The unrestricted family may need 33 distinct examples to rule out every parity in the worst case. These are guarantees under distinct sampling and stable channels.

### Why a unique fit can be misleading

**PRELIMINARY / EXPLORATORY.** At 6 examples, each of the 12 accidental fits on unrestricted data wrongly rejected 32 unseen legal tables. The tests at 8 examples still included 4 spurious fits. These are descriptive observations from the locked exposure sweep.

**PROVEN (Lean 4) · Post-run.** [Small samples](../small_sample_proof/README.md) always have a fitting nonempty parity through 6 distinct six-bit rows. Any chosen group of columns can be made the unique fit at that size. For example, take `000000`, `110000`, `101000`, `100100`, `000010`, `000001`. The final two rows force the exclusion of the last two columns. The three paired changes force the first four to enter or leave together. Their even parity is the sole nonempty fit. Add `100000` and none survives. This constructed example is separate from the locked panel.

**ALGEBRAIC IDENTITY · Post-run calculation.** For n distinct observations of affine rank r, their affine span contains 2ʳ points. With a uniform sample without replacement from a binary space of dimension d, the next point remains in that span with probability (2ʳ − n)/(2ᵈ − n). Otherwise rank rises by one. Start at rank 0 after the first point. There are 2⁽⁶⁻ʳ⁾ − 1 nonempty constant parities on the observed rows. Exactly one survives at rank 5. The [exact recurrence](calibration.py) checks against independent small-cube enumeration and writes the [fractions](../../../results/geometry_of_number/unknown_rules/calibration.json).

For 6 examples, the chance of a unique fit is **2688/3599 ≈ 74.69% under free sampling** and **128/261 ≈ 49.04% under a true parity**. The same rank law holds when one legal point is deleted. Translating a random sample by a uniformly chosen vector preserves rank and makes the probability of avoiding any specified point independent of rank. The chance of a unique accidental fit under free sampling at 17 drops to 69/1335229 ≈ 0.00517%. These are sampling probabilities, not posterior probabilities for the source of an observed fit.

### What the physical instrument supplied

**PRELIMINARY / EXPLORATORY.** In the [signed chain](chain.py), a recorded bit selects a reflection on one edge. Angles start at zero with a clamped source of 0.9 radians. Bonds follow the Bessel update with maintenance. The protocol gives free capital, external work and checks. Each possible input chain was integrated once per mode, with all lookups archived. The 6-link live terminal reference at time 1 was about 0.4050 milliradians versus 0.2646 for fixed bonds. The largest checkpoint error on refining either chain was below 1.18 × 10⁻¹⁰. The measurement is noiseless.

**PROVEN (Lean 4) · Conditional.** The [transport proof](../sign_chain_proof/README.md) shows that reflecting the local angle coordinates preserves the bond trajectory within each mode and changes the terminal sign by the product of input signs. This holds for the specified real-arithmetic RK4 steps. Dividing by the nonzero reference removes the amplitude. The observed agreement with direct computation and the fixed control is expected. There is no evidence here that adaptation is necessary or that the instrument invented the search language.

### Next discriminating test

**HYPOTHESIS.** Compare a source following the recovered law with an otherwise identical source excluding a single unknown legal row. Positive-only observations shared by both cannot prove that a missing row is forbidden. Give the reader a separately priced intervention that asks whether a proposed whole row is permitted. Record how many queries it needs to find the exception and when it must decline. Keep ordinary bit queries as the weaker control.

### Reproduction

[Replay and data dictionary](REPLAY.md) · [Raw report](../../../results/geometry_of_number/unknown_rules/run/report.json) · [All checksums](../../../results/geometry_of_number/unknown_rules/SHA256SUMS)

- Protocol lock `73f5bce2bd0c652bef688cba95e658e83167bf9d`, data `eeb0551215d5f341efbf27b3e764f501eb5e85ed`, initial proofs `16888abc5ce9f5d01888ea8d8f30c456bf754bdc`
- Pre-run bundle SHA-256 `3bfe9e1e10c22c52ef315c4d2243e2db6062ade3cd7e1e540e5b993214aadb9e`
- Run manifest SHA-256 `472ef99b962f4490dfa51204ce67e5493b80a35286cbfad4bc82d863b1ff4748`
- Report SHA-256 `cd7a80f1dc35d400092cd8396b0d43d1ddf3f084acb01b962c1e141d661af673`
