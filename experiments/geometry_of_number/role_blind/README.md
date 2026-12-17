# Who belongs in a group?

Imagine a puzzle in which every symbol hides a set of colors. A group shows two sets with no color in common and the set you get by combining them. The puzzle erases the colors and shuffles the symbols in each group. You can still see which symbols occur together. Can you fill in a missing member?

**In the largest test we filled every genuine gap. We also supplied answers for most pairs that had no possible partner.** The very clue that helped with the first question misled us on the second. The reader kept the colors on which a pair differed. That gives a unique answer even when the two sets overlap in a forbidden way.

Consider red with blue and red with green. The reader cancels the shared red and proposes blue with green. Every pair of those mixtures shares a color. None could be the combination of the others. More true examples can reinforce that false answer.

There is a further limit. Even if we know every genuine group, we can change the hidden coloring so a different member acts as the product throughout a given example. Deciding whether a group exists, filling a gap in it and identifying the product each need their own test.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X1.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Comparison](../../../results/geometry_of_number/role_blind/comparison.html) · [Raw results](../../../results/geometry_of_number/role_blind/run/report.json) · [Replay](REPLAY.md).

### What the observer got

**HYPOTHESIS.** The earlier [anonymous test](../anonymous/PROTOCOL.md) supplied a directed table and a coordinate addition rule. Here each nonempty subset of d ingredients is a site. The observer gets anonymous sites and probes of an apparatus wired with the visible groups. No roles, binary coordinates, factor list, total order, test membership or answer key enter prediction. The world, instrument and task have changed. This is a test of a **supplied pattern of overlaps**, with no claim that the lattice discovered that pattern.

**PRELIMINARY / EXPLORATORY.** Each visible group has an oscillator with adaptive bonds to its sites. On fresh copies, push two sites together, subtract the readings from their separate pushes and add the quiet reading. At another site only groups containing all three contribute. The mixed signal was 0.01050675 live and 0.00623799 in the frozen control. Both cleared the noiseless detection threshold. The probe, its refinement and direct access to the visible groups have to yield the same lookup to pass the instrument checks. Consequently their common reader tied on every prediction. This tests measurement fidelity and supplies no evidence of an adaptive advantage.

**ALGEBRAIC IDENTITY.** The fixed reader searches for visible groups {a,x,y}, {b,x,z} and {c,y,z} on six distinct sites. Propose c for a,b when there is at least one witness and all witnesses agree. Each genuine group has even parity for each hidden ingredient. Combining the three equations cancels x,y,z twice each and leaves c = a XOR b. This calculation explains the pattern. The implementation searches the anonymous lookup without receiving the ingredients.

### Completion passes under the promise

**PRELIMINARY / EXPLORATORY.** There were 127 sites and 966 groups at d=7. The same last 242 groups in each ordering supplied 726 queries. We tested all three pairs from each, counting abstention as a miss. The six masks relabel and subsample one mathematical world. The counts share groups, pairs and sites. They are descriptive.

| Visible groups per mask | Correct on reserved pairs | False answers on incompatible pairs |
|---:|---:|---:|
| 241 | 1,134 / 4,356 | 1,737 / 30,618 |
| 483 | 3,957 / 4,356 | 11,121 / 30,618 |
| 724 · primary | 4,356 / 4,356 | 24,420 / 30,618 |

**PRELIMINARY / EXPLORATORY.** Every primary mask met both the completion criterion and the margin over the common-neighbor control, which got 874 / 4,356 in aggregate. This comparison covers one heuristic. It sets no ceiling on pairwise methods. Across the nested budgets at d=4 through 7, every unsuccessful held-out query was an abstention. At three quarters visible the smaller worlds gave 123/126, 381/414 and 1,365/1,368 correct. The chart includes every size.

### Validity fails and the product stays ambiguous

**PROVEN (Lean 4).** [RoleBlind](../role_blind_proof/README.md) proves the conditional completion result and a counterexample. It also gives a reversible change of reference point preserving the full set of unordered events and non-events. For each individual event, each member can play the output role in some compatible world. These choices need not be independent across rows. This is an ambiguity in the data, with no probabilities assigned.

**PROVEN (Lean 4) · Post hoc.** [Overcompletion](../overcompletion/README.md) explains the high error rate. For incompatible A,B let x be their intersection and y,z the two private parts. All three are nonempty. The true groups forming A, B and the union of y and z provide a witness. Every other witness gives the same answer. Thus on the complete table the rule necessarily answers every incompatible pair wrongly. A reader explicitly told it has the complete table could check membership directly. The result concerns this rule and this family.

**PRELIMINARY / EXPLORATORY · Post hoc.** A [full-table implementation check](../../../results/geometry_of_number/role_blind/full.json) using direct incidence under the first naming produced exactly the predicted false answer on all 30, 195, 1,050 and 5,103 incompatible pairs respectively. No new pulse simulations enter that check.

**PRELIMINARY / EXPLORATORY · Alternative tables.** Replacing four withheld groups preserved every visible group and all complete pair counts at each size. Predictions matched 48/48 original answers and 0/48 replacements. The replacements are outside the disjoint-union promise. This limits generalization to arbitrary relational systems.

### What observation should come next?

**HYPOTHESIS.** On independently hidden groups, ask if a second test using the pattern of visible neighbors can detect incompatible pairs before accepting a completion. Compare at matched coverage with the count of witnesses and a degree-only control. Withhold a fresh size, make predictions for every absent pair and include all genuine misses. Reject the proposed check if it only learns to abstain more often. Keep product direction separate.

### Provenance

- Source lock `bdba7e33eb8c71e6947f790038589eda4bf5ec77` · [bundle](../../../results/geometry_of_number/role_blind/run/lock.json) SHA-256 `b472953a0a2054101a9121f9ca0335ab8359f60e8189bcb09efaa125603e8c15`.
- Raw archive `82059e6105b96db73c1a71e3d587d23c17ba7298` · [manifest](../../../results/geometry_of_number/role_blind/run/receipts.sha256) SHA-256 `c5981c339543a0e5d80dc68f8da2987d80dbba28d9c1e34a50520ffd091cf185`. The original run and optimized replay matched across 106 files.
- Original [proof receipt](../role_blind_proof/receipt.json) SHA-256 `98339e633409f60b6965b0c0e821ed5d0e5bbb157e30a1c943eef94bbab522ef` · [post hoc proof receipt](../overcompletion/receipt.json) SHA-256 `05a3cec740cd271cc3dca77d513c1d56d5012a2b107475f839922b0166c60e09`.
- [Archive including the figure, timing logs and full-table check](../../../results/geometry_of_number/role_blind/SHA256SUMS) SHA-256 `adb312876fb0e52ea37a3ccca12147d9be83bced014ab595b70daf61176cbb5b`.
