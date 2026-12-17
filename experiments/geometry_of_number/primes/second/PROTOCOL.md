# Does seeing the first answer improve the follow-up?

## Story Emerging from the Data

Could we safely recover more complete inventories by waiting for the first answer before choosing the next question? A square can reveal the symbol for a double portion. Asking for the square of that double would waste a question. We will compare the best choices with and without the reply, and check whether simply skipping the double works as well.

## Technical Details & Receipts

**HYPOTHESIS · R-P5.** Prospective discrete test under the [R-P4 promise](../square/PROTOCOL.md). The endpoint is safe identification of the entire count table. We isolate the informational consequence of feedback by allowing only the choice of the second query to depend on the first reply. Both readers can use both answers to decide. The cost matched here is 2 exact lookups, with no matched planning-time claim. No new physical state, clock, response filtering, coherence capital, neural substrate or training. The prior living and frozen dynamics are untouched. No inference about physical adaptation, general integer primes, ordering, distribution or RH.

### Inputs and isolation

**HYPOTHESIS.** Use the same 8 masked sources and 1 symmetric source as R-P4. Bind the archived inputs and reused code to 667e1b38004cbd01bab18f7236ec365dd34655b9. Inputs 317300…317307 have 21 visible unordered products with distinguished output. The symmetric control has all 25 disjoint products. There are no visible squares. Each nonsingleton has a visible decomposition. The observer knows the two-family promise, and receives only visible triples. Site labels serve only as handles. No prior-study answers, numerical site order, mask identity, metadata, true key, hidden rows or held-out statistics are used as cues.

Fresh views use [the previous relabeler](../square/panels.py) with default_rng(518000 + 2i + j), i = 0…8 in the order above, j = 0,1. Permute anonymous slots, then row order, then randomly swap operands independently. Practice only on the disjoint 11-row tree with seeds 517998 and 517999. Replay and retain the latter fixture, excluded from assessment. Require fresh seeds and labeled SHA-256 fingerprints after sorting operands and rows against base inputs, previous study views and earlier new views. Undo the labels to check every policy lottery and semantic output for agreement across relabelings. These are repeated finite structures. Source arithmetic is intentionally shared.

Evaluate both possible types on every view. The binary key contains all nonzero binary vectors in 4 dimensions. The packed key contains the nonzero vectors of a 2-dimensional box of cap 3. All 12 possible directed pairings (a,A),(b,B) of the 4 singleton sites, modulo exchange of coordinates, are scored separately. Their packed counts are (a+2A,b+2B) on binary subsets. As [shown in R-P4](../square/README.md), these exhaust the admissible inventories. Nonoutputs are singleton sites. Propagating disjoint unions through the visible rows gives all 15 nonempty subsets. Under the packed key only the two low singleton sites and their union have squares. Their results are the corresponding high sites and their union. Binary admits no square.

### Decisions and exhaustive search

**HYPOTHESIS.** Given a site x, the oracle returns the anonymous slot with doubled count vector or ABSENT, certifying there is no such slot in the complete bounded table. This includes the identity of a hit. Missing visible facts are never treated as certified absences. Enumerate all 15 × 14 ordered distinct queries as mutually exclusive transcripts in each world. The exact response is deterministic, so repetition or stopping early cannot improve the optimum. Never pool replies between branches. All strategies use exactly 2 lookups.

For each transcript retain exactly the proposed inventories agreeing with both replies. Issue an inventory only on uniqueness, a generator set only on unanimity over unit slots, and a family only on unanimity over types. Otherwise abstain on that endpoint. Compare a claimed inventory's full 15-row count matrix with truth under one common column permutation. Score wrong, correct and abstained separately for each goal. A decided family or generator set earns no partial credit toward an inventory.

Assign integer mass 12 to binary and 1 to each packed assignment, total 24. This puts equal weight on the families. For each objective separately (inventory primary, generator set and family secondary), first site x, possible first reply a and second choice y ≠ x, partition the models giving a by the reply to y. Let V(x,a,y) total the mass of groups unanimous on that objective. These commitments are maximal under zero error for every compatible key. Compute exact scores

- Fixed = max over x,y of Σₐ V(x,a,y).
- Adaptive = max over x of Σₐ max over y of V(x,a,y).

The fixed choice cannot depend on a. The adaptive menu depends only on x and a after planning from visible facts. Store every action value and all maximizing choices. A deterministic tree specifies one second choice for each reachable reply to its first question. Count optimal trees by multiplying the numbers of tied continuations at a fixed first site and summing over optimal first sites. No extra multiplicity for unreachable histories. Randomizing cannot exceed the maximum. To avoid label preference, choose uniformly among maximizing ordered pairs for fixed, and uniformly among maximizing first sites then maximizing continuations for each observed reply for adaptive. Evaluate these lotteries exactly. Score all 3 endpoints for each policy, including optima for the other objectives.

Controls use the same decoder and oracle. **Random** chooses a uniformly random ordered pair of distinct sites. **Two roots** chooses 2 distinct uniform nonoutputs without replacement before seeing replies. **Skip** chooses a uniform nonoutput, then a uniform different nonoutput excluding the returned site on a hit. It uses no model enumeration for query selection. These controls distinguish feedback from the benefit of selecting likely inputs, and planning from skipping a known double.

### Exact expectations before assessment

**ALGEBRAIC IDENTITY · Under this promise.** Binary can never be certified. Along any two-miss path remove one singleton from each queried support. At least 2 potential lows remain. Making them low yields both misses under a packed interpretation too.

Fixed distinct singletons identify 6 of 12 packed inventories. Both hit in 2. With only one hit, its partner outside the queried pair fixes the other pairing in 4 cases. A returned partner equal to the other question leaves the remaining roles undetermined. A singleton with a two-site support containing it identifies 4, comprising 2 joint hits and 2 cases where the second site's exclusion fixes the other low. A disjoint singleton and pair identify none. No combination of larger supports alone distinguishes the 2 matchings.

Adaptive starts with singleton x. The 6 hit cases each leave just the orientation of the other 2 singleton sites open. Asking either remaining singleton separates the candidates. After a miss, a different singleton y isolates 2 additional cases when it returns a high other than x. A hit returning x leaves 2 assignments. Another miss is ambiguous. A two-site question after this miss cannot split the matchings. Starting with a two-site support isolates at most 2 assignments on a hit and 2 more on a miss by asking a constituent. Starting with larger support wastes the first question. Hence 8 of 12 packed is the sharp limit. Uniform randomization of the simple strategies is symmetric across packings.

For generator sets, a two-site hit after a singleton miss can also establish the set in 2 cases without fixing the matching. A two-site first question can certify at most 2 sets counted by assignments on each branch. The set limits are also 6 and 8. Family coverage is limited to 10 of 12 for both designs since at least one pair of low sites with both matchings can avoid both queries, and distinct singletons attain it.

### Verdict, verification and custody

**HYPOTHESIS.** Aggregate views equally, assignments equally within packed, and report families separately and with equal weight. Report conditional minima and maxima across fixed view-key pairs after averaging over the exact policy lottery. Report all 18 views together (primary), the 16 masked views and the 2 symmetric views separately. No independence assumption, p-values or population claim.

- **Inventory gain** requires strictly higher correct balanced inventory coverage for the inventory-optimal adaptive policy than the inventory-optimal fixed pair, strictly positive gain on each packed view-key pair and no decrease on any binary key. Ties or new errors withhold the benefit.
- **Units gain** and **family gain** require strict improvements between their respective exact optima. **Beats skip** requires strict inventory improvement over the simple skip rule.
- Every PASS requires zero wrong inventory, set and family commitments in all policies and hidden worlds. Otherwise report HONEST NULL. Fail closed on invalid sources, overlapping view identities, inconsistent responses, impossible histories, budget, equivariance, replay or score mismatches. Keep negatives and every attempt.

**HYPOTHESIS · Procedure.** Bounded cold review, disjoint development tests in ordinary and optimized Python, clean local Git lock with pre-run bundle SHA-256, then deterministic local CPU assessment. Retain raw view keys, policy menus, candidate tables, all branches with decisions, summary, SHA-256 sidecars, timing and peak RSS. Recompute all results from raw receipts, compare every deterministic byte on optimized replay and obtain a fresh independent reconstruction from committed data. No shared edits.
