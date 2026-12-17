# Where a square can settle the question

## Story Emerging from the Data

Can choosing the right symbol to square tell us which multiplication table we have, without making more mistakes? **Yes, and a simple rule did as well as comparing all the possible tables.** Pick at random among symbols that never appear as the result of a visible product. Finding a square settles the kind of table, but even a trustworthy report that the square is absent leaves both explanations open. If the goal is to name all the ingredients, ask about the square of a product of two candidates instead.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P4.** [Preregistration](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent audit](POST_RUN_REVIEW.md) · [Exact scores](../../../../results/geometry_of_number/primes/square/run/report.json) · [Interactive comparison](../../../../results/geometry_of_number/primes/square/square.html) · [Replay](REPLAY.md).

### What the question buys

**PRELIMINARY / EXPLORATORY · Target vs random PASS.** One lookup asks for the square of one anonymous symbol in the complete bounded table. A hit returns the result's anonymous label. ABSENT certifies that there is no result inside the box. Mere omission from the visible products supplies neither answer. The reader knows that the hidden table is either **binary** (4 ingredients, each usable once) or **packed** (2 ingredients, each usable up to 3 times).

Under the packed key, the targeted question certified the family 50% of the time, compared with 20% for a random symbol and 35.26% for a random visible input occurrence. Under the binary key, every strategy abstained every time. With equal family weights the target answered **25%** of cases versus **10%** for a random symbol. None of the certificate rules made a wrong family, generator-set or individual-generator commitment. The rate of errors among issued binary decisions is undefined because there were none.

| One square unless indicated | Packed family certified | Worst fixed packed case | Both generators certified, packed | Family certified, equal weights |
|---|---:|---:|---:|---:|
| Maximize compatible square hits | 1/2 | 1/2 | 0 | 1/4 |
| Uniform among nonoutputs | 1/2 | 1/2 | 0 | 1/4 |
| Most frequent operand, uniform on ties | 1/2 | 0 | 0 | 1/4 |
| Uniform symbol | 1/5 | 1/5 | 1/15 | 1/10 |
| Uniform operand occurrence | 238/675 | 13/42 | 19/350 | 119/675 |
| Uniform product of two singletons | 1/6 | 1/6 | 1/6 | 1/12 |
| No question | 0 | 0 | 0 | 0 |

**Better than simple · HONEST NULL.** The target and nonoutput lotteries coincide on every view. Frequency tied their mean but could miss with certainty on a fixed key. For example, in [view 418000](../../../../results/geometry_of_number/primes/square/run/418000.json), slots 1 and 14 tie for highest frequency. Both can be doubles if the units are 9 and 10. Randomizing over all 4 nonoutputs protects against this. The random operand control weights repetitions. Its packed success was 17/48 on the masked sources and 17/50 on the fully symmetric source. Each method pays the same lookup cost. Enumerating hypotheses takes extra planning work.

**Both families · HONEST NULL.** Forcing a targeted miss to mean binary would answer every case, at the price of getting 1/2 of packed cases wrong. That is 1/4 of cases at equal family weights. The safe rule declines those misses.

**Target recovers set · HONEST NULL.** A successful singleton query identifies one specific generator. The full set remains open. A successful two-singleton product query identifies both. Neither observation specifies all counts.

### A concrete reading

**PRELIMINARY / EXPLORATORY.** In the same [view](../../../../results/geometry_of_number/primes/square/run/418000.json), 1, 9, 10 and 14 are the nonoutputs. The visible product of slots 1 and 14 is slot 12. These are alternative replies to separate questions, each starting with the same visible data. Numbers here are labels.

| Reply | Binary possible? | Packed assignments left | Possible generator sets | Certain generators |
|---|---|---:|---:|---|
| No question | Yes | 12 | 7 | None |
| Square of 1 certified absent | Yes | 6 | 4 | None |
| Square of 1 returns 9 | No | 2 | 2 | 1 |
| Square of 12 returns 4 | No | 2 | 1 | 1 and 14 |

Knowing the result label matters. A yes alone for slot 1 would leave 6 packed assignments. Learning the high partner 9 reduces this to 2. For slot 12 a hit already fixes the low pair, and the returned high pair still leaves both ways to match them.

### Why the bound is exact

**ALGEBRAIC IDENTITY · Conditional on the promised boxes and masks.** Each nonsingleton has a visible decomposition. Following these decompositions expresses every site uniquely as a nonempty subset of the 4 nonoutputs. The packed units must occur among these singleton sites because a unit cannot be a sum of two nonzero vectors. Their doubles must also be singletons. To form a doubled unit from distinct nonzero summands would require the same unit twice. Hence every packing assigns 2 low roles to the units and 2 high roles to their doubles. There are 6 low pairs, each with 2 matchings. Swapping coordinate axes creates no new inventory.

The binary table admits no square. A packed site admits one exactly when its subset contains only low roles. A singleton hits 6 of 12 assignments, a pair hits 2, and larger subsets hit none. Every certified absence is compatible with both families. No zero-error reader can decide on a miss, so no distribution over one question can beat **1/2** mean packed coverage. The worst assignment cannot do better than that mean. Uniform choice among the 4 singletons hits 2 of them for every assignment, attaining the bound even in the worst case. Any deterministic choice has a defeating assignment. Visible frequency differences can break a tie between sites but convey no information about their hidden roles.

For full generator-set identification only a pair hit suffices, giving a maximum of **1/6** on the packed side. There are always at least 2 possible inventories. Outside the two-family promise even a hit need not certify this family. For example, weights 1, 2, 4, 8 on the same singletons give a one-dimensional box with counts 1…15 that preserves the visible disjoint products and can reproduce a singleton square.

### Scope and verification

**PRELIMINARY / EXPLORATORY.** This is a discrete identifiability test. It reuses the 8 masked structures from [R-P3](../rescue/README.md) and adds 1 symmetric mask with all 25 disjoint products. There are 2 fresh anonymous relabelings per source, including row shuffles and operand reversals. All decisions and lotteries agreed after undoing the relabelings. Each of the 18 views has 1 binary key and 12 packed assignments, for 18 binary and 216 packed worlds. All 15 one-question alternatives and the no-query reference were recorded separately for each world, totaling 3,744 branches. These are exact comparisons on shared evidence. The trials are dependent. The development tree is excluded.

The promise, complete coverage of nonsingleton outputs and reliable replies are essential. This tests no new physical mechanism. Prior living measurements and frozen controls are untouched. No claim about adaptation, integer prime identities, ordering, distribution or the Riemann hypothesis follows.

**PRELIMINARY / EXPLORATORY · Custody.** All 7 development tests passed in ordinary and optimized Python. The [clean run](../../../../results/geometry_of_number/primes/square/run-run.json) took 0.356 s and 36,438,016 bytes peak RSS. The [optimized replay](../../../../results/geometry_of_number/primes/square/run-replay.json) took 0.337 s and 36,667,392 bytes. All 22 deterministic files matched byte for byte, including the manifest. Raw rescoring reproduced the report in both modes. The [independent checker](independent.py) also reconstructed the hypotheses by exhausting possible singleton vectors without assuming a packing rule. It matched every decision and aggregate.

- Clean lock `8f06aff352e7984ec847a22bc08226bf7d616065` · [Pre-run bundle](../../../../results/geometry_of_number/primes/square/run/lock.json) SHA-256 `9ecf2a8f13667c83a9bd6d839f2404d236d665be8003177770036da4bcf63177`
- Raw commit `0b13d25e9d819db00c212ef2c419ae9b3fd7e5b1` · [Deterministic manifest](../../../../results/geometry_of_number/primes/square/run/receipts.sha256) SHA-256 `356421b5446e2022dc4b6fbc22658bd408ab57bedc3a37f0b22fafb4f69971fe`
- [Report JSON](../../../../results/geometry_of_number/primes/square/run/report.json) SHA-256 `575c29a7b30e4ff8ea62134f3eacc5095e57a77aedba619712785088da383137`
- [Results checksums](../../../../results/geometry_of_number/primes/square/SHA256SUMS) SHA-256 `9a796cb031123fc93d4720a571e074a6cec5ef4739317222324b2e40b764d548`
