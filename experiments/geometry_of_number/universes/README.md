# When a product and its reverse look alike

## Story Emerging from the Data

Can two mathematical worlds look identical at rest and still respond differently to the same question? We built balanced product tables that disagree about some answers. Their usual pairwise summaries matched exactly. Touching both inputs together made the correct output visible in every case we checked. Fixed connections did just as well.

Then we separated the touches. We nudged one hand and let the system go quiet. Later we asked with a different hand, without giving the reader the identity of the first. The changing connections retained enough information for many of these questions. The exact rule mattered.

One world made a striking mistake. Every time the delayed reader missed, it found the missing input that would produce the question we had just asked. It had effectively answered a division question. When we completed a particular set of exchanges in the table, those mistakes disappeared. In that world, applying the same symbol twice undoes its effect, so the forward and reverse answers coincide.

That suggests a more precise question for the next test. Can we separate a memory of composing two symbols from a memory that tells us how to undo the first? Every product was already wired into these systems. The experiments tell us how we can read the wiring and a temporary change to it.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U1 and R-U2.** [Interactive comparison](../../../results/geometry_of_number/universes/comparison.html) · [Protocol](PROTOCOL.md) · [Replay](REPLAY.md). Full finite tables, repeated queries, deterministic descriptive checks. No statistical inference. The new structural tests are the `two` and `closed` tables at n = 16. The n = 8 versions are exact relabelings of development controls. The other four operations were examined during development. All trials are retained.

### What the measurement forgets

**PROVEN (Lean 4) · [LatinGram](lean/README.md).** Under the full ordered Latin premises, BᵀB = 3nI − 2J with J the matrix of ones. Any common function of that matrix gives identical results at a fixed n. Uniform linearized phase response is one application, assuming the stated smooth dynamics. The proof does not equate the full tables, unequal strengths or nonlinear measurements.

**PROVEN (Lean 4) · [Interaction](interaction/README.md).** For distinct inputs a,b and an outside site j, give both inputs equal pulses u, then subtract both separate effects. If each ordered pair occurs once, the queried pair commutes, and strengths are initially one, the remaining instantaneous velocity is 2(sin(2u) − 2sin u) at their product and zero at other eligible sites. It is negative at our pulse sizes and vanishes to first order. An observer limited to the unweighted Gram misses a signal present in the original row law. This result needs no global associativity, Latin property or plasticity.

### What the finite tests found

**PRELIMINARY / EXPLORATORY · Fresh structures at n = 16.** The [tables](TABLES.md) start with bitwise XOR. Exchanges in two or three pairs of blocks preserve the identity, diagonal and Latin balance. The second construction restores a⋆(a⋆b)=b for every pair, even though (a⋆b)⋆c and a⋆(b⋆c) disagree on 768/4,096 triples. The first construction has 608 such violations. A larger count of grouping failures coexisted with better delayed retrieval in this comparison.

| Measurement | Two exchanges | Three exchanges |
|---|---:|---:|
| Simultaneous, living | 105/105 | 105/105 |
| Simultaneous, each fixed control | 105/105 | 105/105 |
| Delayed, reset hands | 202/210 | 210/210 |
| Delayed, natural settling | 202/210 | 210/210 |
| Delayed, only edited entries | 8/16 | 24/24 |
| Delayed, reassigned strengths | 10/210 | 10/210 |
| Delayed, either fixed writer | 210 ties | 210 ties |
| Delayed, remove strength differences but keep residual phases | 210 ties | 210 ties |
| Delayed, score against transplanted donor | 202/210 | 210/210 |
| Direct weighted matrix | 202/210 | 210/210 |

**PRELIMINARY / EXPLORATORY · Simultaneous.** [Joint trials](../../../results/geometry_of_number/universes/joint/report.json) used every unordered distinct nonunit pair. Both input locations are available. Subtract the two single-pulse positions from the paired positions at t=.25/n for u=.8. All six tables at both sizes passed finite retrieval, even the count-preserving broken comparison. This is a read of a supplied relation. No living advantage appeared.

**PRELIMINARY / EXPLORATORY · Delayed.** [Memory trials](../../../results/geometry_of_number/universes/memory/report.json) used all ordered distinct nonunit pairs. Write a with a .9-radian kick, evolve to t=16/n, and then probe b. The observer chooses the least responsive output excluding only b, with a tie floor of 10⁻⁷. The observer does not know a. Maximum remaining phase magnitude on the two fresh tables was below 1.30 × 10⁻⁹ radians. Explicitly resetting the hands and allowing natural settling gave the same counts. Both tables passed the 80% retention and 20-point shuffle-lead criteria. Exact delayed retrieval failed on `two`. Its high aggregate score includes many unmodified cells.

**PRELIMINARY / EXPLORATORY · Boundaries.** A direct weighted matrix matched the delayed measurement within 4.26 × 10⁻⁸ and made the same number of correct choices. A register holding a plus table lookup solves every question. A swap transfers the only remaining state after reset, so donor agreement checks consistency. Each query receives its own clone. Storage capacity, interference and a benefit over a direct register remain untested. The n = 8 checks reproduced 34/42 and 42/42 for two and three exchanges. The cyclic addition development control at n = 16 was associative yet scored 72/210 with 100 ties. These observations preclude using this accuracy as an associativity test.

### Reading the misses

**PRELIMINARY / EXPLORATORY · Post hoc.** On the two-exchange table, each of the 8 delayed misses selected the unique x solving a⋆x=b. For example, in standard audit labels, 2⋆1=7 but the read returned 3, and 2⋆3=1. Reversing which operand came first gave the correct 7. These are table labels, unrelated to ordinary integer multiplication. For every miss the true output c satisfied b⋆c=a but a⋆c differed from b. The same pattern occurs on the single-exchange development table. [Row-level misses](../../../results/geometry_of_number/universes/reverse.json) · [Diagnostic code](inspect_results.py).

**HYPOTHESIS.** A delayed probe may mix the response for a product with that of its inverse question. Freeze the current reader and predict those errors on other untouched tables where the two operations disagree. Vary inverse behavior independently of grouping where possible. Perfect retrieval when the answers coincide cannot identify the direction of computation.

### Verification

**PRELIMINARY / EXPLORATORY.** Ten tests in both Python modes. The independent optimized replays matched all ten scientific files byte for byte. [Pre-run audit and fixes](REVIEW.md) · [Independent rescoring](POST_RUN_REVIEW.md) · [Manifest](../../../results/geometry_of_number/universes/SHA256SUMS).

- [Latin proof](lean/LatinGram.lean) and tables `d91041ac944ea3493d21c5fa672be6b7b203733e`
- [Interaction proof](interaction/Interaction.lean) and pre-run lock `8d6fb93b0f27ea994c14b20e734ee565e7a90555`
- Numerical trials `c62b11a824d5bd1721f0203d5c901639f4936e5b`
- Pre-run bundle SHA-256 `b5f941d89029b7f663d7d62f6c060924d11f493284cad0b1b0b1bbb273de4001`
- Full results manifest SHA-256 `cc3c33a853ad966cbdd53ef99b32adb9f7a12d01ef83eb0508a3758d4931bc2c`
