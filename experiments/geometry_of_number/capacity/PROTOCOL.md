# How much of a sequence survives in the connections?

## Story Emerging from the Data

A single touch can leave a trace that helps the lattice answer a later question. We will write several different things into the same lattice and ask one question about all of them. Can we still find each answer, and does the strongest response favor the earliest or the latest touch? We will also write each item by itself at the same time it appeared in the sequence. If an item survives alone and disappears in company, ordinary fading cannot explain the whole loss.

## Technical Details & Receipts

**HYPOTHESIS · R-U4.** An observer told how many writes occurred can recover the complete unordered set of their products with a common cue from a single vector of velocity slopes after a phase reset. A stricter question asks if the rank of the answers reveals the full sequence, earliest first. The table is wired into the dynamics. External storage of the sequence plus a table lookup solves the task exactly. The test addresses retrieval at fixed delays and known load. It cannot establish absolute capacity, natural recall without reset, or generality beyond these histories.

### Inputs and split

**HYPOTHESIS.** Use the [R-U2](../universes/PROTOCOL.md) positive control, a complete XOR table of order 16 with seed 96416 for anonymous IDs. Use all prefixes of each of the following sequences, plus all prefixes of each **full reversal**. The exact forward and reversed sets match at full length. At smaller lengths their memberships can differ.

- Odd parity class in order 1, 2, 4, 8, 7, 11, 13, 14. The first four form a binary basis.
- Block in order 1, 2, 3, 4, 5, 6, 7, 8. The first seven plus the identity close under XOR.

These are fixed examples, with shared symbols, repeated prefixes and symmetries. No sampling or independence assumption. The development fixture is order 8, seed 31, sequences 1, 2, 4 and 1, 2, 3 and their full reversals. No held-run tuning, fit, learned reader or resampling. Load 1 repeats a known result. Only the repeated-write dynamics at order 16 are new.

### Dynamical controls

**HYPOTHESIS.** Use the signed incidence, dimensionless product flow, free capital and conditional continuous ascent bridge in [R-U2](../universes/PROTOCOL.md) unchanged. Specifically δ = Bθ, θ̇ = −Bᵀ(K sin δ), K̇ = η[(I₁(K)/I₀(K)) cos δ − K/4]. Free capital is Σ[K cos δ − U(K)] with U(1) = 0 and U′(K) = K I₀(K)/(4 I₁(K)). Start with zero phases and unit strengths, η = 1. Add +.9 radians at one site per slot. Evolve each slot for 16/n, checkpoints (0, .25, 2, 16)/n, RK4 at double base frequency. Carry both phases and strengths forward untouched between writes. Reset phases only on disposable read clones. Compute external jumps by differencing recorded capital before and after kicks and resets, using n² times the initial strength for the initial alignment, less its maintenance. The signed read kicks are external instantaneous velocity probes on disposable copies. Their changes in capital follow from the same formula. No work cost enters the retrieval score.

For every slot also simulate a matched living history omitting all other pulses, with identical total time including preceding silence, and a never-written history. Compare frozen unit and double strength writers (η = 0), living strengths replaced by their mean, one shared permutation of all row strengths seeded by [96416, 4], and inverse permutation restoration. All reads have zero base phase. Preserve velocities, trajectories and checkpoints. Check finite records, positive continuous strengths, correct drive sequence, fixed controls unchanged, autonomous checkpoint capital loss ≤ 10⁻⁹, restoration error < 10⁻¹⁰ and discrepancy < 10⁻⁶ from the direct reset derivative −Bᵀ diag(K)B on living histories. Failure stops interpretation. Development tests halve the integration step and reverse the clone order.

### Blind readout and decisions

**HYPOTHESIS.** Measure the R-U2 Richardson slopes from ±.02 and ±.01 radian cues for every site on every read clone. Grade every nonidentity cue outside the written prefix. At load k there are 4(15−k) graded queries. The reader sees the cue and its response vector, plus k for set size only. Rank all outputs except the cue by increasing slope, including the identity and written sites. Abstain if the gap at the requested boundary is ≤ 10⁻⁷. Ties inside a selected group are allowed for membership. Grade the first choice separately with the same gap at rank one. Never break a tie by ID. All abstentions count as misses.

- At each load require all age-matched solitary queries correct, all frozen and mean controls tied at the set boundary and restored scores identical. Failure blocks the controlled claim at that load. Require every live set correct and at least one permutation-control miss for exact set recovery. Report every load independently even after failures.
- For k ≥ 2 test full chronology separately. Require the same controls, every live set exact with adjacent target slopes increasing in write order by more than the gap threshold, and at least one permutation-control chronology miss. Test strict first-choice priority for newest and oldest separately by requiring every first choice at that load to follow that rule with controls passed. Report per-slot first choices and set inclusion. These are descriptive exactness criteria.
- Report histories separately and stratify by whether any target coincides with a written site. Such overlap can make some questions easier or harder, and the mix varies with load. At full load the odd set maps to itself for every eligible cue. Those queries alone cannot distinguish the product rule from identifying the written set. Compare a simple additive diagnostic using the silent slope plus the sum of each age-matched solitary slope minus silence. This diagnostic requires additional histories. Matching outcomes leave superposition a viable explanation. A direct weighted derivative uses the full strength state and the wired table. Neither diagnostic is evidence of a superior memory mechanism.

**PRELIMINARY / EXPLORATORY.** Raw live velocity axes are signed amplitude, prefix, history, cue, output. The history batch contains the four joint sequences, then all solitary slots grouped by sequence, then silence. Control reads use only the four joint sequences. The shared runner records source locks, deterministic replay and receipt hashes.
