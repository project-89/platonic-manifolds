# What changes when a connection weakens?

## Story Emerging from the Data

The earlier clocks that missed their deadline had a very weak connection. Did the connection give up too soon, or was it carrying a disagreement the clocks could not resolve? We will choose it early, rewind to that moment and compare what happens when we strengthen it, help a different connection or simply wait.

Next, we will test whether experience can leave a trace after motion disappears. Two listeners receive the same sequence of disturbances except that we exchange the order of the middle events. Both hear the same ending. Let the hands fall quiet. Probe the same hand in both listeners. If the response differs, transplant the connections and see whether the difference travels with them. We will also test simple ways of keeping track of the events.

## Technical Details & Receipts

**HYPOTHESIS · R-G1 intervention, then R-H2 memory.** Locked, deterministic, descriptive operational decisions on these finite cases. No training, test-informed choices, exclusions, population claims or significance tests. Separate development fixtures. All outcomes including ties count. See [weak intervention specification](WEAK.md) and [prior study](../living/PROTOCOL.md). Run both experiments regardless of a scientific null on the first. Stop on an instrument error and preserve the attempt.

**PROVEN (Lean 4) under premises.** The prior [Foundation bridge](../../../docs/geometry_of_number/LEAN.md) at Foundation delivery `e8c700f5854039655f18c672d0daee133d08f711` supplies the product gradient, aligned CliffordCLR and instantaneous autonomous capital balance. As in [flow.py](../living/flow.py), B has one row per product with signs +,+,− including multiplicity. In dimensionless model units, δ = Bθ in radians, R(K) = I₁(K)/I₀(K), U′(K) = K/(4R(K)) and U(1) = 0. Free capital F = Σ[K cos δ − U(K)]. Phase velocity is −Bᵀ(K sin δ). Living strengths follow K̇ = R(K) cos δ − K/4. In fixed controls K̇ = 0. Support is fixed. Every arm starts at unit strength except the explicit double-strength read control. For positive K on undriven intervals the continuous capital rate is nonnegative. Finite steps, intervention jumps, memory and resolution require separate checks.

**HYPOTHESIS · Instrument.** Use [the same RK4 simulator](../living/study.py), positive stage strengths, unwrapped angles, finite saved quantities, per-interval checkpoint capital loss tolerance 10⁻⁹. Save states, strengths, capital, autonomous rate, step counts and mean-strength integrals. At every external intervention account for the instantaneous signed change in F separately (a model quantity, no claim about actuator energy). In memory, write jumps are explicit. Clamp, swap, uniformization, permutation and probe jumps are differences of capital at saved states. For instance total jump into a read trial equals its initial F less the corresponding living wash F, or frozen wash F for the frozen writer. Distinguish that jump from a running reward. All reads fork clones.

### R-H2 · Write

**HYPOTHESIS.** The world is a fan of true products h × aᵢ = bᵢ, with a common operand, disjoint factors and outputs. Its arithmetic is supplied. Only two rows A,B receive events. Other rows couple through h. Randomize the site labels. Widths 4 and 8 use NumPy default_rng seeds 95204 and 95208, respectively, 32 mirrored pairs per width. These are variations of the same motif. The graded unit is a pair. The development fixture uses seed 43. No fit or tuning on assessment histories.

**HYPOTHESIS.** Beginning at zero phases, write each event as an instantaneous phase kick Bᵀu. Controls use the same kicks and durations. In each pair draw amplitudes a, b, c independently uniform on [.25,.55], [.30,.55], [.12,.25]. Balance opening direction s and first listed orientation q across ±1. The second listener reverses q. The five events specify u on A,B as follows.

| Event | A | B | Time before next event |
|---|---:|---:|---:|
| Opening | sa | sa | .08 |
| Split | qb | −qb | .68 |
| Reversal | −qb | qb | .36 |
| Shared ending | c | c | .20 |
| Shared ending | −c | −c | wash |

**HYPOTHESIS.** The scripted next event selects the side whose first split had the same sign as the opening, A for sq positive and B otherwise. This scores a known bit of relational history. No future event is delivered or used as a drive. Both listeners have the same pulse multiset and magnitude at every time. Reflection symmetry of the fan exchanges A and B throughout paired runs. The answer could be computed directly from the first two signed events. This is a controlled memory assay, not evidence of discovering a hidden arithmetic law or predicting an unknown environment. The working intuition is that earlier reinforcing turns cause larger phase errors, leaving weaker connections on the corresponding side.

### R-H2 · Read

**HYPOTHESIS.** Wash without drive for 0, 2, 8 (primary), 32 or 96. At each wait retain natural phases or reset to exactly zero with strengths retained. Nudge h in both directions with amplitudes .02 and .01 plus a quiet clone. Estimate signed derivatives as (4 × smaller central slope − larger slope)/3. Read at delays 0, .125 (primary), .5 and 4. Use fourfold temporal refinement through .5, then the base step rule. Select A when the response of b_B exceeds that of b_A by more than 10⁻⁶, B for the reverse. Everything within that floor is a tie and earns no credit. This is a hand-specified differential sensor. Positive paired recovery requires BOTH listeners correct.

**HYPOTHESIS · Separate operational decisions per width.** Require each width to pass for a combined pass.

1. **Recall** requires ≥90% correct pairs after the common reset at the primary times. The deadline and floor guard against credit for arbitrarily small transient residues.
2. **Localization** requires recall, exchange of signed responses with swapped K, restoration on returning them, and ties throughout for erasure to the per-trial mean, relocation of A,B to two unused rows, frozen writing at K=1 with living reading, and a blank fixed K=2 reader. The inverse swap uses the original copies. Compare frozen-only reading of the stored strengths as a separate test of the need for ongoing plasticity. Since K is the only state besides the phases, swapping it after a reset transplants the entire remaining state. The informative test is whether the history wrote anything readable at all.
3. **Natural visibility** requires recall, maximum paired phase difference below 10⁻⁸ radians after wash, ≥90% naturally correct pairs, and all ties when keeping those phases with mean-only strengths. A reset-only success cannot count as spontaneous washout.

**HYPOTHESIS · Error checks.** Match paired total strength to 10⁻⁹ at each wait. Require maximum discrepancies below 10⁻⁶ for paired write F jumps, paired primary quiet integrated mean strength, swapped and restored primary margins at every read time, and the primary frozen-read derivatives against exp(−t Bᵀ diag(K) B)e_h. The blank K=2 reader tests any uniform strength explanation. Development tests halve the steps, reverse the arm order and check clone independence. Track late margins even below the decision floor. Ties there mean operational loss, not exact mathematical erasure.

**HYPOTHESIS · Comparators.** At primary times also grade quiet phase differences, a history-independent label constant within pairs and balanced across them, direct K_B−K_A, the analytic fixed reader and the explicit opening-times-split rule. From events only, score counts, last pulse, a signed trace vᵢ ← exp(−Δt)vᵢ + uᵢ and an accumulator wᵢ ← exp(−Δt)wᵢ + vᵢ² from zero at the end of the write. Choose the greater A vs B score. These simple comparators cannot exhaust recency models. No superiority claim over a direct history register, an optimal estimator or any other substrate.

### Provenance

**HYPOTHESIS · Custody.** Use a fresh git archive of the full `living` and `trace` source directories. Bind every file to its pre-run commit before executing [run.py](run.py). Save a JSON lock, per-case NPZ trajectories and JSON decisions, SHA-256 manifest, timings and Darwin peak RSS. Rebuild decisions from raw data and repeat under optimized Python. Record the bounded independent reviews and retain failures. All assessment results remain PRELIMINARY / EXPLORATORY.
