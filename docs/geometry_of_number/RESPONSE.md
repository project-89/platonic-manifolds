# The geometry of response

*The Riemann notebook · From a number at rest to a word in context*

## Story Emerging from the Data

When a bell falls silent, has it lost the shape that gave it its voice? One way to find out is to strike it again. Now imagine that each strike can change the connections inside the bell. Its next sound might tell us something about its past.

We had a version of that question in arithmetic. We gave each number a clock. Every multiplication rule could agree when all the hands pointed straight up. Had we lost every distinction?

**The answer depends on what we can touch and what we can see.** We found a case where touching a single hand is enough. One clock stands for a building block, another for its square and another for its cube. All begin together. Nudge the first hand. If the clocks restore agreement by sharing the corrections allowed by those rules, the turns that remain reveal how many copies went into each product. Nobody had to tell the experimenter how far to move the other hands.

There is a catch. The relationships were already present in the wiring. Even fixed connections can reveal them. And on a closed cycle the same kind of lasting response can vanish altogether. A system might reveal its structure as it moves, then hide it again when it settles.

We have now tried this on tables with the names removed and some answers held back. With enough facts left in the wiring, the movements revealed every hidden answer. Giving fixed connections the same total pull reproduced every choice.

We also changed the order of events that the clocks experienced. After their hands came together, the connections still carried a trace. We could read it by tapping a shared hand. Swapping the connections exchanged the answers. Eventually the trace grew too faint to read.

Then we tried mirror images. Imagine pushing a system to the right, then forward, then up. In its mirror the last push goes down. Afterward we set every moving part to the same starting position. The response to an infinitesimal touch anywhere was the same in both systems. Yet a pair of touches in perpendicular directions made their shared partner move opposite ways.

Why? As the earlier movements overlapped, the strength of the connections around a triangle changed more in one direction than in the other. The ordinary reading adds opposite directions together. The paired touch measures their difference. Averaging each connection with its reverse made the distinction disappear.

This gives us a precise question for language. Let different histories change the connections. Clear the recent activity and whisper the same word. If the replies differ, move the learned connections between the listeners and ask again. **Does the reply travel with the connections?** That part remains open.

## Technical Details & Receipts

### What exactly did we disturb?

**HYPOTHESIS · Measurement design.** Define the initial state X, including phases, orientations, bonds, traces and clocks. Fix a drive, the way it enters, an observer h, a delay t and a common source of randomness. Let y(t, ε) = h(Φₜ(X, ε)) be the observation after perturbing the drive or initial state. The susceptibility χ(t) is the derivative of y with respect to ε at zero. Each input direction gives a column, each measured output a row. Different instruments can see different information.

| Intervention · scope | What changes | What we can ask |
|---|---|---|
| ALGEBRAIC IDENTITY · Prime phase | All multiples move according to a supplied factor count. | Can an outside observer read the count? |
| HYPOTHESIS · Local impulse | Only one anonymous hand starts displaced. | What motion propagates through the products? |
| HYPOTHESIS · Relation | Change a strength, a preferred angle or one visible fact, separately. | Does that intervention exert a force? What changes on the next probe? |
| HYPOTHESIS · History | Match recent activity but vary the retained connections. | Can the same input predictably reveal the past? |

**ALGEBRAIC IDENTITY** · Identical complete states with identical future dynamics, inputs and random draws have identical responses. A hidden memory requires some difference to survive. Equality of the visible outputs alone leaves room for it. Record the baseline, the transient, the settled output and the response to a later event separately.

### Turn a prime direction

**ALGEBRAIC IDENTITY** · For a positive integer n write vₚ(n) for its count of prime p. Give each prime an independently addressable angle θₚ. Set zₙ = exp(i Σₚ vₚ(n) θₚ). Each sum has finite support. Counts add on products, so zₐᵦ = zₐ zᵦ. At θ = 0 every zₙ is 1. A small turn of the axis for 2 moves the hand of 12 twice as fast as the hand of 6. An axis for 3 moves both equally.

**PROVEN (Lean 4)** · [PhaseResponse.lean](../../experiments/geometry_of_number/response/PhaseResponse.lean) checks the derivative along one real parameter for any starting unit phase z and assigned speed m. Taking m = vₚ(n) gives

```text
z(s) = z exp(i m s)       z′(0) = i m z       −i conjugate(z) z′(0) = m
```

**PROVEN (Lean 4)** · The factorization theorem in that file also proves that the entire complex product check conjugate(zₐᵦ) zₐ zᵦ is unchanged by the coordinated turn, for every probe strength and even from imperfect starting positions. The [Clifford bond](../../experiments/geometry_of_number/clifford_cycle/Triangle.lean) takes its real part. At matched bond strengths and parameters the agreement-driven update sees no difference. The speed readout uses a common phase reference and an input channel already indexed by the prime. This gives a calibration, leaving discovery of those channels open.

**ALGEBRAIC IDENTITY** · In this particular family the mixed second derivative is `−v_p(n) v_q(n) z_n`. Given the phase and first slopes, it adds no independent information. A response that changes with history could behave differently. Higher derivatives in chosen coordinates are not automatically intrinsic curvature.

**PROVEN (Lean 4)** · The [triangle](../../experiments/geometry_of_number/choice/README.md) lives in a different arithmetic. Its generator must obey u³ = 1. For any fixed positive period k, a differentiable complex path with u(s)ᵏ = 1 throughout has zero derivative. The separated and coincident choices can both exist with no infinitesimal motion between them through exact solutions. The prime-phase construction on positive integers does not solve the choice problem on the finite cycle.

### Touch just one clock

**ALGEBRAIC IDENTITY** · For a visible product A × B = C write the signed angle error as δ = θ_A + θ_B − θ_C. Its agreement score is cos δ. At perfect agreement a phase displacement with signed error slope d gives a first derivative of zero for the score, even when d is large. The signed sine has derivative d. The cosine has second derivative −d². A genuine multiplicative rephasing has d = 0 and preserves the score at every order. One insensitive instrument can make those cases look the same.

**PROVEN (Lean 4)** · [Impulse.lean](../../experiments/geometry_of_number/response/Impulse.lean) checks an example with distinct sites. Give A a unit of infinitesimal displacement. The product rule subtracts the same correction y from each input and adds it to the output. The response has the form (1−y, −y, y). If it restores the relation, 1−2y = y. The final slopes are **(2, −1, 1)/3**. The second factor turns backward. Moving A and C together by design would give (1, 0, 1) and no correction.

**ALGEBRAIC IDENTITY** · For the [living law](PROGRAM.md), write b = (1,1,−1)ᵀ and τ(t) = ∫₀ᵗ K(s) ds along the unperturbed aligned trajectory. The linear response to an initial vector x is u = x − b(bᵀx)(1 − exp(−3τ))/3. The error bᵀu decays at rate 3K. A change of K alone at agreement supplies no angular force because sin δ = 0. It can change the time course of a *later* kick. Changing the preferred angle inside the sine supplies a different intervention.

[Compare a local nudge, a supplied turn and a change of bond strength](../../experiments/geometry_of_number/notebook/response.html)

### A power chain without names

**PROVEN (Lean 4)** · Give the receiver only the rows A × A = B and A × B = C. Nudge A alone. If y and z are the signed corrections from those rows, the resulting slopes are (1−2y−z, y−z, z). A appears twice in the first row. The corrections leave a + 2b + 3c = 1 for slopes (a,b,c). At restored agreement b = 2a and c = a+b. Thus

```text
                  A       B       C
Initial nudge     1       0       0
Final slope      1/14    2/14    3/14
```

**PROVEN (Lean 4)** · [power_chain_impulse](../../experiments/geometry_of_number/response/Impulse.lean) derives the second line under these conditions. In the limit of small disturbances, it is the ratio of responses that survives. At zero disturbance the clock hands still coincide. We provided the operation, the role of each site, a signed correction law and a phase observer. A could stand for any generator, including a composite. The response establishes relative repetition within these rules. It cannot identify a particular prime or an absolute size.

### What all the nudges can recover

**PROVEN (Lean 4)** · Let B now denote the matrix of all visible rows, with +1 per input occurrence and −1 for the output. Let column j of P be the response to a unit kick at site j in a shared real phase frame. Suppose every linear combination Px of the responses satisfies both conditions.

- BPx = 0. The endpoint obeys the visible additive constraints.
- Px = x − Bᵀy for some y. All net corrections come from the signed product rows.

Then [impulse_rows_iff](../../experiments/geometry_of_number/response/Impulse.lean) proves that a proposed row r satisfies rᵀP = 0 exactly when rᵀv = 0 for every v with Bv = 0. The reason is that row corrections leave every such v component unchanged. An additive input must come back intact. This is precisely the real additive test used by the [anonymous product control](../../experiments/geometry_of_number/anonymous/PROTOCOL.md). It does not grant uniqueness if multiple candidates pass.

**ALGEBRAIC IDENTITY** · Under these assumptions P is the orthogonal projector onto ker B because the endpoint lies in that space and the correction is perpendicular to it. The operator depends on the relations and the site metric. Directions in its range can mix under a change of basis. Extracting independent prime labels needs extra structure or calibration. With all rows of a finite group present, any real additive v vanishes because every element has finite order. Missing rows can create false degrees of freedom. A zero response may leave every candidate tied.

**ALGEBRAIC IDENTITY · Conditional dynamics.** For R-G1, use unwrapped angles and differentiate at an aligned trajectory with no continuing external drive. Assuming a smooth flow on fixed support, the phase response u obeys

```text
θ̇ = −Bᵀ diag(K) sin(Bθ)
u̇ = −Bᵀ diag(K(t)) B u
```

The derivative of K multiplies a zero sine. The phase contribution to the first variation of the alignment-driven bond update is also zero. Bonds can continue to move along the base trajectory. A kick can reveal their current arrangement before it causes any first-order change to them.

**ALGEBRAIC IDENTITY · Sufficient condition.** Write Q for the orthogonal projector onto ker B and w = u − Qx. Then Q u remains Qx. If B has a nonzero singular value, let λ be the smallest positive eigenvalue of BᵀB. For nonnegative K with k(t) = minₑ Kₑ(t),

```text
½ d‖w‖²/dt = −Σₑ Kₑ (Bw)ₑ² ≤ −k(t) λ ‖w‖²
‖w(t)‖ ≤ exp(−λ ∫₀ᵗ k(s) ds) ‖w(0)‖.
```

A divergent integral suffices for convergence to Qx. If B = 0 the kick stays unchanged. If bonds fade, the bound may say too little. This calculation concerns the linearization first and its long-time limit second. It does not exchange those limits, prove a discrete integrator converges or guarantee that arbitrary finite displacements stay on the same angle branch.

**ALGEBRAIC IDENTITY** · When all edges have identical K(t), u(t) = exp(−τ(t) BᵀB)x. A fixed-bond control at matched accumulated coupling traces exactly the same linear response. At finite τ the matrix exponential is invertible, so no nonzero candidate row vanishes exactly. Finite-time rankings and limiting identities are separate tests. Unequal histories can affect the intermediate motion even when the endpoint is identical. This is why [R-H1 and R-H2](PROGRAM.md) measure both the response while it unfolds and the response after agreement returns.

### Which responses could identify a prime?

**PROVEN (Lean 4)** · Suppose each prime in a finite inventory occurs on its own. Suppose too that the exponent columns span every real additive assignment compatible with the visible products. The [endpoint proof](../../experiments/geometry_of_number/prime_endpoint/README.md) uses the same signed corrections as the impulse theorem. Under its exact endpoint conditions, the observed rows are an injective linear image of the factor counts. Separate an outside direction from any mix of other directions. Along it, the first observed point beyond zero is the single copy. This test recognizes a role without using the label.

**PROVEN (Lean 4)** · At a finite wait, take the exact full matrix exponential just described. The [finite-response proof](../../experiments/geometry_of_number/finite_response/README.md) shows that every row still has its own independent direction, even a composite. Exact mixtures of those rows cannot identify a product. A reader might still use information in the relative strength of the responses. An experiment that filters out rapidly fading modes has to count the filter as part of its method.

### Reading a hidden product

**PRELIMINARY / EXPLORATORY · R-H1.** Start identical clocks at zero. Withhold a pair and its reverse before connecting them. Repeat from the same start, nudging each clock separately in both directions, measuring every signed turn. Now every symbol has a row of responses to those nudges. Add the rows for the operands and find the nearest result row. This external reader knows how composition works. The [experiment](../../experiments/geometry_of_number/living/README.md) asks whether the motions carry enough information for it to succeed.

**PRELIMINARY / EXPLORATORY** · In the dense masks, living responses recovered 0, 55, 322 and 336 of 336 products after delays of 0, 0.5, 2 and 6. Every dense answer was already forced under the additive rule. Sparse masks gave 87/336 at the last delay. Fixed unit bonds at the same delay got 54, then matched all 87 when we let them pull for the same accumulated strength. The [comparison](../../results/geometry_of_number/living/comparison.html) shows both budgets. [Protocol](../../experiments/geometry_of_number/living/PROTOCOL.md) · [Independent rescoring](../../experiments/geometry_of_number/living/POST_RUN_REVIEW.md) · [Replay](../../experiments/geometry_of_number/living/REPLAY.md).

**PRELIMINARY / EXPLORATORY** · The symmetry goes deeper than a tie in the final score. At every measured delay, even the wrong answers and ties agreed with fixed connections after the time adjustment. This gives us a simple explanation to rule out in a memory experiment. A listener that replies sooner may just be responding faster to everything.

### A memory with a deadline

**PRELIMINARY / EXPLORATORY** · In [the intervention](../../experiments/geometry_of_number/trace/WEAK.md), choosing the weakest connection early and helping it resolved an extra 21 of 67 qualifying starts by the later deadline. Five extra resolutions were collapses. This separated the ability to settle from the ability to preserve distinctions.

**PRELIMINARY / EXPLORATORY** · Could a weak connection itself preserve a distinction? In [the history study](../../experiments/geometry_of_number/trace/README.md) every product shared an operand. The listeners received matching opening and closing events. We exchanged the two middle events. One side was first pushed farther from agreement. Its connection weakened relative to the other side. When the common operand was later nudged, the less responsive output identified that side.

**PROVEN (Lean 4)** · The [fan pulse corollary](../../experiments/geometry_of_number/trace/lean/README.md) explains the first movement. On this table each output belongs to one product. After an exact reset, a pulse of ε at the common operand gives output velocity Kᵢ sin ε. Exchanging strengths reverses the velocity difference. The finite-delay measurements still need an experiment.

**PRELIMINARY / EXPLORATORY** · Natural settling left a maximum paired phase difference below 10⁻¹³ radians by wait 8. Both histories were read correctly in 64/64 pairs. Explicitly zeroing the phases gave the same score. Frozen writing followed by living reading gave ties throughout. Living writing followed by frozen reading retained every answer. These controls separate writing from reading. Because the strengths are the only hidden state, the transplant after reset is a consistency check. Direct access to the strengths solves the problem too.

**PRELIMINARY / EXPLORATORY** · Waiting before asking and waiting after asking both mattered. The trace fell below threshold by wait 96. Even at wait 8 the responses tied if measured 4 time units after the probe. Read the [comparison](../../results/geometry_of_number/trace/comparison.html) alongside the [protocol](../../experiments/geometry_of_number/trace/PROTOCOL.md) and [replay](../../experiments/geometry_of_number/trace/REPLAY.md). This was a designed binary question. Generalization to richer histories is open.

### When grouping changes the answer

**PROVEN (Lean 4).** For a complete balanced table, adding up which symbols share each product in the signed pairwise summary loses the rule. [The underlying theorem](LEAN.md) concerns a specific summary. Give both operands equal pulses. Measure how each other hand starts moving. Subtract what each pulse did by itself. At unit strengths, when the queried orders agree and the product is a third site, the extra term picks out exactly that product.

**PRELIMINARY / EXPLORATORY.** We [tried both questions](../../experiments/geometry_of_number/universes/README.md) with the products already wired in. Simultaneous retrieval gave 105/105 on each new 16-symbol structure, even with frozen strengths. We then nudged the first input and waited. After a reset, the reader saw only the second input and the signed response. Mean-only strengths gave ties, while the retained strengths yielded 202/210 and 210/210. [See the controls](../../results/geometry_of_number/universes/comparison.html).

**PRELIMINARY / EXPLORATORY · Post hoc.** Every miss in the first new structure picked x such that a⋆x=b when the question asked for a⋆b. For example, 2⋆1=7 there. The reader picked 3, for which 2⋆3=1. In the other new structure the same operation applied twice always undoes itself. Multiplication and this reverse question agree, even though changing brackets can change a product. These are custom operations on anonymous labels.

### When a mirror leaves a trace

**PRELIMINARY / EXPLORATORY.** The [three experiments](../../experiments/geometry_of_number/inversion/README.md) separate two questions. Did a history leave a distinction in the strengths? Does this particular probe reveal it? Try the [interactive comparison](../../results/geometry_of_number/response/comparison.html) and switch between living strengths, averaging opposite directions and swapping histories.

**PROVEN (Lean 4).** On a closed commutative triangle the [paired quaternion observation](../../experiments/geometry_of_number/orientation_proof/README.md) reads the excess strength around the triangle in one direction over the other, scaled by the squared sine of the pulse angle. Reversing the ordered weights negates that signal and fixes the linear incidence measurement. This theorem concerns a snapshot.

**PRELIMINARY / EXPLORATORY.** One XOR triangle experienced a sequence of orthogonal pushes ending with opposite signs. After a reset the joint probe recovered the sign and site on 12/12 primary presentations. These were relabelings. A control averaging each strength with its reverse gave 12 ties. The widest spacing during writing left the normalized signal at 1.42 × 10⁻⁷, close to the threshold of 10⁻⁷. We supplied the orientation frame, the ordered inputs and the product table.

**PRELIMINARY / EXPLORATORY.** In the scalar study we predicted every choice, including 96 inverse answers and 762 ties. Only 912 of 1,770 were products. The [conditional formula](../../experiments/geometry_of_number/inversion/lean/README.md) explains why the two candidates can tie. Repeated writes also interfered. Every wrong set included the first writer itself in place of a missing answer. Adding age-matched isolated traces reproduced the selections. [Protocols, limitations and replay](../../experiments/geometry_of_number/inversion/REPLAY.md).

### Can two turns survive together?

**PRELIMINARY / EXPLORATORY.** Think of two records that share a moving part. Once everything is still, can we reverse one record without changing the other? In the [two-turn study](../../experiments/geometry_of_number/directional/README.md), we could. Exchanging only the older triangle’s connections with their reverses flipped its reply. The other kept its direction. Both stayed readable at the chosen error budget on 8/8 disjoint and 24/24 shared-site histories per wait. A sum of separate responses predicted every clean choice.

**PROVEN (Lean 4).** The [measurement bound](../../experiments/geometry_of_number/directional_proof/README.md) gives a reason to separate storage from observation. With these probes on the reset XOR table, only the expected site can produce a transverse reply. Measurement noise alone can strengthen a rival while weakening that reply. Giving the reader the site removes the rival part of the error budget.

**PRELIMINARY / EXPLORATORY · A missed distinction.** When we wrote opposite turns at the very same place, the sign always pointed the way the earlier turn went. But strong replies meant reinforcement and weak ones meant opposition. After seeing those cases, we used separate measurements of each turn in isolation to predict four possible sizes and signs. A [calibrated reader](../../results/geometry_of_number/directional/collision.json) with access to the site and schedule distinguished 4/4 histories per wait. This raises a question for a fresh test. How much timing information did the calibration supply?

**PRELIMINARY / EXPLORATORY · Parallel in arithmetic.** In the [prime precision study](PROGRAM.md) the earliest large drop in accepted counts was mostly a refusal to report correctly rounded answers. In both tests the reader could hide distinctions. The memory reader discarded magnitude, while the arithmetic reader demanded a close reconstruction. These are different failure mechanisms and the noise scales have different units.

### Reading two turns without the time

**PRELIMINARY / EXPLORATORY.** We put the clock out of sight. Could an old calibration tell us what happened on two visits to the same place? In the [memory study](../../experiments/geometry_of_number/turn_code/README.md) the reader knew which clocks to touch and that there had been two visits. We gave it the signed size of one reply. On all the shorter schedules it recovered both directions in order, even allowing for the stated measurement error. On the longer schedules the second visit left a fainter trace.

**PRELIMINARY / EXPLORATORY.** Try changing the delay in the [measured replies](../../results/geometry_of_number/turn_code/comparison.html). At wait 3 the calibration is becoming stale. Updating it using extra measurements restores robust recovery. At waits 6 and 12 even the updated rule can confuse different turns. At the very same cue, a reversal after a short wait and a repeat after a long one can both give a reading of .001839254 within the allowed error.

**PROVEN (Lean 4).** The [overlap argument](../../experiments/geometry_of_number/turn_code_proof/README.md) tells us when to stop adjusting the reader. If different histories admit the same reading and the observer knows the same things in both cases, every definite answer to that reading fails in at least one case. The full state could still distinguish them.

**PRELIMINARY / EXPLORATORY.** Time also changes the conditions under which the next memory is made. Just before the return visit we shifted every connection by the same amount, leaving the differences between them intact. On conflicting turns the weaker background let the later turn dominate. The stronger one favored the earlier turn. The clean reversal was consistent, yet some replies in the weaker condition were too small to trust at the promised precision. The change could affect both the new writing and how much of the old trace survived it.

### When a square is missing

**PRELIMINARY / EXPLORATORY.** In the [prime study](PROGRAM.md), checking proposed counts against every visible product recovered many rejected answers. On sparse tables the same strategy admitted more errors. Could we settle the issue just by measuring more precisely?

**PROVEN (Lean 4).** Consider two possible inventories for the very same labels. In one, each ingredient can appear only once. In the other, what looked like a separate ingredient can be a double portion. Every multiplication fact in the first inventory survives the change. Only the second allows a particular ingredient to be multiplied by itself to give the disputed one. If that fact stays hidden, a reader given only the shared facts cannot guarantee which inventory it has. [The construction and proof](../../experiments/geometry_of_number/packed_proof/README.md) use whole counts throughout.

**HYPOTHESIS.** This gives the experiments different next steps. Memory needs another way of observing the stored state when the readings overlap. Arithmetic needs access to a missing fact when two complete explanations fit exactly. In either case we can ask how to spend a single extra observation.

### What the returning force tells us

**PRELIMINARY / EXPLORATORY.** We tried the [extra measurement](../../experiments/geometry_of_number/second_probe/README.md). Imagine two visits to the same clock. We turned it one way and later turned it back. A little more rest and two turns the same way could have left the very same noisy reply. On a copy of the resting state we nudged a single clock and measured how hard it pulled back. The answers were far apart. The connections had kept changing during the rest, giving a clue to the conditions under which the second turn was written.

**PRELIMINARY / EXPLORATORY.** The [new question](../../results/geometry_of_number/second_probe/comparison.html) protected all turns at 7 of 14 delays, one more than any rule could cover by repeating the original measurement. Both fixed rules protected 102 of 168 individual histories. The gain came from protecting more combinations completely at shorter waits. At the five longest waits, even the new measurement could leave opposing histories indistinguishable. Using the actual mean strength in place of the local measurement preserved the decisions.

**PROVEN (Lean 4).** The [test for shared readings](../../experiments/geometry_of_number/second_probe_proof/README.md) separates a limitation of a particular rule from a limitation of the available evidence. If every measurement can be wrong by a bounded amount, the same error may recur. This leaves open what repeated measurements can do when the errors are independently random.

### Which square would you ask for?

**PRELIMINARY / EXPLORATORY.** This time the earlier example has a twist. The observer knows the two kinds of inventories but cannot tell which letters stand for single portions and which stand for doubles. When the goal is to identify the kind of inventory, choose at random among the symbols that never appear as a product. In the [square study](PROGRAM.md), this simple strategy matched a search over every compatible table. Even a certified absence leaves both kinds possible.

**PROVEN (Lean 4).** Try asking for A squared, then AB squared, in the [example](../../experiments/geometry_of_number/square_proof/README.md). If A squared returns B, then A is a basic ingredient and B is a double. We still have to decide which of C or D is the other basic ingredient. Asking about AB succeeds less often. When it does succeed we learn that both A and B are basic. The best question depends on what we want to know.

### When a clock starts stronger

**PRELIMINARY / EXPLORATORY.** Start with weaker connections and give the clocks a longer rest. Start with stronger ones and shorten the rest. We chose the waits so that without a visit the clocks would finish with the same strength. What happens if someone visits early? The weaker start left a larger record, even though that record had longer to fade. A large reply could mean the second visit reinforced the first, or that the first already left a large mark.

**PRELIMINARY / EXPLORATORY.** On the [unfamiliar starts](../../experiments/geometry_of_number/strength_time/README.md), feeling how hard the first clock pulled back lost its earlier advantage. We could ask a clock we had never touched directly and get the same decisions. Repeating the directional reading and supplying the exact wait also tied the local tap on complete recovery. The first directional measurement still needs the original address.

### What stays fixed during silence?

**PRELIMINARY / EXPLORATORY · Follow-up.** Imagine two runners on the same route who slow down at the same hill. Their distance apart can shrink as they climb. If each runs at the same speed whenever they pass the same spot, the time between their passages stays fixed. In the quiet clocks, the connection strengths play the role of positions. We could see the difference in travel time only by opening up the simulation and inspecting each connection.

**PROVEN (Lean 4).** The [time coordinate](../../experiments/geometry_of_number/quiet_flow_proof/README.md) requires motion at a nonzero speed given by a common function of position, and a coordinate whose derivative is the reciprocal speed. Under those conditions each transformed connection advances at unit speed. The difference of forward and backward travel times around a triangle stays fixed. The proof covers the quiet part. An active visit can change the offset. Near a standstill a small measurement error can hide the difference.

**PRELIMINARY / EXPLORATORY.** In the [solitary controls](../../experiments/geometry_of_number/strength_time/QUIET_REVIEW.md), the early visit already left different offsets before the rest began. A visit made only at the end gave virtually the same response across matched starts. Change the wait below to compare those separate histories.

### When the first reply changes the question

**PROVEN (Lean 4).** Suppose the square of A comes back as B. In the [bounded tables](../../experiments/geometry_of_number/adaptive_square_proof/README.md) we are considering, B must already be a double. We know its square lies outside the table. The remaining possibilities disagree about C. Either C squares to D, or D squares to C. Asking for the square of C tells us which, even when the answer certifies that the square is absent.

**PRELIMINARY / EXPLORATORY.** In the [arithmetic study](PROGRAM.md), skipping the symbol returned by the first answer matched exhaustive planning. Try changing the hidden table below. In some cases the answers still leave multiple tables possible. Declining to decide is essential to the guarantee.

### Can a listener recover the hidden offset?

**PRELIMINARY / EXPLORATORY.** The observer hears a directional response and a restoring pull. The pull lets us estimate how fast the connections are moving. Divide a small distance by the local speed and we get an estimate of travel time. In [R-U10](../../experiments/geometry_of_number/offset_probe/README.md) this estimate tracked a hidden sum of time differences closely when the readings were clean. Try a long wait after a stronger start. At ordinary precision even opposite directions can sound alike. At finer precision the signs separate, although estimating the magnitude still poses a challenge.

**PROVEN (Lean 4).** The [overlap theorem](../../experiments/geometry_of_number/offset_bound/README.md) explains the limit. An observer who could receive the same readings from different histories must give an estimate acceptable for all of them. For a single real target, pairwise overlap of those acceptable ranges suffices. This is a guarantee for an observer with the whole family of possibilities.

**PRELIMINARY / EXPLORATORY.** The bottom rows below hold the readings fixed and change what the listener is asked to recover. After a second active visit, even the clean estimate of today's offset consistently missed the original one. Other ways to infer a past state remain open.

### What would guarantee every table?

**PROVEN (Lean 4).** Under the [finite promise](../../experiments/geometry_of_number/minimum_proof/README.md), ask for the squares of any three distinct candidate ingredients. If all three are absent, the table must be binary. Otherwise each hit identifies a double. With at most one ingredient left unasked, the replies determine the remaining assignment. Two absences can still leave the binary world and two possible pairings.

**PRELIMINARY / EXPLORATORY.** [The exhaustive search](../../experiments/geometry_of_number/primes/depth/README.md) also allowed every product of different symbols. The visible facts already tell us their shared ingredients. Only these can be duplicated in the product. A square query about that shared part supplies all the new information we need. Change the budget below to see why a better early result can coexist with the same worst case.

### When no one tells us which symbol is the product

**PRELIMINARY / EXPLORATORY · R-X1.** In the [anonymous experiment](../../experiments/geometry_of_number/role_blind/README.md), the joint push leaves a signal after subtracting both single pushes and adding silence. A remaining signal at a third site reveals a visible group. Adaptive and frozen couplings produced different strengths and recovered exactly the same groups. The apparatus was given the grouping and the reader was given the following search pattern.

**PROVEN (Lean 4).** When we see {a,x,y}, {b,x,z} and {c,y,z}, each repeated symbol cancels twice in the [hidden binary coordinates](../../experiments/geometry_of_number/role_blind_proof/README.md). If a and b have a partner, it must be c. Even the complete list of groups cannot tell us which of a,b,c is the product.

**PRELIMINARY / EXPLORATORY.** For the largest table with three quarters shown the rule got 4,356/4,356 genuine test questions right. It also answered 24,420/30,618 impossible questions. These counts repeat groups and masks. [Independent reconstruction](../../experiments/geometry_of_number/role_blind/POST_RUN_REVIEW.md).

**PROVEN (Lean 4) · Post hoc.** Imagine a red-blue mixture and a red-green mixture. They overlap and neither contains the other. The clue points to blue-green because red disappears twice. On the [complete table](../../experiments/geometry_of_number/overcompletion/README.md) every incompatible pair supplies such a pattern. More genuine groups can turn silence into a false answer. They can never supply a competing answer under this rule.

### When is a proposed partner legal?

**PRELIMINARY / EXPLORATORY · R-X2.** Take the same pair, sites 130 and 150. In each of two worlds, nine clues suggest 245. A reader checking only the strength of that suggestion would see the same evidence. A reader that looks further finds examples of that kind of group only in the world where it is legal. This illustration comes from the archived first mask and was selected afterward. [Full experiment](../../experiments/geometry_of_number/compatibility/README.md).

**PROVEN (Lean 4).** With correct landmarks, paths through groups that leave a particular comparison undisturbed reveal which points lie together. Count the points in neither list, only the first, only the second and both. If the four counts are positive, [the original disjoint-union law rules the pair out](../../experiments/geometry_of_number/cut_certificate/README.md). This last implication can fail when we change the law.

**PRELIMINARY / EXPLORATORY.** The reader recorded which patterns appeared in genuine examples. Sparse evidence left most decisions unresolved. With three quarters visible in the ordinary world, the check retained all 13,626 genuine completions and stopped all 110,490 false proposals. A fixed empty-cell check tied it there. The live and frozen instruments read the same groups. These results concern the reader.

**PRELIMINARY / EXPLORATORY · R-X2b.** The changed-rule test failed on a landmark tie. In the [fresh follow-up](../../experiments/geometry_of_number/compatibility_tie/README.md), swapping the tied names changed the original decision. The conflict check stayed correct on all 11,340 paired questions. Only the deliberately selected boundary exchange was tested.

### Which question settles a different prediction?

**PROVEN (Lean 4) · Conditional.** Suppose A and B allow our target while C and D forbid it. Ask about a group accepted by A and C. Whichever answer we hear, the surviving rules disagree about our target. Instead ask about a group accepted by C and D. Again half the rules survive, but now they agree. The [general criterion](../../experiments/geometry_of_number/question_proof/README.md) is to separate every pair of explanations that predict different outcomes.

**PRELIMINARY / EXPLORATORY · R-X3 and R-X3b.** In the [first test](../../experiments/geometry_of_number/ask_once/README.md) we let a pulse travel from the target to the rules accepting it and out to the other questions. The quietest question worked whenever the reader could finish its map. Two unfinished maps broke the test. In the [follow-up](../../experiments/geometry_of_number/ask_closure/README.md) each visible group could fill a blank using known readings at its other members. That saved every new map. All 192 four-law forecasts succeeded and none identified the governing law.

**PRELIMINARY / EXPLORATORY.** Now ask whether that last group is forbidden. The same rules still agree with each other, but we have reversed who says yes. That changes the connections carrying the pulse. The decisive signal can move from the quietest to the loudest among the evenly dividing questions. Choosing the largest departure from their median worked on all 960 reversed attempts. Frozen bonds tied. The [workbench](../../results/geometry_of_number/ask_once/comparison.html) lets you change the reply, the question and its wording.

**PROVEN (Lean 4) · Conditional.** [Reversal](../../experiments/geometry_of_number/question_closure_proof/README.md) preserves what a reply can teach us. In this family the distance of positive overlap from its midpoint detects a decisive balanced question. We supplied the possible laws and the way to read the signal. The proof leaves the later pulse ranking open.

### Can we discover the explanations?

**PRELIMINARY / EXPLORATORY · R-X4.** [This time](../../experiments/geometry_of_number/discover/README.md) we supplied a way to build explanations. The reader constructed the different tables that fit its evidence. It could ask about a new group or decline. When it compared the pair of motions for yes and no with the target pair in both orders, it found every decisive question and declined every impossible case. Frozen bonds tied live.

**PROVEN (Lean 4) · Conditional.** Imagine lights at the corners of a square. A side answers yes if its ends differ. Moving around the square must change the light an even number of times. Once we know two sides, asking about a third settles the fourth. The [loop proof](../../experiments/geometry_of_number/discover_proof/README.md) derives this from the rule that was supplied. Independent side answers lose the guarantee.

**PRELIMINARY / EXPLORATORY.** Try [removing a possibility](../../results/geometry_of_number/discover/comparison.html). Leave both sides unknown and exclude the table saying no everywhere. An imbalance appears, yet either answer still permits both outcomes. Following the strongest detectable difference wasted 672 questions across the restricted histories. The conservative decoder refused to guess afterward.

**PROVEN (Lean 4) · Post-run explanation.** When a binary target is disputed, a decisive reply must always copy it or always reverse it. With equally weighted possibilities and the prescribed initial velocities, [the initial acceleration difference](../../experiments/geometry_of_number/discover_acceleration/README.md) has maximum possible magnitude exactly then. A vote against the majority reduces the magnitude. A later reading requires a separate check.

### What if the rule is hidden?

**PRELIMINARY / EXPLORATORY · R-X5.** [Start with one table](../../experiments/geometry_of_number/unknown_rules/README.md). The reader identified which explanations remained possible at optimal mean cost. Half the tables still admitted several explanations. Next we removed the family list. Across tables the reader could test any group of answers for an even or odd number of yeses that stayed the same. It recovered the hidden relationship in every constrained panel at the primary budget. It accepted every exception to that relationship too. Fixed bonds and direct arithmetic tied.

**PROVEN (Lean 4) · Conditional.** In the complete family of 32 tables, every observation of up to 3 columns has the same relative frequencies as in the full set of 64. [The pattern appears across four columns](../../experiments/geometry_of_number/blind_rules_proof/README.md). Seventeen distinct valid examples determine it within this search language.

**PRELIMINARY / EXPLORATORY.** After 6 examples, 12 of 15 unrestricted samples left exactly one possible parity. Each such proposal ruled out 32 legal tables that the observer had not seen. [Follow the sample sizes](../../results/geometry_of_number/unknown_rules/comparison.html).

**PROVEN (Lean 4) · Post-run.** [A short-sample construction](../../experiments/geometry_of_number/small_sample_proof/README.md) explains why a single perfect fit can mislead. Pick any nonempty group of answers in advance. Six observations can make that group the sole surviving parity. A seventh can destroy every fit.

### When is an absence a clue?

Imagine a guide who usually visits a nearby room next. One door has been within reach again and again. The guide never enters. That makes the door worth trying, even though the guide could simply have walked past it. If every unvisited room was equally likely, we would have no reason to start there.

**PRELIMINARY / EXPLORATORY · R-X6.** In [the search](../../experiments/geometry_of_number/exception/README.md), equal and opposite pulls held each center still. The strength of each connection changed with how often and how strongly its candidate had been passed over. A common pulse read out that history. The system asked about weaker responses first. When the source favored nearby examples it needed 6.903 questions on average under the conditional probabilities, close to the optimum of 6.898. A running sum needed 6.899. The reader was given the probabilities. The full rule still took 15 checks to certify.

**PROVEN (Lean 4) · Conditional.** [Positive records](../../experiments/geometry_of_number/exception_proof/README.md) leave every unseen deletion possible. [The path likelihood](../../experiments/geometry_of_number/exception_likelihood/README.md) can make some more plausible. [Each mistaken ordering](../../experiments/geometry_of_number/exception_gap/README.md) costs the probability gap between the two candidates. Many small disagreements can coexist with almost equal search costs.

### Can the reader learn which absences matter?

A guide who often takes short steps might prefer nearby rooms. Or most choices might be nearby. To tell those stories apart, remember the choices the guide had as well as the ones they made.

**PRELIMINARY / EXPLORATORY · R-X7 and R-X7b.** In the [hidden-source study](../../experiments/geometry_of_number/hidden_source/README.md), the living reader received the ordered examples and a distance-based procedure. It identified 1,073 of 1,080 strong-source histories and 298 of 720 in a fresh weaker setting. The original recognition criterion failed on the weaker test. Search passed in both. Moving the preference learned from shuffled visits onto the intact route raised expected cost from 7.209 to 7.834 questions and from 7.895 to 7.994. A running count adjusted for available choices performed about as well as the living reader.

**PRELIMINARY / EXPLORATORY · Post-run.** The search used a whole response profile. The separate direction label ignored shifts within half a bit of uniform. Among 421 subtly biased walks classified as neutral, 402 shifts pointed the right way. Counts got 403. This comparison selects cases using the true source and does not repair the failed recognition test.

**PROVEN (Lean 4) · Conditional.** [Available choices](../../experiments/geometry_of_number/hidden_exposure/README.md) give the correct expectation for fair draws under a uniform hidden deletion. [Knowing the guide](../../experiments/geometry_of_number/hidden_mixture/README.md) has strictly positive search value when plausible guides disagree strictly on the order of a pair.

### Can a living map survive a flood?

Imagine learning the bends of an unfamiliar river with all place names and distances hidden. Suddenly a flood reverses travel from neighboring banks to opposite banks, and later the water recedes. A learner that only counts recent moves forgets the river during the flood; an ungated learner welds opposite banks together and tangles its map.

**PRELIMINARY / EXPLORATORY · R-X8 (overall FAIL, 3/5 gates passed).** In [the river-flood study](../../experiments/geometry_of_number/river_flood/README.md), a coupled $S^3$ Nematic-Lohe + shifted-nucleation `CliffordCLR` lattice with a living posture oscillator achieved the lowest overall forecast loss (`0.3693` nats) across 160 fresh anonymous worlds and passed all physical conservation, numerical refinement, causal-ablation, and coherence-gating gates (Gates 1, 3, and 4). Relative to the strictly matched `ungated_clr` control, coherence gating preserved substantially more post-flood ring structure (`0.738 → 0.417` versus `0.753 → 0.051`, `+0.366`, `p_holm = 0.00012`) and cut post-flood forecast loss by `0.0995` nats (`p_holm = 0.00012`). Yet the overall conjunction failed: Gate 2 missed 5/30 checks (`spectral_counts` by `0.00069` nats on `all` despite `p_holm = 0.00030`, plus 4 single-mode flood/switch comparisons widened by Stage-1 alignment erosion and posture drift in 9/40 episodes), and Gate 5 missed `cum_counts` (`smooth = 2.0`, `0.0365` vs `0.0491`) on uniform walks. On the secondary far-first diagnostic, attractive sensory bridges failed (`0.6778` vs `0.5461` for EWMA counts). [Independent audit (`VERIFIED WITH CAVEATS`)](../../experiments/geometry_of_number/river_flood/POST_RUN_REVIEW.md) · [Interactive comparison](../../results/geometry_of_number/river_flood/comparison.html).

**PROVEN (Lean 4) · Conditional.** [RiverAscent.lean](../../experiments/geometry_of_number/river_flood_proof/README.md) verifies 31 declarations (`0 sorry`, standard axioms only) covering continuous-time spherical Nematic-Lohe + shifted-nucleation `CliffordCLR` joint free-capital ascent, kernel-certified $S^3$ Bessel response positivity, instantaneous coherence-gated nucleation/rejection at $K = 0$, the reduced-pair developmental threshold ($A > 2 k_{\text{obs}}$), and posture ascent and work accounting.

### When addition and multiplication clash

Pure multiplication lets you swap the names of different primes without violating a single product. Introduce addition alongside multiplication, and the two operations refuse to commute: stepping by one and then scaling lands ahead of scaling first and stepping after. Flat couplings and ordinary circular rotations collapse under that clash.

**PRELIMINARY / EXPLORATORY · R-X9 (overall FAIL, 4/6 gates passed).** In [the arithmetic curvature study](../../experiments/geometry_of_number/arith_clash/README.md), a living three-sector lattice (unit-sphere site spins $Q$, $SO(D)$ gauge operators $R$, and Foundation unshifted `CLR` bonds $K$) operated on 144 disjoint scrambled modular arithmetic worlds with zero neural networks and zero supplied labels. It passed Gates 1, 2, 4, and 6: strict free-capital ascent (`min_dF = +1.99e-6`) and step-halving convergence; `96.60%` out-of-sample arithmetic accuracy on corrupted prime fields (`54/60` worlds `100%`-exact, beating all 5 classical and 6 ablated controls at `p_holm = 0.00011`, with `abelian_so2` at `0.0%` exact multiplier recovery); causal bond-memory forks (`94.81%` preserved vs `36.82%` distribution-matched scrambled, `p_holm = 0.00003`); and `32/32` (`100.0%`) exact anonymous `{2, 3, 5}` multiplier recovery and ordering on $\mathbb{F}_7$ after adding one parity dimension from `SO(6)` to `SO(7)` (`p_holm <= 0.00108`). Two gates failed honestly: in Gate 3, living `CLR` cut median Yang–Mills commutator error `14×` (`0.045` vs `0.631`, `p_holm = 0.00556`) and median lie weight `36×` (`0.006` vs `0.218`, `p_holm = 0.00030`) versus memoryless `huber_flow`, yet `huber_flow` tied discrete top-1 accuracy (`97.54%` vs `96.60%`, `p = 0.707`) and `tukey_flow` accuracy (`87.34%`) missed `p_holm < 0.01` at `0.01079`; in Gate 5, prime $\mathbb{F}_{17}$ jumped from `60.42%` (`SO(6)`) to `100.0%` (`16/16` at `SO(9)`), while composite $\mathbb{Z}_{15}$ in `SO(6)` split into `10/16` exact CRT direct sums, `3/16` mod-5 / near-mod-5 quotients (`PR = 4.0`), and `3/16` frustrated configurations (`75.76% < 80%`). [Independent audit (`VERIFIED WITH CAVEATS`)](../../experiments/geometry_of_number/arith_clash/POST_RUN_REVIEW.md) · [Interactive comparison](../../results/geometry_of_number/arith_clash/comparison.html).

**PROVEN (Lean 4) · Conditional.** [ArithClash.lean](../../experiments/geometry_of_number/arith_clash_proof/README.md) checks 39 declarations (`0 sorry`, standard axioms only, Foundation pin `8ba896d6a1a05bea18e46e680930f38a9d06ddd2`) covering modular affine commutation, Abelian/`SO(2)` prime-field collapse, blind multiplier uniqueness from gauge conjugation, a constructive non-Abelian `SO(6)` Galois witness, CRT/determinant lifting, exact Cayley orthogonality, unified 3-sector continuous free-capital ascent, and Foundation's `4/r` critical lie-pruning bifurcation.

### When crystals refuse to collapse into shadows

Quartic Nematic spreading treats two symbols sitting on top of each other the same as two symbols standing cleanly on opposite sides of a sphere. Replacing that blind spot with $O(D)$-invariant InfoNCE Boltzmann self-distinguishability separates colliding sites without distorting antipodal geometry, testing whether the same living gauge lattice avoids quotient shadows, heals from online jolts and betrayals, and discovers non-arithmetic three-dimensional symmetries of tetrahedra ($A_4$) and cubes ($S_4$).

**PRELIMINARY / EXPLORATORY · R-X10 (overall FAIL, 3/6 gates passed).** In [the faithful-crystal study](../../experiments/geometry_of_number/faithful_crystal/README.md) (`184` disjoint worlds, `PRODUCTION_SEEDS = 300001..300184`), the InfoNCE-augmented living 3-sector lattice passed Gate 1 (12/12 conservation `min_dF = +1.18e-7`, `balance_err = 3.06e-13`, bit-exact restorations and matched fork snapshots, `dt = 0.04→0.02` refinement `Δacc = 0.0` on both `F_19` and `S_4`), Gate 4 (8/8 online perturbation tests: violent `eps = 2.0` curvature kick snapped back to `100.0%` and `comm_err = 1.96e-6` vs `frozen_r` `79.04%` and `2.17`; uniform 2-edge betrayal from settled `K >= 1.054` cauterized to `W_bet/W_true = 0.092` vs Huber `0.347` and kept `98.20%` accuracy and `comm_err = 0.288`, `p_holm <= 0.00526`, with `F_13 w0` imperfect at `43.59%`), and Gate 6 (3/3 matched step-1250 3D-symmetry causal bond-memory tests: `live_fork = 95.89%` and `preserved_k_held = 95.10%` vs `scrambled_k_held = 57.07%`, `p_holm = 3.0e-5`, `AUC_K = 0.9983`). Primary shadow collapse fell from `38/40 (95.0%)` under Nematic (where `344/560` $A_4$ queries broke ties below `1e-8`) to `0/40 (0.0%)` under InfoNCE (`p_holm = 8.73e-11`, `all-obs` secondary `0/40` in both arms), and corrupted prime fields reached `100.0%` (`32/32`, `comm_err = 0.076` vs Huber `0.848`, `W_lie/W_true = 0.0104` vs Huber `0.329` and Tukey `0.310`). Three gates failed honestly: Gate 2 tied `frozen_k` on clean composites (`95.16%` vs `95.06%`, `p_holm = 0.877`) and hit studentized bootstrap denominator collapse on four super-converged geometric comparisons (`19/20`, `19/20`, `18/20`, `40/40` positive, `p_holm = 0.215–0.718`); Gate 3 missed only repaired `huber_irls_procrustes` on lookup accuracy (`93.31%`, `7+/0-`, `p_holm = 0.0604`); and Gate 5 had 3 imperfect $S_4$ worlds (`w0, w1, w17`), missing `tukey_flow` accuracy (`93.92%`, `p_holm = 0.283`) and `huber_flow` partial `rel_err` (`0.100` vs `0.350`, `37/40` wins, `p_holm = 0.0310`; `huber_flow` accuracy `99.25%` vs `97.15%`, `p = 0.294`). Across reported splits, `3,878/5,472` (`70.87%`) composition queries had both true constituents observed; on unseen-constituent subsets `live_infonce` answered `351/375` composite, `298/298` prime, and `478/504` symmetry queries correctly. [Independent audit (`VERIFIED WITH CAVEATS`)](../../experiments/geometry_of_number/faithful_crystal/POST_RUN_REVIEW.md) · [Interactive comparison](../../results/geometry_of_number/faithful_crystal/comparison.html).

**PROVEN (Lean 4) · Conditional.** [FaithfulCrystal.lean](../../experiments/geometry_of_number/faithful_crystal_proof/README.md) checks 33 declarations (`0 sorry`, standard axioms only, Foundation pin `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`) covering Abelian collapse of $A_4$ and three necessary power relations of $S_4$ with constructive non-Abelian $SO(3)$ witnesses, global $O(D)$ invariance and exact conditional inverse-temperature InfoNCE penalty gap against uniform collision clusters ($\beta > \log((N-1)/(m-1))/(1 - c_{\max})$), exact InfoNCE time derivative, unified 3-sector continuous free-capital ascent, and Foundation's $4/r$ betrayal cauterization drift.

### When the same word has a different effect

**HYPOTHESIS** · In “The dog chased the cat” and “The cat chased the dog”, the same word enters at different positions, after different histories. To isolate history, we need to match the position of the probe. In “The cat chased the dog” and “The cat was chased by the dog”, the prefix through *cat* is identical. A causal receiver with the same complete past must give the same response until the continuations diverge. The later question is whether subsequent words change the influence of the earlier cue. Measure the difference between the two continuations' responses to the original perturbation. The continuations' ordinary output difference alone would answer a much easier question.

**PROVEN (Lean 4) · A small witness.** Take a triangular network. Each site sends a fraction p clockwise and the rest back the other way. Reverse every preference. The total strength on each pair is unchanged. A uniform input gives the same entire output in both networks. Now shift a small amount s from the last site to the middle site. The first site receives more from one side than it loses from the other, or the reverse.

```text
       ⎡  0    p  1−p ⎤
W(p) = ⎢ 1−p   0   p  ⎥      x(s) = (1/3, 1/3+s, 1/3−s)ᵀ
       ⎣  p   1−p  0  ⎦      y(s) = Wᵀx(s) / sum(Wᵀx(s))

y₀(s) = 1/3 + s(1−2p)       slope at p = 3/4 is −1/2
                              slope at p = 1/4 is +1/2
```

[Readout.lean](../../experiments/geometry_of_number/response/Readout.lean) checks equality of the entire baseline output and opposite derivatives, using |s| < 1/3 for the probability interpretation. This is a constructed control on two snapshots. The two networks agree even on the neutral input after the readout, which is a stronger condition than simply clearing the old activity. It proves the possibility of a difference hidden from a baseline readout. Who set the directions and whether they encode anything useful are separate questions.

**PRELIMINARY / EXPLORATORY · Code inspection.** The following pins are local source pointers. They establish what the instruments implement. No new language experiment or independent replay is reported here.

- Living Mind revision `ef997d3d914a938ea30e0275409fee3254cfc877`, `living_mind/active_ep_language.py`, lines 233–241, 261–290, 329–440, 448–470, 585–647 and 673–715. A free prediction is contrasted with a finite interpolation toward an observed token. The observation can change fast and slow symmetric and directional connections. Context reset retains them. The first token after reset sets the input and leaves the context trace empty. Its **following prediction** uses one hop. A cached prior prediction and history are needed for the usual update. Copying the bonds and restoring a snapshot have different effects on the caches.
- Same revision, `living_mind/geometric_visit_reader.py`, lines 1049–1084. A bank of finite drives is compared to a quiet clone while couplings move. The reader infers current anchor positions. The experiment below asks whether a history-dependent response follows transplanted connections.
- Living Mind revision `5ad3ed6c3dd40d20d7fbecb7eae57552947fe31d`, `tests/test_wave35_readout_invariance_and_motion_prose.py`, lines 316–324 and 451–480, tests synthetic reversed histories and successor lookup. Platonic Manifolds revision `0cbbf4fa79a3e234e721efa275a257e3b785eddf`, `experiments/zero_nn_e7_frontier/organ4_compositional_probes.py`, lines 18–25, contains the dog and cat role swaps. A stimulus or an order test alone supplies no derivative.

**PROVEN (Lean 4) · Calibration.** For one normalized output component with numerator a + εb and total mass m + εn, m > 0, [normalized_probe_deriv](../../experiments/geometry_of_number/response/Readout.lean) gives slope (b − (a/m)n)/m. This is a quotient rule on the positive-mass branch. It does not certify floating-point software.

**ALGEBRAIC IDENTITY** · In the one-hop case take z = Wᵀx, m = sum(z), u = z/m and perturb x along d. Then Du[d] = (Wᵀd − u sum(Wᵀd))/m. Scaling all of x or all of W by a positive constant cancels when the branch stays fixed. Use a mass-preserving change of input, keep the decoder unchanged and measure both site and predictive output. A perturbation can be invisible again after another readout.

### Order, rotation and memory

**ALGEBRAIC IDENTITY** · For smooth vector fields A and B with local flows, in the same chart, applying A then B and subtracting the reverse gives ε²(DB·A − DA·B) + O(ε³) at equal small flow times ε. The coefficient is the Lie bracket with this sign convention. For constant linear generators the difference acts by the matrix commutator in that application order. A [bivector](README.md) can generate a rotation within an oriented plane. Generators of rotations in the xy and yz planes have a nonzero commutator even though ordinary integer multiplication commutes.

**HYPOTHESIS** · A token event may involve a discrete reset, drift or a change of branch. One cannot infer a Lie bracket just by reversing a sentence. Start with fixed weights as a control, match elapsed time and ordinary decay, subtract single-input and quiet effects, then ask whether a smooth two-drive test shows the predicted dependence on amplitude and order. A loop rotation additionally needs defined transports and a return comparison. A memory claim requires isolating a retained state. These tests can disagree.

### What the manuscripts contribute

**PRELIMINARY / EXPLORATORY · Primary-source reading.** The following links use OpenAI's math repository at revision `d8a83e95f2784780115951f4e26343f0de305676`. They locate the statements and hypotheses we used for comparison. This is a reading record, with no independent certification of those manuscripts. The local proofs above do not depend on them.

- **A scale can wrap around.** In [Simultaneous adelic comparison, logarithmic circle](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex#L7160-L7178), the identity xᑫ = x in a finite field provides the dilation behind a logarithmic period log q. [Residue saturation](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex#L7354-L7369) equates a constant-height reading in one suitable band with access to a residue label under the stated rescaled limit assumptions. This is a result about a particular measurement. It supplies no dynamical route to log n from anonymous multiplication.
- **A richer reading can beat another repetition.** The [Witt jet construction](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex#L10488-L10512) uses extra layers to access further digits in its setting. In the [powerful progressions manuscript](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/The-Erdos-Mollin-Walsh-conjecture-and-gaps-in-powerful-progressions-December-14-2026/build/main.tex#L1083-L1115), changing the chosen compatible roots can change the first-order coefficient. The difference has valuation at least that of the original value. Its [two-layer product rule](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/The-Erdos-Mollin-Walsh-conjecture-and-gaps-in-powerful-progressions-December-14-2026/build/main.tex#L1358-L1377) resembles the ordinary derivative rule. This coefficient lives in a different arithmetic from our real phase derivative.
- **The cost of another copy matters.** The [Bose tail](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex#L5767-L5816) arises from the geometric sum over powers. [Scored exterior powers](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L7462-L7485) give a logistic projection law, with the [scalar calculation](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L7765-L7780) exhibiting its derivative. Matching a statistical formula gives no derivation of the maintenance cost in CliffordCLR.
- **What forces a flat geometry?** [Arithmetic tensor geometry](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L1279-L1304) states existence of modular spectral flats in each positive integer dimension. Its [self-application argument](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L5478-L5492) and [3-SAT reference](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L7989-L7994) belong to that construction. The scope of the [Lean companion](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/lean/docs/385.md#L10-L23) covers Beal and the Fermat consequence as documented there. It explicitly excludes the main results of the other three listed papers.

**ALGEBRAIC IDENTITY** · For cost s > 0, the negative logarithmic derivative of Σₖ≥₀ exp(−ks) gives 1/(exp(s)−1). Restricting k to 0 or 1 gives 1/(exp(s)+1). A connection to the [Euler product](../GEOMETRY_OF_NUMBER.md) appears if each prime has cost β log p and repetitions are independent, β > 1. The costs and the allowed counts entered by hand. No inference about zeta zeros follows.

**HYPOTHESIS** · What deserves testing across arithmetic, language and physical systems is whether an independently measured response predicts a hidden consequence better than a static picture of the same system. A shared instrument alone would be useful. To claim a common law we would also need a map between the drives, states, observation scales, time and work in each system.

[Response experiments](PROGRAM.md) · [Proofs and open obligations](LEAN.md) · [Return to the notebook](README.md)
