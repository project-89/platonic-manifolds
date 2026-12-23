# Can an unexpected motion tell a spring when to change?

The push tells us where to look. It cannot tell us whether that part of the material actually stayed soft. We want the predictor to compare what it sees with the motion it would expect from an ordinary spring. A lasting change should need evidence from that comparison.

The simplest way to fool this idea is to give it an ordinary spring with a slightly different stiffness. That also causes a surprise. A useful test has to include such springs, and it has to reward accurate forecasts on them.

## Technical Details & Receipts

**HYPOTHESIS · proposed follow-up only.** This is a design sketch from the [independent audit](POST_RUN_REVIEW.md) and [exploratory exchange](EXCHANGE.md). No new benchmark outcome, release or threshold is implied.

### One intervention

Use fresh devices from the three matched material families. Keep the same dipole, hidden sensor, gaps, rotating paired noise and readout. Within each triplet change only the internal material law. Treat the device as the independent unit. Keep the comparison at one ring size.

During conditioning, run a causal memoryless elastic reference. At every observation, save the difference between the visible measurement and its **pre-correction** prediction. Use only the past residuals to modulate the next interval's local softening. One candidate uses the signed projection of recent innovations onto the estimated visible displacement caused by a small reduction of that edge's strength. Normalize by observation covariance. Bound the resulting gain smoothly between zero and one. A large unsigned residual alone is ambiguous. The reference must also estimate ordinary fixed stiffness variation to avoid treating heterogeneity as memory.

**HYPOTHESIS · physical accounting.** Write $c_e=\cos d_e$ and let $g_e$ denote that causal gain. During conditioning only, replace $c_e$ in the bond update by $1-g_e(1-c_e)$. Leave the mechanical force unchanged. Return to ordinary living dynamics at release. The gain adds an external bond drift $w_e=\eta R(K_e)(1-g_e)(1-c_e)$ to the original law. Between measurement jumps the unmodified capital calculation must therefore include $\sum_e(c_e-U'(K_e))w_e$ as a signed external term. The old free balance alone does not cover the driven rule. Keep the gate and observer costs visible.

**PROVEN (Lean 4) · conditional per-edge balance.** [InnovationPort.lean](InnovationPort.lean) and [the kernel log](innovation_lean.log) check the drift decomposition, the extra work term by differentiation of the actual CLR cost, its disappearance at full ordinary writing and a sufficient condition for nonpositive external power. This is an instantaneous identity between observer jumps. The estimator, full numerical ledger and any predictive benefit remain open.

### What could kill the idea?

**HYPOTHESIS.** Lock the smaller angle, faster clock, nominal stiffness and drag from the diagnostic as a common starting point. Give the ordinary strain-driven ring, the innovation-driven ring and a matched rational update identical histories and equal opportunities for development. Include a direct estimator that can choose among the three material laws from causal prediction errors, with the same measurement access. Develop all arms on the same balanced material mix. Seal forecasts on fresh histories before any hidden probe.

Require better forecasts of **both** material differences as well as the local spatial signal. Score the late gap and false responses on the controls separately so short-gap power cannot hide over-retention. Reassign the observation histories between materials without changing the push and compare to matched force-only runs. If the benefit survives reassignment, there is no evidence that the right measurements were used. If it disappears but a simpler update ties, credit the observation mechanism only. If the change in forecast has the right direction and a negligible size, it still fails the proposed predictive test.

Fix the residual map, independent seeds, cost budget, margins, correction family and numerical checks in a separate protocol before opening any new test data.
