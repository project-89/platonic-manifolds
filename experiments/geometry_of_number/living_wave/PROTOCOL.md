# Living Wave Discovery · Pulse followed by silence

## The question

We want to know whether changing connections help a ring predict the motion of a hidden point after the pushing stops. An ordinary spring can already change how hard it pulls as it stretches. Our test asks what a slower physical memory adds. The risk is that the connections stay soft long after the stretch has passed and the predicted motion drifts out of time.

All predictors hear the same push and the same noisy readings from part of another simulated ring. Then the input ends, including every measurement. We change the predictor's connections on copies of the same state at release. That lets us separate what was written during the push from what continued changes do afterward. A simple prediction of silence and a direct estimate of motion can also beat the proposal. We will keep the whole result if they do.

## Technical Details & Receipts

**HYPOTHESIS · R-J5a.** On a single independently simulated, strain-softening elastic ring family, reciprocal inertial CLR gives lower forecast error than every primary alternative and needs spatially specific feedback during free decay. A separate question asks whether a useful spatial pattern is already stored at release. No inference to hardware, language, number theory, autonomous oscillation or general intelligence. The generator has instantaneous elasticity and no slow material memory. The design is intentionally a challenge for a lagged rule. An early input advantage alone cannot establish useful storage.

**Provenance.** [Neon's design suggestions](IDEATION.md) preceded the code lock. We use the equal-observation comparison, randomized impact sites and strengths, and separate tests for formation and use. Inverse permutation checks restoration only. The proposed second pulse is outside this test. [Practice](practice.py) used device seeds 510000 through 510023 with site 3, including visual inspection of strain and signal sizes, some mid-grid errors, energy residuals and numerical convergence ([rows](practice.json)). The first unit test for nonfinite scores expected the wrong exception type. It now checks the actual floating-point error. No development or confirmatory outcomes were used to design this protocol.

### Independent device and information boundary

**HYPOTHESIS · [Source](source.py).** Use eight unit masses, periodic edges and real scalar displacements from rest in dimensionless time. For edge extension $d=x_{i+1}-x_i$, tension $T_i=k_i d/\sqrt{1+\alpha d^2}$. Net acceleration is $T_i-T_{i-1}-\gamma v_i+u_i$. Draw each stiffness independently uniformly on [0.9,1.1], one softening coefficient on [0.7,1.1] and one drag on [0.12,0.18] per device. The tangent stiffness is positive. No prescribed CLR, periodic angle, Bessel function or neural model enters the source.

Use the exact seeded draw order in `stimulus`. Each of 120 intervals of length 0.1 has a constant balanced drive. At a random even site and its opposite apply two overlapping sinusoids under a common sine-squared envelope evaluated at the midpoint. Choose amplitude 0.18 or 0.48 equiprobably, amplitude ratio 0.8, angular frequencies uniform on [0.68,0.88] and [1.24,1.62], phases independently uniform on a full turn. Cancel their sum two sites clockwise or counterclockwise with equal probability. Integrate by velocity Verlet bracketed by exact half damping steps with 16 substeps per interval.

All policies get the torque sequence and positions from sites 0,2,4,6 with independent Gaussian noise of standard deviation 0.015 at the end of each pulse interval. Known quantities include the topology, mass, initial rest, sample clock and noise level. Each family uses a causal observer. No model receives seed, hidden device parameters, true release state, any odd-site readings or future samples. No post-release correction, filtering, selection or fitted readout. The forecast is the predicted displacement of one specified odd site at each of the next 60 ticks. Each trace has a new device, history and noise.

- Development consists of 48 trials, seeds 512000–512047, scored only at site 1. Seal all choices before generating the test input.
- Confirmation consists of 128 trials, seeds 513000–513127, scored only at site 7. These sites are symmetry related in the source distribution. This is a held-out location on a specified graph, with no claim of a new geometry.
- Check uniqueness of seeds and SHA-256 digests of drives, sensor histories and parameter vectors. Write the complete vector forecasts before integrating the hidden future. The simulator and scorer share a process with explicit argument separation. No independent secret holdout is implied.

### What evolves

**PROVEN (Lean 4) for the continuous reference, open numerical bridge.** See [WaveBalance](../ring_response_note/WaveBalance.lean) and its [premises and replay](../ring_response_note/README.md). [Predictors](predict.py) use the reciprocal circle case of the mother primitive. With the forward incidence matrix $B$ and unit mass,

$$
\dot\phi=v,\quad \dot v=-B^T(K\sin B\phi)-\gamma v+u,\quad
\dot K=\eta(R(K)\cos B\phi-\ell K),\quad R=I_1/I_0.
$$

Initialize each bond at $k_0$. Set $\ell=2/r=R(k_0)/k_0$ and $\eta=1/[\tau(\ell-R'(k_0))]$ to give equilibrium at rest and small bond perturbation recovery time $\tau$. This timescale calibration is a modeling choice. During silence, state and bonds of the live predictor continue evolving with $u=0$.

$L=\sum_e[K_e\cos(B\phi)_e-U_r(K_e)]-\|v\|^2/2$ with $U(1)=0$ and $U'_r(K)=\ell K/R(K)$. The reference gives $\dot L=\gamma\|v\|^2+\sum_e \dot K_e^2/(\eta R(K_e))-u\cdot v$. Use the archived [capital integrator](../living/flow.py) and RK4 with two substeps per tick and matching stage weights for all integrated terms. Each observation correction is a discrete external state change, charged separately as its exact jump in $L$ at fixed bonds. All arms receive identical applied torques. Work depends on velocity and need not match across trajectories. No efficiency or equal-work claim. Cloned interventions are external manipulations outside the undisturbed balance.

**HYPOTHESIS · Matched observation and tuning.** Use the same discrete Kalman gain calculation per nominal stiffness and drag. The free linear ring is discretized by a matrix exponential with constant input, initially known state, independent velocity process noise SD 0.008 per tick, and the stated position noise. Each mechanical observer corrects positions and velocities using its own innovations with those gains, leaving bonds unchanged at the correction. The direct linear Kalman arm uses the exact discrete linear transition. No arm gets a look at the target during its own history.

Each of six families chooses one of 27 configurations by smallest mean development loss, breaking ties in listed product order. One global choice serves all impacts. Drag is 0.10, 0.15 or 0.20. The live, stop, rational and elastic families use initial stiffness 0.85, 1 or 1.15. Frozen and Kalman use 0.80 through 1.20 in steps of 0.05. Equal trial and query budgets do not imply identical floating-point costs. Record wall times and peak memory.

| Tuned family · HYPOTHESIS | Additional setting and force |
|---|---|
| live | CLR with recovery time 2, 5 or 12 |
| stop | Same grid, independently selected. Passive writing continues after release with forces fixed at release strengths |
| rational | Same recovery grid, gain $K/(2+K)$ with its own matched rest calibration |
| frozen | Sine ring, fixed uniform strengths throughout |
| kalman | Linear damped ring, exact discrete Kalman observer |
| elastic | Memoryless torque $k_0\arctan(\sqrt{b}d)/\sqrt{b}$ with $b$ in 0.5, 1.25, 2.5 |

**HYPOTHESIS · Matched controls.** All following interventions inherit live settings. None gets any further selection. Fork copies of the exact same release state except where a new drive pass is stated.

- **cut** lets the writer continue, using only release strengths in the torque. Its force trajectory is equivalent to freezing at release. Compare to the independently tuned stop arm separately.
- **frozen_match** replays the whole drive without plasticity at the live nominal settings. **reset** keeps the live phase and velocity estimates, erases the written strengths and holds all bonds at the starting value.
- **uniform** sets strengths to their release mean. **shuffle** reassigns edges using [3,5,1,6,2,7,0,4]. Both then evolve live. **cut_uniform** and **cut_shuffle** instead hold these modified strengths fixed. **restore** inverts the reassignment before any further evolution and must reproduce the live predictions exactly. This is a software control, not a physical reversal after lost time.
- **mean_path** supplies the exact scalar mean strength of the unperturbed live predictor at each quiet RK stage to a uniform ring. This diagnostic gets a free shadow simulation. It tests whether varying overall stiffness suffices without spatial variation.
- **rational_match** starts over with the simpler rule at the live recovery time, stiffness and drag. **tangent** also starts over and uses $K/(b+K)$ with $b=k_0^2 R'(k_0)/(R(k_0)-k_0R'(k_0))$. Matching equilibrium and recovery time then matches the drift and its first strength derivative at the initial value for any agreement. It is a deliberately informed comparator. **zero** predicts silence.

### Locked outcomes

**HYPOTHESIS · [Scoring](score.py).** One independent unit is a whole seeded trial. The sole primary loss per trial is mean squared error divided by (mean squared clean target displacement + $0.015^2$) across the 60 quiet samples, from 0.1 through 6. No dropping, trimming or selecting windows. If median target RMS is at most four sensor noise SDs, the experiment is invalid for a positive claim. Keep sub-noise traces in the denominator. Report raw RMS error, amplitude ratio, time thirds and weak and strong losses descriptively. No subgroup rescue.

Count a win for A if its loss is below 0.98 times B's. Count the reverse analogously. Other outcomes are practical ties. Use both tails conservatively by doubling the smaller one-sided fair-binomial upper tail at the larger count, capped at 1, with **all** 128 trials in each denominator. This tests the null that neither direction wins by the margin with probability above half, conditional on the selected predictors. Holm adjustment at 0.05 across all 19 comparisons, including both directions within each test. For a decision also require mean loss smaller by more than 2% in that direction. The mean condition is an effect screen, not a confidence bound. No result is statistical equivalence.

- **Rivals** require live to beat separately tuned frozen, stop, rational, elastic and Kalman, and zero.
- **Ongoing adaptation** requires live to beat cut.
- **Spatial structure** requires live to beat uniform, shuffle and mean_path.
- **Matched comparisons** require live to beat frozen_match, rational_match, tangent and reset.
- **Written memory** is separate. Require cut to beat frozen_match, reset, cut_uniform and cut_shuffle, and independently selected stop to beat frozen. This narrower conclusion does not depend on continued adaptation helping.

A primary **PASS** requires the first four groups jointly. Any miss is **HONEST NULL** for the joint forecast claim here. No expansion to a size sweep on a miss. A clear reverse decision counts as evidence of harm on that comparison. Report a useful written-memory finding independently if earned. Explanations based on delay or decay alone remain hypotheses without further interventions.

**Numerical and custody checks.** Require positive strengths at every live stage and finite outputs, bit-exact restoration, zero quiet work, positive quiet writing and net increase in $L$, nonzero spatial spread at release and motion of bonds in silence, maximum live vs cut displacement difference above $10^{-8}$ in every history, and both absolute balance residuals at most $10^{-5}$. Repeat the full test at half steps with the same settings, report every changed decision and withhold a positive verdict if any gate changes. Preserve all failed runs. Lock the full source list and protocol in `lock.sha256`, commit to a clean leaf, run [driver](run.py) once, archive receipts, verify summary from raw arrays and replay in reverse arm and grid order with optimized Python. Resource telemetry is excluded from byte equality.
