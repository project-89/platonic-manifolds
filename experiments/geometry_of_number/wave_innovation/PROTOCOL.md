# Does unexpected motion tell a spring when to change?

The push locates the part of the ring that might stay soft. Only the motion can tell us whether the change really happened. The proposed rule lets a stretched spring soften more when the measurements look like a loss of stiffness at that spring.

We will test whether this signal helps forecast a hidden point after the push stops. We will also give the same ring a signal from a different material while keeping its own motion readings. That exchange tells us whether the new signal matters. A separate comparison asks if a single signal for the whole ring would do just as well. The rule can recognize the material yet still get the size or duration of its response wrong.

## Technical Details & Receipts

**HYPOTHESIS · R-J5c · locked before development and test.** This is a fresh, small, synthetic continuation of the [paired probe](../wave_locality/README.md) and its [proposal](../wave_locality/NEXT.md). It cannot confirm a law of real materials, universality or a special advantage of coherence ascent from an energy identity. One unit of analysis is a matched device. No learning network, parameter fitting on test, dropping, optional stopping or second primary selection. All gates, including negative results, will be reported.

### Target and information boundary

**HYPOTHESIS · design.** Use the exact [independent device](../wave_locality/device.py) of R-J5b, fresh seeds and the same sampling convention. The unit-mass ring has 8 sites. For stretch $d=B x$ with $(Bx)_i=x_{i+1}-x_i$, tension is $k e^{-z}d/\sqrt{1+\alpha d^2}$. Motion obeys $\dot x=v,\ \dot v=u-\gamma v-B^\top T$. Base strengths are iid uniform on [0.9,1.1] on the first half and repeat on the second. Each device independently draws $\alpha$ in [0.7,1.1], drag in [0.12,0.18], cost $b$ in [0.32,0.55] and recovery $\tau$ in [3,7], uniformly. Start at rest. Let $W=k e^{-z}d^2/(1+\sqrt{1+\alpha d^2})$.

- **Local** has $\tau\dot z=W/b-z$ edge by edge.
- **Shared** replaces $W$ by its ring mean. Copies of $z$ remain equal.
- **Instant** has $z=0$ and retains instantaneous strain softening.

Each triplet shares all parameters, the conditioning pulse and measurement noise. Each material has a near and a far conditioning history, related by half-turn rotation of the force and noise. Site $i$ stays hidden. The near dipole acts at $i+1,i+2$ with opposite signs. The far version shifts that pair by 4. The conditioning force is the smooth, modulated pulse in [draw](../wave_locality/device.py), sampled at interval midpoints, held constant within ticks. Half-turn pairing forces equal absorbed work on each material. It also makes these related histories unsuitable as independent replicates.

Each predictor sees only that history's torque and end-of-tick positions of sites 0,2,4,6 with Gaussian noise SD 0.015. There are 120 ticks of length 0.1 and 480 scalar readings per history. The probe protocol and readout site are known. No material labels, seed, true parameters, private states, post-conditioning readings or other histories go to any ordinary predictor. Only the two explicit gate swaps cross rows, as destructive controls. Seal all predictions before advancing the test device past release at each resolution.

Fork the same undisturbed trajectory at gaps 10,40,120 ticks (1,4,12 time units). Apply the prescribed near dipole for 10 ticks with a squared-sine envelope, peak scale $a=0.08$, once in each sign and once absent. Record 40 noiseless reference positions at $i$, starting one tick into each probe. Score intact motion. Only the device qualification uses extra source forks with position and velocity set to zero, or with this reset and $e^{-z}$ replaced by its mean. The latter retains base stiffness. Report the signed reset work.

| Split | Device seeds inclusive | Hidden site | Scope |
|---|---|---|---|
| Practice | 531000–531023 | 3 | Design, method checks and [practice scans](practice.json) |
| Development | 532000–532047 | 1 | One selection per family |
| Held out | 533000–533127 | 7 | All 128 devices, no selection |

Sites are symmetry equivalent. This tests fresh simulated draws within one geometry. Check disjoint seeds and digests of devices, pulses, noise and readings across splits. Practice checks have assessed the fixed anchor, an angle/time/drag scan, gate priors and amplitudes, the nominal filter bank and timing. This informed the grid and false-response cap. No new tuning of the gate on development.

### Causal observation model

**HYPOTHESIS · [estimator](estimator.py).** During conditioning run a memoryless elastic extended Kalman filter (EKF). Its state stores $x,v,z$, four paired log strengths, log $\alpha$ and log drag. In this reference $z$ stays zero. Use zero initial motion and memory, strength 1, $\alpha=0.9$, drag 0.15. Only log parameters have nonzero prior SDs (0.058 for strengths, 0.13 for $\alpha$, 0.116 for drag). Add independent discrete velocity noise variance $0.0015^2$ per tick in the predictor covariance. Use measurement variance $0.015^2$, a Joseph covariance correction and the discrete transition $F=I+A+A^2/2$ with $A=\Delta t\,J$ from the continuous Jacobian at an explicit Euler half tick. The nonlinear state uses RK4. The reference estimates ordinary heterogeneity, which otherwise could look like lasting softening.

For edge $e$, propose a small log-strength reduction with shadow magnitude $m_e$ starting at zero. Relax it toward reference $W_e/0.435$ with time 5, using two exact half steps with the midpoint input fixed. The midpoint source matrix $C$ is zero except in acceleration, where it is $B^\top\operatorname{diag}(T_e m_e)$. Propagate the conditional displacement $Z^-=F Z^++\Delta t(I+A/2)C$, starting at zero. At the end of tick $t$, take the predicted visible shift $h_{te}=(H Z^-)_{:e}$, the **pre-correction** residual $r_t$ and innovation covariance $S_t$. Apply $Z^+=(I-G_tH)Z^-$ with the reference Kalman gain $G_t$. This approximates a response at frozen gains. It omits derivatives of those gains and cross-edge competition.

$$
q_{te}=\operatorname{logistic}\!\left(-2+\sum_{s<t}\left(
  h_{se}^{\top} S_s^{-1} r_s-\tfrac12 h_{se}^{\top}S_s^{-1}h_{se}\right)\right)
$$

Here the sum includes both terms for each **past** observation. The first gate is logistic(−2). A positive signed projection favors softening, while predicted shift size carries a penalty. Each edge is scored separately. The gate is a bounded evidence weight, with no calibration claim about posterior probability. Neither the probe nor an unloading observation after release can affect it.

### Living mechanism and reference models

**HYPOTHESIS · [writer](writer.py).** Live variables are angle $\phi$, velocity and positive coupling $K$. Multiply forces and observed positions by the angle scale and divide the predicted trajectory by the same scale. Start at rest with $K_0=1$, unit mass and drag 0.12. During conditioning, apply scaled torque, linear damping and force $-B^\top(K\sin B\phi)$. At each tick end apply exactly the [earlier finite-time linear observer](../living_wave/predict.py) correction to position and velocity, with the matching stiffness and drag. Its gain is unchanged by scaling both covariances. This tracking path remains active even in the ungated sensor controls.

Let $c=\cos B\phi$, $R=I_1(K)/I_0(K)$, $\ell=R(1)$, $\eta=1/[\tau(\ell-R'(1))]$. The adaptive law during the push is
$$
\dot K=\eta[R(K)(1-q(1-c))-\ell K].
$$
Hold $q$ fixed through each tick, including the integrator stages. After release return to ordinary CLR ($q=1$) with no measurements. A fully open gate recovers the strain-only rule. A zero gate keeps pristine links at equilibrium during the push.

**PROVEN (Lean 4) · continuous identity.** [GuidedBalance.lean](GuidedBalance.lean) extends [InnovationPort](../wave_locality/InnovationPort.lean) and [WaveBalance](../ring_response_note/WaveBalance.lean). Under the stated differential equations and positive strengths, free coherence capital minus kinetic energy increases at the drag dissipation plus passive writing rate, plus signed gate power, less applied torque power. With $p=\eta(Rc-\ell K)$, the last two bond terms are $p^2/(\eta R)$ and $p(1-q)(1-c)$ per edge. External input can have either sign. Record observation jumps separately at fixed $K$. The Lean file also checks the scalar suppression identity and the whitened directional score. [Kernel log](lean.log). Numerical integration, the observer and forecast skill are empirical bridges.

### Comparators and development

**HYPOTHESIS · [competition](competition.py).** Every tuned family gets exactly 12 choices on the same balanced triplets. Visit scale or cost in ascending order, then recovery within each row. Equal settings budgets do not imply equal model knowledge or compute.

| Family | Mechanism | Scale or cost | Recovery |
|---|---|---|---|
| guided | New local gate on CLR | 0.35, 0.45, 0.55 | 2.5, 4, 6, 9 |
| strain | Same CLR with gate one | Same | Same |
| rational | Same gate with $R=K/(2+K)$ | Same | Same |
| blind | Strain CLR with force alone | Same | Same |
| simple | Gate on ordinary relaxation | 0.36, 0.75, 1.50 | 2.5, 4, 6, 9 |
| relax | Same relaxation with gate one | Same as simple | Same |
| bank | Nonlinear state and material filters | 0.33, 0.435, 0.54 | 3, 4.5, 5, 6.5 |

Recompute rational equilibrium and recovery at rest. The simple and relax models use the earlier arctangent spring $e^{-z}\arctan(\sqrt{1.25}d)/\sqrt{1.25}$ with $\tau\dot z=q d^2/(2b)-z$ in unscaled units and the same linear motion observer, returning to ordinary relaxation at release. The direct bank knows the three source law forms and the pairing prior, with unknown individual parameters. It runs separate local, shared and instantaneous EKFs using the above covariance settings. From equal prior weights, accumulate $-\tfrac12(\log\det S+r^\top S^{-1}r)$ at each correction. Softmax the scores once at release and average the complete waveforms before scoring. No family receives the actual device settings.

For each material form the odd response $H=(Y_+-Y_-)/(2a)$, then the spatial waveform $D=H_{\rm near}-H_{\rm far}$. Let $L(P,T)$ be the mean squared error divided by the target mean square plus $10^{-6}$, per device, pooled over the indicated gaps and times. Write $D_0$ for local and $D_j$ for a control. The three main errors are $L$ for $D_0$ and for both $D_0-D_j$ using each predictor's corresponding differences. A forecast identical across materials has zero predicted difference.

For each control, square the prediction error for $D_j$, average over time **within each gap**, divide by the local $D_0$ mean square at that gap plus $10^{-6}$ and average equally over the three gaps and all devices. Take the square root for each control. A candidate is feasible when **both** values are at most 0.5. Within feasible candidates minimize mean local loss plus the larger of the two mean difference losses. Break ties by first grid entry. If none qualifies, retain the unconstrained objective winner and flag the family as infeasible. No rival is disqualified from testing by this rule. Seal all grids, losses and choices before generating held-out histories. No retuning at finer steps.

### Interventions

**HYPOTHESIS.** Match the chosen guided settings throughout these controls. Give each history its own motion corrections unless explicitly sensor-blind.

- **Matched strain**, **force only**, **bounded off** respectively set the conditioning gate to one, set it to one without measurements, or set it to zero with measurements. The frozen match holds strength fixed throughout as a control only.
- **Gate exchange** swaps only the causal $q$ streams between a local and a matched control history under the same push and noise, separately by side. Recompute the receiving ring with its own motion observations and the same settings. **Full exchange** swaps the original predicted trajectories across that pair. This is equivalent to exchanging all readings because force, settings and protocol match. Both tests score the mean of the two assignment MSEs for $D$ divided by the mean square of $D_0-D_j$ plus $10^{-6}$. Compare correct versus exchanged assignments, using the same denominator for each.
- **Mean gate** broadcasts the instantaneous arithmetic mean. **Scalar** broadcasts the weighted mean with weights $R(K_e)(1-c_e)$ recalculated at each RK stage on its own state, using ordinary mean at zero total. This matches total instantaneous suppression at that state. It need not preserve suppression on a different trajectory.
- **Uniform** replaces strengths at release with their mean. **Swapped** rotates strengths by a half turn at release. Both keep motion and resume CLR. **Restored** inverts the rotation before forecasting and must equal the original bit for bit. **Stop** holds release strengths fixed as a diagnostic.
- **Matched rational** and **tangent** use the same conditioning gate. The latter uses $R=K/(b+K)$ with $b=R'_{\rm CLR}(1)/(R_{\rm CLR}(1)-R'_{\rm CLR}(1))$. It matches the scaled drift and strength derivative at rest. The three anchor trajectories use angle 0.45 and recovery 6 for guided, strain and gated rational, regardless of selection.
- Report the direct bank's individual components and equal-weight waveform mixture using the bank's settings. **Zero** forecasts zero motion. All arms produce every sign, side, material and gap, including the no-probe trace. Descriptive arms cannot replace primary comparisons.

### Decision before opening the holdout

**HYPOTHESIS · [scoring](judge.py).** Each named check below uses 128 paired device rows. Default strict win means first error is below 0.98 times the second. With factor $f$ as specified, count strict wins and use the exact one-sided upper Binomial(128, 0.5) tail with all ties retained in the denominator. The null is practical win probability at most one half. Apply Holm step-down at 0.05 across **all 62 checks together**, including reference checks. Also require mean first below $f$ times mean second. Report reverse wins and near ties without a separate reverse significance claim. Lack of passage is not equivalence.

| Group | Checks | Required direction |
|---|---:|---|
| Device | 3 | Both control RMS values of $D$ below local, and RMS of intact minus reset local $D$ below reset local RMS. All factors 0.8. Also require median local and reset RMS each above 0.002. |
| Tracking | 2 | Guided beats zero on the local signed waveforms (both nonzero signs with floor SD 0.015) and local odd responses (floor 0.001) before side subtraction. |
| Local | 6 | Guided local loss beats zero, matched strain, tuned strain, force only, tuned blind and bounded off. |
| Locality | 9 | Guided beats frozen match, uniform and swapped on local loss. It beats mean gate and scalar on all three main errors. |
| Late | 2 | Guided local loss restricted to gap 120 beats zero and tuned strain. |
| Gate exchange | 2 | Correct assignment beats each gate-only exchange. |
| Sensor exchange | 2 | Correct assignment beats each full exchange. |
| Discrimination | 8 | Each guided difference loss beats no difference at factor 0.75 and beats matched strain, tuned strain and bounded off at the default margin. |
| Controls | 4 | For each control, RMS error of its $D$ below half the local RMS across all gaps, and below half the local RMS with floor in quadrature at gap 120 alone. |
| Specific | 15 | Guided beats matched rational, tangent, tuned rational, simple and relax on all three main errors. |
| Direct | 3 | Guided beats bank on all three main errors. |
| Reference | 6 | Bank beats zero and equal-weight bank on all three main errors. Context only. |

A group requires every check. A failed device gate gives **UNINFORMATIVE DEVICE**. With an informative device, **PASS** requires every group except reference. Otherwise report **HONEST NULL**. The gate-exchange group alone tests whether the correct gate helps assignment. Discrimination separately tests useful size. A local advantage, edge-specific advantage, special CLR advantage and superiority to direct estimation each require the corresponding groups. No claim about real material identification or performance at other noise levels follows from a positive result.

### Numerical and diagnostic commitments

**HYPOTHESIS.** Use RK4 with 4 substeps per tick on devices and 2 in predictors. Check power by stage-matched quadrature and observer jumps. Refuse decision on invalid strengths, nonfinite arrays, device residual above $2\cdot10^{-6}$, writer residual above $10^{-5}$, unequal work above $10^{-10}$, any quiet applied work, failed restoration or symmetry-reset residual above $10^{-9}$. Rerun the whole test at 8 and 4 substeps, respectively, with the same settings, draws and sampling grid. Keep the discrete covariance, tangent and gate update intervals fixed. Archive both, report every pass change and withhold positives on **any** changed test or group. The finer step tests the nonlinear integration only. It gives no independent replication.

Log reference residuals, signed projection, proposed shift power, angle history of the reference, gate, writer strengths and strain, bank states and weights, source and writer ledgers, release and gap states and resource use. For each driven edge report the mean gate curve, the early share of writing opportunity and the fraction admitted, weighting tick-start opportunity by $R(K)(1-c)$. These are descriptive proxies, separate from integrated gate work. Average paired sides within each device. Summaries of classifier choice, timing, amplitudes and anchor behavior carry no extra confirmatory tests.

Use the [replay instructions](REPLAY.md). Verify source hashes at the clean Git pin, exact summaries from the raw predictions and reference arrays, and read-only reversal of family, candidate, component and intervention iteration order. Record machine timings separately. Preserve every run and failed arm.
