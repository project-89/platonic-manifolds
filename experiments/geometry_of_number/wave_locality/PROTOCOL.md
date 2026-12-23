# Does the ring remember where it was stretched?

When a spring stays soft after a push, a gentle tap nearby should travel differently from the same tap on the far side. We keep the tap and hidden sensor fixed and move the earlier push. A second ring softens equally everywhere and a third springs back immediately. A useful predictor should recognize the difference between materials from the motion it can see.

A wave still moving through the ring can fool us. We therefore make copies, bring every point to rest and tap again, preserving the condition of the springs. This lets us check what the material really remembers. Predictors must forecast the untouched ring. Since the first push already tells them which side to favor, we also test how far they get without listening to the sensors.

## Technical Details & Receipts

**HYPOTHESIS · R-J5b.** Reciprocal inertial CLR can forecast the size and timing of a local memory effect in an independent synthetic material, using observation-dependent spatial changes to its bonds that remain useful after release. A separate reference tests whether an estimator informed of the local material law can recover the effect. The [single-pulse null](../living_wave/README.md) stays closed. This is a dimensionless synthetic test of forecast skill, with no inference to hardware, autonomous cycles, number theory or intelligence.

**PRELIMINARY / EXPLORATORY.** [Neon's design suggestions](IDEATION.md) motivated the spatial contrast, equal delivered work, motion reset and diagnostic transplants. [Practice](practice.py) used seeds 521000–521023 and hidden site 3. We inspected signal sizes and residuals, some predictor settings and the shape and size of written changes, then expanded recovery coverage before selection. [Practice rows](practice.json) include the fixed example and a rate scan. The drive location alone nearly determines a spatial direction on these practice devices. It supplies no measurement of the material or recovery time. No development or test outcomes entered the design.

### Source, time and observations

**HYPOTHESIS · [Device](device.py).** Eight unit masses in a periodic chain start at rest. Use forward extension $d_i=x_{i+1}-x_i$, tension $T_i$ and acceleration $u_i+T_i-T_{i-1}-\gamma v_i$. A device comprises three materials with the same mechanical constants, pulses and sensor noise. Four independent uniform draws on [0.9,1.1] set the first four base stiffnesses. Copy these to the opposite edges. Draw one softening coefficient α on [0.7,1.1], drag γ on [0.12,0.18], cost c on [0.32,0.55] and recovery τ on [3,7], independently and uniformly. This symmetry makes near and far histories exact half-turns with equal absorbed work within each material. It restricts generalization to these paired devices.

$$
W_i=k_i(\sqrt{1+\alpha d_i^2}-1)/\alpha,\quad
V_i=e^{-z_i} W_i+c z_i^2/2,\quad
T_i=e^{-z_i} k_i d_i/\sqrt{1+\alpha d_i^2}.
$$

- **Local** starts with zero internal state and uses $c\tau\dot z_i=e^{-z_i}W_i-c z_i$.
- **Shared** has a common $z$ driven by the edge mean of that right hand side.
- **Instant** fixes $z=0$. It retains instantaneous nonlinear elasticity as a baseline.

**PROVEN (Lean 4) · continuous identities under their stated hypotheses.** [ProbeBalance.lean](ProbeBalance.lean) verifies the spring derivative, stored-energy port, local and shared dissipation identities, joining of kinetic and potential power, and a cubic example of residual motion surviving sign subtraction. With cancelling internal mechanical power, $E=\sum_i (v_i^2/2+V_i)$ gives
$\dot E=u\cdot v-\gamma\|v\|^2-c\tau\sum_i\dot z_i^2$.
For shared recovery the last sum is eight copies of the same square. The assembly on this ring and the numerical solver remain an open software bridge. No theorem certifies a forecast.

**HYPOTHESIS · Stimulus.** Sample every 0.1 time units, with torque constant per interval. At the hidden site $s$ the torque is always zero. Apply a balanced dipole to sites $s+1,s+2$ modulo eight, or rotate it by four sites for far conditioning. For 120 intervals use the midpoint value
$A\sin^2(\pi t/12)(1+0.16\cos(\omega t+\theta))$.
The sign of $A$ is fair, its magnitude uniform on [0.48,0.74], frequency uniform on [0.9,1.5] and phase uniform over a full turn. See the draw function for order. Read positions at 0,2,4,6 at each interval end with independent Gaussian noise SD 0.015. Reuse this draw across materials and rotate it with the far push. Predictors receive the same public topology, clock, forcing and available conditioning samples, with deliberate sensor ablations below. No seed, family label, hidden parameter, true state or odd-site measurement is supplied. Each history is processed independently. Pairing is used only in scoring and diagnostics.

After release supply **no more measurements**. Advance under zero torque for 1, 4 and 12 time units along the same trajectory. At each gap make independent copies for a positive, negative or absent probe. At the fixed near dipole, apply $a\sin^2(\pi t)$ during the first unit at interval midpoints, with $a=+0.08,-0.08,0$. Forecast the hidden displacement at each of the next 40 interval ends, including the probe itself. Use noiseless simulated reference readout. This idealized repeated probe does not establish detectability with a noisy physical sensor.

**HYPOTHESIS · Causal checks.** The primary source retains its motion. On a disposable copy at each gap, set positions and velocities to zero while preserving $z$. On another, also replace $e^{-z}$ by its spatial mean. Resume the original dynamics. Charge both interventions separately as external energy jumps. Record all signs, including no probe. Reset contrasts on shared and instant materials and all flattened reset contrasts must have absolute maximum at most $10^{-9}$. Nonlinear wave carryover can persist on intact controls.

### Living dynamics and matched alternatives

**PROVEN (Lean 4) · conditional continuous [balance](../ring_response_note/WaveBalance.lean).** Use the reciprocal circle case of the mother primitive, the same [inertial CLR](../living_wave/predict.py) and [capital](../living/flow.py) as in the preceding study. With forward incidence $B$, angle $x$, $d=Bx$ and $R=I_1/I_0$,

$$
\dot x=v,\quad \dot v=u-\gamma v-B^\top(K\sin d),\quad
\dot K=\eta(R(K)\cos d-\ell K).
$$

Start each bond at $k_0$, with $\ell=R(k_0)/k_0=2/r$ and $\eta=1/[\tau(\ell-R'(k_0))]$. Here τ is the small-perturbation recovery time. For $U(1)=0,\ U'(K)=\ell K/R(K)$, free capital less kinetic energy is $L=\sum_i(K_i\cos d_i-U(K_i))-\|v\|^2/2$. Between corrections its rate is
$\gamma\|v\|^2+\sum_i\dot K_i^2/(\eta R(K_i))-u\cdot v$.
Each observation jump in $L$ is external and separately charged at fixed bonds. There is no efficiency comparison. External manipulations on clones do not enter the intact balance.

**HYPOTHESIS · [Predictors](observers.py).** Unless otherwise specified, after each conditioning interval apply the same finite-horizon linear Kalman gains as in the earlier study at the nominal stiffness and drag. Start with known rest, exact matrix exponential transitions for gains, velocity process noise SD 0.008 per sample, position noise SD 0.015. Correct position and velocity using the predictor's own innovation. No correction to bonds at the jump. Every independently selected policy gets exactly 45 configurations. All use drag in {0.12, 0.17, 0.22}. Nominal stiffness choices are {0.9, 1, 1.1} and the standard CLR recovery grid is {4, 16, 48, 96, 192}. Equal configuration and observation opportunities do not imply equal processor cost or identical prior knowledge.

| Policy · HYPOTHESIS | Law and other choices |
|---|---|
| live | Local CLR, nominal stiffness and standard recovery grids |
| shared | One common CLR bond, mean cosine, same grids |
| rational | Local gain $K/(2+K)$ calibrated to the same rest and recovery grids |
| open | Live with conditioning torque only, same grids |
| frozen | Uniform sine ring fixed throughout, stiffness 0.65 to 1.35 by 0.05 |
| elastic | Memoryless tension $k_0\arctan(\sqrt b d)/\sqrt b$, nominal stiffness and $b$ in {0.30, 0.80, 1.25, 2.5, 4.5} |
| relax | Local first-order relaxation $\tau\dot z=d^2/(2c)-z$, tension $e^{-z}\arctan(\sqrt{1.25}d)/\sqrt{1.25}$, nominal stiffness 1, $c$ in {0.35, 0.80, 1.60}, τ in {2, 4, 6, 10, 20} |
| ekf | Joint nonlinear extended Kalman filter using the **local source law** with α fixed at 0.9, $c$ in {0.28, 0.435, 0.60} and τ in {2, 3.5, 5, 7, 10} |

The EKF updates $(x,v,z,\log k)$, with initial mean zero and prior uncertainty only in log stiffness (SD 0.058 and perfectly paired opposite edges). Covariance uses the second-order Taylor transition at each tick start, process SDs (0, 0.003, 0.001, 0) and Joseph correction with the same measurement noise. The mean follows RK4. Its structural knowledge is deliberately strong. It sees no per-device truth.

**PRELIMINARY / EXPLORATORY · Prespecified diagnostics.** Two other independent 45-point grids convert displacements, velocity and torque into angle units with a common scale in {0.20, 0.45, 0.70}, nominal stiffness 1, the same drag grid and τ in {2, 4, 6, 10, 20}. Divide the output by the scale. Compare scaled CLR and scaled rational. These choices change the operating strain range. They cannot rescue a primary miss.

**HYPOTHESIS · Matched controls.** Use only the chosen live settings. Freeze the existing strengths at release or immediately before the probe. At either boundary also try replacing by the mean or rotating strengths by four edges, leaving motion untouched and resuming adaptation. At probe time additionally hold the mean fixed, erase to $k_0$ and resume, or undo the rotation before evolving. Restoration must reproduce live exactly. Replay the whole history without writing, without sensor corrections, or with a matched rational tangent using $b=k_0^2R'(k_0)/(R(k_0)-k_0 R'(k_0))$ in $K/(b+K)$. The zero comparator predicts silence. Each of these controls gets no extra selection.

### Selection and locked decisions

**HYPOTHESIS · [Scores](decision.py).** For each material compute $H=(y_+-y_-)/(2\cdot0.08)$ and the spatial contrast $D=H_{\rm near}-H_{\rm far}$. A complete device is one independent unit. For each device average squared error over all three fixed gaps and all 40 samples, including both sides when scoring $H$ or raw motion, and both nonzero signs for raw motion. Divide by the corresponding mean squared target plus $f^2$, where $f=0.001$ for contrasts and 0.015 for raw motion. The contrast floor stabilizes small signals. It is a design choice, independent of measurement noise. Report no-probe errors and individual gaps descriptively. No subgroup selection or substitution of reset data.

Choose by minimum **mean device loss on intact local D** over 48 development devices (522000–522047, site 1), breaking ties in listed grid order. Use one setting per family on all three materials. Seal all choices before generating the 128 test devices (523000–523127, site 7). Sites are symmetry related. Check seed, parameter, envelope, noise and observed-history digest uniqueness across devices and splits. Pairings within a draw are intentional. Preserve all test devices, with no abstentions. Before integrating the test device beyond release, seal every waveform at that resolution. The [runner](run.py) separates arguments within a single process. No independently secret holdout is claimed.

For each directional comparison $A$ against $B$, count strict wins $A_i<q B_i$ with $q=0.98$ unless changed below. Count reverse wins analogously and report practical ties. Under the null that the probability of a practical win is at most half, use the exact upper binomial tail with **all 128 devices** in the denominator. Apply Holm step-down at 0.05 jointly to all 30 comparisons. Require both adjusted significance and $\bar A<q\bar B$. The latter is a mean-effect screen. Failure gives no proof of equivalence or reverse significance. Estimates are conditional on calibration.

| Gate · HYPOTHESIS | All listed comparisons must pass |
|---|---|
| Device (3) | Shared and instant intact D RMS each below local D RMS, and RMS of local intact minus reset D below RMS of local reset D, all with $q=0.80$. Require median local intact and reset D RMS each above 0.002. |
| Tracking (2) | Live beats silence on local raw motion and H loss. |
| Spatial (11) | On local D loss live beats zero, tuned and matched frozen, instantaneous elastic, shared, probe mean, held mean, probe rotation, release rotation, release mean and erased. |
| Continued (2) | On local D loss live beats each of freezing at release and at probe onset. |
| Observations (2) | On local D loss live beats both selected and matched force-only predictions. |
| Specific (4) | On local D loss live beats rational, matched tangent, simple relaxation and joint EKF. |
| Discrimination (4) | For each nonlocal twin, live beats zero on the loss for $D_{\rm local}-D_{\rm twin}$, and RMS error of the twin D prediction is below local D RMS with $q=0.50$. This allows real residual motion on intact twins. |
| Reference (2) | Separately, EKF beats zero and shared on local D loss. This asks if an informed rival can see the effect. |

If the device fails, record **UNINFORMATIVE DEVICE** and withhold physical interpretation. Otherwise **PASS** requires all gates except reference. Any miss gives **HONEST NULL** for the joint claim. Report subclaims narrowly. Beating uniform and spatially perturbed controls cannot establish sensor use or discrimination. A tie with a simpler local rule closes the special CLR claim here. There is no further tuning on this sample.

**HYPOTHESIS · Numerical checks.** Use RK4 with 4 device and 2 predictor substeps per interval and matching quadrature for power. Require finite states, positive live strengths, absolute device balance residual at most $2\cdot10^{-6}$, near versus far conditioning work difference at most $10^{-10}$, and absolute live residual at most $10^{-5}$. Require zero gap work, positive live writing and net increase of $L$ in every gap segment, spatial spread in predicted probe-onset strengths, bit-exact restoration and nontrivial effects of the two stops and late mean, rotation and erasure (peak local trace difference above $10^{-10}$ per device). Repeat the entire test with twice the RK substeps, keeping the same settings, observation clock and covariance rule. List changes to all comparison passes and gates. Withhold positive decisions on **any** such change. Preserve failed runs. Hash-lock the protocol, tests, practice, sources and analytical dependencies and commit cleanly before confirmation. Recompute outcomes at both resolutions from raw arrays. Replay in reverse family, candidate and fork order with optimized Python. Exclude timing and memory telemetry from byte equality.

**PRELIMINARY / EXPLORATORY · [Transplants](diagnostics.py).** Only after scoring the base trajectories, stop motion on local clones. Compare the true reset response with (i) live bonds and live evolution, (ii) the true effective stiffnesses $k_i e^{-z_i}$ and live evolution, and (iii) live relative strengths $K_i/k_0$ interpreted as $e^{-z_i}$ and true device evolution. Record the external state changes. Compare shape cosine and norm ratio of the near-minus-far relative stiffness vectors at each gap, including a two-edge direction from the public force alone. No intervention or hidden truth enters selection or a scored predictor. Swaps can expose mismatched amplitudes and dynamics, with no guarantee that these internal coordinates are interchangeable.
