# What would distinguish a living bond from a change of speed?

## Story emerging from the calculation

Can we tell from an oscillator's motion whether its changing links do more than speed up or slow down the whole system? In a small, deliberately prepared ring, the answer is yes. Moving the strong links around the ring changes which arrangement comes out ahead after a nudge. Weakening all the links together reverses the order. A simple curve that copies the original result misses the reversal.

The cause is local. How much a link changes in response to agreement depends on the strength it already has. The two arrangements cancel several simpler explanations, including an equal speed change everywhere. They also show why a single beautiful response can mislead us. Many different rules can copy one reading.

The next step is to ask whether a recording from an independent system shows the same reversal, and whether allowing the links to affect motion improves a forecast of a hidden sensor after the input stops. The equations put a limit on the ambition. Repeating a cycle while the links keep changing requires outside work in this model. A pulse followed by silence is the clean first test.

## Technical Details & Receipts

**Status.** Local analytical note and deterministic unit checks. This is neither a preregistration nor an audited experimental result. No model weights, arithmetic labels, hidden periods, test corpora or neural substrate enter. The argument concerns a reciprocal finite phase ring. It grants no result about arithmetic, spectra of number-theoretic operators, or intelligent behavior.

**Background.** The [prior audit](../llm_prime_horizon/POST_RUN_REVIEW.md) found a range limit on its capable frozen models. It left the mechanism unresolved. The [earlier response tests](../../../docs/geometry_of_number/RESPONSE.md) showed how matching integrated pull could reproduce a weak signal. Stability with plastic coupling has a substantial literature, including [Gushchin, Mallada and Tang](https://arxiv.org/abs/1602.07012). The calculations below are specific to the local CLR equations. No priority claim is made.

### The paired prediction

**PROVEN (Lean 4)** · [RingResponse.lean](RingResponse.lean) uses the pinned Foundation definitions of `clrDrift` and the von Mises ratio. `tangent_match` shows that the affine tangent to the gain at a positive strength reproduces both the instantaneous rate and its first variation along any differentiable input path there. This statement is local to the expansion point.

**ALGEBRAIC IDENTITY** · Use the reciprocal circle specialization of the coupled oscillators in [living/flow.py](../living/flow.py). Time, strength, and capital are dimensionless. Orient ring edges from site $i$ to $i+1$ modulo eight, with incidence matrix $B$ (one $-1$ and one $+1$ per row). The law is

$$
c=\cos(B\phi),\qquad \dot\phi=-B^T(K\odot\sin(B\phi)),\qquad
\dot K_e=\eta[c_e R(K_e)-2K_e/r],\qquad R=I_1/I_0 .
$$

A bond's capital contribution is $K_e c_e-U_r(K_e)$ with $U_r(1)=0$ and $U'_r(k)=2k/(rR(k))$. Both placements receive the same initial phases. Even sites have phase zero. Odd sites receive $\pi/2,0,\pi/2,\arccos(1/3)$ in that order. Each successive pair of edges therefore has a common agreement.

| Pair of consecutive edges | 0, 1 | 2, 3 | 4, 5 | 6, 7 |
|---|---:|---:|---:|---:|
| Agreement | 0 | 1 | 0 | 1/3 |
| A, strength per edge divided by scale | 1/4 | 11/4 | 21/4 | 31/4 |
| B, strength per edge divided by scale | 11/4 | 21/4 | 31/4 | 1/4 |

At any common scale $s>0$, both start with strength sum $32s$, alignment $32s/3$, identical maintenance cost and capital jump $-64s/3$ from the aligned state at the same strengths. The arrangement is **supplied**. Matching this instantaneous jump says nothing about the cost of fabricating or learning the initial arrangements. After release the primary trajectories evolve freely with positive bonds. Frozen strengths are baseline controls only.

Let $D_s=\sum_e K^A_e-\sum_e K^B_e$. The signed diagnostic $G(s)=\dot D_s(0)$ is the **initial rate gap**, distinct from a final accuracy, a capital difference or a finite-time velocity. Direct substitution yields

$$
G(s)=\frac{2\eta}{3}\left[
R(31s/4)-3R(21s/4)+3R(11s/4)-R(s/4)\right].
$$

**PROVEN (Lean 4)** · For $\eta>0$ the exact results are $G(1/4)<-\eta/500$, $G(1)>2\eta/25$ and $G(2)<8\eta/15$. The instantaneous rate gap is strictly negative at $s=0.2799$ and strictly positive at $s=0.2800$. Continuity forces at least one zero in that open interval. The existence proof makes no uniqueness claim. The small-scale setting and narrow interval were identified during numerical exploration. The subsequent rational inequalities use the integral definition and recurrence of the modified Bessel functions, with no floating-point premise. The bound is independent of the common maintenance parameter $r>0$.

**PROVEN (Lean 4)** · Any rule of the form $f(c)+g(K)+c(a+bK+dK^2)$ gives zero initial gap. A fixed cubic gain scales this gap by eight on doubling. Its error at double scale exceeds $8\eta/75$ if it matched the original exactly. Every positive saturating gain $aK/(b+K)$ has a positive gap at every positive scale. The small-scale sign rules out this entire family. A more flexible gain can still interpolate the tested points. The theorem `grid_alias` constructs an exact ambiguity at the base grid. An observer with direct access to the formula can compute all the gaps. These are controls on mechanism identification.

### Observable and causal controls

**PROVEN (Lean 4) under the local premises** · At a chosen delay, fork each state. On the disposable copies reset the phases to zero at even sites and $\pi/2$ at odd sites. The sum of the four even velocities then reads every bond once. Subtract the two sums. This is an active probe and its external reset does not enter the uninterrupted trajectory. `phase_read` checks the algebra, `short_delay` the conditional positive sign, and `early_read` a finite lower bound at unit scale assuming the stated derivative envelope.

**ALGEBRAIC IDENTITY** · For the latter bound take $s=1,\eta=1,r=20$. On $[0,10^{-4}]$ the initial $K\in[1/4,31/4]$ remain in $(0,10)$ by a first-exit bound, since $|\dot K|\le 2$ in the box. Then $|\dot\phi_i|\le 20$, $|\dot c_e|\le 40$, $0<R<1$ and $0<R'=1-R^2-R/K<1$. Hence $|\ddot K_e|\le 42.2$ and $|D_1''|\le16\times42.2<676$. This hand derivation supplies the envelope. The Lean implication gives $D_1(10^{-4})>10^{-6}$. No finite-delay null for all simpler rules follows from equality of their initial rates.

**ALGEBRAIC IDENTITY with PROVEN (Lean 4) local steps** · The rate gap alone cannot establish feedback. A passive writer could compute the same initial rate. To test the return path into motion, compare the live trajectory to a clone whose force uses its initial strengths. No reset here. Both start at the same phases and velocities. On an odd site with equal incident strengths $k$ and equal initial drifts $d$, subtracting the accelerations cancels the two phase-force derivatives. The remaining term divided by the initial nonzero site velocity is $d/k$. In particular,

$$
\frac{\ddot\phi_7^{live}-\ddot\phi_7^{fixed}}{\dot\phi_7(0)}
-\frac{\ddot\phi_1^{live}-\ddot\phi_1^{fixed}}{\dot\phi_1(0)}
=\frac{\eta R(K_7)}{3K_7}>0 \quad(t=0).
$$

A common smooth clock change with matched starting speed contributes the same normalized acceleration at both sites. It cancels. The product rule, cancellation and positive contrast are kernel checked. The application to these site labels follows from the incidence convention above. Any model with suitable independent local gains could also produce a nonzero contrast. This is a check of spatially different feedback, with no demonstrated predictive advantage.

### From settling to a wave

**PROVEN (Lean 4) under the displayed dynamics** · [WaveBalance.lean](WaveBalance.lean) uses Foundation's actual `BondGraph`, `phaseGrad`, `freeCapital` and `clrCost`. The separate inertial extension uses $\dot\phi_i=v_i$, $M_i\dot v_i=-\partial_i H-\gamma_i v_i+u_i$, $H=-\sum K_e c_e$, with unchanged living bonds. Take constant positive masses and strengths that stay positive, $r>0$, $\eta,\gamma_i\ge0$. Set $L=F-\sum M_i v_i^2/2$ where $F$ is free capital.

$$
\dot L=\sum_i\gamma_i v_i^2+
\sum_e\eta R(K_e)(U'_r(K_e)-c_e)^2-\sum_i u_i v_i .
$$

An interior instant of changing coupling contributes strictly to the nonnegative loss terms. If $L$ returns to its starting value, the integrated torque work must have increased. This follows by applying `return_requires_work` to $L$ and cumulative work. With no drive, an exact closed orbit with ongoing bond change is impossible under these premises. Transient waves, driven oscillation, a steady rotating frame with no losses, and nonreciprocal or other active dynamics have different scopes. No numerical wave simulation was run. The earlier phase-only read uses velocities in the first-order solver. Transferring it to inertia would require measuring force or corrected acceleration.

### Numerical receipts

**PRELIMINARY / EXPLORATORY** · [Check source](check.py) · [Ring readings](check.json) · [Feedback readings](feedback.json) · [Interactive comparison](comparison.html). These are deterministic checks of the named equations with $r=20,\eta=1$. Scaling is external preparation. No fitting occurs except for the explicitly informed cubic interpolating the four unit-scale gain values. This is an algebraic control on the initial reading. Its extrapolated gain need not be physically viable as a bond law.

| Scale | Living rate gap | Cubic fixed at unit scale | $K/(2+K)$ | Phase read gap at $10^{-4}$ |
|---:|---:|---:|---:|---:|
| 1/4 | −0.00532704 | +0.00501434 | +0.02701538 | −5.13377e−7 |
| 1 | +0.32091763 | +0.32091763 | +0.16545933 | +3.21976e−5 |
| 2 | +0.38852031 | +2.56734101 | +0.24380952 | +3.90612e−5 |

At quarter scale both sums rise initially, with B rising faster. At unit scale both fall, with A falling more slowly. The solver check also halves the delay, reverses the batch, refines the integration step and tests the frozen control. The acceleration check uses velocity differences at $2\times10^{-6}$ and $10^{-6}$ and linear extrapolation to zero step. All six absolute errors are below $10^{-9}$. The small sign is delicate. For the quarter-scale read at $10^{-4}$, a worst-case error below $6.4\times10^{-8}$ on **each** of eight velocity readings would suffice to preserve the computed sign in the absence of other errors. Parameter uncertainty and probe preparation errors need their own budget.

**PRELIMINARY / EXPLORATORY** · [Timing check](timing.json). Numerical root finding locates an instantaneous zero near $0.279949$. A probe measuring $D_s(t)/t$ instead sees a zero near $0.278903$ at $t=10^{-4}$, $0.279426$ at half that delay and $0.279687$ at one quarter. At $s=0.279$, even the sign differs between the instantaneous value and the longest delay. This bias is larger than the width of the certified bracket. Predict the actual delayed sensor reading before any trial. Comparing a delayed read directly with the instantaneous interval could reject the correct equations.

### What earns a further claim

**HYPOTHESIS** · Start with a pulse and a quiet interval. Characterize an independent physical ring or a source of data whose equations do not prescribe CLR. Reserve complete drive histories, strengths and sensors before fitting anything. Use the fixtures above for calibration only. Establish the measurement resolution before committing a sign prediction. A sign mismatch beyond the error budget rejects this response law for that device.

Then commit forecasts of an unobserved sensor's motion before and after a perturbation. Require benefit on held-out traces over an equally informed damped oscillator model with a flexible nonlinear response, a direct state estimator, a passive writer, and matched fixed and reassigned couplings. Match state access, development tuning budget, probe count and injected work. Cut feedback and restore it on cloned histories. A tie with the strongest rival closes the performance claim. A predicted loss of benefit under the cut and recovery on restoration isolates causality. A rate signature by itself earns no skill claim.

An arithmetic test is a separate step. Supplying a bank of the target periods would test an instrument with those periods installed. A claim of emergent structure would require withholding the target relations from construction and showing independent transfer to unseen relations and sizes. The [spectral requirements](../../../docs/geometry_of_number/PROGRAM.md#r-g6--what-would-earn-a-spectral-claim) remain open.

### Replay

The leaf source for `living/flow.py` is `5c761297196f89d09c15e5709bf2382e3759b187`. The script checks its SHA-256. Foundation is used read-only at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, with its dependencies built. Set `FOUNDATION` to its location. From this folder, run

```sh
NOTE_DIR="$PWD"
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$NOTE_DIR/RingResponse.lean" &&
  lake env lean -DwarningAsError=true "$NOTE_DIR/WaveBalance.lean")
python3 -I -B check.py | cmp - check.json
python3 -I -B -O check.py | cmp - check.json
python3 -I -B check.py --feedback | cmp - feedback.json
python3 -I -B -O check.py --feedback | cmp - feedback.json
python3 -I -B check.py --timing | cmp - timing.json
python3 -I -B -O check.py --timing | cmp - timing.json
shasum -a 256 -c receipts.sha256
```

[Lean log](lean.log) · [SHA-256 list](receipts.sha256). The final section of the log records the exact source digests after narrowing the interval. The checks used Python 3.11.7, NumPy 2.4.6 and SciPy 1.17.1 on arm64. Byte equality is a local replay check. Other numerical environments can differ in their last bits.
