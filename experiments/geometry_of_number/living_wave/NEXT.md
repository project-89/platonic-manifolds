# Can the ring remember which side was stretched?

The first experiment left a simpler explanation standing. A ring might need to remember only how hard it was hit. A local memory should also predict what happens when the next push lands near the affected links or far away. Keep the small test push and the hidden sensor fixed, and change only which side received the earlier push.

The critical control is a material that recovers uniformly. If our detector finds the same local memory there, an ordinary wave left over from the earlier push may be fooling it.

## Technical Details & Receipts

**HYPOTHESIS · Design sketch only.** This is a proposal for a later preregistration, with no new benchmark outcome or approved thresholds. It draws on [Neon's feedback](SENSITIVITY_REVIEW.md). No changes to [the closed pulse study](README.md).

### A source with a physical reason for local memory

**HYPOTHESIS.** Keep the same ring and instantaneous elastic energy $W_e(d)=k_e(\sqrt{1+\alpha d^2}-1)/\alpha$. Compare three independently generated source families. The original source uses $W$ alone. For local recovery introduce a dimensionless internal spring variable $z_e$ and

$$
V_e(d,z)=e^{-z} W_e(d)+c z^2/2,\qquad
T_e=\partial_d V_e,\qquad c\tau\dot z_e=-\partial_z V_e .
$$

With $c,\tau>0$ a stretch increases $z$ from rest, softening that site. When strain vanishes, $z$ decays exponentially. For the uniform twin, use one shared $z$ driven by the mean of all edge gradients with the same $c,\tau$. Keep the same geometry, true stiffness draws and observation noise across twins. These laws describe the independent target. The competing living predictor keeps its own reciprocal CLR law.

**ALGEBRAIC IDENTITY.** Summing over sites with unit masses, reciprocal forces and drag $\gamma$ gives
$\dot E=u\cdot v-\gamma\|v\|^2-c\tau\sum_e\dot z_e^2$
for kinetic plus local elastic energy. The shared version replaces the final sum by the edge count times $\dot z^2$. The identity follows from the chain rule with cancelling mechanical power. It allows energy decay and temporary memory. This proposal has no Lean or numerical validation yet.

### A discriminating observation

**HYPOTHESIS.** Use fresh devices and hold the probe, sensor and quiet interval fixed within each paired draw. Rotate a conditioning push by half the ring. Match the torque envelope and record actual work. Include short, medium and long gaps relative to the independent relaxation time. During conditioning, allow all predictors the same noisy sensors. During the gap and probe, supply only the clock and prescribed external torque.

1. Clone each quiet state for a positive probe, a negative probe and no probe. Seal every predicted waveform first. Score the original response and the incremental probe response. With probe amplitude $a$, use the odd contrast $(y_+-y_-)/(2a)$ and monitor the no-probe response for carried motion.
2. Compare this contrast after nearby and distant conditioning. Ordinary nonlinear residual motion can still survive the subtraction. Require that a locality effect exceeds the paired effects for both the memoryless and the uniformly relaxing twins. On disposable source clones also equalize positions and velocities while preserving internal variables, accounting for the reset work. That intervention is a diagnostic, never a privileged predictor.
3. Give a direct filter estimating both motion and local stiffness, a simple local relaxation rule, a uniform adaptive ring and the full living ring matched observation and selection budgets. Include frozen, mean-matched, spatially shuffled, erased and inverse-restored bond controls at the gap boundary. Check that interventions really affect the predicted probe response.
4. Treat a complete device with all its gaps and forks as the statistical unit. Lock the scoring window, practical margin, calibration range and paired correction family before reading outcomes. A tie with the best local alternative closes the special CLR claim. A tie with uniform stiffness or a locality effect that survives reassignment closes the spatial-memory claim. A source that fails to express the predicted contrast is an uninformative test of that claim.
