# Can the observer reject a false memory without knowing the spring law?

The most useful signal prevented a spring from softening when the material had already bounced back. A simpler observer still reacted to the right readings, but it also reacted to ordinary bending. Several assumptions changed together in that check. We should separate them before changing the living spring rule again.

## Technical Details & Receipts

**HYPOTHESIS · design sketch only.** The [prior practice comparison](DIAGNOSTICS.md#what-if-the-observer-does-not-know-the-material-law) changed the reference force, state dimension, parameter prior, observation gains, process noise and shadow dynamics. A poor showing cannot identify which change mattered.

### Smallest discriminating comparison

Start from the fixed sine reference control. Freeze all gains, velocity noise, stiffness, drag, angle, shadow update, sampling and downstream living dynamics. Change **only** the observation reference's instantaneous force function, with its corresponding derivative in the displacement calculation. Compare the sine law with a fixed generic arctangent spring. Keep the exact nominal elastic form as a model-informed reference control. No paired-strength inference in any arm. Pick the generic law and coefficient before opening any new devices. Keep the frozen references separate from the living predictor.

Use fresh devices with the same matched local, shared and instant conditions and a balanced plan for all gaps. Require each candidate to improve on correct versus exchanged gate assignments, stay below both false-response limits and forecast both material contrasts. Include the local response, long wait, mean-error checks and simple gated relaxation. Keep the same input budget. Predeclare the margins, correction family, seeds and numerical checks in a separate protocol.

If the generic spring passes all material checks, the exact reference family would be dispensable for that regime. If only the nominal spring passes, that would support dependence on detailed force calibration. If none passes, the next variable to isolate would be estimation of fixed stiffness variation. A failure here would concern these observers only.

Separately, the [motion restarts](CANCELLATION.md) show why changing the propagation force while leaving stored memory unchanged cannot be assumed to improve forecasts. Keep the propagation law fixed during the observer comparison so that the two questions stay separate.
