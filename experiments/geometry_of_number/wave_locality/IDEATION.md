### Plain-Language Takeaway

This paired-pulse design asks the right question: after a push fades, can a living ring remember *which side* was stretched, rather than carrying a leftover ripple or softening everywhere? Fixing the probe and hidden sensor while moving only the earlier push isolates location, provided we score the spatial difference directly and close two shortcuts.

### Three Design Recommendations

**1. Strongest falsifiable readout**
Score predictors directly on the **near-minus-far odd probe contrast** at hidden points, not just raw incremental waveforms where global stiffness dominates. Inside a pre-locked gap where the zero-motion reset shows residual ripples no longer drive the true contrast, require three paired checks:
- On the **local** target, live CLR beats the uniform ring and shuffled-link control on that spatial contrast.
- Any CLR-specific claim requires beating or matching the local extended Kalman filter and simpler local relaxation rule on the same contrast.
- On the **shared** and **memoryless** twins, check whether CLR falsely predicts a spatial contrast when the true contrast is near zero, exposing a blind one-sided dent rather than inferred locality.

**2. Shortcut to prevent**
**Unequal absorbed work on uneven rings.** With heterogeneous springs, a fixed torque envelope moves a softer side farther and injects more total energy, shifting *global* softening too. That lets even the shared target and a uniform ring create a fake near-minus-far contrast. Also watch nonlinear wave leakage: because stiffness drops with the *square* of residual stretch, opposite-sign subtraction cancels linear ripples but not squared leftover motion. **Fix:** counterbalance mirrored probe sites on each device (or match delivered work) and lock gaps where reset and unreset contrasts agree.

**3. Most informative control if CLR fails**
Run a **diagnostic link-and-state swap at the probe boundary** (never a scored rival): put CLR's inferred links into an exact quiet ring, and put the source's true local stiffnesses into CLR's live dynamics. This cleanly separates failing to *write* location from noisy partial sensors, *erasing* it during the gap, or letting wave-tracking error bury valid spatial memory.
