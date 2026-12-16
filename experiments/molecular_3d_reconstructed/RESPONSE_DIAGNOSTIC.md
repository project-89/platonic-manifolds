## Story Emerging from the Data

A sideways push also stretches the distances to the end atoms slightly.
That can add a restoring force if the molecule is already under tension,
or encourage a bend if it is compressed. We can use the original forces
to account for that contribution and ask how much remains for the
neighbors to predict.

## Technical Details & Receipts

**HYPOTHESIS · M3D-11 supplementary diagnostic.** Specified during
execution after the maps were sealed and before reading any test
response or forecast score. This is outside the [primary preregistration](RESPONSE_PROTOCOL.md).
No new solves or votes. Keep it exploratory irrespective of the result.

**ALGEBRAIC IDENTITY · local chain rule.** In the original straight
coordinate frame put the central atom at (0,q) relative to the terminal
line. To keep adjacent lengths a and b fixed shift the left and right
terminal x coordinates to −√(a²−q²) and √(b²−q²). At q=0 their first
derivatives vanish and their second derivatives are 1/a and −1/b.
For a smooth translation-invariant energy the curvature of this
fixed-length path is therefore the straight-push curvature minus
T = F_left,x/a − F_right,x/b. This uses the actual total terminal
forces and the same relative central displacement. It does not require
independent central springs. The finite-difference estimate remains
subject to truncation and electronic error.

Report the signed nuclear and remaining electronic parts of the measured
sideways stiffness, T, and the residual k−T. For a descriptive test,
keep the original weights, transfer only the reference residuals and
restore the query's own T. Compare with adding the reference mean
residual. Use identical group RMSE and report the full comparison,
including any regressions. No new gate, parameter choice or claim of
independent confirmation.
