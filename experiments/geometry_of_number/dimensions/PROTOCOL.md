# Can a system remember the handedness of a sequence?

Imagine three pushes in perpendicular directions. The last push goes up in one history and down in the other. Lengths, timings and all the angles between the pushes match. A mirror exchanges the histories. We ask whether the connections still hold that distinction after every moving part returns to the same position. A second question is whether we need to touch two parts together to hear it.

## Technical Details & Receipts

**HYPOTHESIS · R-U5.** Assess a specific consequence of moving from a circle to unit quaternions. Use a single scalar strength per ordered relation in every arm. Distinct directions, the order of input slots, an oriented read frame and a known multiplication table are supplied. No claim of a general advantage from more dimensions, a learned operation, discovery of handedness, physical chirality or holonomy. The two possible histories carry one binary label. An explicit register could store it directly.

### Design and independence

Use the anonymous order-8 XOR table of [tables.py](../universes/tables.py) at seed 96508. Each of the six permutations of standard sites 1,2,3 gives a cue pair a,b and a target c with a*b=c, b*c=a, c*a=b. Repeat each with opposite third directions. These are relabelings of one motif, never independent evidence. A reader receives the cue sites in order, physical response and a fixed right-handed coordinate system. Knowing the wired operation and the two sites suffices to locate c. **Predicting the sign is the substantive test.** No sign or third site goes to the reader.

Write with +i at a, +j at b, then ±k at c. Each kick moves the selected unit quaternion q by geodesic angle .9 radians to cos(.9) q + sin(.9) u, with u the prescribed signed axis projected onto the tangent plane at q and normalized. The specified directions at each step are orthogonal to the current q in exact arithmetic by symmetry. Between consecutive kicks wait g/8, then wait 16/8 after the final kick. Primary g=.125. Wider gaps .5 and 2 are descriptive repeats with identical scoring. Save the residual positions, reset all q to identity while keeping strengths, then probe. The same reset is used even when the residual motion looks small. Only a finite delay is tested.

Development used four sites with separate test conditions, including gap .27. An initial left-multiplication kick failed matched work on this fixture. Reflection reverses quaternion multiplication order and a site can already be moving before the third kick. The tangent kick above respects the reflection. The regression checks the whole checkpoint history, including the matched work and transposed strengths. No order-8 trajectory entered this design.

### Dynamics and accounting

**ALGEBRAIC IDENTITY · Analytic extension, no Lean claim for quaternion dynamics.** For each ordered row (a,b,c), use the real Euclidean inner product C = ⟨q_c, q_a q_b⟩ on unit quaternions. With Hamilton multiplication, the three real gradients are q_c conjugate(q_b), conjugate(q_a) q_c and q_a q_b. Weight by K, sum all occurrences including repeated sites and project onto each unit sphere's tangent plane. This gives q̇. The comparison deleting the vector cross product uses (xy + yx)/2 for all three products in the same formula, which follows by averaging both input orders. Its multiplication is commutative and need not be associative or norm-preserving.

Reuse the scalar mobility of [the circle flow](../living/flow.py) deliberately to keep adaptation matched. Write K̇ = η[R(K) C − K/4], R=I₁/I₀, η=1 living and 0 frozen. This is a specified positive mobility, with no inference that R is a quaternion partition function. Capital F = Σ(K C − U(K)), U′(K)=K/(4R(K)), U(1)=0. Along the autonomous continuous equations dF/dt = Σ‖q̇‖² + ΣηR(K)(C−U′(K))². This follows by tangent projection and the chain rule. Every ordered row pays once. At single-axis states the Hamilton dynamics restrict to the previous circle equations. Test that reduction independently, including evolved states. A one-axis circle lacks three orthogonal drives, so the primary matched comparison uses the same unit sphere with only the cross term removed.

Float64 RK4 evaluates the field at normalized intermediate positions and normalizes each completed step. Use ceil(24 n duration) steps per free interval and twice that count for the fine replay. Require positive K, finite records, quaternion norm-squared error below 10⁻¹², no free checkpoint capital loss over 10⁻⁹ and fixed-weight invariance. Raw q,K,F checkpoint order is birth, first kick, first wait, second kick, second wait, optional interruption, third kick, last wait, final reset. External jumps in that order are the differences with indices 0,2,4,5,7. Require mirrored work equal to within 10⁻⁹ for each writer. Save F before and after probing. Controls that replace K have transfer work relative to reset live F. Frozen, interrupted and other alternative mechanisms can have different work costs. Capital changes are internal accounting quantities.

### What survives in the connections?

**ALGEBRAIC IDENTITY.** Reflection reversing k while fixing i,j is an anti-automorphism of quaternions. Thus the paired live histories exchange K_xy and K_yx because the wired table is commutative and both input orders are present. After reset, each tangent coordinate of the linearized velocity has matrix −Bᵀ diag(K) B with B from [the scalar assay](../universes/PROTOCOL.md). A pair of reversed rows has identical incidence. The entire linear measurement agrees between mirrors.

**ALGEBRAIC IDENTITY.** On a reset clone, kick a by +i and b by +j at angle h=.2 each, and measure instantaneous k-axis velocity. Single kicks contribute zero to this component. Every j outside the cues except c has zero k-axis reply because its rows lack one of the inputs. At c the normalized response is

    v_c,k / sin²(h) = (K_ab − K_ba) + (K_bc − K_cb) + (K_ca − K_ac).

Each term comes from the cross product in one of the three gradient roles. This is a direct algebraic read of directional asymmetry, so a successful result also has a simple static explanation once K is given. Requiring this structure to form during the writes is separately testable.

### Decisions and controls

**HYPOTHESIS.** Choose the largest absolute normalized k-axis velocity outside the cues. Predict its site and sign. Count magnitudes or winning margins ≤10⁻⁷ as misses and abstentions. Apply the identical Hamilton reader after every writer. No adaptation occurs during an instantaneous measurement. Score every condition at every gap with no tuning.

- Check live K transpose symmetry, equality of the mirrored linear matrices, invariance of K under cyclic writer axis rotation (j,k,±i), and the direct velocity formula within 10⁻⁹. Require live vs fine maximum final K and normalized velocity discrepancies below 10⁻⁶. Stop interpretation on failed numerical checks.
- Require every site and sign correct on live and rotated writes with unchanged fine decisions. Swapping the reset K between mirrors must recover the donor sign and site on every trial. A common unordered strength per pair obtained by averaging reversed entries, mean-only strengths, frozen K=1 and K=2, the symmetric-product writer, and a living writer reset to identity immediately before the third pulse must all abstain throughout. These ablations remove separate ingredients.
- Require at most half jointly correct after shuffling all ordered strengths using one fixed random permutation per cue shared across mirrors and gaps, generated in cue order at seed 96509. These deterministic controls have no sampling p-value. Failing any gate withholds support at that gap. Report the wider gaps even if they fail. No claim of lasting memory, generalized arithmetic or improvement on independent prediction follows.

Run [study.py](study.py) through the enclosing locked runner. Retain all raw measurements, summaries and replay checks. [Development tests](test_study.py) never simulate the assessment.
