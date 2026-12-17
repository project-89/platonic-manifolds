# Do the waves emerge from the connections?

Give each site a random orientation and let neighboring sites interact. Do they settle into the family of waves used by the Field Calculator? The graph contains those patterns. Our question is whether the usual dynamics actually choose them. Agreement could erase every distinction. Even if a nonuniform pattern survives, it could recover only the smoother half of the family.

Keep the unassisted experiment separate from two deliberate interventions. In one, discourage everyone pointing the same way. In the other, reward neighbors for opposing each other. They reveal which kinds of motion the graph permits. They cannot rescue a failure of the unassisted law.

## Technical Details & Receipts

**HYPOTHESIS · R-V1 · Fixed local exploratory pilot, 17 December 2026.** Lee Smart's [open Field Calculator](https://github.com/vfd-org/vfd-field-calculator/blob/main/docs/SCIENCE.md) and [wave clock](https://github.com/vfd-org/vfd-field-calculator/blob/main/src/engine/dynamics.ts) motivate the external criterion. Independent implementation. No external code, network, pretrained models, arithmetic training data or neural network. No test of his mediator or prime simulations. The target family W is necessary for this version of the calculator. Its unit, multiplication rules and other symmetry operators are additional choices. Membership alone cannot demonstrate arithmetic.

### What is allowed into motion

**HYPOTHESIS.** Use the [exact reference graph](../cell_reference/README.md), hidden behind a random relabeling (NumPy default_rng seed 621600). Supply only the binary graph. Degree d=12, n=120. One comparison graph uses 7,200 accepted random disjoint edge switches, seed 621601. Both are connected with equal degree. Use the same 16 independent initial spin arrays (seeds 621700 through 621715, normalized independent standard Gaussian four-vectors) for both graphs and all arms. Each starts with unit couplings. No coordinates, golden coefficients, eigenvectors, arithmetic conventions, edge angles, angular velocities or VFD wave steps in the evolution. The graph and spin dimension are deliberate inputs. One null graph and repeated starts support descriptive contrasts, not population claims.

**ALGEBRAIC IDENTITY · Model.** Unit quaternions qᵢ with real alignment qᵢ·qⱼ, counted once per undirected edge. Use dimensionless time. For sign s and a fixed penalty β,

    cᵢⱼ = s qᵢ·qⱼ,    hᵢ = (s/d) Σⱼ Kᵢⱼ qⱼ − β mean(q)
    qᵢ′ = hᵢ − (qᵢ·hᵢ) qᵢ
    K′ = c R(K) − 2K/d,       R(K) = I₂(2K)/I₁(2K)
    F = Σ_edges [Kc − U(K)] − β n d ‖mean(q)‖²/2
    U(1)=0,    U′(K)=2K/(d R(K)).

The on-sphere spin derivative is the constrained gradient divided by d. The live per-edge law uses Foundation alignedCliffordCLR_SU2 at η=1, r=d (prebuilt e8c700f5854039655f18c672d0daee133d08f711, Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean). The shared control evolves one common strength from the mean c. The frozen control fixes K=1. For live dynamics F′=d Σ‖q′‖² + Σ(K′)²/R(K). Shared motion replaces the latter sum by the edge count times its common term. Frozen motion omits it. No drives or changes to the topology after initialization. The derivative is a continuous-time derivation, separate from software checks. The spin flow is dissipative, with no spontaneous second-order clock assumed.

### Hypotheses and scoring

**HYPOTHESIS · Primary.** Unassisted live, s=+1, β=0 on the intact cell at t=64. The external scorer evaluates the raw 120×4 spin matrix Q. No centering, demeaning, best checkpoint, projection or column fit before scoring. Let A be the intact adjacency in the same labeling for both graphs and T=A/6. Report squared Frobenius fractions in the constant mode and in the two real eigenspaces T=φ and T=1−φ using exact reference coordinates. Their sum is target mass. Also report relative Frobenius residuals of (T²−T−I)Q and X₁₀−Q with X₀=Q, X₁=TQ, Xₜ₊₂=T Xₜ₊₁−Xₜ. These clock steps are a readout only.

Require ≥14 of 16 starts each to give ≥90% target mass, ≥10% in each branch, and ≤10% clock error. Require the smallest eigenvalue of the aggregate 8×8 projected covariance, normalized by total raw energy across all starts, to be ≥1%. The intact mean target mass must exceed the null by ≥25 percentage points. These are operational criteria for spanning both branches across starts. A single quaternion field can span at most four independent columns. Only credit local adaptation if the primary passes and mean target mass also beats both frozen and shared controls by ≥5 points. No tuning, no replacement criteria or inferred significance. A primary failure leaves recovery of an individual branch open.

**HYPOTHESIS · Diagnostics.** Repeat every arm for balanced attraction (s=+1, β=d/2, the uniform strength ceiling) and opposition (s=−1, β=0, a fixed sign reversal). These interactions are supplied, informed by the exact spectral extremes. Compare every arm at the same simulation time. Shared control separates uniform adaptation from independent adaptation but does not match integrated pull. Report each branch and uniformity over time. Do not pool opposite signs into a claim that either law recovered the whole space.

**HYPOTHESIS · External linear readout.** Separately take the leading eight left singular vectors of the raw endpoint columns of the first eight starts. Report projector overlap with W (trace of product / 8), its clock error and the energy it retains on the last eight starts. Repeat by concatenating the balanced and opposed fields within each start as a deliberately combined diagnostic. Rank eight is supplied here. Withhold all fitted scores when the eighth singular value or its separation from the ninth is ≤10⁻⁸ times the first. Save the spectrum in all cases. Even a good fitted recovery alone cannot establish raw selection. Keep these postprocessing results separate. Score on the original labeling even for the rewired controls, which test alignment to the destroyed geometry.

### Checks

**HYPOTHESIS · Numerical protocol.** Float64 classical RK4 with unit retraction after every full step, Δt=1/16. Save raw spins, strengths and free capital at 0, ¼, 1, 2, 4, 8, 16, 32 and 64 for every arm. Check finite arrays, positive gains, motion from unit gain >10⁻⁴ per living start, constant frozen gains, norm error <10⁻¹⁰ and no saved capital drop above 10⁻⁷. Refine the first two starts on the intact live graph in each mode at half step. Require max absolute spin and bond discrepancy through t=4 <10⁻³ and final fractions within 0.01. Flag any violation and retain failures. Unit tests check gradients, reindexing, independent Bessel evaluation, analytical fixtures and exact polynomial relations. Replay separately from a clean git archive and compare bytes. No causal claim of adaptive advantage based on a diagnostic arm.

### Before-run addendum following independent R1

**ALGEBRAIC IDENTITY.** The [review](REVIEW.md) identified an obstruction. A single exact unit quaternion field in W cannot occupy both real branches. The original approximate joint test remains in place. No numerical trajectory was inspected to learn this. The singular value guard now suppresses non-identifiable fits. Its rank-one and rank-four fixtures passed.

**HYPOTHESIS · Additional endpoints, no rescue.** Count starts satisfying target mass ≥90% and clock error ≤10% without requiring both branches. For each graph, interaction and arm also count how many such starts have smooth or opposite fraction ≥90%. Inspect ensemble coverage separately. Require ≥14 wave matches, at least two smooth and two opposite matches, and the same one-percent minimum aggregate eigenvalue for coverage across starts. Every condition is scored on the same fixed endpoint. The actual arithmetic of individual numbers, dynamical recurrence under the spin law and natural emergence of the supplied signs remain untested.
