# Can the links themselves keep a shape from collapsing?

In the first experiment a separate pressure kept the arrows from all pointing the same way. Here we remove that pressure entirely. We ask whether ordinary agreement along connections that reverse some incoming arrows can do the same job while paying the cost of keeping those connections alive. We will check the entire shape, since a crowd pointing in just two opposite directions also has perfect balance.

## Technical Details & Receipts

**HYPOTHESIS · R-V2.** Prospective exploratory test on a known graph following [R-V1](../cell_selection/README.md). No claims about choosing signs from an unsigned objective, spontaneous formation of this graph, fundamental physics, discovery of a clock, or selecting both golden branches. The smooth branch alone is the target. All choices below precede integration.

### What is supplied

The original 600-cell adjacency A comes from [cell_reference](../cell_reference/README.md), relabeled by NumPy default_rng(714200).permutation(120). Dynamics receive a signed graph S and independent normalized Gaussian four-component unit spins, with identical starts in all cases (seeds 714210 through 714225 inclusive). We choose the width, common frame and transport rule. No vertex coordinates, target frame, wave or evaluation data enter the integrator. All gains initially equal 1. Each undirected bond pays once. Signs are reciprocal central quaternion transports +1 or −1. No force uses a center, an eigenvector or a prescribed balance coefficient.

* Dense test. Off = 11ᵀ−I. **complement** uses S=A−Off, opposing precisely the absent links, r=107. **complete** uses −Off, r=119. **permuted** applies default_rng(714205).permutation(120) to the complement only, leaving starts and scoring labels unchanged. Also check the relabeled Gram. No claim of matching degree between complete and complement.
* Sparse test. From A find the unique farthest vertex by shortest path for each site. Call this permutation P. Verify P²=I, PA=AP and disjoint A and AP. **mirror** uses S=A−AP, **positive** uses A+AP. **flat** switches the latter by hᵢhⱼ with h positive on the lower numbered member of each pair and negative on the other. **scramble** multiplies those signs by independent fair signs on each unordered pair of representatives (seed 714202, upper triangle in the full vertex array). These four have identical support, r=24. The three signed cases have identical positive/negative degree and S P=−S. The flat case admits a relabeling of spin signs making all links attractive. Include **plain** A with r=12 as the earlier attraction control.
* Test both a moving shared gain and a fixed gain of 1 (baseline only) in every case. Test independent moving gains in every sparse case including plain. No local dense test here. A shared positive gain changes only the speed of the spin trajectories for any given S. Fixed time is not fixed accumulated spin time. No claim of a speed or quality advantage over frozen coupling.

### Law and measurements

**ALGEBRAIC IDENTITY under the chosen dynamics.** Let cᵢⱼ=Sᵢⱼ⟨qᵢ,qⱼ⟩ on an edge, r the absolute degree and R(k)=I₂(2k)/I₁(2k). The spin velocity is the unit tangent projection of Σⱼ Sᵢⱼ kᵢⱼ qⱼ/r. A local strength moves at cᵢⱼ R(k)−2k/r. A shared strength uses the mean c over edges in the same law. Free capital is Σ_edges [k c−U(k)], U(1)=0 and U′(k)=2k/(r R(k)). Its time derivative is r times total squared spin speed plus Σ_edges k̇²/R(k), including the multiplicity of a tied gain. This follows by differentiating with respect to both endpoints and summing the strength derivatives before applying the shared law. A frozen control has only the spin contribution. No causal inference from an increasing score.

**PRELIMINARY / EXPLORATORY.** Reuse R-V1 response and maintenance quadrature. Classical RK4 with row normalization after each full step, dt=1/16. Record 0, .25, 1, 2, 4, 8, 16, 32, 64. Dense cases continue to 128 and 256 because their target spin eigenvalue divided by degree is much smaller. No early stopping or extending unsuccessful cases. Archive q, k, F at all checkpoints. Require finite values, matched starts, unit norm within 1e−10, 0<k<13 after full steps, movement >1e−4 in at least one saved gain per moving start and none if frozen, saved capital increments ≥−1e−6 up to a strict boundary. For mirror shared and local and complement shared repeat the first two starts with dt=1/32. Require max q,k deviation through t=4 below .001 and final changes in smooth share, uniform share and maximum Gram error below .01. A failed numerical check prevents a positive verdict. Preserve all attempts.

### Decisions

**HYPOTHESIS.** At the final checkpoint a hit requires maximum absolute error ≤.01 across all entries of QQᵀ versus the original smooth unit-row Gram and relative Frobenius return error ≤.01 under the separate readout X₀=Q, X₁=TQ, Xⱼ₊₂=TXⱼ₊₁−Xⱼ, T=A/6 at step 10. Neither return nor balance alone suffices. A sustained case requires ≥14/16 hits and final mean strength >1 in every start. This is a finite-time criterion, not proof of asymptotic survival.

1. Exact route passes if shared complement is sustained, shared complete and shared permuted each hit ≤2/16 and permuted matches its own relabeled Gram within .01 on ≥14/16 (Gram only).
2. Sparse route passes if shared mirror is sustained and each other shared sparse case hits ≤2/16.
3. Separately test the same sparse decision with local strengths throughout. Unmatched strengths can break the mirror cancellation. No extrapolation from a shared-gain result.

Report all controls including frozen, no significance or population inference. The permutation and scramble are individual diagnostics, not distributions. The graph encodes the answer through its spectrum. This probes selection by supplied relationships. The external clock and Gram are related diagnostics, not independent replications. Recompute the summary from raw arrays, verify all digests and compare a second run under optimized Python byte for byte in separate clean archives of the locked Git source.
