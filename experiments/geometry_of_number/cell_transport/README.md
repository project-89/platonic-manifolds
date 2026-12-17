# Why agreement can preserve a shape, and why it can erase one

We asked whether the Mother Primitive could supply the pressure that kept our earlier experiment from collapsing. **It can, once the relationships specify what agreement means.** On some connections, an incoming arrow arrives reversed. A group that all points the same way now disappoints some of its neighbors. The network can do better by spreading out.

The most revealing case is a loop. Follow its instructions around to the start and your arrow comes back reversed. When every link matters equally, the best compromise shares the turn evenly. Many such loops overlap. On the graph we supplied, the original shape makes the best compromise on all of them at once. Starting with random directions, the network recovered that shape.

There is a second way to deal with the conflict. Give every link its own strength and the system can weaken the inconvenient ones. The arrows then line up on a single axis. **The simpler arrangement can earn more free coherence capital.** We found this in the runs and then proved a strict comparison. The score rewards the relationships the system keeps. We need a separate test of what remains of the original geometry.

The next experiment should let whole loops adapt independently. This would let the network change which regions matter while keeping a difficult link accountable to the loop it belongs to.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-V2.** [Locked protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Interactive figure](../../../results/geometry_of_number/cell_transport/selection.html) · [Raw report](../../../results/geometry_of_number/cell_transport/run/report.json) · [Replay](REPLAY.md). Study of the smooth branch of the [600-cell used in R-V1](../cell_selection/README.md). We supplied the graph, width, a common frame, the sign selection rule and the permitted sharing of strengths. Only the graph determines the antipodes. Neither reference coordinates nor a spectral solution enter the dynamics. The graph itself contains the information needed to reconstruct the shape.

### What follows from the Mother Primitive

**PROVEN (Lean 4) under premises.** [Ordinary attraction](../cell_consensus_proof/README.md) always admits consensus as a best spin choice at any feasible nonnegative strengths and spin-independent maintenance cost. The gap to consensus is half the weighted sum of squared neighbor distances. Optimizing strengths under a spin-independent budget cannot reverse this inequality. This is an objective comparison, with no guarantee of convergence.

**PROVEN (Lean 4) under premises.** In the [Clifford quaternion embedding](../cell_penalty_proof/README.md), the central transports +1 and −1 score the positive and negative inner products. We use left transport of spins, where the two signs are distinct. Conjugation of spatial rotations by −1 would be trivial. A change of site signs must transform the incident transports as well. The product of signs around a loop is unchanged. These central signs commute. The result needs no non-Abelian dynamics.

**ALGEBRAIC IDENTITY.** For symmetric signs S, unit spins Q and positive strengths, count each edge once. The [equations](motion.py) use absolute degree r, signed alignment cᵢⱼ=Sᵢⱼ⟨qᵢ,qⱼ⟩, response R(K)=I₂(2K)/I₁(2K) and maintenance slope U′=2K/(rR(K)). At mobility one,

    F = Σ_edges [K c − U(K)]
    q̇ᵢ = tangent projection of Σⱼ Sᵢⱼ Kᵢⱼ qⱼ / r
    K̇ = c R(K) − 2K/r
    Ḟ = r Σᵢ ‖q̇ᵢ‖² + Σ_edges K̇²/R(K) ≥ 0.

A tied gain uses the mean c in its drift, with each edge still counted in the rate. The [conditional rate and clock proof](../cell_tied_proof/README.md) checks the scalar derivative, site work and time change. Differentiating the graph sum is a hand step. A common positive K multiplies the entire spin field, so fixed time compares different amounts of motion. No gain in selection from shared plasticity follows. Independent gains can rotate the field.

### Two constructions and one obstruction

**PROVEN (Lean 4) under premises.** The [survival calculation](../cell_survival_proof/README.md) rules out a simple self-sustaining common opponent on all distinct pairs under this law. Its mean signed alignment is at most 1/(n−1). At r=n−1 this forces K̇<−3K/(2r) for every positive gain. Perfect balance cannot save it. This statement concerns a separately adapting common strength.

**ALGEBRAIC IDENTITY using the checked complement reward.** Instead oppose only non-neighbors, S=A+I−11ᵀ, with A the original adjacency, n=120 and D=12. The alignment part of capital is exactly

    K Σ_{original edges} ⟨qᵢ,qⱼ⟩ − (K/2) ‖Σᵢ qᵢ‖² + nK/2.

This has R-V1's spin penalty form with β(t)=nK(t)/D. The prior β was fixed at 6. The final term matters for strength derivatives. Upkeep and spin mobility use degree 107 here. The original degree and prior trajectories are not reproduced.

**ALGEBRAIC IDENTITY using the [mirror proof](../cell_mirror_proof/README.md).** Let P exchange each site with its graph-distance antipode. The sparse rule S=A−AP adds the opposite transport to each neighbor's partner. For y=(Q−PQ)/2 and L_B(X)=tr(XᵀBX), we have L_S(Q)=2L_A(y). Collective motion consumes spin power while contributing nothing to this score. This is a different way to discourage collapse. It has a remainder beyond a pure mean penalty.

**ALGEBRAIC IDENTITY.** From the [reference spectrum](../cell_reference/README.md), the largest centered eigenvalue of A is λ=3+3√5 with smooth frame Q*. The [integer check](certificate.py) verifies PQ*=−Q*. Complement has top eigenvalue 1+λ on that frame and −107 on constants. Mirror acts as twice A on the odd subspace, zero on the even subspace. Its top eigenvalue is 2λ. Thus each signed score reaches its spectral ceiling at Q*. Every maximizer with a common positive gain has columns in the smooth space. The [unit-row argument](../cell_selection/WIDTH.md) fixes the whole Gram up to a common orthogonal choice of coordinates. These are global optimum statements. The scalar positive equilibria at both smooth alignments follow from [Foundation's criterion](../cell_survival_proof/README.md).

### Locked outcomes

**PRELIMINARY / EXPLORATORY.** A hit requires worst absolute Gram error ≤.01 and relative error ≤.01 on the separately applied ten-step clock. Trials share the same 16 fresh starts per condition. The graph, scramble and permutation are single fixtures. No statistical population inference. Endpoints are t=64 for sparse and t=256 for dense. A dash means the condition was outside the protocol.

| Rule | Shared hits | Independent hits | Frozen control hits | Mean shared final gain |
|---|---:|---:|---:|---:|
| Ordinary neighbors | 0/16 | 0/16 | 0/16 | 5.148 |
| Expanded, all attractive | 0/16 | 0/16 | 0/16 | 11.085 |
| Signs removable by site flips | 0/16 | 0/16 | 0/16 | 11.083 |
| Scrambled paired signs | 0/16 | 0/16 | 0/16 | 4.661 |
| Mirror links | 16/16 | 0/16 | 16/16 | 8.794 |
| Oppose all | 0/16 | — | 0/16 | 0.039 |
| Relabeled complement, original target | 0/16 | — | 0/16 | 4.274 |
| Oppose non-neighbors | 16/16 | — | 0/16 | 4.269 |

**PRELIMINARY / EXPLORATORY.** Both shared decisions pass. The local mirror decision fails. Worst shared Gram error was 8.18×10⁻¹⁶ for mirror and 1.17×10⁻⁴ for complement. Shared permuted complement matched its own Gram on 16/16. Frozen complement reached 99.70% average smooth power but missed the Gram tolerance on every start. The removable signs produced near-perfect centering while leaving effective rank 1. Scrambled signs preserved the exact pattern of positive and negative degrees and still failed. The separate recurrence checks the saved spins and never feeds back into them.

### Why the mirror works

**PROVEN (Lean 4) under premises, developed after locking the experiment.** On a loop whose product of signs is −1, relabel spin signs to move the reversal to the closing edge. For a pentagon, the [scalar inequality and equality condition](../cell_cycle_proof/README.md) imply after summing coordinates that the best mean signed alignment is φ/2=cos(π/5), φ=(1+√5)/2. Equality forces every signed neighbor angle to be 36°. This is a local origin of the golden ratio given a five-step reversal.

**ALGEBRAIC IDENTITY · Graph step outside Lean.** For a directed first edge ij, the number of length-l negative closed walks starting with ij is (|Sᵢⱼ|(|S|^(l−1))ⱼᵢ−Sᵢⱼ(S^(l−1))ⱼᵢ)/2. The [integer certificate](certificate.py) finds none shorter than 5 in the mirror graph, then exactly 8 through each directed edge at length 5. A shortest negative walk cannot repeat an interior vertex since splitting there gives a shorter negative walk. Thus these are pentagons. Summing the equal-weight bound over all of them counts each undirected link 8 times. The smooth frame attains the bound on every link. The flat control has no negative loops. The scramble introduces negative triangles. Frustration by itself does not specify the target.

### Why independent links can prefer a line

**PRELIMINARY / EXPLORATORY · Post-run [diagnostics](../../../results/geometry_of_number/cell_transport/diagnostics.json).** Every local mirror endpoint was collinear to numerical precision. All absolute pairwise cosines differed from 1 by less than 7×10⁻¹³. Signed agreements were positive on 76.53–79.58% of the links. Pooled median gain was 11.054 on those links and 7.22×10⁻¹³ on the others. Final capital beat the shared endpoint by at least 1,043 on each paired start, using the same graph, charge and normalization. No claim that the trajectory found the best possible line.

**ALGEBRAIC IDENTITY · Post-run counterexample.** Project the reference on (1,4,16,64) and keep only its sign. This uses the answer for an existence proof after the experiment. The [integer check](certificate.py) finds 1,152 satisfied and 288 opposed links. This is exactly 4/5, the maximum possible for a line because every negative pentagon must miss at least one link and coverage is uniform.

**PROVEN (Lean 4) under premises.** At r=24 the [maintenance proof](../cell_tradeoff_proof/README.md) gives U′>1/6. For every K>0, let the satisfied links keep K and the others keep K/16. Then

    4(K−U(K)) + (−K/16−U(K/16)) > 5(K φ/2−U(K)) + K/32.

**ALGEBRAIC IDENTITY · Extension by hand.** Even if the exact smooth shape uses different positive strengths, choose K from its highest-paying link. All other smooth links earn at most that much because they have identical signed alignment. The comparison above, multiplied by 288, beats their combined score. The exact smooth geometry is therefore strictly suboptimal when strengths vary freely under this charge. This does not establish what every trajectory reaches. A fixed total strength or a different cost would require another comparison.

### A testable middle case

**HYPOTHESIS · Untested.** Give each negative pentagon its own moving positive strength w and let Kₑ be the average of the eight strengths incident on e. Keep a single charge U(Kₑ) per physical edge. For any positive w the smooth frame still maximizes the alignment because the total is a positive weighted sum of saturated loop scores. An ascent rule to test is ẇ_C=R(w_C) mean_{e∈C}[cₑ−U′(Kₑ)]. The chain rule gives a nonnegative contribution (5/8) Σ_C ẇ_C²/R(w_C). This proposed constraint needs its own test against shared, independent, frozen and randomly grouped controls. Reject a recovery claim if the same full Gram and clock criteria fail. A special benefit from meaningful loops requires separation from random groups. The origin of the signs and sharing constraint remains open.

### Audit trail

**PRELIMINARY / EXPLORATORY.** Two clean archives of 0575b080754c096e5debc1a58e5991434d6a9f10 passed normal and optimized replay with byte-identical artifacts. [Raw archive](../../../results/geometry_of_number/cell_transport/run/receipts.sha256) at 0394d87a014bbcddf590957d31203397733f1840. [Proof receipts](PROOFS.sha256) and the graph certificate at 7c20e52d88d31cda45f1959aa332d4a869a54a12. The 45 conditional Lean declarations were checked against prebuilt Foundation e8c700f5854039655f18c672d0daee133d08f711. The finite graph calculations, generalizations by hand and all numerical observations are separate. No Foundation trunk update or change to the parent submodule pin.
