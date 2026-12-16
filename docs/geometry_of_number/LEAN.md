# What we can prove before we build

## Story Emerging from the Data

A proof can save an experiment. If a proposed clock must erase every number, a larger clock will make the same mistake. If a path effect is impossible under shared exact transformations, we know where to look for an additional degree of freedom. If every product gives the same signal in two different arrangements, we need an independent way to observe the distinction.

Our proofs have established those limits. They also give us a constructive result. A nontrivial action that closes after a prime number of steps must visit distinct positions before its return. What makes the action nontrivial remains a physical question. The next mathematical step is to connect the motion of every hand and bond to the quantity the system is supposed to increase.

## Technical Details & Receipts

**PROVEN (Lean 4) · Local inventory.** The [notebook](README.md) gives the intuition. The [research plan](PROGRAM.md) identifies what must be measured. Each receipt below lists source hashes, individual declarations and axiom dependencies. Counts describe the arithmetic notebook at this edition. They exclude imported Foundation declarations and the superseded prefix receipt in the cutoff study.

| Checked statements · PROVEN (Lean 4) | Local source guide | Receipt |
|---|---|---|
| 22 · prime exchanges, finite dimension, log rigidity, language controls | [Initial results](../../experiments/geometry_of_number/lean/README.md) | [Kernel record](../../experiments/geometry_of_number/lean/receipt.json) |
| 6 · paired reversal, changes of decision, finite nonuniqueness | [Order clues](../../experiments/geometry_of_number/order_clues/lean/README.md) | [Kernel record](../../experiments/geometry_of_number/order_clues/lean/receipt.json) |
| 4 · single exchange and double-counted squares | [Sampling lemma](../../experiments/geometry_of_number/order_clues/sampling/README.md) | [Kernel record](../../experiments/geometry_of_number/order_clues/sampling/receipt.json) |
| 1 · failure for arbitrary permutations | [Counterexample](../../experiments/geometry_of_number/order_clues/sampling/general/README.md) | [Kernel record](../../experiments/geometry_of_number/order_clues/sampling/general/receipt.json) |
| 15 · prime cycles, Clifford bond, triad, rephasing and spread | [Arithmetic clocks](../../experiments/geometry_of_number/clifford_cycle/README.md) | [Kernel record](../../experiments/geometry_of_number/clifford_cycle/receipt.json) |
| 7 · operational size, collision of group laws, exact path squares | [Operations](../../experiments/geometry_of_number/operations/README.md) | [Kernel record](../../experiments/geometry_of_number/operations/receipt.json) |
| 4 · candidate choice and exact margin | [Choosing a product](../../experiments/geometry_of_number/choice/README.md) | [Kernel record](../../experiments/geometry_of_number/choice/receipt.json) |
| 14 · supplied phase, closed steps, local impulses and directed readout | [Response](../../experiments/geometry_of_number/response/README.md) | [Kernel record](../../experiments/geometry_of_number/response/receipt.json) |

**PROVEN (Lean 4)** · [PhaseResponse.lean](../../experiments/geometry_of_number/response/PhaseResponse.lean) recovers the supplied prime count while every product check is invariant. [Impulse.lean](../../experiments/geometry_of_number/response/Impulse.lean) characterizes the real additive relations that survive under two explicit endpoint conditions. It also gives exact responses for a product and a chain of powers. [Readout.lean](../../experiments/geometry_of_number/response/Readout.lean) gives the normalized component derivative and a directed triangle with identical outputs at baseline and opposite slopes. The [response chapter](RESPONSE.md) distinguishes these proofs from convergence, identification of prime axes and memory.

**PROVEN (Lean 4)** · In [Choice.lean](../../experiments/geometry_of_number/choice/Choice.lean), `equal_fit_different_margin` gives identical true scores in the two arrangements but a gap of 0 versus 3/2 to each wrong answer. This is exact counterfactual scoring in a shared frame. It leaves the selection and recovery of the code open.

**PROVEN (Lean 4)** · The [operation proofs](../../experiments/geometry_of_number/operations/Operations.lean) separate the unit-step experiment from multiplication alone. `step_count_iff` even identifies the step count from equality at one input. `shared_group_code_trivial` applies to any group, including noncommutative groups, when both laws use the same code and same operation on all positive integers. `shared_multiplier_square` requires only four exact actions for each start. `shared_multipliers_commute` requires shared linear maps and a spanning set of complete starts. A partial table may or may not supply them.

### How the existing mathematics fits

**PROVEN (Lean 4) · Upstream references.** The paths below start in the sibling Foundation repository at `43dc27a4ed687ed907223b62d27a88b3590e06dd` under `Foundation/Rung0_Substrate/` unless noted. Some are ingredients for proposed proofs. Only the imports used by the arithmetic modules are covered by their local replay.

| Source and declaration | What it supplies | Premise to carry forward |
|---|---|---|
| `CliffordMotherPrimitive.lean` · `I_cl02_sq`, `evenCl02EquivComplex`, `spin2_abelian`, `spin3_nonabelian_witness` | A complex plane inside a real Clifford algebra and examples of commuting and noncommuting rotations | A quadratic form and algebra have been specified. A representation theorem alone does not show those premises are necessary. |
| `CharacterLattice.lean` · `no_variable_angle_product`, `angle_sum_welldefined` | Adding angles descends to the circle. Multiplying arbitrary real lifts of angles is ambiguous. | A phase code for integer multiplication adds angles. Separate the two operations. |
| `SpineTriad.lean` · `triEnergy_grad_eq_force` | The three-slot Cartesian derivative | Project to phase variables and track every role, including repeated factors. |
| `JointCoherenceAscent.lean` · `clrDrift_eq_mobility_form`, `clrCost_hasDerivAt` and `AmplitudeJointCoherenceAscent.lean` · `autonomous_joint_dissipation` | Coupling mobility, maintenance derivative and a joint gradient template | Show that the new state and coupling forces come from the same energy. Respect positivity and any external work. |
| `Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean` (from `Foundation/`) · `alignedCliffordCLR_U1_eq_clrDrift` | The alignment-dependent single-bond law in the arithmetic proof | A fixed-alignment equilibrium analysis cannot certify that a moving many-body system converges. |
| `CliffordMotherPrimitive.lean` · `cliffordPlaquette_loop_spin_gauge_inv` and `PlaquetteCurvature.lean` · `plaquette_so3` | Invariant scalar loop evidence and an example of a bilinear Lie bracket | Bound the finite-loop error separately. A bracket identity alone supplies no exact multiplication algorithm at finite angles. |
| `GaugeCoherenceCapitalAndMetriplecticDynamics.lean` · `frustrated_su2_holonomy_ceiling_and_pure_imaginary_witness` | Constraint on saturating all bonds around a quaternion triangle | A point with a free internal frame differs from exact transport of a full frame. Specify what returns. |

### Which capital?

**PROVEN (Lean 4)** · The mother repository's `INTELLIGENCE_CONJECTURE.md` and `docs/CoherenceAscent.lean` distinguish free capital F = A − M from spectral capital Cₚ = A D in their matched pairwise setting. A is weighted agreement, M is maintenance and D is the participation ratio raised to p. Thus Cₚ = (F + M)D there. A positive slope for F alone leaves both M and D free to change. The historical alignment-times-composite-richness measure is retired as capital of record.

**ALGEBRAIC IDENTITY** · The arithmetic triple score uses three states. Its common-frame Gram matrix uses pairwise dot products. The identity for the reference pairwise observables requires the same A on both sides. A substitution of arithmetic agreement for pairwise alignment requires a new statement. Character shifts preserve the triple score while moving untransported vectors. An effective dimension computed in a chosen common frame has no automatic invariance under such local rephasings.

### Proof queue

**HYPOTHESIS · Open formal work.** The following are target statements or proof strategies. None is counted in the receipts above. A counterexample narrowing a target is an acceptable closure.

1. **Every role contributes.** For the signed incidence matrix B in R-G1 prove that the phase gradient of Σ K cos(Bθ) is −Bᵀ(K sin(Bθ)). Include a square, an identity role and a changing operation slot. Check the expression against the triad derivative. This is the first obligation before a solver can claim the intended forces.
2. **An energy for moving triples.** Use the previous derivative and the positive-strength maintenance law to obtain the continuous joint balance in the [plan](PROGRAM.md). Separate external drive as an explicit work term. Prove a finite-step error bound or implement a step acceptance test. A continuous balance alone places no guarantee on a fixed-step trace.
3. **What the motion can distinguish.** Show that a phase shift α with Bα in integer multiples of 2π leaves the full proposed vector field equivariant. Then, under an explicit uniqueness premise, relate trajectories starting at shifted initial states. Treat noise by a specified coupling of realizations. The [existing pointwise result](../../experiments/geometry_of_number/clifford_cycle/Triangle.lean) is an input to this proof.
4. **Count equivalent outcomes.** For a uniform invariant initialization and an equivariant solution map, prove equality of the probabilities of individual exact character outcomes under an invariant conditioning event of positive probability. Address numerical neighborhoods, overlapping tolerances, unresolved outcomes and shorter periods separately. Without this step a preference can be mistaken for multiplicity.
5. **Many labels on one plane.** For a unit complex u of odd prime order p and zⱼ = uʲ, prove that the real Gram matrix has participation ratio 2. A route is to sum Re(w)² = (1 + Re(w²))/2 over all pairs and use `closed_phase_sum_zero` at u². Handle the antipodal pair separately, which has two labels and rank one. This isolates identity count from effective dimension.
6. **Guard the zero symbol.** A total multiplicative map from the naturals into a group must send every element to the identity. Cancel f(0) in f(0) f(n) = f(0). Formalize the obstruction and keep zero outside the positive-integer phase model or represent it by an absorbing operation. The previously checked mixed-law theorem has different hypotheses.
7. **A loop that earns its interpretation.** Prove telescoping for vertex-derived transports Tⱼᵢ = Uⱼ Uᵢ⁻¹. For approximately commuting multiplier squares derive an error bound in terms of the four edge errors and operator norms. Then ask which extra transported directions can turn while a point remains fixed. Keep algebraic order effects separate from temporal memory.
8. **What would force a Clifford algebra?** Begin with explicit operational assumptions about reversibility, distinguishability and composition. First try to construct countermodels using permutations or ordinary commuting rotations. Identify any independently justified norm and linearity assumptions. Prove or refute the need for a quadratic form and the polarized relation vw + wv = 2⟨v,w⟩ for that form. Invoking the Clifford universal property only after assuming the defining relations gives a representation, leaving the origin of those relations open.
9. **When does the response reach its predicted limit?** Derive the variational equation for the joint phase and bond flow at exact agreement in R-H1. Prove the norm bound in the [response chapter](RESPONSE.md) on the orthogonal complement of the kernel. Derive the two premises of `impulse_rows_iff` for converged limits and handle the zero matrix separately. For uniform strengths prove the time change, then test its failure under unequal histories. Keep a finite-window approximation separate from the infinite-time statement.
10. **What can memory change?** Extend the checked R-H3 component derivative to the complete directed readout and its threshold branches. Prove its uniform rescaling invariance on a fixed positive-mass branch and identical full-state replay under a shared input. The checked constructed witness establishes possibility. Evidence of stored language history requires an intervention.

### Replay the arithmetic spine

**PROVEN (Lean 4)** · From the Platonic Manifolds root, with the cited prebuilt Foundation checkout in the sibling directory, run

```sh
set -e
root=experiments/geometry_of_number
for group in lean order_clues/lean order_clues/sampling order_clues/sampling/general clifford_cycle operations choice response; do
    python3 -B "$root/$group/check.py"
done
```

The checkers verify local source digests and theorem dependencies under the pinned toolchain and mathlib. They allow only propext, Classical.choice and Quot.sound. They use existing compiled dependencies. Software behavior and experimental outcomes have separate [early](../../experiments/geometry_of_number/REPLAY.md) and [order](../../experiments/geometry_of_number/order_clues/REPLAY.md) replays.
