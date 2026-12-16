## Story Emerging from the Data

We want to know whether molecules belong near each other because they
respond similarly when disturbed. The archive can tell us how much the
overall force changed along a known route. It cannot tell us where each
atom would move if we nudged a different bond. A fair comparison needs
the same small disturbances on each structure and an independent check
on the resulting predictions.

## Technical Details & Receipts

**HYPOTHESIS · Prospective design only.** No run, new reference data,
resource reservation or authorization. This is a design for the physical
comparison motivated by [M3D-09](ORIGINS_PROTOCOL.md), pending a locked
source, split, resolution study and independent review.

### Inventory and boundary

**PRELIMINARY / EXPLORATORY · Source and schema audit.** The local
[LP096 archive](../../results/molecular_3d_reconstructed/inputs/exp_lp096_results.json)
has SHA-256 `7e1dedaec4c6fd8b357059ebd6c50dc7dc46fcf716c4f1ad2d3866a462c5adcd`.
The upstream Foundation source
`experiments/lattice_physics/exp_lp096_living_covalent_bonding_and_cgc.py`
at the Rung 2.5 checkout has SHA-256
`415a1b2edd8177bc55fdf979d42cb65455288d687e439284be8538b9b5fd9c17`.

- Lines 3886–3909 and 4055–4065 save positions, scalar energy, the
  Cartesian gradient norm and pair diagnostics. The force vectors used
  in constructing the paths are absent from the individual image rows.
  The [atlas conversion](transition_states.py) preserves that distinction.
- Lines 4097–4125 assemble the path and then integrate driven couplings
  in both directions. These couplings do not push back on the archived
  nuclear positions or electronic state. A path secant gives at most a
  directional energy change, with no reconstruction of transverse forces.
- Lines 2606–2679 and 5145–5185 contain a separate reciprocal diatomic
  calculation. It uses equilibrium K and an externally supplied Λ.
  It does not supply a finite-history reciprocal force vector for either
  substitution. Replaying the ordinary electronic calculation at fixed
  coordinates and electronic state gives a common force for both histories.

### Proposed comparison

**HYPOTHESIS.** Similar response to small, fixed disturbances can define
better predictive neighborhoods than similarity of the present state.
Test this separately from whether coupling history has a physical effect.

1. **Define the physical input.** At a supplied geometry R, freeze atom
   order, units, charge, spin and electronic branch. Generate probes from
   current coordinates only. For each unordered noncoincident pair,
   displace the atoms oppositely along their separation, preserving the
   center of mass. Let u be this displacement per unit change of distance.
   Evaluate both signs at h and h/2 in bohr, with the electronic state
   relaxed consistently. Use a locked convergence study to set h and
   acceptable absolute force error before any predictive scoring.
2. **Measure response.** Save total Cartesian forces in Hartree/bohr,
   nuclear and electronic terms where the solver actually separates them,
   energies, convergence flags and coordinate frames. Check the sign of
   u·F against the negative centered energy difference per distance.
   Estimate the local restoring coefficient from
   −u·[F(R+hu)−F(R−hu)]/(2h) in Hartree/bohr². Check net force and
   torque, transformations under rigid motion and permutations, and
   stability to halving the probe. Static stiffness, directional response
   and the force at the original geometry are different quantities.
3. **Define a matched geometry.** Use the same unordered pairs in both
   arms. Compare pair distance and current electronic values against
   those values plus measured restoring response. Match information
   budget with a static arm that gets equal additional current-state
   descriptors. Use permutation-invariant pair summaries with fixed
   quantiles and reference-only scales. Lock a common metric and feature
   counts before scoring. Report losses of detail from these summaries.
   Never select the pair from the known next reaction step.
4. **Test useful neighborhoods.** Hold out whole new reaction families
   and shared reactant scaffolds, including reverse paths. Predict the
   signed response to independent withheld perturbations with forces
   supplied by a separate validated calculation. Keep those probes,
   their negatives, amplitudes, labels and known downstream geometry out
   of the input construction. Compare direct voting, live insertion,
   frozen links, matched randomized links and zero response. Hold map
   width, reader, split, stopping rule and probe budget fixed. Report
   forecast size separately from signed agreement. A claim of added
   value requires lower held-out error than the static, shuffled and
   direct controls across families. Failure leaves the claim unsupported.
5. **Separate reciprocal feedback.** A distinct causal experiment would
   need a specified multi-atom energy E(R,X,K), an update law for K,
   an energy scale and an accounting of drive and maintenance. At
   identical R and matched electronic branch, vary the incoming prefix
   with live, frozen, permuted and restored K. Re-equilibrate X under
   each intervention. For a conditional force hold K fixed during the
   coordinate derivative. Check against the same conditioned finite
   difference. Include Λ=0 and equilibrium K controls and test the
   effect of changing the external scale. A response built into the
   chosen energy establishes model sensitivity. Independent evidence
   would still be needed for a physical history effect.

**Boundary.** No measured equivalence between map displacements and
nuclear forces, no spontaneous reaction generation and no claim about
alignment with language follows from this design.
