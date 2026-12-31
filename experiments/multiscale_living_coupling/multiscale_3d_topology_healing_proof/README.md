# Experiment MS-4B Formal Companion (`Multiscale3DTopologyHealingHandoff.lean`)

Machine-checked Lean 4 formal spine (`PROVEN (Lean 4)`, `8` theorems, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only) anchoring **Experiment MS-4B** (`multiscale_3d_topology_healing`).

## Scope & Hard Boundary
These theorems prove exact algebraic, discrete-topological, ODE, and variational laws under their stated continuous/lattice premises. They do **not** replace or certify finite-timestep adaptive numerical simulations, which are tested independently under `DEV` and immutable `SEALED_CONFIRM`.

## Independent Verification
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_topology_healing_proof/check.py --foundation <path-to-foundation>
```
