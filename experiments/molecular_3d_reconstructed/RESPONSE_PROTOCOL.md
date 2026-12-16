## Story Emerging from the Data

We want to know whether the way a molecule resists a stretch helps us
predict how it responds to a sideways push. We'll show the map only
straight structures and measurements along their length. Then we'll
nudge the middle atom sideways and ask whether the neighbors predicted
the restoring force on a molecule left out entirely. We'll also check
how well we could have done just by looking at the forces already
present in the straight structure.

## Technical Details & Receipts

**M3D-11 · HYPOTHESIS · 16 December 2026.** Local preregistration.
Ceiling **PRELIMINARY / EXPLORATORY**. [Design](RESPONSE_DESIGN.md),
[prior result](GRID_RESULTS.md), [source pins](response_inputs.sha256).
A fresh small-molecule test of response transfer. The previous substitution
archive has no independent force vectors. Use new, explicitly constructed
linear triatomics so every input displacement is orthogonal to the
withheld displacement. This changes systems and endpoint. No inference
on reaction trajectories, causal feedback of molecular K, spontaneous
assembly, language transfer or a universal law.

### Cases and exclusions

Use fixed Cartesian coordinates (−a,0,0), (0,0,0), (b,0,0) in bohr.
The following are design coordinates, with no claim of equilibrium.
Scale both distances by each of 0.92, 0.96, 1, 1.04 and 1.08. All
are closed-shell singlet calculations. The second atom is the center.

| Identity | Ordered Z | Charge | a | b | Holdout group |
|---|---|---:|---:|---:|---|
| CO2 | 8 6 8 | 0 | 2.20 | 2.20 | CO2 |
| N2O | 7 7 8 | 0 | 2.13 | 2.24 | N2O |
| HCN | 1 6 7 | 0 | 2.01 | 2.19 | HCN |
| HNC | 1 7 6 | 0 | 1.88 | 2.21 | HCN |
| FHF− | 9 1 9 | −1 | 2.15 | 2.15 | FHF |

Four folds, each holding out an entire group including its stretches,
signs and all shared isomers. Check disjoint composition and
orientation-independent geometry hashes. All groups share linear
topology. The question is transfer across compositions, with only
4 distinct groups. No selection or inferential statistics. One separate
asymmetric linear H–O–H instrument check (1.80, 2.10 bohr) precedes
these 25 centers. Never use it as an example.

### Instrument lock

Use the LP096 restricted Hartree–Fock solver, 6-31G, SCF tolerance
1e−10 and one CPU worker with one BLAS thread. Resolve the electronic
state at every geometry. Start every signed probe from the same
unperturbed density for that center. Save positions, total energies,
nuclear and electronic energies, forces F=−grad, convergence and spin.
Separate the explicit nuclear term Σ ZᵢZⱼ(Rᵢ−Rⱼ)/rᵢⱼ³ from the
remaining electronic force including basis motion. The displacement
is externally imposed. The solver supplies measurements, with no
claim that the atlas causes those forces.

For every unordered pair define u along the separation, moving the
two ends oppositely in inverse proportion to their masses so a positive
step increases distance by exactly that step. Keep the center of mass
fixed. For a displacement q u, compute

    k(h) = −u·[F(+h)−F(−h)]/(2h)
    g(h) = −[E(+h)−E(−h)]/(2h)
    e(h) = [E(+h)+E(−h)−2E(0)]/h².

Use h=0.002 and 0.001 bohr, with k(0.001) the input in Hartree/bohr².
No clipping of negative values. Measure the withheld sideways response
using a unit y displacement of the center relative to both ends,
subtracting its center-of-mass translation from all atoms. This is
a straight Cartesian displacement at fixed end separation. It includes
the effect of existing tension on bond lengths. It is not an angular
force constant at fixed bond lengths. Use ±0.004 and ±0.002 bohr.
The primary target is k(0.002), positive for a restoring response.
No off-axis position, step, direction, label or solver state may enter
the map. Freeze every vote before calculating the test responses.
For every target independently recompute energy-only curvature
at ±0.003 bohr with cold starts including the center. This tests
the derivative numerically within the same Hamiltonian.

Require converged singlet SCF with finite values. Require net force
and torque norms below 1e−6 atomic units. On the instrument check
repeat the forces with a common rigid rotation, translation and
terminal reversal, undo them and demand maximum absolute energy,
force and pair measurement errors below 1e−6 in their atomic units.
Each probe on the instrument and primary rows must satisfy
|g(h)−u·F(0)| < 5e−5 Hartree/bohr and |k(h)−e(h)|,
|k(h)−k(h/2)|, and the target discrepancy from cold energy curvature
< 1e−4 Hartree/bohr². Check both steps where applicable. Check
the independent cold center energy to 1e−7 Hartree. Require no
axial/transverse dot product or mass-center error above 1e−12.
Stop and preserve failures on violation. No tuning on measured rows.

6-31G lacks polarization and diffuse functions. As an explicit sensitivity
diagnostic after scoring, repeat only the center and ±0.002 transverse
forces at nominal scale for all 5 molecules with 6-31+G(d,p). Report
changes of sign and size. No replacement of labels or selection of
a basis by score. No claims of chemical accuracy or experimental truth.

### Atlas and controls

For each quantity take min, median, max across all 3 pairs. The base
contains distance, sum of nuclear charges, LP096 electronic alignment
c_AB, bond index BW and current generalized force u·F(0). Append 3
zeros, or the 3 values for current valence overlap s1 (static), or
the 3 measured axial stiffnesses (response). All arms see the same
geometries. Equal feature count for static and response does not
equalize the cost of the additional electronic solves. Summarization
loses which value belongs to which bond. No names, frame number,
absolute orientation, time window or path history as input.

Use reference-only scales and the previous mean-square distance
affinity 1/(1+d²), duplicating the same vector across exchangeable
slots. Use 16D unit rows Z and normalized affinity A. Maximize
dimensionless spectral capital ⟨A,ZZᵀ⟩ N²/‖ZᵀZ‖²_F by the M3D-07
solver with p=1, tolerance 1e−6, 6,400 accepted steps maximum,
seeds 20261219 through 20261222 in group order. Report all stops.
With references fixed, use q=½ and 8 live query updates over one
dimensionless unit, K′ = cosine I₁(K)/I₀(K) − 2K/25. Check nonzero
motion. The reward for spreading out enters via participation ratio.
This numerical objective is distinct from molecular energy and free
oscillator capital. Existing [vote](lean/Readout.lean) and
[loss](lean/Settling.lean) bounds apply only under their premises.
A local polynomial example will check why axial data can leave
sideways curvature undetermined. Predictive value remains open.

For every arm use continuous votes of effective size 10 for live
insertion, fixed insertion, direct similarity and shuffled initial
query links followed by live insertion. Use one common derangement
per fold from seeds 20261229 through 20261232. Preserve incident
values and verify inverse restoration. Record vote caps. Include
zero, the reference mean, and a simple independent-bond estimate
Σ terminal inward force / adjacent distance. This last estimate
assumes all terminal force comes from the adjacent central link.
Report signed agreement 2 mean(py), size mean(p²), squared loss,
and variation of votes. The energy cross-check is a sensitivity
analysis. Also compare the actual targets against the range of
available reference labels to diagnose limits of convex voting.

### Decisions and custody

**HYPOTHESIS.** The response map improves prediction of the unseen
signed force change per displacement. Score RMSE in Hartree/bohr²
within each group. Overall RMSE is the square root of equally
weighted group MSE. For a **PASS** require response/live to beat
base/live, static/live, response/shuffled, response/direct,
response/fixed, zero, reference mean and the force-based estimate
in *every* group by more than 0.0002 Hartree/bohr², with no capped
votes. Otherwise **HONEST NULL**. Report incremental information
separately by comparing response/live against static/live and
response/direct against static/direct on every group. Report results
even when the map has not converged. Diagnostics cannot rescue the gate.

Save the pre-run lock, instrument, all signed solves, features,
frozen votes, targets and checks, summaries and resources. Recompute
from raw measurements and votes, verify hashes and reproduce scientific
receipts byte for byte with reversed fit order. Keep compiler scratch
under the study results directory, and keep the exact upstream source
and basis pinned as read-only dependencies. No accelerator, network,
shared edits, major benchmark or additional chemical search.
