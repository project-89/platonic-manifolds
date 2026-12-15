# M3D-01 · Can R3D resolve the reconstructed atomic densities?

**HYPOTHESIS · 15 December 2026 · preregistration**

Changing only the neutral atomic densities may move a molecule's Debye
spectrum. Can we distinguish the change from living to frozen atomic
settling from the variation on repeating or refining either solve?

## Scope and lock

This is an instrument check on exposed development data. **PRELIMINARY /
EXPLORATORY** is the ceiling. Only the input inventory, existing archives,
published residuals in the export and legacy code have been inspected.
One CPU process, ten molecular spectra per arm, no optimization or
selection on outcomes. No embedding, new atomic solve, prediction,
language measurement, new labels, target fitting or accelerator use.
No confirmatory experiment. Stop after the check.

Pin [the inputs](inputs.sha256) and this plan before running. Record the
committed code revision and require clean tracked source and input paths.
Concurrent unrelated changes on local main are outside this lock. Preserve
every receipt and failed attempt. Replay the raw rows and summaries from
the locked files using the same numerical stack. Store elapsed time and
peak RSS separately from deterministic measurements.

- Foundation `76e72d8a6d0d240e688a1642cf198a71c2f2f4cf`,
  `experiments/lattice_physics/results/exp_lp096_r3d_10elem_form_factors.json`
  and its sidecar, plus `experiments/lattice_physics/data/waasmaier_kirfel_1995_v2.json`.
  The embedded solver commit is `b4184221a75180444588eb0c5d76ff007c489527`.
- Wayfaring, relative to `06_intelligence/coherence_lattice/experiments/`,
  `r3d_v1_molecular_resonance/cache/r3d_v1_1_best_conformers.json`.
  The ignored archive's digest and cohort hash are recorded in
  `r3d_v2_pharmacophore_field/cache/r3d_v2_provenance.json` at
  `9b60a5e2e511495c20aff0ecb7903bef63885df4`. Keep byte copies of these
  five files in [inputs](../../results/molecular_3d_reconstructed/inputs/).
  The ChEMBL cohort and derived structures retain the [ChEMBL Database
  attribution and CC BY-SA 3.0 terms](../../.licenses/chembl_database_LICENSE.txt).
- Use local [v1.1](../r3d_v1_molecular_resonance/compute_r3d_v1_1_cohort.py),
  [v1 Debye](../r3d_v1_molecular_resonance/r3d_v1_physics.py) and
  [M2D-01](../molecular_2d_scaling/R3D_HANDOFF.md). Do not open language
  arrays. Ignore names and classes in the archive and all predictions in
  the split receipts. Only structural fields enter the descriptor.

## Atomic checks before any molecular spectra

Require the exact SHA-256 and sidecar, schema, neutral H C N O F P S Cl Br I,
both converged arms, finite arrays, a₀ = 0.529177210903 Å and the unmodified
24-point geomspace(0.3, 6.0) in Å⁻¹, k = 4π sin(θ)/λ. No interpolation,
fallback elements, inferred ions, renormalization of the supplied rows or
reuse of the chirality grid. Preserve atom order and repeated indices.

Independently reconstruct each f(0) and f(k) as the weighted sum of
sin(kr)/(kr), with value 1 at zero, using both radial electrons per bohr
and 4πr² times electrons per Å³. Verify radius, weight and density conversion.
Require absolute error < 1e−12 against the export, |f(0)−Z| < 1e−9,
minimum radial density ≥ −1e−13 and fine/ultrafine error < 1e−8.
Use LP095 X2C degree 8, radius 60 bohr, 10 outer iterations, l_max 3,
seed 0. Recompute max absolute changes divided by Z from the archived
refinement and repeat rows. Require < 1e−4 for degree 6→8 and < 1e−5 each
for radius 42→60 and seed 0→1. Record electronic and CLR residuals.
The solver ran upstream. This checks the export and its traces.

Compare the nine heavy WK95 rows to the actual v1 implementation. Verify
WK95 isolated H (Hiso), analytic free H 16/(4+(ka₀)²)² and ITC 2006 SDS
bonded H separately against the export with absolute tolerance 1e−12.
Retain fitted f(0) including WK95 residuals. Report all discrepancies
between physical models without gating on similarity to a table.

## Coverage and selection

Audit all 1,011 main rows, excluding supplements. Join by row ID and
ChEMBL ID, rederive IK14 from the parent SMILES and verify the exact
pH 7.4 SMILES by replay of v1.1 protonation. The coordinate file has
no parent key. Use the returned molecule with explicit H in its original
atom order. Require matching Z, heavy count and formal charge, finite
coordinates and charges, bonded distances in [0.70, 2.60] Å and
symmetrized MMFF94s charge error < 1e−6 e per atom. Record missing or
mismatched rows and per-element denominators with no replacements.
Verify the M2D-01 raw cohort and all 15 fold/draw hashes, seeds, ordered
train[:768], test and pair membership. Require disjoint IDs, IK14,
group and multi-ring scaffolds across each split. No relabeling.

For Z in descending order from the ten-element set, take the first
as-yet unused row containing that element in fold 0, draw 0, train[:768],
based only on the parent graph with H restored. Keep these ten distinct
choices even if a conformer fails. Require full coverage and valid seals
for a bridge pass. Stop before spectra if either fails.

## Controlled comparison

Use one archived lowest-energy retained conformer of the first isomer at
pH 7.4 per selected row. Never compare its values to ensemble averages.
Recompute v1 D1 on identical Å coordinates, explicit H, charges, bond
hops and k. D1(k) = log[Σᵢⱼ fᵢ(k)fⱼ(k) sinc(krᵢⱼ)/(Σᵢ fᵢ(0))²].
Reject nonfinite or clipped outputs. Require agreement with unmodified
v1 raw and log power to < 1e−11 for both legacy H settings. Reuse the
identical charge block D2 across arms. Other blocks are outside scope.

**Primary endpoint.** For each molecule take the RMS over 24 log powers
of living minus frozen. Subtract the largest within-arm RMS shift for
either arm under one change at a time (seed 1, degree 6 or radius 42).
Report all rows and the median paired margin. A positive median with at
least 6/10 positive margins supports resolution on this panel only.
Otherwise record an honest null for resolution. The envelope is an
observed sensitivity diagnostic, neither a bound nor a confidence interval.
No p-values, best-arm choice or inference of prediction quality.

**Secondary diagnostics.** Report medians of paired RMS changes against
legacy WK95 with analytic free H, WK95 Hiso, bonded H, living with
analytic H substituted, and a fixed permutation of living shapes. Rotate
donor Z forward by one in ascending atomic number including H, wrapping
I to H. Scale each donor f(k) by recipient Z / donor f(0) with recipient
f(0) = Z. Separately substitute the legacy bond-length shortest-path
matrix for Euclidean distances in living and legacy spectra. Report the
geometry change independently. Distances on graphs need not yield
positive power. Preserve any clipping as a failed diagnostic.

## What this can test about Coherence Ascent

The upstream living atomic coupling can reorganize during settlement
under CLR. Frozen coupling is a static baseline control. These exported
spherically averaged densities are snapshots. Summing neutral-atom
contributions at fixed nuclei omits bonding redistribution and ionic
densities even for charged molecules. This readout evolves no coupling,
measures no work or dissipation and estimates neither a time derivative
nor Coherence Capital Cₚ = Iφ PRᵖ. An ascent law for coupled oscillators
does not guarantee that a 24-bin descriptor retains an adaptive benefit.

**HYPOTHESIS · held pending signoff.** A later transfer comparison must
separately lock the solver and readout. Preserve all 15 M2D-01 assignments,
768 structures, 128 fixed labels versus all 768 separately, raw, fixed and
live 2D, matched graph distances, legacy, living, frozen and shape-permuted
3D, identical query processing and missing-row accounting. Hold out fresh
scaffold families for confirmation. Require improvement over both legacy
and permutation, plus frozen for any adaptation claim. Language-state
retrieval also needs held-out correspondences, shuffled, spelling and
size controls. No such benchmark is authorized by this protocol.
