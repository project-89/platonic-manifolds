# From 2D graphs to reconstructed atomic form factors

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · In the [2D sweep](README.md), a wider
representation helped on the larger graphs. Raw similarity remained a
stronger average baseline. Changing width, labels and atomic physics at
once would make a 3D gain hard to interpret. The saved 2D rows let us
compare atomic inputs molecule for molecule.

## What the reconstructed table would have to supply

**PRELIMINARY / EXPLORATORY** · In the main 1,011-structure cohort, the
following counts include each molecule once per element, after restoring
hydrogens to the standardized graph. The supplemental structures have a
different composition and are outside this first comparison.

| Atomic number | Element | Molecules |
|---:|:---:|---:|
| 1 | H | 1,011 |
| 6 | C | 1,011 |
| 7 | N | 889 |
| 8 | O | 901 |
| 9 | F | 183 |
| 15 | P | 17 |
| 16 | S | 252 |
| 17 | Cl | 196 |
| 35 | Br | 21 |
| 53 | I | 8 |

Source data and procedure are in [cohort.json](../../results/molecular_2d_scaling/raw/cohort.json)
and [cohort.py](cohort.py). The element inventory is narrower than a whole
periodic-table test. In particular, this sample has very little iodine.

**HYPOTHESIS** · The proposed Rung 2.4 atomic solution can supply
element-resolved electron densities that improve 3D transfer. At Foundation
commit `7d614c0ff1ad4f04761594ca50e082a214ba2a14` on
`exp/rung24-periodic-table-stiefel-settling`, the Module 95 file
`Foundation/Rung2_Matter_3D/LivingStiefelManifoldPeriodicTableAndCouplingAtlas.lean`
contains formal work on the settling problem. The Rung 2.4 plan in
`docs/RUNG_2_TO_3_META_OSCILLATOR_BRIDGE_2026-12-13.md` describes EXP-LP-095.
We have not validated an elemental density export against these molecules.
A shell count or a valence label alone cannot replace a radial density.

## Paired 3D test · HYPOTHESIS

1. Pin the audited Foundation export and its units, charge convention,
   solver budget, convergence and replicate checks. Require coverage of
   the ten elements above. For a neutral spherically averaged number
   density ρᶻ(r) in electrons per cubic ångström, evaluate
   fᶻ(k) = 4π ∫ r²ρᶻ(r) sinc(kr) dr with sinc(x) = sin(x)/x, including
   sinc(0) = 1. Check fᶻ(0) against Z and grid refinement before any
   molecular scores. Keep the observed residuals. Do not silently fill
   missing elements with the old table or infer ions from neutral atoms.
2. The [v1.1 engine](../r3d_v1_molecular_resonance/r3d_v1_1_physics.py)
   calls [the v1 Debye block](../r3d_v1_molecular_resonance/r3d_v1_physics.py).
   The comparison point is `atomic_form_factors`, returning a per-atom
   matrix at `np.geomspace(0.3, 6.0, 24)` in inverse ångströms and a vector
   of zero-frequency values. Keep the archived Waasmaier–Kirfel table and
   analytic free-H control intact. Change the density channel only. Hold
   protonation, conformer choice, geometry, charges and readout constant.
3. Join by archived row ID, ChEMBL ID and connectivity key. Reuse the
   [15 fold/draw receipts](../../results/molecular_2d_scaling/raw/) with
   `train[:N]` for N ≤ 768 and identical `test`, `pairs` and `seed`.
   Keep the 128-label and available-label analyses separate. Preserve
   missing conformers in the accounting and report coverage per element.
4. Lock the primary comparison before computing scores. Compare raw 2D,
   the 2D live and fixed baselines, legacy 3D, reconstructed 3D and an
   element-permutation control on normalized density shapes at fixed
   electron counts. Test geometry changes separately with matched 2D
   distance controls. Require a gain over both the original 3D fields and
   the permutation control on fresh scaffold families. A gain only on
   these development rows is exploratory. This study has run no 3D arm.
