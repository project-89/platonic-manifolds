# Does a larger 2D molecular manifold transfer better?

**M2D-01 · PRELIMINARY / EXPLORATORY · 14 December 2026**

## Question and decision

**HYPOTHESIS** · More 2D structures improve transfer at fixed supervision.
Greater ambient dimension may help only when there are enough structures to
populate it. An equally plausible explanation for an apparent scaling gain
is having more labeled neighbors. Test these separately.

The primary endpoint is held-out 27-class macro recall for live query CLR at
**128 fixed labeled references**, pooled out of fold per draw, then averaged
equally over draws. Compare N=768 minus 128 averaged over D, and D=256 minus
16 averaged over the four main sizes. Check the endpoint difference of
differences and print all cells. Also measure available labels, the gain
from adding labels alone at N=768, and the separate extension (1,280 minus
768). A flat or negative contrast counts against that direction here. If the
paired sensitivity band includes zero, treat direction as unresolved. A gain
over fixed labels alone does not establish an advantage over the raw kernel.
Withhold an adaptation advantage unless live exceeds each fixed control,
including the gain match. No best-cell selection, p-values, confirmatory
claim or threshold optimization. No claim of chemical activity, causal
steering, novel drug discovery or mechanism from an assignment score.

## Frozen inputs and folds

- Run the version of this directory in the recorded clean Git tree.
  [Input hashes](inputs.sha256) bind the archived R3D v1.1 rows, provenance,
  frozen language measurements and all four ChEMBL pages. Reuse of these
  exposed rows, including overlap with E7c, makes this a development test.
  The original cohort was selected for a 3D study, including a size, element
  and force-field compatibility filter. No conformer, field, atom position,
  class, stem or language feature enters the 2D solver.
- Use the archived single-class assignments and all 1,011 molecules.
  Assign intact [components](../r3d_v1_molecular_resonance/compute_r3d_v1_1_cohort.py)
  largest-first to the smallest of five folds with seeded tie ordering
  (NumPy default_rng, 20261214). Check no shared connectivity block,
  matching multi-ring Bemis–Murcko scaffold or ECFP4 Tanimoto ≥ 0.40
  between evaluation rows and the entire eligible training pool.
  Single rings and generic frameworks can recur. Also report a fixed subset
  with no v3 name stem and a nonempty generic scaffold absent from the whole
  allowed pool including all supplemental candidates. Acyclic rows remain
  in the main analysis. No rows are excluded based on scores.
- In each fold take the first 128, 256, 512 and 768 rows of a uniform
  permutation of eligible main rows. Use 20261214 + 5 × draw + fold with
  zero-based draw 0–2 and fold 0–4. Do not ensure class coverage. An absent
  reference class earns zero recall on its held-out instances.
- Separately add 512 structures from a second permutation on the same stream.
  From archived ChEMBL pages in ascending offset and row order, exclude all
  main IDs, missing SMILES and duplicate connectivity blocks. Clean, choose
  the largest heavy fragment and uncharge with the v1.1 standardizer. Require
  4–50 heavy atoms. Take the first such occurrence per key, removing close
  analogues against **all** 1,011 main rows by the same three tests. No
  labels or name pairs from this pool. This extension changes composition
  and uses outcome-blind screening against evaluation structures. Keep it
  separate from the primary size trend.

## Fixed computation and controls

- Fit the [E7c](../zero_nn_e7_frontier/build_e7_frozen_artifacts.py) 2D
  kernel per prefix. Combine ECFP4, ECFP6 and MACCS Tanimotos with weights
  0.45, 0.25 and 0.20, plus 0.10 times exp(−squared distance / 30) on
  15 train-standardized RDKit descriptors. Remove self-edges. Use symmetric
  union of 25 nearest neighbors for anchor degrees and one-way top-25
  normalized rows for leave-self-out references and independent queries.
  Changing N changes scaling, neighborhoods and the anchor solution.
- Use [Capital Lohe](../../zero_nn/coherence_capital.py) with p=0.5,
  D ∈ {16, 32, 64, 128, 256}, 400-step cap and solver defaults. Normalize
  the first D coordinates of identical seeded N × 256 Gaussian draws.
  Keep every stop reason and gradient. This compares equal step caps,
  with differing floating-point costs and potentially incomplete convergence.
  Record anchor participation ratio N² / ‖ZᵀZ‖²_F. **ALGEBRAIC IDENTITY**
  for unit rows, with upper bound min(N,D) by the eigenvalue sum of squares.
  The [formal references](../../docs/PLATONIC_FOLLOW_UPS.md) constrain the
  objective and chart. They make no prediction of empirical scaling.
- Reference coordinates use the same online insertion rule with the
  self-edge removed. For each independent query fork the same frozen bath.
  The live arm evolves only query edges via [eight CLR steps](../zero_nn_e7_frontier/probe_e7c_name_alignment.py)
  (aligned scalar flow, r=25, unit horizon, reinsert at every step).
  Fixed-K controls insert once with original edges, a row norm matched to
  live, or uniform positive c=1 equilibrium strength on the same support.
  These are mechanism controls with cheaper insertion, not speed comparisons.
  Track relative edge motion. Compare directly with raw similarities and
  cosine between normalized sparse row profiles.
- Predict by unweighted 10-nearest-neighbor vote, breaking ties by nearest
  tied label and stable prefix order. Compare the first 128 labels with
  all min(N,768) labels for the **same** held-out rows and coordinates.
  All predictions retained. Draws reuse molecules. For descriptive 95%
  intervals resample the 469 components with replacement 4,000 times
  (seed 20261214), paired over cells on draw-averaged out-of-fold predictions.
  Retain inverse full-class frequency weights and renormalize total mass
  per replicate. These conditional bands omit refitting and training-set
  uncertainty. No multiple-testing inference.

## Secondary transfer and feasibility

For every same-class, different-component pair in one evaluation fold,
choose the correct or swapped assignment to archived frozen BioMedBERT
bare-name states. Use the same 128 training correspondences and a fixed
16-dimensional train-only [orthogonal chart](../../zero_nn/procrustes.py)
at every width. The class-only prediction ties. Compare with scrambled
name states, sparse 2D profiles and a name-only profile of binary character
3–5-gram cosines against the 128 references (diagonal removed). The frozen
measurements are readouts only. Name morphology can still explain signal.

Retain ordered row IDs and signs of (xᵢ−xⱼ)·(yᵢ−yⱼ) as 2/1/0 for
correct/tied/swapped. Half credit for ties. Pool pairs within each class,
average equally over represented classes and draws. Pairs overlap. Report
strict eligibility and a greedy count with no group reused, taking pairs
in fold then row order. This is a feasibility bound, with no claim of
independent evidence or power for a new cohort.
