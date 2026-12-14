# M2D-02 · Where does 2D structural information survive?

**PRELIMINARY / EXPLORATORY** · 14 December 2026. No fresh confirmation
data. This diagnostic reuses M2D-01 and its outcomes motivated the design.

## Locked comparisons

**HYPOTHESIS** · Degree weighting, projection and subsequent settling can
each change which neighbors vote for the correct class. At 768 structures
and 128 fixed labels, identify the largest average adjacent loss on the
E7c path below. Compare live minus direct and live minus fixed for E7c.
Report every step even when the changes go in opposite directions. Adjacent
differences describe the specified sequence and can depend on ordering.
The first change also switches from pair similarity to profile cosine.
A change in prediction does not establish loss of information in general.

Cross six inputs with that path. Compare each candidate with E7c at the
direct and live endpoints. Report the 768-label readout and the M2D-01
strict subset separately. A claim of a live advantage is withheld unless
live beats direct, fixed, gain-matched, shuffled, high constant coupling
and extended quiet insertion consistently on unseen families. These
development data cannot pass that gate. No hyperparameter search, arm
selection, thresholds learned from test scores, causal claim or p-values.

## Cases, controls and statistics

- Reuse all 1,011 rows, 469 components, 27 classes, 5 intact folds and
  3 nested permutations from [M2D-01](../molecular_2d_scaling/PROTOCOL.md).
  Validate the [input locks](../molecular_2d_scaling/inputs.sha256),
  [parent receipts](../../results/molecular_2d_scaling/receipts.sha256),
  component disjointness and exact ordered IDs. No supplemental structures.
  On each fold, use the same 768 training IDs and evaluation IDs for every
  method. Keep 128 or all 768 labels, and report missing classes as misses
  for their held-out members. Metadata enter scoring and split checks only.
- Six inputs, with no conformer, language or 3D features. (1) E7c mix
  including 15 train-standardized descriptors. (2) ECFP4 bit Tanimoto.
  (3) MACCS bit Tanimoto. (4) 2D atom-pair sparse count Tanimoto, without
  stereochemical flags. (5) Bond-order normalized graph Laplacian,
  16 heat traces per atom at log-spaced times 0.125–16, train-standardized
  RBF with denominator 32. Check trace invariance under reversed atom
  indexing. The trace omits atom identity and can collide. (6) Equal
  arithmetic mean of inputs 2–5. No arm gets a tuning budget.
- The ordered stages are direct dense similarity, cosine of dense
  self-excluded profiles, cosine of top-25 profiles, cosine of
  degree-normalized profiles, normalized pull into anchor coordinates,
  fixed 40-step-cap insertion and live CLR. Profiles use all 768 columns
  even for the 128-label readout. Direct sparse votes would often be
  underfilled, so record positive edge coverage separately. Record the
  top-ten overlap with the direct neighbors, the share of zero tenth scores
  and exact ties at the cutoff. Compare outcomes with the same 10-NN vote
  and stable seeded tie break as M2D-01. No abstentions. Retain row
  maxima, sparse mass, degree-scaled norms and pull norms as diagnostics.
- Same M2D-01 initialization, D=128, p=½, 400-step cap, uncentered.
  Report convergence and gradients. Training references always omit the
  self-edge. Pull uses zero settling steps on both sides. Subsequent
  readouts share fixed settled references. Only live query edges evolve
  for eight unit-horizon CLR substeps with fresh reinsertion. Every arm
  starts from the same bath. Check bit-exact anchor immutability.
- Fixed controls include row norm matched to live, positive c=1 uniform
  equilibrium and randomly permuted live multipliers within initial support,
  matched to the live norm (NumPy default_rng with fold/draw seed). The
  latter two live-derived controls are diagnostics. The quiet control uses
  one fixed-edge solve with cap 360, matching the nine 40-step caps of the
  live readout. Early exits and extra Bessel and projection operations mean
  wall time and actual operation counts can differ. No efficiency claim.
  v15/v16 branch and Core D2 supply control designs only.
- Score class-balanced recall pooled out of fold within each draw and then
  averaged. Retain individual predictions, ties and diagnostics. Recompute
  the E7c direct, degree, fixed, live, norm-matched and uniform predictions
  against M2D-01 and disclose any difference. Reuse the paired 4,000-draw
  structure-component resampling of fixed predictions and weights with
  seed 20261214. Report all contrast ranges as descriptive only. They omit
  refitting uncertainty and have no simultaneous coverage guarantee.

Run from a clean commit with thread counts fixed at one. Preserve all
diagnostics, runtime logs, raw rows and SHA-256 locks. Replay the full
measurement and compare the deterministic receipts byte for byte.
