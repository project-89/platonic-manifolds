# M3D-02 · Does the shape of a molecule add information beyond its 2D graph?

**HYPOTHESIS · 15 December 2026 · local preregistration**

[M3D-01](README.md) showed a large change in spectra when atoms moved
from bond-path to Euclidean distances. A large change can be unhelpful.
Here the test is whether a molecule supplied without text finds its own
language state more often when we add those distances to a working 2D map.

**PRELIMINARY / EXPLORATORY** is the ceiling. The development cohort,
earlier 2D results, [legacy R3D results](../../papers/02_3d_molecular_resonance/FINDINGS_R3D_v1_1.md)
and ten M3D-01 spectra have been seen. Prior R3D gains against graph
controls coexisted with a null for improving the full 2D classifier.
Lock this plan before any new transfer scores. One fixed computation
on the old 1,011 rows, 15 local CPU fits and cached targets. No new
conformers, new targets, model inference, production sweep or tuning.

## Prediction and decision

**Primary.** Rank the correct cached Qwen2.5-1.5B layer 14 prompt state
in the top ten of 202 or 203 held-out states. The prompt is “The
pharmacological class of [drug] is”. The primary source is the live 2D
query plus the reconstructed 3D block. Compare it on the same rows with

1. the unaugmented live 2D representation,
2. the live representation plus the matched bond-path block, and
3. the live representation plus a placebo with the same 3D reference
   blocks assigned to the wrong molecules.

Require a positive lower endpoint on **all three** paired descriptive
95% bands for an exploratory gain. Otherwise report no clear added
benefit. A gain over bond paths alone fails. A loss is evidence against
this particular addition rule. There is no test of universal conditional
independence or mutual information. An algorithmically generated
conformer can make relationships accessible to this predictor even if
they could in principle be inferred from the structural formula.

Average fractional Top-10 hits across the three draws per molecule, then
equally over the 1,011 molecules. For each difference, jointly resample
the 469 structure groups 4,000 times with replacement using multinomial
multiplicities, NumPy default_rng(20261215). Renormalize sampled mass
and take 2.5 and 97.5 percentiles. The same draws apply to all methods.
Keep fixed inverse-class weights for macro recall, uniform row weights
for retrieval. Bands describe sensitivity to cohort composition, conditional
on the fitted maps and candidate pools. They omit refitting uncertainty.
No independent-trial p-values or multiplicity-adjusted claims.

## Sources, split isolation and dynamics

The [manifest](geometry_inputs.sha256) extends the [M3D-01 lock](inputs.sha256).
Use the original ordered 768 references, test rows, ordered pairs and seeds
from each M2D-01 raw receipt. Five folds, draws 0–2, seed 20261214 + fold
+ 5 × draw. No supplements. Verify input hashes, group, IK14, ChEMBL,
multi-ring scaffold and ECFP4 < 0.40 separation. Recheck the M3D-01
identity, pH, atom order, geometry and charges. Stop on incomplete joins,
missing targets or changed seals. Keep every query. Require reproduction
of the archived 2D live Top-10 decisions on Qwen and ZeroNN and both
M2D-01 live class prediction vectors. Never use these outcomes in fitting.

Use [M2D-01](../molecular_2d_scaling/sweep.py) at N=768 and D=256, the
same dimension as [M2D-L1](../molecular_2d_alignment/PROTOCOL.md) and
[M2D-L2](../molecular_2d_zeronn/PROTOCOL.md). E7c combines ECFP4, ECFP6,
MACCS and 15 train-scaled descriptors with weights .45/.25/.20/.10.
Use 25 neighbors and symmetric training edges, no self edges.
Anchor directions Z evolve for up to 400 steps on spectral capital
C = ⟨K, ZZᵀ⟩ PR(ZZᵀ)^(1/2). Reinsert references without self-edges.
A molecule enters the fixed bath independently. Its incident bonds k
adapt by eight Euler updates over one unit of time under
dk/dt = c I₁(k)/I₀(k) − 2k/25, refreshing alignment c at each step.
Track motion, convergence, final gradient and stop reason. Fixed-query
edges are a static control. No adaptive advantage claim is in scope.

Hold this entire trajectory fixed across add-ons. This isolates additional
information at readout, leaving changes to the dynamics for a different
experiment. Input coordinates and reference correspondences are externally
supplied. No work, dissipation or free-capital balance is measured. The
spectral objective differs from alignment less maintenance in the
Intelligence Conjecture. The bridge from ascent to retrieval is open.

## The one change at readout

- Reuse the archived first-isomer best conformer at pH 7.4 and explicit H.
  Form 49 values, the 24 log Debye powers D1 with the LP096 living atomic
  export and the 25 v1 charge values D2 including screened energy. Compare
  Euclidean Å distances to Pyykkö–Atsumi bond-length shortest paths in
  **both** D1 and D2. Keep charges, topology, atom order, k, f(0) and
  readout fixed. The bond-path control uses no Euclidean distance as a
  feature. Use the v1 log floor 1e−12 for the possibly non-Euclidean
  graph. Record clipped rows and bins. Withhold a positive interpretation
  if any graph spectrum clips. Reject clipped Euclidean powers, nonfinite
  outputs, or v1 WK95 or pilot parity errors ≥ 1e−10.
- Secondary density controls on the same 3D coordinates substitute only
  D1 with LP096 frozen (static control), legacy WK95 with analytic free H,
  or the preregistered M3D-01 cyclic donor shapes at fixed Z. No claim of
  reconstructed atomic superiority on these exposed rows. The upstream
  settlement and the live molecular query are distinct interventions.
- Use the original [v1 residualizer](../r3d_v1_molecular_resonance/r3d_v1_physics.py).
  Fit each block on references only with standardized columns, intercept,
  raw and signed-log nuisance terms, ridge 0.01. Nuisances are pH molecular
  weight, heavy and explicit atom counts, rings, formal charge, positive
  and negative atom counts, RMS and span of partial charges. This removes
  modeled size and charge variation only. Unit-normalize each residual row.
- Concatenate 16 times the unit 256D source and 7 times the unit 49D
  residual. Normalize the result. This assigns 49/305 of squared norm
  to the add-on by dimension count with zero weight search. The sham
  permutes reference residuals along one random cycle (default_rng with
  [split seed, 302]), leaving the query unchanged. No held-out donor
  enters the references. For each input refit the same 256D centered
  PCA and orthogonal map. The fixed query shares its matched reference
  chart. Keep a dense E7c profile control. Separately probe the two
  residual blocks alone with 32D maps, holding their widths equal.

## Scoring and limitations

Use all 768 paired examples for each language map. Fit centering, PCA,
row normalization and Procrustes rotation on references only. Rank using
cosines lifted into the **full** training-centered native target space
as in [the common-target replay](../molecular_2d_alignment/common_target.py).
Check rank. Give fractional cutoff credit within 1e−12 and half credit to
ties on same-class, different-group pair assignments. Pool assignment
within class across folds, then equally across represented classes and
draws. Pairs overlap. Also report Top-1, cosine, per-draw Top-10 and
Top-10 among strict queries (unseen generic scaffold and no listed stem)
against the original full fold gallery.

**Secondary controls.** Repeat on the cached ZeroNN 1,024D window-5 name
vectors (partial 9.2B-token atlas). For the three main live inputs, refit
after shuffling the reference correspondences (default_rng with [split
seed, 303]). Separately map character 3–5-gram cosine profiles with
the reference diagonal removed to each target. This privileged control
sees the name. As a sensitivity check subtract its fitted direction
times the mean centered training radius from the centered candidate
in native coordinates, renormalize and rescore the original predictions.
This changes the target and cannot establish spelling-independent transfer.
No target text, class or name enters molecular features.

For 27-class macro recall use unweighted 10-NN on source cosine or
direct 2D kernel, stable ties as M2D-01, 128 fixed labels and 768 labels
separately. Preserve all decisions, including the two geometry blocks
alone. Secondary results cannot rescue the primary decision. These
cached targets differ from the 7B stem triples. No zero-shot naming,
decoding, clinical effect, new scaffold confirmation or learned dynamics
in the 3D block is implied.

Record committed code, path-scoped clean inputs on shared main, raw
features and trials, resource use and SHA-256 receipts. Recompute
summaries directly from trial rows, and replay from the locked paths.
Retain failures and all unpromising results.
