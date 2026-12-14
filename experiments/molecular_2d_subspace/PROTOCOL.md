# M2D-L3A · Do fresh molecules and descriptions share a subspace?

**PRELIMINARY / EXPLORATORY** · Program 4B. This study follows the
[development matrix](../molecular_2d_matrix/README.md). It uses new
query rows from the same two exports, the same finite-step graph draw
and one language atlas. The two halves share these inputs. This is an
internal test of generalization. Independent corpora, biomedical class
controls and a test of LLM steering remain outside this study.

## Questions locked before alignment

**HYPOTHESIS** · First, before fitting any map, structure and text share
some similarity beyond surface overlap. Second, orthogonal projections
fit on other pairs expose an approximately isometric common geometry.
These are separate claims. The first can hold if the second fails.

1. **Unfitted geometry.** On each fresh half compare the native unit
   directions by U-centered linear CKA. Remove diagonal entries and
   U-center and Frobenius-normalize each Gram. Regress both normalized
   Grams onto the same span of text-only similarities. Report the
   residual inner product on the original scale, without renormalizing
   small residuals. The original two controls are SIF-weighted token
   counts and lowercase character trigrams (both cosine). The primary
   extended controls add word stems (first five letters of each
   lowercase alphabetic run), similarity of token lengths and sentence
   counts (each exp of negative absolute log1p difference), and identity
   of the first three words after “The molecule”. Drop zero directions
   and use SVD for dependent columns. This controls linear effects of
   those similarity matrices. It cannot remove every chemical family.
2. **Shared subspace.** Center X and Y on the paired reference means.
   Take the first k left and right orthonormal singular vectors of
   XᵀY. They maximize total paired cross-covariance under orthonormal
   constraints. Neither whitening nor a flexible regression is allowed.
   Use these fixed axes on fresh rows. Measure retained centered energy
   before normalizing each projected row to unit length. Test whether
   their *directions* agree in the fitted coordinates and whether their
   *pairwise angles* agree independently of rotation. Report mean
   paired cosine, RMS row error, RMS and maximum off-diagonal cosine
   change, effective dimension (participation ratio of projected unit
   rows) and U-centered CKA. Also report relative distortion
   D = ‖A−B‖F / sqrt(‖A‖F²+‖B‖F²) for U-centered Grams **before**
   Frobenius normalization. D=0 means equality of centered pair structure.
   An uncorrelated pair gives D=1. High ambient dimension alone can
   shrink raw cosine differences.
3. **Decision.** Ordinary English descriptions are primary. Fix k=32
   before opening scores. Require on each half mean matched cosine
   ≥0.90, D≤0.35, effective dimension ≥8 in each view and ≥5% of each
   view's pooled centered energy. The cosine threshold bounds RMS
   row error by √0.2 on unit vectors. The D threshold permits at most
   12.25% relative squared discrepancy on centered Grams. These are
   operational tolerances chosen for this study. Report k=8,16,64,128,256
   as exploration, never substitute a winning k. Reject this particular
   approximation if either half fails. Report alignment with frozen
   query edges and with the training correspondence shuffled. No claim
   of corpus specificity from the projection alone. Require CKA above
   counts and both random-code family means on each half even to
   propose a projected atlas advantage. This criterion is descriptive.

## Splits and controls

[Selection code](prepare.py) frozen before scoring. Each task has 512
new queries in two consecutive 256-row halves. Require disjoint structure
keys, exact non-isomeric multi-ring Murcko scaffolds and normalized text
after deduplicating sentences, against all earlier matrix rows and among
all fresh queries. Exclude remaining historical ChEMBL structures and
scaffolds. Reject ECFP4 similarity ≥0.40 to any prior or previously
accepted molecule. Each query thus represents a different scaffold,
and no diagonal or within-scaffold pair enters CKA. Generic scaffolds,
broader chemical classes, substrings and related templates can recur.

* **Description** uses the first eligible shuffled PubChem descriptions
  beginning “The molecule ” without “natural product” anywhere.
* **Source** is a challenge panel with only the repeated natural product
  origin template after exact sentence deduplication. Keep original text
  in the vector calculation. It can encode ecological and taxonomy cues.
* **Systematic name** is a positive control. Start at Parquet batch 32
  of 8,192. These names describe structure by construction.

Use the original 4,096 English reference pairs for both prose panels and
100,000 pairs for names. Never pool their fits. Use the 100,000 × 512D
molecular graph from M2D-06A, its reference insertions, external E7c
top-25 support with anchor-only descriptor scaling, eight live CLR
query updates and matched fixed control. This isolates generalization
at one operating point. The anchor fit exhausted its 12-step budget.
Use the fixed 9.2B-token 1,024D atlas, original tokenizer, leading
space, SIF weights and normalized pooling. No LLM inference.

Calibrate every alternative with the same training rows. Compare
explicit weighted token counts, eight independent unit Gaussian
dictionaries and eight reassignments of atlas vectors within frequency
blocks of 256 vocabulary entries (valid atlas tokens ordered by p).
Seeds 891230 through 891237 for Gaussian, plus 100 for permutations.
Preserve token identity reuse, SIF weights, sparsity and pooling.
The reassignment control disrupts word-to-context correspondence
while retaining an anisotropic dictionary. Use one shuffled training
pair fit (seed 891430), with untouched test correspondences. A shuffled
fit can still select high-variance directions.

## Unfitted statistical test

**HYPOTHESIS** · On each primary half test three positive contrasts with
the extended residual. Test the atlas against zero, the mean Gaussian
dictionary and the mean frequency-reassigned atlas. Counts have zero
residual by projection. Require all six one-sided Holm-adjusted p≤0.05
and positive effects. Also report the other panels descriptively.
Permute molecular row identities 1,999 times within crossed bins of
heavy atoms (≤20 or >20), aromatic rings (zero or positive) and text
token count (at most or above its panel median), preserving both axes
of each Gram. Use the same draw for all contrasts on one panel.
Permute the original normalized U-centered molecular Gram against
the fixed residualized target Grams. This is equivalent to re-projecting
the permuted source at each draw. Use seeds 892230 through 892235 in
panel order, count ties conservatively with 1e−12 tolerance and include
the observation as one outcome. These probabilities require conditional
exchangeability within bins. Residual chemical, size, wording or
sampling effects can violate it. Queries are the resampling unit.
The 32,640 within-panel pairs do not count as independent observations.

All primary results, failed runs and diagnostics remain available.
No test half supplies axes, input scales, dictionary selection, task
choice or thresholds. No threshold here certifies nonlinear equivalence,
causal mediation, chemical activity or clinical utility.
