# M2D-I1 · Can replacing one state distinguish two drugs in the same class?

**HYPOTHESIS** · Changing only the 2D donor will move a frozen decoder's
preference toward that donor's archived mechanism phrase. The previous E7c
endpoint was broad class. A single class prototype has no donor information here.

**PRELIMINARY / EXPLORATORY** · Freeze this protocol and code locally before
scoring. These drugs, classes, folds and atlas have substantial research history.
This is a development experiment, with one map budget, one layer per model,
one prompt per task and no post-selection. No free generation, drug advice,
unique mechanism ground truth, therapeutic inference or isomorphism claim.

## Fixed design

- [Panel](../../results/molecular_2d_intervention/panel/selection.json) locked
  independently of recipient scores at preparation commit ff26cfa. Use all
  119 matched pairs (238 distinct structure groups, 24 classes, five existing
  folds of 1,011 rows). One unmasked archived phrase per eligible drug, distinct
  inside each pair, with repeated phrases across pairs allowed. Names differ
  by at most one token in length for every recipient. Both candidate types
  capped at 24 tokens. Maximize pair count then minimize aggregate mismatch
  in token lengths and name characters. Report class-balanced sensitivity,
  both-strict pairs per the old cohort flag, and pairs where both donors
  avoid anchor scaffold overlap and have max anchor ECFP4 similarity below
  0.40. Only 27 pairs pass the latter, 26 in fold zero.
- Each donor independently enters the existing 100,000-anchor 512D E7c bath.
  Budget-limited anchor solve, frozen for query insertion. Primary live query
  edges evolve for eight CLR steps. Fixed query edges and normalized ECFP4 are
  baselines. Names, classes and mechanisms do not enter the molecular query.
- Use SmolLM2-360M, Qwen2.5-1.5B and Gemma-2-2B base checkpoints as frozen
  measuring instruments, MLX bfloat16. Replace only the residual at the final
  colon after respectively 16, 14 or 13 complete blocks, with no interpolation.
  Prompt is exactly `Drug: unknown\nMechanism of action:` (primary) or
  `Drug: unknown\nDrug name:` (secondary). All candidates begin with a space.
  Extract training targets at that same colon, with a reference name in place
  of unknown. No answer is supplied at extraction.
- Cross-fit on 768 references per held-out fold, structure-group disjoint.
  For each view, center and fit rank-256 PCA on references, normalize projected
  rows, fit an orthogonal map allowing reflections, then decode in residual
  space at mean centered training radius plus training mean. Direct live,
  fixed and fingerprint routes share this rule. Two-leg routes map live to
  pooled name tokens then to residuals, via either the frozen 9.2B-token
  1,024D ZeroNN atlas or one fixed Gaussian token dictionary with identical
  tokenization and SIF weights. Each leg sees training correspondences only.
  Both approaches use paired training names. Held-out names never enter
  these patches.
- Negative controls use a derangement of training target rows or a permutation
  of held-out donors excluding their own pair within fold. One draw each,
  seeds in maps.py, same across recipients/tasks. A shared training class
  centroid and no patch must tie exactly. Privileged controls are a held-out
  name through the atlas, the named prompt's actual colon state patched into
  the unknown host (site calibration), and the intact named prompt (text
  calibration). Only the last changes the host. No layers or seeds selected
  using model performance.

## Decision and diagnostics

**PRELIMINARY / EXPLORATORY** · Compute the mean teacher-forced log probability
per answer token in nats, excluding EOS. For the same two answers and two donors
use D = (AA − AB) − (BA − BB). Above 1e−6 scores 1, below −1e−6 scores 0,
otherwise ½. Average the three scores within pair, then average pairs equally.
Report per-model scores, D means, and actual preference reversals in either
direction (both margins strictly beyond ±1e−6). A relative shift need not
change the winning answer. Preserve raw token scores and first-token argmax.

Use 10,000 paired percentile resamples of pair indices, seed 891281, for
descriptive 95% intervals and paired differences. Treat the three models as
fixed. Overlapping training fits, repeated answers, shared randomizations and
uneven class sizes limit independence. No population p-values or confirmatory
inference. Primary mechanism interpretation requires all of the following.

1. Native-state calibration and direct live assignment both have lower bounds
   above half and exceed half in at least two individual recipients each.
2. Live minus shuffled fit and live minus unrelated donor both have strictly
   positive lower bounds.
3. Claim incremental live advantage only if 1–2 hold and paired lower bounds
   also exceed zero against both fixed edges and fingerprint. Any failed gate
   is a hold. Separate exploratory comparisons for bridges, names and subsets
   cannot rescue the primary result.

**PROVEN (Lean 4)** · The [contrast identities](lean/Intervention.lean)
apply to real scores under stated premises. They do not certify a decoder,
finite precision, sampling design, chemistry or empirical effect.
