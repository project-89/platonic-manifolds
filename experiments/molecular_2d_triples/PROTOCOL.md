# I4 · Does spelling change the margin for the same donor?

**HYPOTHESIS** · A patch predicted from 2D structure may increase the
relative score of a spelling neighbor more than that of a comparably
similar molecule with a different name. A larger margin against the
distant name would be consistent with this effect. Drugs are observed,
not randomly renamed. Other correlated properties can produce it.

**PRELIMINARY / EXPLORATORY** · Lock before I4 inference. I3's disjoint
breakdown motivated this design. We reuse the fitted reference cohort,
some previously scored drugs and the early site. This is a development
test. It cannot establish linguistic isomorphism, generalization to new
chemistry, or intervention on biochemical function.

## Selection without recipient scores

Use the [I3 screen](../molecular_2d_names/PROTOCOL.md) with its 768
references, exclusion of the 1,011 and E7c cohorts, similarity and
scaffold exclusions, distinct connectivity, no exact bath anchors,
and single three-character ATC subgroup. Add nonduplicate ChEMBL IDs
from 18 [R3D v3 archive pages](pages.json), stripping URI prefixes from
ATC codes. V3 adds 27 eligible phase 2 or 3 records to the 316 eligible
phase 4 records. Pool the structures before grouping. For every focal
drug D choose two rivals C and F from different structural groups in
the same ATC subgroup. C shares a case-insensitive contiguous trigram
with D and F shares none. This binary feature may reflect just a common
suffix. The terms close and far describe this feature alone.

- Match C to F exactly on the three tokenizer counts and V3 stem hit
  sets, within two letters on name length and 0.15 on closest training
  name trigram Jaccard. D stays unchanged and may have different counts.
- Require absolute difference in ECFP4 Tanimoto similarities to D ≤0.05.
  Require equal eligibility for distinct archived mechanisms on D-C and
  D-F. Keep identical rival mechanisms as zero fixed-row differences.
- Exclude previous I3 D-C and D-F pairs by connectivity. C-F can be an
  earlier pair. Select maximum disjoint structural groups by integer
  optimization, then favor coverage of mechanisms, focal drugs outside
  I3 and tighter similarity and name matches. No outcomes enter matching.

The lock has 21 triples in 12 subgroups. Only two whole sets are new
to I3, 18 focal donors are new to it, and one rival is from phase 3.
Retain all sets together. Report sensitivities on the phase 4 records,
new focal donors, absolute Tanimoto gap ≤0.025, the two signs of that
gap excluding equalities, and equal-weight ATC means. These diagnostics
cannot establish a chemical distance law or rescue the primary screen.

## Intervention and controls

Use the [I3 routes](../molecular_2d_names/PROTOCOL.md), trained coordinates,
and three frozen recipients. Insert each query in the pinned 100k × 512D
bath using eight live CLR steps. Fixed edges and ECFP4 are controls.
Compare direct live to the route through the 1,024D ZeroNN atlas and a
matched Gaussian code bridge. Preserve each route's shuffled training
targets and an unrelated query permutation excluding the entire triple.
Use the same permutations across endpoints and models, seeds 891483 and
891493. Retain the shared mean patch, full and reconstructed native states,
actual name through ZeroNN, untouched host and intact named prompts.

Add a privileged spelling-only predictor. Encode each lowercased name
with boundary marks and binary character 1–3-grams from the training
vocabulary. Normalize rows and use the same train-only 256D PCA and
orthogonal Procrustes readout to the early six-token span as the other
one-leg routes. Only the privileged controls may use held-out names as
input to predict states. The target states and answer texts necessarily
use the names for evaluation. Score all nine donor-by-answer cells in
each complete triple. No fitting to test words, scores or test states.

## Primary contrast

**HYPOTHESIS** · The score for state assignment is cosine of patch and
native target after subtracting the 768-reference mean from both.
For names, score the mean teacher-forced log probability per answer
token without EOS, subtracting the same answer's score under the
unpatched anonymous host. For either score S use the single D patch.
Its margin over X is S(D,D) − S(D,X). Primary is far minus close margin,
equal to S(D,C) − S(D,F). A positive change means the closer name
competes more strongly. The donor's own answer cancels, so report both
margins and positive-margin frequencies. [Lean](lean/README.md) states
the cancellation and limits on interpretation.

**PRELIMINARY / EXPLORATORY** · Separately reconstruct the two I3 pair
comparisons. Use cosine between patch and native difference vectors
for states. Use the two-by-two donor swap contrast for decoding. These
also change the rival patch and can diverge from the primary test.
Report ties as half credit within 1e−10 for state scores and 1e−6 for
log probabilities. Mechanism results on five triples are descriptive.

## Decision before decoding

Average recipients within each triple, then give equal weight to each
triple. Percentile intervals use 10,000 paired whole-triple bootstrap
resamples (seed 891584) holding maps, models and permutations fixed.
Test the fixed-row mean change for direct live and the live → ZeroNN
route on states and names, four tests total. Reverse each triple's
change jointly across models, use all sign patterns, round triple means
to 1e−10 before summing and include both equal tails. Holm-adjust
these four two-sided probabilities. Sign symmetry is conditional and
not guaranteed by matching. Intervals are descriptive.

The proposed direction clears the exploratory screen only if adjusted
p ≤ 0.05, mean positive, at least two recipient means positive and
the paired 95% lower bounds on change versus the corresponding
training shuffle and unrelated donor both exceed zero. Report the
other routes, symmetric contrasts, class means and sensitivity subsets
regardless of outcome. A null cannot establish absence of spelling
effects or absence of chemical information.
