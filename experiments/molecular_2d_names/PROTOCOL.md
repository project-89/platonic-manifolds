# M2D-I3 · Does matched spelling leave a molecule-specific signal?

**HYPOTHESIS** · The association between predicted and actual name states
can survive coarse control of spelling. An association before decoding
need not change which continuation wins. Freeze all rules below prior
to any I3 recipient scores. No calibration sweep.

**PRELIMINARY / EXPLORATORY** · These are new donors for the paired
intervention. All 68 connectivities appeared in M2D-01 as unlabeled
supplementary structures. None coincide with the earlier E7c or 1,011
paired structures, or with the 100,000 bath anchors. No globally unseen
stratum is available here. We cannot treat this as the paper's fresh
cohort confirmation. Broad classes also differ from I2.

## Outcome-blind panel

- Use the four locked phase-4 small-molecule pages and eight mechanism
  pages from archived ChEMBL. Join mechanism text by parent ChEMBL ID.
  Retain single components with 4–50 heavy atoms, alphabetic names
  of 4–22 letters fitting the six-token slot in every recipient, and
  exactly one distinct three-character ATC prefix across all codes.
  The original restricted class list yields no usable matched mechanism
  pairs outside the old cohorts. Use this ATC definition for the whole
  extension. The database snapshot is identified by page digests.
- Exclude prior names and connectivity blocks, prior shared multi-ring
  Murcko scaffolds, and ECFP4 Tanimoto ≥0.40 to the old cohorts. Collapse
  remaining close rows into connected components by that similarity
  threshold or common multi-ring scaffold. Select at most one row per
  component. Exact anchor identity is excluded, while proximity to the
  unlabeled bath is recorded. Treat acyclic and one-ring molecules under
  the same fingerprint rule without grouping them by an empty scaffold.
- Same ATC prefix within pair. Match the three token lengths exactly
  and require identical sets of historical V3 name-stem substring hits,
  including empty sets. Limit name lengths to a two-character difference.
  Compute the maximum Jaccard overlap of lowercase character trigram sets
  against the 768 training names for each donor. Require an absolute
  difference ≤0.15 in that statistic. **Primary** pairs must also share
  at least one contiguous trigram. This does not make the names identical
  in morphology, eliminate unlisted stems or match all common fragments.
- Use a joint disjoint matching. Maximize primary pairs with distinct
  mechanism answers, then primary pairs, then total mechanism pairs,
  then total pairs. Break ties by spelling similarity, proximity of the
  training-overlap statistic and length. Eligibility for mechanism
  scoring requires two distinct single phrases, each ≤24 tokens with
  no detected archived drug name. Use the literal archived labels.
- The locked matching gives 18 primary pairs and 34 total pairs including
  16 without the shared trigram. Of these only 5 and 10 respectively
  have two eligible mechanisms. Report both nested panels, never as
  independent replications. Feasibility maxima for individual constraints
  can differ from the joint allocation.

## Frozen measurement

Use [I2](../molecular_2d_sites/PROTOCOL.md)'s early six-slot intervention
after 8, 7 or 7 blocks in SmolLM2 360M, Qwen2.5 1.5B and Gemma 2 2B.
Use the same anonymous host, no tuning, and the same 768 named reference
prompts. The complete subject span comes before both questions. Extract
it once from each true name as the target and privileged control. Neither
the held-out name nor the answer enters a molecular prediction.

The live route uses the pinned 100k × 512D bath with eight CLR updates
to query edges. Fixed-edge insertion and ECFP4 are baselines. The
two-leg routes bridge live to the same reference targets through the
1,024D ZeroNN name pool or the matched Gaussian dictionary. The entire
span shares one 256D target PCA and reconstruction radius. Include each
route's own training-target derangement and unrelated donor control,
using common permutations across routes, tasks and recipients. For the
two-leg shuffles keep the first step intact. The unrelated donor
permutation excludes both members of the recipient pair across the full
34-pair inventory. It need not retain their ATC or spelling profile.
Use the within-pair swap for the directly matched challenge. Include
the actual name through ZeroNN, actual native states, their 256D
reconstruction, a shared pair-mean patch, the untouched host and
the intact named prompt where applicable.

## Endpoints and decision

**PRELIMINARY / EXPLORATORY** · Measure three different quantities.

1. State assignment uses the cosine of the predicted pair difference
   with the actual named-state difference. Positive wins, negative loses,
   absolute values below 1e−10 tie. Also report mean cosine.
2. Name choice follows I2's mean teacher-forced log probability per
   answer token, no EOS, on the two supplied names. Compute
   (AA − AB) − (BA − BB), with ±1e−6 tie tolerance. Count actual switches
   of winner in each direction separately. Native names allow copying.
3. Mechanism choice uses the same readout on the eligible phrases. Both
   mechanism panels are **descriptive only** due to their size. No
   mechanism, clinical, free-generation or isomorphism claim can pass.

Count ties as half. Average within pair across recipients, then over
pairs. Report class-balanced means and descriptive 95% paired percentile
intervals from 10,000 resamples with seed 891484. Hold recipients, fits
and control permutations fixed. For the primary state and name endpoints,
calculate exact one-sided swap probabilities against half using all
pair reversals, reversing all recipients together. Include equal extremes.
Holm-adjust the ten tests (five molecular routes × two endpoints).
This is a conditional symmetry check assuming exchangeability within
matches. Matching does not ensure exchangeability. The observations are
from a development inventory and share a common trained map.

A route clears an exploratory screen only with Holm p ≤0.05, mean above
half, at least two of three recipients above half, and positive lower
paired bounds against both its own shuffled fit and unrelated donors.
The broader panel cannot rescue a failed primary result. Contrast live
with fixed and fingerprint, and ZeroNN with Gaussian separately. One
permutation or one token dictionary cannot establish equivalence.

**PROVEN (Lean 4)** · [Exact matching identities](lean/README.md) apply
to the measured features under their stated premises. They provide no
empirical guarantee that spelling information has disappeared.
