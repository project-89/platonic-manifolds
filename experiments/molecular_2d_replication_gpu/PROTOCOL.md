# M2D-I5 · Can the pilot predictions survive fresh molecules?

**HYPOTHESIS** · The direct live projection identifies the correct named
state at 7B. At 14B a two-leg projection through ZeroNN makes the model
prefer the right name. Separate both from the stronger hypotheses of
living-specific and language-atlas-specific advantages.

## Cohort before scores

**PRELIMINARY / EXPLORATORY** · The outcome-blind selection is frozen at
SHA-256 `4c0cfaa0027d72d908a0c0d6582245199d01dc3e7822672863583543de3a50d5`.
Use all 274 same-stem triples (822 drugs, 100 distinct ChEMBL USAN stem
fields) as the primary generalization test. Use 27 separate ATC triples
(81 drugs, 16 three-character ATC prefixes) as the smaller check closest
to I4. Report each separately. Neither recreates I4's designated
near/far spelling manipulation. The stem stratum matches a nomenclature
field that can include multiple stems. It need not imply shared pharmacology.

Data from the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about),
release 37. The subset and derived data carry [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Select from 16,784 records with max phase at least 1. Require a single
component small molecule, 4–50 heavy atoms, 4–22 ASCII letters, at most
six Qwen tokens. Exclude the 109,196 historical connectivity keys,
including prior supplementary structures, rejected subspace queries,
the entire matrix cohort and all 100k graph anchors. Exclude repeated
names and IDs in the historical drug panels. Exclude shared multi-ring
Murcko scaffolds or Morgan radius-two Tanimoto ≥0.4 with E7c, the
1,011-drug archive (including the 768 references) and I3–I4. Structural
neighbors in the unlabeled bath remain possible. No control over Qwen
pretraining overlap. Only exact history exclusion applies to the other
panels. Form connected components across all eligible candidates with
the same scaffold/similarity rule. Use each component at most once.
Maximize ATC sets first, then stem sets under that constraint. Require
identical token count throughout each triple. Shuffle within bins once
with seed 891685. Take every triple in the solution.

Use a 10 percentage point paired improvement as the planning effect.
I4's largest relevant paired SD was 0.460 across triples (7B live vs
within-set wrong donor). A one-sided normal approximation at 80% power
with 0.05/12 gives ceil(((2.638+0.842) × 0.46/0.10)²) = 257 triples.
This is an approximate design target under independence. Repeated stems
can reduce effective sample size. The ATC stratum is descriptive. We
cannot reliably resolve small gains like the pilot's 4.76 points.

## Locked predictions

Use the [I4 scale protocol](../molecular_2d_gpu/PROTOCOL.md) unchanged
for molecular insertion (100k × 512D, eight living CLR updates), 768
reference pairs, centered 256D charts, orthogonal maps, frozen BF16
Qwen2.5 base recipients at blocks 7/28 and 12/48, the six subject slots
and answer scoring. Neither a test name nor a test name state enters the
molecular patches. Route live molecules directly to the named-state
chart or through the original 1,024D ZeroNN atlas of **reference names**.
Match the latter to eight independent Gaussian dictionaries with identical
pooling, dimensions, training examples and two rotations. Average their
accuracies. Compare with fixed edges and ECFP4 using direct maps.

Rotate each member through the donor role. Use centered cosine against
native six-slot states for state matching and mean teacher-forced log
probability per token for raw three-name choice. Also rank improvements
over the anonymous host per candidate. Split top ties within 1e−10 for
cosines or 1e−6 for log scores. Count strict winner changes separately,
excluding ties. Report privileged native, name-pooling and training-only
character 1–3 gram spelling controls. To measure what remains, compare
centered molecular predictions by cosine with native state **minus** the
spelling-predicted state. The subtraction uses the true spelling on the
target side alone. This diagnostic can retain orthographic information.

Use both cyclic wrong-donor permutations inside each set, averaged.
This comparator equals (1 − accuracy)/2 and tests above-chance identity.
For live and ZeroNN separately use four shared derangements of the 768
target rows (first I4, then seeds 891686–891688), averaging accuracies.
Keep the first rotation into the bridge fixed. Include one cross-set
unrelated donor permutation inside each stratum for pilot comparability
only. Its cross-set dependence precludes a separate significance claim.

## Decision rules

Primary stem family, 12 one-sided paired tests for improvement.

* 7B live state vs within-set wrong, shuffled fit, fixed and ECFP4.
* 7B live spelling-residual state vs within-set wrong and shuffled fit.
* 14B ZeroNN raw name vs within-set wrong, shuffled fit, fixed, ECFP4,
  direct live and mean Gaussian.

Use equal triple weights and cluster the intercept-only paired test by
stem. For n triples and G stems, SE is sqrt(G/(G−1) × sum over stems of
squared within-stem sums of centered differences) / n. Use t with G−1
degrees of freedom, p=1 for a zero SE, Holm familywise 0.05 across all
12. Also give descriptive paired percentile intervals from 10,000
whole-triple resamples (seed 891685), shared across models and routes
within a stratum. Preserve every per-triple contrast and individual
control result. Significance requires both randomized comparisons.
Require both residual comparisons before claiming persistence after
the spelling adjustment. Require both fixed and ECFP4 comparisons in
addition for living-specific superiority at 7B. At 14B the same
comparisons measure the combined route against direct baselines. They
cannot isolate living dynamics because the controls skip the bridge.
Require both direct and
Gaussian comparisons in addition for a ZeroNN-specific name advantage.

Other checkpoint/route combinations, gain, switch counts, unrelated
donors and the smaller ATC check are descriptive. No pooling, free
generation, scaling law, mechanism, clinical or isomorphism claim.
Retain failures. No model or prompt search and no escalation to 32B.

## Optional first-leg diagnostic

**PRELIMINARY / EXPLORATORY** · Added after the primary lock, during
allocation attempts and before opening fresh scores. Stop at the
intermediate 256D language chart. Compare each projected molecule by
cosine to its three true name candidates in that chart. Project fixed
and fingerprint inputs to the same target. Derange the one fit four
times. Use all eight independent Gaussian languages, matching each
prediction against names pooled in its own dictionary. Average accuracy
over dictionaries. This question differs from comparing routes to the
same Qwen target. Keep both strata separate, use the same split ties
and paired descriptive intervals. No p values, decisions or changes to
the Qwen assay follow from this diagnostic.
