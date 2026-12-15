# Outcome-blind design review

Verbatim independent R1 feasibility assessment. The reviewer had no new language scores.

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1**
>
> The original matching procedure exhausted the available triples. Replaying the pinned I5 screen gave 3,503 eligible molecules. Excluding every structural component represented among the 903 prior test drugs leaves 1,738 molecules in 1,361 components. Only 88 have a unique three-character ATC prefix and 31 also have a recorded USAN stem. Neither ATC nor stem supports a single fresh, equal-token-length triple across distinct components. The cached 3,506-row inventory predates final exclusions.
>
> Freeze the optimized 96 and 24 archived random sets. Use standalone ZeroNN pairwise ranking on fresh donors. Within donor, compare same- and different-ATC distractors matched on observed spelling similarity and token count. Separately compare closer and farther spellings within class where feasible. Match the atlas tokenizer as well as recording Qwen length. A shared stem alone does not control orthography. Publish feasible counts before scoring, and retain missing ATC as unknown.
>
> Average random fits before paired contrasts. Preserve donor and distractor dependencies through disjoint blocks or report descriptive estimates only. Include direct fingerprints, fixed edges, shuffled correspondence and Gaussian token controls. Any broader identity-only cohort needs separate reporting of prior-neighbor overlap. This tests retrieval, with no Qwen or decoder replication.

**Disposition · PRELIMINARY / EXPLORATORY** · We recovered the original Qwen checkpoint prefix for local retrieval in addition to ZeroNN. Keep the three-way endpoint in a new identity-disjoint cohort with explicit structural-neighbor flags. Use two-way comparisons in the subset with the original exclusions. Crossed comparisons match lengths on both tokenizers and apply distance calipers in spelling and chemical similarity. Report descriptive results for those overlapping sets. No decoder inference.

### Preparation note

The first feature build at f2f0fe1 completed molecular insertion and stopped in I5's unused donor permutation helper. It expected a partition into named strata and received lists of indices. The external partial output was retained. I5C now constructs the marginal charts directly and checks every reference chart against the original. No scoring or change to the panel.
