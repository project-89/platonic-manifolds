# M2D-L1 · Do larger 2D manifolds align better with language?

**HYPOTHESIS** · Increasing molecular sample count N and dimension D improves
out-of-fold molecule-to-language retrieval. An improvement from increasing
only the number M of *paired* anchors, or only the orthogonal width R, has
a different interpretation. This is an exploratory reanalysis of exposed
data. No threshold search, model selection, p-values or confirmation.

Use all five grouped folds and three nested draws of [M2D-01](../molecular_2d_scaling/PROTOCOL.md),
same seeds, 1,011 molecules, 469 groups, pair-local fingerprints,
descriptor scales fit within each prefix, top-25 graph, p=½ Capital at
400 steps and eight query-only CLR updates on a frozen reference bath.
The solver cap can bind. Retain stop diagnostics. No queries see one
another at fitting. Additional structures never supply extra language pairs
past 768. Score every query regardless of its recall.

- Cross N=128,256,512,768 with D=16,32,64,128,256. Repeat the 1,280
  extension at D=256 only. At each cell use the first M=128 and M=N
  pairs (cap 768), each at R=16 and R=min(D,M/2). At N=M=768, D=256
  also vary R through 16,32,64,128,256 holding the same inputs fixed.
  Use centered training PCA and row normalization as in M2D-01, then
  an orthogonal fit including possible reflections. Record numerical rank.
  Above source rank the full orthogonal completion can be nonunique.
- Primary readout is correct name/prompt **Top-10** among all 202 or 203
  fold targets. Report Qwen2.5-1.5B layer 10 and 14, BioMedBERT and
  ZeroNN spectral 1B 768D separately. Compare the small and large corners,
  N at fixed M,R,D, D at fixed M,R,N, M at fixed N,D,R, and R at fixed
  N,D,M. Flat or decreasing scores count against improvement on that path.
  A coupled gain alone cannot identify the cause. Check Top-1 and mean
  cosine. Give fractional credit for ties to 1e−12. Aggregate all rows per
  draw then average the three draws, which reuse test cases.
- Secondary within-class assignment compares matched and swapped cosine
  sums for all different-group pairs in a fold. Half credit within 1e−12.
  Pool within class before averaging represented classes equally per draw.
  Class-only predictions tie. Pairs overlap and are not independent trials.
  For curated mechanisms use only covered rows within each M and fold.
  Require distinct phrase sets for testing, report assignment and cosine
  only, and cap R at 64 and both training text ranks. Mechanism rows can
  repeat, include target and class cues, and lack unique molecule identity.
- Use frozen [Qwen prompts and BioMedBERT names](../r3d_v1_molecular_resonance/extract_r3d_v1_1_language_manifolds.py)
  and [ZeroNN atlases](../../atlases/ATLAS_ABI_v2.md). Use leading-space
  GPT-2 and SIF a=0.0001 on names as in the [text study](../exp_zero_nn_scaling_laws.py).
  Independently normalize each spectral half at the requested width before
  pooling. Keep the 512D Capital chart whole. Compare Gaussian unit codes
  sharing the same token IDs and 1B weights (one fixed seed). Pool each
  [masked ChEMBL mechanism](mechanisms.py) separately then normalize
  the mean. These are curated labels. Canonical-name masking can also
  erase receptor substrings and leave aliases. Different corpus mixtures
  preclude a pure token-count conclusion from 20M versus 1B.
- Evaluate direct structure→model, structure→ZeroNN and the composed
  structure→ZeroNN 1B spectral→model path with identical paired anchors
  and shared intermediate frames. The composed predictor never reads the
  held-out name. Text→model is a separate positive control that sees it.
  No weight updates, injections, generation or new inference.
- Compare fixed Capital at matched available pairs. At 768 structures
  include sparse and dense similarity profiles, spelling, historical
  Lohe γ=10 (fixed 350 and 200 steps to remove cross-query stopping),
  historical Nyström and text-only controls. At D=256 include additional
  atlas widths, scrambled BioMedBERT and a single training-pair shuffle.
  Keep every outcome. No unique semantic transfer claim from beating a
  random shuffle, no adaptive advantage without beating frozen controls,
  no attribution to the corpus from a result reproduced with random tokens.
