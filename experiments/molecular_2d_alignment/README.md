# M2D-L1 · Scaling the rotation from 2D molecules to language

**PRELIMINARY / EXPLORATORY** · 14 December 2026 · Program 4B

## Story Emerging from the Data

We kept the 2D molecular graph and all 768 paired training examples fixed.
When we widened the alignment from 16 to 256 coordinates, the correct
Qwen layer 14 representation appeared in the first ten results twice as
often. Giving the graph more dimensions while keeping the narrow alignment
had no such benefit. The original 16D probe hid much of the transfer.

A second route through a ZeroNN text manifold recovered most of the direct
retrieval score without seeing the query name. But a simpler explanation
remains. Even random vectors assigned consistently to the same word pieces
carried substantial signal. Curated descriptions often reuse target names.
These results establish a useful matching task. They leave the contribution
of language context unresolved.

[Interactive sweep](../../results/molecular_2d_alignment/alignment.html) ·
[Locked protocol](PROTOCOL.md) · [Replay guide](REPLAY.md) ·
[Lean results](lean/README.md) · [R1](REVIEW_R1.md) · [Post-run review](REVIEW_POST.md)

## What was measured

[The first paper](../../papers/the_platonic_manifold/main.tex) varied
language corpus size and text dimension, including retrieval on rich entity
descriptions across five model families. [E7c](../zero_nn_e7_frontier/README.md)
patched hidden states and scored generated drug classes. M2D-01 through
03 investigated class retrieval, with a fixed-width BioMedBERT name probe
in M2D-01. Here **the query is a 2D structure**. Its goal is to retrieve
its own language vector among 202 or 203 held-out drugs. Random ranking
averages 4.95% Top-10 and 0.49% Top-1.

Use 1,011 previously examined ChEMBL structures in 469 connected groups.
Five folds exclude shared connectivity, shared multi-ring scaffolds and
ECFP4 similarity ≥0.40. Single rings and generic frameworks can recur.
All three nested training draws reuse these test queries. Per fold, fit
a p=½ Capital bath on 2D structure similarities, reinsert references
without self edges, then adapt only each query's edges by CLR. Fit a
separate orthogonal Procrustes map using the paired training subset.
The input graph sees no names, text or class labels.

The frozen Qwen2.5-1.5B states come from the last token of “The
pharmacological class of [drug] is”. BioMedBERT receives the bare name.
ZeroNN targets use the same name pooled over GPT-2 tokens. For a composed
prediction, fit a structure-to-ZeroNN rotation A and a ZeroNN-to-model
rotation B with the same intermediate frame and evaluate xAB. Only the
text controls get the held-out name as input. No model was patched or
asked to generate text.

## What changed when we widened the rotation?

**PRELIMINARY / EXPLORATORY** · Top-10 retrieval in percent. N=768
structures, D=256 molecular dimensions and M=768 paired examples throughout.
R changes both the source and target PCA truncation as well as the map.
Comparisons across R measure the complete alignment procedure.

| R | Qwen 10 | Qwen 14 | BioMedBERT | ZeroNN 1B spectral | ZeroNN 1B Capital | Via spectral → Qwen 14 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 15.33 | 15.13 | 14.24 | 11.28 | 11.77 | 13.06 |
| 32 | 18.79 | 19.39 | 15.86 | 13.35 | 13.68 | 16.42 |
| 64 | 23.61 | 23.31 | 20.01 | 14.87 | 15.23 | 21.04 |
| 128 | 27.27 | 28.35 | 21.86 | 18.27 | 16.78 | 25.85 |
| 256 | 30.53 | 31.06 | 22.85 | 19.75 | 19.91 | 28.72 |

At 256D, direct Qwen 14 Top-1 was **7.29%**. Shuffling the training
correspondences once gave 4.42% Top-10 and 0.46% Top-1. The two-step
route lost 2.34 points of Top-10 relative to direct alignment. No
inference about five-model steering follows from these two layers of one
smaller generative model and one biomedical encoder.

## Separating more structures, more pairs and more dimensions

**PRELIMINARY / EXPLORATORY** · Qwen 14 Top-10. Bands are post hoc
2.5–97.5 percentiles from paired resampling of the 469 structure groups,
conditional on existing predictions. No refits or multiplicity correction.
Each row changes just the specified input, so the differences do not add.

| Change | Held fixed | Before → after | Difference in points [band] |
|---|---|---:|---:|
| N 128 → 768 | D=256, M=128, R=64 | 17.97 → 18.36 | +0.40 [−1.65, +2.24] |
| N 768 → 1,280 | D=256, M=768, R=256 | 31.06 → 32.25 | +1.19 [−0.77, +3.19] |
| D 16 → 256 | N=M=768, R=16 | 17.71 → 15.13 | −2.57 [−4.77, −0.36] |
| D 64 → 256 | N=M=768, R=64 | 25.75 → 23.31 | −2.44 [−4.10, −0.93] |
| M 128 → 768 | N=768, D=256, R=64 | 18.36 → 23.31 | +4.95 [+2.83, +7.43] |
| R 16 → 256 | N=M=768, D=256 | 15.13 → 31.06 | +15.92 [+12.74, +19.77] |

**HONEST NULL** for a reliable unpaired-size benefit here. The 1,280
extension changes chemical composition. Increasing M also refits both
PCA bases. Only four of 315 Capital fits reached the stopping tolerance.
The results concern a fixed 400-step budget. Every one of the 362,376
overlapping 16D BioMedBERT pair decisions agreed with M2D-01.

## Did the newer physics or the language corpus help?

**PRELIMINARY / EXPLORATORY** · At N=M=768, D=R=256, the live query
scored 31.06% Top-10 on Qwen 14, frozen Capital 30.86%, historical
Lohe 29.94%, Nyström 29.67%, and the sparse 768-feature profile 29.87%.
The conditional live-minus-fixed band was −0.40 to +0.79 points.
Qwen 10 had a small +0.82 point difference [+0.15, +1.50]. There is
no consistent adaptive advantage across targets. The spelling control,
which has access to the actual name, reached 50.94% on Qwen 14.

**Text width.** Keep R=64 and all 768 paired examples fixed. Widen the 1B
spectral atlas from 64 to 256 to 768 dimensions. Structure → ZeroNN name
Top-10 rose from 11.37% to 13.06% to 14.87%. ZeroNN name → Qwen 14 rose
from 23.34% to 33.04% to 44.97%. Those latter scores use the name.

**Text content.** At R=256 the 1B spectral name → Qwen 14 route reached
57.20%, compared with 59.02% from random unit vectors sharing the token
IDs and weights. The 20M atlas reached 60.17%. The two corpus mixtures
differ. On this word-piece task we have no clear benefit from the 1B
corpus. That leaves open whether richer text would reproduce the original
paper's trend. A direct structure → random-token name score of 22.32%
also exceeded the 1B spectral name score of 19.75%. Different target
geometries change retrieval difficulty.

**Within-class specificity.** The 256D direct map paired structures with
Qwen 14 prompts correctly 75.42% of the time across 5,752 overlapping
same-class, different-group pairs, balanced across 26 classes. This
falls to 49.65% for shuffled training. Spelling alone reached 91.14%.

**Curated language.** Across 910 drugs we recovered 339 distinct sets
of ChEMBL mechanism phrases after excluding missing or unknown text
and masking all cohort names. At R=64 the 256D structure representation
matched 68.97% of the 4,636 eligible within-class pairs to their correct
phrase sets. The same task with random word-piece codes reached 73.66%.
Both preserve repeated terms and target identity. The task does not show
a contribution from corpus semantics. It cannot establish clinical or
biochemical activity.

## What if the candidate vectors never change?

**PRELIMINARY / EXPLORATORY · Post hoc.** We repeated the N=M=768,
D=256 comparison against each complete training-centered target vector.
Each prediction is scored as if lifted from R coordinates back into the
full space. The model targets are now identical at every width. This
also lets us swap the intermediate text atlas for a fixed codebook of
random token directions while scoring against exactly the same model.

| Structure → target · Top-10 | R=16 | R=32 | R=64 | R=128 | R=256 |
|---|---:|---:|---:|---:|---:|
| Qwen 14 | 15.33% | 19.22% | 23.51% | 28.32% | 31.26% |
| ZeroNN spectral → Qwen 14 | 13.58% | 17.34% | 21.07% | 26.01% | 28.49% |
| Random tokens → Qwen 14 | 11.84% | 18.66% | 20.67% | 25.22% | 28.45% |
| Qwen 10 | 14.97% | 18.89% | 23.48% | 27.30% | 30.50% |
| BioMedBERT | 13.45% | 15.76% | 20.15% | 21.89% | 23.05% |
| ZeroNN spectral name | 12.17% | 13.68% | 14.94% | 17.87% | 19.55% |
| ZeroNN Capital name | 12.53% | 13.78% | 15.03% | 17.11% | 19.91% |

Wider maps improved relative ranking. Direct Qwen 14 mean cosine actually
fell from 0.1695 to 0.1149, and Top-1 at 256D was 7.39%. An exact
isometry would make a much stronger prediction. At 256D, the real and
random routes differed by just one Top-10 hit over 3,033 repeated query
decisions. This is a descriptive comparison to one codebook. It does
not establish equivalence. [R2 review](REVIEW_R2.md) ·
[Full-space scores](../../results/molecular_2d_alignment/full.json)

## Next test · HYPOTHESIS

Keep the same language target fixed while changing the molecular model.
Independently vary source width, alignment width and paired anchors.
Use a held-out language source and alternative phrasings without shared
aliases or target strings, plus word-piece, lexical and class controls.
Retain a **common** frozen recipient, repeat random codebooks and test
rich context in the intermediate atlas. Include disjoint
new structural families, refit uncertainty, and the original five LLMs
before claiming generalization. [Roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)

[All 1,660 scores per draw and pooled](../../results/molecular_2d_alignment/summary.json) ·
[Post hoc sensitivity](../../results/molecular_2d_alignment/diagnostics.json) ·
[SHA-256 manifest](../../results/molecular_2d_alignment/receipts.sha256)
