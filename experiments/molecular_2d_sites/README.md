# M2D-I2 · Where can drug identity enter a frozen language model?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Moving an actual drug name's hidden states
into an anonymous prompt preserved the model's ability to
pair drugs with their archived mechanism phrases. The best calibration
site covered the full name one quarter of the way through the network.
The final colon became informative much later. Which position we patch
matters when we ask if a molecule can steer a model.

**PRELIMINARY / EXPLORATORY** · At this working site the live 2D
projection still failed to steer mechanism preferences reliably. A
separate post hoc analysis found a small bias toward the correct
native name state. ECFP4 did at least as well on that comparison.
The result narrows the question to what the mapping preserves and what
the downstream decoder can use.

[Explore positions and outcomes](../../results/molecular_2d_sites/sites.html)
· [Locked design](PROTOCOL.md) · [Independent checks](REVIEW.md)
· [Proofs](lean/README.md) · [Replay](REPLAY.md)
· [Checksums](../../results/molecular_2d_sites/receipts.sha256)

## What a swap measures

**PRELIMINARY / EXPLORATORY** · Each pair has two structurally distinct
drugs from the same broad class and two different archived phrases.
We right-align the name in six tokens. The host has the same six positions
filled with spaces and a final unknown token. The question and candidate
answers stay fixed as we change the donor. A native intervention takes
residuals from the actual named prompt. The molecular intervention predicts
those residuals using just 2D structure at query time.

For each donor we score both supplied answers, using the mean log
probability of the answer tokens. An assignment win means that changing
the donor moved the model toward its matching answer relative to the
other answer. A correct flip is harder. Each donor must make its own
answer the winner. A reverse flip makes both favor the wrong answer.
Identical patches tie and earn half credit. The experiment tests these
two supplied continuations. It cannot establish discovery of a mechanism,
free generation or a geometric isomorphism.

## Calibrate, then freeze the location

**PRELIMINARY / EXPLORATORY** · On 59 calibration pairs the early full
span scored 82.49% on mechanisms. Moving only the last name token at
the same depth scored 80.23%. Moving the final colon scored 53.39% at
one quarter, 57.34% halfway and 77.12% three quarters through the network.
The intact prompt scored 81.36%. These numbers selected the site.
[All nine comparisons](../../results/molecular_2d_sites/raw/calibration/scores.json)
use the same anonymous host and answer positions. The matched colon is
a different condition from [I1](../molecular_2d_intervention/README.md),
which used a shorter anonymous prompt.

**PRELIMINARY / EXPLORATORY** · On 60 validation pairs with no structure
groups or mechanism phrases shared with calibration, the selected site
cleared the required half-lift margin by 15.28 percentage points
[11.11, 19.17]. The 95% intervals below resample pairs, keeping all three
models together. Flip counts pool 180 model–pair observations.

| Mechanism comparison | Assignment | 95% interval | Correct / reverse flips |
| --- | ---: | ---: | ---: |
| Early full span | 79.44% | 72.78–85.56% | 31 / 1 |
| Early final name token | 77.78% | 70.56–84.44% | 26 / 1 |
| Late final colon | 72.78% | 64.44–80.56% | 15 / 0 |
| Intact named prompt | 78.33% | 71.67–85.00% | 29 / 2 |
| Shared patch or no patch | 50.00% | 50.00–50.00% | 0 / 0 |

**PRELIMINARY / EXPLORATORY** · The early span worked in each recipient,
with 65.00% in SmolLM2 360M and 86.67% in each of Qwen2.5 1.5B and
Gemma 2 2B. Its paired advantage over the final name token was +1.67
points [−3.33, +6.67] and over the late colon +6.67 [0.00, +13.33].
The data support a usable site. They do not establish a uniquely best
site. In the [secondary name task](../../results/molecular_2d_sites/raw/validation/scores.json)
the selected native patch scored 100% with 179 correct and zero reverse
flips. A native patch transports states already exposed to the name.

## Transfer to 27 other same-class pairs

**PRELIMINARY / EXPLORATORY · Native pass, molecular hold** · Replacing
the early span with genuine states again worked. With 27 different pairs,
those states gave 76.54% mechanism assignment. Using the real state after
compression and reconstruction in the same 256D target space gave 65.43%.
The live 2D prediction scored 45.68%, exactly the shuffled training score.
A usable intervention site was necessary for this test. It was insufficient
to deliver molecule-specific mechanism steering.

**PRELIMINARY / EXPLORATORY** · Each row below uses the same 81 comparisons.
The first two scores are relative preferences for two supplied answers.
The third is a separate post hoc description of the **input** patch,
computed before the upper layers of the decoder. The interventions use
the identical selected site and a single mapping budget for the six
positions together. The direct fit and both two-leg bridges use held-out
structure only. Fitting uses 768 named reference prompts.

| Donor | Mechanism | Name | Native-state pairing, post hoc | Mechanism flips + / − |
| --- | ---: | ---: | ---: | ---: |
| Live 2D | 45.68% | 62.96% | 71.60% | 8 / 6 |
| Fixed edges | 41.98% | 59.26% | 69.14% | 9 / 5 |
| ECFP4 | 46.91% | 71.60% | 77.78% | 9 / 5 |
| Live → ZeroNN | 56.79% | 66.67% | 70.37% | 7 / 2 |
| Live → Gaussian codes | 49.38% | 61.73% | 74.07% | 8 / 2 |
| Shuffled fit | 45.68% | 50.62% | 54.32% | 5 / 6 |
| Unrelated donor | 48.15% | 60.49% | 54.32% | 4 / 6 |
| Shared class mean | 50.00% | 50.00% | 50.00% | 0 / 0 |
| Actual name → ZeroNN | 51.85% | 92.59% | 98.77% | 7 / 6 |
| Reconstructed native | 65.43% | 100.00% | 100.00% | 16 / 1 |
| Native | 76.54% | 100.00% | 100.00% | 18 / 0 |
| Intact named prompt | 70.37% | 100.00% | — | 21 / 0 |

**PRELIMINARY / EXPLORATORY** · The [locked tests](../../results/molecular_2d_sites/raw/transfer/scores.json)
place the live mechanism score in a 32.10–59.26% descriptive interval.
All four paired live-control intervals include zero. The ZeroNN bridge
scored 56.79% [44.44, 69.14] and its difference from a matched random
dictionary was +7.41 points [−2.47, +16.05]. No direct, incremental
CLR or atlas-specific advantage is established. Shared states and the
unpatched host tied throughout.

**PRELIMINARY / EXPLORATORY** · Name scores are secondary. The live
patch gave 10 correct and four reverse flips, exactly the counts from
unrelated donors. The difference in assignment against unrelated donors
was +2.47 points [−14.81, +19.75]. ECFP4 gave 19 correct and three
reverse flips. That observation needs an independent test with controls
matched to the fingerprint route. There is no evidence here for free
name generation.

## Before the model answers

**PRELIMINARY / EXPLORATORY · Post hoc** · After observing the locked
outcomes we asked whether swapping the two predicted patches would
improve their match to the actual named states. Compare the direction
between the two predictions to the direction between the two actual
states. A positive cosine favors the correct pairing. A tiny positive
cosine gets the same assignment credit as perfect alignment. The span
lies before the question and both tasks' named state files are identical
within each model, so this diagnostic is counted once.

**PRELIMINARY / EXPLORATORY** · The live projection pointed the right
way on 58 of 81 model–pair observations (71.60%, pair interval
60.49–82.72%). Its mean cosine was just 0.03954 [0.01983, 0.06097].
This small bias can support above-chance matching without recovering
the original direction faithfully. Among comparisons with equal token
lengths the count was 26 of 37. Only four pairs had equal lengths in
all three tokenizers. The [per-pair values](../../results/molecular_2d_sites/directions.json)
are available for all patches. The fingerprint and Gaussian bridge scores
rule out treating this as a distinctive success of live dynamics or
corpus context. A fresh design should match tokenization, shared name
fragments and stem families before scoring.

**PROVEN (Lean 4)** · [Assignment margin](../molecular_2d_geometry/lean/Readout.lean)
identifies the matched-minus-swapped dot product sum with the inner
product of the two differences. The [nine new declarations](lean/README.md)
cover residual substitution and retention of a fraction of the named
prompt's gain above chance. These theorems make no empirical predictions.

## Limits and provenance

**PRELIMINARY / EXPLORATORY** · The calibration and validation panels
reuse I1's pairs. Validation has 27 pairs in one class. Class balancing
gives 76.45% for the selected validation patch and 49.69% for direct
molecular transfer on the separate 27-pair panel. Transfer uses 54
additional structure groups across 18 classes with maximum ECFP4
similarity 0.380 to the mapping references. Only one pair passes both
old distance checks against the much larger bath. Of 47 distinct
mechanism phrases, 26 also occur on the native panels. This is a
development study. Small panels, repeated phrases, name morphology and
shared training references limit generalization. No fresh-scaffold
confirmation or claim of chemical activity follows.

Preparation `12ebd70` and scoring `c737be7` were locked locally. The
[review](REVIEW.md) separates pre-run checks, independent primary
recomputation and the later direction check.

**PRELIMINARY / EXPLORATORY · Follow-up** · [I3](../molecular_2d_names/README.md)
held the I2 site and map references fixed. The earlier direction bias
did not repeat on 18 pairs matched for token counts, stem hits and shared
fragments. The new donor inventory differs in class and chemical coverage.
