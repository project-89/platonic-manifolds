# M2D-I4 · One molecular donor and two competing names

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HONEST NULL · HOLD** · Keeping the same
molecule in the model changed the interpretation of the earlier spelling
result. In a two-way swap, the name margin was 0.431 nats per token larger
against a rival with no shared fragment. When we kept the donor patch fixed,
the change was only 0.068 [−0.102, +0.245]. Most of the two-way difference
came from the other side of the swap. Neither direct 2D transfer nor transfer
through ZeroNN showed a reliable change in hidden-state or name margin
across these rivals. This leaves the chemical contribution unresolved.

[Inspect each triple](../../results/molecular_2d_triples/triples.html) ·
[Protocol](PROTOCOL.md) · [Selection](../../results/molecular_2d_triples/panel/panel.json) ·
[Raw summary](../../results/molecular_2d_triples/raw/summary.json) ·
[Independent checks](REVIEW.md) · [Lean](lean/README.md) ·
[Replay](REPLAY.md) · [SHA-256](../../results/molecular_2d_triples/receipts.sha256)

## What stayed fixed

**PRELIMINARY / EXPLORATORY** · For example, one molecular patch came
from dicyclomine. Propantheline shares “ine” with dicyclomine, while
mepenzolate shares no three-letter fragment. Their fingerprint
similarities to dicyclomine are 0.138 and 0.143. All three belong to
ATC A03. For each triple we evaluated every patch against every answer
in SmolLM2 360M, Qwen2.5 1.5B and Gemma 2 2B. We averaged the models
within each triple, leaving 21 units for statistical analysis.

The 100,000-anchor 512D manifold, eight living CLR query updates,
768 named references, 256D orthogonal readout, six-token early site
and three model snapshots carried over from I3. Live edge weights moved
by 27.26% in relative norm. Fixed edges serve as a baseline. The ZeroNN
route passes through the 1,024D language atlas using only reference names.
Privileged controls receive the actual test spelling. The direct and
two-leg molecular predictions stayed byte-identical when we reversed
held-out names, language vectors and native states.

## Four tests fixed before inference

**PRELIMINARY / EXPLORATORY** · The margin is the donor's advantage
over the rival. For states it uses cosine similarity after subtracting
the reference mean. For names it uses the gain in teacher-forced mean
log probability relative to the unpatched host, in nats per token.
Positive change means the spelling neighbor competed more strongly.
Intervals are descriptive 95% whole-triple bootstrap percentiles.

| Route and endpoint | Shared fragment | No fragment | Change [95% interval] | Swap p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live 2D · state | 0.04302 | 0.04680 | +0.00378 [−0.01427, +0.02252] | .69795 | 1 |
| 2D → ZeroNN · state | 0.03530 | 0.04578 | +0.01048 [−0.00627, +0.02703] | .24391 | .97562 |
| Live 2D · name | −0.01549 | 0.05214 | +0.06763 [−0.10213, +0.24454] | .46175 | 1 |
| 2D → ZeroNN · name | −0.07746 | −0.02018 | +0.05728 [−0.10327, +0.21397] | .49529 | 1 |

All four intervals include zero. None of the four changes cleared both
the shuffled fit and unrelated donor bounds. The two-sided sign tests
assume conditional symmetry. Matching does not guarantee this. Direct
live outperformed fixed edges on the name change by 0.00881 [−0.02756,
+0.04668] and differed by −0.00126 [−0.00298, +0.00056] for states.
The ZeroNN minus Gaussian bridge changes were −0.00242 [−0.18409,
+0.19442] for names and +0.00688 [−0.00356, +0.01769] for states.
There is no resolved incremental advantage here.

**PRELIMINARY / EXPLORATORY · Diagnostics** · Using only the 20 phase-4
sets gave live changes of +0.00547 for states and +0.08351 for names.
With the tighter 0.025 chemical caliper, 13 sets gave +0.00280 and
−0.01474 respectively. The privileged character-gram route gave a
larger state change of +0.06773 [+0.04328, +0.09343]. The test can pick
up spelling when the input explicitly contains it. The molecular null
does not rule out subtler effects. Only five triples could support the
mechanism endpoint. One has identical rival phrases and contributes
zero change by construction. The live mean was −0.01650 [−0.09744,
+0.03615]. These forced choices cannot validate biological activity.

## Why the earlier swap can mislead

**PROVEN (Lean 4)** · For any one row of answer scores, the donor's own
score cancels from the difference between its two margins. A two-way
swap introduces two additional rows, one for each rival patch.
[Seven checked results](lean/README.md) state these identities and the
extra condition needed to bound the effect of imperfect chemical matching.
They do not establish a property of the trained models.

**PRELIMINARY / EXPLORATORY · Post hoc** · The [name decomposition](../../results/molecular_2d_triples/decomposition.json)
uses gains over the same unpatched host for every row. The live paired
change of +0.43136 [+0.03428, +0.84974] splits into +0.06763 from the
focal row and +0.36373 [+0.02640, +0.74707] from the two changing rival
rows. This split depends on the chosen baseline. It is an arithmetic
attribution, not a causal estimate of spelling. A random-code bridge also
gave a paired change of +0.50205. The normalized state-difference cosine
has additional scale terms. On that original I3 measure, live assignment
was 63.49% for close and 57.14% for distant rivals, a change of −6.35
percentage points [−23.81, +12.70]. The earlier apparent advantage for
distant names did not repeat.

## Did the correct molecule win?

**PRELIMINARY / EXPLORATORY · Post hoc** · [Three-way identification](../../results/molecular_2d_triples/identity.json)
asks a separate question. Which of the three candidates ranked first?
For the designated focal patch, live state matching got 32/63 (50.79%).
The focal drug is selected asymmetrically. Even its shuffled fit got
42.86%. To check that imbalance, let all three drugs take a turn as the
correct answer. This reuses all nine cells per triple without changing
the patch or refitting. It is a descriptive check on the same data.

| Route · all roles | Nearest native state | Largest name gain | Highest raw name score |
| --- | ---: | ---: | ---: |
| Live 2D | 38.10% | 39.68% | 37.04% |
| Live shuffled fit | 31.75% | 33.86% | 32.28% |
| Live unrelated donor | 30.69% | 38.62% | 36.51% |
| Fixed edges | 39.15% | 41.27% | 37.57% |
| ECFP4 | 45.50% | 41.80% | 39.15% |
| 2D → ZeroNN | 40.74% | 35.98% | 35.98% |
| 2D → Gaussian code | 36.51% | 41.80% | 38.62% |
| Actual name → ZeroNN | 88.89% | 69.31% | 51.85% |
| Actual spelling only | 98.41% | 87.83% | 65.61% |
| Native states | 100% | 98.94% | 98.41% |

The all-role uniform reference is one third. The 189 decisions share 21
triples. Live state scores exceeded the shuffled fit by 6.35 points
[−3.70, +17.46] and unrelated donors by 7.41 points [−5.29, +19.05].
For raw name choice the live advantage over unrelated donors was 0.53
points [−6.35, +7.94]. Fingerprint state matching merits a future locked
comparison. No three-way analysis was part of the four-test decision.

## Sampling limits

**PRELIMINARY / EXPLORATORY** · Data from the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about).
The 343 eligible records yielded 21 sets from 12 ATC subgroups. All
63 structural groups differ. Rivals match one another in token counts
and listed stems. The donor can have other lengths or stems. Absolute
differences in similarity to the donor reached 0.04286. Sharing a
three-letter fragment is a coarse spelling measure. ATC and ECFP4
matching leave other chemical differences possible.

No focal–rival comparison repeats I3. There are 18 new focal donors,
but 36 of the 63 drugs appeared in I3 and 13 rival pairs recur. Only two
whole triples are new to I3. Of 63 structures, 62 were unlabeled M2D-01
supplements, 49 have anchor similarity ≥0.40 and 16 share an anchor
scaffold. No exact bath connectivity overlaps. This cohort cannot serve
as independent confirmation.
