# M2D-I1 · Can a 2D structure steer a frozen model within a drug class?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HOLD** · A frozen model usually shifted
toward the right archived mechanism when we changed the name in the prompt.
Replacing just the last prompt state with the state from that same named
prompt preserved far less of this ability. Predicting the replacement from
the 2D molecule brought the score to chance. These tests leave open how
much detail was lost in the projection and how much in the choice of site.

**PRELIMINARY / EXPLORATORY** · On the three models, the full named prompt
favored the correct assignment 80.11% of the time. The model's own named
state scored 57.70%. The live 2D patch scored 49.16% with a descriptive
95% interval of 43.70–54.62%. It gave both members their own winning answer
in only two of 357 model–pair comparisons. One went the opposite way.
A detour through the ZeroNN atlas did not improve on a random token code.

[Compare routes and inspect any pair](../../results/molecular_2d_intervention/intervention.html)
· [Protocol](PROTOCOL.md) · [Review](REVIEW.md) · [Lean](lean/README.md)
· [Scores](../../results/molecular_2d_intervention/summary.json)
· [Digests](../../results/molecular_2d_intervention/receipts.sha256) · [Replay](REPLAY.md)

## What changed from the original intervention?

**MEASURED (Audited)** · [E7c](../zero_nn_e7_frontier/README.md) measured
whether generated text changed to the donor's broad drug class. A class
centroid did better there. The old benchmark remains a distinct result.

**PRELIMINARY / EXPLORATORY** · Here both drugs have the same broad class.
Every pair comes with two distinct archived mechanism phrases. Only the
molecular structure changes between the two live patches. The host always
reads `Drug: unknown` followed by a newline and `Mechanism of action:`.
We score both supplied continuations under each patch. The first word of
the answer is predicted from the patched colon, and later words are scored
given the preceding answer tokens. We never select pairs for baseline
model knowledge. The task asks which donor fits each phrase. It does not
establish that either phrase is unique to one drug or that a model can
generate the phrase from scratch.

**PRELIMINARY / EXPLORATORY** · The live input is a 512D insertion into the
same budget-limited 100,000-structure bath used in earlier studies. The
query's 25 edges evolve under CLR for eight steps, with 31.88% relative
edge motion. Anchor positions stay fixed during each insertion. No physical
neural network, name or class enters this step. Each cross-fitted map
uses 768 **named** training prompts to learn how to place the donor into
the recipient. PCA and orthogonal alignment retain 256 coordinates. The
two-stage routes go through either the 1,024D, 9.2B-token ZeroNN atlas or
a Gaussian code for the same name tokens. Only privileged controls see the
held-out name or class. The full named prompt changes multiple inputs,
including token context and positions. Its advantage cannot be assigned
to any one specific component.

## Primary mechanism comparison

**PRELIMINARY / EXPLORATORY** · Each row is a mean over 119 pairs with
three fixed recipients weighted equally. Percentages count *relative*
shifts, with half credit for ties. The last column counts actual changes
of the winning answer, correct then reversed, across 357 observations.
All percentages are descriptive. The last three controls get the real name.

| Route | SmolLM2 360M | Qwen2.5 1.5B | Gemma 2 2B | Mean | Flips + / − |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live 2D | 43.70 | 50.42 | 53.36 | 49.16 | 2 / 1 |
| Fixed edges | 48.32 | 56.72 | 43.28 | 49.44 | 2 / 0 |
| ECFP4 | 45.80 | 55.04 | 52.52 | 51.12 | 3 / 2 |
| 2D → ZeroNN | 52.52 | 52.10 | 44.12 | 49.58 | 2 / 0 |
| 2D → random token code | 52.52 | 56.30 | 47.06 | 51.96 | 0 / 2 |
| Shuffled training | 49.58 | 47.48 | 47.06 | 48.04 | 1 / 2 |
| Unrelated donor | 46.22 | 45.38 | 46.22 | 45.94 | 0 / 2 |
| Shared class centroid | 50.00 | 50.00 | 50.00 | 50.00 | 0 / 0 |
| No intervention | 50.00 | 50.00 | 50.00 | 50.00 | 0 / 0 |
| Actual name → ZeroNN | 47.48 | 53.78 | 51.26 | 50.84 | 1 / 0 |
| Actual named state | 50.42 | 61.76 | 60.92 | 57.70 | 1 / 0 |
| Full named prompt | 68.07 | 84.03 | 88.24 | 80.11 | 55 / 2 |

**PRELIMINARY / EXPLORATORY** · The named-state control cleared calibration
(52.38–63.03%). The live route failed the primary screen. Its paired
differences in percentage points were +1.12 [−6.72, +8.68] against a
shuffled fit, +3.22 [−4.34, +11.20] against unrelated donors, −0.28
[−6.72, +6.44] against fixed edges and −1.96 [−8.68, +4.76] against ECFP4.
ZeroNN minus matched random token code was −2.38 [−8.68, +3.92]. One
fixed random draw cannot establish equivalence. Each interval resamples
pairs with all arms and models together 10,000 times, conditional on the
fits and randomizations.

**PROVEN (Lean 4)** · [Eight lemmas](lean/README.md) describe the contrast
and swap credit. Donor-only or answer-only additive effects cancel. A
shared patch must tie under deterministic scoring. Both shared controls
tied on every observed pair, an empirical implementation check.

## Boundaries

**PRELIMINARY / EXPLORATORY** · The development panel includes 238
different structure groups across 24 classes, with only 136 distinct
mechanism phrases. The largest class contributes 30 pairs. Training sets
overlap between folds. Connectivity is disjoint from the bath but related
structures remain. Only 27 pairs avoid both anchor scaffold overlap and
anchor ECFP4 similarity ≥0.40, of which 26 are in fold zero. Seven pairs
have two strict members under the old generic-scaffold and name-stem rule.
A fresh scaffold test remains necessary.

**PRELIMINARY / EXPLORATORY** · Weighting classes equally gave live 2D
47.70% on mechanisms. The 27 distant pairs gave 56.79% and the seven
strict pairs gave 33.33%. Fold zero alone scored 56.41%. The concentration
of distant pairs in this fold prevents interpreting the higher subset
score as a benefit of greater chemical distance.

## Secondary name task

**PRELIMINARY / EXPLORATORY** · Under `Drug name:`, live assignment was
48.46% [43.42, 53.50], the fixed control 51.82% and the ZeroNN bridge
52.38%. ECFP4 and the Gaussian bridge each scored 55.74%, with respectively
one and two correct preference flips. The latter also reversed four times.
These secondary comparisons span multiple routes and cannot rescue the
mechanism result. Moving the actual named state reached 70.03%, with only
two correct flips. The intact prompt exposes the answer for copying and
reached 100% assignment. See the [full comparison](../../results/molecular_2d_intervention/summary.json)
for every recipient and subset.

## Follow-up intervention

**PRELIMINARY / EXPLORATORY** · [M2D-I2](../molecular_2d_sites/README.md)
validated the early name span on 60 separate pairs, then tested the
molecular maps on 27 other pairs. Native states worked at that site.
The live 2D mechanism assignment remained near chance.

**Original hypothesis · HYPOTHESIS** · Calibrate subject-token, final-colon and matched-span
replacement with actual states on a separate split. Only carry a site
forward if it preserves useful information with the same token positions
and the same anonymous host. Then freeze it and test the molecular
projections on untouched pairs. [M2D-I2](../../docs/MOLECULAR_2D_ROADMAP.md#m2d-i2--where-can-identity-enter-the-recipient)
keeps this separate from the fresh-cohort representation study.

**PRELIMINARY / EXPLORATORY** · Local locks are `ff26cfa` for preparation
and `47fec62` for scoring. The [review](REVIEW.md) includes independent
recomputation. See [replay](REPLAY.md) for the archived inputs and software
environment.
