# I5O · Do molecules and words agree on differences inside a property band?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · The two clearest signals belong to different properties. ZeroNN recognized which temperatures were closer when we printed the melting points. The 2D molecular chart tracked differences in hydration free energy, mostly in one group of 12 molecules. **Neither property showed all three links between structure, measurement and language.**

**PRELIMINARY / EXPLORATORY** · The most informative control was to remove every word identifying the property and unit. ZeroNN still picked the nearer temperature **71.2%** of the time, compared with **71.5%** from the full sentence. A large part of that result is available from the printed number alone. The language side was given the answer in numerical form. We measured the distances between representations of those answers.

[Interactive comparison](../../results/molecular_2d_hydration_continuous/comparison.html) · [Protocol](PROTOCOL.md) · [Primary scores](../../results/molecular_2d_hydration_continuous/scores/report.json) · [Post hoc control](../../results/molecular_2d_hydration_continuous/bare/report.json) · [Review](REVIEW.md) · [Replay and attribution](REPLAY.md) · [Checksums](../../results/molecular_2d_hydration_continuous/receipts.sha256)

## Before fitting a rotation

**PRELIMINARY / EXPLORATORY** · [I5N](../molecular_2d_hydration_split/README.md) left open whether three categories had hidden a finer relationship. Here we compared molecules that already shared **both** the melting and hydration categories. A category-only representation ties every comparison. Each measurement entered as a continuous value, retaining magnitude. The three comparisons used no reference pairs, fitted alignment or LLM.

- **Structure** used the same 512-dimensional molecular coordinates as I5M. Each query adapted 25 couplings for eight steps in a bath of 100,000 unlabeled structures. The query sees neither names nor measured targets. Frozen edges are a baseline control.
- **Measurement** used the archived numerical value. Direct and indirect refer to the source of the Henry data used to derive hydration free energy. The melting values come from the paired melting archive.
- **Language** used the standalone 1,024-dimensional ZeroNN atlas built from 9.2 billion tokens. We encoded a separate statement for each value, such as “The melting point is 25.00 degrees Celsius.” Four scores receive equal weight, using digits and English words in both native and converted units. The encoder pools weighted tokens and discards word order.

**PRELIMINARY / EXPLORATORY** · Of 50 unique direct structures reused from I5M, 47 belonged to groups of at least four. Each entry below gives centered kernel alignment (CKA) followed by its upper tail under 999 within-group reassignments. Larger positive alignment means more similar patterns of pairwise distances. Negative values are possible after removing each molecule's average contribution. The primary test required a positive screen on all six entries. Only two passed individually. These exploratory tails have no familywise interpretation.

| Direct group · PRELIMINARY / EXPLORATORY | Melting point | Hydration free energy |
|---|---:|---:|
| Structure ↔ measurement | 0.1213 (0.119) | **0.2721 (0.024)** |
| ZeroNN statement ↔ measurement | **0.3271 (0.001)** | 0.0745 (0.103) |
| Structure ↔ ZeroNN statement | 0.0508 (0.209) | −0.0087 (0.550) |

## What the controls explain

**PRELIMINARY / EXPLORATORY · Melting point** · ZeroNN's agreement with the measured temperatures exceeded weighted counts (0.0695), Gaussian dictionaries (0.0693) and frequency-matched token permutations (0.0729). Each paired tail was 0.001. Agreement depended strongly on format. Digits gave 0.4896 in Celsius and 0.6853 in kelvin. Number words gave 0.0797 and 0.0538. The two unit systems describe the same physical gaps. Their token patterns differ.

**PRELIMINARY / EXPLORATORY · Post hoc control** · After inspecting the primary results, we encoded just the numbers in the same four formats. Agreement with melting remained 0.3113. The full sentence added 0.0158 (paired tail 0.231). For hydration, the full sentence added 0.0495 (tail 0.023) to a weak 0.0249. A fixed phrase can alter geometry because we normalize each sum. This control cannot isolate a semantic effect of the added words.

| Which neighbor has the closer measured value? · PRELIMINARY / EXPLORATORY | Melting | Hydration |
|---|---:|---:|
| Band alone, ties | 50.0% | 50.0% |
| 2D molecular chart | 46.9% | 55.5% |
| Molecular mass | 57.0% | 55.7% |
| Weighted token counts | 52.3% | 52.0% |
| ZeroNN, number alone (post hoc) | 71.2% | 53.8% |
| ZeroNN, full statement | 71.5% | 54.0% |

**PRELIMINARY / EXPLORATORY** · Each of the 47 molecules took a turn as the reference for all pairs of neighbors in its group. We averaged within each reference, then across references. The overlapping choices are dependent. This descriptive score measures local ordering, while CKA compares the overall pattern of distances.

**PRELIMINARY / EXPLORATORY · Hydration** · Fixed edges gave 0.2726 against the measured values, mass alone 0.2521 and standardized descriptors 0.3999. The largest group contributed 0.2654 of the adaptive chart's 0.2721. The other six contributed 0.0067 together on the original scale. Projecting out size from structure left 0.2131 (tail 0.033). Projecting out the within-group rank kernel from measurements left 0.0031 (0.462). We have little evidence for precise spacing beyond rank or for an advantage from adaptation here.

**PRELIMINARY / EXPLORATORY · Adjustments** · Removing size from structure and token overlap from language gave a positive secondary melting result of 0.0783 (0.040). After the specified adjustments, the other two melting links were −0.0143 and 0.0122. No adjusted chain passed. Projections can remove real signal, especially in small groups. Within-group shuffles preserve both bands but lose I5M's original pair and mass-order constraints.

## What happened on the other molecules?

| Separate checks · PRELIMINARY / EXPLORATORY | Structure ↔ value | ZeroNN ↔ value | Structure ↔ ZeroNN |
|---|---:|---:|---:|
| Additional direct, melting | 0.1376 | 0.4173 | 0.2352 |
| Additional direct, hydration | 0.0159 | 0.3726 | −0.0236 |
| Indirect, melting | 0.0379 | 0.3340 | 0.0326 |
| Indirect, hydration | 0.0446 | 0.0586 | 0.0211 |

**PRELIMINARY / EXPLORATORY** · Only 12 of the 18 previously screened, unscored direct candidates qualified, in groups of eight and four. Their structure–ZeroNN melting tail was 0.077. The hydration value score nearly matched token counts (0.3673). These data provide a small sensitivity check. A fresh direct replication is still open.

**PRELIMINARY / EXPLORATORY** · The 160 indirect structures had positive structure–ZeroNN melting alignment (tail 0.034). Weighted counts reached 0.0385 and Gaussian dictionaries 0.0383. After controlling size and token overlap, the atlas score was 0.0046 (0.344). These hydration estimates depend on vapor pressure and solubility. We keep them separate from direct measurements.

## What the mathematics rules out

**PROVEN (Lean 4)** · [Five statements](lean/README.md) explain why we retained magnitude and encoded each number independently. A common positive affine unit change preserves the ordering of gaps. Normalizing a scalar difference loses its magnitude. Interpolating along the line between any two distinct vectors automatically reproduces relative squared gaps. These facts concern the construction and give no guarantee about empirical atlas scores.

**HYPOTHESIS** · To test the part of this result that survives without chemical words, hold out numerical ranges and check whether ZeroNN preserves neighboring values across changes of notation, sign and offset. Compare identical physical gaps with and without shared leading digits. If performance follows the digit boundaries, the representation depends on surface form. Any claim about chemistry still needs independent structure–language agreement on a larger direct sample.
