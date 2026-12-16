# I5N · Does each physical property need its own rotation?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Giving hydration its own map corrected four assignments and lost one. Melting gained one and lost one. Both maps fit their reference molecules better, but the average margin favoring the correct assignment fell on both direct tests. The hydration gain was too uncertain to establish that a shared rotation was getting in the way.

[Explore the comparison](../../results/molecular_2d_hydration_split/comparison.html) · [Pair changes](../../results/molecular_2d_hydration_split/scores/switches.csv) · [Report](../../results/molecular_2d_hydration_split/scores/report.json) · [Protocol](PROTOCOL.md) · [Review](REVIEW.md) · [Reproduce](REPLAY.md) · [Checksums](../../results/molecular_2d_hydration_split/receipts.sha256)

## What we held fixed

**PRELIMINARY / EXPLORATORY** · We reused the [I5M](../molecular_2d_hydration_balance/README.md) molecules, their adaptive 2D coordinates, reference-only 32-dimensional projection, calibrated ZeroNN phrases, candidates, mass balance and reference swaps. The shared map used 60 pairs. Each reference contrast varied in exactly one property. The separate maps used the same contrasts once each, with 28 informing melting and 32 informing hydration. Every fitting wording got its own shared or separate partial rotations. We selected the map by which property differed between the two candidate descriptions. The order of the candidates cannot change that choice.

**PRELIMINARY / EXPLORATORY** · The test asks which of two supplied descriptions belongs to which molecule. It uses the standalone 1,024D ZeroNN atlas without an LLM in the primary calculation. It cannot test generation, steering or the existence of a universal rotation. The unfitted neighborhood scores necessarily stay the same. The direct panels contain 50 molecules in total and share 18. This paired reanalysis reuses known test outcomes.

## Direct measurements

| Adaptive 2D → calibrated ZeroNN · PRELIMINARY / EXPLORATORY | Shared | Separate | Corrected | Lost | Paired upper tail |
|---|---:|---:|---:|---:|---:|
| Melting point | 7/16 | 7/16 | 1 | 1 | 0.640 |
| Hydration free energy | 8/18 | 11/18 | 4 | 1 | 0.097 |

**PRELIMINARY / EXPLORATORY** · Where mass predicted the wrong order, hydration improved from 4/9 to 6/9 and melting stayed at 2/8. The two-rank numerical target obtained 12/16 and 10/18 with either fitting rule. For hydration the split language map led the split ranks by just one pair, with an upper tail of 0.397. Neither primary comparison met the locked improvement rule. The tails measure sensitivity to 999 paired reference reassignments. They do not test a null of equal predictive performance.

| What the maps retained · PRELIMINARY / EXPLORATORY | Melting, shared → separate | Hydration, shared → separate |
|---|---:|---:|
| Mean reference alignment | 0.35169 → 0.36307 | 0.38881 → 0.39966 |
| Mean signed test margin | 0.00863 → 0.00491 | 0.00744 → 0.00523 |
| Supported rank, all three fit wordings | 5 → 4 | 5 → 5 |
| Mean length of projected candidate differences | 0.16306 → 0.14905 | 0.23393 → 0.23393 |

**PRELIMINARY / EXPLORATORY** · A positive margin favors the correct assignment. Counting correct signs can improve while mean margin declines. Melting lost one supported direction and retained less of the held-out phrase differences. Hydration retained the same length on average. Separate fitting changes how many examples inform each prediction and can change which language directions the map uses.

## Did the two properties interfere?

**PRELIMINARY / EXPLORATORY** · Two control experiments give little support for this explanation.

1. **Shuffle only the other property.** Keep the full shared map and all queried-property assignments intact. Harm would mean the real shared fit did unusually poorly against these shuffles. Lower tails for accuracy and mean margin were 0.362 and 0.895 for melting, 0.183 and 0.510 for hydration.
2. **Divide the same references at random.** Retain complementary sets of 28 and 32. The actual property split reached 43.75% for melting and 61.11% for hydration. Random splits averaged 55.71% and 53.23%. The accuracy upper tails were 0.941 and 0.256. The hydration gain is compatible with ordinary variation in which pairs inform a fit.

**PROVEN (Lean 4)** · [Four proofs](lean/README.md) show that with a common feasible set and fixed objectives, separate optima can only increase or preserve total fitting score. The gain is zero exactly when a single map can maximize both scores. A counterexample shows that the same training gain can accompany either better or worse test accuracy. These exact statements do not certify the finite-precision fits.

## Other checks

| Calibrated ZeroNN · PRELIMINARY / EXPLORATORY | Melting, shared → separate | Hydration, shared → separate |
|---|---:|---:|
| Direct, also matched by mass gap | 6 → 5 of 10 | 6 → 9 of 14 |
| Indirect estimates | 36 → 35 of 62 | 48 → 47 of 66 |
| Indirect, also matched by mass gap | 34 → 30 of 58 | 45 → 46 of 66 |
| Previously unpaired FreeSolv | 8 → 8 of 10 | 2 → 2 of 2 |

**PRELIMINARY / EXPLORATORY** · All three corrections in the direct hydration mass-gap panel repeated main-panel corrections. Nine of those 14 pairs were identical between panels. The repeated gain provides no independent confirmation. Fixed edges gave the same two direct totals as the adaptive map. With the original wording ZeroNN went from 8 to 7 for melting and 13 to 11 for hydration. Frozen Qwen2.5-7B on that wording went from 11 to 8 and 9 to 8. These patterns do not support replacing the shared fit across the program.

**HYPOTHESIS** · A useful next test would measure how much information the three-level wording discards. Keep the molecular chart fixed, compare continuous physical differences with the banded targets, and evaluate on previously unused direct measurements. Use a language target that encodes magnitude and an explicit numerical comparator before attributing any benefit to language.
