# I5L · Can the same molecular map carry two physical properties?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Similar molecular structures tend to receive similar ZeroNN descriptions even when we hold one property close and look at the other. But knowing which molecules belong together is different from knowing which one melts at a higher temperature. A supervised map matched all **13 hydration pairs** to new wording and just **7 of 20 melting pairs**. Two numerical ranks gave **12/13 and 16/20** on the same molecular inputs. The evidence supports a coarse correspondence. It leaves a common rotation and any advantage specific to language unresolved.

[Explore the comparisons](../../results/molecular_2d_hydration_multi/comparison.html) · [Locked protocol](PROTOCOL.md) · [Independent checks](REVIEW.md) · [Replay and sources](REPLAY.md) · [Primary results](../../results/molecular_2d_hydration_multi/scores/report.json) · [SHA-256 receipts](../../results/molecular_2d_hydration_multi/receipts.sha256)

## A second measurement on the same structure

**PRELIMINARY / EXPLORATORY** · [I5K](../molecular_2d_hydration_language/README.md) raised a simple objection. If every answer lies along a single hydration scale, numerical order might explain most of the transfer. We joined separate [curated melting measurements](https://doi.org/10.6084/m9.figshare.1031638.v1) to [hydration data](REPLAY.md#measurements-and-attribution) by full molecular identity. For each molecule one short description gives **both** bands. Three bands per property give nine possible combinations. No name appears in any prompt. The molecular coordinates use 2D fingerprints and descriptors, including empirical chemical features. No text or measured target value enters those coordinates.

| Test · PRELIMINARY / EXPLORATORY | Held property | Median difference in the other property | Pairs |
|---|---|---:|---:|
| Which melts higher? | Same hydration band, within 0.50 kcal/mol | 100.25 °C | 20 |
| Which hydrates more favorably? | Same melting band, within 7 °C | 4.21 kcal/mol | 13 |

**PRELIMINARY / EXPLORATORY** · Each test uses fresh molecules after excluding 113,802 earlier structure keys. Pairs within a test are disjoint. The panels share 17 molecules, giving 49 distinct test structures. Their measurements come from compilations and may share underlying sources. Differences describe reported values and do not eliminate measurement error. We held out exact structures, though 28/40 and 21/26 respectively have a fingerprint similarity of at least 0.40 to some unlabeled bath anchor. The study establishes no claim of chemical novelty.

## 1 · Do the neighborhoods agree before fitting anything?

**PRELIMINARY / EXPLORATORY** · Yes, on both panels. We compared the 512D query after eight updates of its 25 couplings on a 100,000-structure bath with the [standalone 1,024D ZeroNN atlas](../../atlases/partial_9b2_window5/README.md) built from 9.2B tokens. This comparison uses no LLM, alignment examples or fitted rotation. Centered kernel alignment (CKA) compares two similarity matrices within the held bands. The measurements determine which description belongs to each structure. We swapped those assignments within pairs 999 times.

| Conditional agreement · PRELIMINARY / EXPLORATORY | Melting | Hydration |
|---|---:|---:|
| ZeroNN CKA | 0.27085 | 0.32041 |
| Mean after swapping test partners | 0.03852 | 0.02256 |
| Upper swap tail | 0.026 | 0.003 |
| Gaussian token dictionaries, mean CKA | 0.31313 | 0.32584 |
| Same cell ID only | 0.32488 | 0.32756 |
| ZeroNN after subtracting band equality and order | 0.00066 | 0.00028 |
| Adjusted upper swap tail | 0.037 | 0.460 |

**PRELIMINARY / EXPLORATORY** · Random token codes preserve repeated descriptions and reproduce the large raw scores. Removing equality and linear order separately within each held band leaves a tiny melting component that passes the locked screen. The reverse component fails. These are signed contributions on the original scale, with little room left after adjustment to just three levels. Random dictionaries left a larger melting component (0.00303, tail 0.062). The two tails do not test a difference between dictionaries. We have no evidence here of a consistent language-specific geometry beyond the supplied categories.

## 2 · Can the map tell which molecule gets which description?

**PRELIMINARY / EXPLORATORY** · We paired 120 earlier FreeSolv structures with descriptions. A single partial rotation per fitting wording saw both properties through 28 melting and 32 hydration pairs. We then asked it to assign two supplied descriptions to two fresh structures. The three evaluation wordings use different distinguishing tokens from the three fitting wordings under both tokenizers. We average the nine signed margins before taking a decision. Qwen is a separate frozen recipient. No model generates words or receives an intervention here.

| Target for the adaptive molecular chart · PRELIMINARY / EXPLORATORY | Melting / 20 | Hydration / 13 | Equal-task accuracy |
|---|---:|---:|---:|
| ZeroNN | 7 | 13 | 67.50% |
| Qwen2.5-7B, block seven | 12 | 12 | 76.15% |
| Two numerical ranks | 16 | 12 | 86.15% |
| One scalar encoding both bands | 15 | 11 | 79.81% |
| Separate category IDs | 11 | 12 | 73.65% |
| Joint cell ID | 13 | 10 | 70.96% |
| Weighted token counts | 12 | 3 | 41.54% |

**PRELIMINARY / EXPLORATORY** · ZeroNN passed the hydration assignment screen (reference-swap margin tail 0.001). It beat both random dictionaries on hydration but improved by just one decision over two ranks (paired accuracy tail 0.386). It missed melting (margin tail 0.425). Qwen also passed only hydration (0.017, melting 0.141). Even the two-rank melting result had margin tail 0.053. Fixed molecular edges gave ZeroNN 11/20 and 13/13. The experiment establishes neither an advantage for adaptive edges nor added value over the numerical controls.

**PRELIMINARY / EXPLORATORY** · The mass shortcut is substantial. Choosing the heavier molecule as the higher-melting one gets **19/20** right. On the lone contrary pair (rows 158 and 161), ZeroNN and Qwen both miss and the two ranks succeed. Across all six eligible contrary comparisons, ZeroNN gets one right, Qwen two and the two ranks five. These six comparisons overlap one another and the locked test. Only four disjoint reversals were possible. This is a diagnostic, with too few pairs to separate size from finer structure reliably.

## 3 · How much did the wording matter?

**PRELIMINARY / EXPLORATORY · post hoc** · With the molecular map held fixed, ZeroNN got 11/20 melting assignments using the original wording, 9/20 crossing between fitting wordings and 7/20 on unseen phrasing. Hydration went 11/13, 12/13 and 13/13. In language alone the mean cosine between the corresponding phrase differences across fitting and unseen wordings was 0.045 for melting and 0.089 for hydration. The wording is one source of variation. Even reusing the original words left melting near chance. [Separate diagnostic](../../results/molecular_2d_hydration_multi/wording/report.json)

**PROVEN (Lean 4)** · [Five results](lean/README.md) characterize cancellation in additive tables and the 75% equal-task ceiling for a target encoding only one specified band. Encoding both bands as a single scalar escapes the premise. Its observed 79.81% illustrates why beating 75% cannot prove that a second geometric dimension is necessary.

**HYPOTHESIS** · The next informative test would use a larger panel deliberately balanced for mass order, with enough disjoint reversals in each held band. Freeze wording on a separate text-only calibration set. Compare a scalar encoding both bands, two ranks, the molecular chart and direct size controls on fresh pairs. Require success on both mass directions before attributing any advantage to finer geometry.
