# The same information can sound quiet or loud

Can we use examples we already have to fill a gap in a map? In this puzzle the answer was yes. Whenever a group was known to be genuine, a comparison at two members determined the comparison at the third. This let the reader finish every new map. Asking about a different group then settled the prediction, even when the governing rule remained unknown.

The surprise came when we turned the decisive question around. “Is this allowed?” and “Is this forbidden?” tell us exactly the same thing once we reverse the reply. Our apparatus connected each question to the rules that said yes. When we changed who said yes, the quietest useful signal became the loudest among the evenly dividing questions. A reader listening only for silence missed it.

Looking for a signal that stood out in either direction worked. Fixed connections did just as well. The next challenge is to discover useful alternatives from the examples when nobody has supplied the list of possible rules.

[Reverse the question and try either reply](../../../results/geometry_of_number/ask_once/comparison.html) · [Original failure](../ask_once/README.md)

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-X3b.** The [locked follow-up](PROTOCOL.md) retained the two-stage instrument, law assignment, goal, optional clue and scoring from [R-X3](../ask_once/PROTOCOL.md). New seeds 104101–104108 expose 1,512 of 3,025 ordinary groups each. The earlier masks 103104 and 103107 were diagnostic only. Both missing readings were repaired on the original inputs. They contribute nothing to the new scores.

### Using the evidence again

**PROVEN (Lean 4) · Conditional.** The [propagation proof](../question_closure_proof/README.md) requires sound starting comparisons and the parity rule for every observed group. For any one column, XOR of two known entries forces the third. Every finite chain of such deductions is sound. Completeness, finding correct landmarks and implementing the rule are separate questions.

**PRELIMINARY / EXPLORATORY · Primary gate passed.** The path reader left 27, 16, 29, 26, 16, 12, 8 and 15 entries undetermined in seed order. It abstained on all 576 attempts under the original complete-map requirement. The [new reader](study.py) filled all 149 in a single synchronous pass using the same observed groups and a supplied parity law. No conflict arose. This comparison measures the value of the added inference rule under a strict refusal policy. A reader willing to use partial maps was not tested.

| Original wording · PRELIMINARY / EXPLORATORY | 4 laws, out of 192 | 2 survivors, out of 384 |
|---|---:|---:|
| Live quietest with propagation | 192 | 384 |
| Frozen quietest with propagation | 192 | 384 |
| Fewest shared positive neighbors | 192 | 384 |
| Exact logical selection | 192 | 384 |
| Even split | 38.4 | 384 |
| Uniform | 16 | 115.2 |
| Most popular or no reply | 0 | 0 |
| Unique world after successful live forecast | 0 | 384 |

**PRELIMINARY / EXPLORATORY.** Every mask passed both original thresholds and pooled coverage improved against the identical-input path reader. There were no errors. Disallowing the complementary question in the four-law setting left zero successful forecasts. Scores average uniform ties, never pool answers within an attempt, and repeat a finite design. The extra clue in the two-survivor setting is shared by every method.

### Reverse the question

**PRELIMINARY / EXPLORATORY · Strong invariance failed.** For each four-law goal we inverted each of the other five evenly dividing questions separately. This rewired one row of the graph, complemented the authoritative reply and exchanged the decoder branches. This is a logical change of sign. No natural language was presented. Across 8 masks × 6 targets × 5 changes, the quietest selection changed on 48 of 240 comparisons. These were the reversals of the decisive question. Each comparison covers all 4 actual laws.

| Reversed wording · PRELIMINARY / EXPLORATORY | Correct out of 960 | Abstained |
|---|---:|---:|
| Quietest live, all eligible | 768 | 192 |
| Quietest live, balanced only | 768 | 192 |
| Quietest frozen or minimum shared count | 768 | 192 |
| Farthest from median, balanced only, live | 960 | 0 |
| Farthest from median, balanced only, frozen | 960 | 0 |
| Exact logical selection | 960 | 0 |
| Uniform among balanced | 192 | 768 |
| Uniform among all eligible | 80 | 880 |
| Most popular | 0 | 960 |

**PRELIMINARY / EXPLORATORY · Alternative gate passed.** Using the same measured amplitudes at time 1/4, taking the greatest absolute distance from the median among the five balanced questions kept the decisive type in every comparison and also settled 192/192 before inversion. Filtering alone failed. Largest discrepancy from step refinement was below 1.54 × 10⁻⁸ across saved states. The [worked illustration](../ask_once/figure.py) uses the first four-law case of seed 104101, relabeling the target supporters A and B. The decisive group moves from about 1.41 to 21.60 milliradians as we reverse its question. The other four balanced groups are near 12.07 then 11.51.

**PROVEN (Lean 4) · Conditional.** If m laws accept both the target and a candidate, reversing the candidate changes m to 2 − m in this family. For balanced alternatives the invariant |m − 1| distinguishes a decisive split. An always-yes group also scores 1 and supplies no information, so the balance restriction matters. [Proof and counterexample](../question_closure_proof/README.md). The [acceleration result](../question_proof/README.md) concerns the initial instant. A finite-time phase ranking is a measurement.

**HYPOTHESIS · Next test.** Hide the list of laws. From a declared finite rule class, enumerate only possibilities compatible with the observations. Measure whether the generated questions separate rivals on a specified target, including when no question can settle it. Compare with exact logical separation, random and frozen measurements, charging for the same number of reliable replies. This puzzle supplies neither evidence for spontaneous curiosity nor an adaptive accuracy advantage.

### Reproduce

[Protocol](PROTOCOL.md) · [Pre-run reviews](REVIEW.md) · [Raw record and scores](../../../results/geometry_of_number/ask_closure/run/report.json) · [Independent audit](POST_RUN_REVIEW.md) · [Replay and data dictionary](REPLAY.md) · [Checksums](../../../results/geometry_of_number/ask_closure/SHA256SUMS)

- Source lock `60eb4157e0dd4253183fb631c9472d2570d51124`, data `703c7f7f1dce453a59072ac843af41622569598b`
- Pre-run bundle SHA-256 `1fa2d2b06cf9e6ad8f33ec3962555d2a6da5adf31e1379fa2a76e67ef2c1250e`
- Run manifest SHA-256 `d224e17f248a783b46013b53c742696b6f289684eff52fbf48ea62d13f51295c`
- Report SHA-256 `6414dd3583481e13105511b8b6e03c8150b0463ec3b60943227003e9feaec04e`
