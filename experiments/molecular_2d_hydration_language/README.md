# I5K · What do molecules and the ZeroNN language atlas share?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · There is measurable neighborhood agreement before any rotation. Similar 2D molecules tend to receive similar hydration descriptions in the standalone 1,024D ZeroNN atlas. Most of that small agreement tracks which molecules share an energy band. What remains after accounting for band and order varies across the two panels.

**PRELIMINARY / EXPLORATORY** · With a supervised map, ordinary molecular descriptors assigned four newly written scales of hydration correctly on **32 of 39** pairs in ZeroNN, matching Qwen's raw count. Both beat two random dictionary controls. An ordered scalar with no text got **31 of 39** right. Neither language recipient demonstrated a reliable improvement over order alone. The high score also depends on the molecular input. Substituting the adaptive molecular chart for descriptors gave ZeroNN **23 of 39** in a separate follow-up.

[Interactive comparison](../../results/molecular_2d_hydration_language/comparison.html) · [Protocol](PROTOCOL.md) · [Independent checks](REVIEW.md) · [Reproduce](REPLAY.md) · [Results](../../results/molecular_2d_hydration_language/scores/report.json) · [Checksums](../../results/molecular_2d_hydration_language/receipts.sha256)

## First question · Do neighborhoods agree without a map?

**PRELIMINARY / EXPLORATORY** · We compared the similarity between every pair of 512D molecular queries with the similarity between the corresponding ZeroNN descriptions. No alignment examples, fitted rotation or LLM entered the comparison. The molecular queries had adapted their 25 couplings over eight steps on the earlier 100,000-structure bath. Each of four new wording families supplies one phrase for each of four favorable energy bands. Many molecules share a phrase. This is a comparison of physical-property neighborhoods at a coarse resolution.

| Adaptive 2D ↔ ZeroNN · PRELIMINARY / EXPLORATORY | I5J, 78 molecules | I5I, 86 molecules |
|---|---:|---:|
| Raw CKA | 0.05362 | 0.08062 |
| Mean after swapping molecules within pairs | 0.00726 | 0.01698 |
| Raw swap tail | 0.007 | 0.001 |
| After removing same-band agreement | 0.00604 | 0.01143 |
| Corresponding swap tail | 0.306 | 0.006 |
| Also remove linear band order, post hoc | −0.00127 | 0.00814 |
| Corresponding swap tail, post hoc | 0.645 | 0.014 |

**PRELIMINARY / EXPLORATORY** · Centered kernel alignment (CKA) measures resemblance between two similarity matrices. Scores here are inner products of unit U-centered matrices. The adjustments remove components on that original scale. They are not fractions of variance explained. Swaps keep the same two candidate bands per pair. The adjusted signal is weak in the primary panel and persists in the earlier panel. The two panels cannot establish a common rotation. On I5J, even random tokens scored 0.04844 raw and fixed edges gave 0.05266 with ZeroNN.

**PRELIMINARY / EXPLORATORY** · This distinction also appears in other tests. On [1,011 drugs](../molecular_2d_zeronn/README.md), unfitted CKA was 0.2468 for names and 0.3980 for mechanism text. A post hoc adjustment for drug class and word-piece overlap left +0.0271 for names across five positive folds, versus −0.0005 with random word pieces. In [two fresh English panels](../molecular_2d_subspace/README.md), six wording controls left −0.00050 and +0.00694. Cohorts, text tasks and controls differ, so compare the patterns rather than pooling the scores.

## Second question · What does language add to assignment?

**PRELIMINARY / EXPLORATORY** · We froze the [I5J](../molecular_2d_hydration_residual/README.md) descriptor chart, its 48 reference pairs and the four original wording families. The molecule supplies only its 2D structure. Each test presents two already known energy ranges as phrases. The map selects which phrase belongs to which molecule. We evaluated all 16 changes from original to [new wordings](../../results/molecular_2d_hydration_language/texts.json) and averaged the signed margins before scoring. Only the phrasing is new. This experiment concerns supervised assignment, without generation or causal intervention.

| Target · PRELIMINARY / EXPLORATORY | Correct / 39 | Weighted accuracy | Mean accuracy after swapping references |
|---|---:|---:|---:|
| Standalone ZeroNN, 9.2B tokens | 32 | 85.96% | 50.05% |
| Qwen2.5-7B, block seven | 32 | 84.23% | 50.53% |
| Ordinal labels | 31 | 82.88% | 50.11% |
| Shared arbitrary band IDs | 27 | 62.37% | 50.04% |
| Weighted token counts | 21 | 63.65% | 50.43% |
| Random token codes, mean of eight | — | 48.97% | 49.93% |
| Frequency-matched atlas permutations, mean of eight | — | 52.40% | 50.08% |
| Disjoint phrase IDs | All ties | 50.00% | 50.00% |

**PRELIMINARY / EXPLORATORY** · The primary pairs use indirect estimates of gas-to-water transfer. We balance source collection and logP order. Three Sander reversals carry one quarter of the weight. ZeroNN changed five ordinal errors into wins and four correct decisions into losses. Its advantage of 3.08 percentage points over ordinal labels had a paired reference-swap tail of 0.396. Qwen's 1.35-point advantage had a tail of 0.482. Neither cleared the paired comparison against token counts either (0.140 and 0.205). Both beat Gaussian codes and frequency-matched permutations under the paired rule. These descriptive comparisons share the same swaps. They cannot isolate a causal effect of semantics.

**PRELIMINARY / EXPLORATORY** · On the original wordings ZeroNN scored 64.36% and Qwen 84.23%. The new ZeroNN score is sensitive to how the property is expressed. The four evaluation families individually gave 85.38%, 84.04%, 57.88% and 77.69%. The 16-route aggregate takes the sign after averaging the margins. Qwen ranked the intended labeling first by both accuracy and margin. ZeroNN ranked it first by accuracy and second by margin. Swapping the two weakest favorable bands increased its mean margin from 0.02301 to 0.02432.

**PROVEN (Lean 4)** · [Seven results](lean/README.md) show why a 50% average across all 24 meaning permutations is automatic for an antisymmetric score and why the normalized scalar baseline carries only order. The meaningful checks are the intended mapping's rank and the comparison against order.

**PRELIMINARY / EXPLORATORY** · On the earlier 43 indirect pairs the descriptors gave ZeroNN 33.5/43 and Qwen 35.5/43 with half credit for ties. On the five separate I5J direct pairs they gave 3/5 and 4/5. On the [post hoc adaptive chart check](FOLLOWUP.md) the 39-pair result was 23/39 for ZeroNN (53.53% weighted) and 27/39 for Qwen (62.37%). Fixed edges matched these counts. [Follow-up results](../../results/molecular_2d_hydration_language/followup/report.json)

**HYPOTHESIS** · A more discriminating test would keep hydration order constant within each comparison and vary a second independently measured property. Require held-out transfer to unseen phrasings beyond property order, band identity and frequency-matched random codes. That would ask whether the geometry carries relationships that one numerical axis cannot represent.
