# I5M · Does calibrating the language help molecular transfer?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · No improvement on the direct measurements. We chose words using only the standalone ZeroNN language atlas. The selected words preserved the ordering of the reference descriptions better than the alternatives in fresh sentences. When we used those words to identify molecular properties, the map got **7/16 melting pairs and 8/18 hydration pairs** right. Switching from the original wording corrected no errors and lost one melting and five hydration decisions.

**PRELIMINARY / EXPLORATORY** · With the same molecular coordinates, a two-rank numerical target matched 12/16 and 10/18. There is useful information about melting in these 2D coordinates. We found no advantage for the calibrated language target and no reproducible neighborhood correspondence beyond shared property bands and order on these panels.

[Compare the panels](../../results/molecular_2d_hydration_balance/comparison.html) · [Protocol](PROTOCOL.md) · [Reviews](REVIEW.md) · [Primary results](../../results/molecular_2d_hydration_balance/scores/report.json) · [Replay and sources](REPLAY.md) · [Checksums](../../results/molecular_2d_hydration_balance/receipts.sha256)

## What changed

**PRELIMINARY / EXPLORATORY** · In [I5L](../molecular_2d_hydration_multi/README.md), choosing the heavier molecule identified the higher melting point 19/20 times. This time, mass order succeeds exactly half the time inside each held property band. We retained the 120 reference molecules, the molecular bath and the fitting descriptions. We expanded the melting source to [Bradley Open v2](https://doi.org/10.6084/m9.figshare.1031637.v2) and selected new molecular comparisons without inspecting their scores.

| Data source · PRELIMINARY / EXPLORATORY | Distinct molecules tested | Melting pairs | Hydration pairs | Molecules in both tasks |
|---|---:|---:|---:|---:|
| Direct Henry measurements, primary | 50 | 16 | 18 | 18 |
| Indirect estimates from vapor pressure and solubility | 160 | 62 | 66 | 96 |
| Previously unpaired FreeSolv | 23 | 10 | 2 | 1 |

**PRELIMINARY / EXPLORATORY** · The 233 structures across these three groups are distinct. The earlier test had 49. Only 50 of the new structures are in the direct primary group. Each task uses disjoint pairs. The tasks overlap, so we report them separately. We call Henry measurements direct according to their source classifications. Hydration free energies are converted from them. The indirect estimates can share physical dependencies with melting. Of the unused FreeSolv molecules, 22/23 appeared in an earlier consistency check. They share the reference data source.

**PRELIMINARY / EXPLORATORY** · The larger melting archive trades some measurement redundancy for coverage. There is only one retained melting entry for 27/50 primary molecules, 60/160 indirect and 1/23 reserved. Repeated entries have spreads up to 5 °C. The primary melting test has 24/32 structures with fingerprint similarity ≥0.40 to an unlabeled bath structure. The hydration test has 27/36. Exact holdout does not imply structural novelty.

## Text calibration

**PRELIMINARY / EXPLORATORY** · We ranked six three-level scales for each property by their agreement with the three fitting wordings in the 1,024D, 9.2B-token ZeroNN atlas. Each calibration sentence described a generic amount or temperature. No molecules or LLM entered selection. In new two-property sentences, the mean cosine of the corresponding description differences was **0.094 vs 0.013** for melting and **0.104 vs 0.002** for hydration, comparing the three highest and three lowest scales. This is a change of sentence context with previously calibrated vocabulary. It does not establish transfer to entirely unseen words. [Sentences](../../results/molecular_2d_hydration_balance/texts.json) · [All rankings](../../results/molecular_2d_hydration_balance/language.json)

## Assignment on direct measurements

**PRELIMINARY / EXPLORATORY** · Each molecule is represented by its 2D structure, with fingerprints and empirical descriptors informing its 25 adaptive couplings to the existing 100,000-structure bath. Each query takes eight updates. The map learns from paired structures and supplied descriptions. It assigns two known candidate descriptions to two new molecules. This is a supervised choice between supplied possibilities. No text is generated and no model is steered.

| Target or control · PRELIMINARY / EXPLORATORY | Melting / 16 | Hydration / 18 |
|---|---:|---:|
| ZeroNN selected wording | 7 | 8 |
| ZeroNN lower-ranked wording | 6 | 11 |
| ZeroNN original wording | 8 | 13 |
| Frozen Qwen2.5-7B on original wording | 11 | 9 |
| Two numerical ranks | 12 | 10 |
| Scalar encoding both bands | 11 | 13 |
| Cubic mass features with two ranks | 10 | 7 |
| Fixed molecular edges with selected wording | 7 | 8 |
| Ordinary descriptors with selected wording | 11 | 13 |
| Fingerprint with selected wording | 9 | 14 |

**PRELIMINARY / EXPLORATORY** · For melting, ZeroNN got 5/8 right where mass agreed and 2/8 where it reversed. Its signed margin passed the reference-swap screen (tail 0.041) even though accuracy failed. A few large margins can outweigh more frequent small errors. Hydration gave 4/9 in each direction and a margin tail of 0.213. The two-rank melting result was 7/8 and 5/8 (tail 0.031). These are descriptive screens across correlated comparisons. Qwen used the original D–F wording, so differences between it and the calibrated target also involve wording changes.

**PRELIMINARY / EXPLORATORY** · In the original direct melting match, median absolute mass gaps were 99.8 Da on agreements and 13.7 Da on reversals. We also balanced both directions within each held band and 25 Da gap range. On these rematched pairs ZeroNN scored 6/10 for melting (4/5 and 2/5) and 6/14 for hydration (1/7 and 5/7). These overlapping checks also missed the two-direction requirement.

## Neighborhoods without fitting a map

**PRELIMINARY / EXPLORATORY** · We compared molecular similarities and text similarities by centered kernel alignment (CKA) within each held band. All 999 reassignments preserved mass balance. The adjusted value removes the components of the normalized text kernel explained by shared band identity and linear order within each held band. The values are signed contributions, not percentages.

| Adaptive molecular coordinates and selected ZeroNN · PRELIMINARY / EXPLORATORY | Raw CKA | Swap tail | Adjusted CKA | Swap tail |
|---|---:|---:|---:|---:|
| Direct, melting | 0.05545 | 0.225 | −0.00471 | 0.851 |
| Direct, hydration | 0.06026 | 0.182 | −0.01541 | 0.813 |
| Indirect, melting | 0.11619 | 0.001 | 0.00159 | 0.153 |
| Indirect, hydration | 0.18563 | 0.001 | −0.00252 | 0.931 |

**PRELIMINARY / EXPLORATORY** · The larger indirect panels show coarse agreement. Gaussian token dictionaries reached raw 0.19016 and 0.19267 there. None of the four adjusted comparisons passed. These data do not isolate the effect of sample size. The measurement method and molecules also differ.

## Secondary panels and scope

**PRELIMINARY / EXPLORATORY** · On indirect estimates the calibrated map matched **36/62 melting** (19/31 and 17/31, margin tail 0.052) and **48/66 hydration** (28/33 and 20/33, tail 0.016). The numerical ranks gave 51/62 and 47/66. The original wording gave 32/62 and 51/66. No calibrated advantage cleared the comparison rules. The extra gap matches gave 34/58 and 45/66 for selected wording. The small previously unpaired FreeSolv panel gave 8/10 and 2/2. Its two hydration comparisons cannot establish generalization.

**PROVEN (Lean 4)** · [Four results](lean/README.md) establish the 50% ceiling for strictly monotone rankings of mass under exact sign balance, show how wins and losses change the score, and demonstrate that a curved mass ranking can still win. They do not certify the empirical results or rule out nonlinear uses of size.

**HYPOTHESIS** · A focused next test would keep the molecular features, reference pairs and target wording fixed. Compare a shared two-property rotation with two independent single-property maps on a new direct panel. Require improvement on mass reversals and a gain over numerical ranks. This isolates whether the shared map loses information that separate projections retain.
