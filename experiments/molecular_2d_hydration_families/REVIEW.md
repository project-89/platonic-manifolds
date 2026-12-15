# I5I · Bounded independent checks

## Source and matching review · R1

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> The 50 pairs pass the specified diversity and identity screens. All 100 structures are absent from the 113,614-key history. The strongest ECFP4 similarity across pairs is 0.483. No blocking defects emerged in source conversion, selection or matching.
>
> The screen supports a claim of **new molecules with limited cross-pair similarity**. It does not establish independent chemical families. Fourteen structures reach 0.50 similarity to a reference, and one has an identical ECFP4 fingerprint to a previous test molecule despite distinct connectivity.
>
> Keep the seven direct pairs separate from the 43 indirect pairs. Fifteen of 18 Sander pairs share one citation, and UFZ source categories do not establish a shared study. Two indirect Sander values differ by more than 1 kcal/mol from at least one direct measurement. These limitations matter for interpreting generalization.
>
> I independently reproduced the candidate inventory and selected panel. No scores were inspected or files changed.

**PRELIMINARY / EXPLORATORY** · The two sensitivity checks in the protocol respond to these limitations. For V entries, comparison against all note-free Sander M values with the same 14-character key identified DXBHBZVCASKNBY and KRIOVPPHQSLHCZ (maximum differences 1.044 and 1.521 kcal/mol). WFDIJRYMOXRFFG is the single anhydride in the selected panel. Keep all three in the primary analysis.

## Scoring review · R1

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> R1 found no blocking or major scoring defects. The four maps use only the 48 reference pairs. All 12 crossed routes share the reference swaps, and signed margins are averaged before awarding credit. The reversal sign and joint decision gates match the protocol.
>
> I verified the 43 indirect pairs split into 21 agreements, 20 reversals and two ties. Each collection receives half the weight. Both sensitivity panels retain both strict directions, with 22 distant and 40 screened pairs. The seven direct pairs remain separate. No outcomes were scored or inspected.
>
> One interpretation caveat concerns the reversal subset. Renormalizing retained weights gives Sander 47.06% and UFZ 52.94% because only Sander has ties. This follows the protocol. No change is needed.

## Independent post-run reconstruction

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY**
>
> Qwen cleared the locked joint test on 43 indirect pairs. It assigned 29 correctly, with 68.80% balanced accuracy, +0.01952 margin gain and a 0.043 reference-swap tail. It got 15/20 logP reversals right, although that subset’s tail was 0.113. Every wording omission retained positive gain (+0.01519 to +0.02597). Three omission tails exceeded 0.05.
>
> The distant subset gave 13/22 (60.19%, tail 0.063), the source-quality screen 27/40 (69.45%, 0.036) and the separate direct panel 4/7. Standalone ZeroNN missed at 50.10%. Frozen edges scored 67.04%, fingerprints 71.49% and descriptors 79.58%. These comparisons leave the adaptive mechanism’s advantage unestablished.
>
> I independently reproduced the weights, swaps, six panels, arm summaries, omission and reversal results, and permutation ranks. Full-space fits for Qwen, ZeroNN and the three molecular controls matched the archived real-fit margins within 2.2 × 10⁻¹⁵, treating a descriptor difference of 1.6 × 10⁻¹⁶ as a tie. No blocking discrepancy emerged.
