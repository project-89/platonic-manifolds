# Independent review of the direct hydration test

## Story Emerging from the Data

> The design can test whether structure predicts hydration on previously unscored molecules. The language comparison reduces to a fixed molecular scoring rule, so the simple ordering control is essential. I found no blocking defect. Proceed with the locked comparison and keep the overlap between panels explicit.

## Technical Details & Receipts

### Pre-run referee, verbatim

> **PRELIMINARY / EXPLORATORY · I5P R1** — Split exclusions, source grouping, reference-only fitting, contrast direction, whole-molecule shuffles, equal-cell ranking, leave-one-cell-out checks and decision logic match the protocol. Synthetic checks independently reconstructed all ordering and alignment draws across interleaved groups. The Lean statements cover fixed linear readout only. The paired reassignment test addresses the no-association null, so it cannot establish superiority over an informative comparator. No real outcomes were scored or inspected. No files changed.

**PRELIMINARY / EXPLORATORY** · The author tests exercise selection, the full ambient-space map versus the reduced map, the closed form of the ordinal fit, ordering, ties, skipped groups, shuffles and decision logic on synthetic data. All passed before scoring.

### Independent numerical replay after readout, verbatim

> The fresh molecules support the structural finding. Similar structures tend to have similar hydration measurements, and that result survives removing any single group. The language-based ranking struggled to distinguish close cases. The simpler ordering rule did at least as well on the strict sample. The next test should separate what structure retains from what the language readout can recover.
>
> ## Technical Details & Receipts
>
> **PRELIMINARY / EXPLORATORY** · Independent reconstruction found no material numerical defect. Using archived features and words, I recomputed reference-only PCA, polar maps and scores, then calculated alignment from squared distances with QR projection. All 84 permutation tails, all 31 cell omissions and all large-gap comparison totals agreed across the four overlapping panels. Maximum prediction error was \(1.79\times10^{-12}\), alignment error below \(6.51\times10^{-16}\), and ranking draws matched exactly. I verified source grouping, medians, identity exclusions against I5G/L/M, seeded permutations and archived reference swaps. I did not rebuild the laboratory inputs, molecular features or language atlas. No production scorer was used or files changed.

**PRELIMINARY / EXPLORATORY** · The later influence and neighbor analysis is separate from the locked primary comparison and independent audit. The code compares the observed neighbor means to the earlier I5O implementation. Two clean runs of that sensitivity matched byte for byte.
