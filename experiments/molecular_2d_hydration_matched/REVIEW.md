# I5H · Independent checks

## Pre-run review

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** The 19 new Henry pairs isolate the ordering question from the earlier FreeSolv results. All 38 structures are absent from both FreeSolv and the 113,412-key history. I verified the source records, matching constraints, reference separation and equal token lengths. Seven pairs agree with rounded logP order, six reverse it and six tie. The weighting meets the Lean theorem’s premises for exact monotone accuracy. Continuous margins and multivariate chemistry remain open.
>
> **R1 · No blockers or major findings.** Reference-only fitting, swap controls, joint decisions and rebalanced group omissions match the protocol. No maps fitted or outcomes inspected.
>
> **P2 · Mass control.** Retrospective pair 28 has identical molecular formulas but an RDKit mass difference of 2.84 × 10⁻¹⁴. Round masses to six decimals before `old.scalar` in `measure.py` so this pair ties. The primary Henry panel is unaffected. Align the panel console with the six-decimal logP rule as planned.

**PRELIMINARY / EXPLORATORY** · Adopted six-decimal ranking for the mass control and the logP console display before scoring. Original panel generation printed unrounded logP strata on stdout. The archived raw values, molecular insertion, split, matching rule and scoring weights are unchanged.

## Independent post-run reconstruction

> **Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** The original Qwen maps retained positive margins after balancing logP order. A→B scored 14/19 (72.31% weighted), B→A 15/19 (78.07%). Their gains were +0.01966 and +0.02612. The upper-tail fractions were 0.055 and 0.023, so the joint test was inconclusive. Fresh wording gave 12/19 and 8/19 (62.59% and 40.66% weighted), with tails 0.051 and 0.348. That test was also inconclusive.
>
> **Independent reconstruction.** Direct full-space SVD reproduced all four real maps and eight sampled swaps per direction across all 55 test pairs to within 1.25 × 10⁻¹⁵. Raw margins reproduced all primary gains, accuracies, tails, 24-assignment ranks and decisions. All four gains remained positive after each rebalanced omission of eight independently reconstructed study/scaffold groups. Six logP ties share one chemical family within a seven-pair group. This dependence limits generalization. No blocking defect found.

**PRELIMINARY / EXPLORATORY** · Review scope covers the planned comparisons. [The later wording grid](../../results/molecular_2d_hydration_matched/wording/report.json) is exploratory and checks its overlapping cells against the original arrays.
