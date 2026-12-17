# Independent review of the locked study

We tested whether a local pull could help read the earlier turns when the connections started at unfamiliar strengths. The old rule lost its advantage over repeating the first reading or knowing how long the system waited. Different starts could leave nearly identical resting strengths while preserving very different traces of the first visit. The next test should look for a reading that separates those histories, starting with the pairs that the current instruments can confuse.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U9.** No blocking discrepancy found. I independently reconstructed the readings from saved bonds and rescored both resolutions without importing the study implementation or simulating. All decisions, margins, stability flags, per-cell and per-start summaries, conflict edges, witnesses and maxima agreed. A stable wrong prediction receives no recovery credit.

| Instrument | Changed starts, complete · robust | Pooled, complete · robust | Hindsight ceiling, changed · pooled |
|---|---|---|---|
| Local, remote, global mean, each | 3/18 · 126/216 | 8/27 · 186/324 | 6 · 9 |
| Clock | 3/18 · 126/216 | 8/27 · 186/324 | 7 · 10 |
| Repeat | 3/18 · 126/216 | 6/27 · 198/324 | 5 · 8 |
| Matched local and remote, each | 2/18 · 120/216 | 6/27 · 198/324 | 5 · 8 |

The local rule covered low waits 6 and 22 and high wait 6. Unit alone contributed 5/9 cells. Sum and swapped each yielded 3/18 and 126/216 on changed starts. At the same cue, rows 25 and 216 have different truths but overlap under ±.001 on both local readings. All seven quiet diagonals agreed within 2.23×10⁻¹⁵ across resolutions. Written means spanned .000181–.000363, while the first diagonal’s early-only amplitudes were .008171, .005838 and .004225.

Birth, forks, resets, positive bonds, active updates, static controls, symmetry, probe identities, uniform shifts and checkpoint capital checks passed. Maximum refinement changes were 7.97×10⁻⁸ for final bonds and 9.80×10⁻⁸ or less for readings. This finite comparison supports neither transfer nor local specificity. It leaves open other readings and other starting conditions.

Verified all 67 receipt entries and 85 pinned inputs, including the inherited calibration. Lock `8afac84dabb08f2dce0a3fde77116cecde031c30`, raw `47f4e5c4950c0e666bab1664fac6252cde45b924`, bundle SHA-256 `3e2eb66149c3e20f58bdf4c9796e9063045ce52e9674a2421cd7bfc92997da65`, receipt-list SHA-256 `c46e08083aa2761de6166a86f93248c57db05a93382d0c769602641c59b92030`.
