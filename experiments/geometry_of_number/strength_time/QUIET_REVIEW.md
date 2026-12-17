# Independent review of the quiet-interval diagnostic

The diagnostic passes for the quiet intervals it examines. We asked whether a stronger early trace appeared because of what happened while the clocks rested. The difference was already present when the first visit ended, and the resting bonds carried that difference forward predictably. A late visit made after equivalent quiet histories left effectively the same trace. The next question is how the first visit creates the difference, and whether the explanation survives an active second visit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U9 post hoc.** No blocking defect found. Read-only review, no new trajectories or edits.

- Reproduced `quiet.json` byte-for-byte. SHA-256 `c0e117ef737477c348bddea97e52ca60c7646e807dabb8f911e6573e9a95371c`. Raw manifest SHA-256 `c46e08083aa2761de6166a86f93248c57db05a93382d0c769602641c59b92030`.
- Exact identity positions and forks for all 162 early-only records across both resolutions. With \(f(K)=I_1(K)/I_0(K)-K/4\), the derivative of \(\int^K du/f(u)\) is one, so opposed differences stay fixed. All quiet bonds were in \([0.9941,2.9003]\), below the positive equilibrium \(3.32585\). Independent adaptive quadrature verified elapsed times within \(1.34\times10^{-13}\) and circulation drift within \(2.27\times10^{-13}\).
- Across 42 matched triples, early low/high ratios ranged from 1.934076 to 1.935846. The transformed first-visit ratios were already 1.933411 and 1.933444 at the two resolutions. Late-only maximum spread was \(8.88\times10^{-16}\). The mean-based first-order estimate had a maximum relative error of 0.7072%. Written means differed by up to 0.0003624, so the matched diagonals equate silent endpoints only.
- Independently recomputed the maximum absolute knot slope of 0.004440190729 and transfer margins from raw velocities and forces. Every robust correct local case transferred to remote, including 126/126 changed-start natural and 120/120 mean-matched cases. Minimum margins were \(1.3901\times10^{-5}\) and \(2.2635\times10^{-5}\) in the primary resolution. The reverse direction also passed independently.
- The invariant requires quiet evolution and uses hidden bond values. It cannot establish an accessible clock, explain a second active write on its own, or certify performance beyond these schedules. The cue permutations and refinement are checks, not independent samples.
