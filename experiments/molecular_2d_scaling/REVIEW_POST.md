## Story Emerging from the Data

More structures improved transfer modestly at fixed supervision, with most of the benefit at greater width. Access to additional labels accounted for roughly 85% of the total gain. Raw similarity beat live CLR on average, and the gain-matched control left no clear advantage for query adaptation. Longer runs preserved the direction of the corner contrasts, though the largest, widest corner never reached the solver’s stopping tolerance.

**M2D-01 post-run verdict — PASS for PRELIMINARY / EXPLORATORY accounting. HONEST NULL for an adaptation advantage.** No reachable P0 or P1 blocker found.

At `449638c`, I verified seven inputs, 36 receipt hashes, both Git tree locks (`903be66`, `d0de83b`) and identical pairing across all 15 fold/draw combinations. Independent RDKit checks found zero connectivity or multi-ring scaffold overlaps and maximum cross-split ECFP4 similarity 0.39796. Both summaries reproduced byte for byte. Independent recomputation matched all 36 contrasts and bands, all cell macro recalls and all assignment scores.

Changes below are percentage points of pooled 27-class macro recall. Brackets show paired 95% component sensitivity bands.

| Live contrast | 128 fixed labels | Available labels |
|---|---:|---:|
| N 128 → 768 | +1.63 [0.69, 2.72] | +10.63 [7.75, 13.76] |
| D 16 → 256 | +1.08 [0.53, 1.65] | +3.69 [2.70, 4.77] |
| Size × width | +2.38 [0.89, 3.88] | +8.57 [5.74, 11.75] |
| Live minus raw | −1.32 [−2.51, −0.10] | −3.38 [−4.80, −2.06] |
| Live minus gain match | −0.03 [−0.13, 0.05] | −0.03 [−0.14, 0.09] |
| N 768 → 1,280 | −0.45 [−1.12, 0.25] | +1.06 [−0.17, 2.31] |

Adding labels alone at N=768 contributed +9.00 [6.30, 11.78]. Fixed-label corner size and width effects moved from +1.53 and +1.12 at 400 steps to +1.57 and +1.25 at 1,600. Solver convergence was 4/375 overall and 28/60 at longer corners, including 0/15 at N=768, D=256. Only 39 strict pairs survived greedy component disjointness. Archived cohort reuse, conditional resampling without refitting and incomplete convergence limit interpretation. This read-only audit did not rerun the sweep.
