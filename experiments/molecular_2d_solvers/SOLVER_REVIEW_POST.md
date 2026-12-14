# Independent post-run review · M2D-03B · Verbatim

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

L-BFGS settled the static graph closer to stationarity, even at matched time. That numerical improvement yielded no clear gain in molecular recall. Adding radius to angle also failed the prespecified two-control test. These reused development rows cannot establish transfer, global optimality or an adaptive mechanism.

**M2D-03B post-run audit — PASS for stationarity, HONEST NULL for retrieval gains.** No P0/P1 findings. At E7c, 128 labels, Capital p=½ and 400 steps, L-BFGS reached tolerance in 12/15 fits versus gradient’s 0/15. Median relative forces were 9.44×10⁻⁷ and 1.35×10⁻³ respectively. Median solver times were 2.708 and 1.683 seconds. At the shorter paired budget, median forces were 9.29×10⁻⁵ and 1.35×10⁻³. L-BFGS attained the higher objective in 15/15 primary pairs. All eight input/objective panels had 15/15 matched pairs with completed iterations.

Paired macro recall changes in percentage points, with 4,000 fixed-prediction component resamples, were angular L-BFGS minus gradient −0.024 [−0.107, +0.030], angular minus direct −1.438 [−2.766, −0.121], joint minus angular +0.101 [−0.373, +0.607] and joint minus direct −1.336 [−2.748, +0.159]. These ranges omit refitting and simultaneous coverage.

I verified all 66 manifest entries, group-disjoint splits and inherited direct predictions. Independent reconstruction from raw records matched all 244 score rows, 424 contrasts, 480 iterative checkpoints and 66 original timing summaries. No molecular fits were rerun for this audit. Source `c909193`, results `e7575ac`, manifest SHA-256 `4c5850fe6067469370f7b407c44ec2af2cfa78fcf00fe286168582b82da93255`.
