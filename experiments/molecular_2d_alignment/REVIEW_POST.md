**Story Emerging from the Data — PRELIMINARY / EXPLORATORY**

Wider alignment and more paired examples improved Qwen retrieval. Increasing molecular dimension alone hurt it in the matched comparisons. Random token codes retained much of the signal, so the results cannot establish a unique contribution from corpus geometry or adaptive coupling.

**Post-run PASS. No P0/P1 findings.** I verified input and receipt hashes, checked group separation and independently reconstructed all 1,660 cells from 15 raw files. Every draw and overall score agreed within 1e−12.

At 768 structures and pairs, molecular D=256, Qwen layer 14 Top-10 rose through 15.13%, 19.39%, 23.31%, 28.35% and 31.06% as rotation width doubled from 16 to 256. At width 16, increasing D from 16 to 256 lowered retrieval from 17.71% to 15.13%. Direct alignment scored 31.06%, via ZeroNN 28.72%, frozen query 30.86% and shuffled pairs 4.42%. Given held-out names, ZeroNN scored 57.20% versus random tokens 59.02%. Mechanism assignment averaged 68.97% versus random tokens 73.66% across 26 classes and 4,636 overlapping pairs.

Only 4/315 Capital fits converged. Width and pair count change target PCA coordinates. Draws reuse test cases. Interpret these as finite-budget exploratory contrasts.

## Full target follow-up

**Story Emerging from the Data — PRELIMINARY / EXPLORATORY**

Wider alignment improved retrieval despite lower cosine. At fixed full targets, Qwen layer 14 direct Top-10 rose from 15.33% to 31.26% across widths 16→256, while cosine fell from 0.1695 to 0.1149. At width 256, routing through ZeroNN 1B scored 28.49% versus 28.45% via random tokens. Full centered target norms correctly remain fixed within each fold and draw. Independent recomputation matched all 55 cells. Post hoc PASS.
