The proposed test asks a ring to soften a bond only when motion breaks from an ordinary elastic spring. Three design issues decide whether it works.

First, even an ungated ring reacts to sensors through ordinary motion, so swapping whole sensor histories mixes that effect with the gate. The cleanest causal test swaps *only* the surprise gate between matched materials while keeping motion tracking untouched, alongside a ring-wide average gate that cannot pick which bond softens.

Second, the gate faces a timing squeeze. At peak push, rings that soften everywhere or rebound immediately mimic lasting local memory. Clear proof arrives as the push fades, just when the stretch needed to reshape the bond vanishes. Meanwhile, a stiffness estimate fast enough to ignore fixed differences can swallow real softening too.

Third, tuning must reward telling materials apart without rewarding silence. Tune every rival on the same balanced mix, pairing local accuracy and both material contrasts with a firm cap on false alarms across long waits.

## Technical Details & Receipts

- **Tier:** **HYPOTHESIS** (R-J5c ideation only; no edits, runs, or code review).
- **Most discriminating causal control:** **Gate-only cross-material replay.** Keep material A's live observations while injecting material B's causal gate $g_e(t)$ (same push and noise), plus a ring-mean gate $\bar{g}(t)$. Since rescaled ungated CLR already shows strong whole-stream exchange gains, gate-only replay isolates bond gating from mechanical sensor tracking.
- **Strongest likely failure:** **Write–evidence phase mismatch and observer absorption.** Writing via $1-g_e(1-c_e)$ needs concurrent strain $(1-c_e)$ and innovation $g_e$. Peak-strain innovations confound instant or uniform compliance with local memory, while fast paired-stiffness estimation absorbs true softening. The three-family filter bank escapes this by updating posteriors during unloading without concurrent strain.
- **Fair calibration:** Tune all four arms under matched budgets on identical balanced triplets via a **constrained composite objective**: cap false responses on both controls with equal per-gap weighting (blocking short-gap dominance over late decay), then minimize local spatial loss plus the max of both between-material losses.
