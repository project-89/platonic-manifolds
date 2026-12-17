# R-X8 · The Bird Returning to a River After a Flood

## Story Emerging from the Data

### What we were testing

Earlier studies in this notebook relied on isolated, motionless memory channels whose search accuracy tied simple hand-counting. In **R-X8**, we returned to a genuinely *living* coupled-oscillator lattice — where internal landmark positions and the bonds connecting them move continuously together under coherence ascent, with no neural networks, no supplied coordinates, and no supplied distance table.

We dropped the lattice into an anonymous, unlabeled world arranged around a hidden loop, modeled on the Intelligence Conjecture's metaphor of a bird returning to a river after a flood. At first, movement steps gently along neighboring bends of the river. Then, without warning, a flood strikes and reverses the rule so movement jumps across to opposite banks. Later, the flood recedes and ordinary riverbank travel resumes.

We asked whether a living, coherence-gated geometry can self-organize the hidden river from scratch, protect its landmark structure through a flood while flipping its navigation posture to predict distant jumps, and recover when the river returns — outperforming both ordinary counting methods and matched controls that remove coherence gating.

### Did it pass, fail, or come back mixed?

**It came back mixed: an honest formal `FAIL` on our strict five-gate conjunction, alongside clear, independently verified positive causal results for living coupled dynamics and coherence gating.**

Three of five pre-registered gates passed cleanly: physical work-energy conservation and numerical convergence, causal necessity of coupled landmark and bond motion, and coherence-gated flood survival over a strictly matched ungated control. Two gates failed on narrow, mechanistically revealing boundaries — even though the living lattice achieved the lowest overall prediction loss across all systems tested.

### Mechanically, why did it behave that way?

**Why the living mechanism worked:**
During the initial normal-river phase, the oscillators spread smoothly out of collapse into a faithful internal loop supported by living bonds. When the flood strikes, every bird in the study initially recognizes the reversal and swings its navigation posture into opposite-bank mode. Because the bond-forming law refuses to nucleate new bonds between pairs that remain opposite-facing on the mature map, the living lattice retains substantially more of its river geometry through the flood than an exact matched control that keeps the same equations, integration schedule, and maintenance while removing *only* coherence gating. Without that gate, the control blindly welds opposite banks together, collapses its internal map, and struggles when the river returns. Freezing the bonds, freezing the landmarks, or scrambling which pairs own which bonds all sharply worsen forecasting — and unscrambling those exact bonds restores every forecast identically.

**Why two gates failed — and what the failures exposed:**
1. **Erosion during the flood and inconsistent maintenance of reversal:** Before the bond gate acts on an incoming flood encounter, an always-attractive sensory bridge briefly pulls the two observed places toward each other. Although a mature ring resists that pull on many steps, over half of initially opposite-facing flood jumps were dragged past neutral alignment before plasticity acted, allowing partial shortcut bonds to accumulate and eroding the river map in every episode. As a result, while every single bird flipped into flood posture and maintained negative average posture through the flood, roughly one quarter drifted back toward normal-river posture by the end of the flood window, and roughly one quarter lagged during the first few steps after the river returned. That episode-to-episode wobble — rather than worse average accuracy — left four single-mode flood/switch comparisons against simple transition counters short of our strict statistical cutoff (two already above the unadjusted threshold, two after multiplicity adjustment), while the overall lead over a graph-spectrum counter fell a hair shy of our pre-set margin despite strong statistical separation.
2. **Steady-world, uniform-world, and order-of-experience trade-offs:** In a steady normal river with no flood, ungated bonding and spectral counts outperform the gated lattice, illustrating a real stability–adaptability trade-off. On completely random walks with no hidden geometry, the living lattice stays safely close to guessing evenly and beats most adaptive counters, yet a heavily smoothed cumulative counter edges it out. Finally, in a secondary diagnostic where the bird is *born* inside a flood (opposite-bank jumps first), an always-attractive sensory bridge pulls opposite banks together from day one and fails to discover the hidden loop.

### What this tells us to try next

Every failure points toward one concrete physical mechanism for the next study: **couple the organism's living navigation posture directly into the sign of the sensory bridge itself**, rather than pulling every incoming pair together unconditionally. Once the posture swings into opposite-bank mode, a posture-modulated sensory bridge would gently separate opposite-bank encounters instead of folding them together — protecting established landmarks from Stage-1 erosion, stabilizing posture maintenance during sustained floods, and testing whether a living lattice can uncover the hidden loop even when distant travel arrives first.

---

## Technical Details & Receipts

- **Evidence tiers:** `PRELIMINARY / EXPLORATORY` (confirmatory empirical run, overall registered verdict **`FAIL`**) · `PROVEN (Lean 4)` (31 continuous-time and reduced-pair declarations in [river_flood_proof/RiverAscent.lean](../river_flood_proof/RiverAscent.lean), `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).
- **Locked pre-run source commit (`platonic-manifolds`):** `8e4bc3914d683401f304b1b97924c220f50fb05d`
- **Raw archive commits:** `c79b85d2b42b2b84ced3b83540dac633ac398b3f` (JSON receipts) and `5e7796e78ef0a1b336527f7bf9ea27b9614fd8d3` (35 compressed `.npz` archives)
- **Pinned Foundation commit (for Lean verification):** `bd996ab3879e9ecc0c87df4bdaac0313d886297e`
- **Pre-run bundle SHA-256:** `bdc9ffb6218a6b3c63584b353116f1ec2c6e4de168bf71cb7db4f3e4a5057ad1`
- **Deterministic archive manifest (`receipts.sha256`) SHA-256:** `b61d34e46a10278fc3ecffa04ff71635fbf94a384deca118790e0f5c1d5d20da`
- **Protocol, reviews, and replay:** [PROTOCOL.md](PROTOCOL.md) · [Pre-run reviews (R1–R3)](REVIEW.md) · [Independent post-run audit (`VERIFIED WITH CAVEATS`)](POST_RUN_REVIEW.md) · [REPLAY.md](REPLAY.md) · [Interactive comparison](../../../results/geometry_of_number/river_flood/comparison.html) · [SHA256SUMS](../../../results/geometry_of_number/river_flood/SHA256SUMS)

### 1. Pre-Registered Gate Verdicts (160 Fresh Confirmatory Episodes, `EVAL_SEEDS = 121001..121160`)

Splits (`dev` 80, `eval` 160, `reverse` 40) use disjoint world seeds, walks, and site permutations (`264` unique trajectories), with deterministic split-local spin initialization indices (zero answer leakage). Primary inference uses a deterministic 100,000-draw stratified studentized null-centered paired bootstrap testing the composite zero-mean null $H_0: \sum_g w_g \mathbb{E}[\Delta_g] = 0$ with gate-wise Holm–Bonferroni adjustment (`p_holm < 0.01`), alongside separate observed mean-saving margins.

| Gate | Verdict | Sub-checks | Summary |
|---|---|---:|---|
| **Gate 1 — Physics, Work Ledger, Restoration & Refinement** | **PASS** | 8 / 8 | `min_dF_stages = [0.0, 0.0, -8.88e-16]`, `min_dF_posture = 0.0`; discrete work ledger closes to `2.98e-13` (manifold) and `1.72e-15` (posture); `restored_k` reproduces all `live` predictions, states, posture, and encounter arrays bit-for-bit (`0.0`; accumulated bookkeeping fields match within `8.53e-14`); $S=12 \to 24$ refinement gives `coarse_vs_eval = 0.0`, `max_prob_diff = 9.99e-5` (`< 2e-3`), `max_kl_diff = 3.08e-5` (`< 5e-4`). |
| **Gate 2 — Advantage Over All 6 Non-Oscillator Baselines** | **FAIL** | 25 / 30 | `live` achieves #1 overall KL (`0.3693` nats) and beats all 6 baselines on `all` KL and realized CE (`p_holm = 0.00030`), but misses the `0.0300` margin vs `spectral_counts` by `0.000691` nats (`+0.029309`) and misses `p_holm < 0.01` on 4 single-mode ($n=40$) comparisons (table below). |
| **Gate 3 — Causal Necessity of Living Coupled Motion & Bond Identity** | **PASS** | 16 / 16 | Beats `frozen_k` (`+0.1745`), `frozen_q` (`+0.2557`), `mean_matched_k` (`+0.1135`), and `scrambled_k` (`+0.1923`) on `geo_all` and every switch/flood/return window (all `p_holm = 0.00016`, well above `0.05` margin). |
| **Gate 4 — Coherence-Gated Flood Survival** | **PASS** | 12 / 12 | Beats matched `ungated_clr`, `hebbian`, and `ewma_hebbian` on `switch_post`, `flood_mid`, and `return_post` (`+0.0765` to `+0.1415` nats, `p_holm <= 0.00013`) and retains strictly higher end-of-flood ring correlation (`live = 0.4170` vs `ungated_clr = 0.0508`, `hebbian = 0.0595`, `ewma_hebbian = -0.0675`; all `p_holm = 0.00012`). |
| **Gate 5 — Null Safety on Uniform Walks** | **FAIL** | 3 / 4 | Absolute ceiling passes (`0.0491 <= 0.10`) and `live` beats `ewma_counts` (`0.0780`), `sliding_counts` (`0.0630`), and `diffusion_kernel` (`0.0650`, `p_holm <= 0.00474`), but heavily smoothed `cum_counts` (`smooth = 2.0`, `0.0365`) beats `live` by `0.0126` nats (`p_holm = 0.00474`). |

### 2. Exact Failed Gated Comparisons (All 6 / 62)

| Gate | Comparator | Window | Mean Saving (nats) | Required Margin | `p_raw` | `p_holm` | Studentized 95% CI |
|---|---|---|---:|---:|---:|---:|---|
| 2 | `spectral_counts` | `all` | `+0.029309` | `>= 0.030` | `0.00001` | `0.00030` | `[+0.0210, +0.0379]` |
| 2 | `cum_counts` | `return_post` | `+0.045343` | `>= 0.020` | `0.00949` | `0.02847` | `[+0.0136, +0.0804]` |
| 2 | `ewma_counts` | `switch_post` | `+0.066680` | `>= 0.020` | `0.00404` | `0.01616` | `[+0.0283, +0.1125]` |
| 2 | `sliding_counts` | `switch_post` | `+0.052289` | `>= 0.020` | `0.01204` | `0.02847` | `[+0.0159, +0.0950]` |
| 2 | `sliding_counts` | `flood_mid` | `+0.023782` | `>= 0.020` | `0.05200` | `0.05200` | `[+0.0003, +0.0484]` |
| 5 | `cum_counts` | `steady_uniform` | `-0.012623` | `> 0.000` | `0.00464` | `0.00474` | `[-0.0214, -0.0070]` |

*Statistical note (confirmed in independent audit):* Equal-tailed bootstrap-$t$ intervals (`ci95`) can differ slightly from the absolute-value two-sided $|T^*|$ test under asymmetry (visible in `sliding_counts` `flood_mid`: lower CI endpoint `+0.00033` vs `p_raw = 0.05200`); all gate decisions use `p_holm`. Passing both `p_holm < 0.01` and an observed mean margin tests the composite zero-mean null plus observed effect size, not a confidence lower bound above the margin.

### 3. Complete Confirmatory & Secondary Arm Table (Expected KL in nats, lower = better)

| Arm | `all` | `geo_all` | `steady_near` | `switch_post` | `flood_mid` | `return_imm` (expl.) | `return_post` | `steady_unif` | `ring` (pre→post) | `reverse_all` (expl.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`live`** | **0.3693** | **0.4761** | 0.3344 | **0.5120** | **0.5680** | 0.8163 | **0.5636** | 0.0491 | **0.738 → 0.417** | 0.6778 |
| `restored_k` | 0.3693 | 0.4761 | 0.3344 | 0.5120 | 0.5680 | 0.8163 | 0.5636 | 0.0491 | 0.738 → 0.417 | 0.6778 |
| `ungated_clr` | 0.3838 | 0.5028 | **0.2796** | 0.6535 | 0.6660 | 0.7359 | 0.6631 | 0.0267 | 0.753 → 0.051 | 0.6467 |
| `hebbian` | 0.3857 | 0.5046 | 0.2922 | 0.6517 | 0.6634 | 0.7267 | 0.6400 | 0.0290 | 0.733 → 0.060 | 0.6416 |
| `ewma_hebbian` | 0.3984 | 0.5201 | 0.3314 | 0.6497 | 0.6646 | 0.7490 | 0.6599 | 0.0332 | 0.711 → -0.068 | 0.6472 |
| `spectral_counts` | 0.3986 | 0.5210 | 0.3039 | 0.6493 | 0.6706 | 0.7367 | 0.6838 | 0.0316 | — | 0.6452 |
| `diffusion_kernel` | 0.4436 | 0.5698 | 0.4649 | 0.6451 | 0.6704 | 0.7327 | 0.6353 | 0.0650 | — | 0.6006 |
| `ewma_counts` | 0.4444 | 0.5665 | 0.5007 | 0.5787 | 0.6189 | 0.8181 | 0.6339 | 0.0780 | — | **0.5461** |
| `mean_matched_k` | 0.4486 | 0.5896 | 0.5003 | 0.6618 | 0.6630 | 0.7554 | 0.7347 | 0.0257 | 0.738 → -0.104 | 0.6485 |
| `sliding_counts` | 0.4500 | 0.5790 | 0.5433 | 0.5643 | 0.5918 | 0.8720 | 0.6495 | 0.0630 | — | 0.5636 |
| `cum_counts` | 0.4629 | 0.6051 | 0.5052 | 0.6963 | 0.7030 | **0.6870** | 0.6089 | 0.0365 | — | 0.5522 |
| `frozen_k` | 0.4948 | 0.6506 | 0.6256 | 0.6723 | 0.6685 | 0.7511 | 0.6737 | 0.0273 | 0.347 → -0.081 | 0.6654 |
| `scrambled_k` | 0.5129 | 0.6684 | 0.6637 | 0.7080 | 0.6968 | 0.7935 | 0.7895 | 0.0467 | 0.738 → -0.081 | 0.6920 |
| `uniform` | 0.5370 | 0.7160 | 0.7434 | 0.6656 | 0.6656 | 0.7434 | 0.7434 | **0.0000** | — | 0.6811 |
| `frozen_q` | 0.5590 | 0.7318 | 0.7586 | 0.6827 | 0.6831 | 0.7789 | 0.7497 | 0.0405 | 0.036 → 0.036 | 0.7034 |

### 4. Microscopic Mechanism & Independent Audit Highlights

- **Encounter-level flood gating (Mode 2, 1,600 flood encounters):** `1,252/1,600` (`78.25%`) began Stage 1 non-positively aligned; Stage-1 sensory pull reversed `701/1,252` (`55.99%`) positive before Stage 2. Among `519` virgin pairs entering Stage 2 non-positively aligned, `485/519` (`93.45%`) remained identically at $K = 0$; independent tracing confirmed all remaining `34` crossed positive alignment during Stage 2 while still at $K = 0$, consistent with the instantaneous Lean criterion.
- **Relative preservation with damage & posture maintenance:** Ring correlation fell in every Mode-2 episode (`0.738 -> 0.417`), though far less than in matched `ungated_clr` (`0.753 -> 0.051`). Every Mode-1 and Mode-2 episode initially reached negative posture and had negative mean posture during its far window, but `9/40` in each mode drifted back positive by the final far step (and `9/40` Mode-2 episodes remained non-positive across `return_immediate`, yielding the `0.8163` delayed-recovery spike before `return_post` recovers to `0.5636`).
- **Independent verification ([POST_RUN_REVIEW.md](POST_RUN_REVIEW.md)):** Cold-start `gpt-6.3-astra` verified bit-exact full `--replay` (`-B -O`), dual-mode `--check`, all 31 Lean declarations at Foundation `bd996ab3879e9ecc0c87df4bdaac0313d886297e`, from-scratch RK4 (`<= 2.2e-15`) and adaptive DOP853 (`<= 8.4e-7` pred, continuous capital balance `1.36e-11`), extended 160-episode refinement (`0/160` violations), and independent recomputation of all 62 gated studentized bootstraps (`0` raw/Holm/gate discrepancies).
