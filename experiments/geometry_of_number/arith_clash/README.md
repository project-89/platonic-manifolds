# R-X9 · Arithmetic Curvature: The Clash of Addition and Multiplication on a Living Gauge Lattice

## Story Emerging from the Data

### What we were testing

Earlier chapters of this notebook discovered a strange boundary: if you give a lattice only multiplication facts, you can swap the names of different primes without breaking a single product. Nothing in multiplication alone tells you which prime is smaller or forces curved geometry.

Addition and multiplication, however, refuse to take turns peacefully. Adding one and then doubling lands one step further ahead than doubling first and adding one. That tiny discrepancy — the clash between stepping and scaling — is the engine of number theory. In **R-X9**, we dropped a genuinely living three-sector lattice (where anonymous site positions, internal rotation operators, and connecting bonds all evolve continuously together with no neural networks, no supplied labels, and no coordinates) into three kinds of scrambled modular arithmetic worlds:

1. **Corrupted prime worlds:** Can the living lattice discover how addition and multiplication twist around each other in a higher-dimensional curved space, recover withheld arithmetic facts and unseen combinations, and use its own bond-pruning threshold to starve planted false observations to zero — beating classical methods, flattened controls, and memoryless robust rivals?
2. **Prime versus composite worlds:** When you gradually widen the space the lattice lives in, does a composite world break apart early along its hidden prime factors while a prime world stays locked until its full symmetry room opens?
3. **Anonymous multi-prime worlds:** When several unnamed multiplication rules act alongside addition on the same scrambled numbers, does the twist between them let the lattice figure out which multiplier is which — and put them in exact numerical order — only after it receives enough dimensional room to accommodate orientation-reversing turns?

### Did it pass, fail, or come back mixed?

**It came back mixed: an honest registered `FAIL` on our strict six-gate conjunction (`4/6` gates passed), independently audited as `VERIFIED WITH CAVEATS`, alongside striking, causally verified discoveries about curved arithmetic geometry, dynamic bond memory, and orientation lifting.**

Four of the six pre-registered gates passed cleanly:
- **Physics, conservation, and convergence passed** across every monitored living trajectory and step-halving check.
- **Corrupted prime fields passed decisively:** the living curved lattice beat every single classical method and every ablated control, while a flat or ordinary two-dimensional circular lattice collapsed completely.
- **Causal bond memory passed cleanly:** transplanting the exact same bond strengths onto scrambled edges while starting from the identical mid-run state severely damaged arithmetic recovery, showing that *where* the living lattice grows or prunes its bonds causally carries its knowledge of truth versus falsehood.
- **Anonymous multiplier ordering passed completely:** once given one extra parity dimension, every single scrambled world recovered the exact identities and numerical order of all three hidden multipliers without a single mistake.

Two gates missed on genuine, mechanistically revealing boundaries:
- **Against memoryless robust gauge flows:** living bonds crushed convex Huber flow on geometric accuracy of the twist law and drove false-edge weights almost all the way to zero — yet Huber tied the living lattice on discrete top-1 arithmetic accuracy, and the living lattice's clear accuracy lead over memoryless Tukey flow narrowly missed our strict statistical cutoff because of two heavy-tailed reversals.
- **Prime versus composite spectroscopy:** the prime world behaved exactly as predicted (staying frustrated until snapping straight to perfection at full dimension), and the composite world did unlock early — yet in the intermediate space, a handful of composite worlds settled into a smaller single-factor shadow rather than the full two-factor split, dragging down average accuracy and factor balance below the pre-set composite threshold.

### Mechanically, why did it behave that way?

**1. Why curved space and living bonds worked together:**
Flat couplings and ordinary flat circular rotations commute with one another — they literally cannot represent operations whose order matters without collapsing distinct numbers together. Lifting the operators into higher-dimensional non-commuting rotations gave addition and multiplication room to twist into a genuine non-Abelian geometry. Inside that curved space, true arithmetic edges reinforced each other into a coherent skeleton while planted lies clashed with the global loop structure. Under Foundation's bond-update law, discordant edges fell below the critical survival threshold and withered away toward zero, leaving behind a clean, low-distortion twist between addition and multiplication. When we froze the bonds, froze the rotations, flattened the gauge, or scrambled which edges owned which strengths mid-flight, the lattice lost its ability to separate truth from falsehood.

**2. Why the memoryless rivals revealed a subtle distinction:**
A memoryless Huber flow shares the exact same curved space and unsupervised restarts, and on raw top-1 guessing it kept pace with the living lattice. Because Huber never completely zeros out outliers, however, planted lies stayed alive at roughly a fifth of true bond strength and steadily biased the twist law between addition and multiplication. Living bonds amputated those lies nearly completely, cutting the typical twist error by more than an order of magnitude. At the same time, inspecting individual reversals showed that *finding* a clean geometric arrangement and *selecting* the best restart from an unsupervised score are two separate challenges: even when one restart reached a perfect arithmetic solution, the unsupervised energy score occasionally preferred an imperfect restart with slightly higher total capital. Climbing capital and achieving predictive capability remain distinct.

**3. Why composite worlds split into three geometric families:**
When a composite world enters the intermediate six-dimensional space, most worlds spontaneously split into the exact perpendicular two-factor geometry predicted by the Chinese Remainder Theorem — matching the ideal factor product to numerical precision. Yet a smaller fraction discovered an even simpler, perfectly self-consistent escape hatch: collapsing every number onto its remainder modulo the larger prime factor alone. That four-dimensional quotient satisfies every single observed relation cleanly while deliberately throwing away the smaller factor! Meanwhile, a few worlds settled into a frustrated primitive configuration. Because the unsupervised flow only rewards explaining observed edges without distinguishing a faithful map from a lower-dimensional factor quotient, those quotient solutions mixed with the full factor splits and spoiled the mean composite gate.

**4. Why adding one single dimension unlocked every hidden multiplier:**
On the seven-element world, multiplying by two splits the non-zero numbers into two even three-cycles, which fit inside six-dimensional orientation-preserving rotations cleanly. Multiplying by three or five, however, weaves all six non-zero numbers into a single odd six-cycle that reverses orientation — mathematically forbidden inside six-dimensional proper rotations. In six dimensions, the lattice mastered multiplying by two while stumbling badly on three and five. Adding just one extra dimension gave the odd multipliers a spare axis to flip their sign back to positive orientation; every single world snapped immediately to perfection, separating and ordering all three unnamed multipliers purely from how strongly each one twisted addition.

### What this tells us to try next

Both honest misses point directly to the same deeper question: **objective selection and distinguishability in a living geometry.** Free coherence capital reliably guides the lattice onto clean algebraic solutions, yet it cannot by itself tell a faithful two-factor representation apart from a lower-dimensional prime quotient that explains the same visible facts, nor always pick the cleanest restart in a corrupted world. The natural next pre-registered study should pair living gauge ascent with an explicit distinguishability or counterfactual readout (testing whether an unsupervised criterion that rewards separating distinct sites without cheating prevents prime-quotient collapse in composite rings and eliminates restart-selection reversals under corruption) — and then extend the anonymous multiplier test to larger moduli where multiple primes share orientation parity.

---

## Technical Details & Receipts

- **Evidence tiers:** `PRELIMINARY / EXPLORATORY` (confirmatory empirical run, overall registered verdict **`FAIL — 4/6 gates passed`**) · `PROVEN (Lean 4)` (39 declarations in [arith_clash_proof/ArithClash.lean](../arith_clash_proof/ArithClash.lean), `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).
- **Independent post-run audit:** **`VERIFIED WITH CAVEATS`** by fresh cold-start `gpt-6.3-astra` (`xhigh`) — archived verbatim in [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md) (`0` scientific blockers; independent from-scratch RK2 + DOP853 physics reconstruction, 40-point GL quadrature across 1,124 endpoints, Fourier decomposition, SVD orientation check, and exact recomputation of all 734 aggregate metrics, 33 primary tests, 3 secondary diagnostics, and 6 gate verdicts).
- **Locked pre-run source commit (`platonic-manifolds`):** `58f047e87d1ca597741a89c04e088c2f4c75cad1`
- **Immutable raw archive commit:** `d9edc9a05417847f9bc2b5d9d949a4df6577e321` (70 files: 65 `.npz` archives, 4 `.json` receipts, `receipts.sha256`; *note:* the archive commit subject says "67 NPZ outputs" by typo, while the actual committed inventory is 65 `.npz` + 4 `.json` + 1 manifest = 70 files).
- **Pinned Foundation commit (Lean verification):** `8ba896d6a1a05bea18e46e680930f38a9d06ddd2` (Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`, Lean `v4.31.0-rc1`)
- **Pre-run source bundle SHA-256:** `575ea19c5b62072f6cab7b829525db567700c46062715736f99b1b6e72fdc5a5`
- **Deterministic archive manifest (`receipts.sha256`) SHA-256:** `6d8863a059359ec3b9153d289a4ed265c8a21a925b574787033423ce0967a8d5`
- **Genuine full bit-exact replay (`-B -O` at `PIN`):** `PASS locked genuine full deterministic replay (65 NPZ archives + JSON reports bit-exact)`
- **Protocol, reviews, figure, and replay:** [PROTOCOL.md](PROTOCOL.md) · [Pre-run reviews (R1–R3)](REVIEW.md) · [Independent post-run audit (`VERIFIED WITH CAVEATS`)](POST_RUN_REVIEW.md) · [REPLAY.md](REPLAY.md) · [Interactive comparison](../../../results/geometry_of_number/arith_clash/comparison.html) · [SHA256SUMS](../../../results/geometry_of_number/arith_clash/SHA256SUMS)

### 1. Pre-Registered Gate Verdicts (144 Disjoint Confirmatory + Dev Worlds)

Splits (`dev` 20, `eval_a` 60, `eval_b` 32, `eval_c` 32) use strictly disjoint production seeds (`200001..200144`), independent anonymous relabelings, and zero supplied coordinates or labels. Hyperparameters for `ungated_clr` (`c_drive=0.75`), `huber_flow` (`m_delta=0.25`), `tukey_flow` (`m_delta=1.60`), `huber_irls_procrustes` (`delta=0.50`), and `tukey_irls_procrustes` (`delta=1.50`) were selected strictly on `dev_f13 + dev_f19`. Primary inference uses deterministic 100,000-draw stratified studentized null-centered bootstraps (Splits A–B and Gate 6 commutator error), exact two-sided McNemar (`Gate 6` ordering), and exact finite-sample bounded-mean e-values (`lam = 0.95`, `Gate 6` bounded accuracy endpoints) with gate-wise Holm–Bonferroni correction (`p_holm < 0.01`).

| Gate | Verdict | Sub-checks | Summary |
|---|---|---:|---|
| **Gate 1 — Physics, Conservation, Restoration & Refinement** | **PASS** | 12 / 12 | `min_dF_all = +1.9901e-6 > 0` across all 972 monitored living trajectories (Split A + every dim of Splits B & C); `balance_err = 3.48e-13`; `ortho_err = 2.01e-13`; `det_err = 3.18e-13`; `norm_err = 3.33e-16`; `restored_k == live` (`0.0`); `causal_fork_pre_int == 0.0`; `causal_fork_sorted_k == 0.0`; `dt=0.04→0.02` refinement (`world_ids=[0,7,14,21]`): `coarse_vs_eval = 0.0`, `Δarith = 0.0`, `Δalign = 5.61e-6`, `Δcomm = 2.58e-6`, `fine_min_dF = +3.63e-6`. |
| **Gate 2 — Corrupted Prime Fields vs. 11 Rivals + Abelian Collapse** | **PASS** | 13 / 13 | `live` achieves `arith_acc = 96.60%` (`54/60` worlds 100%-exact, `F_13 = 99.27%`, `F_19 = 93.93%`) and `g_exact = 95.0%` vs `abelian_so2 = 0.0%`; beats all 5 classical non-oscillator baselines and all 6 ablated controls (`+30.06` to `+91.90` pts, all `p_holm = 0.00011`). |
| **Gate 3 — Dynamic CLR vs. Memoryless Robust Gauge Flows** | **FAIL** | 2 / 3 | Beats `huber_flow` (`m_delta=0.25`) on Yang–Mills commutator fidelity (`0.305` vs `0.719`, median `0.045` vs `0.631` = `14×`, `p_holm = 0.00556`) and lie-weight suppression (`0.048` vs `0.232`, median `0.006` vs `0.218` = `36×`, `p_holm = 0.00030`). Secondary diagnostic: `huber_flow` ties `live` on top-1 accuracy (`97.54%` vs `96.60%`, `p = 0.707`). Beats `tukey_flow` (`m_delta=1.60`) by `+9.26` pts (`96.60%` vs `87.34%`, `54/60` vs `33/60` perfect), but misses `p_holm < 0.01` by `0.00079` (`p_raw = p_holm = 0.01079`). |
| **Gate 4 — Causal Bond Memory (Matched Pre-Intervention Fork)** | **PASS** | 5 / 5 | Sharing bit-identical step-1500 `(Q, R, K, F)` and exact per-operator sorted `K`: `live_fork = 96.75%` (`comm 0.365`), `preserved_k_held = 94.81%` (`comm 0.827`), `scrambled_k_held = 36.82%` (`comm 3.039`, all 3 paired tests `p_holm = 0.00003`); `AUC_K = 0.9885 >= 0.85`; `lie_weight_ratio = 0.0476 <= 0.30`. |
| **Gate 5 — Prime vs. Composite Dimensionality Spectroscopy** | **FAIL** | 5 / 12 | Prime $\mathbb{F}_{17}$ jumps from `60.42%` (`0/16` perfect) at `SO(6)` to `100.00%` (`16/16` perfect, `PR = 8.00`, `comm = 0.030`) at `SO(9)` (`arith` `p_holm = 0.00010`, `obs_align` `p_holm = 0.00016`, `comm` `p_raw = 0.00256`, `p_holm = 0.01362`). Composite $\mathbb{Z}_{15} = 3 \times 5$ unlocks at `SO(3)` (`obs_align 0.906` vs `0.790`, `p_holm = 0.00455`; `crt_mod3 = +0.752`, `p_raw = 0.00227`, `p_holm = 0.01362`) and `SO(6)` (`obs_align 0.995` vs `0.958`, `p_holm = 0.00010`), but misses the `80%` floor (`75.76%`) and 5 further Holm checks because `3/16` worlds settled into mod-5 / near-mod-5 quotients (`PR = 4.00`). |
| **Gate 6 — Determinant Lifting & Anonymous Multiplier Ordering** | **PASS** | 8 / 8 | Across 32 fresh scrambled $\mathbb{F}_7$ worlds with anonymous `{×2, ×3, ×5}`: `SO(2)` gives `32.64%` (`0/32` exact order); `SO(6)` shows the topological determinant split (`×2 = 100.0%` vs `×3, ×5 = 18.75%`, diff `+81.25%`, exact e-value `p_holm = 2.88e-7`); lifting `+1D` to `SO(7)` yields **`100.00%` accuracy (`32/32`) and `32/32` (`100.0%`) exact multiplier recovery & ordering `[2, 3, 5]`** (`comm 2.179 → 0.201`, `p_holm = 2.00e-5`; exact McNemar vs `SO(2)` `p_holm = 2.79e-9`; all 4 exact e-values `p_holm <= 0.00108`). |

### 2. Complete Split A Arm Table (60 Corrupted Prime Fields: 30 $\mathbb{F}_{13}, g=3$ + 30 $\mathbb{F}_{19}, g=7$)

| Arm | Pooled `arith_acc` | `F_13` | `F_19` | `100%` Worlds | `held_add` | `held_mul` | `zshot` | `held_align` | `comm_err` (med) | `g_exact` | `AUC_W` | `W_lie/W_true` (med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`live` (Living CLR + SO(6))** | **96.60%** | **99.27%** | 93.93% | 54/60 | 94.72% | 97.22% | 97.86% | **0.961** | **0.305 (0.045)** | 95.0% | 0.989 | **0.048 (0.006)** |
| `restored_k` (bit-exact verify) | 96.60% | 99.27% | 93.93% | 54/60 | 94.72% | 97.22% | 97.86% | 0.961 | 0.305 (0.045) | 95.0% | 0.989 | 0.048 (0.006) |
| `huber_flow` (`m_delta=0.25`) | **97.54%** | 97.22% | **97.86%** | **55/60** | **95.56%** | **98.33%** | **98.73%** | 0.930 | 0.719 (0.631) | **98.3%** | **0.991** | 0.232 (0.218) |
| `live_fork` (matched step-1500) | 96.75% | 99.27% | 94.22% | 52/60 | 93.61% | 98.33% | 98.30% | 0.966 | 0.365 (0.065) | 95.0% | 0.990 | 0.054 (0.009) |
| `preserved_k_held` (fork) | 94.81% | 96.41% | 93.22% | 47/60 | 88.33% | 98.33% | 97.77% | 0.927 | 0.827 (0.572) | 90.0% | 0.985 | 0.165 (0.124) |
| `tukey_flow` (`m_delta=1.60`) | 87.34% | 89.32% | 85.37% | 33/60 | 78.89% | 90.00% | 93.14% | 0.827 | 1.264 (0.982) | 80.0% | 0.962 | 0.359 (0.325) |
| `ungated_clr` (`c_drive=0.75`) | 66.55% | 69.79% | 63.30% | 5/60 | 54.72% | 65.28% | 79.64% | 0.628 | 2.375 (2.359) | 63.3% | 0.500 | 1.000 (1.000) |
| `huber_irls_procrustes` (`d=0.5`) | 64.68% | 73.80% | 55.57% | 17/60 | 51.94% | 65.83% | 76.28% | 0.583 | 2.026 (1.879) | 63.3% | 0.899 | 0.566 (0.522) |
| `frozen_k` (`K ≡ 1`) | 56.75% | 56.41% | 57.10% | 0/60 | 40.83% | 53.06% | 76.37% | 0.527 | 2.390 (2.384) | 51.7% | 0.500 | 1.000 (1.000) |
| `tukey_irls_procrustes` (`d=1.5`) | 54.03% | 69.62% | 38.44% | 15/60 | 46.11% | 47.78% | 68.20% | 0.526 | 2.287 (2.601) | 48.3% | 0.844 | 0.395 (0.334) |
| `fixed_alt_procrustes` | 42.75% | 47.69% | 37.82% | 1/60 | 26.11% | 40.83% | 61.32% | 0.356 | 2.856 (2.922) | 38.3% | 0.500 | 1.000 (1.000) |
| `scrambled_k_held` (fork) | 36.82% | 40.43% | 33.21% | 1/60 | 20.28% | 35.28% | 54.90% | 0.334 | 3.039 (3.140) | 26.7% | 0.495 | 1.023 (1.065) |
| `transition_table` | 23.24% | 24.15% | 22.34% | 0/60 | 5.83% | 4.17% | 59.73% | — | — | 43.3% | — | — |
| `frozen_r` (gauges fixed) | 14.79% | 15.85% | 13.73% | 0/60 | 3.89% | 8.33% | 32.16% | 0.015 | 3.463 (3.458) | 3.3% | 0.609 | 0.746 (0.777) |
| `spectral_procrustes` | 11.82% | 15.64% | 7.99% | 0/60 | 10.28% | 10.00% | 15.17% | 0.054 | 3.607 (3.640) | 0.0% | 0.500 | 1.000 (1.000) |
| `abelian_so2` (Abelian gauge) | 9.12% | 8.85% | 9.40% | 0/60 | 2.22% | 11.39% | 13.75% | 0.207 | 1.428 (1.880) | **0.0%** | 0.548 | 0.878 (0.878) |
| `frozen_q` (spins fixed) | 7.96% | 10.09% | 5.84% | 0/60 | 6.67% | 3.06% | 14.16% | -0.028 | 3.342 (3.347) | 6.7% | 0.555 | 0.824 (0.710) |
| `flat_living` (`R ≡ I`) | 4.70% | 5.00% | 4.41% | 0/60 | 0.83% | 6.39% | 6.89% | -0.026 | 0.000 (0.000) | 0.0% | 0.548 | 0.891 (0.923) |

### 3. Split B Dimensionality Spectroscopy & Three-Family `Z_15 SO(6)` Decomposition

| Ring & Gauge | `arith_acc` | `obs_align` | `held_align` | `comm_err` | `g_exact` | `PR` | `crt_mod3` | `crt_mod5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prime $\mathbb{F}_{17}$ (`SO(2)`) | 7.84% | 0.724 | -0.070 | 1.562 | 0.0% | 1.99 | — | — |
| Prime $\mathbb{F}_{17}$ (`SO(3)`) | 11.76% | 0.790 | -0.150 | 2.145 | 18.8% | 2.96 | — | — |
| Prime $\mathbb{F}_{17}$ (`SO(6)`) | 60.42% | 0.958 | 0.518 | 1.371 | 93.8% | 5.76 | — | — |
| **Prime $\mathbb{F}_{17}$ (`SO(9)`)** | **100.00%** | **1.000** | **1.000** | **0.030** | **100.0%** | **8.00** | — | — |
| Composite $\mathbb{Z}_{15}$ (`SO(2)`) | 6.94% | 0.717 | -0.136 | 2.065 | 0.0% | 1.99 | +0.015 | -0.133 |
| Composite $\mathbb{Z}_{15}$ (`SO(3)`) | 20.49% | **0.906** | 0.406 | 1.187 | 37.5% | 2.45 | **+0.752** | -0.179 |
| Composite $\mathbb{Z}_{15}$ (`SO(6)`) | 75.76% | **0.995** | 0.919 | 0.589 | 93.8% | 5.60 | +0.120 | +0.563 |
| Composite $\mathbb{Z}_{15}$ (`SO(9)`) | 97.71% | 0.999 | 0.932 | 1.137 | 100.0% | 7.22 | +0.038 | +0.005 |

*Independent Fourier & Gram decomposition of the 16 `Z_15 SO(6)` endpoints (verified in [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md)):*
- **10/16 worlds** (`0, 1, 3, 4, 6, 7, 11, 13, 14, 15`): exact CRT direct sum $\mathbb{Z}_3 \oplus \mathbb{Z}_5$ (`arith_acc = 1.0000`, `obs_align = 1.0000`, `comm_err = 0.0000`, `PR = 6.000`, `crt_mod3 = +1/3`, `crt_mod5 = +2/3`, matching the ideal Gram matrix within `1.45e-13`).
- **3/16 worlds** (`2, 8, 9`): mod-5 / near-mod-5 quotient solutions (`obs_align = 1.0000`, `PR = 4.000`, `>= 99.99957%` Fourier energy in the order-5 sector, `crt_mod5 = +1.250`, `crt_mod3 = -0.250`, mean `arith_acc = 16.30%`; World 8 ideal-Gram discrepancy `2.31e-5`).
- **3/16 worlds** (`5, 10, 12`): frustrated primitive order-15 configurations (`obs_align = 0.968–0.973`, `PR = 5.882`, `96.01–96.67%` Fourier energy in primitive order-15 modes, mean `arith_acc = 54.44%`).

### 4. Split C Determinant Lifting & Anonymous Multiplier Recovery (32 Scrambled $\mathbb{F}_7$ Worlds)

| Gauge | `arith_acc` | `held_add` | `held_mul` | `×2` (even) | `×3, ×5` (odd) | `zshot` | `comm_err` | `PR` | Exact `[2, 3, 5]` Order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SO(2)` | 32.64% | 6.25% | 65.63% | 62.50% | 67.19% | 26.04% | 1.756 | 1.954 | 0 / 32 (0.0%) |
| `SO(6)` | 71.97% | 81.25% | 45.83% | **100.00%** | **18.75%** | 88.84% | 2.179 | 5.768 | 26 / 32 (81.25%) |
| **`SO(7)` (+1D)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **0.201** | **6.002** | **32 / 32 (100.0%)** |

### 5. Required Interpretation Boundaries (from Independent Post-Run Audit)

- **Capital $\neq$ capability:** Every monitored living trajectory strictly increased free coherence capital (`min_dF = +1.99e-6`), including restarts and quotient states that achieved low arithmetic accuracy.
- **Equal reporting of `huber_flow` and restart selection:** `huber_flow` matched `live` on discrete accuracy (`97.54%` vs `96.60%`, `p = 0.707`) while retaining `21.8%` median lie weight and `14×` higher median commutator error; general accuracy superiority over memoryless robust flows is not established. Unsupervised restart selection materially affected individual worlds (e.g., `tukey_flow` found a perfect restart in `F_13` world 29 that its own objective rejected; pre-intervention selection differed from final-objective `live` in `12/60` worlds).
- **Composition query overlap:** In Split A, `1,372/1,920` composition queries had both constituent transitions individually observed (while the composed operation itself remained withheld).
- **Scope of Split C:** Gate 6 establishes exact recovery of the tested anonymous multiplier identities `{2, 3, 5}` on $\mathbb{F}_7$ via determinant lifting (from which numerical ordering follows); it does not establish a general mechanism for discovering primality or ordering arbitrary primes.
- **Numerical bond floor:** The implementation enforces `k_floor = 1e-9` (reached by some `SO(2)` and ablated trajectories); the continuous Lean ascent theorem applies to the unmodified positive-bond flow.
