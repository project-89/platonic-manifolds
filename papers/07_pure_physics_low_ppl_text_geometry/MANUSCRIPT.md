# Pure-Physics Generative Geometry of Low-Perplexity Text: Non-Abelian Gauge Transport, Split-UV/IR Holonomy Cusps, Busch–Gleason Quantum Document Density, and Möbius-Inverted Schur Multipoles

**Author:** Michael Sharpe (Project 89 / Coherence Lattice)
**Date:** December 7, 2026
**Package:** `platonic-manifolds v0.17.0` (`zero_nn.generative_gauge_lm`, 100% pure stdlib + NumPy)
**Formal Proof Spine:** Lean 4 `Foundation` Waves 27–29 (`12` `.rooted` Rung-0 theorems, `0 sorry`, `[propext, Classical.choice, Quot.sound]`; `3,080` unified nodes on `exp/lean-wave27-dualistic-gauge`)
**Experiment Archive:** `experiments/zero_nn_low_ppl_geometry/` (`EXP-01..EXP-10`, all scripts & frozen JSONs retained)

---

## Abstract

Neural language models achieve low perplexity on natural text by optimizing millions to billions of weights with stochastic gradient descent. We test a different hypothesis: that low-perplexity next-token structure is a **pre-existing natural geometry** of language — decomposable into four analytically extractable physical sectors — that neural networks approximate by brute force.

Using **zero neural networks, zero backpropagation, zero stochastic gradient descent, zero Modified Kneser–Ney (`MKN-4`) tables, zero corpus archive lookup, and zero discrete token-ID ring tables**, we reconstruct the generative geometry of WikiText-103 (`WT-103`, 119.1M training tokens, 50,257-word GPT-2 vocabulary) strictly in closed form via linear algebra, Amari dualistic information geometry, non-Abelian `GL(D)` gauge transport, Busch–Gleason quantum density matrices, and Möbius-inverted Schur-product multipoles. On **untouched sealed `WT-103 data/2`** (`4,917` valid tokens across `20` strided chunks; one-shot bit-for-bit locked from `data/1`, zero test tuning), our unified pure-physics manifold descends monotonically from a Dualistic 4-Lag starting point of **`277.13` PPL** (`[237.5, 320.3]`) to:

1. **`195.93` PPL** (`[163.9, 229.7]`, `-0.3467` nats) **Pure Continuous IR** (`0` cliques, `0` document memory; permuted control `C1 = 249.68`),
2. **`112.30` PPL** (`[88.2, 138.4]`, `-0.9033` nats, `Top-1 = 29.1%`) **Cache-Free Local** (`0` document memory) — **beating exact empirical `data/0` 3-gram (`124.42`), 4-gram (`124.93`), and 5-gram (`130.43`) rulers by `12.1–18.1` PPL on unseen test text**,
3. **`85.72` PPL** (`[68.3, 105.0]`, `-1.1734` nats, `Top-5 = 50.4%`) **Strictly Fixed `O(1)`-Memory Quantum State (`ZERO ring buffer`)** via Zero-Tax Busch–Gleason density $\rho_{\mathrm{doc}}^{\otimes p}$ + deterministic orthogonal `p = 2` Tensor-Sketch Schur operators (cross-article shuffled control `C2 = 128.46`), and
4. **`73.81` PPL** (`95% CI [58.3, 90.8]`, `-1.3230` nats, **`Top-1 = 31.6%`, `Top-5 = 52.5%`**) **Full Pure-Physics Stack** with continuous `S⁵¹¹` Möbius-inverted Schur-product multipoles self-gated by Rényi-2 purity (cross-article shuffled control `C3 = 124.75`).

On `WT-103 data/1` validation (`4,880` valid tokens), the identical equations achieve **`166.28` (Pure Continuous)**, **`89.40` (Cache-Free)**, **`69.41` (Zero-Ring Fixed `O(1)`)**, and **`59.31` PPL (`Top-1 = 34.7%`, `Top-5 = 55.0%`)**, transferring `93.1%` of the total nat gain (`-1.323` vs. `-1.421` nats) out-of-sample. Every structural obstruction and constructive lift — rank saturation, non-Abelian chirality, Busch–Gleason antipodal survival, Schur rank lift, Gauss-law delimiter charge, Möbius multipole telescoping, zero-tax non-negative Born invariance, fixed-memory Tensor-Sketch purity, and zero-drift Split-UV/IR Bayes restoration — is formally proved with `0 sorry` in **12 new kernel-verified Lean 4 Rung-0 theorems (Waves 27–29)**.

---

## 1. Introduction: Discovering Natural Generative Geometry

Earlier work in the `platonic-manifolds` program showed that the *static semantic base manifold* of language and structured finite-group reasoning operators ($S_3, D_4, \mathrm{Aff}(\mathbb{Z}/13\mathbb{Z})$) can be extracted analytically without neural networks. A deeper question remained open: **can pure analytical geometry reconstruct the full *generative* next-token probability field of open-domain natural English prose and break below `100` — and even `75` — perplexity on WikiText-103?**

Rather than guessing heuristics, we began with a surgical bit-budget autopsy (`EXP-01`) of the gap between a rank-512 Amari dualistic 4-lag baseline (`245.52` PPL on `WT-103 data/1`) and empirical high-order trajectories (`86.19` 5-gram, `57.60` 5-gram + 1,200-token document cache). That autopsy revealed that the entire `+1.419`-nat structural deficit splits cleanly into **three orthogonal physical walls** — and a second autopsy at `88.62` PPL (`EXP-07`) exposed the exact micro-structure required to cross into the sub-60 validation / `73.81` sealed test regime.

Our key finding is that low-perplexity natural language is governed by **four orthogonal geometric sectors**:

1. **Non-Abelian Routing Gauge Sector (`GL(D)` Fiber Bundle + Curvature + Gauss Charge):** Frequent routing tokens act as chiral, maximally non-commuting linear operators in `GL(D)` with strong 2-step Yang–Mills field strength, extended across 100% of the vocabulary by spectral `Class-GL` operators and full-rank closed-form hub projections, constrained by Gauss-law delimiter charge conservation.
2. **Renormalized Split-UV/IR Matter & Holonomy Cusps:** Any globally low-rank linear manifold provably saturates on disjoint BPE/idiom cliques. Exact Empirical-Bayes `e`-flat log-ratio residuals restore exact UV holonomy cusps with zero partition-function drift while leaving the smooth IR gauge manifold intact on novel combinations.
3. **High-Rank Busch–Gleason Quantum Document Density & Fixed-Memory `p = 2` Tensor-Sketch (`O(1)` Zero-Ring):** A document is not a rank-1 vector (which suffers antipodal cancellation); it is a high-rank positive-semidefinite quantum density operator $\rho_{\mathrm{doc}}^{\otimes p}$ (`effective rank = 80.9` at `D = 256`) paired with fixed-size nonlinear Hadamard/Tensor-Sketch bipartite operators.
4. **Möbius-Inverted Schur-Product Multipoles Self-Gated by Rényi-2 Purity:** Nested reflection-positive Schur kernels $K^{(m)} = K_1 \odot \cdots \odot K_m$ orthogonalized by exact Möbius subtraction eliminate multi-order double-counting and self-gate via quantum Rényi-2 purity $\mathcal{P}_m = \operatorname{Tr}(\rho_m^2)$.

![Figure 1: Pure-Physics Perplexity Descent on WT-103 data/1 & Sealed data/2](figures/fig1_perplexity_ladder_val_and_sealed.png)

---

## 2. Formal Mathematical & Lean 4 Proof Spine (Waves 27–29)

Every geometric mechanism deployed in `zero_nn.generative_gauge_lm` is backed by a kernel-verified Lean 4 Rung-0 theorem (`0 errors`, `0 warnings`, `0 sorry`, strictly foundational axioms `[propext, Classical.choice, Quot.sound]`, coupled into the upstream Spine `loheRHS` oscillator dynamics and registered via `lake exe gen_views` at `3,080` unified nodes on branch `exp/lean-wave27-dualistic-gauge`).

| Wave & Commit | Lean 4 Module & Registered `.rooted` Theorem | Exact Mathematical Law Proved |
|---|---|---|
| **W27** (`b0e8af8c2`) | `dualistic_amari_support_exclusion_and_multiplicative_dominance` | Amari `m`-flat support exclusion vs. `e`-flat exponential lifting; multiplicative dominance over additive mixtures. |
| **W27** (`b0e8af8c2`) | `disjoint_clique_rank_saturation_and_local_basin_rank_lift` | Rank-$r$ bilinear models provably saturate on $k > r$ disjoint cliques; local basin lift breaks the rank wall. |
| **W27** (`b0e8af8c2`) | `nonabelian_gl_gauge_chirality_polar_separation_and_curvature` | Chiral directed `GL(D)` operators strictly separate from symmetric/polar $O(D)$ projections and carry non-zero Yang–Mills curvature $F(g_1, g_2) = A_{g_1 g_2} - A_{g_1} A_{g_2}$. |
| **W27** (`b0e8af8c2`) | `dense_superposition_interference_wall_vs_sparse_npd_capacity` | Dense linear superposition hits an interference wall while sparse thresholded NPD recovers exact capacity. |
| **W28** (`1b6d8130f`) | `density_matrix_born_vs_vector_ema_cancellation_and_renyi_rank` | Busch–Gleason $\rho_{\mathrm{doc}}^{\otimes p}$ is `PosSemidef`, unit-trace, $O(D)$-invariant, obeys the exact $O(V\cdot D)$ linear-trace identity $\sum_i w_i \langle u_i, \phi\rangle^{2p}$, has exact Rényi-2 effective rank $1/\operatorname{Tr}(\rho^2)$, and survives antipodal cancellation where Vector EMA freezes (`loheRHS = 0`). |
| **W28** (`1b6d8130f`) | `target_schur_intersection_gate_and_entangled_rank_lift` | Target-side Schur product $K_1 \odot K_2$ annihilates single-lag distractors, preserves `PosSemidef`, and lifts singular additive sums ($\det(A+B)=0 \to \det(A\odot B)=1$). |
| **W28** (`1b6d8130f`) | `gauss_law_delimiter_charge_conservation_and_scope_closure` | Loop-closure charge & $\mathbb{Z}_2$ quote-parity conservation, forbidden-closure exclusion on $q = 0$, and invariance under nested balanced sub-scopes. |
| **W28** (`1b6d8130f`) | `bipartite_two_site_density_associative_echo_and_crosstalk_bound` | Bipartite 2-site `PosSemidef` density operator with $O(D)\times O(D)$ invariance and exponential distractor clearance $\le (\sum_{i\neq j_0} w_i)\,\rho^{2p}$ (concrete Pythagorean $p=1 \to p=2$ transition). |
| **W29** (`124643a1d`) | `mobius_schur_multipole_inversion_and_no_double_counting` | Nested Schur multipoles $K^{(j)}$ obey exact Möbius telescoping $\sum K_\perp^{(j)} = K^{(0)} \le 1$ vs. factor-$(m+1)$ additive overcounting; Noisy-OR retention $\prod(1-a_j) > 0$ bounds novel-ending surprise. |
| **W29** (`124643a1d`) | `nonneg_excess_born_zero_unseen_tax_and_salience_preservation` | Salience-gated non-negative Born $s\log(1+cb) \ge 0$ leaves unseen and closed-class hub pairwise log-odds 100% invariant; Soft Dirichlet Floor guarantees universal NLL ceiling $-\log(\varepsilon\, p_{\mathrm{bg}})$. |
| **W29** (`124643a1d`) | `tensor_sketch_hadamard_schur_factorization_and_fixed_memory_purity` | Fixed-memory Hadamard/Tensor-Sketch factorizes Schur kernels exactly with `PosSemidef` Gram closure, reduces `O(1)` Nadaraya–Watson operators to kernel averages, and yields exact fixed-memory Rényi-2 purity $\|\hat{v}\|^2 = \sum q_i^2$. |
| **W29** (`124643a1d`) | `two_step_holonomy_split_uv_ir_and_full_rank_hub_routing_lift` | Split-UV/IR log-ratio $\Delta_2$ restores exact Bayes posteriors with zero partition-function drift ($\sum p_{\mathrm{ir}} e^{\Delta_2} = 1$), vanishes identically on exact IR or novel contexts, suppresses Gibbs ringing, and pairs with complementary pivot covering + full-rank $\mathbb{R}^H$ hub lift overcoming rank-$r < H$ bottlenecks. |

---

## 3. Experimental Discovery Arc (`EXP-01` → `EXP-09` on `WT-103 data/1`)

All exploratory measurements fit strictly on `WT-103 data/0` (119.1M tokens) and evaluate on `WT-103 data/1` (`4,880` valid tokens across `20` strided `250`-token chunks with `1,200`-token causal warm-up; sealed `data/2` remained untouched until `EXP-10`).

### 3.1 Bit-Budget Autopsy & Unsupervised Non-Abelian Gauge Discovery (`EXP-01`–`EXP-03`)
`EXP-01` decomposed the `+1.419`-nat gap from Dualistic 4-Lag (`245.52` PPL) to Exact 5-gram + 1,200-token Doc Cache (`57.60` PPL) into:
- **Wall #1 (`+0.501` nats):** Lag-1 rank-512 bilinear saturation (`283.77 → 171.95`), `64%` concentrated in BPE/lexical cliques of ranks `501–20,000`.
- **Wall #2 (`+0.691` nats):** Non-Abelian multi-token order (`171.95 → 86.19`); additive lags 2–4 capture only `21%` of this gain, and every single top-15 culprit is a routing token (`' the'`, `' and'`, `' of'`, `' to'`, `'s'`, `' in'`, `' a'`, `' ('`, `' was'`, `' ='`, `' as'`, `' ,'`, `' "'`).
- **Wall #3 (`+0.403` nats):** Document episodic recurrence (`69.8%` of tokens seen earlier in the 1,200-token article; `30.7%` exact bigram/trigram repeats).

In `EXP-02`, closed-form Hankel extraction of `GL(192)` operators $A_g$ on the top `256` routing tokens (`53.2%` of tokens) spontaneously self-sorted English grammar without any labels (Figure 2):
- **Parallel-Copy Operators:** `' and'` (`copy = 0.787`, `PR = 25.6`), `' or'` (`copy = 0.749`, `PR = 25.4`), `' ,'` (`copy = 0.449`).
- **Reset Barriers:** `' .'` (`chi2 = 0.155`, `sig1 = 0.206`), `'\n'`.
- **Chiral Skew Shifts:** `' not'` (`99.7%` skew), `' his'` (`98.7%`), `' the'` (`98.3%`), `' in'` (`97.8%`), `' "'` (`97.5%`).
- **Rank-1 Involution:** `' ='` (`PR = 1.13`, `copy = -0.404` — Wikipedia section header reflection `= = Title = =`).
- **Maximally Non-Abelian Commutators:** `||[A, B]||_F / ||{A, B}||_F = 0.960` for `(' of', ' the')`, `0.941` for `(' in', ' the')`, `0.964` for `(' (', ' the')`, `0.983` for `(' .', ' the')` and `(' to', ' be')`.

Held-out `data/1` PPL dropped `245.52 → 210.43` (`-0.1542` nats; gauge slice `301.74 → 227.20`, `-0.2838` nats). Critically, restricting $A_g$ to orthogonal Polar $O(D)$ lost `75%` of the gain (`236.08`), transposing $A_g^\top$ degraded performance (`248.39`, `+0.0116`), and permuting gauge identities hurt sharply (`255.62`, `+0.0403`). `EXP-03` extended this to directed `GL(256)` (`G = 320`) + 2-step chain operators $A_{g_1 g_2}$ with mean Yang–Mills curvature ratio $\|A_{g_1 g_2} - A_{g_1}A_{g_2}\|_F / \|A_{g_1 g_2}\|_F = 0.995$, showing Matter (`top-32` cliques) and Gauge are `94.4%` orthogonally additive (`169.24` cache-free, beating full-rank empirical bigram `171.95`).

![Figure 2: Unsupervised Non-Abelian GL(192) Operator Anatomy & Commutators](figures/fig2_nonabelian_gauge_operator_anatomy.png)

### 3.2 Quantum Document Density, Target Schur Gate, Gauss Charge & Cracking Sub-100 PPL (`EXP-04A`–`EXP-06C`)
- **`EXP-04A` (Schur Gate):** Zero-parameter target-side Schur intersection $K_1 \odot K_2$ lowered PPL `245.52 → 236.43` (`-0.0377` overall, **3× stronger on the content slice at `-0.0611` nats**), while smooth global `40×40` Kronecker tensors proved real (`-0.0112`, permuted `+0.0005`) yet `16×` weaker than discrete per-token `GL(256)` jumps.
- **`EXP-04B` & `EXP-05` (Busch–Gleason Born Density & Gauss Charge):** Representing a document as a high-rank PSD density matrix $\rho_{\mathrm{doc}}^{\otimes p}$ (`effective rank = 80.9` at `D = 256`) beat rank-1 Vector Bell EMA by **`3.8×`** on identical embeddings (`HK-128`: `-0.1166` vs. `-0.0305`; `Sem-96`: `-0.1352` vs. `-0.0478`; `+log mix`: `207.55` zero ring; Figure 3A). Using the exact $O(V\cdot D)$ linear-trace identity $\operatorname{Tr}(\rho_t^{\otimes p} E_v^{\otimes p}) = \sum_\tau w_\tau \langle \phi_v, \psi_\tau\rangle^{2p} / W_t$ (`500×` faster, bit-exact), `EXP-05` scaled to `D = 512` (`137.74` zero-ring; `115.97` + ring). Non-Abelian Gauss-law delimiter charge (`( )`, `" "`, `= =`) cut closing-delimiter PPL `14.7 → 8.9` (`-0.502` nats).
- **`EXP-06B` & `EXP-06C` (Cracking Sub-100 PPL):** Fixing a Split-UV/IR denominator normalization bug discovered in `EXP-06` and introducing entropy-gated Born coupling, surprisal-whitened dual `512×512` bipartite channels $M_1, M_2$, and continuous `D = 512` Schur-product multipoles (`m = 1..4`) self-gated by exact Rényi-2 purity smashed sub-100 PPL on `WT-103 data/1`: **`185.15` Pure Continuous → `141.48` Cache-Free → `112.14` Zero-Ring → `88.62` PPL Full (`m = 1..2`)** and **`88.84` (`m = 1..4`, `Top-1 = 28.9%`, `Top-5 = 49.5%`)**, revealing an emergent monotonic Rényi-2 purity ladder (`0.464 → 0.742 → 0.841 → 0.919`; Figure 3B).

![Figure 3: Busch-Gleason Born vs Vector EMA & Emergent Renyi-2 Purity Hierarchy](figures/fig3_quantum_density_born_and_renyi_purity.png)

### 3.3 Second Residual Autopsy (`EXP-07`), Parallel Tracks A/B/C (`EXP-08A/B/C`), and Grand Fusion (`EXP-09`)
`EXP-07` dissected the remaining `4.484` nats of `88.62` PPL and uncovered four actionable geometric defects (Figure 4A):
1. **Unseen-Token Log-Born Tax & Negative-Log Blowup:** Negative-shifted log-Born inflicted a `+0.36` nat tax on the `30.2%` of tokens unseen in the document (`Doc 0: 1,230 → 1,771` PPL) and degraded Top-50 hubs (`14.6 → 15.6`) & punctuation (`9.3 → 11.1`), while stacked negative logits caused 25-nat single-token blowups (`T* = 1.11–1.18`).
2. **Exact `48.0%` 3-Site Repeat Law:** Recurring 3-site document prefixes continued with the same ending `48.0%` of the time (`299/623`, where `m = 1..4` improved PPL `2.8 → 1.9`) and branched `52.0%` of the time (`703 → 1,066`), proving that additive `a1 + a2 + a3 + a4` double-counting caused `Arm 7 (88.84) > Arm 6 (88.62)`.
3. **`55.6% / 44.4%` Split of the `+0.338` Nat Local Order-2→3 Gap:** `55.6%` (`+0.188` nats) sat on Top-512 gauge pivots (left-context rank saturation), and `44.4%` (`+0.150` nats) sat on the `38.8%` uncovered content/BPE pivots with zero `GL(256)` transport; the single largest target bucket was Top-50 routing hubs (`+0.101` nats).
4. **Honest Scope-Stack Audit:** Immediately post-`)` tokens represent only `0.6%` of text (`+0.0077` global nats), confirming it is a secondary surgical effect rather than the primary bottleneck.

Launching three parallel tracks targeting defects (1)–(3) produced immediate, clean gains (Figure 4B):
- **Track A (`EXP-08A`, zero new capacity):** Disjoint `data/0` temperature calibration (`T* = 1.087`), soft Dirichlet floor, zero-tax non-negative salience-gated Born, and **Möbius-inverted Schur multipoles** drove `88.84 → 79.83` PPL (`Top-1 = 29.2%`, `Top-5 = 50.1%`) and `112.14 → 101.12` Zero-Ring (`C3` shuffled `143.88`).
- **Track B (`EXP-08B`, closing the local Order-2→3 gap):** 100% vocabulary IR `Class-GL(128)` + full-rank closed-form Gauge-to-Hub Routing (`R^{128} → R^{512}`) drove Pure Continuous to **`166.28` PPL** (beating exact empirical bigram `172.32` with zero cliques/memory; `C1 = 180.01`); adding renormalized Split-UV/IR 2-step holonomy cusps drove Cache-Free Local to **`99.94` PPL**, Zero-Ring to **`80.32` PPL**, and Full Stack to **`65.63` PPL** (`Top-1 = 32.6%`, `Top-5 = 53.2%`, `C2 = 112.90`).
- **Track C (`EXP-08C`, fixed `O(1)` memory, zero ring buffer):** Deterministic orthogonal `p = 2` Tensor-Sketch Schur channels (`M_1, M_2, M_3`, fixed `512 × 2048` states) + isotropic `S^{511}` rare-BPE separation cracked sub-100 PPL with **zero ring buffer (`99.17` PPL)** even on the old `128.8` local backbone (`C1 = 149.36`).
- **Grand Fusion (`EXP-09`):** Unifying Tracks A + B + C + 3-step Split-UV/IR cusps pushed `WT-103 data/1` to **`166.28` (Pure Cont.) → `89.40` (Cache-Free, `Top-5 = 50.6%`) → `69.41` (Zero-Ring Fixed `O(1)`, `Top-5 = 52.7%`) → `59.31` PPL (Full Grand, `Top-1 = 34.7%`, `Top-5 = 55.0%`)**, nearly matching the `57.60` PPL empirical `5-gram + 1,200-tok Doc Cache` oracle from `EXP-01`.

![Figure 4: EXP-07 Autopsy & Tracks A/B/C -> EXP-09 Grand Fusion](figures/fig4_autopsy_and_tracks_fusion.png)

---

## 4. One-Shot Sealed `WT-103 data/2` Test Certification (`EXP-10`)

Locking the `EXP-09` equations bit-for-bit (zero tuning, zero peeking, all operators and cusps fitted strictly on `WT-103 data/0`), we executed a single certification pass across `20` strided chunks of untouched sealed `WT-103 data/2` (`286,178` test tokens, `4,917` valid evaluated tokens) alongside `2,000`-resample chunk-level 95% bootstrap confidence intervals, exact `data/0` empirical 2–5-gram rulers, and three negative controls:

| Operating Regime / Control | Sealed `data/2` NLL | Sealed `data/2` PPL | 95% Chunk CI | Δnats vs Dual4 | Sealed Top-1 / Top-5 | `data/1` Val PPL |
|---|---:|---:|---:|---:|---:|---:|
| *Empirical `data/0` 2-gram / 3-gram* | — | *`191.16` / `124.42`* | — | — | — | *`172.32` / `100.86`* |
| *Empirical `data/0` 4-gram / 5-gram* | — | *`124.93` / `130.43`* | — | — | — | *`97.09` / `100.97`* |
| 0. Base Dualistic 4-Lag | `5.6245` | `277.13` | `[237.5, 320.3]` | `+0.0000` | `19.5% / 37.1%` | `245.52` |
| 1. **Pure Continuous IR** (`Class-GL + Hub-Route`, `0` cliq, `0` mem) | `5.2778` | **`195.93`** | `[163.9, 229.7]` | `-0.3467` | `22.1% / 41.0%` | `166.28` |
| 2. Cache-Free Local (`1+2`-Step UV Cusps) | `4.8019` | `121.74` | `[97.7, 147.3]` | `-0.8226` | `26.9% / 47.1%` | `99.94` |
| 3. **Cache-Free Local (`1+2+3`-Step UV Cusps, `0` doc mem)** | `4.7211` | **`112.30`** | `[88.2, 138.4]` | **`-0.9033`** | **`29.1% / 48.7%`** | `89.40` |
| 4. Zero-Ring Fixed Quantum (`Linear M512` only) | `4.4581` | `86.32` | `[68.5, 105.8]` | `-1.1664` | `30.7% / 49.7%` | `71.73` |
| 5. Zero-Ring Fixed Quantum (`p = 2` Tensor-Sketch only) | `4.4857` | `88.74` | `[70.9, 108.6]` | `-1.1387` | `30.5% / 49.9%` | `70.93` |
| 6. **Zero-Ring GRAND Fixed `O(1)` Quantum (`0` ring!)** | `4.4511` | **`85.72`** | `[68.3, 105.0]` | **`-1.1734`** | **`30.6% / 50.4%`** | `69.41` |
| 7. **FULL GRAND Pure-Physics (`Möbius Schur m = 1..4`)** | **`4.3014`** | **`73.81`** | **`[58.3, 90.8]`** | **`-1.3230`** | **`31.6% / 52.5%`** | `59.31` |
| C1. `[Ctrl]` Permuted IR Gauge + Hub-Route (`Arm 1`) | `5.5202` | `249.68` | `[210.0, 292.7]` | `-0.1043` | `19.8% / 38.6%` | `215.33` |
| C2. `[Ctrl]` Cross-Article Shuffled Doc (`Arm 6`, 0-Ring) | `4.8556` | `128.46` | `[101.1, 157.9]` | `-0.7688` | `27.8% / 46.7%` | `102.56` |
| C3. `[Ctrl]` Cross-Article Shuffled Doc (`Arm 7`, Full) | `4.8263` | `124.75` | `[98.2, 153.8]` | `-0.7982` | `27.8% / 47.5%` | `98.85` |

Three certification properties stand out:
1. **Superior Out-of-Sample Generalization vs. Discrete N-Grams:** Sealed `data/2` is intrinsically `+0.12 to +0.25` nats harder than `data/1` (Dual4 `245.5 → 277.1`, 3-gram `100.9 → 124.4`, 5-gram `101.0 → 130.4`). Yet `Arm 3` (**`112.30` PPL**, zero document memory) beats `data/0` 3-gram, 4-gram, and 5-gram by **`12.1–18.1` PPL**, confirming that continuous IR gauge geometry bridges unseen test contexts where discrete n-grams overfit.
2. **Entire 95% Confidence Interval Strictly Sub-100:** Full Grand certifies at **`73.81` PPL `[58.3, 90.8]`** (`93.1%` of the `data/1` nat improvement transfers cleanly with zero tuning), and Fixed `O(1)` Zero-Ring certifies at **`85.72` PPL** (`Top-5 = 50.4%`).
3. **Airtight Controls:** Permuting IR gauge/hub operators costs `+0.242` nats (`195.9 → 249.7`); scrambling the document state costs `+0.405` nats in Zero-Ring (`85.7 → 128.5`) and `+0.525` nats in Full Grand (`73.8 → 124.8`).

---

## 5. Honest Scientific Boundaries & Open Frontiers

1. **Gap to Modern Deep Transformers (`~15–30` PPL on WT-103):** A `73.8` sealed / `59.3` validation pure-physics manifold is a decisive milestone for zero-NN analytical geometry, yet modern multi-layer Transformers reach `~15–30` PPL on WikiText-103. The remaining `~0.9–1.3` nats correspond to **multi-step path-ordered Wilson lines** ($\psi_t = \operatorname{norm}(A_{w_t}\psi_{t-1} + B x_{w_t})$ tracking long-range grammatical subjects and semantic state across 10–100 tokens), **cross-sentence discourse coreference**, and **compositional world knowledge** beyond depth-3 holonomy cusps.
2. **Closed-Form UV Cusps vs. Pure Continuous Operators:** Our Pure Continuous IR tier (`166.3` val / `195.9` sealed, beating bigram with zero cliques) still sits `~0.56` nats above our UV-renormalized local tier (`89.4` val / `112.3` sealed). Compressing sparse UV cusps into local-basin non-Abelian charts or multi-scale wavelet bases remains a compelling mathematical target.
3. **Evaluation Scope:** `EXP-01..EXP-10` evaluated `20 × 250`-token strided slices (`4,880` val / `4,917` test tokens) with chunk-level bootstrap CIs. Full-pass evaluation across all `286,178` tokens of `data/2` and non-Wikipedia prose/code domains is a straightforward engineering follow-up using `zero_nn.generative_gauge_lm`.

---

## 6. Reproducibility & Software Availability

The entire framework is packaged as a standalone pure-NumPy module in `platonic-manifolds v0.17.0` (`zero_nn/generative_gauge_lm.py`), verified by `tests/test_generative_gauge_lm.py` (`8/8` tests, `120/120` repo-wide) and `< 1 s` CPU verification via:

```bash
python papers/07_pure_physics_low_ppl_text_geometry/reproduce.py
python papers/07_pure_physics_low_ppl_text_geometry/generate_figures.py
pytest -q
```
