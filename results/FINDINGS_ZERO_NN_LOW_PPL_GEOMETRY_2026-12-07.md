# Findings Ledger: Pure-Physics Generative Geometry of Low-Perplexity Text (`EXP-01..EXP-10`, `2026-12-07`)

> **Core Philosophy:** *No AI, No Neural Networks, All Physics, Math, and Geometry.*
> Low-perplexity English text generation is not an opaque neural phenomenon — it decomposes analytically into four orthogonal geometric sectors discovered directly from co-occurrence and causal document streams via pure linear algebra, Amari information geometry, non-Abelian gauge transport, Busch–Gleason quantum density matrices, and Möbius-inverted Schur-product multipoles.

- **Package Release:** `zero_nn v0.17.0` ([`zero_nn/generative_gauge_lm.py`](../zero_nn/generative_gauge_lm.py), [`tests/test_generative_gauge_lm.py`](../tests/test_generative_gauge_lm.py), `100%` pure stdlib + NumPy, zero `scipy`/`torch`).
- **Experimental Archive (all scripts & raw JSONs retained):** [`experiments/zero_nn_low_ppl_geometry/`](../experiments/zero_nn_low_ppl_geometry/) (`15` scripts + `15` raw JSON files).
- **Lean 4 Formal Proof Spine (`+12` `.rooted` Rung-0 theorems; `0 sorry`, `0 warnings`, `[propext, Classical.choice, Quot.sound]`):**
  - Wave 27 (`b0e8af8c2`, `3,072` nodes): `Foundation/Rung0_Substrate/DualisticAmariGaugeAndRankSaturationLaws.lean`
  - Wave 28 (`1b6d8130f`, `3,076` nodes): `Foundation/Rung0_Substrate/QuantumDensityBornSchurAndGaussChargeLaws.lean`
  - Wave 29 (`124643a1d`, `3,080` nodes): `Foundation/Rung0_Substrate/MobiusSchurTensorSketchAndHolonomyCuspLaws.lean`
- **Paper Preprint:** [`papers/07_pure_physics_low_ppl_text_geometry/`](../papers/07_pure_physics_low_ppl_text_geometry/) (`MANUSCRIPT.md`, `reproduce.py`, `generate_figures.py`, 300-DPI PNG/SVG figures).

---

## 1. Headline Certified Results (`WT-103 data/0` 119M → Sealed `data/2` Test & `data/1` Val)

Strictly zero neural networks, zero SGD, zero `MKN-4`, zero corpus archive lookup, zero discrete token-ID ring tables, zero tuning on sealed `WT-103 data/2` (`4,917` valid tokens across `20` strided chunks of `286,178` test tokens; `data/1` validation has `4,880` valid tokens across `20` strided chunks).

| Tier / Operating Regime | Sealed `data/2` PPL | Sealed 95% Chunk CI | Sealed Δnats vs Dual4 | Sealed Top-1 / Top-5 | `data/1` Val PPL | `data/1` Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| *Empirical `data/0` 2-gram Ruler* | `191.16` | — | — | — | `172.32` | — |
| *Empirical `data/0` 3-gram Ruler* | `124.42` | — | — | — | `100.86` | — |
| *Empirical `data/0` 4-gram Ruler* | `124.93` | — | — | — | `97.09` | — |
| *Empirical `data/0` 5-gram Ruler* | `130.43` | — | — | — | `100.97` | — |
| **0. Dualistic 4-Lag Baseline** | `277.13` | `[237.5, 320.3]` | `+0.0000` | `19.5% / 37.1%` | `245.52` | `20.2% / 37.3%` |
| **1. Pure Continuous IR** *(0 cliques, 0 memory)* | **`195.93`** | `[163.9, 229.7]` | `-0.3467` | `22.1% / 41.0%` | **`166.28`** | `23.1% / 41.2%` |
| **2. Cache-Free Local (`1+2`-Step UV)** *(0 doc mem)* | `121.74` | `[97.7, 147.3]` | `-0.8226` | `26.9% / 47.1%` | **`99.94`** | `28.0% / 48.4%` |
| **3. Cache-Free Local (`1+2+3`-Step UV)** *(0 doc mem)* | **`112.30`** | `[88.2, 138.4]` | **`-0.9033`** | **`29.1% / 48.7%`** | **`89.40`** | **`30.3% / 50.6%`** |
| **4. Zero-Ring Fixed Quantum (`Linear M512` only)** | `86.32` | `[68.5, 105.8]` | `-1.1664` | `30.7% / 49.7%` | `71.73` | `32.1% / 52.3%` |
| **5. Zero-Ring Fixed Quantum (`p = 2` Tensor-Sketch)** | `88.74` | `[70.9, 108.6]` | `-1.1387` | `30.5% / 49.9%` | `70.93` | `32.3% / 52.6%` |
| **6. Zero-Ring GRAND Fixed `O(1)` Quantum (0 ring!)** | **`85.72`** | `[68.3, 105.0]` | **`-1.1734`** | **`30.6% / 50.4%`** | **`69.41`** | **`32.6% / 52.7%`** |
| **7. FULL GRAND Pure-Physics (`Möbius Schur m = 1..4`)** | **`73.81`** | **`[58.3, 90.8]`** | **`-1.3230`** | **`31.6% / 52.5%`** | **`59.31`** | **`34.7% / 55.0%`** |
| **C1. `[Ctrl]` Permuted IR Gauge + Hub (`Arm 1`)** | `249.68` | `[210.0, 292.7]` | `-0.1043` | `19.8% / 38.6%` | `215.33` | `20.6% / 38.2%` |
| **C2. `[Ctrl]` Cross-Article Shuffled Doc (`Arm 6`, 0-Ring)** | `128.46` | `[101.1, 157.9]` | `-0.7688` | `27.8% / 46.7%` | `102.56` | `29.3% / 48.6%` |
| **C3. `[Ctrl]` Cross-Article Shuffled Doc (`Arm 7`, Full)** | `124.75` | `[98.2, 153.8]` | `-0.7982` | `27.8% / 47.5%` | `98.85` | `29.4% / 49.4%` |

### Core Certification Findings
1. **Out-of-Sample Generalization:** Sealed `data/2` is intrinsically `+0.12 to +0.25` nats harder than `data/1` (Dual4 `245.5 → 277.1`; 3-gram `100.9 → 124.4`; 5-gram `101.0 → 130.4`), yet **93.1% of the total gain transfers cleanly** (`-1.3230` nats on sealed `data/2` vs `-1.4206` nats on `data/1`), with the entire 95% confidence interval (`[58.3, 90.8]`) strictly sub-100 PPL.
2. **Cache-Free Beats Every Empirical N-Gram Order on Sealed Test:** `Arm 3` (**`112.30` PPL**) outperforms `data/0` 3-gram (`124.42`), 4-gram (`124.93`), and 5-gram (`130.43`) by **`12.1–18.1` PPL** with zero document memory, showing smooth continuous IR gauge geometry generalizes where discrete n-grams fracture.
3. **Sub-90 PPL Certified with Zero Ring Buffer (`O(1)` Fixed Memory):** `Arm 6` certifies at **`85.72` PPL** (`Top-5 = 50.4%`) using strictly constant-size quantum states (`ZeroTaxBorn512 + M512 + p = 2 Tensor-Sketch`).
4. **Airtight Controls:** Permuting IR gauge/hub operators degrades `Arm 1` by `+0.242` nats (`195.9 → 249.7`); swapping cross-article document state degrades Zero-Ring by `+0.405` nats (`85.7 → 128.5`) and Full Grand by `+0.525` nats (`73.8 → 124.8`).

---

## 2. Complete Experiment Progression (`EXP-01` → `EXP-10`)

| Exp | Script & JSON | Key Question & Discovery | Headline Metric (`data/1`, except `EXP-10` sealed `data/2`) |
|---|---|---|---|
| **EXP-01** | `exp01_wt103_val_bit_budget_autopsy` | Exact bit-budget decomposition from Unigram (`1533.0`) → Dual4 (`245.52`) → Exact 2g (`171.95`, **Wall #1:** `+0.501` nats rank-512 saturation) → Exact 5g (`86.19`, **Wall #2:** `+0.691` nats non-Abelian order; top culprits all routing tokens) → 5g+DocCache (`57.60`, **Wall #3:** `+0.403` nats). | Identified the 3 exact geometric walls (`+1.419` nats total). |
| **EXP-02** | `exp02_gauge_hankel_operator_extraction` | Closed-form `GL(192)` Hankel extraction on top `256` routing tokens (`53.2%` text). Unsupervised self-sorting: Parallel-Copy (`' and'` `copy=0.787`, `' or'` `0.749`, `' ,'` `0.449`), Reset (`' .'` `chi2=0.155`), Chiral Skew (`' not'` `99.7%`, `' the'` `98.3%`, `' "'` `97.5%`), Rank-1 Involution (`' ='` `PR=1.13, copy=-0.404`), Commutators `||[A,B]||/||{A,B}|| = 0.90–0.98`. | `245.52 → 210.43` (`-0.154` nats; gauge slice `301.7 → 227.2`); Polar `O(D)` loses 75% (`236.1`); Transposed hurts (`248.4`); Permuted hurts (`255.6`). |
| **EXP-03** | `exp03_prefix_suffix_hankel_and_matter_gauge` | Directed `GL(256)` (`G=320`) + 2-Step Chain `A_{g1 g2}` + Yang–Mills Curvature 2-Form `F = A_{12} - A_1 A_2` (`mean ||F||/||A_{12}|| = 0.995`). Matter(32) + Gauge are `94.4%` orthogonally additive! | Pure cont `201.28`; Matter+Gauge+Chain `169.24` (beats full-rank bigram `171.95`); + `O(D)` ring `111.67`. |
| **EXP-04A** | `exp04a_schur_os_entangled_multilag` | Zero-param Target-Side Schur Gate `K_1 (.) K_2` vs smooth `40×40` Kronecker tensor (`Sym²` + `Λ²`). | Target Schur `245.52 → 236.43` (`-0.0377` all; **3× stronger on content slice `-0.0611`**); global Kron real (`-0.0112`, C2 perm `+0.0005`) but `16×` weaker than per-token `GL(256)`. |
| **EXP-04B** | `exp04b_busch_gleason_density_matrix_kraus` | Busch–Gleason quantum document density matrix `Tr(rho_doc E_v)` vs Vector Bell EMA on identical embeddings + Non-Abelian Gauss-law delimiter charge. | Born beats Vector EMA **3.8×** (`HK-128`: `-0.1166` vs `-0.0305`; `Sem-96`: `-0.1352` vs `-0.0478`; `+log mix`: **`207.55`** zero ring). Gauss charge cuts closing-delimiter PPL **`14.7 → 8.9` (`-0.502` nats)**. |
| **EXP-05** | `exp05_unified_matter_gauge_born_density_fusion` | Exact `O(V·D)` linear-trace identity for `rho^(x p)` (`500×` faster, bit-exact). Monotonic fusion across `D = 96 → 256 → 512` (`eff rank = 80.9` at `D = 256`!). | Zero-ring `137.74`; Full `115.97` (`Top-5 = 46.8%`); C1 perm `164.70`; C2 shuf doc `230.97`. |
| **EXP-06 / 06B** | `exp06` & `exp06b_sub100_exact_split_uv_ir_fusion` | `EXP-06` hit `185.15` pure cont & exposed a 1-line Split-UV/IR normalization bug (`rt` missing in denominator). `EXP-06B` fixed it with exact Empirical-Bayes `e`-flat log-ratio cliques (`L1+L2`). | Pure cont **`185.15`**; CF `143.36`; Zero-ring `128.26`; Full **`101.30`** (`Top-1 = 26.7%`). |
| **EXP-06C** | `exp06c_sub100_schur_multipole_renyi_purity` | Entropy-gated Born512 + Dual `512×512` whitened `M_1, M_2` + Continuous `D=512` Schur-Product Multipoles (`m = 1..4`) self-gated by **Rényi-2 purity** (`0.464 → 0.742 → 0.841 → 0.919`). | **Shattered 100 PPL:** CF `141.48`, Zero-ring `112.14`, Full `m = 1..2` **`88.62`**, `m = 1..4` `88.84` (`Top-1 = 28.9%`, `Top-5 = 49.5%`, C3 shuf `181.18`). |
| **EXP-07** | `exp07_sub90_residual_bit_budget_autopsy` | Surgical X-ray of `88.62` PPL: exposed (1) `T* = 1.11–1.18` over-confidence + `+0.36` nat unseen-token `e_born` tax + 25-nat negative-log blowups, (2) exact `55.6% / 44.4%` split of `+0.338` local gap (`Top-512` vs uncovered `38.8%` pivots; `#1` target = Top-50 hubs `+0.101` nats), (3) `48.0%` 3-site repeat law explaining `Arm 7 > Arm 6` double-counting (`2.8 → 1.9` same vs `703 → 1066` diff), (4) honest scope-stack audit (`0.6%` post-`)`). | Unlocked the entire `88.6 → 59.3` drop via exact data-driven physics. |
| **EXP-08A** | `exp08a_zero_tax_born_floor_mobius_schur` | Track A (ZERO new capacity): disjoint `data/0` calibration (`T* = 1.087`), soft Dirichlet floor, zero-tax non-negative salience-gated Born, and exact **Möbius-inverted Schur multipoles** (`m = 1..4`). | CF `128.89`, Zero-ring `101.12`, Full Möbius `m = 1..4` **`79.83`** (`Top-1 = 29.2%`, `Top-5 = 50.1%`, C3 shuf `143.88`). |
| **EXP-08B** | `exp08b_ir_class_gauge_and_uv_holonomy_cusps` | Track B: 100% vocabulary IR `Class-GL(128)` + full-rank closed-form Hub-Routing (`R^{128} → R^{512}`) + renormalized Split-UV/IR 2-step holonomy cusps. | Pure cont **`166.28`** (beats bigram `172.3`!); CF **`99.94`** (sub-100 cache-free!); Zero-ring **`80.32`**; Full **`65.63`** (`Top-1 = 32.6%`, `Top-5 = 53.2%`, C2 `112.90`). |
| **EXP-08C** | `exp08c_fixed_memory_p2_bipartite_zero_ring_sub90` | Track C (ZERO ring buffer!): deterministic orthogonal `p = 2` **Tensor-Sketch Schur** fixed `O(1)`-memory channels (`M_1, M_2, M_3`) + isotropic `S^{511}` rare-BPE separation. | **Sub-100 Zero-Ring even on old `128.8` local backbone:** **`99.17`** vs linear `M512` `102.86` (C1 shuf `149.36`). |
| **EXP-09** | `exp09_grand_fusion_sub60_pure_physics` | Grand Fusion (Tracks A + B + C + 3-step Split-UV/IR cusps + Isotropic `S^{511}` Möbius Schur Ring). | Pure cont `166.28`, CF **`89.40`** (`Top-5 = 50.6%`), Zero-ring **`69.41`** (`Top-5 = 52.7%`), Full **`59.31`** (`Top-1 = 34.7%`, `Top-5 = 55.0%`, C3 `98.85`). |
| **EXP-10** | `exp10_sealed_wt103_data2_certification` | **One-shot bit-for-bit locked certification on sealed `WT-103 data/2`** (`4,917` valid tokens, 95% chunk bootstrap CIs, exact `data/0` n-gram rulers, 3 controls). | Pure cont `195.93`, CF **`112.30`** (beats 3g/4g/5g `124–130`!), Zero-ring **`85.72`**, Full **`73.81` `[58.3, 90.8]`** (`Top-1 = 31.6%`, `Top-5 = 52.5%`, C3 `124.75`). |

---

## 3. Lean 4 Formalization Spine (12 New `.rooted` Rung-0 Theorems)

All 12 theorems are kernel-verified with `0 errors`, `0 warnings`, `0 sorry`, strict foundational axioms `[propext, Classical.choice, Quot.sound]`, coupled into upstream Spine `loheRHS`, and registered via `lake exe gen_views` (`3,068 → 3,080` nodes on branch `exp/lean-wave27-dualistic-gauge`):

1. **Wave 27 (`b0e8af8c2`, `DualisticAmariGaugeAndRankSaturationLaws.lean`):**
   - `dualistic_amari_support_exclusion_and_multiplicative_dominance`
   - `disjoint_clique_rank_saturation_and_local_basin_rank_lift`
   - `nonabelian_gl_gauge_chirality_polar_separation_and_curvature`
   - `dense_superposition_interference_wall_vs_sparse_npd_capacity`
2. **Wave 28 (`1b6d8130f`, `QuantumDensityBornSchurAndGaussChargeLaws.lean`):**
   - `density_matrix_born_vs_vector_ema_cancellation_and_renyi_rank`
   - `target_schur_intersection_gate_and_entangled_rank_lift`
   - `gauss_law_delimiter_charge_conservation_and_scope_closure`
   - `bipartite_two_site_density_associative_echo_and_crosstalk_bound`
3. **Wave 29 (`124643a1d`, `MobiusSchurTensorSketchAndHolonomyCuspLaws.lean`):**
   - `mobius_schur_multipole_inversion_and_no_double_counting`
   - `nonneg_excess_born_zero_unseen_tax_and_salience_preservation`
   - `tensor_sketch_hadamard_schur_factorization_and_fixed_memory_purity`
   - `two_step_holonomy_split_uv_ir_and_full_rank_hub_routing_lift`
