---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-fiber-bundle-50k-lm-001
version: 1.1.0
last_updated: 2026-11-30
status: active
author: Antigravity
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: convergence-ledger-001
    relationship: informs
related_docs:
  - doc_id: preregistration-fiber-bundle-50k-lm-001
    relationship: evaluates
  - doc_id: findings-organ4-procrustes-50k-001
    relationship: extends

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: fiber-bundle, coherence-capital, procrustes-gauge, modified-kneser-ney, wikitext-103, zero-nn, conv-014

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: v1.1.0 post-Opus-R1 remediation closing P1-1 (non-standard 4-gram relabeling + post-hoc true recursive MKN-4 82.14 PPL reference) and P2-1..P2-5 (H3 renormalization split, complete grid-edge disclosures, 5-step causality note, test-split provenance wording, H2 wording).
---

# Full 50,257-Token WikiText-103 Fiber-Bundle Pure-Physics Hybrid Language Model (`zero_nn v0.5.0`)

**Date:** 2026-11-30 (`v1.1.0`, post-Opus-5.5 Round-1 remediation)  
**Philosophy & Scope:** Zero neural networks, zero backpropagation, zero autograd, zero SGD, zero discrete token-ID article caches, and zero LLM supervision. Every continuous representation (`CC_dirJW_p0.5` `U_out, W_in`), train-unigram background mean $\bar{u}_{\text{train}}$, orthogonal operator bank (`K_op = 2,000` in $O(128)$), and exact symbolic count table (`MKN-2`, `MKN-3`, non-standard `4-gram -> MKN-3`) is constructed analytically from the `119,085,169`-token WikiText-103 `train` split (`V = 50,257`).  
**Evaluation Hygiene Disclosure (`P2-4`):** This study is the **first evaluation of these Fiber-Bundle arms on the 60-article WikiText-103 `test` split previously scored in `CONV-013`** (whose `107.86` PPL single-discount KN-3 reference and `277,498` transition count were cited in the preregistration). The preregistration SHA-256 (`d43bc69b4c23...`) was recorded inside `val_calibration_fiber_bundle_50k.json` at `08:35:23Z` prior to test evaluation (`08:36:33Z -> 08:53:28Z`); all `15/15` provenance SHA-256 digests across calibration and results match the untouched files on disk.

**Primary Receipts:**
- Preregistered protocol (SHA-256 recorded in calibration receipt prior to test run): `experiments/zero_nn_e7_frontier/PREREGISTRATION_FIBER_BUNDLE_50K_LM.md` (`d43bc69b4c23...`)
- Strictly `train`+`val` calibration receipt & verbatim log: `val_calibration_fiber_bundle_50k.json` (`3164dc720492...`), `run_calibrate_fiber_bundle_50k_val.log`
- Test results & verbatim log: `results_fiber_bundle_50k_lm.json` (`fiber_bundle_50k_lm_1.0.0`, UTC `2026-11-30T08:36:33Z -> 08:53:28Z`), `run_fiber_bundle_50k_lm.log`
- Independent adversarial audits (Claude Opus 5.5 Round 1 `CONDITIONAL PASS` & Round 2 **`PASS: 0 P0, 0 P1`**, run after Claude Fable 5.2 reached its weekly usage cap at `10:04Z` following `CONV-013` R3 & Track B R2 `PASS`): `OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md`, `OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R2_2026-11-30.md`
- Pure NumPy/SciPy library module & unit tests (`zero_nn v0.5.0`, `43/43` `pytest` PASS): `platonic-manifolds/zero_nn/fiber_bundle_lm.py`, `platonic-manifolds/tests/test_fiber_bundle_lm.py`

---

## Executive Summary

We lift the Organ 4B Fiber-Bundle decomposition (`Base_contractive ⊕ Fiber_isometric`, `d427`) to the **full `50,257`-token GPT-2 BPE Directed Jordan–Wielandt Coherence Capital Atlas (`CC_dirJW_p0.5`, `d = 128` per fiber)** across all `60` complete WikiText-103 `test` Wikipedia articles partitioned into `20` strictly article-disjoint chunks (`0` split articles, `277,498` transitions). Every continuous hyperparameter was locked strictly on the `60`-article WikiText-103 `val` split (`242,366` transitions; `test` discarded on load and never read).

### Headline Verdicts (`12 / 12` Pre-Registered Contrasts PASS After Holm-12 — With `P1-1` / `P2-1` Scoped Quantitatively)

1. **Tier 1 — Standalone Pure-Continuous Zero-NN LM (Zero Bigram/Trigram Count Tables):**
   - Coupling the train-mean-centered causal article-level Coherence Capital semantic base $b_t \in S^{127}$ (`decay_lambda = 0.995`, uniform weighting, strictly reset at article boundaries) to the isometric $O(128)$ Procrustes syntax fiber $f_t \in S^{127}$ (`sa_fiber_bundle`) lowers full-50K zero-count perplexity from `614.41` (`sa_procrustes_fiber`, `CONV-013`) to **`518.43` PPL** (**`H1: -95.98` PPL, `20/0/0`, `p_holm12 = 2.289e-05`**).
   - **Centered vs. Uncentered Base (`H2`, scoped per `P2-5`):** The centered base helps strongly (`-95.98` PPL), whereas the uncentered base is not useful at any swept $\beta \ge 0.5$ (`sa_fiber_bundle_uncentered` hit its bottom grid edge $\beta_{\text{base}} = 0.5$ and scored `616.59` PPL, virtually identical to fiber-only `614.41` PPL; `H2: -98.16` PPL, `20/0/0`, `p_holm12 = 2.289e-05`).
   - **Renormalize + Re-$\beta$ + Spherical Nematic Relaxation (`H3`, scoped per `P2-1`):** `sa_fiber_bundle_plus_relax` (`gamma_nem = 16.0`, `6` steps; `100.0%` rows moved, tangent gradient norm reduced `0.101645 -> 0.000669`, renormalized combined query with $\beta = 10.5$) reaches **`504.24` PPL** (**`H3: -14.19` PPL, `20/0/0`, `p_holm12 = 2.289e-05`**, `-92.80` PPL below `CONV-013`'s `597.04`). As isolated in Opus 5.5 R1's post-hoc no-relaxation control (`normalized query, γ = 0, β = 10.5` = **`513.14` PPL**), **`-5.29` PPL (`37%`)** comes from unit-renormalization/re-$\beta$ and **`-8.90` PPL (`63%`)** comes from spherical nematic relaxation itself. *(Candid secondary-metric trade-off: standalone Top-1 dips from `11.52%`/`11.56%` to `10.76%`/`10.90%` as topic probability lifts mid- and tail-frequency content tokens.)*

2. **Tier 2 — Exact Full-`50,257`-Token Pure-Physics Hybrid LM (`tau_mkn = 1.0` Strictly Fixed, Exact 50,257-Way Gibbs Normalization, Zero Token-ID Cache):**
   - Exact Chen & Goodman (1999) Modified Kneser–Ney 3-gram (`symbolic_mkn_trigram`, closed-form train discounts `D3 = [0.7502, 1.1747, 1.4160]`, true trigram-continuation lower-order bigrams `D2 = [0.7078, 1.0862, 1.3959]`) achieves **`99.47` PPL** (down from `107.86` single-discount KN-3; `symbolic_mkn3_tempered` also locks `tau* = 1.0` on `val`, and Opus 5.5 R1 verified on chunk 0 that `tau > 1.0` strictly worsens NLL, indicating the gain is not a temperature artifact).
   - **`hybrid_mkn3_full_fiber_bundle` (`tau = 1.0`, `bb = 4.0`, `bf = 2.0`, $\gamma_3$-gated)** reaches **`85.82` PPL (`Top-1 = 27.93%`, `Top-5 = 48.50%`, `MRR = 0.3764`)**, unanimously beating (`20/0/0`, `p_holm12 = 2.289e-05`):
     - `symbolic_kn_trigram_d075` (`107.86` PPL): **`H4: -22.04` PPL**
     - exact Chen–Goodman `symbolic_mkn_trigram` (`99.47` PPL): **`H5: -13.65` PPL**
     - `hybrid_mkn3_random_sphere_null` (`99.53` PPL, `+0.06` worse than `MKN-3`): **`H6: -13.71` PPL**
     - `hybrid_mkn3_static_cc_gated` (`98.98` PPL): **`H7: -13.16` PPL**
     - `hybrid_mkn3_procrustes_fiber_gated` (`98.07` PPL): **`H9: -12.25` PPL**
   - **Topical Generalization vs. Hidden Repetition Cache (Opus 5.5 R1 Row 19 on Chunk 0):** Splitting chunk-0's base-only gain by whether the target token had already appeared in the same article shows the gain is **larger on first occurrences (`+0.100 nats`) than on repeats (`+0.091 nats`)**, which points to continuous topical manifold prediction rather than a hidden token-repetition cache.
   - **Order-4 Result (`H12`, Scoped per `P1-1`):**
     - The pre-registered `symbolic_mkn_4gram` arm (**4-gram MKN interpolated over raw-count `MKN-3`, non-standard**) scores **`85.65` PPL**; `hybrid_mkn4_full_fiber_bundle` (`tau = 1.0`, `bb = 4.0`, `bf = 1.0`, $\gamma_4$-gated) reaches **`76.51` PPL** (`Top-5 = 51.22%`, `MRR = 0.4050`; Top-1 `31.01%` vs `31.07%`), winning `H12` by **`-9.14` PPL** (`ΔNLL = +0.1135`, `20/0/0`, `p_holm12 = 2.289e-05`).
     - **Post-hoc correctly specified recursive Chen & Goodman `MKN-4` reference (`P1-1`):** As measured independently by Claude Opus 5.5 R1 across all `277,498` test transitions using true 4-gram continuation counts at the trigram backoff level (`D3c = [0.814, 1.137, 1.364]`), a **correctly specified recursive Chen & Goodman `MKN-4`** scores **`82.14` PPL** (`3.51` PPL stronger than our non-standard `85.65` baseline, `20/0/0`, `p = 1.907e-06`). Against that **true recursive Chen & Goodman `MKN-4` (`82.14` PPL)**, `hybrid_mkn4_full_fiber_bundle` (`76.51` PPL) **still wins by `-5.63` PPL (`ΔNLL = +0.0716`, `20/0/0`, `p_raw = 1.907e-06`)** — meaning `37%` (`0.0419 / 0.1135` nats) of `H12`'s `-9.14` PPL margin came from the weaker non-standard baseline, while the remaining **`-5.63` PPL (`20/0/0`)** is genuine Fiber-Bundle lift over true recursive `MKN-4`. Likewise, `hybrid_mkn3_full_fiber_bundle` (`85.82` PPL) ties the non-standard 4-gram (`85.65`, `+0.17` PPL, `15/0/5`, `p = 0.294`) while sitting `+3.68` PPL above true recursive `MKN-4` (`82.14`, chunk-level `9/0/11`, `p = 0.52`). Building a fresh hybrid directly on top of true recursive `MKN-4` with its own preregistration and `val` calibration is left for future work.

3. **Candid Mechanism Attribution Inside Exact `MKN-3` Hybrids (`H8`, `H10`, `H11`):**
   - **The contractive Coherence Capital semantic base drives `98.1%` of the `MKN-3` hybrid PPL drop (`98.0%` of the overall NLL drop: `0.1446 / 0.1475` nats; `97.99%` of the chunk-mean NLL drop; `86.08` vs `99.47` PPL, `20/0/0`),** because exact `MKN-3` already memorizes `39,813,099` train trigrams for local syntax while remaining blind to article-level topic structure beyond lag 2.
   - **The backoff-gated $O(128)$ Procrustes syntax fiber delivers a real, statistically significant, but modest incremental lift:** `-1.40` PPL over bare `MKN-3` (`98.07` vs `99.47`, `20/0/0`), **`-0.26` PPL** on top of the semantic base (**`H8`: `85.82` vs `86.08`, `19/0/1`, `p_holm12 = 1.888e-04`**), and small Holm-12 significant wins over Abelian $SO(2)^{64}$ (**`H10`: `-0.14` PPL, `14/0/6`, `p_holm12 = 1.278e-02`**) and count-scaled optimal Ridge (**`H11`: `-0.16` PPL, `14/0/6`, `p_holm12 = 1.278e-02`**). In exploratory contrasts, `hybrid_mkn3_procrustes_fiber_gated` (`98.07`) also edges out `identity_gated` (`98.20`, `-0.13` PPL, `14/0/6`, `p_raw = 0.0296`) and cleanly beats `permuted_fiber_gated` (`98.86`, `-0.79` PPL, `20/0/0`, `p_raw = 1.907e-06`).

---

## 1. Strictly `train`+`val` Calibration & Complete Grid-Edge Disclosures (`P2-2`)

All parameters were locked in `calibrate_fiber_bundle_50k_val.py` (`val_calibration_fiber_bundle_50k.json`, `60` validation articles, `242,366` transitions; `test` discarded on load):
- **Exact Train-Only Modified Kneser–Ney Discounts (Zero `val`/`test` Dependence):**
  - Lower-order true trigram-continuation bigrams (`9,067,907` unique): `D2 = [0.707791, 1.086248, 1.395861]`
  - Full-train trigrams (`39,813,099` unique): `D3 = [0.750154, 1.174730, 1.416012]`
  - Full-train 4-grams (`71,444,407` unique, exact 64-bit packing): `D4 = [0.827869, 1.287114, 1.440382]`
  - *Exact scope label for `symbolic_mkn_4gram` (`P1-1`):* **4-gram MKN interpolated over raw-count `MKN-3` (non-standard)** — the 3-gram level uses raw train trigram counts rather than 4-gram continuation counts (and `hybrid_mkn4_full_fiber_bundle` gates the syntax fiber by $\gamma_4$, which equals `1.0` for unseen 3-gram histories, whereas `MKN-3` hybrids gate by $\gamma_3$). Lowest-order unigram continuation uses $\varepsilon = 10^{-3}$ additive smoothing.
- **Strictly Interior Optima Verified on `val`:**
  - `sa_fb_relax_gamma_nem = 16.0` (strictly interior on first `60,000` val transitions: `4.0 -> 468.52`, `8.0 -> 466.63`, `16.0 -> 464.97`, `32.0 -> 465.99`, `64.0 -> 475.15`) and `sa_fb_relax_beta = 10.5` (interior in `[8.5..12.5]`, locked on the first `60,000` val transitions rather than full `val` — disclosed below).
  - `hybrid_mkn3_sem_base_only_beta = 4.0` (strictly interior on Full `val`: `2.0 -> 88.79`, `3.0 -> 86.40`, `4.0 -> 85.57`, `5.0 -> 86.35`, `6.0 -> 88.92`).
  - Every gated syntax comparator locked an interior optimum on Full `val` (`static_cc = 1.5`, `identity/permuted/abelian/ridge_cs/procrustes = 3.0` in `[0.25..5.0]`), and `hybrid_mkn3_full_fb_beta_fib = 2.0` was interior in `[1.0..4.0]` (`1.0 -> 85.27`, `1.5 -> 85.21`, `2.0 -> 85.21`, `2.5 -> 85.27`).
  - `hybrid_fiber_mode = pure_rot_a100` (pure orthogonal rotation $U_{\text{out}}[w_{t-1}] R_{w_t}$ beat blended $\alpha=0.45$ on `ValSub`: `115.76` vs `115.90`).
- **Complete Grid-Edge & Calibration-Scope Disclosures (`P2-2`):**
  1. `decay_lambda = 0.995` with `sif_a = None` (uniform weighting) sat at the top edge of `[0.90, 0.94, 0.96, 0.98, 0.99, 0.995]` on `ValSub` (`0.990 -> 103.83` vs `0.995 -> 103.74`, near-flat plateau; uniform beat all SIF scales `104.22–104.79`). In that same `ValSub` sweep, the probe `beta = 3.0` was at the bottom edge of `[3.0, 5.0, 7.0, 9.0]` for all `30` `(\lambda, a)` cells, so `(\lambda, a)` was chosen at a pinned probe $\beta = 3.0$.
  2. `hybrid_mkn3_full_fb_beta_base = 4.0` sat at the **bottom edge** of the joint grid `[4.0, 5.0, 6.0, 7.0, 8.0]` on Full `val` (matching the interior `4.0` optimum of `valfull_mkn3_sem_base`, though values `< 4.0` were not tested jointly with `bf > 0`, which is conservative against `H8`).
  3. `sa_fb_uncentered_beta_base = 0.5` sat at the **bottom edge** of `[0.5..4.5]` on Full `val`, and `hybrid_mkn3_random_sphere_beta = 0.25` hit the bottom edge of `[0.25..4.0]` (`98.28` vs `98.27` bare `MKN-3`), as expected for uncentered/noise vectors.
  4. `diag_mkn3_tempered_tau = 1.0` sat at the **top edge** of `[0.82..1.00]` (`0.82 -> 115.91`, ..., `0.98 -> 98.40`, `1.00 -> 98.27`); Opus 5.5 R1 independently verified on chunk 0 that `tau > 1.0` (`1.02, 1.05, 1.10`) strictly worsens NLL (`+0.008, +0.027, +0.073`).
  5. `sa_fb_relax_gamma_nem` (`16.0`) and `sa_fb_relax_beta` (`10.5`) were locked on the **first `60,000` val transitions** (despite a stale inline comment in `calibrate_fiber_bundle_50k_val.py` mentioning Full `val` verification).
  6. `hybrid_mkn4_full_fb_beta_fib = 1.0` hit the **bottom edge** of `[1.0..4.0]` (`bf=1.0 -> 76.54`, `1.5 -> 76.94`, `2.0 -> 77.52`) and `hybrid_mkn4_full_fb_beta_base = 4.0` hit the bottom edge of `[4.0..8.0]` on Full `val`. Furthermore, no separate `hybrid_mkn4_sem_base_only` arm was pre-registered, so `H12` confirms the joint Fiber-Bundle lift at order 4 (almost certainly base-driven given `H8`) without separately decomposing Base vs Fiber at order 4.

---

## 2. Full Held-Out WikiText-103 `test` Results (`60` Articles → `20` Disjoint Chunks, `277,498` Transitions)

### Tier 1: Standalone Pure-Continuous Zero-NN LM (Zero Bigram/Trigram Count Tables)

| Arm | Overall NLL | **Overall PPL** | In-Top-2K PPL (`73.1%`) | Tail PPL (`26.9%`) | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sa_fiber_bundle_plus_relax`** *(renorm + re-$\beta$ + relax)* | **`6.2230`** | **`504.24`** | **`511.91`** | **`483.94`** | `10.90%` | `26.43%` | `0.1862` |
| *`sa_fiber_bundle_norm_only`* *(post-hoc Opus R1, $\gamma=0, \beta=10.5$)* | — | *`513.14`* | — | — | — | — | — |
| **`sa_fiber_bundle`** (`bf=8.0, bb=4.5`) | **`6.2508`** | **`518.43`** | `528.39` | `492.30` | `10.76%` | `26.28%` | `0.1848` |
| `sa_procrustes_fiber_relax` (`CONV-013`) | `6.3920` | `597.04` | `625.03` | `527.11` | **`11.56%`** | **`27.23%`** | **`0.1922`** |
| `sa_procrustes_fiber` (`CONV-013`) | `6.4207` | `614.41` | `650.23` | `526.69` | `11.52%` | `27.03%` | `0.1915` |
| `sa_fiber_bundle_uncentered` (`bf=9, bb=0.5`) | `6.4242` | `616.59` | `656.01` | `520.97` | `11.51%` | `26.97%` | `0.1912` |
| `sa_static_cc` (`CONV-013`) | `6.6742` | `791.75` | `943.10` | `492.11` | `8.83%` | `23.17%` | `0.1595` |
| `sa_sem_base_only` (`bb=6.0`) | `7.0706` | `1,176.90` | `1,229.37` | `1,045.30` | `4.50%` | `16.18%` | `0.1062` |

*Backtracking spherical relaxation telemetry (`sa_fiber_bundle_plus_relax`, $\gamma_{\text{nem}}=16.0$, `6` steps):* `100.0%` rows moved (`277,498 / 277,498`), mean displacement `0.078170`, `1,663,604` accepted substeps / `2,731,224` backtrack rejections, mean energy `-0.924668 -> -0.929355` (`-0.004687`), mean tangent gradient norm **`0.101645 -> 0.000669`** (`152×` reduction).

### Tier 2: Exact Full-50K Symbolic Count References & Pure-Physics Fiber-Bundle Hybrids (`tau_mkn = 1.0`)

| Arm | Overall NLL | **Overall PPL** | In-Top-2K PPL (`73.1%`) | Tail PPL (`26.9%`) | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`hybrid_mkn4_full_fiber_bundle`** (`bb=4, bf=1`, $\gamma_4$-gated) | **`4.3374`** | **`76.51`** | **`91.85`** | **`46.55`** | `31.01%` | **`51.22%`** | **`0.4050`** |
| *`symbolic_mkn_4gram_true_recursive`* *(post-hoc Opus R1 ref)* | — | *`82.14`* | — | — | — | — | — |
| *`symbolic_mkn_4gram`* *(4-gram MKN → raw-count MKN-3, non-std)* | `4.4503` | `85.65` | `104.21` | `50.26` | **`31.07%`** | `50.86%` | `0.4032` |
| *`hybrid_mkn3_full_fb_tempered`* *(diag $\tau=0.95$)* | `4.4497` | `85.60` | `104.43` | `49.86` | `27.88%` | `48.45%` | `0.3759` |
| **`hybrid_mkn3_full_fiber_bundle`** (`bb=4, bf=2`, $\gamma_3$-gated) | **`4.4523`** | **`85.82`** | `104.78` | `49.88` | `27.93%` | `48.50%` | `0.3764` |
| `hybrid_mkn3_sem_base_only` (`bb=4.0`) | `4.4553` | `86.08` | `104.99` | `50.17` | `28.00%` | `48.52%` | `0.3768` |
| `hybrid_mkn3_procrustes_fiber_gated` (`bf=3.0`) | `4.5857` | `98.07` | `122.45` | `53.64` | `27.76%` | `47.87%` | `0.3720` |
| `hybrid_mkn3_identity_gated` (`bf=3.0`) | `4.5870` | `98.20` | `122.53` | `53.79` | `27.74%` | `47.80%` | `0.3719` |
| `hybrid_mkn3_abelian_fiber_gated` (`bf=3.0`) | `4.5871` | `98.21` | `122.67` | `53.65` | `27.76%` | `47.85%` | `0.3720` |
| `hybrid_mkn3_ridge_fiber_gated` (`bf=3.0`) | `4.5874` | `98.23` | `122.56` | `53.84` | `27.76%` | `47.83%` | `0.3720` |
| `hybrid_mkn3_permuted_fiber_gated` (`bf=3.0`) | `4.5937` | `98.86` | `123.79` | `53.64` | `27.77%` | `47.81%` | `0.3719` |
| `hybrid_mkn3_static_cc_gated` (`bf=1.5`) | `4.5950` | `98.98` | `123.74` | `53.95` | `27.74%` | `47.79%` | `0.3717` |
| *`symbolic_mkn_trigram`* *(exact Chen–Goodman)* | `4.5998` | `99.47` | `123.94` | `54.70` | `27.81%` | `47.85%` | `0.3722` |
| *`symbolic_mkn3_tempered`* *(diag $\tau^*=1.0$)* | `4.5998` | `99.47` | `123.94` | `54.70` | `27.81%` | `47.85%` | `0.3722` |
| `hybrid_mkn3_random_sphere_null` (`b=0.25`) | `4.6004` | `99.53` | `124.03` | `54.72` | `27.80%` | `47.85%` | `0.3721` |
| *`symbolic_kn_trigram_d075`* *(`CONV-013` ref)* | `4.6808` | `107.86` | `133.68` | `60.18` | — | — | — |
| *`symbolic_kn_bigram`* *(`CONV-013` ref)* | `5.2254` | `185.94` | `241.85` | `90.99` | — | — | — |

---

## 3. All 12 Pre-Registered Contrasts (Exact `2^20` DP Wilcoxon + Holm-12, `20` Disjoint Chunks)

| ID | Arm A vs Arm B | Mean $\Delta\text{NLL}$ Reduction | Overall $\Delta\text{PPL}$ | Chunk W/T/L | Exact 2-Sided $p$ | **Holm-12 $p_{\text{adj}}$** | Verdict & Scope |
|---|---|---:|---:|---:|---:|---:|---|
| `H1` | `sa_fiber_bundle` vs `sa_procrustes_fiber` | `+0.170707` | **`-95.98`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** |
| `H2` | `sa_fiber_bundle` vs `sa_fiber_bundle_uncentered` | `+0.174158` | **`-98.16`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** *(uncentered hit $\beta=0.5$ floor)* |
| `H3` | `sa_fiber_bundle_plus_relax` vs `sa_fiber_bundle` | `+0.027921` | **`-14.19`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** *(`-5.29` renorm/re-$\beta$, `-8.90` relax)* |
| `H4` | `hybrid_mkn3_full_fiber_bundle` vs `symbolic_kn_trigram_d075` | `+0.228873` | **`-22.04`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** |
| `H5` | `hybrid_mkn3_full_fiber_bundle` vs `symbolic_mkn_trigram` | `+0.148114` | **`-13.65`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** *(exact Chen–Goodman MKN-3)* |
| `H6` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_random_sphere_null` | `+0.148759` | **`-13.71`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** |
| `H7` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_static_cc_gated` | `+0.143225` | **`-13.16`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** |
| `H8` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_sem_base_only` | `+0.002970` | **`-0.26`** | `19/0/1` | `6.294e-05` | **`1.888e-04`** | **PASS** *(modest syntax-fiber lift)* |
| `H9` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_procrustes_fiber_gated` | `+0.133979` | **`-12.25`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** |
| `H10` | `hybrid_mkn3_procrustes_fiber_gated` vs `hybrid_mkn3_abelian_fiber_gated` | `+0.001346` | **`-0.14`** | `14/0/6` | `6.390e-03` | **`1.278e-02`** | **PASS** *(small $O(128)$ edge)* |
| `H11` | `hybrid_mkn3_procrustes_fiber_gated` vs `hybrid_mkn3_ridge_fiber_gated` | `+0.001677` | **`-0.16`** | `14/0/6` | `6.390e-03` | **`1.278e-02`** | **PASS** *(small $O(128)$ edge)* |
| `H12` | `hybrid_mkn4_full_fiber_bundle` vs `symbolic_mkn_4gram` *(non-std)* | `+0.113455` | **`-9.14`** | `20/0/0` | `1.907e-06` | **`2.289e-05`** | **PASS** *(`-5.63` vs true recursive MKN-4 `82.14`)* |

---

## 4. Mandatory Verification Audits & Reproducibility

- **Strict Causality Audit (`P2-3`):** The benchmark script's inline check (`bench_fiber_bundle_50k_lm.py`) tested the **first `5` steps** of test article 0 (`causality_max_future_leak = 0.0e+00`). Independently, Claude Opus 5.5 R1 verified `0.0e+00` across `35,702` pre-mutation rows in `5` real test articles, max `|Δ| = 7.3e-7` over all `277,498` rows against an independent float64 causal EMA, and bit-exact cross-article reset; `tests/test_fiber_bundle_lm.py` verifies bit-exact `b_t` on all pre-mutation rows under whole-suffix mutation, plus bit-exact target NLL on rows whose target is unchanged using a test-built fixed-rotation fiber stand-in.
- **Exact Probability-Sum Normalization:**
  - `20`-context exact float64 audit: `MKN-3 max_sum_err = 2.220e-16`, `MKN-4 (non-std) max_sum_err = 2.220e-16` (independently confirmed across `50` diverse contexts + first `2,048` by Opus 5.5 R1: `<= 5.6e-16`).
  - Full-split `277,498`-transition float32 audit: `MKN-3 max_sum_err = 3.576e-07`, `MKN-4 (non-std) max_sum_err = 3.576e-07`.
- **3-Arm MPS float32 vs CPU float64 Exact Parity (`2,048` transitions):**
  - `sa_fiber_bundle`: `abs_mean_diff = 9.664e-08`, `max_token_diff = 3.559e-06`, `cpu64_gibbs_norm_err = 6.661e-16`
  - `hybrid_mkn3_full_fiber_bundle`: `abs_mean_diff = 1.483e-07`, `max_token_diff = 2.126e-06`, `cpu64_gibbs_norm_err = 1.110e-15`
  - `hybrid_mkn4_full_fiber_bundle`: `abs_mean_diff = 2.317e-07`, `max_token_diff = 2.239e-06`, `cpu64_gibbs_norm_err = 1.110e-15`
- **Verification Commands:**
  ```bash
  cd platonic-manifolds && PYTHONPATH=. pytest -v
  python3 experiments/zero_nn_e7_frontier/calibrate_fiber_bundle_50k_val.py
  python3 experiments/zero_nn_e7_frontier/bench_fiber_bundle_50k_lm.py
  ```
