---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-coherence-capital-50k-wikitext-001
version: 2.0.1
last_updated: 2026-11-29
status: active
author: Antigravity
contributors: []

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: convergence-ledger-001
    relationship: informs
child_docs: []
related_docs:
  - doc_id: zero-nn-platonic-manifold-paper-001
    relationship: extends
  - doc_id: living-platonic-dynamics-paper-001
    relationship: complements

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence_lattice
keywords: coherence-capital, zero-nn, wikitext-103, 50k-vocabulary, sentence-embeddings, platonic-manifold, massive-activation-sink

# SYNCHRONIZATION
last_sync: 2026-11-29
sync_notes: v2.0.1 Fable 5.2 Round-2 PASS (0 P0, 0 P1; 1,004/1,004 non-timing JSON values reproduced independently) with residual P2 wording/disclosure polishes.
---

# Empirical Findings: Full-Vocabulary (`V = 50,257`) Coherence Capital Text Manifold & Zero-NN Sentence Embeddings

**Date:** 2026-11-29 (`v2.0.1`, Fable 5.2 Round-2 **`PASS: 0 P0, 0 P1`**)  
**Package Version:** `zero_nn v0.4.1` ([sparse_coherence_capital.py](file://<workspace>/coherence-lattice/platonic-manifolds/zero_nn/sparse_coherence_capital.py), `33/33` `pytest` passing)  
**Benchmark Script:** [bench_coherence_capital_50k_wikitext.py](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/bench_coherence_capital_50k_wikitext.py)  
**Primary Confirmation Receipt (`v1.2.0`, Fresh Part 2 Holdout):** [results_coherence_capital_50k_wikitext.json](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_coherence_capital_50k_wikitext.json) (`total_wall_s = 1311.23 s`)  
**Audits:** [Round-1 Audit](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/FABLE_AUDIT_COHERENCE_CAPITAL_50K_2026-11-29.md) → [Round-2 Verification Audit (`PASS: 0 P0, 0 P1`)](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/FABLE_AUDIT_COHERENCE_CAPITAL_50K_R2_2026-11-29.md)  
**Preserved Dev-Test Receipts:**
- `v1.0.0` raw unnormalized LLM pooling ([results_coherence_capital_50k_wikitext_v1_rawpool.json](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_coherence_capital_50k_wikitext_v1_rawpool.json))
- `v1.1.0` spherical LLM pooling on dev-test slice ([results_coherence_capital_50k_wikitext_v1_1_devsplit.json](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_coherence_capital_50k_wikitext_v1_1_devsplit.json))  
**Formal Spine:** `Foundation.Rung0_Substrate.CoherenceCapitalPlatonicLohe` (`main @ f24a8f7b4`, `19` zero-sorry Lean 4 theorems, standard axioms only)

---

## Executive Summary

We evaluate whether the Lean-proved **Coherence Capital** objective $C_p(Z) = I_\phi(Z)\cdot \mathrm{PR}(Z)^p$ — using **zero neural networks, zero backpropagation, zero SVD, zero QR orthogonalization, and zero repulsion hyperparameter $\gamma$** — directly recovers the geometric manifold of full-vocabulary English (`V = 50,257` GPT-2 tokens, of which `45,529` are active in both fibers and `4,720` never occur in the `49,152,000`-token train-only WikiText-103 pool, `41.3%` of the `119.09M`-token train split; word retrieval is scored on the top `10,000` active tokens) starting from random unit-sphere vectors, and how that pure-physics word atlas transfers to Zero-NN sentence embeddings aligned to frozen pretrained **GPT-2** (`124M`, layers `L6` and `L12`) and **Qwen2.5-1.5B** (layer `L14`).

All results below come from the primary `v1.2.0` receipt using unified step budgets (`50` steps for symmetric Lohe/Capital arms, `80` steps for directed Jordan–Wielandt arms), fair scale-matched and zero-drift SVD fold-in baselines, and — for Part 2 — a **fresh, never-before-evaluated `400`-sentence holdout split** (`blocks 1001..1202`, `116` blocks spanning `4` Wikipedia articles, `0` overlap with `v1.0`/`v1.1` dev-test, `0` `<|endoftext|>` artifacts; Part 1A uses the same `2,000`-word held-out split across `v1.0`–`v1.2`, so Part 1A Holm-10 p-values are exploratory):

1. **Full `50,257`-word English atlas from pure Coherence Capital ascent (finite-budget `80` outer steps, single seed `911`):**
   - **Automatic scale discovery (same-factor test):** Unscaled fixed-$\gamma$ Lohe (`fixed_gamma10_lohe`, $\gamma = 10.0$, `50` steps) collapses to rank ~1 (`uPR = 1.29`, `GPT-2 Top-10 = 6.65%`) because the self-determined equilibrium scale on `SPPMI_sym` is $\gamma_{\text{self}} = 20,007.69$ (matrix Frobenius norm ~`6,493`). Symmetric Coherence Capital (`CC_sym_p0.5`, `50` steps) automatically discovers $\gamma_{\text{self}} = 20,007.69$ (`88.40%` Top-10, `+81.75 pp` vs unscaled $\gamma = 10$, `p_holm10 = 0.0050`) and matches an oracle scale-matched fixed-$\gamma$ Lohe solver (`fixed_gamma_matched_lohe`, $\gamma = 20,007.69$, `50` steps, `87.40%` Top-10 / `61.05%` Top-1; same-factor contrast `+1.00 pp` Top-10 `p_holm10 = 0.2024`, `-0.25 pp` Top-1 `p_holm10 = 0.7956`; note `CC_sym` symmetrizes `SPPMI_sym` internally, and on the symmetrized matrix Fable R2 measured `+0.25 pp` Top-10 / `-0.35 pp` Top-1). Against randomized SVD on identical symmetric inputs, `CC_sym_p0.5` trails `G2_pmi_svd_unit` by `4.85 pp` Top-10 (`88.40%` vs `93.25%`).
   - **Directed Jordan–Wielandt Coherence Capital (`CC_dirJW`, `80` steps):** Zero-parameter **`CC_dirJW_p1.0`** ($C = I_\phi \cdot \mathrm{PR}$) achieves **`72.20%` Top-1 / `95.40%` Top-10 / `0.8064` MRR** on `2,000` held-out GPT-2 `wte.weight` words behind ONE rigid orthogonal rotation $R \in O(256)$ (`CC_dirJW_p0.75`: `72.15% / 95.45%`; `CC_dirJW_p0.5`: `71.40% / 95.00%`, `Gram corr = 0.8371–0.8640` vs randomized directed SVD).
   - **Paired Holm-10 contrasts (`n = 2,000` words, exploratory across `v1.1 → v1.2` step unification, `2,000` permutations, floor `p = 0.0005`):** Directed `CC_dirJW_p1.0` significantly beats randomized symmetric `G2_pmi_svd_unit` (`69.15% / 93.25%`) on both Top-10 (**`+2.15 pp`**, `p_holm10 = 0.0050`) and Top-1 (**`+3.05 pp`**, `p_holm10 = 0.0360`), and trails randomized directed `G3_dir_svd_unit` (`73.65% / 96.30%`) on identical directed input by **`-0.90 pp` Top-10** (`CI = [-1.85, +0.00]`, `p_holm10 = 0.2024`; in `v1.1` at `60` steps this gap was `-1.40 pp`, `p_holm8 = 0.0270`). `CC_dirJW_p0.5` beats `G2_pmi_svd_unit` on Top-10 (`+1.75 pp`, `p_holm10 = 0.0360`) and trails `G3_dir_svd_unit` by `-1.30 pp` Top-10 (`p_holm10 = 0.0360`) and `-2.25 pp` Top-1 (`p_holm10 = 0.0475`).
2. **Inductive zero-drift insertion of `500` masked words vs. standard SVD fold-in (`Part 1B`, unified `80` steps):**
   - Zero anchor drift (`0.0`) and bit-exact zero inter-query drift (`0.0`) hold by design (pure per-row 1D relaxation).
   - Coherence Capital insertion runs at **`1.523 ms/word`** (`134.06 s` atlas build) and reaches **`81.60%` Top-1 / `99.40%` Top-10 / `0.8848` MRR** in 500-way held-out GPT-2 retrieval (vs transductive `83.40% / 99.60%`).
   - Standard zero-drift **Directed SVD fold-in** on the same masked matrix runs faster (`18.34 s` build, `0.288 ms/word`) and scores **`86.20%` Top-1 / `99.60%` Top-10 / `0.9091` MRR** — an honest **`-4.60 pp` Top-1 (`-0.20 pp` Top-10)** gap for Coherence Capital in exchange for eliminating SVD entirely.
3. **Full `50,257`-word $10^6\times$ scale invariance (`Part 1C`, shortened `8`-step `inner_steps=1` check):**
   - Rescaling `SPPMI_dir` by `1e-3` and `1e3` reproduces embeddings to `max|ΔZ| = 5.70e-05` / `6.21e-05` (`float32` input/SpMM rounding floor; bit-exact for powers of two in unit tests) and auto-scales $\gamma_{\text{self}}/c$ to **`1.19e-08` relative error**.
4. **Fresh unused holdout confirmation of Zero-NN sentence alignment & centred 2×2 order signal (`Part 2`, `400` sentences from `blocks 1001..1202` across `4` articles):**
   - **Order-invariant spherical mean pooling (`0.03 ms/sentence`):** `cc_jw05__mean` reaches **`99.50%` Top-10 (`90.50%` Top-1)** on `GPT-2 L6`, **`77.50%` (`37.25%` Top-1)** on `GPT-2 L12`, and **`98.75%` (`83.25%` Top-1)** on `Qwen2.5-1.5B L14` (`3-LLM mean Top-10 = 91.92%`, highest mean cosine on all 3 layers: `0.622 / 0.504 / 0.606`). On 3-LLM Top-10 (near-ceiling on L6/Qwen), it beats `rand__mean` (`57.08%`) by **`+34.83 pp`** (`p_holm8 = 0.0040`), ties `pmi_svd__mean` (`+0.00 pp`, `p_holm8 = 1.0000`), and is statistically indistinguishable from `dir_svd__mean` (`-0.25 pp`, `p_holm8 = 1.0000`; on Top-1, `cc_jw05__mean` trails `dir_svd__mean` by `1.25 / 3.75 / 3.50 pp`, untested). `cc_jw10__mean` performs similarly (`99.75% / 77.00% / 98.50%`, `mean = 91.75%`).
   - **Tier-2 M8 UV rotary phase (`cc_jw05__ordered_uv_unif`, `0.919 ms/sentence`):** Preserves semantic retrieval (`99.50%` L6, **`78.50%`** L12, `98.50%` Qwen L14; `+0.25 pp` vs `cc_jw05__mean`, `p_holm8 = 1.0000`) while lifting **leave-one-out centred** 2×2 forward-vs-reversed sentence order discrimination from exact `50.0%` ties to **`83.50%` (`GPT-2 L6`), `71.50%` (`GPT-2 L12`), and `75.25%` (`Qwen2.5-1.5B L14`)** — ahead of the random-atlas Tier-2 control (`rand__ordered_uv_unif`: `68.75% / 62.50% / 63.75%` centred, `57.33%` 3-LLM Top-10; untested) and behind `dir_svd__ordered_uv_unif` (`88.00% / 72.25% / 80.50%` centred, `92.00%` 3-LLM Top-10; untested).
5. **Known massive-activation sink remediation & honest negative/boundary results:**
   - Receipted token-0 L2 norms on the fresh test split confirm strong token-0 attention sinks (Sun et al., 2024) in **both** `GPT-2 L6` (`2,979.35` vs `80.77`, **`36.89×`**) and `Qwen2.5-1.5B L14` (`11,362.84` vs `61.20`, **`185.66×`**), whereas `GPT-2 L12` has `72.80` vs `230.74` (`0.32×`). Per-token unit-sphere normalization before averaging removes the sink without touching test labels (`cc_jw05__mean` Qwen Top-1/Top-10 lifted from `10.75% / 34.25%` in `v1.0.0` raw pooling to `94.00% / 99.75%` on the same `v1.1.0` dev-test split and `83.25% / 98.75%` on the fresh `v1.2.0` holdout).
   - **Honest negatives & boundaries:** (a) Sentence-level `frozen_bath` relaxation is empirically inert (`+0.17 pp` over SIF, `-6.25 pp` under plain `mean` at `28×` single-run latency); (b) `ordered_causal` (`15.84 ms`) fails order discrimination (`42.75% / 36.00% / 48.50%` centred); (c) On `10` minimal role-swap pairs, like-for-like `val`-centered cosine distance for `ordered_uv_unif` is `0.0029` (`9/10` on `GPT-2 L12`, `4/10` on `Qwen L14`) — **`27×` smaller** than `GPT-2 L12` (`0.0789`) and **`36×` smaller** than `Qwen2.5-1.5B L14` (`0.1040`), indicating far weaker role-swap separation than pretrained Transformers; (d) `10/10` minimal negation separation reflects lexical token insertion/substitution (`not`/`never`/`failed`/`refuted`), not compositional truth-value inversion.

---

## 1. Protocol, Provenance, and Split Hygiene

- **Training Co-occurrence Pool:** Built strictly from WikiText-103 `train` (random-chunk pool of `49,152,000` GPT-2 BPE tokens, `41.3%` of the full `119,085,169`-token train split; `val` and `test` splits never touch matrix construction). `V = 50,257`, `window = 5`, `CDS = 0.75`, `shift_k = 5.0`, yielding `SPPMI_sym` (`14,329,637` nonzeros) and forward-directed `SPPMI_dir` (`10,846,167` nonzeros), with `45,529` tokens active in both fibers.
- **SVD Baselines:** `G2_pmi_svd_unit`, `G3_dir_svd_unit`, `G4_dir_heat_b2`, and Part 1B `SVD-FoldIn` use `randomized_svd_fast(oversample=32, n_iter=6, seed=911)` (randomized SVD, not exact dense eigendecomposition).
- **Part 1A Word Alignment Split:** Top `10,000` active tokens by training frequency, shuffled with `np.random.default_rng(12345)` into `8,000` rigid-Procrustes fitting tokens (`d_proj = 256`, orthogonal $R \in O(256)$) and `2,000` strictly held-out evaluation tokens aligned to frozen `GPT-2` `wte.weight`. Single solver seed `911`; paired permutation tests use `2,000` sign-flips (minimum attainable two-sided $p = 1/2001 \approx 0.0005$).
- **Part 1B Masked Word Split:** The first `500` held-out test words (`gpt_te[:500]`, drawn from the top-`10,000` active vocabulary; note that global SPPMI marginals were computed on the train pool before deleting these `500` rows and columns, a second-order corpus statistic that does not leak target geometry) are deleted from `SPPMI_dir` before solving fresh `49,757`-word Coherence Capital (`steps = 80`) and SVD (`n_iter = 6`) atlases. Online insertion uses only their sparse cross-rows (`M_out_500`, `M_in_500`) behind the frozen `8,000`-word compass.
- **Part 2 Fresh Holdout Confirmation Split & Iteration Disclosure:**
  - *Dev-test history:* `v1.0.0` (raw pooling, Holm-6, where `cc_jw05_bath_vs_mean = -6.25 pp`, `p_holm6 = 0.0030`) and `v1.1.0` (spherical pooling, 4 added arms, Holm-8) both evaluated the earlier `400`-sentence dev-test slice from the beginning of WikiText-103 `test`. Because the architecture and contrast family were refined across `v1.0 → v1.1`, `v1.1` p-values are exploratory.
  - *`v1.2.0` fresh confirmation split:* With the `v1.1` pooling rule and contrast family frozen (plus two baseline-atlas Tier-2 controls `rand__ordered_uv_unif` and `dir_svd__ordered_uv_unif`), `v1.2.0` extracts `800` clean `val` sentences (`blocks 1..473`, `276` blocks, `0` `<|endoftext|>`) and **`400` fresh, never-before-evaluated `test` sentences** (`blocks 1001..1202`, `116` blocks spanning `4` Wikipedia articles, `0` `<|endoftext|>`, verified `zero_overlap_with_val = True` and `zero_overlap_with_v1_dev_test = True`). On reversed strings (`test_rev`), `293 / 400` round-trip identically through GPT-2 BPE re-tokenization (disclosed per P2-9). Note that sentences share block/article structure (`4` articles across `116` blocks), whereas the paired bootstrap treats sentences as i.i.d. units.
- **SHA-256 Provenance (`v1.2.0` JSON):**
  - `sparse_coherence_capital.py`: `210aae626f055710...`
  - `bench_coherence_capital_50k_wikitext.py`: `2d73a009878fa928...`
  - `wt103_pool49m_sppmi_dir.npz`: `724f6aae7b0485d3...`
  - `wt103_pool49m_sppmi_sym.npz`: `e21426b290f7352c...`
  - `wt103_pool49m_tok_counts.npy`: `037041835f70085f...`

---

## 2. Part 1A — Full `50,257`-Word Atlas Results (`v1.2.0`)

All Coherence Capital runs start from random Gaussian unit vectors, run finite fixed outer-step budgets (`50` steps symmetric, `80` steps directed JW; not run to full numerical equilibrium), perform zero SVDs/QRs, take zero $\gamma$ input, and enforce strict float64 `logC_cand >= logC` acceptance at every update. (The `lean_bound_satisfied` check is an algebraic identity for unit-row matrices; independent float64 recomputation of `log C_p` and `gamma_self` is verified in `tests/test_sparse_coherence_capital.py`.)

| Arm | Bipartite | Steps | Wall (s) | `uPR` | `fPR` | `testAUC` | `fwd>rev` | `GPT-2` Top-1 | `GPT-2` Top-10 | `GPT-2` MRR | `GPT-2` Cos | `γ_self` / fixed | Gram vs `G3` |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_rand_unit` | No | — | `0.00` | `254.71` | `83.34` | `0.4891` | `0.5000` | `0.05%` | `0.50%` | `0.0039` | `-0.0005` | — | — |
| `fixed_gamma10_lohe` | No | `50` | `145.90` | `1.29` | `1.51` | `0.5268` | `0.5000` | `0.85%` | `6.65%` | `0.0327` | `0.1489` | `10.0` (fixed) | — |
| `fixed_gamma_matched_lohe` | No | `50` | `105.16` | `224.44` | `65.89` | `0.7015` | `0.5000` | `61.05%` | `87.40%` | `0.7059` | `0.3938` | `20,007.69` (oracle) | — |
| `CC_sym_p0.5` | No | `50` | `194.29` | `220.80` | `28.74` | `0.7258` | `0.5000` | `60.80%` | `88.40%` | `0.7040` | `0.3970` | `20,007.69` (auto) | — |
| `G2_pmi_svd_unit` | No | `n_iter=6` | `55.98` | `202.38` | `40.84` | `0.6895` | `0.5000` | `69.15%` | `93.25%` | `0.7773` | `0.4367` | — | — |
| `G3_dir_svd_unit` | Yes | `n_iter=6` | `24.85` | `123.11` | `38.50` | `0.7854` | `0.7545` | **`73.65%`** | **`96.30%`** | **`0.8168`** | **`0.4743`** | — | `1.0000` |
| `G4_dir_heat_b2` | Yes | `n_iter=6` | `24.85` | `131.71` | `40.16` | `0.7830` | `0.7496` | `73.45%` | `96.15%` | `0.8162` | `0.4656` | — | — |
| **`CC_dirJW_p0.5`** | **Yes** | `80` | `130.92` | `150.36` | `22.92` | `0.7697` | `0.6989` | `71.40%` | `95.00%` | `0.8004` | `0.4680` | `10,292.31` (auto) | `0.8371` |
| **`CC_dirJW_p0.75`** | **Yes** | `80` | `134.81` | `174.94` | `27.28` | `0.7680` | `0.7104` | `72.15%` | **`95.45%`** | **`0.8070`** | `0.4645` | `16,182.05` (auto) | `0.8572` |
| **`CC_dirJW_p1.0`** | **Yes** | `80` | `119.01` | `184.98` | `29.73` | `0.7677` | `0.7151` | **`72.20%`** | `95.40%` | `0.8064` | `0.4612` | `21,680.33` (auto) | `0.8640` |

### Paired Bootstrap & Holm-10 Contrasts (`n = 2,000` Held-Out GPT-2 Words)

| Contrast | Metric | $\Delta$ (pp) | 95% Bootstrap CI (pp) | `p_2s` | `p_holm10` | Interpretation |
|---|---|---:|---:|---:|---:|---|
| `CC_sym_p0.5` vs `fixed_gamma10_lohe` | Top-10 | **`+81.75`** | `[+80.00, +83.55]` | `0.0005` | **`0.0050`** | Avoids unscaled $\gamma = 10$ collapse (same sym graph) |
| `CC_sym_p0.5` vs `fixed_gamma_matched_lohe` | Top-10 | `+1.00` | `[-0.05, +2.05]` | `0.0675` | `0.2024` | Matches oracle scale-matched fixed-$\gamma$ Lohe |
| `CC_sym_p0.5` vs `fixed_gamma_matched_lohe` | Top-1 | `-0.25` | `[-1.70, +1.25]` | `0.7956` | `0.7956` | Statistically tied with oracle scale-matched Lohe |
| `CC_dirJW_p0.5` vs `G2_pmi_svd_unit` | Top-10 | **`+1.75`** | `[+0.65, +2.95]` | `0.0045` | **`0.0360`** | Significantly beats randomized symmetric PMI-SVD |
| `CC_dirJW_p0.5` vs `G2_pmi_svd_unit` | Top-1 | `+2.25` | `[+0.30, +4.20]` | `0.0305` | `0.1219` | Unadjusted edge (`p=0.0305`), n.s. after Holm-10 |
| `CC_dirJW_p1.0` vs `G2_pmi_svd_unit` | Top-10 | **`+2.15`** | `[+1.10, +3.30]` | `0.0005` | **`0.0050`** | Zero-parameter $p=1$ beats symmetric PMI-SVD |
| `CC_dirJW_p1.0` vs `G2_pmi_svd_unit` | Top-1 | **`+3.05`** | `[+1.15, +5.00]` | `0.0045` | **`0.0360`** | Zero-parameter $p=1$ beats PMI-SVD on Top-1 too |
| `CC_dirJW_p0.5` vs `G3_dir_svd_unit` | Top-10 | `-1.30` | `[-2.25, -0.40]` | `0.0060` | `0.0360` | Honest gap vs randomized directed SVD |
| `CC_dirJW_p0.5` vs `G3_dir_svd_unit` | Top-1 | `-2.25` | `[-3.95, -0.60]` | `0.0095` | `0.0475` | Honest Top-1 gap vs randomized directed SVD |
| `CC_dirJW_p1.0` vs `G3_dir_svd_unit` | Top-10 | `-0.90` | `[-1.85, +0.00]` | `0.0760` | `0.2024` | Within `0.90 pp` of directed SVD (n.s. after Holm-10) |

### Emergent English Semantic Neighborhoods (`CC_dirJW_p0.5`, `80` steps)

- **`king`:** `throne` (`0.8348`), `kings` (`0.8008`), `prince` (`0.7884`), `kingdom` (`0.7822`), `ruler` (`0.7803`), `emperor` (`0.7648`)
- **`gravity`:** `gravitational` (`0.8487`), `orbital` (`0.7951`), `planetary` (`0.7926`), `magnetic` (`0.7802`), `orbits` (`0.7763`), `velocity` (`0.7707`)
- **`river`:** `rivers` (`0.8821`), `lake` (`0.8734`), `creek` (`0.8695`), `streams` (`0.8308`), `lakes` (`0.8099`), `valley` (`0.8017`)
- **`science`:** `psychology` (`0.7699`), `arts` (`0.7552`), `economics` (`0.7491`), `research` (`0.7482`), `philosophy` (`0.7394`), `mathematics` (`0.7372`)
- **`music`:** `jazz` (`0.7313`), `pop` (`0.7208`), `dance` (`0.7172`), `rock` (`0.7034`), `blues` (`0.6881`), `hop` (`0.6858`)
- **`Paris`:** `du` (`0.6473`), `Vienna` (`0.6172`), `des` (`0.5855`), `et` (`0.5589`), `Geneva` (`0.5532`), `France` (`0.5469`)

---

## 3. Part 1B & Part 1C — Inductive Insertion vs. SVD Fold-In & $10^6\times$ Scale Invariance

### Part 1B: Strictly Inductive Online Insertion of `500` Masked Words (Unified `steps = 80`)

| Method | Atlas Build (`49,757` w) | Insert Latency | Anchor / Inter-Query Drift (Design Invariant) | 500-Way `GPT-2` Top-1 | 500-Way `GPT-2` Top-10 | `MRR` | `Cos` |
|---|---:|---:|:---:|---:|---:|---:|---:|
| **`CC_dirJW_p0.5` Online Insertion** (zero SVD) | `134.06 s` | `1.523 ms/word` | `0.0 / 0.0` (verified invariant) | `81.60%` | `99.40%` | `0.8848` | `0.4723` |
| **Directed SVD Fold-In** (`n_iter=6` Nyström) | **`18.34 s`** | **`0.288 ms/word`** | `0.0 / 0.0` (by construction) | **`86.20%`** | **`99.60%`** | **`0.9091`** | **`0.4797`** |
| `CC_dirJW_p0.5` Transductive Ref (`50,257` w) | `130.92 s` | — | N/A | `83.40%` | `99.60%` | `0.8952` | `0.4671` |

**Honest takeaway:** Both Coherence Capital frozen-bath insertion and standard Directed SVD fold-in satisfy `0.0` anchor and inter-query drift by construction. SVD fold-in is `5.3×` faster at insertion (`0.288` vs `1.523 ms/word`) and ahead by `+4.60 pp` Top-1 (`+0.20 pp` Top-10). Coherence Capital online insertion retains `99.40%` Top-10 (`-0.20 pp` vs transductive, `-1.80 pp` Top-1) without requiring an SVD factorization of the vocabulary graph.

### Part 1C: Full `50,257`-Word $10^6\times$ Scale Invariance (`c ∈ {1e-3, 1.0, 1e3}`)

Run on the full `50,257`-word sparse matrix for a shortened `8`-step (`inner_steps = 1`) diagnostic configuration (production runs use `80` steps, `inner_steps = 2`; note also that online insertion uses fixed absolute stopping tolerances `1e-12`/`1e-6`):
- `max|ΔZ|` (`c = 1e-3` vs `1.0`): **`5.70e-05`**; (`c = 1e3` vs `1.0`): **`6.21e-05`** (`float32` input/SpMM rounding floor; exact `0.0` for power-of-two scalings in unit tests).
- Relative error in auto-scaled $\gamma_{\text{self}}/c$: **`1.19e-08`** (`1e-3`) and **`1.13e-08`** (`1e3`); `monotone_legal_all = True`.

---

## 4. Part 2 — Zero-NN Sentence Embeddings on Fresh Holdout (`v1.2.0`)

### Receipted Token-0 Norm Diagnostics on Fresh Holdout (`400` Sentences)

| Frozen LLM Target Layer | `mean_tok0_l2_norm` | `mean_rest_l2_norm` | `tok0_to_rest_ratio` |
|---|---:|---:|---:|
| `gpt2_L6` | `2,979.35` | `80.77` | **`36.89×`** |
| `gpt2_L12` | `72.80` | `230.74` | `0.32×` |
| `qwen25_1.5b_L14` | `11,362.84` | `61.20` | **`185.66×`** |

This confirms the well-known token-0 attention-sink massive activation phenomenon (Sun et al., 2024) in **both** `GPT-2 L6` (`36.89×`) and `Qwen2.5-1.5B L14` (`185.66×`). In our preserved `v1.0.0` raw unnormalized pooling receipt ([v1_rawpool.json](file://<workspace>/wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_coherence_capital_50k_wikitext_v1_rawpool.json)), `cc_jw05__mean` achieved only `10.75%` Top-1 / `34.25%` Top-10 on `Qwen2.5-1.5B L14` (`v1.0.0` best Qwen Top-10 across all arms was `37.75%` for `pmi_svd__sif`) and `70.75%` Top-10 on `GPT-2 L6`. Normalizing each LLM token onto $S^{d-1}$ before mean pooling lifted the **exact same `cc_jw05__mean` arm** on the `v1.1.0` dev-test split to `94.00%` Top-1 / `99.75%` Top-10 on Qwen (`100.00%` on `GPT-2 L6`), and confirmed on the fresh `v1.2.0` holdout below at `83.25%` Top-1 / `98.75%` Top-10 (`99.50%` on `GPT-2 L6`).

### Complete 16-Arm Fresh Holdout Table (`400` Unused Sentences, `blocks 1001..1202`, Spherical LLM Pooling)

Order-invariant arms (`mean`, `sif_consensus`, `frozen_bath`) are scored as exact `50.0%` ties (`tol = 1e-12`). For order-sensitive arms, we report **leave-one-out centred** 2×2 order accuracy (`twin_2x2_acc_centered`, removing the corpus-wide forward-minus-reversed mean offset on both source and target), with raw `twin_2x2_acc` in parentheses.

| Arm | `ms/sent` | `revCos` | `GPT-2 L6` Top-1 / Top-10 (Cos) | `GPT-2 L12` Top-1 / Top-10 (MRR, Cos) | `Qwen2.5-1.5B L14` Top-1 / Top-10 (Cos) | `3-LLM` Top-10 | Centred `2×2` (Raw) `L6 / L12 / Qwen` |
|---|---:|---:|---|---|---|---:|---|
| `rand__mean` | `0.044` | `1.0000` | `44.25% / 78.00%` (`0.229`) | `12.25% / 29.75%` (`0.188`, `0.149`) | `25.00% / 63.50%` (`0.195`) | `57.08%` | `50.0 / 50.0 / 50.0%` (exact ties) |
| `rand__ordered_uv_unif` | `1.053` | `0.9734` | `43.25% / 77.25%` (`0.228`) | `12.25% / 30.25%` (`0.189`, `0.150`) | `25.50% / 64.50%` (`0.194`) | `57.33%` | `68.75 (71.75) / 62.50 (63.00) / 63.75 (44.75)%` |
| `pmi_svd__mean` | `0.037` | `1.0000` | `89.00% / 99.50%` (`0.561`) | `40.50% / 77.00%` (`0.516`, `0.423`) | `80.50% / 99.25%` (`0.544`) | `91.92%` | `50.0 / 50.0 / 50.0%` |
| `pmi_svd__sif` | `0.041` | `1.0000` | `69.00% / 96.75%` (`0.508`) | `28.75% / 67.75%` (`0.415`, `0.395`) | `63.50% / 93.75%` (`0.511`) | `86.08%` | `50.0 / 50.0 / 50.0%` |
| `dir_svd__mean` | `0.032` | `1.0000` | **`91.75% / 100.00%`** (`0.603`) | `41.00% / 77.00%` (`0.528`, `0.460`) | **`86.75% / 99.50%`** (`0.585`) | **`92.17%`** | `50.0 / 50.0 / 50.0%` |
| `dir_svd__sif` | `0.030` | `1.0000` | `73.00% / 96.00%` (`0.543`) | `27.50% / 68.50%` (`0.406`, `0.430`) | `67.25% / 94.50%` (`0.548`) | `86.33%` | `50.0 / 50.0 / 50.0%` |
| `dir_svd__frozen_bath` | `0.868` | `1.0000` | `73.50% / 96.00%` (`0.538`) | `28.25% / 68.25%` (`0.410`, `0.424`) | `68.50% / 94.25%` (`0.544`) | `86.17%` | `50.0 / 50.0 / 50.0%` |
| `dir_svd__ordered_uv_unif` | `0.910` | `0.9853` | `91.25% / 100.00%` (`0.587`) | **`41.50%`** `/ 76.50%` (**`0.530`**, `0.437`) | `85.00% / 99.50%` (`0.568`) | `92.00%` | **`88.00`** `(63.00)` / **`72.25`** `(62.75)` / **`80.50`** `(63.75)%` |
| **`cc_jw05__mean`** | **`0.031`** | `1.0000` | `90.50% / 99.50%` (**`0.622`**) | `37.25% / 77.50%` (`0.504`, **`0.504`**) | `83.25% / 98.75%` (**`0.606`**) | `91.92%` | `50.0 / 50.0 / 50.0%` |
| **`cc_jw10__mean`** | `0.033` | `1.0000` | `89.75% / 99.75%` (`0.610`) | `37.25% / 77.00%` (`0.503`, `0.482`) | `83.75% / 98.50%` (`0.592`) | `91.75%` | `50.0 / 50.0 / 50.0%` |
| `cc_jw05__sif` | `0.035` | `1.0000` | `68.25% / 96.25%` (`0.562`) | `25.50% / 65.50%` (`0.385`, `0.472`) | `66.25% / 94.75%` (`0.567`) | `85.50%` | `50.0 / 50.0 / 50.0%` |
| `cc_jw05__frozen_bath` | `0.860` | `1.0000` | `68.75% / 96.25%` (`0.559`) | `26.00% / 66.00%` (`0.391`, `0.466`) | `66.75% / 94.75%` (`0.563`) | `85.67%` | `50.0 / 50.0 / 50.0%` |
| `cc_jw10__frozen_bath` | `0.888` | `1.0000` | `68.00% / 95.75%` (`0.545`) | `27.00% / 65.75%` (`0.400`, `0.444`) | `66.25% / 94.25%` (`0.549`) | `85.25%` | `50.0 / 50.0 / 50.0%` |
| **`cc_jw05__ordered_uv_unif`** | `0.919` | `0.9928` | `88.75% / 99.50%` (`0.618`) | `37.25% /` **`78.50%`** (`0.505`, `0.502`) | `85.25% / 98.50%` (`0.603`) | **`92.17%`** | **`83.50`** `(72.25)` / **`71.50`** `(64.25)` / **`75.25`** `(71.00)%` |
| `cc_jw05__ordered_uv_sif` | `0.912` | `0.9891` | `65.75% / 95.50%` (`0.560`) | `25.75% / 66.50%` (`0.391`, `0.470`) | `67.25% / 94.75%` (`0.565`) | `85.58%` | `79.50 (73.75) / 72.25 (59.75) / 69.00 (66.50)%` |
| `cc_jw05__ordered_causal` | `15.844` | `0.9819` | `67.75% / 96.00%` (`0.555`) | `25.50% / 63.25%` (`0.377`, `0.460`) | `66.75% / 95.00%` (`0.558`) | `84.75%` | `42.75 (44.25) / 36.00 (40.50) / 48.50 (46.00)%` |

### Fresh Holdout Paired Contrasts (`n = 400`, 3-LLM Mean Top-10, Holm-8)

| Contrast | $\Delta$ (pp) | 95% CI (pp) | `p_2s` | `p_holm8` | Interpretation |
|---|---:|---:|---:|---:|---|
| `cc_jw05__mean` vs `rand__mean` | **`+34.83`** | `[+31.50, +38.42]` | `0.0005` | **`0.0040`** | Large transfer of co-occurrence token-similarity structure beyond lexical hash |
| `cc_jw05__mean` vs `cc_jw05__sif` | **`+6.42`** | `[+4.83, +8.00]` | `0.0005` | **`0.0040`** | Uniform token weights match uniform spherical LLM pooling |
| `cc_jw05__mean` vs `pmi_svd__mean` | `+0.00` | `[-1.25, +1.17]` | `1.0000` | `1.0000` | Tied with randomized symmetric PMI-SVD |
| `cc_jw05__mean` vs `dir_svd__mean` | `-0.25` | `[-1.17, +0.67]` | `0.7111` | `1.0000` | Statistically indistinguishable from randomized directed SVD |
| `cc_jw10__mean` vs `pmi_svd__mean` | `-0.17` | `[-1.33, +1.00]` | `0.8871` | `1.0000` | Zero-parameter $p=1$ ties randomized PMI-SVD |
| `cc_jw05__bath` vs `dir_svd__bath` | `-0.50` | `[-1.75, +0.92]` | `0.5447` | `1.0000` | Statistically tied under frozen bath |
| `cc_jw05__ordered_uv_unif` vs `cc_jw05__mean` | `+0.25` | `[-0.42, +0.92]` | `0.6602` | `1.0000` | Zero retrieval loss for `+21.5` to `+33.5 pp` centred order gain |
| `cc_jw05__ordered_causal` vs `cc_jw05__bath` | `-0.92` | `[-2.00, +0.08]` | `0.1214` | `0.7286` | Slightly lower retrieval and inverted order sign |

### Minimal Compositional Stress Probes (`N = 10` Role-Swaps & `N = 10` Negations, Like-for-Like `val`-Centered Distances)

| Probe (`N = 10` pairs) | `cc_jw05` `frozen_bath` | `cc_jw05` `ordered_uv_unif` | `cc_jw05` `ordered_causal` | `GPT-2 L12` | `Qwen2.5-1.5B L14` |
|---|---:|---:|---:|---:|---:|
| **Role-Swap `centered_cos_dist`** (`raw`) | `0.0000` (`0.0000`) | `0.0029` (`0.0017`) | `0.0109` (`0.0080`) | **`0.0789`** (`0.0002`) | **`0.1040`** (`0.0365`) |
| **Role-Swap `GPT-2 L12` / `Qwen L14` 2×2** | `50% / 50%` | `90% / 40%` | `10% / 20%` | — | — |
| **Negation `centered_cos_dist`** (`raw`) | `0.0740` (`0.0566`) | `0.1045` (`0.0676`) | `0.0735` (`0.0542`) | `0.0922` (`0.0005`) | `0.1373` (`0.0490`) |
| **Negation `GPT-2 L12` / `Qwen L14` 2×2** | `100% / 100%` | `100% / 100%` | `100% / 100%` | — | — |

---

## 5. Mechanistic Interpretation, Negative Results, and Boundaries

1. **Token-similarity transfer vs. lexical hashing:** `rand__mean` scores `78.00%` on `GPT-2 L6` and `63.50%` on `Qwen2.5-1.5B L14` (falling to `29.75%` on `GPT-2 L12`) because an orthogonal map $R \in O(256)$ turns nearly orthogonal random token codes (`uPR = 254.7`) into an approximate bag-of-token-identity hash. Coherence Capital adds **`+34.83 pp`** across the 3 LLMs (`+47.75 pp` on `GPT-2 L12`, `+35.25 pp` on `Qwen2.5-1.5B L14`), demonstrating that distributional token-similarity geometry transfers cleanly into frozen LLM representations — matching randomized `PMI-SVD` and `Dir-SVD` within `0.25 pp` on this order-invariant lexical pooling task.
2. **Sentence-level `frozen_bath` is empirically inert:** At the sentence level, `cc_jw05__frozen_bath` adds only `+0.17 pp` over `cc_jw05__sif` (`85.67%` vs `85.50%`) and trails uniform `cc_jw05__mean` (`91.92%`) by `-6.25 pp` at `28×` higher latency (`0.860` vs `0.031 ms/sentence`). Uniform spherical pooling of the Coherence Capital word atlas is the simplest and strongest Tier-1 sentence aggregator against uniformly pooled LLM targets.
3. **Centred 2×2 decomposition of Tier-2 UV phase vs. `ordered_causal`:**
   - Removing the leave-one-out corpus-wide forward-minus-reversed offset confirms genuine **sentence-specific** order signal in `ordered_uv_unif` across all three atlases: `rand__ordered_uv_unif` (`68.75 / 62.50 / 63.75%`), `cc_jw05__ordered_uv_unif` (**`83.50 / 71.50 / 75.25%`**, beating random-atlas UV by `+9.00` to `+14.75 pp`), and `dir_svd__ordered_uv_unif` (`88.00 / 72.25 / 80.50%`). Note that `ordered_uv_phase` uses fixed constants (`order_weight = 0.35`, `uv_omega_base = 100`, phase span `4.0`) pairing coordinate indices of a rotation-free atlas.
   - `ordered_causal` fails both centred and raw order discrimination (`36.0–48.5%` centred) at `17×` higher latency (`15.84 ms`); we retain it in the module only as a documented negative baseline.
4. **Honest Tier-3 compositional boundary (hypotheses vs. observed evidence):**
   - On `10` agent-patient role-swap minimal pairs, `cc_jw05__ordered_uv_unif` produces a `val`-centered cosine separation of `0.0029` (`9/10` on `GPT-2 L12`, `4/10` on `Qwen L14`) — **`27×` smaller** than `GPT-2 L12` (`0.0789`) and **`36×` smaller** than `Qwen2.5-1.5B L14` (`0.1040`). This indicates far weaker role-swap separation than the pretrained Transformers; whether non-abelian gauge transport or bilinear role binding (Organ 4A) resolves this gap in full-vocabulary text remains an open **hypothesis** to be tested empirically.
   - On `10` minimal negation pairs, `10/10` (`100%`) 2×2 alignment across all Zero-NN modes reflects **lexical token presence/substitution** (`not`/`never`/`failed`/`refuted`/`cancelled`), not compositional truth-value inversion (e.g., `"not bad"` ≈ `"good"`).
5. **Summary of demonstrated capabilities vs. open gaps:** Ascending Coherence Capital $C_p(Z) = I_\phi(Z)\cdot\mathrm{PR}(Z)^p$ from random spherical noise demonstrates (i) full `50,257`-word English manifold recovery (`45,529` active tokens) beating randomized symmetric `PMI-SVD` (`+2.15 pp` Top-10, `+3.05 pp` Top-1 for zero-parameter $p=1$) and approaching randomized directed `Dir-SVD` within `0.90 pp` Top-10, (ii) zero-drift inductive word insertion at `99.40%` Top-10 (`-4.60 pp` Top-1 behind SVD fold-in, without SVD), (iii) order-invariant Zero-NN sentence alignment matching `Dir-SVD` on 3-LLM Top-10 (`91.92%` vs `92.17%` on fresh holdout; trailing by `1.25–3.75 pp` Top-1), and (iv) `71.50–83.50%` centred full-reversal order discrimination via UV phase (`rep_scale = 2.0`, `order_weight = 0.35`, `uv_omega_base = 100`, phase span `4.0`). Deep compositional syntax, role binding, and logical negation scope remain open problems for future Organ 4 work.
