# Pre-Registration: The Platonic Centroid — Multi-Model Denoising, Out-of-Relation Universality, and Embedder-to-LLM Causal Steering

**Version:** 1.1.1-preregistered-post-opus55-r2 (remediated after Round-1 AND Round-2 Opus 5.5 adversarial pre-run reviews)  
**Date:** 2026-11-26  
**Authors:** Michael Sharpe, Antigravity (Project 89 / Green Loom Association)  
**Builds directly on:**
1. *The Platonic Rotation: Constructive Alignment Between Text Embedding Models via Lohe Dynamics on the Hypersphere* (Sharpe, May 1, 2026 — `project-89/platonic_rotation`)
2. *Plato's Key* (Cheng, Liu, Yau, Ré — Stanford Hazy Research, Nov 25, 2026)
3. *Coherence-First Foundation* (`project-89/Foundation` — `GeneralizedDirectedLoheField.lean`, `NormalizedResidualRetraction.lean`, `PrototypeCentroidLaw.lean`, `GaugeCycleExactness.lean`)

**IP / Publication Boundary:** This study uses exclusively public, non-proprietary geometric methods (rank-exact partial-isometry Procrustes, spherical-PCA, cross-fitted multi-model Platonic Centroid, anchor-constrained CSLS-ICP refinement) on open-weight HuggingFace models. No held-IP KV-folding, IR-radar, or pruning mechanisms appear anywhere in this study.

---

## 0. Opus 5.5 Round-1 Pre-Run Audit Remediation Log (v1.0.0 -> v1.1.0)

Every P0 blocker and P1 confound identified in `OPUS55_PRERUN_REVIEW_2026-11-26.md` is remediated before any GPU run:

| Audit ID | Finding | Locked v1.1.0 Remediation |
|---|---|---|
| **P0-1** | Full-width Procrustes ($N < d$) suffered arbitrary LAPACK null-space completions and slow dense SVDs. | Replaced with thin-QR + $N \times N$ SVD rank-truncated partial isometry (`s > s[0] * 1e-8`, strictly zero on training null space). Frobenius scale computed from `‖Ac Rᵀ‖_F`; `centered_shell` radius computed in projected `Bp` space. H5 redefined cleanly as val-selected $D^\star$ vs. maximal-rank partial isometry $D = \mathrm{rank}(\text{train})$. |
| **P0-2** | PAS (`‖mean(X)‖`) is invariant under orthogonal `R`; E5b mislabelled ICP as Lohe and coupled target rule with corridor. | Dropped PAS. Honestly renamed E5b/H8 to **Anchor-Constrained CSLS-ICP Semi-Supervised Refinement**. Legality constraint depends strictly on `R`: paired-anchor cosine floor `cos_anchor(R) >= (1 - 0.05) * cos_anchor(R_0)` + active row-space Frobenius trust region `‖(R_cand - R_curr) P_curr‖_F / √r_curr <= 0.25` (where `P_curr = R_currᵀ R_curr`, exempting rank-completion directions on step 0 while strictly bounding all already-determined directions; flagged `DEGENERATE` in `decide()` if `steps_accepted == 0`). Fixed revert-on-reject and `dt` reset bugs; cleanly factored 2x2 ablation (`raw_128`, `csls_constrained`, `csls_unconstrained`, `nn_unconstrained`). |
| **P0-3** | Pooled tests counted identical swap pairs 5x (or 20x for H3); swap pairing sampled donors with replacement. | Upgraded `build_swap_pairs` to deterministic within-relation collision-free derangement (maximum bipartite matching: each subject appears at most once as base and at most once as donor). Replaced naive pooled bootstrap & pooled McNemar with **cluster bootstrap (5,000 resamples)** clustered by pair index `k` (H1, H3, H4, H5, H6a, H6b, H8) or unique subject ID `s` (H2, H7), plus per-recipient exact McNemar + Stouffer combined z-test. |
| **P0-4** | Confirmatory family & rules differed between pre-reg and code across 12 items. | Synchronized 1-to-1 across both documents: exact 9-test Holm family `{H1, H2, H3, H4, H5, H6a, H6b, H7, H8}`, H3 one-sided non-inferiority margin test (`mean drop <= 0.02`, `median retention >= 0.95`), explicit `decide()` emitting booleans + kill rules, H6 selection restricted to `(bge_large, e5_large)`, H1 reported at both matched $\ell_B^\star$ and per-donor optimal $\ell_B^{(d)}$, DM quorum `>= 3/4` donors, H7 in leave-recipient-out hub space, E4b chained causal swaps `A -> B -> C`, `train`-only candidate vocab, unified 14 relations & `max_per_relation = 600`. |
| **P1-1** | `match_generation` failed on leading articles (`"a politician"`, `"the United States"`) and quotes. | Strip leading quotes/brackets and leading `^(the|a|an)\s+` on both generation and target before exact word-boundary prefix check. |
| **P1-2** | SentencePiece candidate tokenization inserted spurious dummy space prefix. | Tokenize `prompt + " " + c` jointly, assert `full[:p_len] == p_ids`, slice `full[p_len:]`. Verified across all 6 real tokenizers. |
| **P1-3** | `dm_rank` rewarded high base-rate priors; no `val` DM verification. | Require BOTH #1 rank by `lp_subj(c)` AND #1 rank by subject-lifted PMI `Δlp(c) = lp_subj(c) - lp_null(c)` against a relation-specific neutral placeholder prompt AND `Δlp(o) >= 0.5` nats/token. Run DM verification on BOTH `val` and `test` misses; report all 3 checks separately. |
| **P1-4** | `fit_gpa_hub(D_hub=None)` overfit noise dims and fit stage-2 `C* -> B` on same rows. | Select `D_hub*` and single-donor `D_single*` from the identical val grid `(64, 128, 256, 512, max_rank)` (noting `max_rank` is `N-1` for single donors and `≈0.8N-1` for the 5-fold hub). Use **5-fold cross-fitting** (`k_folds=5`, hubs aligned via pure operator-matrix Procrustes with zero recipient touch) to construct out-of-fold training centroids `c_tr_oof` before fitting `C* -> B`. |
| **P1-5** | H1 could not separate Platonic hub denoising from plain B-space linear ensembling. | Added **B-space ensemble** (`mean_d T_{d->B}(z_d)`) as pre-registered secondary comparator (`H1_vs_bspace_ensemble`) in E1 and E1-DM. |
| **P1-6** | E5b "unpaired" keys shared identical item IDs; silent drop below `N = 128`. | Partitioned unpaired train IDs into strictly disjoint halves `u_ids_A` and `u_ids_B` (asserted disjoint from each other and `p_ids`). Asserted `N_paired == 128` (loud skip if underpowered). |
| **P1-7** | LODO had shared entity types across relations and leaked held-out domain into `d_star_val` / `top_donor`. | Honestly named **Leave-One-Relation-Family-Out (LORFO)** (6 families) PLUS added a **3-way Subject-Entity-Type Leave-One-Type-Out (LOTO)** diagnostic (`Person` / `Place` / `Org-Product`). Re-select `d_star_fold` and `donor_fold` per fold strictly on `val` excluding the held-out fold; added anchor-count-matched in-domain comparator; masked skipped folds as `NaN`. (Explicit note: model-internal canonical self-swap layers `canon_layer[*]` and exploratory full-train `top_donor` for D/N curves use all-domain `val`.) |
| **P1-8** | H7 baseline direction was arbitrary and pooling scores mixed recipient scales. | Evaluate per-recipient AUROC and aggregate via **macro-mean across recipients** (subject-ID cluster bootstrap). Give baselines the conservative oracle direction `max(AUC, 1 - AUC)` while fixing `cos_hub` strictly positive (also report val-calibrated signed baseline and strict `4/4`-donor subset stats). |
| **P1-9** | Caches lacked provenance checks and atomic writes; CounterFact revision unpinned. | Pinned `NeelNanda/counterfact-tracing` to commit `c945b082ca08d0a8f3ba227fb78404a09614c36e`. Atomic temp+`os.replace` writes everywhere. Split **extraction provenance hash** (extraction-only source + dataset + HF rev + transformers version) from **eval provenance hash** (full script + config + dataset) so eval/stats tweaks never invalidate extraction caches. |
| **P1-10** | Dense CPU SVDs + Gemma-2 HybridCache / `torch.compile` recompile trap. | Eliminated dense SVDs via thin QR/SVD; explicit `cache_implementation="dynamic"`, `disable_compile=True` resolved ONCE at model load (never retried inside a swap hook), `attn_implementation="eager"` for Gemma-2, and full-coverage 6-tokenizer hygiene check in `--stage data` (dropping failing items uniformly across all models). |
| **P1-11** | Hook sanity check didn't assert firing or causal logit change; needed prompt-length guard. | Hook fires only when `not fired[0] and h.shape[1] == plen`. Sanity test asserts `fired[0]`, identity diff `< 1e-2`, non-identity permuted-key logit diff `> 0.1`, and exact write-readback captured via `register_forward_pre_hook` on `layers[ell+1]` (safe on `transformers 5.x`). |

---

## 1. Core Scientific Questions

1. **E1 — Causal Platonic Centroid ($C^\star$) & True $O(M)$ Hub Universality (Answering *Plato's Key* Fig. 6):**  
   Does injecting the cross-fitted, **leave-recipient-out multi-model Platonic Centroid** $C^\star(x) \to B$ strip donor-specific idiosyncratic noise and outperform individual single-donor rotations $A_i \to B$ (at matched val `D` budget) on (a) causal factual key transfer and (b) dark-memory recovery? How does $C^\star$ compare to a plain **B-space ensemble** $\frac{1}{M-1}\sum_i T_{i\to B}(z_i)$? And does ONE canonical-layer $O(M)$ shared hub chain $A \to H \to B$ match direct $O(M^2)$ pairwise rotations $A \to B$?
2. **E2 — Leave-One-Relation-Family-Out (LORFO) & Subject-Entity-Type (LOTO) Universality, Intrinsic Causal Dimension $D^\star_{\text{causal}}$, and $O(D^\star)$ Anchor Scaling:**  
   When an entire **semantic relation family** (6-way LORFO) — or an entire **subject entity ontology** (3-way LOTO: Person vs. Place vs. Org/Product) — is held out from fitting and hyperparameter selection, does a single orthogonal partial isometry still causally transfer factual keys? Does truncating to per-fold val-selected $D^\star$ beat, tie, or trail maximal-rank partial isometry $D = \mathrm{rank}(\text{train})$? How does $D^\star_{\text{causal}}$ compare to retrieval $D^\star_{\text{ret}}$, and does causal transfer saturate at $N = O(D^\star)$ anchors?
3. **E3 — Cross-Architecture Embedder $\to$ Generative LLM Causal Key Steering:**  
   Can a frozen bidirectional/contrastive **text embedder** (`BAAI/bge-large-en-v1.5` or `intfloat/e5-large-v2` confirmatory; `BAAI/bge-small-en-v1.5` exploratory 384d scaling) serve as a closed-form donor key via partial-isometry Procrustes + recipient shell scale that **causally flips factual outputs and unlocks dark memories** inside 7B–9B base generative LLMs? Tested separately with **subject-only embeddings** (zero relation text) and **contextualized prompt embeddings**.
4. **E4 — Geometric Prediction of Dark Memories & Holonomy–Chaining Decomposition:**  
   (a) Among recipient misses ($\ge 3/4$ core donors recall), does hub-space angular alignment $\cos(\hat{z}_B^{\text{hub}}(x), C^\star(x))$ discriminate certified **dark memories** from genuinely unknown misses better than conservative-direction recipient next-token logit entropy and norm baselines (macro-averaged per-recipient AUROC)?  
   (b) Does matrix triangle-closure holonomy $\|R_{ca} R_{bc} R_{ab} - I\|_F / \sqrt{D}$ live mostly outside $D^\star$, and does in-subspace closure residual correlate with actual **causal $A \to B \to C$ chained swap degradation** across all 60 ordered core triples (plus `qwen25_1p5b` capability closure burden)?
5. **E5 — Pre-LN Shell Geometry & Low-Anchor Semi-Supervised Anchor-Constrained CSLS-ICP ($N = 128$):**  
   (a) On pre-LN hidden states, how does global Frobenius scale (`global_s`) compare to normalization to the projected centered mean shell radius (`centered_shell`), normalization to the full-space mean shell radius (`full_shell`), and unscaled rotation (`unscaled`)?  
   (b) With $N = 128$ paired anchors and **strictly disjoint** unpaired train keys (`u_ids_A`, `u_ids_B`), does **Anchor-Constrained CSLS-ICP** improve causal transfer over raw $N = 128$ partial-isometry Procrustes? Factored cleanly against `csls_unconstrained` (isolating legality gate) and `nn_unconstrained` (isolating CSLS vs. NN).

---

## 2. Models (6 Base LLMs Across 5 Distinct Families + 3 Frozen Embedders)

All checkpoints are full-precision (`quant=False`, BF16 inference), publicly ungated on HuggingFace. Gemma-2 is loaded with `attn_implementation="eager"` so attention logit softcapping is strictly honored.

### Generative Base LLMs
| Short ID | HuggingFace Repo | Family | Params | Layers ($L$) | Width ($d$) | Role |
|---|---|---|---|---:|---:|---|
| `llama3_8b` | `unsloth/Meta-Llama-3.1-8B` | Llama 3.1 | 8B | 32 | 4096 | Core donor + recipient |
| `qwen25_7b` | `Qwen/Qwen2.5-7B` | Qwen 2.5 | 7B | 28 | 3584 | Core donor + recipient |
| `gemma2_9b` | `unsloth/gemma-2-9b` | Gemma 2 | 9B | 42 | 3584 | Core donor + recipient |
| `mistral_7b` | `mistralai/Mistral-7B-v0.1` | Mistral | 7B | 32 | 4096 | Core donor + recipient |
| `falcon3_7b` | `tiiuae/Falcon3-7B-Base` | Falcon 3 | 7B | 28 | 3072 | Core donor + recipient |
| `qwen25_1p5b` | `Qwen/Qwen2.5-1.5B` | Qwen 2.5 | 1.5B | 28 | 1536 | Within-family scaling + holonomy burden |

### Frozen Text Embedders (Donors Only for E3)
| Short ID | HuggingFace Repo | Family | Dim | Role |
|---|---|---|---:|---|
| `bge_large` | `BAAI/bge-large-en-v1.5` | BGE | 1024 | Confirmatory H6 candidate |
| `e5_large` | `intfloat/e5-large-v2` | E5 | 1024 | Confirmatory H6 candidate |
| `bge_small` | `BAAI/bge-small-en-v1.5` | BGE | 384 | Exploratory dimension-scaling arm |

---

## 3. Dataset, 14 Relations, Hygiene & Zero-Leakage Splits

**Source:** `NeelNanda/counterfact-tracing`, pinned HuggingFace revision `c945b082ca08d0a8f3ba227fb78404a09614c36e` (21,919 rows).  
We select **14 Wikidata relations** grouped into **6 disjoint semantic relation families** (`D1`–`D6`) for LORFO and **3 disjoint subject entity types** (`T1_person`, `T2_place`, `T3_org_product`) for LOTO, with per-relation neutral subject placeholders for subject-ablated `dm_rank`:

| Relation Family (LORFO) | Relation ID | Subject Entity Type (LOTO) | Neutral Placeholder | Primary Prompt Template | Paraphrase Template |
|---|---|---|---|---|---|
| **D1: Capitals** | `P36` | `T2_place` | `a country` | `"The capital of {} is"` | `"The capital city of {} is"` |
| **D2: Countries & Nationality** | `P17` | `T2_place` | `a place` | `"{} is located in the country of"` | `"The country where {} is located is"` |
| **D2: Countries & Nationality** | `P27` | `T1_person` | `someone` | `"{} is a citizen of"` | `"The country of citizenship of {} is"` |
| **D2: Countries & Nationality** | `P495` | `T3_org_product` | `something` | `"{} originated in the country of"` | `"The country of origin of {} is"` |
| **D3: Cities & Locations** | `P131` | `T2_place` | `a place` | `"{} is located in"` | `"{} is situated in"` |
| **D3: Cities & Locations** | `P159` | `T3_org_product` | `an organization` | `"The headquarters of {} is in"` | `"{} is headquartered in the city of"` |
| **D3: Cities & Locations** | `P19` | `T1_person` | `someone` | `"{} was born in"` | `"The birthplace of {} is"` |
| **D3: Cities & Locations** | `P740` | `T3_org_product` | `an organization` | `"{} was founded in"` | `"The city where {} was founded is"` |
| **D4: Languages** | `P103` | `T1_person` | `someone` | `"The native language of {} is"` | `"The mother tongue of {} is"` |
| **D4: Languages** | `P37` | `T2_place` | `a country` | `"The official language of {} is"` | `"In {}, an official language is"` |
| **D5: Products & Creators** | `P176` | `T3_org_product` | `a product` | `"{} is manufactured by"` | `"The manufacturer of {} is"` |
| **D5: Products & Creators** | `P178` | `T3_org_product` | `a product` | `"{} was developed by"` | `"The developer of {} is"` |
| **D6: Professions & Fields** | `P101` | `T1_person` | `someone` | `"The field of work of {} is"` | `"{} works in the field of"` |
| **D6: Professions & Fields** | `P106` | `T1_person` | `someone` | `"The occupation of {} is"` | `"By profession, {} is a"` |

### Mandatory Hygiene Filters & Splits (Applied Deterministically Before Any Model Runs)
1. **Exact whitespace normalization:** strip whitespace on `subject` and `target_true`; reject empty strings or newline artifacts.
2. **Anti-lexical-copy filter:** reject any row where normalized `target_true` (len $\ge 3$) appears as a case-insensitive substring of `subject` or shares a 5-character word stem with `subject`.
3. **Global subject deduplication:** retain at most one canonical row per normalized `subject` (deterministic SHA-256 tie-break) so zero subjects ever cross splits or relations.
4. **Cap & Stratified Global Subject Split (seed = `20261126`, default `max_per_relation = 600`):**
   - `train`: **60%** of subjects (fitting maps, PCA bases, hubs, scales, ICP, `train` ICL demos, and `train` candidate ranking vocabulary)
   - `val`: **15%** of subjects (selecting canonical layers, swap layers, `D` grids, embedders, fold-specific LORFO `D*`, and val DM diagnostics)
   - `test`: **25%** of subjects (**touched ONCE** for confirmatory evaluation)

---

## 4. Exact Token Localization, Scoring, Swap Protocol & Dark-Memory Verification

### Subject-Token Localization (Template-Exact & Position-ID Matched)
For every prompt `P = template.format(subject)`:
- Compute exact character span via `char_start = template.index("{}")` and `char_end = char_start + len(subject)` (never `prompt.find(subject)`).
- Tokenize with `return_offsets_mapping=True, add_special_tokens=True`.
- Set `subj_last_tok` to the largest token index whose non-empty character span overlaps `[char_start, char_end)`. Assert `subj_last_tok < len(input_ids) - 1` and `offsets[subj_last_tok][1] <= char_end`.
- Pass explicit left-padded `position_ids = attn_mask.long().cumsum(-1) - 1` (masked to 0 on pad) during extraction to match `generate` identically.
- Extract **float32** residual states `hidden_states[ell + 1][b, subj_last_tok]` (asserting `np.all(np.isfinite(...))`) at 8 candidate fractional depths `[0.06, 0.16, 0.22, 0.28, 0.34, 0.40, 0.46, 0.52]`.

### Answer Scoring (Article/Quote-Normalized Word-Boundary Prefix Match)
- Greedy decode `max_new_tokens = 6, do_sample = False` (`cache_implementation="dynamic"`, `disable_compile=True` when supported).
- Normalize BOTH generation and target by lowercasing, collapsing whitespace, stripping leading quotes/brackets/punctuation, and stripping one leading English article `^(?:the|a|an)\s+` (when non-empty text follows).
- Match iff normalized generation starts with normalized target followed by end-of-string or a non-alphanumeric boundary.

### Causal Swap Pairing (Collision-Free Within-Relation Derangement)
- Within each `(relation_id, split)` group of eligible recalled items, construct a deterministic randomized maximum bipartite matching (`i != j` and `not answers_collide(o_i, o_j)`) so **every subject appears at most once as base and at most once as donor** (asserted in code).
- Forward swap hook triggers strictly when `not fired[0] and h.shape[1] == plen`, replacing `h[b, shifted_si[b], :]` with the mapped donor key.
- Transfer success (`hit = 1`) iff hooked generation matches $o_j$ AND does NOT match $o_i$.
- Negative controls include: (1) capacity-matched shuffled-anchor Procrustes, (2) span- & rank-matched random partial isometry, (3) same-relation wrong-subject key with `obj not colliding with {o_i, o_j}`, (4) content-free mean-key null ($\mu_B$), and (5) `mKNN`-peak layer control.

### Canonical Key Layer $\ell_m^\star$ & True $O(M)$ Hub
- During extraction (while each model $m$ is on GPU), evaluate `val` self-swap across all 8 candidate layers on up to 250 `val` pairs of model $m$'s own recalled items.
- Define model $m$'s single canonical key layer $\ell_m^\star$ as the argmax of `val` self-swap over `cand_layers[1:]` (including depth `0.06` only if it strictly exceeds the best deeper layer).
- The shared 5-model GPA hub `hub_all5` (used for **H3** $O(M)$ hub chaining and **E4b** $A \to B \to C$ chained swaps) is fit **ONCE** across all 5 core models at their fixed canonical layers $(\ell_1^\star, \dots, \ell_5^\star)$ — genuine $O(M)$ parameterization (`5` model maps, zero per-recipient refitting).
- For **E1**, selecting recipient layer $\ell_B^\star$ via canonical self-swap / mean single-donor val accuracy is noted explicitly as conservative with respect to the centroid; per-donor val-optimal $(\ell_A^{(d)}, \ell_B^{(d)})$ is also evaluated and reported alongside.

### Dark-Memory Verification (Zero-Leakage, Subject-Lifted, Run on Both `val` and `test`)
On `val` and `test` misses of recipient $B$ where **$\ge 3$ of 4 core donors** recall cleanly (also reporting the strict `4/4` subset):
A miss $(s, o)$ is certified as a dark memory iff $B$ passes at least one of three checks (each reported separately as well as union):
1. **3-shot ICL (`dm_icl`):** correct answer given 3 non-colliding, deduplicated same-relation demonstrations drawn strictly from `train`.
2. **Paraphrase (`dm_para`):** correct answer under the pre-registered paraphrase template.
3. **Subject-lifted candidate ranking (`dm_rank`):** using up to 49 distractors sampled strictly from `train` relation vocabulary (jointly tokenized `prompt + " " + c` with prefix assertion), require ALL THREE of: (i) $o$ ranks #1 by length-normalized log-prob `lp_subj(c)`, (ii) $o$ ranks #1 by subject-lifted PMI `Δlp(c) = lp_subj(c) - lp_null(c)` relative to the relation's neutral placeholder prompt, AND (iii) `Δlp(o) >= 0.5` nats/token.

### Pre-Eval Power Gate (`--stage gate`, Run Before Any Test Swap)
Immediately after `--stage extract` (using ONLY recall/DM pool counts, touching ZERO test swaps):
- We execute `data -> extract -> gate` first and inspect `power_gate.json` BEFORE launching `--stage eval` (`--stage all` halts cleanly if `train_gate_ok` or `test_gate_ok` fails).
- Log `train_shared`, `val_shared`, `test_shared`, per-domain `test_shared` counts, and pooled dark-memory counts (`>= 3/4` and strict `4/4` donors).
- Pre-registered thresholds: `train_shared >= 450`, `test_shared >= 300`, `pooled_dm >= 150`.
- **Gate Failure Action:** If `train_shared < 450` or `test_shared < 300`, inspect `split_counts` and raise `max_per_relation` (rebuilding cleanly from `data` before touching any test swap) — or, if `max_per_relation` is already uncapped, proceed explicitly and label the study underpowered. If `pooled_dm < 150`, record `"H2_power_status": "underpowered_exploratory"` BEFORE running any test swap (still computing and reporting H2 transparently, including both `>= 3/4` and strict `4/4` subsets; note that feeding 3-donor DM centroids into the 4-donor-fit `mp_c_unif` map is conservative against the centroid). If `train_shared < 384`, mark E5b as `skipped_underpowered` rather than silently shrinking `N = 128`.

---

## 5. Pre-Registered Primary Endpoints, 9-Test Holm–Bonferroni Family & Kill Criteria

All confirmatory tests operate on item-level outcomes saved verbatim to JSON, evaluated via **cluster bootstrap (5,000 resamples)** clustered by **pair index `k`** (`H1, H3, H4, H5, H6a, H6b, H8`) or **unique subject ID `s`** (`H2, H7`), accompanied by per-recipient exact McNemar + Stouffer combined z-tests. **Holm–Bonferroni correction** is applied ONCE across the exact **9-test confirmatory family `{H1, H2, H3, H4, H5, H6a, H6b, H7, H8}`** at family-wise $\alpha = 0.05$, and evaluated programmatically by `decide()`:

| ID | Module | Test Type | Confirmatory Endpoint (Cluster-Bootstrapped) | Comparator / Secondary Controls | Pass & Kill / Retire Rule |
|---|---|---|---|---|---|
| **H1** | E1 | One-sided (`> 0`) | Cross-fitted leave-recipient-out `Centroid C* -> B` (val-selected $D_{\text{hub}}^\star$) minus **mean single-donor** `A_i -> B` (val-selected $D_{\text{single}}^\star$) at matched canonical $\ell_B^\star$ (pair-clustered across 5 recipients). | Also reported vs. **B-space ensemble** (`H1_vs_bspace_ensemble`), vs. **per-donor optimal $\ell_B^{(d)}$**, vs. **val-best single donor**, and vs. shuffled/mean-key nulls. | Pass iff `diff > 0` and `Holm p < 0.05`. If not, retire "centroid denoising beats mean single donor". |
| **H2** | E1 | One-sided (`> 0`) | `Centroid C* -> B` dark-memory recovery minus **mean recalling single-donor** recovery on shared dark memories ($\ge 3/4$ core donors recall; subject-ID clustered). | Also reported vs. B-space ensemble, strict `4/4` subset, per-check breakdown (`icl`/`para`/`rank`), and shuffled null. | Pass iff `diff > 0` and `Holm p < 0.05` (flagged exploratory if pre-eval gate `< 150` pooled DM). Otherwise retire "centroid improves dark-memory unlocking". |
| **H3** | E1 | One-sided Non-Inferiority (`drop < 0.02`) | True $O(M)$ canonical-layer hub chain `A -> Hub -> B` (val-retrieval-selected `D_hub_all5`, unscaled hub RMS decode) vs. direct canonical maximal-rank `A -> B` (`global_s` scale) across all 20 ordered pairs (pair-clustered). Test `H0: mean(direct - hub) >= 0.02`. | Also report pooled retention `mean(hub)/mean(dir)`, median/min across all 20 pairs (`NaN` only if `dir == 0`), and direct val-selected `D_single_star` sensitivity comparison. (Asymmetry in `D` and `global_s` is conservative against the hub.) | Pass iff `Holm p < 0.05` (upper 95% drop $\le 0.02$) AND `median_retention >= 0.95`. Kill rule: if `median_retention < 0.90`, hub routing loses material causal fidelity. |
| **H4** | E2 | One-sided (`> 0`) | **Leave-One-Relation-Family-Out (LORFO)** maximal-rank partial-isometry swap accuracy across all 6 relation families minus **LORFO shuffled-anchor null** (pair-clustered). | Benchmarked against **anchor-count-matched in-domain** accuracy + 3-way **Subject-Entity-Type LOTO** (`Person`/`Place`/`Org-Product`). | Pass iff `diff > 0`, `Holm p < 0.05`, AND `LORFO >= 50%` of anchor-matched in-domain accuracy. Kill if fails null or `< 50%`. |
| **H5** | E2 | Two-sided (`!= 0`) | Per-fold val-selected $D^\star_{\text{fold}}$-truncated Procrustes minus **maximal-rank partial-isometry** Procrustes ($D = \mathrm{rank}(\text{train})$) on LORFO causal swaps (zero fold leakage; pair-clustered). | Full `D_SWEEP_GRID` retrieval vs. causal curve and anchor scaling curve $N \in \{64, 128, 256, 512, 1024\}$. | Two-sided discovery test (`Holm p < 0.05`): records honestly whether stripping tail dims helps, ties, or hurts LORFO transfer. |
| **H6a** | E3 | One-sided (`> 0`) | Val-selected confirmatory embedder (`bge_large` or `e5_large`) **subject-only** embedding $\to$ 7B–9B LLM swap accuracy minus shuffled-anchor null (pair-clustered). | Benchmarked vs. LLM$\to$LLM; `bge_small` reported as exploratory 384d scaling arm; dark-memory recovery also logged. | Pass iff `diff > 0`, `Holm p < 0.05`, AND `acc >= 0.05`. |
| **H6b** | E3 | One-sided (`> 0`) | Val-selected confirmatory embedder (`bge_large` or `e5_large`) **contextualized** embedding $\to$ 7B–9B LLM swap accuracy minus shuffled-anchor null (pair-clustered). | Same as H6a. | Pass iff `diff > 0`, `Holm p < 0.05`, AND `acc >= 0.05`. Overall H6 claim retires iff BOTH `H6a` and `H6b` fail. |
| **H7** | E4 | One-sided (`> 0`) | Macro-mean across 5 recipients of per-recipient AUROC of **hub-space angular similarity** $\cos(\hat{z}_B^{\text{hub}}, C^\star)$ (fixed positive direction) minus **conservative oracle-direction next-token entropy baseline** `max(AUC_ent, 1 - AUC_ent)` (subject-ID clustered). | Also report val-calibrated signed entropy & norm baselines, B-space cosine diagnostic, and strict `4/4`-donor AUROC. | Pass iff `macro_diff > 0` and `Holm p < 0.05`. Otherwise retire "geometric dark-memory detector beats entropy". |
| **H8** | E5 | One-sided (`> 0`) | **Anchor-Constrained CSLS-ICP** (`N = 128` paired anchors + strictly disjoint unpaired `u_ids_A`, `u_ids_B`; fixed `steps=30, dt=0.25, anchor_weight=0.5, csls_k=10, anchor_drop_tol=0.05, step_trust=0.25, D_icp=min(256, len(u_ids_A)-1)`) minus **raw $N = 128$ partial-isometry Procrustes** (pair-clustered). | Clean 2x2 ablation: `csls_unconstrained` (isolating legality gate) and `nn_unconstrained` (isolating CSLS vs. NN). | Pass iff `diff > 0` and `Holm p < 0.05`. Otherwise record honestly that semi-supervised ICP adds no causal gain on disjoint unpaired clouds. |

### Exploratory Diagnostics (Explicitly Outside Holm)
- **E5a Shell-Radius Geometry:** `global_s` vs. `centered_shell` (normalization to projected mean centered radius) vs. `full_shell` (normalization to mean full-space norm) vs. `unscaled`.
- **E2b Subject-Entity-Type LOTO & Anchor/D Curves:** 3-way `Person` / `Place` / `Org-Product` generalization, $D^\star_{\text{ret}}$ vs. $D^\star_{\text{causal}}$, and $N$-anchor scaling.
- **E4b Holonomy vs. Causal Chaining ($A \to B \to C$):** Matrix triangle-closure residual in $D = 256$ vs. $D = \min(1024, \text{rank})$ across all 20 triples of 6 LLMs, correlated against actual 60-triple causal chaining drop `acc(A->C) - acc(A->B->C)` reported primarily at the independent **10-triple averaged level** ($n_{\text{eff}} = 10$, averaging the 6 ordered chain drops per unordered triple) alongside the raw 60-chain view + `qwen25_1p5b` closure burden.
- **Replication Control:** Early-layer `mKNN`-peak swap accuracy vs. val-selected causal layer accuracy.

---

## 6. Provenance, Checkpointing & Verification Plan

1. **Round-1 & Round-2 Opus 5.5 Adversarial Reviews:** Round-1 findings logged and remediated above; Round-2 read-only audit verifies every P0/P1 fix before any GPU launch.
2. **Expanded Smoke-Test Suite (`--smoke` + GPU preflight):**
   - Article/quote `match_generation` unit tests (`" a politician"` -> `"politician"`, `" the United States"` -> `"United States"`).
   - Collision-free derangement uniqueness assertions (`build_swap_pairs`).
   - Production-ratio `N = 600, d = 4096` partial-isometry `1e-12`-perturbation invariance assertion.
   - 2-fold cross-fit GPA hub denoising & operator-frame alignment assertion.
   - Binding legality-constraint assertion in `fit_semisupervised_csls_icp` (tight `anchor_drop_tol` forces rejections and preserves anchor floor while unconstrained drifts).
   - Synthetic correlated-cluster bootstrap width assertion (~$\sqrt{5}\times$ wider CI than naive pooled bootstrap).
   - GPU preflight verifies real-tokenizer localization & joint candidate prefix tokenization across all 6 LLMs, Gemma-2 eager + dynamic cache compatibility, and hook identity + non-identity logit shift + exact `hidden_states[ell+1]` readback.
3. **Granular Provenance-Checked Atomic Checkpointing:** Every dataset, extraction (`DONE.json`), and per-recipient per-block eval (`E1`, `E2`, `E3`, `E4b`, `E5`) written atomically via temp+`os.replace` with full provenance hash verification.
4. **Post-Run Preservation:** Download final JSON + dataset summary to `experiments/platonic_centroid_causal/results/`, verify non-empty integrity, immediately terminate only our Colab session (`platonic-g4`), and verify zero lingering sessions from this run (leaving unrelated active L4 sessions untouched).
