---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-organ4-procrustes-50k-001
version: 2.1.0
last_updated: 2026-11-29
status: active
author: Antigravity
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: convergence-ledger-001
    relationship: informs
child_docs: []
related_docs:
  - doc_id: findings-coherence-capital-50k-wikitext-001
    relationship: extends

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: coherence-capital, procrustes-gauge, orthogonal-transport, npd-folding, wikitext-103, zero-nn, wave-12

# SYNCHRONIZATION
last_sync: 2026-11-29
sync_notes: v2.1.0 full remediation closing Claude Fable 5.2 Round-2 R2-P1-1 and R2-P2-1..12 (fresh Pillar 1 seeds 42711..42730, canonical per-stratum Pillar 4 shift removal, 10k bootstrap, cache builder + full hashes).
---

# Analytical Orthogonal Procrustes Gauge Transport & Associative `R_super` Folding on the 50,257-Token Coherence Capital Atlas

**Date:** 2026-11-29 (v2.1.0, post-Fable-R2 remediation)  
**Philosophy & Scope:** Zero neural networks, zero backpropagation, zero autograd, zero SGD, and zero LLM supervision or LLM hyperparameter tuning. Every representation and operator is constructed analytically via coherence physics and closed-form linear algebra instantiating **Wave 12 Lean 4 Theorems 4, 5, and 6** (`Foundation/Rung0_Substrate/ChiralStrategyAndGaugeComposition.lean`, `Foundation/main @ 0ac350751`, `2,551` zero-`sorry` nodes).  
**Evaluation Hygiene Disclosure:** Pillar 1 (`v2.1.0`) was evaluated on **20 genuinely new unseen generator seeds (`42711..42730`)** never touched in Round 1 or Round 2. Pillars 2–4 re-evaluate the WikiText-103 `test` split (`60` articles; `33` post-1202 articles for Pillar 3) and the `160` hand-constructed compositional probes after Round-1 and Round-2 audit fixes (with the Pillar 1 contrast set and shift-removed 2×2 metric specified during audit remediation); accordingly, Pillars 2–4 are **remediated post-audit evaluations**, not first-look untouched confirmatory draws. Hyperparameters remain strictly locked in the untouched `v2.0.0` `train`+`val` calibration receipt (`val_calibration_organ4_procrustes_50k.json`).

**Primary Receipts:**
- Remediated 4-pillar results (`v2.1.0`, `11` SHA-256 provenance digests, UTC timestamps): `experiments/zero_nn_e7_frontier/results_organ4_procrustes_50k.json`
- Verbatim timestamped execution log (`v2.1.0`): `experiments/zero_nn_e7_frontier/run_organ4_procrustes_50k_v21.log`
- Train-only deterministic cache builder: `experiments/zero_nn_e7_frontier/build_organ4_50k_caches.py`
- Strictly `train`+`val` calibration receipt (`v2.0.0`, reused unchanged): `experiments/zero_nn_e7_frontier/val_calibration_organ4_procrustes_50k.json`
- Adversarial audits (Round 1, Round 2, & Round 3 **`PASS: 0 P0, 0 P1`**): `FABLE_AUDIT_ORGAN4_PROCRUSTES_50K_2026-11-29.md`, `FABLE_AUDIT_ORGAN4_PROCRUSTES_50K_R2_2026-11-29.md`, `FABLE_AUDIT_ORGAN4_PROCRUSTES_50K_R3_2026-11-29.md`
- Library module & unit tests (`zero_nn v0.4.2`, `41/41` `pytest` PASS): `platonic-manifolds/zero_nn/procrustes_gauge.py`, `platonic-manifolds/tests/test_procrustes_gauge.py`

---

## Executive Summary

We evaluate analytical Orthogonal Procrustes gauge transport coupled to our **50,257-token GPT-2 BPE Directed Jordan-Wielandt Coherence Capital Atlas (`CC_dirJW_p0.5`, `d = 128` per fiber, `CONV-012`)** across four pillars: (1) a controlled synthetic multi-clause grammar testing true `R_super`-applied associative NPD folding on fresh unseen seeds `42711..42730`, (2) full 50,257-token WikiText-103 next-token language modeling (`25×` vocabulary, `2×` fiber dim, `7.8×` operator bank vs `d425` `OG5`), (3) wider 33-article post-1202 holdout sentence alignment to frozen `GPT-2 (L6, L12)` and `Qwen2.5-1.5B (L14)`, and (4) 160 hand-constructed compositional English probes.

### Headline Verdicts (Strictly Scoped to Measured Data)

1. **Pillar 1 — True `R_super`-Applied Associative NPD Folding (`n = 20` fresh unseen seeds `42711..42730`, synthetic multi-clause grammar): 5 OF 6 CONTRASTS FAVOUR HERO (`p_holm6 = 1.14e-05`); 1 SIGNIFICANT OUTER-ROLE DEFICIT (`-1.73 pp`, `p_holm6 = 6.60e-04`).**
   - **Isolating `R_super` without zero-by-construction baselines:** Comparing `npd_r_super_applied` against `npd_span_deletion_with_z_super` (identical `99.90%` inner `z_super` retention, omitting only `R_super` outer application) yields **`+49.45 pp`** on outer polarity (`99.65%` vs `50.20%`, `20/0/0`) and **`+36.23 pp`** on joint-all exact accuracy (`75.92%` vs `39.70%`, `20/0/0`, `p_holm6 = 1.14e-05`), alongside a candid **`-1.73 pp`** significant deficit on raw outer role (`87.21%` vs `88.94%`, `2/1/17`, `p_holm6 = 6.60e-04`). As an untested mechanistic hypothesis, this small outer-role trade-off may reflect finite-sample deviation of `R_locked[REL_POS]` from the exact identity ($\|R_{\text{pos}} - I\|_F = 0.3383$).
   - **Fair single-vector flat comparison:** On `outer_joint_acc` (`MainAgent & MainPat & OuterPol`), `npd_r_super_applied` beats `flat_unfolded_gauge` **`76.30%` vs `5.03%`** (**`+71.28 pp`, `20/0/0`, `p_holm6 = 1.14e-05`**).
   - **Fixed-heuristic-basis commuting comparator & critical commutativity caveat (`R2-P1-1`):** Giving the closed-form commuting comparator (`abelian_commuting_signed` in $Q^\top (SO(2)^{20} \times O(1)^8) Q$, `20/20` seeds $\det = -1$, commutator $\le 2.439 \times 10^{-14}$) reflection axes in a **fixed Schur/eigenvector heuristic basis $Q$** lets it solve unseen Depth-2/3 double- and triple-negation outer polarity to **`99.52%`** (confirming negation parity is Abelian), while collapsing to **`12.35%`** on inner SRC/ORC roles (`+87.55 pp` gap vs `99.90%` unconstrained closed-form `O(48)`) and `25.51%` on main-clause outer role (`0.00%` joint-all, making the `+75.92 pp` joint-all delta a floor contrast against `0 / 4,000`). **Crucial scope caveat:** during Round-2 auditing, Claude Fable 5.2 constructed an explicit existence witness — an exactly commuting $SO(2)^{24}$ family (commutator $1.9 \times 10^{-13}$) found by gradient search over the shared basis — that achieves **`93.43%` mean inner-role argmax accuracy (`min 86.36%`)** on this same grammar by splitting the head noun across both role slots at lower amplitude than the embedded noun. Therefore, the `12.35%` vs `99.90%` collapse demonstrates that **closed-form fitting in a fixed heuristic commuting basis fails** where closed-form unconstrained $O(48)$ succeeds cleanly — **not** an impossibility theorem for commuting orthogonal families on SRC/ORC argmax decoding.

2. **Pillar 2 — Full `50,257`-Token WikiText-103 Next-Token LM (`60` real Wikipedia articles partitioned into `20` strictly article-disjoint chunks, `0` split articles, `277,498` transitions): ALL 10 HOLM CONTRASTS PASS `20/0` (`p_holm10 = 1.907e-05`).**
   - **Scope note on $\rho = 0$:** Validation selected lag-2 single-operator transport $\rho = 0.0$ (`ValSub PPL = 607.45` at $\alpha = 0.45$) over multi-step recurrent transport ($\rho = 0.25$: `608.63`; $\rho = 0.45$: `626.73`). Because each prediction at $\rho = 0$ applies one word operator $R_{w_t}$ (no operator products $R_a R_b$), Pillar 2 tests **per-word full $O(128)$ orthogonal lag-2 transport (`8,128` DOF/op)** against a 64-parameter fixed-basis $SO(2)^{64}$ subgroup, per-arm `val`-tuned identity controls, permuted null, and four Ridge linear comparators — **not** a non-abelian commutator effect.
   - With per-arm `val`-locked $\alpha$ and $\beta^*$ (all recorded in `val_calibration_organ4_procrustes_50k.json`), **`procrustes_O128_gauge`** achieves **`PPL = 614.41` (`NLL = 6.4207`, `Top-1 = 11.52%`, `MRR = 0.1915`)**, unanimously beating all 9 continuous comparators (`20/0` chunks, `p_holm10 = 1.907e-05`): `static_cc_atlas` (`791.75`, `-177.34` PPL), `identity_op_val_alpha` (`755.20` at $\alpha = 0.30$, `-140.79` PPL), `identity_op_matched_alpha` (`797.81` at $\alpha = 0.45$, `-183.40` PPL), `permuted_op_null` (`835.42`, `-221.01` PPL), `abelian_torus_op` (`703.45`, `-89.04` PPL), and **every Ridge variant** (`ridge_count_scaled_opt = 691.02`, `ridge_linear_raw = 707.41`, `ridge_zero_prior_opt = 711.58`, `ridge_linear_unit_rot = 732.68`: `-76.61` to `-118.27` PPL).
   - Adding backtracking spherical nematic relaxation (`procrustes_O128_plus_relax`, `val`-selected $\gamma_{\text{nem}} = 32.0$, `6` steps; `99.9996%` of rows moved [all `277,497` non-zero rows], tangent gradient norm reduced `0.2282 -> 0.0016`, mean energy drop `-0.01922`) further lowers test perplexity by **`-17.37` PPL** (`20/0` chunks, `p_holm10 = 1.907e-05`) to **`PPL = 597.04` (`NLL = 6.3920`, `Top-1 = 11.56%`, `MRR = 0.1922`)**.
   - **Honest symbolic count ceiling:** Exact 50,257-token count models on the same 119.08M train tokens reach `PPL = 185.94` (`symbolic_kn_bigram`, `3.2×` lower than `597.04`) and `107.86` (`symbolic_trigram_kn2_backoff`, `5.5×` lower; 20-context probability-sum error $\le 2.22 \times 10^{-16}$ for both).

3. **Pillar 3 — Wider `33`-Article Post-1202 Holdout (`400` sentences, `min_block = 1389`, `0` `<|endoftext|>`): HONEST TRADE-OFF (Identity Wins Broad Retrieval; Procrustes Preserves the Recurrence Order Signal While Other Operator Families Degrade It).**
   - **Broad Retrieval (`10,000`-draw article-clustered bootstrap across all 33 articles):** **`cc_identity_recurrent`** leads every retrieval target (`GPT-2 L6 Top-1 = 99.25%`, `GPT-2 L12 Top-1 = 63.25% / Top-10 = 93.75% / MRR = 0.7414`, `Qwen2.5-1.5B L14 Top-1 = 97.00%`), significantly beating `cc_procrustes_gauge` (`55.25% / 89.25% / 0.6748` on `G12`, `p_holm7 = 0.0014 / 0.0035 / <= 0.0007`; `91.75%` `Q14` Top-1, `p_holm7 <= 0.0007`), while `cc_procrustes_gauge` retains `100.00%` Top-10 on `GPT-2 L6` and `Qwen2.5-1.5B L14`.
   - **Forward-vs-Reversed Order Sensitivity (raw & LOO mean-shift-removed 2×2):** On raw 2×2, `cc_identity_recurrent` leads `GPT-2 L12` (`89.00%` vs `73.25%`, `p_holm7 <= 0.0007`) while `cc_procrustes_gauge` leads `Qwen2.5-1.5B L14` (`81.75%` vs `69.25%`, `p_holm7 = 0.0036`). After **leave-one-out mean-shift removal**, `cc_procrustes_gauge` (`80.50%` G12, `82.00%` Q14) **preserves the order signal of operator-free recurrence** — statistically tying `cc_identity_recurrent` (`79.50%` G12 `p_holm7 = 0.786`, `80.00%` Q14 `p_holm7 = 0.909`) and `cc_ordered_uv_unif` (`76.50%` / `79.50%`, `p_holm7 = 0.342 / 0.909`) — while **significantly outperforming every other operator family on both LLMs** (all deltas relative to `cc_procrustes_gauge`): `cc_abelian_gauge` (`-10.50 pp` G12 `p_holm7 = 0.0012`, `-10.00 pp` Q14 `p_holm7 = 0.0060`), `cc_permuted_gauge_null` (`-25.75 pp` / `-21.25 pp`, `p_holm7 <= 0.0007`), `cc_ridge_linear_raw` (`-20.25 pp` / `-22.75 pp`, `p_holm7 <= 0.0007`), and `cc_ridge_linear_unit_rot` (`-18.00 pp` / `-14.50 pp`, `p_holm7 <= 0.0007`).

4. **Pillar 4 — `160` Hand-Constructed Compositional English Probes (`0 / 0` punctuation-normalized overlap with WikiText-103 `val` & `test`, canonical per-stratum LOO shift removal): HONEST NULL AFTER HOLM CORRECTION.**
   - On the `100` minimal role-swaps (`4 × 25` strata, incl. `25` exact-BOW English SRC/ORC pairs), `cc_procrustes_gauge` reaches `61.0%` raw (`57.0%` canonical per-stratum shift-removed) on `GPT-2 L12` (`+11.0 pp` raw `p_2s = 0.0366, p_holm10 = 0.366`; `+7.0 pp` SR `p_2s = 0.197, p_holm10 = 1.0` vs `cc_mean` `50.0%`) and `54.0%` raw (`59.0%` SR) on `Qwen2.5-1.5B L14` (`+9.0 pp` SR `p_2s = 0.0882, p_holm10 = 0.794`), with **zero Holm-10 significant wins** and trailing `cc_ordered_uv_unif` (`65.0%` G12 / `60.0%` Q14 SR) and `cc_ridge_linear_raw` (`59.0%` / `59.0%` SR).
   - Direct lexical negations (`30` pairs) saturate at `100.0%` raw 2×2 across all 8 composers (including `cc_mean`) due to literal `"did not"` presence, dropping to `56.7%–80.0%` across both LLMs (`63.3%–80.0%` on `GPT-2 L12`, `56.7%–80.0%` on `Qwen2.5-1.5B L14`) after canonical LOO mean-shift removal (with `cc_mean` at `73.3%` G12 / `70.0%` Q14).
   - Compositional polarity-inversion triplets (`30` `"was not good"` vs `"was bad"`) show negative cosine shift toward the antonym across **all 8 Zero-NN composers (`-0.0394` to `-0.0858`, `0%` positive)** as well as **frozen `GPT-2 L12` (`-0.0096`, `16.7%` positive) and frozen `Qwen2.5-1.5B L14` (`-0.0174`, `6.7%` positive)**.

---

## 1. Pillar 1: True `R_super`-Applied Associative NPD Folding (Synthetic Multi-Clause Grammar)

**Transparent Scope (`organ4_pillar1_r_super_npd.py`, `20` genuinely fresh unseen seeds `42711..42730`):**  
- Controlled synthetic grammar with anonymous integer vocabulary (`V = 49`; zero strings, zero parse trees, zero neural nets, zero backprop). Input token vectors `Z_tok` equal the generator's unit embeddings (also used as the decode codebook); Depth-0 and Depth-1 calibration corpora are supplied separately (`600` Depth-0 + `440` Depth-1); cluster count `k = 7` matches the 7 active Depth-0 syntactic classes; and atomic relative clauses have 4-token spans discovered from Depth-1 (`cal_min_span_len = 4` across all seeds).
- Nouns `20..31` **never appear in any relative clause during calibration** and are used exclusively for zero-shot Depth-2 (`100` sents/seed) and Depth-3 (`100` sents/seed) testing.
- **How `zero_nn.fold_sequence_with_r_super` is exercised:** Recursive NPD peels innermost-to-outermost spans; outer transport invokes `fold_sequence_with_r_super` on 1-token virtual super-node slots carrying the composed orthogonal clause operator $R_{\text{super}} = \prod R_{\text{locked}}[\text{opener}] \in O(48)$ (`apply_r_super=True`, `inject_super_state=False`), while preserved inner clause states `z_super` are computed via the separate inner-clause bank `R_inner`.
- **Commuting signed Abelian comparator (`abelian_commuting_signed`, fixed heuristic basis):** Uses `zero_nn.fit_commuting_signed_orthogonal` in $Q^\top (SO(2)^{20} \times O(1)^8) Q \subset O(48)$ with a **fixed Schur/eigenvector heuristic basis $Q$** (built from Depth-0+1 role-supervised targets and **not** jointly optimized during Gauss-Seidel sweeps). Its 8 $O(1)$ sign-flip axes align to the Depth-1 clause-opener covariance difference (`20/20` seeds recover $\det(R_{\text{locked}}[\text{REL\_NEG}]) = -1.0$, with exact pairwise commutation $\le 2.439 \times 10^{-14}$ on inner ops and $\le 3.256 \times 10^{-15}$ on locked ops). As shown by Claude Fable 5.2's Round-2 existence witness (`93.43%` inner argmax accuracy via a gradient-optimized commuting $SO(2)^{24}$ basis), this comparator measures **closed-form heuristic-basis fitting** rather than a theoretical upper bound on all commuting families.

### Zero-Shot Depth-2, Depth-3, and Combined Results (`n = 20` Fresh Unseen Seeds `42711..42730`)

| Arm | Outer Role (D2 / D3 / Comb) | Outer Polarity (D2 / D3 / Comb) | Outer Joint (D2 / D3 / Comb) | Inner SRC/ORC (D2 / D3 / Comb) | **Joint ALL Exact (D2 / D3 / Comb)** |
|---|---|---|---|---|---|
| **`npd_r_super_applied`** | `87.60%` / `86.83%` / **`87.21%`** | `99.65%` / `99.65%` / **`99.65%`** | `77.20%` / `75.40%` / **`76.30%`** | `99.91%` / `99.88%` / **`99.90%`** | `77.00%` / `74.85%` / **`75.92%`** ± `5.40%` |
| `npd_span_deletion_with_z_super` | `89.35%` / `88.52%` / `88.94%` | `49.80%` / `50.60%` / `50.20%` | `39.95%` / `39.70%` / `39.83%` | `99.91%` / `99.88%` / `99.90%` | `39.90%` / `39.50%` / **`39.70%`** ± `5.29%` |
| `npd_span_deletion_only` *(diag)* | `89.35%` / `88.52%` / `88.94%` | `49.80%` / `50.60%` / `50.20%` | `39.95%` / `39.70%` / `39.83%` | `2.50%` / `3.08%` / `2.79%` | `0.00%` / `0.00%` / `0.00%` |
| `flat_unfolded_gauge` *(single-vec)* | `37.92%` / `29.78%` / `33.85%` | `76.85%` / `64.55%` / `70.70%` | `7.50%` / `2.55%` / **`5.03%`** | `3.35%` / `3.31%` / `3.33%` | `0.00%` / `0.00%` / `0.00%` |
| `abelian_commuting_signed` *(fixed heuristic $Q$)* | `24.68%` / `26.35%` / `25.51%` | `99.50%` / `99.55%` / **`99.52%`** | `4.85%` / `6.15%` / `5.50%` | `12.61%` / `12.08%` / **`12.35%`** | `0.00%` / `0.00%` / `0.00%` |

### Six Paired Contrasts (Exact `2^20` DP 2-Sided Wilcoxon, Holm-6 Adjusted, Combined D2+D3)

| Contrast | Mean $\Delta$ | Wins / Ties / Losses | Exact 2-Sided $p$ | Holm-6 $p_{\text{adj}}$ | Interpretation |
|---|---:|---:|---:|---:|---|
| `npd_r_super_applied` vs `npd_span_deletion_with_z_super` (Outer Polarity) | **`+49.45 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | Favours hero (`R_super` parity transport) |
| `npd_r_super_applied` vs `npd_span_deletion_with_z_super` (Joint ALL Exact) | **`+36.23 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | Favours hero (`R_super` joint gain) |
| `npd_r_super_applied` vs `npd_span_deletion_with_z_super` (Outer Role) | **`-1.73 pp`** | `2 / 1 / 17` | `6.599e-04` | **`6.599e-04`** | **Significant deficit** (trade-off) |
| `npd_r_super_applied` vs `flat_unfolded_gauge` (Outer Joint — *fair single-vec*) | **`+71.28 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | Favours hero (NPD folding vs flat) |
| `npd_r_super_applied` vs `abelian_commuting_signed` (Inner SRC/ORC) | **`+87.55 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | Closed-form $O(48)$ vs fixed heuristic $Q$ *(not commutativity bound; see caveat)* |
| `npd_r_super_applied` vs `abelian_commuting_signed` (Joint ALL) | **`+75.92 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | Floor contrast (comparator `0 / 4,000`) |

**Verified Algebraic Invariants (All 20 Fresh Seeds `42711..42730`):**
- Unsupervised Depth-1 opener discovery: `20/20` seeds exact `{REL_POS, REL_NEG}`; consensus-field cluster purity `mean = 0.994898` (`min = 0.979592`).
- Clause-level reflection norm: `mean ||R_locked[REL_NEG] - I||_F = 2.0146` (exact 1D reflection = `2.0000`), `mean ||R_locked[REL_POS] - I||_F = 0.3383`.
- Operator-chain associativity (`fold_sequence_with_r_super` on `R_flat` with `inject_super_state=True`, `800` total checks across `cal_d1` and `te_d2`): **`max_err = 2.662e-15`**.
- Max orthogonality error: step operators `R_ops` **`1.871e-14`**, composed `R_super` **`4.067e-14`**.
- Commutators: Non-Abelian inner ops `mean = 9.9028` vs Abelian inner `max = 2.439e-14` and locked `max = 3.256e-15`.
- Gauss-Seidel backtracking progress: `6,237` accepted objective-increasing updates across 20 seeds, `mean_nonab_gs_obj_gain = +1.737461`.

---

## 2. Pillar 2: Full `50,257`-Token WikiText-103 Next-Token Language Modeling

**Setup & Strictly `train`+`val` Calibration (`val_calibration_organ4_procrustes_50k.json` v2.0.0, reused unchanged):**
- **Atlas:** Deterministic 50,257-token `CC_dirJW_p0.5` (`d = 128` `U_out` + `128` `W_in`, `gamma_self = 10292.3067`, `logC = 18.340009`, `pr_jw = 103.23`, `monotone_legal = True`), built deterministically by `build_organ4_50k_caches.py` from the upstream pre-existing sparse SPPMI matrix `cache/wt103_pool49m_sppmi_dir.npz` carried over from `CONV-012`.
- **Operators (`K_op = 2,000`, `min_count = 50`):** Accumulated strictly on all `119,085,169` WikiText-103 `train` tokens (skipping `<|endoftext|>`) by `build_organ4_50k_caches.py`. Note that `wikitext103_gpt2_tokens.pt` is a single pickled archive containing `train`, `val`, and `test`; `build_organ4_50k_caches.py` and `calibrate_organ4_procrustes_50k_val.py` immediately discard unused splits on load without inspecting them. Exact `UW` invariants: Procrustes `max_orth_err = 3.587e-14`, `procrustes_fro_norm = 11.3137`; Abelian $SO(2)^{64}$ `max_orth_err = 7.299e-14`, `max_commutator = 4.542e-14`; Ridge Frobenius norms: fixed (`lam=0.05`) `16.2663`, count-scaled (`lam_rel=5.0`) `10.5334`, zero-prior (`lam_rel=0.1`) `3.9107`.
- **Full Receipted `val` Calibration & Grid-Edge Disclosures (`R2-P2-8`):**
  - `lam_proc = 0.20` (interior minimum between `0.05` and `5.0`); `lam_ridge_fixed = 0.05` (flat bottom edge: `704.62` vs `704.66` at `0.20`).
  - Full 16-variant count-scaled & zero-prior Ridge sweep on `ValSub` (`60,470` transitions) selected `ridge_count_scaled_opt` (`shrink_to_identity=True, lam_rel=5.0, normalize_rot=False`, `ValSub PPL = 688.31`, `ValFull = 681.68` at $\alpha = 0.40, \beta = 8.5$) and `ridge_zero_prior_opt` (`shrink_to_identity=False, lam_rel=0.1, normalize_rot=False`, `ValSub PPL = 709.01`, `ValFull = 701.00` at $\alpha = 0.40, \beta = 8.0$). **Grid-edge note:** `ridge_zero_prior_opt` `lam_rel = 0.1` is at the bottom edge of `[0.1, 1.0, 5.0, 20.0]` and monotone decreasing, bounded below by the near-OLS limit (`~704.6` on `ValSub`, still `>90` PPL behind Procrustes).
  - Recurrent state sweep on `ValSub`: `rho = 0.0` (`607.45` at $\alpha = 0.45$) beat `rho = 0.25` (`608.63`) and `rho = 0.45` (`626.73`). Per-arm $\alpha$ was tuned individually on `[0.20, 0.30, 0.40, 0.50]` for comparators (`identity_op_val_alpha` selected $\alpha = 0.30$; `abelian`, `ridge_raw`, `ridge_cs`, `ridge_zp` selected $\alpha = 0.40$; `ridge_unit_rot` hit bottom edge $\alpha = 0.20$) and on the 5-point grid `[0.25, 0.35, 0.40, 0.45, 0.55]` for `procrustes` (selecting interior $\alpha = 0.45$; the `76+` PPL test margins are insensitive to a `0.05` $\alpha$ step).
  - Spherical relaxation $\gamma_{\text{nem}}$ was swept over `[1, 2, 4, 8, 16, 32]`, selecting the top grid edge `32.0` (still improving slightly: `591.73` at `16.0` vs `590.77` at `32.0` on `ValSub`, `586.90` on `ValFull`).
- **Exact Article-Disjoint Test Partition:** Rejecting the two mid-sentence equations in `"Constant k filter"` yields **exact `60` complete Wikipedia articles** partitioned into `20` strictly article-disjoint chunks (`1–4` articles/chunk, `13,268–15,727` transitions/chunk, `277,498` total transitions, `0` split articles, `73.11%` `K_op = 2,000` coverage).
- **Numerical & Normalization Audits:** 3-arm MPS-vs-CPU64 parity (`2,048` transitions): `abs_mean_nll_diff <= 1.194e-07`, `max_token_nll_diff <= 3.489e-06`. Count-model 20-context normalization error (frequent, median, rare contexts): `<= 2.22e-16` for both `symbolic_kn_bigram` and `symbolic_trigram_kn2_backoff`.

### Held-Out WikiText-103 `test` Results (`V = 50,257`, `60` Articles -> `20` Disjoint Chunks, `277,498` Transitions)

| Arm | $\alpha^*$ (`val`) | $\beta^*$ (`val`) | Overall NLL | **Overall PPL** | Matched-$\beta$ PPL ($\beta=9$) | In-Top-2K PPL (`73.1%`) | Tail PPL (`26.9%`) | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`procrustes_O128_plus_relax`** | `0.45` | `9.0` | **`6.3920`** | **`597.04`** | **`597.04`** | **`625.03`** | `527.11` | **`11.56%`** | **`27.23%`** | **`0.1922`** |
| **`procrustes_O128_gauge`** | `0.45` | `9.0` | **`6.4207`** | **`614.41`** | **`614.41`** | **`650.23`** | `526.69` | `11.52%` | `27.03%` | `0.1915` |
| `ridge_count_scaled_opt` ($\lambda_{\text{rel}}=5$) | `0.40` | `8.5` | `6.5382` | `691.02` | `694.40` | `775.77` | `504.55` | `9.92%` | `26.15%` | `0.1777` |
| `abelian_torus_op` ($SO(2)^{64}$) | `0.40` | `8.5` | `6.5560` | `703.45` | `705.77` | `796.61` | `501.64` | `9.83%` | `25.39%` | `0.1737` |
| `ridge_linear_raw` ($\lambda=0.05$) | `0.40` | `8.0` | `6.5616` | `707.41` | `719.09` | `773.41` | `555.07` | `10.82%` | `26.88%` | `0.1876` |
| `ridge_zero_prior_opt` ($\lambda_{\text{rel}}=0.1$) | `0.40` | `8.0` | `6.5675` | `711.58` | `723.81` | `781.41` | `551.70` | `10.74%` | `26.78%` | `0.1867` |
| `ridge_linear_unit_rot` ($\lambda=0.05$, norm) | `0.20` | `8.0` | `6.5967` | `732.68` | `746.19` | `833.96` | `515.28` | `9.89%` | `25.56%` | `0.1761` |
| `identity_op_val_alpha` ($R = I$) | `0.30` | `8.0` | `6.6270` | `755.20` | `768.70` | `882.30` | `494.78` | `8.27%` | `23.49%` | `0.1564` |
| `static_cc_atlas` (lag-1 CC) | `0.00` | `7.5` | `6.6742` | `791.75` | `823.12` | `943.10` | **`492.11`** | `8.83%` | `23.17%` | `0.1595` |
| `identity_op_matched_alpha` ($R = I$) | `0.45` | `8.0` | `6.6819` | `797.81` | `809.76` | `900.67` | `573.75` | `7.64%` | `22.74%` | `0.1495` |
| `permuted_op_null` (scrambled $O(128)$) | `0.45` | `8.5` | `6.7279` | `835.42` | `837.80` | `985.82` | `532.68` | `8.32%` | `23.23%` | `0.1553` |
| *`symbolic_unigram_prior`* *(ref)* | — | — | `7.4654` | `1,746.53` | — | — | — | — | — | — |
| *`symbolic_kn_bigram`* *(exact 50K ref)* | — | — | `5.2254` | `185.94` | — | `241.85` | — | — | — | — |
| *`symbolic_trigram_kn2_backoff`* *(ref)* | — | — | `4.6808` | `107.86` | — | `133.68` | — | — | — | — |

**Backtracking Spherical Relaxation Optimization Telemetry (`procrustes_O128_plus_relax`, $\gamma_{\text{nem}} = 32.0$, `6` steps):**
- Rows moved: `99.9996%` (`277,497 / 277,498` — every non-zero active row moved; 1 zero-vector inactive token transition remained at norm `0`, explaining `max_unit_norm_err = 1.0`).
- Mean spherical displacement: `0.139008`; accepted substeps: `1,664,892`; backtrack rejections: `2,357,925`.
- Mean energy: `-0.846427 -> -0.865649` (`mean_energy_drop = -0.01922268`).
- Mean spherical tangent gradient norm: **`0.228200 -> 0.001636`** (`139×` reduction toward stationarity).

### Exact `2^20` DP 2-Sided Wilcoxon & Holm-10 Contrasts Across All 20 Disjoint Chunks

| Contrast (Arm A vs Arm B) | Mean $\Delta\text{NLL}$ Reduction | Overall $\Delta\text{PPL}$ | Chunk Wins / Losses | Exact 2-Sided $p$ | Holm-10 $p_{\text{adj}}$ |
|---|---:|---:|---:|---:|---:|
| `procrustes_O128_gauge` vs `static_cc_atlas` | `+0.253831` | **`-177.34`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `identity_op_val_alpha` | `+0.206516` | **`-140.79`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `identity_op_matched_alpha` | `+0.261461` | **`-183.40`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `permuted_op_null` | `+0.307573` | **`-221.01`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `abelian_torus_op` | `+0.135568` | **`-89.04`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `ridge_linear_raw` | `+0.141289` | **`-93.00`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `ridge_linear_unit_rot` | `+0.176349` | **`-118.27`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `ridge_count_scaled_opt` | `+0.117755` | **`-76.61`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_gauge` vs `ridge_zero_prior_opt` | `+0.147184` | **`-97.17`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |
| `procrustes_O128_plus_relax` vs `procrustes_O128_gauge` | `+0.028860` | **`-17.37`** | `20 / 0` | `1.907e-06` | **`1.907e-05`** |

*Mechanistic hypothesis on Ridge vs Orthogonal Procrustes:* Across all four Ridge formulations (fixed, unit-normalized, count-scaled identity-shrunk, and zero-prior), unconstrained MSE Ridge loses by `76.61` to `118.27` PPL (`20/0`). A plausible geometric explanation (consistent with the measured Frobenius-norm shrinkage of `ridge_zero_prior_opt` `3.91` and `ridge_count_scaled_opt` `10.53` vs exact isometric `11.3137`, though not directly decomposed here) is that inverting poorly conditioned Zipfian covariances $U^\top U$ damps high-entropy directions and distorts singular values, whereas orthogonal polar projection $P Q^\top \in O(128)$ preserves unit-sphere isometry ($\sigma_k \equiv 1$).

---

## 3. Pillar 3: Wider 33-Article Post-1202 Holdout Sentence Alignment (`alpha_sent = 0.45`, Zero LLM Tuning)

**Setup:** `800` `val` compass sentences across `60` distinct articles -> **`400` sentences stratified across exact `33` complete post-1202 Wikipedia articles at block `>= 1389`** (`0` `<|endoftext|>`, `0` overlap with `val`, `v1.0`/`v1.1` blocks `0..227`, or `v1.2.0` blocks `1001..1202`; re-evaluated post-audit after R1/R2 fixes). All gauge composers use the unsupervised `val`-LM-locked `alpha_sent = 0.45`. Frozen LLM pooling uses explicit `padding_side="right"` and per-token unit-sphere normalization (token-0 norm ratios confirmed: `GPT-2 L6 = 36.88x`, `GPT-2 L12 = 0.32x`, `Qwen2.5-1.5B L14 = 164.40x`).

### 400-Sentence Alignment & Raw / LOO Shift-Removed Forward-vs-Reversed Order Sensitivity

| Composer (`256D` on $S^{255}$) | GPT-2 L6 (T1 / T10 / MRR) | GPT-2 L12 (T1 / T10 / MRR) | Qwen2.5-1.5B L14 (T1 / T10 / MRR) | Order 2×2 Raw (G12 / Q14) | **Order 2×2 LOO Shift-Rem (G12 / Q14)** |
|---|---|---|---|---|---|
| **`cc_identity_recurrent`** ($R=I$) | **`99.25%`** / `100.00%` / **`0.9962`** | **`63.25%`** / **`93.75%`** / **`0.7414`** | **`97.00%`** / `100.00%` / **`0.9825`** | **`89.00%`** / `69.25%` | `79.50%` / `80.00%` |
| `cc_ordered_uv_unif` (`CONV-012`) | `98.75%` / `100.00%` / `0.9933` | `59.00%` / `92.00%` / `0.7059` | `96.50%` / `99.75%` / `0.9780` | `70.50%` / `67.75%` | `76.50%` / `79.50%` |
| `cc_mean` (BOW) | `98.50%` / `100.00%` / `0.9921` | `58.50%` / `92.00%` / `0.7071` | `96.25%` / `100.00%` / `0.9769` | `50.00%` / `50.00%` | `50.00%` / `50.00%` |
| `cc_ridge_linear_raw` | `98.50%` / `100.00%` / `0.9917` | `58.25%` / `91.50%` / `0.6992` | `95.25%` / `100.00%` / `0.9722` | `60.00%` / `61.25%` | `60.25%` / `59.25%` |
| `cc_ridge_linear_unit_rot` | `98.00%` / `100.00%` / `0.9892` | `55.25%` / `88.75%` / `0.6705` | `94.75%` / `99.75%` / `0.9683` | `61.25%` / `71.00%` | `62.50%` / `67.50%` |
| `cc_abelian_gauge` ($SO(2)^{64}$) | `96.50%` / `100.00%` / `0.9808` | `56.00%` / `89.25%` / `0.6770` | `92.25%` / `100.00%` / `0.9552` | `66.50%` / `66.25%` | `70.00%` / `72.00%` |
| **`cc_procrustes_gauge`** ($O(128)$) | `96.25%` / `100.00%` / `0.9781` | `55.25%` / `89.25%` / `0.6748` | `91.75%` / `100.00%` / `0.9508` | `73.25%` / **`81.75%`** | **`80.50%`** / **`82.00%`** |
| `cc_permuted_gauge_null` | `96.00%` / `100.00%` / `0.9772` | `53.00%` / `88.50%` / `0.6522` | `91.25%` / `99.75%` / `0.9478` | `40.25%` / `49.75%` | `54.75%` / `60.75%` |

### Key Article-Clustered Bootstrap Contrasts (`33` Article Clusters, `n_boot = 10,000`, Per-Table Holm-7 Adjusted)
*Scope note (`R2-P2-6`):* Each of the `13` metric × target tables (3 retrieval metrics × 3 targets + 4 order metrics) is Holm-7 corrected separately (`7` hero-vs-comparator pairs per table; with `n_boot = 10,000` sign-flip draws, the exact Monte Carlo resolution floor is `p_2s = 1 / 10001 ≈ 0.000100`, giving `p_holm7 <= 0.0007` when all 7 draws hit the floor).
- **Broad Retrieval (honest negative for `cc_procrustes_gauge`):**
  - `GPT-2 L12`: `cc_procrustes_gauge` loses to `cc_identity_recurrent` on Top-1 (`-8.00 pp`, `p_holm7 = 0.0014`), Top-10 (`-4.50 pp`, `p_holm7 = 0.0035`), and MRR (`-0.0665`, `p_holm7 <= 0.0007`); vs `cc_mean` is `-3.25 pp` Top-1 (`p_holm7 = 0.584`) / `-2.75 pp` Top-10 (`p_holm7 = 0.118`).
  - `Qwen2.5-1.5B L14` Top-1: `cc_procrustes_gauge` (`91.75%`) trails `cc_identity_recurrent` (`-5.25 pp`, `p_holm7 <= 0.0007`), `cc_ordered_uv_unif` (`-4.75 pp`, `p_holm7 = 0.0018`), `cc_mean` (`-4.50 pp`, `p_holm7 = 0.0030`), and both Ridge variants (`-3.50 / -3.00 pp`, `p_holm7 = 0.0246 / 0.0220`).
- **LOO Mean-Shift-Removed Forward-vs-Reversed Order Sensitivity (`cc_procrustes_gauge` preserves the recurrence order signal; other operator families degrade it):**
  - Removing the shared global shift drops `cc_identity_recurrent` on `G12` from `89.00% -> 79.50%` and raises `cc_permuted_gauge_null` from below-chance `40.25% -> 54.75%`, confirming that raw 2×2 scores contained global shift alignment.
  - On shift-removed 2×2, **`cc_procrustes_gauge` (`80.50%` G12 / `82.00%` Q14) statistically ties `cc_identity_recurrent` (`+1.00 pp` G12 `p_holm7 = 0.786`; `+2.00 pp` Q14 `p_holm7 = 0.909`) and `cc_ordered_uv_unif` (`+4.00 pp` `p_holm7 = 0.342` / `+2.50 pp` `p_holm7 = 0.909`)**, while **significantly outperforming every other operator family on both LLMs** (contrasts tested relative to `cc_procrustes_gauge`): vs `cc_abelian_gauge` (`+10.50 pp` G12 `p_holm7 = 0.0012`; `+10.00 pp` Q14 `p_holm7 = 0.0060`), vs `cc_permuted_gauge_null` (`+25.75 pp` / `+21.25 pp`, `p_holm7 <= 0.0007`), vs `cc_ridge_linear_raw` (`+20.25 pp` / `+22.75 pp`, `p_holm7 <= 0.0007`), vs `cc_ridge_linear_unit_rot` (`+18.00 pp` / `+14.50 pp`, `p_holm7 <= 0.0007`), and vs `cc_mean` (`+30.50 pp` / `+32.00 pp`, `p_holm7 <= 0.0007`).

---

## 4. Pillar 4: Hand-Constructed Compositional English Probes (`N = 160`)

Evaluated strictly behind the `val`-fitted rigid Procrustes compass (`0` probe training; punctuation-normalized lowercase alphanumeric overlap check across all `350` probe strings confirms **`0` hits in WikiText-103 `val` and `0` in `test`**). All `100` role-swap pairs (`4 × 25` strata) are kept in **canonical `(a, b)` orientation** so leave-one-out mean-shift removal is computed strictly within each 25-pair stratum (closing Fable `R2-P2-1`; note that raw 2×2 matching and centered separation are identically swap-invariant).

### Pillar 4 Results Table (All 8 Zero-NN Composers + Frozen LLM References)

| Model / Composer | Role-100 Sep | Role-100 G12 (Raw / SR) | Role-100 Q14 (Raw / SR) | SRC/ORC 25 SR (G12 / Q14) | Direct Neg 30 (Raw / SR G12; Raw / SR Q14) | Polarity 30 $\Delta\cos\to\text{ant}$ |
|---|---:|---:|---:|---:|---:|---:|
| *Frozen `GPT-2 L12`* *(ref)* | `0.0458` | — | — | *(sep `0.0252`)* | *(sep `0.1354`)* | `-0.0096` (`16.7% > 0`) |
| *Frozen `Qwen2.5-1.5B L14`* *(ref)* | `0.0843` | — | — | *(sep `0.0666`)* | *(sep `0.1239`)* | `-0.0174` (`6.7% > 0`) |
| `cc_ordered_uv_unif` | `0.0018` | `54.0%` / **`65.0%`** | `58.0%` / **`60.0%`** | **`88.0%`** / `80.0%` | `100.0%` / `73.3%`; `100.0%` / `56.7%` | `-0.0567` (`0.0%`) |
| `cc_ridge_linear_raw` | `0.0029` | **`64.0%`** / `59.0%` | **`59.0%`** / `59.0%` | `68.0%` / `76.0%` | `100.0%` / `80.0%`; `100.0%` / `80.0%` | `-0.0571` (`0.0%`) |
| `cc_ridge_linear_unit_rot` | `0.0042` | `63.0%` / `57.0%` | **`59.0%`** / `58.0%` | `60.0%` / `60.0%` | `100.0%` / `80.0%`; `100.0%` / `76.7%` | `-0.0670` (`0.0%`) |
| **`cc_procrustes_gauge`** | `0.0536` | `61.0%` / `57.0%` | `54.0%` / `59.0%` | `52.0%` / `68.0%` | `100.0%` / `63.3%`; `100.0%` / `70.0%` | `-0.0624` (`0.0%`) |
| `cc_permuted_gauge_null` | `0.0751` | `55.0%` / `55.0%` | `49.0%` / `52.0%` | `44.0%` / `56.0%` | `100.0%` / `70.0%`; `100.0%` / `63.3%` | `-0.0858` (`0.0%`) |
| `cc_identity_recurrent` | `0.0019` | `51.0%` / `49.0%` | `54.0%` / `53.0%` | `72.0%` / **`88.0%`** | `100.0%` / `66.7%`; `100.0%` / `73.3%` | `-0.0485` (`0.0%`) |
| `cc_abelian_gauge` | `0.0175` | `53.0%` / `49.0%` | `54.0%` / `48.0%` | `40.0%` / `64.0%` | `100.0%` / `80.0%`; `100.0%` / `66.7%` | `-0.0394` (`0.0%`) |
| `cc_mean` (BOW) | `0.0000` | `50.0%` / `50.0%` | `50.0%` / `50.0%` | `50.0%` / `50.0%` | `100.0%` / `73.3%`; `100.0%` / `70.0%` | `-0.0593` (`0.0%`) |

**Candid Pillar 4 Synthesis:**
- **No Holm-10 significant role-swap win for `cc_procrustes_gauge` (`n_boot = 10,000`):** On the 100 minimal role-swaps, `cc_procrustes_gauge` (`61.0%` raw / `57.0%` canonical-stratum SR on `G12`; `54.0%` raw / `59.0%` SR on `Q14`) shows only an unadjusted nominal lift on raw `G12` over `cc_mean` (`+11.0 pp`, `95% CI [+1.0, +21.0]`, `p_2s = 0.0366`, `p_holm10 = 0.366` n.s.), drops to `+7.0 pp` on canonical-stratum SR `G12` (`p_2s = 0.197`, `p_holm10 = 1.0`), reaches `+9.0 pp` on SR `Q14` (`p_2s = 0.0882`, `p_holm10 = 0.794`), and does not beat `cc_identity_recurrent`, `cc_abelian_gauge`, or `cc_ridge_linear_raw` (`p_holm10 = 1.0` across all pairwise contrasts). On the 25 exact-BOW SRC/ORC pairs under orientation-correct shift removal, operator-free `cc_ordered_uv_unif` (`88.0%` G12 / `80.0%` Q14) and `cc_identity_recurrent` (`72.0%` / `88.0%`) exceed `cc_procrustes_gauge` (`52.0%` / `68.0%`). Large raw separation alone is uninformative (`cc_permuted_gauge_null` produces `0.0751` noise separation at `55.0%` / `52.0%` chance matching).
- **Negation & polarity:** Direct negation `100.0%` raw 2×2 is a surface-presence ceiling (`cc_mean` also hits `100.0%` raw and `73.3%` / `70.0%` shift-removed). On `"not good"` vs `"bad"`, neither unsupervised Zero-NN transport nor frozen mean-pooled `GPT-2 L12` / `Qwen2.5-1.5B L14` inverts cosine polarity toward the antonym.

---

## 5. Provenance & Reproducibility

- **Core Library:** `platonic-manifolds/zero_nn/procrustes_gauge.py` (`41/41` `pytest` PASS, zero `<local-home>/` path leaks); `zero_nn/coherence_capital.py` and `zero_nn/sparse_coherence_capital.py` strictly untouched.
- **Receipts, Cache Builder & Logs:**
  - `build_organ4_50k_caches.py` (deterministic train-only builder for `cc_dirjw_p05_80st_s911.npz` and `wt103_trigram_stats_k2000_{uw,uu,ww}.npz`)
  - `val_calibration_organ4_procrustes_50k.json` (`v2.0.0`, reused unchanged)
  - `results_organ4_procrustes_50k.json` (`v2.1.0`, UTC `2026-11-30T05:44:09Z` -> `05:56:00Z`, recording all `11` script/receipt/cache SHA-256 digests)
  - `run_organ4_procrustes_50k_v21.log` (timestamped verbatim stdout log)
- **Verification Commands:**
  ```bash
  cd platonic-manifolds && PYTHONPATH=. pytest -v
  python3 experiments/zero_nn_e7_frontier/build_organ4_50k_caches.py
  python3 experiments/zero_nn_e7_frontier/calibrate_organ4_procrustes_50k_val.py
  python3 experiments/zero_nn_e7_frontier/bench_organ4_procrustes_50k.py
  ```
