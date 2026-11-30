---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-track-b-compositional-001
version: 1.1.1
last_updated: 2026-11-30
status: active
author: Antigravity (Track B Lead Researcher)
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-organ4-procrustes-50k-001
    relationship: extends
  - doc_id: preregistration-track-b-compositional-001
    relationship: implements
child_docs: []
related_docs:
  - doc_id: findings-coherence-capital-50k-wikitext-001
    relationship: informs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: non-abelian-holonomy, fiber-bundle, npd-folding, signed-reflection, compositional-algebra, zero-nn, track-b

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: v1.1.1 dual-model post-commit audit polish (Neon Xhigh + Claude Opus 5.5) closing P1-1 (explicit Tier-2 random-chance baselines & comparator chance framing + post-hoc apply_r_super=False ablation) and P2-1/2/3/4/6/7/13 disclosures without altering any v1.0.0 results JSON or SHA-256 provenance receipt.
---

# Track B Compositional Algebra Closure: Non-Abelian Order Holonomy, Real-English Fiber-Bundle & NPD Folding, and Analytical Signed Reflections on the 50K Coherence Capital Atlas

**Date:** 2026-11-30 (`v1.1.0`, post-Fable-R1 prose/scope remediation on the untouched `v1.0.0` first-look run strictly anchored to frozen [PREREGISTRATION_TRACK_B_COMPOSITIONAL.md](../audits/PREREGISTRATION_TRACK_B_COMPOSITIONAL.md))  
**Philosophy & Compute Discipline:** Zero neural networks, zero backpropagation, zero autograd, zero SGD, and zero LLM training/tuning in ALL Zero-NN methods. Every representation and operator is constructed analytically via closed-form linear algebra and Coherence Capital geometry. In Part B1 ONLY, two **adversarial commuting upper-bound oracles** (`comm_oracle_grad_O48_dof24` and `comm_oracle_grad_O56_dof32`) use CPU PyTorch Adam directly mirroring Claude Fable 5.2's Round-2 `R2-P1-1` gradient-basis attack, establishing an exact-chance algebraic/empirical ceiling for token-tied linear-recurrence commuting families on the order and interaction metrics. All PyTorch and HuggingFace computations ran strictly **CPU-only** (independently confirmed in Fable R1's full re-run with `0` bytes allocated on MPS).

**Primary Receipts (All 9 Recorded SHA-256 Digests Verified Against Disk; Zero Benchmark Re-Run Needed):**
- Frozen Pre-Registration: [PREREGISTRATION_TRACK_B_COMPOSITIONAL.md](../audits/PREREGISTRATION_TRACK_B_COMPOSITIONAL.md) (`sha256: 0e8c7feb588e...`)
- Probes & Disjoint Splits: `track_b_probes.py` (`sha256: 8b58f14e86a2...`; `431` words 100% single-token & active, `0/0` WikiText-103 `val`/`test` overlap across `560` primary probe strings and `0/0` across all `1,160` additional B2-(ii)/neutral strings independently verified in Fable R1)
- Benchmark Script: `bench_track_b_compositional_algebra.py` (`sha256: d78c084ab868...`)
- Results JSON (untouched `v1.0.0`): [results_track_b_compositional_algebra.json](results_track_b_compositional_algebra.json) (`UTC 2026-11-30T07:49:55Z` -> `08:04:58Z`, `903.86s`)
- Verbatim Timestamped Execution Log: `run_track_b_compositional_algebra.log`
- Adversarial Audits: [FABLE_AUDIT_TRACK_B_R1_2026-11-30.md](../audits/FABLE_AUDIT_TRACK_B_R1_2026-11-30.md) (`0 P0`, `3 P1`, `10 P2` — all P1s closed and all P2s remediated or disclosed) & [FABLE_AUDIT_TRACK_B_R2_2026-11-30.md](../audits/FABLE_AUDIT_TRACK_B_R2_2026-11-30.md) (**`PASS: 0 P0, 0 P1`**)

---

## Executive Summary & Headline Verdicts (Strictly Scoped to Measured Data)

Track B investigates all three open gaps from `CONV-013` ([FINDINGS_ORGAN4_PROCRUSTES_50K_2026-11-29.md](FINDINGS_ORGAN4_PROCRUSTES_50K_2026-11-29.md)) with transparent scope boundaries and candid null reporting:

1. **Part B1 — Isolating Pure Non-Commutativity Within Token-Tied Linear Recurrences (`n = 20` Fresh Seeds `52001..52020`): `6 / 6` HOLM-6 CONTRASTS PASS `20 / 0 / 0` (`p_holm6 = 1.144e-05`, Exact 20-Seed Floor).**
   - **Exact Model-Class Scope (`P1-1`):** Part B1 does **not** overturn Claude Fable 5.2's Round-2 `93.43%` existence witness on `CONV-013` Pillar 1's SRC/ORC task. Instead, it isolates two cleaner metrics (`B1-a` pure multiplicative holonomy and `B1-b` linear-recurrence Noun×Order binding interaction) where **position-independent, token-tied commuting orthogonal operators under an exactly linear recurrence with a shared linear readout** are mathematically pinned to exact chance (`50.00%` 2-step order / interaction; `1/6 = 16.67%` 3-step 6-permutation). Outside this model class, Fable R1 constructed two explicit commuting exceptions: (A) **position-indexed commuting operators** `R[k, pos]` in $SO(2)^{24} \subset O(48)$ (`max comm = 9.9e-14`) reach `99.9%` `B1-a` order (`92.2%` 360-way) on unseen nouns; (B) **per-step spherical normalization** with token-tied commuting operators (`max comm = 1.1e-13`) reaches `62.0%` on unseen nouns (`74.8%` on all nouns) on `B1-b` Noun×Order interaction. Because `transport_sentence_bidirectional_gauge` normalizes at every step, the `B1-b` exact-50% lock does **not** transfer to normalized recurrences in Parts B2, B3, or `CONV-013`.
   - Within the token-tied linear-recurrence class, closed-form analytical Procrustes — BOTH DOF-matched block $O(4)^4 \subset O(16)$ (`24` continuous DOF/op) AND basis-free $O(16)$ (`120` continuous DOF/op; Haar-basis equivariance `4.018e-15`) — achieves **`100.00%`** on `B1-a` 2-step order (`100.00%` on held-out pairs, `100.00%` 360-way, `100.00%` zero-shot 3-step 6-permutation) and **`99.87%` ($O(4)^4$) / `99.96%` ($O(16)$)** on `B1-b` Noun×Order interaction. Both omniscient CPU Adam commuting oracles — `comm_oracle_grad_O48_dof24` (`24` continuous DOF/op, `d = 48`) and `comm_oracle_grad_O56_dof32` (`24` continuous + `8` binary sign DOF/op, `d = 56`, `20/20` seeds $\det = -1$) — fit 1-step cosine strongly (`0.965 / 0.970` at 220 steps) and hit **`100.00%`** on `B1-b` raw order-only 2×2 (reproducing the additive-injection loophole), while remaining locked to **`50.00%`** (`max_diff <= 2.461e-14`), **`16.67%`**, and **`50.00%`** (`max_inter_diff <= 4.909e-14`) across all 20 seeds.

2. **Part B2-(i) — LLM-Aligned Fiber-Bundle (`Base ⊕ Isometric Fiber`) & NPD Folding (CPU-Only `GPT-2 L12` & `Qwen2.5-1.5B L14`, `d_proj = 256`): PRE-REGISTERED HERO NULL (`0 / 4` RETRIEVAL, `0 / 8` PROBES) + EXPLORATORY ROLE-100 HYPOTHESIS FROM MATCHED CONTROL (`cc_fiber_bundle_base_plus_identity`).**
   - **Candid Pre-Registered Nulls:** At `val`-selected $\lambda^* = 0.65$ (top edge of `[0.15..0.65]`, disclosed), `cc_fiber_bundle_base_plus_gauge` ($B \oplus F_{\text{proc}}$) did not improve broad retrieval over flat `cc_procrustes_gauge` (`G12 Top-1: 51.75% vs 55.25%`, `p_holm4 = 0.244`; `G12 MRR: 0.6399 vs 0.6748`, `p_holm4 = 0.0504`; `Q14 Top-1: 90.00% vs 91.75%`, `p_holm4 = 0.334`) and yielded `0/8` Holm-8 probe wins (`Role-100 SR = 57.0% / 58.0%`; descriptive `Nested-60 SR = 63.3% / 56.7%`, outside the 8-contrast Holm-8 family). `cc_npd_rel_bridge_folded` degraded LLM alignment (`Nested-60 SR = 46.7% / 43.3%`, `0/8` Holm-8; descriptive `Role-100 SR = 51.0% / 51.0%`), consistent with low unsupervised `U_out · W_in` exact span recovery (`8/80 = 10.0%` D1, `5/40 = 12.5%` D2; `0/80` for opener-free `npd_pure_bridge`).
   - **Exploratory Observation in Pre-Registered Matched Control (`cc_fiber_bundle_base_plus_identity`, $B \oplus F_{\text{id}}$, `P1-2`):** Separating `B` and `F_id` at identical `d_proj = 256` and $\lambda^* = 0.65$ produced a notable exploratory lift on `Role-100` canonical shift-removed 2×2 — **`79.0%` G12 / `83.0%` Q14** vs `49.0% / 53.0%` for flat `cc_identity_recurrent` (post-hoc uncorrected `+30.0 pp`, `95% CI [+19, +40]` G12 and `[+18, +42]` Q14, `p = 0.0001` per Fable R1) — and reached `67.25%` G12 Top-1 (`97.75%` Q14) and `87.50% / 93.75%` Post-1202 shift-removed order. However, it does **not** lead every metric (e.g., it trails `cc_ordered_uv_unif` on `Role-100 SRC25 SR G12` [`84.0%` vs `88.0%`], `Nested-60 raw Q14` [`83.3%` vs `85.0%`], and `Nested-60 depth2 G12` [`65.0%` vs `85.0%`], and trails `cc_identity_recurrent` on `Nested-60 raw G12` [`65.0%` vs `81.7%`] and `Nested-60 embedded_src_orc Q14` [`85.0%` vs `90.0%`]), and its Nested-60 SR (`86.7% / 91.7%`) and Q14 Top-1 (`+0.75 pp`, `p = 0.37`) differences over existing composers are not statistically significant (`p = 0.21` G12 / `p = 0.068` Q14 vs `cc_identity_recurrent`; `p = 1.0` G12 vs `cc_ordered_uv_unif`). The Role-100 lift is therefore reported strictly as an **exploratory hypothesis** for a fresh pre-registered study, and any explanation invoking multi-step trigram "rotational drift" is an **untested conjecture** (the permuted null tests lexical operator binding, not drift).

3. **Part B2-(ii) — Intrinsic Zero-LLM Role-Binding Readout on Real English 50K `CC_dirJW_p0.5` Embeddings (Strictly Unseen `40` Test Nouns & `16` Test Verbs): `5 / 6` TIER 2 HOLM-6 PASS ON IN-SENTENCE JOINT DECODING (`3 / 3` ON ZERO-SHOT DEPTH-2); `40`-WAY JOINT REMAINS NEAR FLOOR (`0.8%` D1 / `0.0%` D2).**
   - **Tier 1 (Descriptive, `test_d1`, `n = 240`, CV-Ridge bottom-edge `lambda = 0.1` in `14/14` fits):** `cc_npd_rel_bridge_folded` (`768D`) scores `88.3%` MatrixSubj (3-way), `59.2%` EmbeddedSubj (2-way), `53.3%` Joint, and `55.4%` MatSubj / `23.8%` EmbSubj 40-way Top-1 (`2.5%` chance), though `EmbSubj` 2-way stays near `50%` chance (`47.1%–59.2%`) across all 7 composers and input dimensions differ (`256 / 512 / 768`).
   - **Tier 2 (Pre-Registered Confirmatory on In-Sentence Joint, Real-English 50K-Atlas $O(64)$ Gauge):** Unsupervised spherical clustering (`k = 6`, zero POS labels) achieves `90.0%` cal purity and zero-shot routes `75.0%` of unseen test nouns and `93.8%` of unseen test verbs. Random chance for In-Sentence Joint is **`1/6 = 16.7%`** on `test_d1` (`3`-way `MatS` × `2`-way `EmbS`) and **`1/8 = 12.5%`** on `test_d2` (`4`-way `MatS` × `2`-way `EmbS`). On zero-shot `test_d2`, `real_en_npd_folded_O64` reaches **`30.0%` Joint In-Sentence** (`2.4×` chance; `40.8%` MatS, `70.8%` EmbS), beating `real_en_flat_procrustes_O64` (`10.0%`, `+20.0 pp`, `p_holm6 = 0.0006`), fixed-basis `real_en_abelian_commuting_O64` (`12.5%`, `+17.5 pp`, `p_holm6 = 0.0006`), and `real_en_bow_mean` (`10.8%`, `+19.2 pp`, `p_holm6 = 0.0006`) — noting candidly that **all four `test_d2` comparators score at or below `12.5%` chance**. On `test_d1`, `real_en_npd_folded_O64` (`34.2%`, `2.05×` chance) beats fixed-basis abelian (`17.1%`, `p_holm6 = 0.0006`) and BOW (`20.8%`, `p_holm6 = 0.0026`), while showing a non-significant trend over the sole clearly above-chance comparator `flat` (`27.5%`, `+6.7 pp`, `p_holm6 = 0.078`), trailing `flat` on `EmbSubj` (`64.6%` vs `66.2%`) and 40-way Joint (`0.8%` vs `3.3%`), and trailing `real_en_identity_recurrent` on `MatObj` (`82.5%` vs `97.9%` D1; `76.7%` vs `94.2%` D2). *(Scope caveats: `real_en_npd_folded_O64` uses 3 fitted banks vs 1 for `flat` and had no pre-registered span-deletion-only arm — though a post-hoc dual-audit ablation with `apply_r_super=False` drops `real_en_npd_folded_O64` from `30.00%` to `19.17%` on `test_d2` [`-10.83 pp`] and `34.17%` to `27.92%` on `test_d1` [`-6.25 pp`], indicating `R_t2_locked` contributes beyond span deletion; the abelian arm uses a fixed Schur heuristic basis and is not a commutativity bound.)*

4. **Part B3 — Analytical Signed Reflection $R_{\text{not}} \in O(128)$ ($\det = -1, R_{\text{not}}^2 = I$) on `40` Strictly Unseen Antonyms (`P1-3`): `1 / 8` HOLM-8 PASS ATTRIBUTABLE TO THE REFLECTION, `3 / 8` TOKEN-DELETION SCOPE PASSES ALSO ACHIEVED BY `R = I` (DELETE `"not"` ONLY), AND `4 / 8` HONEST NULLS.**
   - **Exact Algebraic Involution Verified:** `val_20` selected `involutory_procrustes` at bottom-edge `k* = 1` (`val` `-0.002129` vs `svd_diff` `-0.068364`): exact `det(R_not_U) = det(R_not_W) = -1.0`, `max_orth_err <= 8.676e-15`, `||R_not^2 - I||_F <= 8.676e-15`, **sentence-level double-negation exactness = `4.326e-16`**, and true float64 word-level involution error **`1.736e-15`** across 40 test words (`1.920e-15` across all 80; note JSON's `double_negation_max_l2_err_40 = 1.002e-07` failed the `<= 1e-14` check as coded solely because it compared float64 `[U/√2, W/√2]` against float32-stored `Z_concat`).
   - **Only `1 / 8` Pass Is Attributable to $R_{\text{not}}$:** Contrast 8 (**Word Neutral-vs-Polar Selectivity vs Random Reflection**) passes cleanly (`+0.024277`, `95% CI [+0.01577, +0.03339]`, `p_holm8 = 0.0015`, neutral `0.9893` vs polar `0.9661`), and survives Fable R1's non-polar adjective confound check (`49` non-polar adjectives retain `0.9838` vs polar `0.9661`, `p = 0.0015`).
   - **`3 / 8` Passes Are a Token-Deletion Effect Equally Achieved by `R = I` (`P1-3`):** Contrasts 1 (`vs cc_procrustes_gauge`), 4 (`vs GPT-2 L12`), and 5 (`vs Qwen2.5-1.5B L14`) pass at `p_holm8 = 0.0008` (`+0.062430`, `+0.010754`, `+0.024345`), **solely because prefix-scope transport removes the lexical `" not"` token from additive pooling**: deleting `" not"` with `R = I` (doing nothing to the adjective!) produces `bidir = 0.000000` and achieves **slightly larger** deltas on all three contrasts (`+0.063155`, `+0.011479`, `+0.025070`, all `p = 0.0001`), while `R_not_hero` sits nominally below identity (`-0.000725`, `p = 0.19`).
   - **`4 / 8` Honest Nulls & Exact Geometric Diagnosis:** `R_not_hero` ties matched-rank random $\det = -1$ reflection (`-0.000725` vs `-0.000685`, `p_holm8 = 1.0` on bidir, fwd, and specificity) and `abelian_antonym_shift` (`p_holm8 = 0.333`, with bidir-tuned shift at `-0.000662`). Separate `cal_60`/`val_20` diagnostics on frozen `U_out` explain why: cross-domain antonym differences are high-rank (`top-1 SV = 7.36%`, `top-5 = 30.05%`) with high raw antonym cosine (`cal = 0.5140`, `val = 0.4710`) and nonzero pair midpoints ($4\mathbb{E}[(m_i \cdot q_1)^2] = 0.04653 > \mathbb{E}[(d_i \cdot q_1)^2] = 0.03005$ on `val_20`). Thus, while a rank-1 origin reflection can invert in-sample (`+0.024565` on `cal_60`), a single 60-pair origin-anchored reflection axis fails to transfer to unseen cross-domain pairs (`-0.002129` `val_20`, `-0.008000` `test_40`).

---

## 1. Part B1: Algebraic Non-Commutativity Within Token-Tied Linear Recurrences (`n = 20` Fresh Seeds `52001..52020`)

### Mathematical Proof, Scope Boundaries, & Experimental Design
Consider the model class of **position-independent, token-tied commuting orthogonal operators** ($R_w \in G \subset O(d_{\text{comm}})$ with $R_a R_b = R_b R_a$ for all $a, b$) acting under an **exact linear recurrence** with arbitrary linear lifting/readout matrices $P_{\text{in}} \in \mathbb{R}^{d \times d_{\text{comm}}}, P_{\text{out}} \in \mathbb{R}^{d_{\text{comm}} \times d}$ (shared across positions, arbitrary dimension $d_{\text{comm}}$, arbitrary basis $Q \in O(d_{\text{comm}})$, arbitrary determinants $\pm 1$):
1. **Pure Multiplicative Holonomy (`B1-a`):** $h(x; A, B) = (x P_{\text{in}}) R_A R_B P_{\text{out}}$ satisfies $h(x; A, B) - h(x; B, A) = (x P_{\text{in}})(R_A R_B - R_B R_A) P_{\text{out}} \equiv \mathbf{0}$, locking 2-step order 2×2 to **exact `50.00%`** and 3-step 6-permutation identification to **exact `1/6 = 16.67%`**.
2. **Additive-Recurrent Modifier Composition (`B1-b`):** Under the exact unnormalized linear recurrence $h_t = (h_{t-1} + Z[w_t]) R_{w_t}$ with nonzero $Z[A], Z[B]$,
   $$h(x, A, B) - h(x, B, A) = Z[x] R_x (R_A R_B - R_B R_A) + \bigl(Z[A] R_A(R_B - I) - Z[B] R_B(R_A - I)\bigr).$$
   While a commuting family exploits the $x$-independent second term on raw order-only decoding (mirroring Fable R2's additive-injection loophole), subtracting across any two unseen nouns $(x_1, x_2)$ cancels the constant order tag identically:
   $$\bigl(h(x_1, AB) - h(x_1, BA)\bigr) - \bigl(h(x_2, AB) - h(x_2, BA)\bigr) = (Z[x_1] - Z[x_2]) R_x (R_A R_B - R_B R_A) \equiv \mathbf{0},$$
   locking **Noun×Order Binding Interaction 2×2** to **exact `50.00%`**.

**Explicit Exceptions Outside This Model Class (Independently Demonstrated by Fable R1):**
- **Exception A (Position-Indexed Commuting Operators):** Allowing distinct commuting operators per sequence position $R[k, \text{pos}]$ in $SO(2)^{24} \subset O(48)$ (`max commutator = 9.9e-14`) breaks the `B1-a` lock, achieving `99.9%` order 2×2 (`92.2%` 360-way) on unseen nouns `20..31` (`100.0%` / `97.9%` on all 32 nouns).
- **Exception B (Per-Step Spherical Normalization):** Adding per-step vector normalization to the exact same token-tied commuting family (`max commutator = 1.1e-13`) breaks linear cancellation in `B1-b`, achieving `62.0%` Noun×Order interaction on unseen nouns (`74.8%` on all nouns). Because `transport_sentence_bidirectional_gauge` normalizes at every step, the `B1-b` exact-50% theorem applies strictly to unnormalized linear recurrences and does **not** carry over to B2, B3, or `CONV-013`.

Ground-truth operators $G_0^*, \dots, G_5^*$ lie in block-diagonal $SO(4)^4 \subset O(16)$ (`24` continuous DOF/op). Zero-NN arms calibrate strictly on `20` calibration nouns (`0..19`) and `24/30` ordered pairs (`6` ordered pairs and all `120` triples strictly held out) with `sigma = 0.05` noise. Adversarial commuting gradient oracles optimize directly over all `32` nouns and all `30` pairs on CPU via Adam (`220` steps) with exact `Q = exp(S - S^T) in SO(d_comm)` and exact $\pm 1$ sign flips at evaluation; note that at `220` steps the oracle is not fully converged on 1-step MSE (at `1,000` steps 1-step MSE drops a further `15–24%` and cosine rises to `0.970–0.978`, per Fable R1), so its ceiling status pertains strictly to the exact chance-locked order and interaction metrics. Basis invariance of `nonab_procrustes_O16` under a random Haar $SO(16)$ secret rotation was verified on seed `52001` (`max_err = 4.018e-15`).

### Part B1 Results Across All `20` Fresh Seeds (`52001..52020`, Unseen Test Nouns `20..31`)

| Arm | Dim / DOF per Op | Solver | 1-Step Cos | B1-a 2-Step 2×2 (All / Unseen Pairs) | B1-a 360-Way Top-1 | B1-a 3-Step 6-Perm | B1-b Raw Order 2×2 | **B1-b Noun×Order Inter 2×2** | Max `‖[R_a,R_b]‖_F` (Bank A / B) | Max `B1a` / `B1b-Int` Diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nonab_block_O4x4_dof24`** *(block-known)* | `16` / **`24` cont (+ `4` bin)** | Closed-form Zero-NN | `1.000` | **`100.00%` / `100.00%`** | **`100.00%`** | **`100.00%`** | `99.97%` | **`99.87%`** | `6.564` / `6.612` | `1.880` / `3.309` |
| **`nonab_procrustes_O16`** *(basis-free)* | `16` / `120` cont (+ `1` bin) | Closed-form Zero-NN | `0.999` | **`100.00%` / `100.00%`** | **`100.00%`** | **`100.00%`** | `100.00%` | **`99.96%`** | `6.564` / `6.616` | `1.879` / `3.501` |
| `comm_heuristic_O16` | `16` / `6` cont + `4` bin | Fixed Schur basis | `0.438` | `50.00%` / `50.00%` | `4.38%` | `16.67%` | `95.61%` | `50.00%` | `1.172e-14` / `1.049e-14` | `3.971e-15` / `7.097e-15` |
| `comm_oracle_grad_O48_dof24` | **`48`** / **`24` cont** | Omniscient CPU Adam | `0.965` | **`50.00%` / `50.00%`** | `32.17%` | **`16.67%`** | **`100.00%`** | **`50.00%`** | `1.033e-13` / `1.034e-13` | `2.461e-14` / `4.909e-14` |
| `comm_oracle_grad_O56_dof32` | **`56`** / **`24` cont + `8` bin** | Omniscient CPU Adam | `0.970` | **`50.00%` / `50.00%`** | `33.62%` | **`16.67%`** | **`100.00%`** | **`50.00%`** | `1.182e-13` / `1.198e-13` | `2.174e-14` / `4.827e-14` |

### Six Pre-Registered Paired Contrasts (Exact `2^20` DP Two-Sided Wilcoxon, Holm-6 Adjusted)

| Contrast | Mean A | Mean B | $\Delta$ | Wins / Ties / Losses | Exact 2-Sided $p$ | Holm-6 $p_{\text{adj}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `B1-a` 2-Step: `O(4)^4 (24c)` vs `CommOracle O(56) (24c+8b)` | `100.00%` | `50.00%` | **`+50.00 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |
| `B1-a` 2-Step: `O(16)` vs `CommOracle O(56) (24c+8b)` | `100.00%` | `50.00%` | **`+50.00 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |
| `B1-a` 6-Perm: `O(4)^4 (24c)` vs `CommOracle O(56) (24c+8b)` | `100.00%` | `16.67%` | **`+83.33 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |
| `B1-a` 6-Perm: `O(16)` vs `CommOracle O(56) (24c+8b)` | `100.00%` | `16.67%` | **`+83.33 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |
| `B1-b` Inter: `O(4)^4 (24c)` vs `CommOracle O(56) (24c+8b)` | `99.87%` | `50.00%` | **`+49.87 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |
| `B1-b` Inter: `O(16)` vs `CommOracle O(56) (24c+8b)` | `99.96%` | `50.00%` | **`+49.96 pp`** | `20 / 0 / 0` | `1.907e-06` | **`1.144e-05`** | **PASS** |

*Orthogonality, determinant & p-value floor notes (`P2-8`):* Across all 20 seeds and BOTH Bank A and Bank B, `max_orth_err <= 8.93e-15` for non-abelian Zero-NN arms (`5.01e-15` / `4.862e-15` for `O(4)^4`; `8.93e-15` / `8.045e-15` for `O(16)`), `<= 1.387e-14` for `comm_heuristic_O16`, and `<= 1.527e-13` for the CPU Adam commuting oracles (`comm_oracle_grad_O56_dof32` uses $\det = -1$ reflections in `20/20` seeds). Note that `p_wilcoxon = 2/2^20 = 1.907e-06` (`p_holm6 = 1.144e-05`) is the exact resolution floor for 20 paired seeds all strictly exceeding a constant baseline.

---

## 2. Part B2: Real-English Fiber-Bundle (`Base ⊕ Isometric Fiber`) & Unsupervised NPD Clause Folding

### 2.1 Sub-Part B2-(i): LLM-Aligned Broad Retrieval & Expanded Role-Swap / Nested-Clause Probes (CPU-Only)

**Val-Only Unsupervised Calibration & Grid-Edge Disclosure:**
- Article-disjoint split of the `800` WikiText-103 `val` sentences (`601 val_fit` / `199 val_select` across `45` / `15` articles; zero LLMs and zero probe strings touched) swept $\lambda \in \{0.15, 0.25, 0.35, 0.50, 0.65\}$ maximizing `c_base_gram_corr × d_ord_fwd_rev_sep`: `0.15 -> 0.091336`, `0.25 -> 0.151214`, `0.35 -> 0.197816`, `0.50 -> 0.244919`, **`0.65 -> 0.270514`** (**top grid edge disclosed**; `c_base = 0.5191`, `d_ord = 0.5211`).
- Pure-bridge threshold calibrated strictly on `672` non-relativizer `val` sentences (90th percentile of max $\Delta E_{\text{NPD}}$): `tau_pure = 0.556014`; relativizer-anchored threshold locked pre-run at `tau_rel = -0.10`.
- Frozen CPU-only LLM extraction (`padding_side="right"`, per-token spherical norm) confirmed identical token-0 norm diagnostics to `CONV-013` (`GPT-2 L12 = 0.32×`, `Qwen2.5-1.5B L14 = 164.40×`). All 9 composers use the exact same rigid Procrustes compass dimension **`d_proj = 256`**. Note that one SRC/ORC minimal pair (`"The guard that saw the thief warned the captain."` vs `"...that the thief saw..."`) appears in both `Role-100` (inherited from `CONV-013`) and `Nested-60` (`P2-10`).

#### Part B2-(i) Full Results Table (`WT103 Post-1202` 33 Articles, `Role-100` 4×25 Strata, `Nested-60` 3×20 Exact-BOW Strata)

| Composer | Ambient Dim (`d_proj`) | G12 Post-1202 (T1 / T10 / MRR) | Q14 Post-1202 (T1 / T10 / MRR) | Post-1202 Ord SR (G12 / Q14) | Role-100 Raw / **SR** (G12; Q14) | Role-100 SRC25 SR (G12 / Q14) | Nested-60 Raw / **SR** (G12; Q14) |
|---|---:|---|---|---|---|---|---|
| `cc_mean` (BOW) | `256` (`256`) | `58.50%` / `92.00%` / `0.7071` | `96.25%` / `100.00%` / `0.9769` | `50.00%` / `50.00%` | `50.0` / `50.0%`; `50.0` / `50.0%` | `50.0%` / `50.0%` | `50.0` / `50.0%`; `50.0` / `50.0%` |
| `cc_ordered_uv_unif` | `256` (`256`) | `59.00%` / `92.00%` / `0.7059` | `96.50%` / `99.75%` / `0.9780` | `76.50%` / `79.50%` | `54.0` / `65.0%`; `58.0` / `60.0%` | **`88.0%`** / `80.0%` | `65.0` / `85.0%`; **`85.0`** / `81.7%` |
| `cc_identity_recurrent` | `256` (`256`) | `63.25%` / `93.75%` / `0.7414` | `97.00%` / `100.00%` / `0.9825` | `79.50%` / `80.00%` | `51.0` / `49.0%`; `54.0` / `53.0%` | `72.0%` / **`88.0%`** | **`81.7`** / `76.7%`; `78.3` / `80.0%` |
| `cc_procrustes_gauge` | `256` (`256`) | `55.25%` / `89.25%` / `0.6748` | `91.75%` / `100.00%` / `0.9508` | `80.50%` / `82.00%` | `61.0` / `57.0%`; `54.0` / `59.0%` | `52.0%` / `68.0%` | `68.3` / `63.3%`; `66.7` / `58.3%` |
| `cc_fiber_bundle_base_plus_gauge` *(hero)* | `512` (`256`) | `51.75%` / `86.50%` / `0.6399` | `90.00%` / `98.75%` / `0.9352` | `80.25%` / `83.00%` | `57.0` / `57.0%`; `52.0` / `58.0%` | `68.0%` / `60.0%` | `55.0` / `63.3%`; `41.7` / `56.7%` |
| `cc_fiber_bundle_base_plus_identity` *(ctrl — expl.)* | `512` (`256`) | **`67.25%`** / **`94.00%`** / **`0.7662`** | **`97.75%`** / **`100.00%`** / **`0.9855`** | **`87.50%`** / **`93.75%`** | **`64.0`** / **`79.0%`**; **`75.0`** / **`83.0%`** | `84.0%` / **`88.0%`** | `65.0` / **`86.7%`**; `83.3` / **`91.7%`** |
| `cc_fiber_bundle_base_plus_perm_null` | `512` (`256`) | `46.25%` / `85.75%` / `0.5918` | `82.75%` / `99.25%` / `0.8940` | `66.00%` / `68.25%` | `51.0` / `53.0%`; `56.0` / `56.0%` | `48.0%` / `56.0%` | `45.0` / `46.7%`; `48.3` / `38.3%` |
| `cc_npd_rel_bridge_folded` *(hero)* | `768` (`256`) | `49.50%` / `84.75%` / `0.6176` | `87.00%` / `99.00%` / `0.9174` | `76.75%` / `81.75%` | `51.0` / `51.0%`; `53.0` / `51.0%` | `28.0%` / `56.0%` | `53.3` / `46.7%`; `41.7` / `43.3%` |
| `cc_npd_pure_bridge_folded` | `768` (`256`) | `49.50%` / `83.50%` / `0.6148` | `85.50%` / `98.75%` / `0.9092` | `76.75%` / `81.75%` | `52.0` / `60.0%`; `44.0` / `45.0%` | `68.0%` / `44.0%` | `55.0` / `73.3%`; `46.7` / `53.3%` |

**Nested-60 Per-Stratum Breakdown (Canonical Shift-Removed 2×2, G12 / Q14):**
- `cc_fiber_bundle_base_plus_identity` *(matched control — exploratory)*: `embedded_src_orc_20 = 95.0% / 85.0%`, `matrix_subj_obj_swap_20 = 100.0% / 95.0%`, `depth2_nested_rc_20 = 65.0% / 95.0%`.
- `cc_ordered_uv_unif`: `75.0% / 75.0%`, `95.0% / 85.0%`, `85.0% / 85.0%`.
- `cc_identity_recurrent`: `85.0% / 90.0%`, `70.0% / 60.0%`, `75.0% / 90.0%`.
- `cc_procrustes_gauge`: `40.0% / 60.0%`, `95.0% / 70.0%`, `55.0% / 45.0%`.
- `cc_fiber_bundle_base_plus_gauge`: `65.0% / 50.0%`, `70.0% / 65.0%`, `55.0% / 55.0%`.
- `cc_npd_rel_bridge_folded`: `60.0% / 45.0%`, `40.0% / 50.0%`, `40.0% / 35.0%`.

**Pre-Registered Statistical Contrasts (`n_boot = 10,000`):**
- **Family B2i-Retrieval (Holm-4, 33-article clustered bootstrap, `fb_gauge` vs `cc_procrustes_gauge`):** `0 / 4` PASS — `G12 Top-1: -3.50 pp` (`p_holm4 = 0.244`), `G12 MRR: -0.0349` (`CI [-0.0613, -0.0101]`, `p_2s = 0.0126`, `p_holm4 = 0.0504`), `Q14 Top-1: -1.75 pp` (`p_holm4 = 0.334`), `Q14 MRR: -0.0156` (`p_holm4 = 0.244`).
- **Family B2i-Probes (Holm-8, paired bootstrap on canonical per-stratum SR 2×2):** `0 / 8` PASS — `fb_gauge` vs `procrustes` (`0.0 / -1.0 pp`, `p_holm8 = 1.0`), `fb_gauge` vs `mean` (`+7.0 / +8.0 pp`, `p_2s = 0.193 / 0.135`, `p_holm8 = 1.0`), `npd_rel` vs `procrustes` (`-16.7 / -15.0 pp`, `p_holm8 = 1.0`), `npd_rel` vs `mean` (`-3.3 / -6.7 pp`, `p_holm8 = 1.0`).
- **Span-Boundary Audit on `Nested-60` (`120` sentences):** Unsupervised `npd_rel_bridge` recovered exact clause spans on **`8 / 80` (`10.0%`)** Depth-1 sentences and **`5 / 40` (`12.5%`)** Depth-2 inner clauses; opener-free `npd_pure_bridge` recovered **`0 / 80` (`0.0%`)** and **`0 / 40` (`0.0%`)**.
- **Exploratory Post-Hoc Note on `cc_fiber_bundle_base_plus_identity` (`P1-2`, independently computed in Fable R1; uncorrected):** Role-100 SR vs `cc_identity_recurrent` is `+30.0 pp` (`95% CI [+19, +40]`, `p = 0.0001` G12; `[+18, +42]`, `p = 0.0001` Q14). By contrast, Nested-60 SR vs `cc_identity_recurrent` (`+10.0 pp`, `CI [-3.3, +23.3]`, `p = 0.21` G12; `+11.7 pp`, `CI [+1.7, +21.7]`, `p = 0.068` Q14), Nested-60 SR vs `cc_ordered_uv_unif` (`+1.7 pp`, `p = 1.0` G12), and Q14 Top-1 vs `cc_identity_recurrent` (`+0.75 pp`, `p = 0.37`) do not separate statistically from simpler existing composers.

### 2.2 Sub-Part B2-(ii): Intrinsic Zero-LLM Role-Binding Readout (`50K CC_dirJW_p0.5`, Strictly Unseen `40` Test Nouns & `16` Test Verbs)

#### Tier 1 (Descriptive): Frozen Unsupervised WikiText-103 Trigram Composers + Closed-Form 5-Fold CV Ridge Readout (`test_d1`, `n = 240`)

| Unsupervised Composer | Dim | MatSubj In-Sent (3-way, ch=`33.3%`) | EmbSubj In-Sent (2-way, ch=`50.0%`) | **Joint In-Sent (ch=`16.7%`)** | MatSubj 40-Way Top-1 (ch=`2.5%`) | EmbSubj 40-Way Top-1 (ch=`2.5%`) |
|---|---:|---:|---:|---:|---:|---:|
| **`cc_npd_rel_bridge_folded`** | `768` | **`88.3%`** | **`59.2%`** | **`53.3%`** | `55.4%` | `23.8%` |
| `cc_fiber_bundle_base_plus_identity` | `512` | `81.2%` | `52.5%` | `42.9%` | **`56.2%`** | **`26.7%`** |
| `cc_fiber_bundle_base_plus_gauge` | `512` | `62.5%` | `55.8%` | `35.4%` | `27.5%` | `13.3%` |
| `cc_procrustes_gauge` | `256` | `55.0%` | `56.7%` | `32.1%` | `25.8%` | `11.2%` |
| `cc_identity_recurrent` | `256` | `47.5%` | `47.5%` | `24.2%` | `19.6%` | `13.8%` |
| `cc_abelian_gauge` | `256` | `41.7%` | `47.1%` | `22.1%` | `14.6%` | `12.9%` |
| `cc_mean` (BOW) | `256` | `30.4%` | `47.5%` | `14.2%` | `14.2%` | `16.7%` |

*(Tier 1 Disclosures [`P2-9`]: Tier 1 is descriptive, input dimensions differ (`256 / 512 / 768`), 5-fold CV selected the **bottom grid edge `lambda = 0.1`** in all `14 / 14` fits (`7 composers × 2 roles`), and `EmbSubj` 2-way accuracy (`47.1%–59.2%`) remains close to the `50.0%` chance baseline across every composer.)*

#### Tier 2 (Pre-Registered Confirmatory on In-Sentence Joint): Real-English 50K-Atlas Clause-Calibrated Orthogonal Gauge + Unsupervised NPD Folding (`O(64)`)
Token vectors are the top-`12` unsupervised SVD projection of the frozen 50,257-token `CC_dirJW_p0.5` atlas embedded into `D = 64` (`4 × 12D` role slots + `16D` orthogonal sink). Unsupervised spherical Lloyd clustering (`k = 6`, zero POS labels) on calibration words achieves `90.0%` purity and routes **`75.0%` of unseen test nouns** and **`93.8%` of unseen test verbs** to their syntactic clusters zero-shot. Exact orthogonality holds across all banks (`max_orth_err <= 3.833e-14`, `max_r_super_orth_err = 1.774e-14`, Abelian `max_commutator = 3.001e-14`); unsupervised `npd_rel_bridge` exact span recovery is `13.5%` on `cal_d1` and `20.0%` on `test_d1`.

| Arm (`O(64)` on Real 50K `CC_dirJW_p0.5`) | `test_d1` MatS (`ch=33.3%`) / MatO / EmbS (`50.0%`) / EmbO | `test_d1` **Joint (`ch=16.7%`)** | `test_d1` 40-Way (MatS / EmbS / Joint; `ch=2.5%/2.5%/0.06%`) | `test_d2` MatS (`ch=25.0%`) / MatO / EmbS (`50.0%`) / EmbO | `test_d2` **Joint (`ch=12.5%`)** | `test_d2` 40-Way (MatS / EmbS / Joint; `ch=2.5%/2.5%/0.06%`) |
|---|---|---:|---|---|---:|---|
| **`real_en_npd_folded_O64`** *(3 banks)* | **`55.0%`** / `82.5%` / `64.6%` / `63.3%` | **`34.2%`** | **`12.9%`** / `8.3%` / `0.8%` | **`40.8%`** / `76.7%` / **`70.8%`** / **`54.2%`** | **`30.0%`** | **`6.7%`** / **`13.3%`** / `0.0%` |
| `real_en_flat_procrustes_O64` *(1 bank)* | `38.3%` / `60.0%` / **`66.2%`** / **`64.6%`** | `27.5%` | `6.7%` / **`12.1%`** / **`3.3%`** | `20.0%` / `52.5%` / `57.5%` / `52.5%` | `10.0%` | `1.7%` / `9.2%` / `0.0%` |
| `real_en_abelian_commuting_O64` *(fixed-basis Schur)* | `37.5%` / `39.6%` / `50.0%` / `47.1%` | `17.1%` | `1.2%` / `3.8%` / `0.0%` | `24.2%` / `30.8%` / `60.0%` / `50.0%` | `12.5%` | `1.7%` / `3.3%` / `0.0%` |
| `real_en_identity_recurrent` | `29.6%` / **`97.9%`** / `49.2%` / `51.7%` | `14.6%` | `2.9%` / `2.9%` / `1.2%` | `17.5%` / **`94.2%`** / `52.5%` / `50.0%` | `10.0%` | `1.7%` / `4.2%` / `0.0%` |
| `real_en_bow_mean` | `37.5%` / `30.8%` / `50.0%` / `50.8%` | `20.8%` | `7.5%` / `6.2%` / `2.1%` | `18.3%` / `25.8%` / `53.3%` / `49.2%` | `10.8%` | `1.7%` / `6.7%` / `0.0%` |

*(Tier 2 Chance, Control & Scope Disclosures [`P1-1`, `P2-7`]: On `test_d2`, **all four comparators score at or below random `12.5%` Joint chance** (`10.0% / 12.5% / 10.0% / 10.8%`, with `MatS` below `25.0%` chance across all four), while `real_en_npd_folded_O64` clears chance by `2.4×` (`30.0%`); on `test_d1` (`16.7%` Joint chance), the sole comparator clearly above chance (`flat = 27.5%`) is the single Holm-6 contrast that does not reach significance (`p_holm6 = 0.078`). Furthermore, `real_en_npd_folded_O64` uses 3 separately fitted operator banks [`R_out`, `R_in`, `R_locked`] vs 1 for `flat` and had no pre-registered span-deletion-only arm — though a post-hoc dual-audit ablation disabling `R_t2_locked` (`apply_r_super=False`, keeping identical `R_out` and `R_in`) drops `real_en_npd_folded_O64` to `19.17%` on `test_d2` (`-10.83 pp`) and `27.92%` on `test_d1` (`-6.25 pp`). Finally, `real_en_abelian_commuting_O64` uses a fixed Schur heuristic basis and is not a commutativity upper bound; `MatrixSubj` is always the first noun; `real_en_identity_recurrent` leads `MatObj` (`97.9%` D1 / `94.2%` D2) because `MatObj` is always the final noun; `flat` edges `NPD` on `test_d1` `EmbSubj` (`66.2%` vs `64.6%`) and 40-way Joint (`3.3%` vs `0.8%`); and all arms score `0.0%` on `test_d2` 40-way Joint.)*

**Pre-Registered Tier 2 Contrasts (`Family B2ii-Tier2`, Holm-6, `n_boot = 10,000` on Joint In-Sentence Accuracy): `5 / 6` PASS.**

| Contrast | $\Delta$ Joint Acc | 95% Bootstrap CI | Raw $p_{2s}$ | Holm-6 $p_{\text{adj}}$ | Verdict |
|---|---:|---|---:|---:|---|
| `test_d1`: NPD vs Flat Procrustes | `+6.67 pp` | `[-0.42, +13.33]` | `0.077792` | `0.077792` | **n.s. (trend)** |
| `test_d1`: NPD vs Abelian *(fixed-basis Schur)* | **`+17.08 pp`** | `[+9.58, +24.58]` | `<= 0.000100` | **`0.000600`** | **PASS** *(heuristic basis)* |
| `test_d1`: NPD vs BOW Mean | **`+13.33 pp`** | `[+5.83, +20.83]` | `0.001300` | **`0.002600`** | **PASS** |
| `test_d2` (Zero-Shot): NPD vs Flat Procrustes | **`+20.00 pp`** | `[+10.83, +29.17]` | `<= 0.000100` | **`0.000600`** | **PASS** |
| `test_d2` (Zero-Shot): NPD vs Abelian *(fixed-basis Schur)* | **`+17.50 pp`** | `[+9.17, +25.83]` | `<= 0.000100` | **`0.000600`** | **PASS** *(heuristic basis)* |
| `test_d2` (Zero-Shot): NPD vs BOW Mean | **`+19.17 pp`** | `[+10.83, +28.33]` | `<= 0.000100` | **`0.000600`** | **PASS** |

*(With `n_boot = 10,000`, Monte Carlo resolution floor is `1 / 10001 ≈ 0.000100`, giving `p_holm6 <= 0.0006` at floor.)*

---

## 3. Part B3: Analytical Signed Reflection Operator $R_{\text{not}} \in O(128)$ ($\det = -1, R_{\text{not}}^2 = I$)

### Strictly Disjoint Splits, `val_20` Selection, & Algebraic Invariants
- **Splits (`0` lexical overlap across all 5 sets; `0` English `un-/in-/im-/il-` negation-prefix pairs, noting 5 Latinate prefix/stem alternations `explicit/implicit`, `external/internal`, `superior/inferior`, `maximum/minimum`, `positive/negative`, calibration word `"near"` appearing as a preposition in two test frames [`P2-10`], test antonym `"final"` in the `"true"/"false"` frame, and 5 `NEUTRAL_40` nouns `bridge/river/valley/harbor/ticket` in sentence frames — all non-leaking since `R_not` applies solely to the token immediately after `" not"`):** `60` calibration pairs (`120` words) / `20` validation pairs (`40` words) / `40` strictly unseen test pairs (`80` words -> `80` bidirectional queries) + `40` disjoint synonyms + `40` disjoint neutral concrete nouns.
- **`val_20` Sweep & Grid-Edge Disclosures:** Both constructors hit the **bottom grid edge `k* = 1`** (monotonically degrading with rank $k$):
  - `involutory_procrustes` (selected hero): `k=1: -0.002129`, `k=3: -0.012223`, `k=5: -0.028571`, ..., `k=21: -0.102275`.
  - `svd_diff` (alt): `k=1: -0.068364`, `k=3: -0.140332`, ..., `k=21: -0.388628`.
  - `abelian_antonym_shift`: `best_eta_fwd = 0.20` (`val fwd = +0.004593, rev = -0.016641, bidir = -0.006024`), `best_eta_bidir = 0.10` (bottom grid edge; `fwd = +0.004548, rev = -0.006389, bidir = -0.000921`).
- **Exact Algebraic Invariants (`R_not_hero` in $O(128)$):** `det(R_not_U) = -1.0`, `det(R_not_W) = -1.0`, `max_orth_err_U = 3.519e-15`, `max_orth_err_W = 8.676e-15`, `||R_not_U^2 - I||_F = 3.519e-15`, `||R_not_W^2 - I||_F = 8.676e-15`.

### Part B3 Full-Sentence & Word-Level Results (`test_40`, `80` Bidirectional Queries + Delete-Only Identity Control)

| Arm (Sentence Level, `test_40`) | $\Delta\cos$ Bidir (`80`) | `+%` Bidir | $\Delta\cos$ Fwd (`40`) | $\Delta\cos$ Rev (`40`) | $\Delta\cos\to\text{Syn}$ (`40`) | Spec Margin (`ant - syn`) | **Double-Neg `L2` Err (`"not not"`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *`Identity (delete "not" only, R = I)`* *(post-hoc ctrl, `P1-3`)* | `0.000000` | `0.0%` *(exact tie)* | `0.000000` | `0.000000` | `0.000000` | `0.000000` | **`0.0`** *(exact)* |
| `cc_procrustes_gauge + R_not_hero` | `-0.000725` | `47.5%` | `-0.000727` | `-0.000723` | `-0.000900` | `+0.000173` | **`4.326e-16`** |
| `cc_mean + R_not_hero` | `-0.001272` | `47.5%` | `-0.001205` | `-0.001338` | `-0.001235` | `+0.000030` | **`4.490e-16`** |
| `cc_procrustes_gauge + R_not_alt` (`svd_diff`) | `-0.004421` | `15.0%` | `-0.004723` | `-0.004119` | `-0.001329` | `-0.003393` | **`3.235e-16`** |
| `random_det_minus1_reflection_20draw` *(null)* | `-0.000685` | `7.5%` *(20-draw avg)* | `-0.000689` | `-0.000681` | `-0.000541` | `-0.000148` | — *(exact $R^2=I$)* |
| `abelian_antonym_shift_bidir` ($\eta=0.1$) | `-0.000662` | `28.8%` | `-0.000172` | `-0.001152` | `-0.000869` | `+0.000696` | `0.04867` *(fails law)* |
| `abelian_antonym_shift_fwd` ($\eta=0.2$) | `-0.001855` | `21.2%` | `-0.000899` | `-0.002811` | `-0.002184` | `+0.001285` | `0.09475` *(fails law)* |
| `cc_procrustes_gauge` *(unsupervised)* | `-0.063155` | `0.0%` | `-0.065043` | `-0.061267` | `-0.064865` | `-0.000178` | `0.44870` |
| `cc_mean` *(BOW)* | `-0.054382` | `0.0%` | `-0.055010` | `-0.053754` | `-0.056177` | `+0.001167` | `0.44880` |
| *Frozen `GPT-2 L12`* *(CPU ref)* | `-0.011479` | `10.0%` | `-0.010059` | `-0.012899` | `-0.010337` | `+0.000278` | `0.53393` |
| *Frozen `Qwen2.5-1.5B L14`* *(CPU ref)* | `-0.025070` | `0.0%` | `-0.021864` | `-0.028276` | `-0.033495` | **`+0.011631`** | `0.49040` |

**Word-Level Summary (`test_40`, `80` queries + `40` neutral concrete nouns, `P2-6` & `P2-10`):**
- **No-operator (`R = I`) baseline:** `80-way Top-1 = 47.50%` (`Top-5 = 68.75%`, `MRR = 0.578522`), confirming that distributional embeddings already place antonyms as nearest neighbors nearly half the time before any reflection. Furthermore, **`pairwise_flip_acc_bidir_80 = 0.0%`** across EVERY single arm (including no operator, `R_not_hero`, `R_not_alt`, `abelian_shift`, and `random_refl`) — making this metric uninformative by construction, because it compares against self-similarity (`0.923–0.995` across all arms) while raw test antonym cosine averages `0.567` (`max 0.898`), so any small perturbation stays closer to the original word than to its antonym.
- `R_not_hero` (`involutory_procrustes`, `k=1`): `bidir = -0.008000` (`50.0%` positive), `syn = -0.009184` (`spec = +0.001184`), `80-way Top-1 = 50.0%` (`MRR = 0.596413`), **Neutral self-retention = `0.989326` vs Polar = `0.966055` (`selectivity = +0.023271`)**. As coded, the JSON word-level check reported `double_negation_max_l2_err_40 = 1.002e-07` (failing the prereg's `<= 1e-14` check) because it compared float64 `[U/√2, W/√2]` against float32-stored `Z_concat`; against the float64 recomposition `[U/√2, W/√2]`, the true word-level involution error is **`1.736e-15`** across the 40 `pos` words (`1.920e-15` across all 80).
- `R_not_alt` (`svd_diff`, `k=1`): `bidir = -0.050739` (`15.0%` positive), `spec = -0.023646`, `80-way Top-1 = 45.0%`, `neutral - polar = +0.041403`.
- `random_det_minus1_reflection_20draw`: `bidir = -0.007090` (`2.5%` positive — lower `+%` solely because averaging 20 random draws per word suppresses variance around the negative mean), `80-way Top-1 = 48.25%`, `neutral - polar = -0.001006`.
- `abelian_antonym_shift_fwd` ($\eta=0.2$): `fwd = -0.001883` vs `rev = -0.024209` (directional asymmetry), `double_neg_err = 0.4022`, `neutral - polar = -0.000382`; `abelian_antonym_shift_bidir` ($\eta=0.1$): `fwd = +0.001815` vs `rev = -0.009599` (`bidir = -0.003892`), `double_neg_err = 0.2010`.
- Neutral-sentence preservation (`40` sentences): `hero = 0.997533` vs `rand_20draw = 0.997244`.

### Eight Pre-Registered Confirmatory Contrasts (`Family B3`, Holm-8, `n_boot = 10,000`; Paired-Frame Note): `1 / 8` Reflection Pass, `3 / 8` Token-Deletion Scope Passes, `4 / 8` Honest Nulls

*(Paired-frame bootstrap disclosure: sentence-level Contrasts 1–3 treat `40` frames × `2` directions as `80` items despite within-frame correlation `r = 0.564–0.822`; an independent 40-frame clustered bootstrap in the dual-model audit preserves every verdict identically [`vs_proc p = 0.0001`, `vs_shift_fwd p = 0.1621`, `vs_shift_bidir p = 0.9414`], and 40-pair clustered Contrast 8 strengthens to `p = 0.0001`.)*

| Contrast | Hero $\Delta$ | Delete-Only `R=I` $\Delta$ (`P1-3`) | 95% Bootstrap CI (Hero) | Raw $p_{2s}$ | Holm-8 $p_{\text{adj}}$ | Verdict & Attribution |
|---|---:|---:|---|---:|---:|---|
| 1. Sent Bidir: `Proc+R_not` vs `cc_procrustes_gauge` | `+0.062430` | **`+0.063155`** | `[+0.05755, +0.06715]` | `<= 0.000100` | `0.000800` | **PASS (token-deletion scope effect, also passed by `R=I`)** |
| 2. Sent Bidir: `Proc+R_not` vs `random_det_minus1_refl` | `-0.000040` | `+0.000685` | `[-0.00110, +0.00092]` | `0.943806` | `1.000000` | **HONEST NULL** (exact tie with random $R$) |
| 3. Sent Bidir: `Proc+R_not` vs `abelian_shift_fwd` *(bidir shift: `-0.000662`)* | `+0.001130` | `+0.001855` | `[-0.00015, +0.00233]` | `0.083292` | `0.333168` | **HONEST NULL** *(bidir shift nominally above hero; shift breaks $R^2=I$)* |
| 4. Sent Bidir: `Proc+R_not` vs Frozen `GPT-2 L12` | `+0.010754` | **`+0.011479`** | `[+0.00729, +0.01403]` | `<= 0.000100` | `0.000800` | **PASS (token-deletion scope effect, also passed by `R=I`)** |
| 5. Sent Bidir: `Proc+R_not` vs Frozen `Qwen2.5-1.5B L14` | `+0.024345` | **`+0.025070`** | `[+0.02232, +0.02624]` | `<= 0.000100` | `0.000800` | **PASS (token-deletion scope effect, also passed by `R=I`)** |
| 6. Sent Fwd: `Proc+R_not` vs `random_det_minus1_refl` | `-0.000038` | `+0.000689` | `[-0.00165, +0.00136]` | `0.964604` | `1.000000` | **HONEST NULL** |
| 7. Sent Spec (`ant-syn`): `Proc+R_not` vs `rand_refl` | `+0.000321` | `+0.000148` | `[-0.00142, +0.00179]` | `0.721528` | `1.000000` | **HONEST NULL** |
| 8. Word Neutral-vs-Polar Selectivity vs `rand_refl` *(perm p)* | **`+0.024277`** | `+0.001006` *(id sel `0.0`)* | `[+0.01577, +0.03339]` | `0.000300` | **`0.001500`** | **PASS (attributable to $R_{\text{not}}$; survives non-polar adj probe!)** |

---

## 4. Scientific Synthesis, Pre-Registration Deviations, & Provenance

### Four Scoped Takeaways
1. **Non-Commutativity Is Necessary Within Token-Tied Linear Recurrences (`Part B1`, `6/6` PASS):** Within position-independent, token-tied linear recurrences with a shared linear readout, ANY commuting orthogonal family — including omniscient gradient oracles with matching or higher DOF and $\det = -1$ in $3\times$–$3.5\times$ ambient dimension — is pinned to exact `50.00%` / `16.67%`, while closed-form DOF-matched $O(4)^4$ and basis-free $O(16)$ Procrustes achieve `99.87%–100.00%` (`20/0/0`). Position-indexed commuting operators (`99.9%` `B1-a`) and per-step spherical normalization (`62.0%` `B1-b` unseen) define the exact boundaries of this theorem.
2. **Fiber-Bundle Trigram/NPD LLM Alignment Fails Pre-Registered Gates While Matched Control `B ⊕ F_identity` Motivates a Fresh Hypothesis (`Part B2-(i)`):** Both pre-registered LLM-alignment heroes (`cc_fiber_bundle_base_plus_gauge`, `cc_npd_rel_bridge_folded`) scored `0/4` retrieval and `0/8` probes. The matched 512D control `cc_fiber_bundle_base_plus_identity` produced an exploratory `+30.0 pp` lift on `Role-100` (`79.0% / 83.0%`, `95% CI [+19, +40]` / `[+18, +42]`) that warrants a fresh pre-registered confirmatory test, though it does not lead all metrics and does not significantly beat simpler composers on `Nested-60` or `Qwen2.5-1.5B` retrieval.
3. **Real-English 50K-Atlas NPD Folding Improves Zero-Shot Depth-2 In-Sentence Joint Decoding (`Part B2-(ii)`, `5/6` PASS on In-Sentence Joint):** Despite `10–20%` unsupervised exact span recovery, `real_en_npd_folded_O64` reaches `30.0%` (`2.4×` the `12.5%` random-chance baseline) on zero-shot Depth-2 in-sentence Joint decoding on strictly unseen nouns and verbs, beating flat Procrustes (`10.0%`), fixed-basis Abelian (`12.5%`), and BOW (`10.8%`) by `+17.5 to +20.0 pp` (`p_holm6 = 0.0006`) — noting candidly that all four `test_d2` comparators score at or below `12.5%` chance, while on `test_d1` (`16.7%` chance) `NPD` (`34.2%`) does not significantly separate from the sole clearly above-chance comparator `flat` (`27.5%`, `p_holm6 = 0.078`), trails `flat` on `EmbSubj` and 40-way Joint (`0.8%` vs `3.3%`), trails identity on `MatObj`, and lacked a pre-registered span-deletion-only control (post-hoc `apply_r_super=False` ablation confirms `+10.83 pp` D2 from `R_t2_locked`).
4. **Global Origin-Anchored Reflection Targets Polar Adjectives Selectively But Fails Cross-Domain Transfer (`Part B3`, `1/8` Reflection Pass, `3/8` Token-Deletion Effect, `4/8` Null):** $R_{\text{not}} \in O(128)$ satisfies exact $\det = -1$ and $R_{\text{not}}^2 = I$ (`4.326e-16` sentence-level; `1.736e-15` float64 word-level) and selectively targets polar adjectives over neutral concrete nouns (`p_holm8 = 0.0015`, confirmed against non-polar adjectives in Fable R1's post-hoc uncorrected probe, `p = 0.0015`). However, the three sentence-level passes against `cc_procrustes_gauge`, `GPT-2 L12`, and `Qwen2.5-1.5B L14` are a token-deletion effect equally (and slightly more strongly) achieved by `R = I`, and `R_not` ties matched-rank random reflections (`-0.000725` vs `-0.000685`, `p_holm8 = 1.0`). While a rank-1 origin reflection inverts in-sample (`+0.024565` on `cal_60`), a single 60-pair reflection axis fails to transfer to unseen cross-domain antonyms on distributional embeddings (`-0.002129` `val_20`, `-0.008000` `test_40`), pointing toward domain-local, midpoint-centered reflections $x \mapsto m_{\text{dom}} + (x - m_{\text{dom}}) R_{\text{dom}}$.

### Complete Disclosure of Pre-Registration Deviations & Environment Hygiene (`P2-1`–`P2-4`, `P2-10`, Dual-Audit `P2-2/3/6/7`)
1. **Part B1-b:** Used exact unnormalized linear recurrence `y` rather than renormalizing `y` to the sphere (preserving exact linear cancellation in the interaction test).
2. **Part B2-(i) Holm-8 Family Scope:** The preregistration text implied up to 16 contrasts across both heroes × both probe sets; `bench_track_b_compositional_algebra.py` scoped `Family B2i-Probes` to 8 contrasts (`fb_gauge` on `Role-100`, `npd_rel` on `Nested-60`, each vs `procrustes` & `mean` across `G12`/`Q14`), leaving the remaining combinations descriptive (`0/8` PASS regardless).
3. **Part B2-(ii) Tier 2:** Used `k = 6` spherical Lloyd clusters rather than `k = 5` (matching `{Nouns, Verbs, "The", " the", " that", "."}`); used top-`12` unsupervised SVD embedded into `D = 64` (`4 × 12D` role slots + `16D` orthogonal sink) rather than a 64-D SVD subspace; tested only in-sentence joint accuracy in the Holm-6 family (omitting 40-way joint, reported candidly above as `0.8%` vs `3.3%` D1 and `0.0%` all arms D2); span-audited `Nested-60` rather than role-decoding it in Tier 2; and gave `identity`/`bow` fitted orthogonal Procrustes readouts (conservative — helps baselines).
4. **Part B2-(ii) Tier 1:** Included a 7th composer (`cc_abelian_gauge`) not named in the preregistration sentence.
5. **Part B2 NPD Peeler:** `peel_real_english_npd` included an explicit `if cur[j+1] in rel_token_ids: continue` guard preventing closure immediately before another relativizer (also note the preregistration line-106 typo `min(i+6, L-2)` vs exact span length 6 `min(i+5, L-2)` in code).
6. **Part B3 Contrasts 3 & 8 & Logging:** Contrast 3 paired the bidirectional metric against forward-tuned `abelian_antonym_shift_fwd` (`η = 0.2`; bidir-tuned `η = 0.1` sits at `-0.000662`, disclosed above); Contrast 8 computed its two-sided p-value via a 10,000-shuffle two-sample permutation test (with bootstrap 95% CI); and the log header printed `"600/200"` for the exact `601/199` article-disjoint split.
7. **Overlap Check Scope:** The positive overlap control was executed pre-run (and independently verified `50/50` in Fable R1) rather than inside `bench_track_b_compositional_algebra.py`; the script's overlap check covers `560` primary probe strings (`0/0` hits), while the remaining `1,160` B2-(ii)/neutral strings were independently verified `0/0` by Fable R1.
8. **Git Tracking & Parallel-Worktree Hygiene (`P2-1`–`P2-3`, Dual-Audit `P2-7`):** All Track B artifacts were untracked in git *at run time* (not anchored to a pre-run commit; filesystem timestamps match pre-run freeze -> run order) and were subsequently committed in `wayfaring @ 0ebd8d19e` and `platonic-manifolds @ 745987b`. While no Track B script wrote to `platonic-manifolds/`, `coherence-lattice/foundation`, or `coherence-lattice-compression/`, parallel overnight workstreams modified `18` files in those directories during the same session — including uncommitted `platonic-manifolds/zero_nn/__init__.py` on Track B's import path (`procrustes_gauge.py` remained clean at commit `f1182af`). Five upstream runtime dependencies (`zero_nn/__init__.py`, `zero_nn/procrustes.py`, `bench_organ4_procrustes_50k.py`, `organ4_pillar1_r_super_npd.py`, `wikitext103_gpt2_tokens.pt`) were not hashed in the JSON, and `device_enforced = "cpu"` is a static constant string (actual CPU-only execution with 0 MPS bytes allocated was verified in Fable R1).

### Exact Provenance Digests (`results_track_b_compositional_algebra.json`, 9/9 Verified)

| Artifact | Exact SHA-256 |
|---|---|
| `PREREGISTRATION_TRACK_B_COMPOSITIONAL.md` | `0e8c7feb588ed65dbdc764176d5241eff9847a8e69328c87ed09b6eccc334fef` |
| `track_b_probes.py` | `8b58f14e86a253118188296461c40a18285cfcbab29161cea174a09483ee98ce` |
| `organ4_compositional_probes.py` | `642e1168e3354eef51e563412bec591d0af58233c6301d47451a029156ed28ae` |
| `bench_track_b_compositional_algebra.py` | `d78c084ab868c6b0891bad0aaed97a963c35e59a88c72eac0540eccfe9d47eb3` |
| `platonic-manifolds/zero_nn/procrustes_gauge.py` | `b1b07f4faa83782a84e5a577733be459d77df3d56e7faa29a757b692d8646640` |
| `val_calibration_organ4_procrustes_50k.json` | `fd9cd6c9878d92067ef28fed9d5028cd72d0a469f0aabfef93308d3ca8893fec` |
| `cache/cc_dirjw_p05_80st_s911.npz` | `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` |
| `cache/wt103_trigram_stats_k2000_uu.npz` | `1b3b1026bc6e5a417426618bee97173cff7dfe8e784473b38c3d1c274cb66b06` |
| `cache/wt103_trigram_stats_k2000_ww.npz` | `d277f273045c5ba45c12f396424b71c5677de1c4504ea2efd05bea2f394b5568` |

### Verification Command
```bash
python3 -u experiments/zero_nn_e7_frontier/bench_track_b_compositional_algebra.py 2>&1 | tee experiments/zero_nn_e7_frontier/run_track_b_compositional_algebra.log
```
