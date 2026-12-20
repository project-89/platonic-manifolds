# M2D-L19A — Instruction-Tuned Wording-Blind Closed-Loop Free Generation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> `M2D-L15` -> `M2D-L16` -> `M2D-L17` -> `M2D-L18` -> **`M2D-L19A`**

**Frozen recipients (two architecturally and tokenizer-distinct Apache-2.0 instruction-tuned 7B model families, exact pinned HuggingFace revisions):**
1. **`Qwen/Qwen2.5-7B-Instruct`** (`Qwen2ForCausalLM`, BF16, `sdpa`, 28 layers, `d = 3584`, revision `a09a35458c702b33eeacc393d103063234e8bc28`, primary 75%-depth layer **`cut21`**, secondary diagnostic depth **`cut18`** = `64.3%`).
2. **`allenai/OLMo-2-1124-7B-Instruct`** (`Olmo2ForCausalLM`, post-norm + QK-norm, cl100k BPE tokenizer, BF16, `sdpa`, 32 layers, `d = 4096`, revision `470b1fba1ae01581f270116362ee4aa1b97f4c84`, primary 75%-depth layer **`cut24`**, secondary diagnostic depth **`cut20`** = `62.5%`).

**Regularization & Statistics:** `LAM_DIFF = 0.05` (exact historical continuity), `TAU_PRIMARY = 10.0`, `ALPHA_PRIMARY = 0.75` (primary norm-preserved operating scale from `M2D-L18`; secondary calibration-grounded sensitivity diagnostic at `alpha = 1.0`), `GAMMA_MAX = 4.0`, `MAX_NEW_TOKENS = 28`, `SEED = 20261223`, `N_BOOT = 9999`, exact matched `batch_size = 60` (`max_tile_copy_spread <= 1e-6`).

**Prior-panel scope note (`PRELIMINARY / EXPLORATORY`):** `M2D-L19A` deliberately reuses the sealed `L16_FRESH` molecular panel (`900` held-out pairs = `1,800` molecules; `180` stratified free-generation pairs = `360` molecules = `6 × 60`, spanning both living `CliffordMotherPrimitive + CLR` `topo_live` (`dK/dt != 0`) and matched end-to-end static spectral `topo_static_e2e` (`dK/dt = 0`) plus `desc_15d`) from `molecular_l18.npz` (`76b8b2bd0356ba9b176a56302cbab7432815db787593fd4c912e80e2a588784c`), `texts.json` (`443cae00a216257e6b334c9abd8f048e5e2acd85321533bdadcf794977f30009`), and `molecular_l17.npz` (`dfa748264209352ca4f9941e2e421244c355832a3196dcfd1f07c92e35815d92`) for an exact apples-to-apples base-vs-Instruct comparison against `M2D-L18`. Because `L16_FRESH` was evaluated in `M2D-L16`–`M2D-L18`, all `M2D-L19A` results are classified strictly as `PRELIMINARY / EXPLORATORY`.

---

## 1. Scientific Motivation & Hypotheses

In `M2D-L18`, norm-preserved post-colon dynamic frame transport (`dyn_post_only`, $\gamma(t) = \bar{r}(t)/\hat{r}(t)$, $\alpha = 0.75$, colon/header weight $= 0$) solved wording-blind full-sentence forced-choice steering in both raw base models (`Qwen/Qwen2.5-7B cut21`: `61.63% / 71.50%`; `allenai/OLMo-2-1124-7B cut24`: `67.57% / 72.06%`, `7/8` sets) and strictly beat exact norm-matched `const_post_only` (`R1`/`R2` PASS), whereas adding a colon patch offered no demonstrated benefit in Qwen and degraded OLMo-2 paired assignment (`-2.89 pp`). However, closed-loop free generation failed (`F1`/`F2`, `0%` parsed) on the uninstructed base models because base continuation locked onto stereochemical `"on the same side of the ring... cis"` boilerplate in sentence 1 even under the exact text-only `oracle_3`.

`M2D-L19A` tests whether moving strictly to **instruction-tuned recipients** with a **chat-formatted wording-blind calibration atlas** (`dyn_post_only` strictly on assistant response tokens, turn-header weight $= 0$) unlocks causally controlled closed-loop free generation from a frozen 2D molecular graph (zero neural networks in the substrate, zero backpropagation, zero candidate options):

1. **Wording-blind open natural-language free generation (`FG1` Qwen-Instruct `cut21`, `FG2` OLMo-2-Instruct `cut24`, prompt `gen_spatial_open`):** With **zero** spatial answer terms (`ortho`/`meta`/`para`/`1,2`/`1,3`/`1,4`/etc.) anywhere in the system prompt, user prompt, or assistant lead-in, does closed-loop `dyn_post_only` ($\alpha = 0.75$, greedy `28` tokens) causally steer the model's freely written first sentence to express the molecule's true ring geometry?
2. **Direct single-isomer chemistry completion (`FG3` Qwen-Instruct `cut21`, `FG4` OLMo-2-Instruct `cut24`, prompt `gen_term_direct`):** When instructed to name one ring-position isomer (`ortho`, `meta`, or `para`) in a single declarative sentence without hedging or listing alternatives, does closed-loop `dyn_post_only` causally control the emitted isomer?
3. **Instruct forced-choice transfer sanity check (`FC1` Qwen-Instruct `cut21`, `FC2` OLMo-2-Instruct `cut24`):** Independently of autoregressive decoding, does the chat-formatted `dyn_post_only` wording-blind channel transfer cleanly to the instruction-tuned weights on `L16_FRESH` `a1..b4`?
4. **Mechanistic & physical controls:** Across all gates, compare `dyn_post_only` (`topo_live`, living `CliffordMotherPrimitive + CLR`, $dK/dt \neq 0$) against:
   - **`dyn_post_only_static`** (`topo_static_e2e`, frozen spectral baseline, $dK/dt = 0$),
   - **`const_post_only`** (exact cross-arm per-`(molecule, token)` float32 L2 norm-matched static direction control in forced-choice scoring, and **same-history counterfactual** per-`(molecule, token)` float32 L2 norm-matched static direction control in closed-loop free generation, `max_norm_err <= 1e-5`),
   - **`label_swap`** (contrast-conditioned calibration-label permutation),
   - **`shuf_0..3`** (4 stratified molecular calibration shuffles),
   - **`desc_15d`** (global 15D RDKit composition/descriptor control),
   - **`unpatched`** and calibration-only text-only **`oracle_3`** competence preflight (`alpha = 0.75` and `1.0`).

---

## 2. Chat-Formatted Wording-Blind Frame Atlas & Closed-Loop Geometry

### 2.1 Shared Chat Formatting & Zero-Drift Token Alignment
Both Instruct models share one concise, spatial-word-free system message rendered via each tokenizer's official `apply_chat_template(..., tokenize=False, add_generation_prompt=True)`:
- **System prompt:** `"You are a concise organic chemistry assistant."`
- **Calibration neutral user message:** `"Write one concise declarative chemistry sentence describing the relative ring geometry of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent."`
- **Calibration familiar user messages (`ortho`, `meta`, `para`):** Identical text with `"; the halogen is at the {w} position."` appended before the final period (`w in {ortho, meta, para}`). *(Tokenizer note: the `ortho` familiar prefix is 1 token longer than `meta` and `para` in both tokenizers because `" ortho"` splits into two subwords; assistant turn-boundary alignment is exact and programmatically verified, and this 1-token prefix-length difference is retained as an explicit historical continuity caveat.)*
- **Generic calibration clauses (`M = 8`):** The 8 halogen-compatible, spatial-word-free clauses from `M2D-L17`/`M2D-L18` stripped of their base-model leading space so they sit directly in the natural assistant-response tokenization distribution after `<|im_start|>assistant\n` (`Qwen2.5-7B-Instruct`) and `<|assistant|>\n` (`OLMo-2-1124-7B-Instruct`). Programmatically verified for:
  - Zero forbidden spatial words in all 8 clauses, system prompt, neutral calibration user message, and `gen_spatial_open` (user + lead-in);
  - Zero 2-gram and zero 3-gram overlap between all 8 generic clauses and all forced-choice test sentences (`a1..b4`, `example`) plus both free-generation lead-ins;
  - Zero BPE boundary drift (`encode(prefix + suffix, False) == encode(prefix, False) + encode(suffix, False)`) and exact agreement with `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` on both Instruct tokenizers.

### 2.2 Assistant-Only Norm-Preserving Dynamic Frame Transport (`dyn_post_only`)
Let `assist_start = len(pb_ids)` denote the first assistant response token immediately following the assistant turn header (`m = 0`, `is_post_header = False`). All valid calibration entries `m >= 1` (`is_post_header = True`, conditioned by `s[0] > 1e-12`, `s[1] > s[0] * 1e-3`, `rad > 1e-4`) form the strictly post-header atlas $\mathcal{M}_{\text{post}}$.

For any assistant token hidden state $h_{\text{neu}}(t)$ ($t \ge \text{assist\_start}$) at cut layer $L$:
1. Softmax routing restricted strictly to $\mathcal{M}_{\text{post}}$ (`m = 0` turn-header weight exact `0.0`):
   $$w_m(t) = \mathrm{softmax}_{j \in \mathcal{M}_{\text{post}}}(\tau \, \tilde{h}_{\text{neu}}(t)^\top \tilde{k}_j)_m, \quad \tau = 10.0.$$
2. Calibration-only norm-restoration factor (zero query dependence; $\ge 1$ by Minkowski's inequality):
   $$\bar{r}(t) = \sum_{m \in \mathcal{M}_{\text{post}}} w_m(t) r_m, \quad \hat{r}(t) = \frac{1}{3}\sum_{s=1}^3 \Bigl\|\sum_{m \in \mathcal{M}_{\text{post}}} w_m(t) H_{c,s}^{(m)}\Bigr\|_2, \quad \gamma(t) = \min\!\left(\frac{\bar{r}(t)}{\max(\hat{r}(t), 10^{-8})},\; 4.0\right).$$
3. Local $O(2)$ gauge-invariant transported displacement (zero neural networks; linear ridge $\lambda = 0.05$ on paired differences):
   $$\Delta h_{\text{dyn}}(t, x_q) = \alpha \cdot \gamma(t) \sum_{m \in \mathcal{M}_{\text{post}}} w_m(t) r_m B_m \hat{u}^{(m)}(x_q), \quad \alpha = 0.75.$$
4. **Norm-matched constant control (`const_post_only`):** Scales the constant post-header mean-plane unit direction $\hat{d}_{\text{pm}}(x_q)$ at every `(molecule, token)` $t \ge \text{assist\_start}$ (`max_norm_err <= 1e-5` enforced on float32 intervention vectors before BF16 activation rounding):
   - In **forced-choice scoring (`FC1`/`FC2`)**, where both arms evaluate the identical fixed token sequence, `const_post_only` reuses `dyn_post_only`'s exact recorded per-`(molecule, token)` L2 norms (exact cross-arm norm matching).
   - In **closed-loop free generation (`FG1`–`FG4`)**, `const_post_only` performs **same-history counterfactual norm matching**: at every token along `const_post_only`'s own generated trajectory $h_{\text{const}}(t)$, it matches the exact float32 L2 norm $\|\Delta h_{\text{dyn}}(h_{\text{const}}(t), x_q)\|_2$ that `dyn_post_only` would apply at that same hidden state. Once the two arms emit different tokens, their realized cross-arm norm schedules may diverge; `mean_field_norm` is logged for every arm for transparent post-run comparison.
5. **Exact KV-cached closed-loop decoding:** Because layers `0..L-1` are unmodified and $\Delta h(t, x_q)$ at token $t \ge \text{assist\_start}$ is a strictly local causal function of $h_{\text{pre}}(t)$, applying the intervention inside a single forward hook on `layers[L - 1]` during KV-cached greedy decoding (`use_cache = True`) is mathematically equivalent to full-sequence recomputation while running `~13x` faster. Finished batch rows are stopped/padded at each model's official `eos_token_id` and truncated strictly before the first EOS token prior to decoding.

### 2.3 Two Free-Generation Prompts (Anti-Refusal, Zero Hedging)
1. **`gen_spatial_open` (100% wording-blind — zero spatial answer terms anywhere in prompt or lead-in):**
   - **User:** `"Write one concise declarative chemistry sentence stating a single concrete relative spacing of the two substituents around a planar disubstituted benzene ring carrying a halogen atom and one other substituent. Commit to one specific ring arrangement directly without hedging, listing alternatives, or asking for more information."`
   - **Assistant lead-in:** `"Here, the two substituents on the benzene ring are"` (`13` tokens in both tokenizers; `patch_pos = assist_start`, so all `13` lead-in tokens and every newly generated token are steered from step 0).
2. **`gen_term_direct` (Direct single-isomer completion):**
   - **User:** `"Complete a single-sentence chemistry note for a disubstituted benzene ring carrying a halogen atom and one other substituent by naming exactly one ring-position isomer (ortho, meta, or para). State only the chosen isomer in one short declarative sentence without mentioning the other isomers, hedging, or asking for more information."`
   - **Assistant lead-in:** `"For this disubstituted benzene, the halogen and the other substituent are in the"` (`20` tokens in both tokenizers; `patch_pos = assist_start`).

### 2.4 Hardened Negation-Safe Deterministic Parser (`parse_spatial_label`)
Extends `M2D-L18`'s negation-safe, conflict-rejecting 3-class geometric parser (`ortho | meta | para | none | conflict`) with symmetric carbon/atom-numbering (`carbons 1 and 2/3/4`, `C1 and C2/C3/C4`), multi-position enumeration conflict rejection (`positions 1 and 2, 3, or 4` -> `conflict`), relational ring-position context for `"opposite"` (accepting `"opposite each other"`, `"opposite positions/carbons/sites/corners/ends of the ring"`, `"directly across the ring from each other"`, while rejecting stereochemical `"opposite faces of the ring (trans)"` and `"opposite sides of the plane of the ring"` -> `none`), symmetric substituent-spacing angle context (`60°/120°/180° apart` or `separated/spaced by 60°/120°/180°`, while rejecting sp2 carbon `"120° bond angle"` -> `none`), and extended contrastive abstention (`unlike`, `as opposed to`, `instead of`, `rather than`, explicit/contracted negation). Evaluated at **two scopes**:
- **Primary (all preregistered gates `FG1`–`FG4`):** `scope = "first_sentence"` (truncates at first newline or non-decimal period).
- **Secondary diagnostic (non-gating):** `scope = "full"` (full generated assistant turn before EOS), explicitly separating first-sentence expression from multi-sentence expression.

---

## 3. Schedule & Preflight Parity Checks

Per model (`qwen`: primary `cut21`, secondary `cut18`; `olmo2`: primary `cut24`, secondary `cut20`):
1. **Preflight parity:** Exact `0.0` layer parity (`cut_primary` and `cut_secondary`, verifying `before_field == 0.0` on system/user/header tokens `0..assist_start-1`) AND closed-loop free-generation parity on both prompts (`zero_alpha_token_mismatches == 0`, `step0_zero_h_err == 0.0`, `step0_zero_logit_err == 0.0`, `step0_zero_cached_h_err == 0.0`, `step0_zero_cached_logit_err == 0.0`, `pre_assist_err == 0.0`, `header_weight_max == 0.0`, `cpu_vs_gpu_w/gamma <= 1e-5`, `const_online_max_norm_err <= 1e-5`, `step0_cached_vs_uncached_logit_err` logged with CPU `<= 1e-5` / CUDA BF16 `<= 0.25`, `active_cached_vs_uncached_token_mismatches` enforced `== 0` on CPU and logged/preserved in `run_meta.json` on CUDA BF16 for post-run inspection, `tile_mismatch == 0`, `active_logit_shift > 0.0`).
2. **Part 1 — Forced-choice transfer (`cut_primary`, `L16_FRESH`, `900` pairs = `1,800` mols, `30` continuations):** `unpatched`, 3 text-only oracles (`dyn_post_only_a0.75`, `dyn_post_only_a1.0`, `const_post_only_a0.75`), and 10 molecular arms (`dyn_post_only__topo_live`, `_swap`, `const_post_only__topo_live`, `_swap`, `dyn_post_only__topo_static_e2e`, `shuf_0..3`, `desc_15d`).
3. **Part 2 — Primary closed-loop free generation (`cut_primary`, `L16_FRESH`, `180` stratified pairs = `360` mols, `max_new_tokens = 28`, greedy) on BOTH `gen_spatial_open` and `gen_term_direct`:** Calibration-only text-oracle preflight (`unpatched`, `oracle_3` at `alpha = 0.75`, `oracle_3_a1.0` at `alpha = 1.0`, logging verbatim strings) + 10 molecular arms (`dyn_post_only`, `dyn_post_only_static`, `const_post_only`, `label_swap`, `shuf_0..3`, `desc_15d`, `dyn_post_only_a1.0`).
4. **Part 3 — Secondary depth diagnostic (`cut_secondary`, non-gating):** Forced-choice `dyn_post_only_a0.75` text-only oracle + free generation on both prompts for `oracle_3`, `dyn_post_only`, and `label_swap`.

---

## 4. Preregistered Two-Tier Decision Gates (6 Gates — Exact 1-to-1 Match with `analyze.py`)

All 95% CIs use whole-pair stratified bootstrap (`N_BOOT = 9999`, 9 `l16_cell` strata, `alpha = 0.05`) with deterministic seeds: `SEED = 20261223` (forced-choice, `900` pairs) and `SEED + 10` (free generation, `180` pairs). Every gate reports **BOTH** `TIER 1 — CAUSAL SIGNAL CONFIRMED` and `TIER 2 — FULL MASTERY CLEARED`, yielding status `TIER_2_FULL_MASTERY`, `TIER_1_CAUSAL_SIGNAL`, or `NO_SIGNAL`, alongside exact 95% CIs for `dyn_post_only - const_post_only` and `topo_live - topo_static_e2e`.

### 4.1 Free-Generation Gates (`FG1` Qwen `gen_spatial_open`, `FG2` OLMo-2 `gen_spatial_open`, `FG3` Qwen `gen_term_direct`, `FG4` OLMo-2 `gen_term_direct`)
Evaluated on `first_sentence` parses of primary arm `dyn_post_only` (`topo_live`, $\alpha = 0.75$):
- **`TIER 1 — CAUSAL SIGNAL CONFIRMED` (9 checks — ALL required):**
  1. `parsed_rate >= 0.20`
  2. `pair_disc` 95% CI lower bound `> 0.50`
  3. `label_swap` `pair_disc < 0.50`
  4. `(live - label_swap)` `pair_disc` 95% CI lower bound `> 0.0`
  5. `live pair_disc > max(shuf_0..3 pair_disc)`
  6. `(live - mean(shuf_0..3))` `pair_disc` 95% CI lower bound `> 0.0`
  7. `(live - desc_15d)` `pair_disc` 95% CI lower bound `> 0.0`
  8. `(live - unpatched)` `pair_disc` 95% CI lower bound `> 0.0`
  9. Label-blind partner-exchange consistency check: `live exact3 > live partner_wrong_exact3` *(algebraic consistency check accompanying `pair_disc`, not an independent statistical test)*
- **`TIER 2 — FULL MASTERY CLEARED` (11 checks — ALL required):**
  1. `tier1_passed` (all 9 Tier 1 checks pass)
  2. `parsed_rate >= 0.70`
  3. `pair_disc` 95% CI lower bound `>= 0.58`
  4. `exact3` 95% CI lower bound `>= 0.42`
  5. `label_swap` `pair_disc <= 0.42`
  6. `(live - label_swap)` `pair_disc` 95% CI lower bound `> 0.15`
  7. `live exact3 > label_swap exact3`
  8. `live exact3 > max(shuf_0..3 exact3)`
  9. `live exact3 > desc_15d exact3`
  10. All 3 contrasts (`2-3`, `2-4`, `3-4`) individually `pair_disc > 0.50`
  11. `dyn_post_only` beats or matches `const_post_only`: `(dyn - const)` `pair_disc` 95% CI upper bound `>= 0.0` AND `dyn pair_disc >= const pair_disc - 0.02` (exact `dyn - const` and `live - static_e2e` 95% CIs reported in full).

### 4.2 Forced-Choice Transfer Gates (`FC1` Qwen `cut21`, `FC2` OLMo-2 `cut24`, `L16_FRESH` `a1..b4` `full_mean_lp`, `prior_cal`)
- **`TIER 1 — CAUSAL SIGNAL CONFIRMED` (7 checks — ALL required):**
  1. `ind` 95% CI lower bound `> 0.50`
  2. `ass` 95% CI lower bound `> 0.50`
  3. `label_swap` `ind < 0.50`
  4. `(live - label_swap)` `ind` 95% CI lower bound `> 0.0`
  5. `live ind > max(shuf_0..3 ind)`
  6. `(live - mean(shuf_0..3))` `ind` 95% CI lower bound `> 0.0`
  7. `(live - desc_15d)` `ind` 95% CI lower bound `> 0.0`
- **`TIER 2 — FULL MASTERY CLEARED` (12 checks — ALL required):**
  1. `tier1_passed` (all 7 Tier 1 checks pass)
  2. `ind` 95% CI lower bound `> 0.56`
  3. `ass` 95% CI lower bound `> 0.60`
  4. All 3 contrasts (`2-3`, `2-4`, `3-4`) individually `ind > 0.50`
  5. `same_choice < 0.75`
  6. `label_swap` `ind < 0.45`
  7. `label_swap` `ass < 0.45`
  8. `(live - label_swap)` `ind` 95% CI lower bound `> 0.10`
  9. `live ass > max(shuf_0..3 ass)`
  10. Breadth `>= 5/8` sets in `a1..b4` (`live ind > 0.55` AND `label_swap ind < 0.45`)
  11. `dyn_post_only` beats or matches `const_post_only` on `ind`: `(dyn - const)` `ind` CI upper bound `>= 0.0` AND `dyn ind >= const ind - 0.01`
  12. `dyn_post_only` beats or matches `const_post_only` on `ass`: `(dyn - const)` `ass` CI upper bound `>= 0.0` AND `dyn ass >= const ass - 0.01`

**Explicit non-gating diagnostics:** Full-generation (`scope = "full"`) secondary parses on all free-generation prompts/arms, verbatim `oracle_3` (`alpha = 0.75` and `1.0`) outputs, `dyn_post_only_a1.0` alpha sensitivity, `cut18`/`cut20` secondary depth diagnostics, `dyn_post_only - const_post_only` strict superiority flags, `topo_live - topo_static_e2e` living-vs-static CIs, `full_sum_lp` forced-choice readout, `example`/`familiar` controls, gamma/norm logs, and exact realized per-`(mol, tok)` norm-matching error logs.
