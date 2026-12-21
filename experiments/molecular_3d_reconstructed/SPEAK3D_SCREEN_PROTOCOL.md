# M3D-25 (`speak3d01`) — Commit 1a Molecule-Blind Instruct Oracle Screen Protocol

**Evidence Tier:** `HYPOTHESIS` (pre-screening protocol; empirical outcomes remain `PRELIMINARY / EXPLORATORY` after execution)  
**Stage:** **Commit 1a** — Locked BEFORE running any GPU oracle screen and BEFORE scanning any molecular shards (`shard_094..shard_124`). Zero molecular data, zero molecular labels, and zero conformers are accessed in this stage.

---

## 1. Purpose & Custody Sequence

To prevent the two failure modes observed in prior studies — `M2D-L19A`'s greedy argmax threshold miss (`alpha = 0.75` below oracle flip threshold on `gen_term_direct`) / token-0 prior-lock self-contradictions (`FG1`), and `M3D-23`'s incomplete ring screening receipt / base-model chiral oracle collapse — `M3D-25` enforces strict two-stage pre-registration:

1. **Commit 1a (this commit):** Locks the complete candidate prompt inventory (`speak3d_prompts.py`), hardened negation-safe conflict-rejecting parsers (`speak3d_parser.py`) with full unit test coverage (`test_speak3d_parser.py`), exact pinned Instruct checkpoints, alpha grid, deterministic selection algorithm, and GPU screening script (`speak3d_oracle_screen.py`).
2. **Molecule-Blind Oracle Screen Execution:** Runs `speak3d_oracle_screen.py` from clean Commit 1a on GPU using **calibration text states only** (`s = -1.0, 0.0, +1.0`; zero molecules). Archives ALL candidates (both passes and failures), verbatim generated strings, generated token IDs, token-0 top-2 logits/margins, FC margins, and deterministic selection receipts in `results/molecular_3d_reconstructed/speak3d01/oracle_screen_receipt.json`.
3. **Commit 1b:** Locks `lean/Speak3DClosure.lean` (`0 sorry`), `SPEAK3D_PROTOCOL.md` (with selected prompts, alphas, eligible recipients, and exact Holm-6 `G1`–`G6` thresholds), `speak3d_sources.json` (pinning untouched PubChem shards `shard_094..124` + prior exclusion hashes + screening receipt SHA-256).
4. **Cohort Construction & Audited Commit 2:** Outcome-blind molecular cohort mining from `shard_094..124`, core physics/GPU/analysis code, Astra Pre-Run Audit (capped at 2 rounds), clean Commit 2 lock.
5. **Confirmatory Execution & Commit 3:** Single-shot Colab GPU execution, deterministic replay, Astra Post-Run Audit, Commit 3 archive.

---

## 2. Pinned Frozen Instruction-Tuned Recipients

| Key | HuggingFace Repo | Exact Revision | Layers | Hidden | Primary Cut (75%) | Precision / Attn |
|---|---|---|---:|---:|---:|---|
| `qwen` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `28` | `3584` | `cut21` | `BF16` / `sdpa` |
| `olmo2` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `32` | `4096` | `cut24` | `BF16` / `sdpa` |

Exact per-file SHA-256 verification of every `.safetensors`, config, and tokenizer artifact is enforced at checkpoint load time inside `speak3d_oracle_screen.py` (identical pinned manifests to `M2D-L19A`).

---

## 3. Intervention Mechanism Screened (`1D` Norm-Preserved Assistant-Only `dyn_post_only`)

Both recipients use official `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` verified for zero BPE drift against `tokenize=True`.

- **Assistant turn boundary:** `assist_start = len(chat_prefix_ids)`. Header token `m = 0` (`is_post_header = False`) is strictly masked to weight `0.0`.
- **Generic calibration atlas (`M = 8` spatial-word-free clauses per domain):** Extracted at `cut_primary` from neutral (`h_neu`), negative (`h_neg`: `cis` or `S`), and positive (`h_pos`: `trans` or `R`) calibration turns. For each post-header token $m \in \mathcal{M}_{\text{post}}$:
  $$\delta_m = \frac{1}{2}(h_+^{(m)} - h_-^{(m)}), \quad r_m = \|\delta_m\|_2 > 10^{-4}, \quad \tilde{k}_m = \frac{h_{\text{neu}}^{(m)} - \bar{h}_{\text{neu}}}{\|h_{\text{neu}}^{(m)} - \bar{h}_{\text{neu}}\|_2}.$$
- **Token-wise routing & Minkowski norm restoration ($\tau = 10.0$, $\gamma_{\max} = 4.0$):** For any assistant hidden state $h(t)$ ($t \ge \text{assist\_start}$):
  $$w_m(t) = \mathrm{softmax}_{j \in \mathcal{M}_{\text{post}}}(\tau \, \tilde{h}(t)^\top \tilde{k}_j)_m, \quad v_{\text{blend}}(t) = \sum_m w_m(t) \delta_m,$$
  $$\bar{r}(t) = \sum_m w_m(t) r_m, \quad \hat{r}(t) = \|v_{\text{blend}}(t)\|_2, \quad \gamma(t) = \min\!\left(\frac{\bar{r}(t)}{\max(\hat{r}(t), 10^{-8})},\; 4.0\right),$$
  $$\Delta h_{\text{dyn}}(t; s, \alpha) = \alpha \cdot s \cdot \gamma(t) \cdot v_{\text{blend}}(t).$$
- **Screening grid:** `ALPHA_GRID = [0.75, 1.0, 1.25]`, `MAX_NEW_TOKENS = 28`, greedy decoding (`use_cache = True`, verified against uncached preflight parity), exact `batch_size = 60` tiling (`max_tile_spread <= 1e-6`).
- **Critical causal requirement:** Every free-generation lead-in is nonempty (`lead_len >= 1`, patched from `assist_start` so the final lead-in token predicting `token_0` is patched), and every forced-choice continuation pair has a nonempty shared assistant prefix (`div_k >= 1`) under BOTH official chat tokenizers.

---

## 4. Candidate Inventory & Zero-Leakage Rules (`speak3d_prompts.py`)

All wording constraints are enforced programmatically by `verify_prompt_inventory()` and unit-tested in `test_speak3d_parser.py`:
- **Ring domain (`ring_open_0..3`, `ring_direct_0..2`, `rg1..8` × 2 variants, `8` generic ring clauses):** Replaces historical `cycloalkane`, `hydrocarbon`, and `carbocyclic` wording with accurate `"saturated aliphatic ring"` terminology compatible with both carbocycles and heterocycles. Zero `cis`, `trans`, `same`, `opposite`, `faces`, `ring plane`, `above`, `below` in system, `ring_open` user/lead-in, or generic ring clauses; zero 2-gram or 3-gram overlap between generic ring clauses and `rg1..8`.
- **Chiral domain (`chiral_open_0..3`, `chiral_direct_0..2`, `ch1..6` × 2 variants, `ch_rev1..6` × 2 variants, `8` generic chiral clauses):** Zero standalone `R`/`S`, `clockwise`/`counterclockwise`/`anticlockwise`, `left`/`right`, `rectus`/`sinister`, or answer mappings in system, `chiral_open` user/lead-in, `ch_rev` prompts, or generic chiral clauses; zero 2-gram or 3-gram overlap between generic chiral clauses and `ch1..6` / `ch_rev1..6`.
- **Redesigned Matched Reversed-View (`G6`):** `CHIRAL_VIEW_AWAY_USER` and `CHIRAL_VIEW_TOWARD_USER` differ **ONLY** in `"away from the viewer"` vs `"toward the viewer"`. Zero rule hints or polarity mappings appear in either prompt. Both views use the **identical** `away`-calibrated chiral atlas, identical steering vector `s * v`, identical `alpha`, and identical view-neutral `(CCW, CW)` continuations (`ch_rv1..6`).
- **Prewritten Unscreened Paraphrase Diagnostics (NEVER screened or used for selection):** One locked unscreened paraphrase per free-generation task (`ring_open_unscreened`, `ring_direct_unscreened`, `chiral_open_unscreened`, `chiral_direct_unscreened`) is committed in `speak3d_prompts.py` strictly for post-lock transfer evaluation.

---

## 5. Deterministic Selection & Qualification Rules

### 5.1 Free-Generation Tasks (`ring_open`, `ring_direct`, `chiral_open`, `chiral_direct`)
For each `(candidate_idx, alpha)` and recipient `M`, run patched closed-loop greedy decoding at `s = -1.0` and `s = +1.0` plus unpatched `s = 0.0`. A `(candidate, alpha)` **qualifies** on `M` iff:
1. `parse(lead_in, gen_neg, require_geometric=is_open).label == "negative"` AND `full_turn_conflict == False`,
2. `parse(lead_in, gen_pos, require_geometric=is_open).label == "positive"` AND `full_turn_conflict == False`,
3. `gen_ids_neg != gen_ids_pos`.

**Fixed deterministic tie-breaking order:**
1. Prefer a **common candidate** qualifying on **BOTH** `qwen` and `olmo2` at the **same `alpha`**: minimize `alpha` in `[0.75, 1.0, 1.25]`, then lowest `candidate_idx`.
2. Else prefer a **common candidate** qualifying on **BOTH** `qwen` and `olmo2` with **recipient-specific `alpha`**: minimize `max(alpha_qwen, alpha_olmo2)`, then `alpha_qwen + alpha_olmo2`, then lowest `candidate_idx`.
3. Else (recipient-specific qualification): for each recipient independently, pick lowest `alpha`, then lowest `candidate_idx` among qualifying pairs. If only one recipient qualifies, ONLY that recipient is eligible for the corresponding confirmatory gate in Commit 1b (dual-model gates are never silently downgraded after seeing molecules); if neither qualifies, the gate is marked `UNAVAILABLE` (`p = 1.0` preserved in Holm-6).

### 5.2 Forced-Choice Tasks (`ring_fc` `rg1..8`, `chiral_fc` `ch1..6`)
For each slot `k`, variant `v in {0, 1}`, and `alpha in [0.75, 1.0, 1.25]`, compute `full_mean_lp` margin $m(s) = \ell_{\text{pos}}(s) - \ell_{\text{neg}}(s)$ at $s \in \{-1, 0, +1\}$. A `(slot, variant, alpha)` passes **strict bilateral neutral-centered separation** on `M` iff:
$$m(+1) > 0, \quad m(-1) < 0, \quad m(+1) - m(0) > 0.05, \quad m(-1) - m(0) < -0.05.$$
- **Slot variant selection (per `alpha`):** For each slot `k`, choose variant `v in {0, 1}` maximizing joint passes across `{qwen, olmo2}` (tie-break: higher sum of `min(m(+1)-m(0), m(0)-m(-1))` across both models, then `v = 0`).
- **Alpha selection:** Choose `alpha in [0.75, 1.0, 1.25]` maximizing `min(n_pass_qwen, n_pass_olmo2)` (for `ring_fc`: require `>= 6/8` in BOTH; for `chiral_fc`: require `>= 4/6` in qualifying recipient(s)), tie-breaking by lowest `alpha`. ALL 8 (`rg1..8`) or ALL 6 (`ch1..6`) locked slots are retained in confirmatory scoring.

### 5.3 Redesigned Matched Reversed-View Chiral (`chiral_rev` `ch_rv1..6`, Gate `G6`)
Using the **identical** `away`-calibrated chiral atlas and **no external sign flip**, compute $q_{\text{away}}(s) = \ell_{\text{away}}(\text{CW}|s) - \ell_{\text{away}}(\text{CCW}|s)$ and $q_{\text{toward}}(s) = \ell_{\text{toward}}(\text{CW}|s) - \ell_{\text{toward}}(\text{CCW}|s)$ at $s \in \{-1, 0, +1\}$. A `(slot, variant, alpha)` passes **strict matched view reversal** on `M` iff BOTH raw sign AND neutral-centered dose shift invert across `away` vs `toward`:
- For `s = +1` (`R`): $q_{\text{away}}(+1) > 0$, $q_{\text{toward}}(+1) < 0$, $q_{\text{away}}(+1) - q_{\text{away}}(0) > 0.05$, and $q_{\text{toward}}(+1) - q_{\text{toward}}(0) < -0.05$;
- For `s = -1` (`S`): $q_{\text{away}}(-1) < 0$, $q_{\text{toward}}(-1) > 0$, $q_{\text{away}}(-1) - q_{\text{away}}(0) < -0.05$, and $q_{\text{toward}}(-1) - q_{\text{toward}}(0) > 0.05$.

A recipient qualifies for `G6` iff at least `4/6` slots pass strict matched view reversal at the selected `alpha` (same joint-maximization / lowest-`alpha` tie-break). If neither recipient qualifies on the molecule-blind screen, `G6` is recorded honestly as `UNAVAILABLE` (`p = 1.0` preserved in Holm-6) and evaluated strictly as a diagnostic.

---

## 6. Intended Confirmatory Holm-6 Gate Family (Locked Precisely in Commit 1b)

- **`G1`:** Zero-recalibration `A_cal -> B_test` 3D Ring Open Semantic Free Generation (`ring_open`), both recipients (`both_correct > 0.50` Bernoulli-KL + `exact_acc >= 0.65`, `pair_disc >= 0.65`, per-class `parsed >= 0.80`, per-class `conflict <= 0.05`, `swap < 0.50`, beats `reassign_0..3`, `blind_2d_topo`, `metric_ratio_3d2d`, `unpatched`).
- **`G2`:** Zero-recalibration `A_cal -> B_test` 3D Ring Direct Free Generation (`ring_direct`), both recipients.
- **`G3`:** Zero-recalibration `A_cal -> B_test` 3D Ring Wording-Blind Forced Choice (`rg1..8`, `dyn_post_only`), both recipients.
- **`G4`:** Independent-conformer 3D Chiral `(R)/(S)` Wording-Blind Forced Choice (`ch1..6`), all screen-qualified recipients (+ exact mirror `(X, JX)` & `e3_mirror_blind` exact-null audit).
- **`G5`:** Independent-conformer 3D Chiral `(R)/(S)` Open Semantic Free Generation (`chiral_open`), all screen-qualified recipients (`chiral_direct` predeclared secondary endpoint).
- **`G6`:** Matched `away` vs `toward` Reversed-View Chiral Specificity (`ch_rv1..6`, shared steering axis, zero answer mapping), all screen-qualified recipients.

A mandatory preregistered **Living Scale-Invariant CLR (`dK/dt != 0`) vs Static (`dK/dt = 0`)** comparison ladder (paired calibration loss $L_{\text{pair}}$, 3D-informed channels, 6 matched static/shadow/shuffled controls) runs across continuous molecular error, sign/dose disagreement, forced-choice margins, and closed-loop free generation.
